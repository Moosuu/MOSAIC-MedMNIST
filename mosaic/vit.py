"""Vision Transformer backbone with a unified 2D/3D tokenizer.

The backbone is a faithful ViT-Base/16 (Dosovitskiy et al., ICLR 2021):

* 2D branch: the standard ImageNet patch tokenizer, 224x224 -> 196 tokens.
* 3D branch: a *learnable* volumetric tokenizer (VideoMAE-style) with 8x8x8
  patches, 64^3 -> 512 tokens; a smaller patch keeps dense anatomy along depth.

Both branches project into the same ``R^(N x 768)`` space before the shared,
frozen transformer, which is what allows one encoder to serve 2D and 3D tasks.

Pretrained weights can be loaded either from the original Google ViT-B/16
``.npz`` checkpoint (JAX layout) or from any timm ImageNet-21k checkpoint.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .adapters import (
    DeepPrompts,
    LoRALinear,
    MoSAdapter,
    SharedAdapter,
)


class Attention(nn.Module):
    """Multi-head self-attention (fused QKV projection, ViT style)."""

    def __init__(self, dim: int = 768, num_heads: int = 12, qkv_bias: bool = True,
                 attn_drop: float = 0.0, proj_drop: float = 0.0) -> None:
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn.softmax(dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(x))


class MLP(nn.Module):
    """Transformer feed-forward block (frozen; the adapter runs in parallel)."""

    def __init__(self, dim: int, hidden: int, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class Block(nn.Module):
    """Pre-norm transformer block with an optional parallel adapter branch.

    ``x' = x + MHSA(LN1(x))``
    ``x'' = x' + MLP(LN2(x')) + s * W_up ReLU(W_down LN2(x'))``   (paper Eq. 1)
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 qkv_bias: bool = True, drop: float = 0.0, attn_drop: float = 0.0,
                 adapter: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, qkv_bias, attn_drop, drop)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio), drop)
        self.adapter = adapter

    def forward(self, x: torch.Tensor, expert_id: Optional[str] = None,
                prompt: Optional[torch.Tensor] = None) -> torch.Tensor:
        n_prompt = 0
        if prompt is not None:
            # Prompts are appended after [CLS, patches] so the CLS index is stable.
            n_prompt = prompt.shape[0]
            x = torch.cat([x, prompt.unsqueeze(0).expand(x.shape[0], -1, -1)], dim=1)

        x = x + self.attn(self.norm1(x))
        h = self.norm2(x)
        x = x + self.mlp(h)
        if self.adapter is not None:
            x = x + self.adapter(h, expert_id)

        if n_prompt:
            x = x[:, :-n_prompt]
        return x


class VisionTransformer(nn.Module):
    """ViT-Base/16 with a unified 2D/3D tokenizer."""

    def __init__(
        self,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        img_size_2d: int = 224,
        patch_size_2d: int = 16,
        in_chans_2d: int = 3,
        img_size_3d: int = 64,
        patch_size_3d: int = 8,
        in_chans_3d: int = 1,
        adapter_kind: str = "mos",
        bottlenecks: Optional[dict] = None,
        adapter_scale: float = 0.1,
        adapter_dropout: float = 0.0,
        shared_bottleneck: int = 64,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        self.adapter_kind = adapter_kind
        self.patch_size_2d = patch_size_2d
        self.patch_size_3d = patch_size_3d

        self.patch_embed_2d = nn.Conv2d(in_chans_2d, embed_dim,
                                        kernel_size=patch_size_2d, stride=patch_size_2d)
        self.patch_embed_3d = nn.Conv3d(in_chans_3d, embed_dim,
                                        kernel_size=patch_size_3d, stride=patch_size_3d)
        self.num_patches_2d = (img_size_2d // patch_size_2d) ** 2
        self.num_patches_3d = (img_size_3d // patch_size_3d) ** 3

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed_2d = nn.Parameter(torch.zeros(1, self.num_patches_2d + 1, embed_dim))
        self.pos_embed_3d = nn.Parameter(torch.zeros(1, self.num_patches_3d + 1, embed_dim))

        self.blocks = nn.ModuleList()
        for _ in range(depth):
            adapter = None
            if adapter_kind == "mos":
                adapter = MoSAdapter(embed_dim, bottlenecks, adapter_dropout, adapter_scale)
            elif adapter_kind == "shared":
                adapter = SharedAdapter(embed_dim, shared_bottleneck,
                                        adapter_dropout, adapter_scale)
            elif adapter_kind in ("none", "lora", "vpt"):
                adapter = None
            else:
                raise ValueError(f"Unknown adapter kind {adapter_kind!r}")
            self.blocks.append(
                Block(embed_dim, num_heads, mlp_ratio, True, drop_rate,
                      attn_drop_rate, adapter)
            )
        self.norm = nn.LayerNorm(embed_dim)

        self.prompt_bank: Optional[DeepPrompts] = None
        self.reset_parameters()

    # -- init ---------------------------------------------------------------
    def reset_parameters(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed_2d, std=0.02)
        nn.init.trunc_normal_(self.pos_embed_3d, std=0.02)
        nn.init.trunc_normal_(self.patch_embed_2d.weight, std=0.02)
        nn.init.zeros_(self.patch_embed_2d.bias)
        nn.init.trunc_normal_(self.patch_embed_3d.weight, std=0.02)
        nn.init.zeros_(self.patch_embed_3d.bias)
        for m in self.modules():
            if isinstance(m, nn.Linear) and not isinstance(m, LoRALinear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    # -- tokenization -------------------------------------------------------
    def tokenize(self, x: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        if x.dim() == 4:
            t = self.patch_embed_2d(x).flatten(2).transpose(1, 2)
            is_3d = False
        elif x.dim() == 5:
            t = self.patch_embed_3d(x).flatten(2).transpose(1, 2)
            is_3d = True
        else:
            raise ValueError(f"Expected 4D (2D) or 5D (3D) input, got {x.dim()}D")
        cls = self.cls_token.expand(t.shape[0], -1, -1)
        t = torch.cat([cls, t], dim=1)
        return t + (self.pos_embed_3d if is_3d else self.pos_embed_2d), is_3d

    def forward_features(self, x: torch.Tensor, expert_id: Optional[str] = None) -> torch.Tensor:
        x, _ = self.tokenize(x)
        for i, blk in enumerate(self.blocks):
            prompt = None
            if self.prompt_bank is not None:
                prompt = self.prompt_bank.layer(i)
            x = blk(x, expert_id=expert_id, prompt=prompt)
        x = self.norm(x)
        return x[:, 0]

    def forward(self, x: torch.Tensor, expert_id: Optional[str] = None) -> torch.Tensor:
        return self.forward_features(x, expert_id=expert_id)

    # -- adaptation variants ------------------------------------------------
    def apply_lora(self, rank: int = 8, alpha: float = 16.0) -> None:
        """Wrap the attention projections of every block with LoRA."""
        if self.adapter_kind != "lora":
            raise RuntimeError("apply_lora() requires adapter_kind='lora'")
        for blk in self.blocks:
            blk.attn.qkv = LoRALinear(blk.attn.qkv, rank, alpha)
            blk.attn.proj = LoRALinear(blk.attn.proj, rank, alpha)

    def apply_vpt(self, num_tokens: int = 10, std: float = 0.02) -> None:
        """Insert ``num_tokens`` learnable prompts at every block (VPT-Deep)."""
        if self.adapter_kind != "vpt":
            raise RuntimeError("apply_vpt() requires adapter_kind='vpt'")
        self.prompt_bank = DeepPrompts(self.depth, num_tokens, self.embed_dim, std)


# ---------------------------------------------------------------------------
# Pretrained weight loading
# ---------------------------------------------------------------------------
def _enable_hf_mirror() -> None:
    """Allow weight download through the HF mirror when huggingface.co is blocked."""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _map_timm_layout(model: VisionTransformer, sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Translate a timm-style ViT-B/16 state dict into this module's names."""
    mapped: Dict[str, torch.Tensor] = {}
    if "patch_embed.proj.weight" in sd:
        mapped["patch_embed_2d.weight"] = sd["patch_embed.proj.weight"]
        mapped["patch_embed_2d.bias"] = sd["patch_embed.proj.bias"]
    if "cls_token" in sd:
        mapped["cls_token"] = sd["cls_token"]
    if "pos_embed" in sd and sd["pos_embed"].shape[1] == model.pos_embed_2d.shape[1]:
        mapped["pos_embed_2d"] = sd["pos_embed"]
    for i in range(model.depth):
        for suffix in ("norm1.weight", "norm1.bias",
                       "attn.qkv.weight", "attn.qkv.bias",
                       "attn.proj.weight", "attn.proj.bias",
                       "norm2.weight", "norm2.bias",
                       "mlp.fc1.weight", "mlp.fc1.bias",
                       "mlp.fc2.weight", "mlp.fc2.bias"):
            key = f"blocks.{i}.{suffix}"
            if key in sd:
                mapped[key] = sd[key]
    for suffix in ("norm.weight", "norm.bias"):
        if suffix in sd:
            mapped[suffix] = sd[suffix]
    return mapped


def _apply_mapped(model: VisionTransformer, mapped: Dict[str, torch.Tensor],
                  label: str) -> int:
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    random_init = {"pos_embed_3d", "patch_embed_3d.weight", "patch_embed_3d.bias"}
    real_missing = [
        k for k in missing
        if k not in random_init and "adapter" not in k
        and "lora" not in k and "prompt" not in k
    ]
    print(f"[weights] {label}: loaded {len(mapped)} tensors "
          f"({sum(v.numel() for v in mapped.values()) / 1e6:.1f}M params); "
          f"randomly initialised: 3D tokenizer, 3D pos-embed, adapters, heads")
    if real_missing:
        print(f"[weights] WARNING: {len(real_missing)} backbone tensors left at init: "
              f"{real_missing[:5]}")
    if unexpected:
        print(f"[weights] note: {len(unexpected)} unmatched keys in checkpoint")
    return len(mapped)


def load_safetensors_weights(model: VisionTransformer, path: str) -> int:
    """Load a timm ViT-B/16 checkpoint saved as ``model.safetensors``.

    This avoids a hard dependency on ``timm``/``huggingface_hub``: the file is
    read locally with ``safetensors``, so offline / firewalled machines work.
    """
    from safetensors.torch import load_file

    print(f"[weights] safetensors: {path}")
    return _apply_mapped(model, _map_timm_layout(model, load_file(path)), "safetensors")


def load_timm_weights(model: VisionTransformer, timm_name: str,
                      cache_dir: Optional[str] = None) -> int:
    """Load an ImageNet (21k) ViT-B/16 checkpoint through the timm API."""
    _enable_hf_mirror()
    import timm  # imported lazily so the rest of the package stays importable

    print(f"[weights] timm: {timm_name}")
    ref = timm.create_model(timm_name, pretrained=True, num_classes=0,
                            cache_dir=cache_dir)
    sd = dict(ref.state_dict())
    del ref
    return _apply_mapped(model, _map_timm_layout(model, sd), timm_name)


def load_jax_npz_weights(model: VisionTransformer, npz_path: str) -> int:
    """Load the original Google ViT-B/16 ``.npz`` (JAX) checkpoint."""
    print(f"[weights] JAX npz: {npz_path}")
    w = np.load(npz_path)
    mapped: Dict[str, torch.Tensor] = {}

    def put(dst: str, arr: np.ndarray) -> None:
        mapped[dst] = torch.from_numpy(np.ascontiguousarray(arr)).float()

    if "embedding/kernel" in w:
        put("patch_embed_2d.weight", np.transpose(w["embedding/kernel"], (3, 2, 0, 1)))
        put("patch_embed_2d.bias", w["embedding/bias"])
    if "cls" in w:
        put("cls_token", w["cls"])
    if "Transformer/posembed_input/pos_embedding" in w:
        put("pos_embed_2d", w["Transformer/posembed_input/pos_embedding"])

    for i in range(model.depth):
        pfx = f"Transformer/encoderblock_{i}"
        qk = f"{pfx}/MultiHeadDotProductAttention_1"
        if f"{qk}/query/kernel" in w:
            q = w[f"{qk}/query/kernel"].reshape(model.embed_dim, -1).T
            k = w[f"{qk}/key/kernel"].reshape(model.embed_dim, -1).T
            v = w[f"{qk}/value/kernel"].reshape(model.embed_dim, -1).T
            put(f"blocks.{i}.attn.qkv.weight", np.concatenate([q, k, v]))
            qb = w[f"{qk}/query/bias"].reshape(-1)
            kb = w[f"{qk}/key/bias"].reshape(-1)
            vb = w[f"{qk}/value/bias"].reshape(-1)
            put(f"blocks.{i}.attn.qkv.bias", np.concatenate([qb, kb, vb]))
        if f"{qk}/out/kernel" in w:
            put(f"blocks.{i}.attn.proj.weight", w[f"{qk}/out/kernel"].reshape(-1, model.embed_dim).T)
            put(f"blocks.{i}.attn.proj.bias", w[f"{qk}/out/bias"])
        for ln, dst in (("LayerNorm_0", "norm1"), ("LayerNorm_2", "norm2")):
            if f"{pfx}/{ln}/scale" in w:
                put(f"blocks.{i}.{dst}.weight", w[f"{pfx}/{ln}/scale"])
                put(f"blocks.{i}.{dst}.bias", w[f"{pfx}/{ln}/bias"])
        mlp = f"{pfx}/MlpBlock_3"
        if f"{mlp}/Dense_0/kernel" in w:
            put(f"blocks.{i}.mlp.fc1.weight", w[f"{mlp}/Dense_0/kernel"].T)
            put(f"blocks.{i}.mlp.fc1.bias", w[f"{mlp}/Dense_0/bias"])
            put(f"blocks.{i}.mlp.fc2.weight", w[f"{mlp}/Dense_1/kernel"].T)
            put(f"blocks.{i}.mlp.fc2.bias", w[f"{mlp}/Dense_1/bias"])

    if "Transformer/encoder_norm/scale" in w:
        put("norm.weight", w["Transformer/encoder_norm/scale"])
        put("norm.bias", w["Transformer/encoder_norm/bias"])

    return _apply_mapped(model, mapped, "jax-npz")

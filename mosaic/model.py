"""Unified MOSAIC model: frozen ViT + MoS adapters + one head per dataset."""

from __future__ import annotations

import copy
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from .config import EXPERT_BOTTLENECKS, get_spec
from .vit import (
    VisionTransformer,
    load_jax_npz_weights,
    load_safetensors_weights,
    load_timm_weights,
)

ADAPTER_CHOICES = ("mos", "shared", "lora", "vpt", "none")

DEFAULT_TIMM_CHECKPOINT = "vit_base_patch16_224.augreg_in21k"


class MosaicModel(nn.Module):
    """One model, N tasks: shared frozen backbone, routed adapters, N heads."""

    def __init__(
        self,
        dataset_names: Sequence[str],
        adapter_kind: str = "mos",
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        bottlenecks: Optional[Dict[str, int]] = None,
        adapter_scale: float = 0.1,
        adapter_dropout: float = 0.0,
        shared_bottleneck: int = 64,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        vpt_tokens: int = 10,
        img_size_2d: int = 224,
        patch_size_2d: int = 16,
        img_size_3d: int = 64,
        patch_size_3d: int = 8,
    ) -> None:
        super().__init__()
        if adapter_kind not in ADAPTER_CHOICES:
            raise ValueError(f"adapter_kind must be one of {ADAPTER_CHOICES}")
        self.dataset_names = list(dataset_names)
        self.adapter_kind = adapter_kind
        self.embed_dim = embed_dim

        self.backbone = VisionTransformer(
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            img_size_2d=img_size_2d,
            patch_size_2d=patch_size_2d,
            img_size_3d=img_size_3d,
            patch_size_3d=patch_size_3d,
            adapter_kind=adapter_kind,
            bottlenecks=bottlenecks if bottlenecks is not None else EXPERT_BOTTLENECKS,
            adapter_scale=adapter_scale,
            adapter_dropout=adapter_dropout,
            shared_bottleneck=shared_bottleneck,
        )
        if adapter_kind == "lora":
            self.backbone.apply_lora(lora_rank, lora_alpha)
        elif adapter_kind == "vpt":
            self.backbone.apply_vpt(vpt_tokens)

        self.heads = nn.ModuleList(
            [nn.Linear(embed_dim, get_spec(n).num_classes) for n in self.dataset_names]
        )
        for head in self.heads:
            nn.init.trunc_normal_(head.weight, std=0.02)
            nn.init.zeros_(head.bias)

    # -- forward ------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        task_id: int = 0,
        expert_id: Optional[str] = None,
        return_features: bool = False,
    ):
        feats = self.backbone(x, expert_id=expert_id)
        if return_features:
            return feats
        return feats, self.heads[task_id](feats)

    # -- freezing -----------------------------------------------------------
    def freeze_backbone(self, train_3d_tokenizer: bool = True) -> None:
        """Freeze the ViT; keep adapters, heads and (optionally) the 3D tokenizer.

        The paper's parameter table counts the volumetric tokenizer and its
        positional embeddings (0.79M) as trainable, because the 3D branch is
        learned from scratch while the 2D tokenizer stays ImageNet-pretrained.
        """
        for p in self.parameters():
            p.requires_grad_(False)

        def is_trainable(name: str) -> bool:
            if name.startswith("heads."):
                return True
            if ".adapter." in name or name.startswith("heads"):
                return True
            if "lora_a" in name or "lora_b" in name:
                return True
            if name.startswith("backbone.prompt_bank"):
                return True
            if train_3d_tokenizer and (
                name.startswith("backbone.patch_embed_3d")
                or name.startswith("backbone.pos_embed_3d")
            ):
                return True
            return False

        for name, p in self.named_parameters():
            if is_trainable(name):
                p.requires_grad_(True)

    def unfreeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad_(True)

    # -- introspection ------------------------------------------------------
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def param_report(self) -> Dict[str, int]:
        """Break trainable parameters down by component (paper Tables 1-2)."""
        groups: Dict[str, int] = {}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("heads."):
                key = "heads"
            elif "expert_a" in name:
                key = "expert_A"
            elif "expert_b" in name:
                key = "expert_B"
            elif "expert_c" in name:
                key = "expert_C"
            elif ".adapter." in name:
                key = "adapter_shared"
            elif "lora_" in name:
                key = "lora"
            elif "prompt_bank" in name:
                key = "vpt_prompts"
            elif name.startswith("backbone.patch_embed_3d"):
                key = "tokenizer_3d"
            elif name.startswith("backbone.pos_embed_3d"):
                key = "pos_embed_3d"
            else:
                key = "other"
            groups[key] = groups.get(key, 0) + p.numel()
        groups["TOTAL"] = sum(v for k, v in groups.items() if k != "TOTAL")
        return groups


class EMAModel(nn.Module):
    """Exponential-moving-average teacher.

    Only *trainable* student tensors are tracked.  With ``scope="active"`` the
    update is restricted to the specialist that is currently being trained, so
    experts never contaminate each other (paper, Sec. 2.3).
    """

    def __init__(self, student: MosaicModel) -> None:
        super().__init__()
        self.module = copy.deepcopy(student)
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.module.eval()

    @property
    def config(self):
        return self.module

    def train(self, mode: bool = True):  # keep the teacher in eval mode
        super().train(False)
        self.module.eval()
        return self

    @torch.no_grad()
    def update(self, student: MosaicModel, momentum: float,
               expert_id: Optional[str] = None, scope: str = "active") -> None:
        teacher_params = dict(self.module.named_parameters())
        for name, ps in student.named_parameters():
            if not ps.requires_grad or not ps.is_floating_point():
                continue
            if scope == "active" and expert_id is not None and ".adapter.expert_" in name:
                tag = name.split(".adapter.expert_")[1][0].upper()
                if tag != expert_id:
                    continue
            pt = teacher_params.get(name)
            if pt is None:
                continue
            pt.mul_(momentum).add_(ps.detach(), alpha=1.0 - momentum)

    def forward(self, x: torch.Tensor, task_id: int = 0,
                expert_id: Optional[str] = None, return_features: bool = False):
        return self.module(x, task_id=task_id, expert_id=expert_id,
                           return_features=return_features)


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------
def build_model(dataset_names: Sequence[str], cfg: dict | None = None) -> MosaicModel:
    cfg = dict(cfg or {})
    return MosaicModel(dataset_names=dataset_names, **cfg)


def build_teacher(student: MosaicModel) -> EMAModel:
    return EMAModel(student)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def load_pretrained(model: MosaicModel, source: str, cache_dir: Optional[str] = None) -> None:
    """Load backbone weights from a local .npz/.safetensors file or a timm name."""
    low = source.lower()
    if low.endswith(".npz"):
        load_jax_npz_weights(model.backbone, source)
    elif low.endswith(".safetensors"):
        load_safetensors_weights(model.backbone, source)
    else:
        load_timm_weights(model.backbone, source, cache_dir=cache_dir)

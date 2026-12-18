"""Parameter-efficient adaptation modules.

Implemented variants
--------------------
``BottleneckAdapter``
    AdaptFormer-style parallel bottleneck: ``LN -> down -> ReLU -> up`` scaled by
    ``s`` (= 0.1).  ``up`` is zero-initialised, so the adapter output is exactly
    zero at step 0 and the frozen backbone is not perturbed (paper Eq. 1).
``MoSAdapter``
    Mixture-of-Specialists: three independently parameterised bottlenecks that
    are *deterministically* routed by the input modality tag.  One specialist is
    active per forward pass -- this structural decoupling is what prevents
    cross-modal feature entanglement.
``SharedAdapter``
    A single bottleneck shared by every dataset (joint-training baseline).
``LoRALinear`` / ``LoRAAdapter``
    Low-rank update on the attention projections (Hu et al., ICLR 2022).
``DeepPrompts``
    VPT-Deep: ``P`` learnable tokens inserted at every transformer block
    (Jia et al., ECCV 2022).
"""

from __future__ import annotations

import math
from typing import Iterable, Optional, Tuple

import torch
import torch.nn as nn

from .config import EXPERT_A, EXPERT_B, EXPERT_C, EXPERT_BOTTLENECKS


class BottleneckAdapter(nn.Module):
    """Parallel bottleneck adapter (AdaptFormer).

    ``y = s * W_up( ReLU( W_down( LN(x) ) ) )``

    The output is added to the residual stream by the caller, in parallel with
    the frozen MLP.
    """

    def __init__(
        self,
        dim: int = 768,
        bottleneck: int = 64,
        dropout: float = 0.0,
        scale: float = 0.1,
    ) -> None:
        super().__init__()
        self.scale = float(scale)
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, bottleneck)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck, dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        # Zero-init the projection so the adapters start as an exact identity
        # branch (same trick as LoRA's B matrix, keeps early training stable).
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.down(self.norm(x))
        h = self.up(self.drop(self.act(h)))
        return h * self.scale


class MoSAdapter(nn.Module):
    """Mixture-of-Specialists adapter with explicit, deterministic routing."""

    def __init__(
        self,
        dim: int = 768,
        bottlenecks: Optional[dict] = None,
        dropout: float = 0.0,
        scale: float = 0.1,
    ) -> None:
        super().__init__()
        b = dict(EXPERT_BOTTLENECKS if bottlenecks is None else bottlenecks)
        self.bottleneck_a = b[EXPERT_A]
        self.bottleneck_b = b[EXPERT_B]
        self.bottleneck_c = b[EXPERT_C]
        self.expert_a = BottleneckAdapter(dim, self.bottleneck_a, dropout, scale)
        self.expert_b = BottleneckAdapter(dim, self.bottleneck_b, dropout, scale)
        self.expert_c = BottleneckAdapter(dim, self.bottleneck_c, dropout, scale)

    def expert(self, expert_id: str) -> BottleneckAdapter:
        if expert_id == EXPERT_A:
            return self.expert_a
        if expert_id == EXPERT_B:
            return self.expert_b
        if expert_id == EXPERT_C:
            return self.expert_c
        raise ValueError(f"Unknown expert id {expert_id!r}; expected 'A', 'B' or 'C'")

    def forward(self, x: torch.Tensor, expert_id: str = EXPERT_A) -> torch.Tensor:
        return self.expert(expert_id)(x)

    def named_experts(self) -> Iterable[Tuple[str, BottleneckAdapter]]:
        yield EXPERT_A, self.expert_a
        yield EXPERT_B, self.expert_b
        yield EXPERT_C, self.expert_c


class SharedAdapter(nn.Module):
    """Single bottleneck used for every dataset (joint / single-task baselines)."""

    def __init__(self, dim: int = 768, bottleneck: int = 64,
                 dropout: float = 0.0, scale: float = 0.1) -> None:
        super().__init__()
        self.adapter = BottleneckAdapter(dim, bottleneck, dropout, scale)

    def forward(self, x: torch.Tensor, expert_id: Optional[str] = None) -> torch.Tensor:
        return self.adapter(x)


class LoRALinear(nn.Module):
    """``y = W_frozen x + (alpha / r) * B A x`` with ``A`` random and ``B`` zero."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / rank
        self.lora_a = nn.Parameter(torch.zeros(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        # lora_b stays zero -> the update is exactly 0 at initialisation.

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x @ self.lora_a.t() @ self.lora_b.t()) * self.scaling


class DeepPrompts(nn.Module):
    """VPT-Deep prompt bank: ``P`` tokens per transformer block."""

    def __init__(self, num_layers: int, num_tokens: int, dim: int, std: float = 0.02) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.prompts = nn.Parameter(torch.empty(num_layers, num_tokens, dim))
        nn.init.trunc_normal_(self.prompts, std=std)

    def layer(self, index: int) -> torch.Tensor:
        return self.prompts[index]

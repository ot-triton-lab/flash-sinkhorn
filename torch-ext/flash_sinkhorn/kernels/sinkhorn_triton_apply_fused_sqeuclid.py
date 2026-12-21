"""Compatibility entry point for ordered two-kernel Schur products."""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from ._schur import TransportPlan, schur_diagonals


def fused_schur_matvec_sqeuclid(
    x: torch.Tensor,
    y: torch.Tensor,
    f: torch.Tensor,
    g: torch.Tensor,
    z: torch.Tensor,
    diag_x: torch.Tensor,
    denom: torch.Tensor,
    *,
    eps: float,
    cost_scale: float = 1.,
    x2: Optional[torch.Tensor] = None,
    y2: Optional[torch.Tensor] = None,
    piz_buffer: Optional[torch.Tensor] = None,
    block_m: int = 64,
    block_n: int = 64,
    block_k: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
    use_exp2: bool = True,
    allow_tf32: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply D_y - P.T D_x^-1 P using the CUDA stream as the phase barrier.

    An ordinary grid has no guarantee that all blocks can run concurrently.
    The two plan applications must therefore be separate launches.
    """
    plan = TransportPlan(
        x, y, f, g, eps=eps, cost_scale=cost_scale, x2=x2, y2=y2,
        allow_tf32=allow_tf32, use_exp2=use_exp2, block_m=block_m, block_n=block_n,
        block_k=block_k, num_warps=num_warps, num_stages=num_stages,
    )
    diag_x, denom = schur_diagonals(diag_x, denom)
    z = z.float()
    piz = plan.apply(z, 1)
    out = denom * z - plan.apply(piz / diag_x, 0)
    if piz_buffer is not None:
        piz = piz_buffer.copy_(piz)
    return out, piz

"""Transport operators for the Schur complement of the potential system."""

from __future__ import annotations

import math
from functools import lru_cache

import torch

from ..cg import CGInfo
from .apply_flash import apply_plan_mat_flashstyle, apply_plan_vec_flashstyle
from .apply_ott import mat5_sqeuclid


class TransportPlan:
    """An OTT plan. Only the dense backend materializes its entries.

    The input potentials already include eps * log(weight). Subtract the
    squared norms once and pass zero additional log weights to FlashStyle.
    """

    def __init__(self, x, y, f, g, *, eps, cost_scale=1., x2=None, y2=None,
                 dense=False, allow_tf32=False, use_exp2=True, autotune=True,
                 block_m=None, block_n=None, block_k=None, num_warps=4, num_stages=2):
        if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or min(*x.shape, len(y)) == 0:
            raise ValueError("Expected nonempty clouds with a common feature dimension.")
        if f.shape != (len(x),) or g.shape != (len(y),):
            raise ValueError("Expected one OTT potential per point.")
        if not dense and not x.is_cuda:
            raise ValueError("Streaming plan application requires CUDA.")
        if any(t.device != x.device for t in (y, f, g)):
            raise ValueError("Clouds and potentials must share a device.")
        if not math.isfinite(cost_scale) or cost_scale <= 0:
            raise ValueError("cost_scale must be finite and positive.")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be finite and positive.")
        self.f, self.g = f.float().contiguous(), g.float().contiguous()
        # Zero-weight points are represented by -inf in the OTT convention.
        self.active_x, self.active_y = ~torch.isneginf(self.f), ~torch.isneginf(self.g)
        self.eps, self.cost_scale = float(eps), float(cost_scale)
        # Mask before multiplication. An inactive point can otherwise
        # overflow a dot product, even though its eventual weight is zero.
        self.x = x.float().masked_fill(~self.active_x[:, None], 0.)
        self.y = y.float().masked_fill(~self.active_y[:, None], 0.)
        if (x2 is not None and x2.shape != self.f.shape) or (y2 is not None and y2.shape != self.g.shape):
            raise ValueError("Expected one squared norm per point.")
        self.x2 = self.x.square().sum(1) if x2 is None else x2.float().masked_fill(~self.active_x, 0.)
        self.y2 = self.y.square().sum(1) if y2 is None else y2.float().masked_fill(~self.active_y, 0.)
        self.f_shift = self.f - cost_scale * self.x2
        self.g_shift = self.g - cost_scale * self.y2
        self.log_a, self.log_b = torch.zeros_like(self.f), torch.zeros_like(self.g)
        self.options = dict(eps=self.eps, cost_scale=self.cost_scale,
                            allow_tf32=allow_tf32, use_exp2=use_exp2,
                            num_warps=num_warps, num_stages=num_stages)
        self.blocks = {k: v for k, v in dict(block_m=block_m, block_n=block_n, block_k=block_k).items()
                       if v is not None}
        self.autotune = autotune
        self.P = None
        if dense:
            if x.is_cuda and not allow_tf32 and torch.backends.cuda.matmul.allow_tf32:
                raise ValueError("Dense FP32 HVP requires torch.backends.cuda.matmul.allow_tf32=False.")
            logits = self.x @ self.y.T
            logits.mul_(2 * cost_scale).add_(self.f_shift[:, None]).add_(self.g_shift[None, :])
            self.P = logits.div_(self.eps).exp_()

    def apply(self, v, axis, scale=None):
        if self.P is not None:
            if scale is not None:
                v = v * scale[:, None]
            return (self.P if axis == 1 else self.P.T) @ v
        args = (self.x, self.y, self.f_shift, self.g_shift, self.log_a, self.log_b, v)
        if v.ndim == 1:
            return apply_plan_vec_flashstyle(*args, axis=axis, **self.options, **self.blocks)
        return apply_plan_mat_flashstyle(*args, axis=axis, scale=scale, autotune=self.autotune,
                                         **self.options, **self.blocks)

    def mat5(self, direction):
        if self.P is not None:
            return (-4 * self.cost_scale ** 2 / self.eps) * ((self.P * (direction @ self.y.T)) @ self.y)
        return mat5_sqeuclid(self.x, self.y, self.f, self.g, direction, x2=self.x2, y2=self.y2,
                            autotune=self.autotune, **self.options, **self.blocks)

    def coupling(self, z, diag_x):
        return self.apply(self.apply(z, 1) / diag_x, 0)


def schur_diagonals(diag_x, denom):
    """Prepare FP32 diagonals once for callers that supply their own marginals."""
    diag_x = diag_x.float()
    # A massless row contributes zero. Use a unit pivot to avoid 0/0
    # while leaving every positive diagonal unchanged.
    return diag_x.masked_fill(diag_x == 0, 1.), denom.float()


def _cg_steps(matvec, count, tol_sq, x, r, p, rr, active, iters, failure):
    """Freeze inactive lanes immediately, including inside a compiled chunk."""
    for _ in range(count):
        Ap = matvec(p)
        curvature = p @ Ap
        finite = torch.isfinite(curvature) & torch.isfinite(rr)
        valid = active & finite & (curvature > 0)
        failure = torch.where(active & ~valid, torch.where(finite, 1, 2), failure)
        alpha = rr / torch.where(valid, curvature, 1.)
        x = torch.where(valid, x + alpha * p, x)
        r = torch.where(valid, r - alpha * Ap, r)
        iters = iters + valid
        next_rr = r @ r
        active = valid & (next_rr > tol_sq)
        beta = next_rr / torch.where(active, rr, 1.)
        p = torch.where(active, r + beta * p, 0.)
        rr = next_rr
    return x, r, p, rr, active, iters, failure


@lru_cache(maxsize=1)
def _compiled_steps():
    # Use bounded chunks so compilation cost is independent of max_iter.
    return torch.compile(_cg_steps)


def device_cg(matvec, rhs, *, x0=None, max_iter=100, rtol=1e-6, atol=1e-6, compile_steps=False):
    """Unpreconditioned CG with up to five device updates per host check."""
    x = torch.zeros_like(rhs) if x0 is None else x0.clone()
    r = rhs.clone() if x0 is None else rhs - matvec(x)
    init = float(r.norm())
    tol = max(atol, rtol * init)
    if not math.isfinite(init):
        return x, CGInfo(False, 0, init, init, "nonfinite residual")
    if init <= tol:
        return x, CGInfo(True, 0, init, init)
    steps = _compiled_steps() if compile_steps else _cg_steps
    iters = torch.zeros((), dtype=torch.int64, device=rhs.device)
    failure = torch.zeros_like(iters)
    p, rr = r.clone(), r @ r
    active = rr > tol ** 2
    for start in range(0, max_iter, 5):
        x, r, p, rr, active, iters, failure = steps(
            matvec, min(5, max_iter - start), tol ** 2, x, r, p, rr, active, iters, failure
        )
        if not bool(active):
            break
    residual = float((rhs - matvec(x)).norm())
    reason = ("", "nonpositive curvature", "nonfinite curvature")[int(failure)]
    if not math.isfinite(residual):
        reason = "nonfinite residual"
    return x, CGInfo(not reason and residual <= tol, int(iters), residual, init, reason)

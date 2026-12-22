"""Damped Newton refinement of balanced Sinkhorn potentials, in FP64 over all pairs.

Each step balances the rows, solves the shifted Schur system
``(D_c - P^T D_a^-1 P + omega D_b) dg = eps (b - c)`` by preconditioned CG and
accepts a trial only after Armijo ascent within FP64 rounding and strict marginal decrease.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

from .kernels._topk import FP64Plan, fits_in_memory, solve_target

__all__ = ["NewtonInfo", "sinkhorn_newton"]

FORCING = .03
ARMIJO = 1e-4
TRIALS = 20
MAX_CG = 250
SHIFT_START, SHIFT_MIN, SHIFT_MAX, SHIFT_FAIL = 1e-4, 1e-9, 1., 5.


@dataclass(frozen=True)
class NewtonInfo:
    """Outcome of ``sinkhorn_newton``.

    marginal_l1 is the larger of the two marginal L1 errors of the returned
    potentials, recomputed in FP64 over all pairs with weights normalized to
    sum to one. steps counts accepted Newton steps, cg_iters all inner
    iterations, rejected the steps that raised the shift omega instead, and
    topk_fallbacks the setups that fell back to diagonal or identity scaling.
    Requested Jacobi scaling and topk=1 do not count as fallbacks.
    reason is empty on success.
    """
    converged: bool
    marginal_l1: float
    steps: int
    cg_iters: int
    rejected: int
    omega: float
    topk_fallbacks: int = 0
    reason: str = ""


class _Point:
    """Row-balanced plan at g with source potentials and column sums."""

    def __init__(self, x, y, a, b, g, eps, cost_scale, store):
        self.g, log_b = g, b.log()
        n, m = len(x), len(y)
        step = max(1, FP64Plan._TILE_ENTRIES // m)
        x2, y2 = cost_scale * x.square().sum(1), cost_scale * y.square().sum(1)
        bias = (g - y2) / eps + log_b
        f, log_c = torch.empty_like(a), torch.full_like(b, -torch.inf)
        P = x.new_empty((n, m)) if store else None
        for start in range(0, n, step):
            i = slice(start, start + step)
            logits = (x[i] @ y.T).mul_(2 * cost_scale / eps).add_(bias).sub_(x2[i, None] / eps)
            norm = torch.logsumexp(logits, 1)
            f[i] = -eps * norm
            logits.sub_(norm[:, None]).add_(a[i].log()[:, None])
            log_c = torch.logaddexp(log_c, torch.logsumexp(logits, 0))
            if store:
                P[i] = logits.exp_()
        self.f, self.log_c, self.c, self.P = f, log_c, log_c.exp(), P
        self.r = b - self.c
        finite = torch.isfinite(f).all() & torch.isfinite(g).all()
        self.error = float(self.r.abs().sum().masked_fill(~finite, torch.inf))

    def plan(self, x, y, a, b, eps, cost_scale):
        return FP64Plan(x, y, self.f + eps * a.log(), self.g + eps * b.log(),
                        eps=eps, cost_scale=cost_scale, cache=False, P=self.P)


def _normalize(w):
    total = w.sum()
    if not bool(torch.isfinite(w).all() & (w >= 0).all() & (total > 0)):
        raise ValueError("Weights must be finite, nonnegative and not all zero.")
    if not bool(torch.isfinite(total)):
        w = w / w.max()
        total = w.sum()
    return w / total


def _cost_tiles(x, y, cost_scale):
    """Costs from coordinate differences of the original clouds, in whole-row blocks."""
    # Move a power of two into the coordinates before squaring for extreme scales.
    scale = math.ldexp(1., math.frexp(cost_scale)[1] // 2)
    factor = cost_scale / scale / scale
    x, y = x * scale, y * scale
    step = max(1, FP64Plan._TILE_ENTRIES // len(y))
    for start in range(0, len(x), step):
        i = slice(start, start + step)
        dist = torch.cdist(x[i], y, compute_mode="donot_use_mm_for_euclid_dist")
        yield i, slice(None), dist.square_().mul_(factor)


def _all_pairs_l1(x, y, a, b, f, g, eps, cost_scale):
    """Check the returned standard potentials on the positive support."""
    rows, cols = torch.zeros_like(a), torch.zeros_like(b)
    la, lb = a.log(), b.log()
    for i, j, cost in _cost_tiles(x, y, cost_scale):
        u, v = f[i, None], g[None, j]
        # TwoSum retains a small addend when the other nearly cancels C.
        s = u + v
        z = s - u
        low = (u - (s - z)) + (v - z)
        logp = (s - cost).add_(low).div_(eps)
        p = logp.add_(la[i, None]).add_(lb[None, j]).exp_()
        rows[i] += p.sum(1)
        cols[j] += p.sum(0)
    return float(torch.maximum((rows - a).abs().sum(), (cols - b).abs().sum()))


def _c_transform(x, y, w, h, eps, cost_scale):
    """Accumulate log-sum-exp in cost units on the inactive rows of x."""
    value = x.new_full((len(x),), -torch.inf)
    logw = w.log()
    for i, j, cost in _cost_tiles(x, y, cost_scale):
        v = h[None, j] - cost
        ref = torch.maximum(value[i], v.amax(1))
        ref = torch.where(torch.isfinite(ref), ref, 0.)
        block = torch.logsumexp((v - ref[:, None]) / eps + logw[j], 1)
        value[i] = ref + eps * torch.logaddexp((value[i] - ref) / eps, block)
    return -value


@torch.no_grad()
def sinkhorn_newton(
    x: torch.Tensor,
    y: torch.Tensor,
    a: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
    *,
    eps: float,
    cost_scale: float = 1.0,
    g_init: Optional[torch.Tensor] = None,
    sweeps: int = 5,
    tol: float = 1e-6,
    max_steps: int = 60,
    preconditioner: str = "topk",
    topk: int = 40,
) -> Tuple[torch.Tensor, torch.Tensor, NewtonInfo]:
    """Refine balanced OT potentials to a small marginal error with Newton steps.

    Returns FP64 potentials ``(f, g, info)`` in the GeomLoss convention,
    ``P = a * exp((f + g - C) / eps) * b`` with ``C = cost_scale * ||x - y||^2``.

    Parameters
    ----------
    g_init : torch.Tensor, optional
        Starting target potential, for example from ``SamplesLoss(potentials=True)``.
        Newton is a local method. At small eps start it from Sinkhorn potentials.
    sweeps : int
        Ordinary Sinkhorn sweeps before Newton. They run from zero without g_init.
    tol : float
        Largest accepted marginal L1 error, checked over all pairs.
    max_steps : int
        Budget of accepted steps, independent of the initial sweeps and retries.
    preconditioner : str
        "topk" or "jacobi" for the inner conjugate gradients.
    topk : int
        Entries kept per plan row by "topk".

    Notes
    -----
    The plan uses separately normalized weights. Zero-mass points receive the
    c-transform from the opposite active support. Outputs are detached. The solver
    stores up to two ``n x m`` FP64 plans when they take at most half of the free GPU
    memory and otherwise re-evaluates the plan in every inner iteration.
    """
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or min(*x.shape, len(y)) == 0:
        raise ValueError("Expected nonempty clouds with a common feature dimension.")
    if preconditioner not in ("topk", "jacobi") or int(topk) < 1:
        raise ValueError("Use topk or jacobi with a positive topk.")
    if not all(math.isfinite(v) and v > 0 for v in (eps, cost_scale, tol)) or sweeps < 0 or max_steps < 0:
        raise ValueError("eps, cost_scale and tol must be positive, sweeps and max_steps nonnegative.")
    n, m = len(x), len(y)
    a = x.new_ones(n) if a is None else a
    b = x.new_ones(m) if b is None else b
    if a.shape != (n,) or b.shape != (m,) or (g_init is not None and g_init.shape != (m,)):
        raise ValueError("Expected one weight and one potential per point.")
    X, Y, a, b = (t.detach().double() for t in (x, y, a, b))
    a, b = _normalize(a), _normalize(b)
    keep_x, keep_y = a > 0, b > 0
    xa, ya, wa, wb = X[keep_x], Y[keep_y], a[keep_x], b[keep_y]
    # Use the original coordinates for verification and zero-mass extensions.
    center = .5 * (wa @ xa) + .5 * (wb @ ya)
    xs, ys = xa - center, ya - center
    store = fits_in_memory(x.device, len(xs) * len(ys), copies=2)

    def at(g):
        return _Point(xs, ys, wa, wb, g, eps, cost_scale, store)

    def check(p):
        return _all_pairs_l1(xa, ya, wa, wb, p.f, p.g, eps, cost_scale)

    point = at(torch.zeros_like(wb) if g_init is None else g_init.detach().double()[keep_y])
    for _ in range(sweeps):
        if not math.isfinite(point.error) or point.error <= tol:
            break
        point = at(point.g + eps * (wb.log() - point.log_c))

    omega, steps, inner, rejected, fallbacks, reason = SHIFT_START, 0, 0, 0, 0, ""
    if not math.isfinite(point.error):
        reason = "nonfinite starting point"
    verified = None
    while not reason:
        if point.error <= tol:
            if verified is None:
                verified = check(point)
            if math.isfinite(verified) and verified <= tol:
                break
            if point.error == 0 or steps >= max_steps or not math.isfinite(verified):
                reason = "final check"
                break
        if steps >= max_steps:
            reason = "step limit"
            break
        # solve_target removes the sqrt(wb) component before unscaling.
        step, cg, pre = solve_target(point.plan(xs, ys, wa, wb, eps, cost_scale), wa, point.c, wb, omega,
                                     eps * point.r, k=topk if preconditioner == "topk" else 1,
                                     max_iter=MAX_CG, rtol=FORCING)
        inner += cg.cg_iters
        fallbacks += bool(pre.fallback)
        accepted, trial = False, None
        slope = float(point.r @ step) if cg.cg_converged else 0.
        # Near convergence the ascent is below the rounding of the dual value.
        noise = 16 * torch.finfo(step.dtype).eps * float(wa @ point.f.abs() + wb @ point.g.abs() + eps)
        for halvings in range(TRIALS if math.isfinite(slope) and slope > 0 else 0):
            t = .5 ** halvings
            trial = None  # release a rejected plan before building the next
            trial = at(point.g + t * step)
            ascent = float(wa @ (trial.f - point.f) + wb @ (trial.g - point.g))
            if (trial.error < point.error and math.isfinite(ascent) and math.isfinite(noise)
                    and ascent >= ARMIJO * t * slope - noise):
                accepted = True
                break
        if accepted:
            point, verified, steps = trial, None, steps + 1
            updated = omega / 2 if halvings == 0 else 2 * omega
            omega = min(SHIFT_MAX, max(SHIFT_MIN, updated))
        else:
            rejected += 1
            omega *= 4
            if omega > SHIFT_FAIL:
                reason = "no acceptable step"

    # Zero-weight points receive the c-transform of the active potentials.
    f, g = torch.empty_like(a), torch.empty_like(b)
    f[keep_x], g[keep_y] = point.f, point.g
    if len(wa) < n:
        f[~keep_x] = _c_transform(X[~keep_x], ya, wb, point.g, eps, cost_scale)
    if len(wb) < m:
        g[~keep_y] = _c_transform(Y[~keep_y], xa, wa, point.f, eps, cost_scale)
    error = check(point) if verified is None else verified
    finite = bool(torch.isfinite(f).all() & torch.isfinite(g).all())
    if not reason and not (finite and error <= tol):
        reason = "final check"
    return f, g, NewtonInfo(not reason, error, steps, inner, rejected, omega, fallbacks, reason)

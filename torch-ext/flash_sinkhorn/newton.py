"""Damped Newton refinement of balanced Sinkhorn potentials, in FP64 over all pairs.

Each step balances the rows, solves the shifted Schur system
``(D_c - P^T D_a^-1 P + omega D_b) dg = eps (b - c)`` by preconditioned CG and
accepts a trial only after Armijo ascent within FP64 rounding and strict marginal decrease.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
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


class _NewtonPlan(FP64Plan):
    """Reuse the row normalization that produced the current column sums."""

    def __init__(self, point, x, y, eps, cost_scale):
        super().__init__(x, y, point.f, point.g, eps=eps, cost_scale=cost_scale,
                         cache=False, P=point.P)
        self.point = point

    def tiles(self):
        if self.P is not None:
            yield from super().tiles()
            return
        for i, logp in self.point.log_rows(self.x, self.y):
            yield i, slice(None), logp.exp_()


class _Point:
    """Row-balanced plan at g with source potentials and column sums."""

    def __init__(self, x, y, a, b, g, eps, cost_scale, store):
        n, m = len(x), len(y)
        self.g = g
        self.dot_scale = 2 * cost_scale / eps
        self.x2 = cost_scale * x.square().sum(1) / eps
        self.y2 = cost_scale * y.square().sum(1) / eps
        self.bias = g / eps
        self.log_b = b.log()
        self.log_a = a.log()
        self.peak, self.norm = torch.empty_like(a), torch.empty_like(a)
        log_c = torch.full_like(b, -torch.inf)
        self.P = x.new_empty((n, m)) if store else None
        for i, logp in self.log_rows(x, y, initialize=True):
            log_c = torch.logaddexp(log_c, torch.logsumexp(logp, 0))
            if store:
                self.P[i] = logp.exp_()
        self.f = -eps * (self.peak + self.norm)
        self.log_c, self.c = log_c, log_c.exp()
        self.r = b - self.c
        finite = torch.isfinite(self.f).all() & torch.isfinite(g).all()
        self.error = float(self.r.abs().sum().masked_fill(~finite, torch.inf))

    def log_rows(self, x, y, *, initialize=False):
        step = max(1, FP64Plan._TILE_ENTRIES // len(y))
        for start in range(0, len(x), step):
            i = slice(start, start + step)
            logits = (x[i] @ y.T).mul_(self.dot_scale).sub_(self.y2).sub_(self.x2[i, None]).add_(self.bias)
            # Subtract the peak and the small log normalizer separately.
            if initialize:
                self.peak[i] = logits.amax(1)
            logits.sub_(self.peak[i, None]).add_(self.log_b)
            if initialize:
                self.norm[i] = torch.logsumexp(logits, 1)
            yield i, logits.sub_(self.norm[i, None]).add_(self.log_a[i, None])

    def plan(self, x, y, a, b, eps, cost_scale):
        return _NewtonPlan(self, x, y, eps, cost_scale)


def _normalize(w):
    total = w.sum()
    if not bool(torch.isfinite(w).all() & (w >= 0).all() & (total > 0)):
        raise ValueError("Weights must be finite, nonnegative and not all zero.")
    if not bool(torch.isfinite(total)):
        w = w / w.max()
        total = w.sum()
    return w / total


def _split_scale(cost_scale):
    # scale**2 <= cost_scale, with a remaining factor in [1, 4).
    scale = math.ldexp(1., (math.frexp(cost_scale)[1] - 1) // 2)
    return scale, cost_scale / scale / scale


def _sum_squares(delta):
    """Compensate the reduction of nonnegative FP64 squares, reusing delta."""
    squares = delta.square_()
    total = squares.sum(-1)
    if squares.shape[-1] <= 2:
        return total
    # FastTwoSum with a common, larger addend. The high parts are on
    # one grid and sum exactly. Accumulate the small remainders separately.
    safe = total < torch.finfo(total.dtype).max / 4
    offset = torch.where(safe, 2 * total, 0.)[..., None]
    high = (squares + offset).sub_(offset)
    low = squares.sub_(high)
    return torch.where(safe, high.sum(-1) + low.sum(-1), total)


def _cost_rounding(x, y, eps, cost_scale):
    """Estimate the maximum exponent error, allowing for subtraction and products."""
    spread = torch.maximum(x.amax(0), y.amax(0)) - torch.minimum(x.amin(0), y.amin(0))
    scale, factor = _split_scale(cost_scale)
    # As in _cost_tiles, apply the power of two before squaring. Include eps
    # before the square too, so small squared spreads do not spuriously vanish.
    exponent = float(spread.mul_(scale).div_(math.sqrt(eps)).square_().sum()) * factor
    return (x.shape[1] + 4) * (torch.finfo(x.dtype).eps / 2) * exponent


def _improves(a, b, start, end, error, eps):
    """Whether the end potentials certainly have a smaller marginal error than the start.

    If both errors were at most E, the plan masses would differ by at most 2 E. Since
    exp(t) >= 1 + t, the dual gain would then be at most E (2 eps + max|df| + max|dg|).
    The allowance covers rounding in the two sums of the gain.
    """
    df, dg = end[0] - start[0], end[1] - start[1]
    size = float(a @ (end[0].abs() + start[0].abs()) + b @ (end[1].abs() + start[1].abs()))
    slack = (len(a) + len(b)) * torch.finfo(a.dtype).eps * size
    bound = error * (2 * eps + float(df.abs().amax()) + float(dg.abs().amax()))
    return float(a @ df + b @ dg) - slack > 1.01 * bound


def _cost_tiles(x, y, cost_scale, compensate=True):
    """Sum squared differences directly, bounding the feature workspace."""
    compensate = compensate and x.shape[1] > 2
    scale, factor = _split_scale(cost_scale)
    if scale < 1.:
        x, y, scale = x * scale, y * scale, 1.
    # The compensated reduction uses a second feature tensor.
    pairs = max(1, min(FP64Plan._TILE_ENTRIES, (1 if compensate else 2) * FP64Plan._TILE_ENTRIES // x.shape[1]))
    cols = min(len(y), pairs)
    rows = pairs // cols
    for start in range(0, len(x), rows):
        i = slice(start, start + rows)
        for offset in range(0, len(y), cols):
            j = slice(offset, offset + cols)
            delta = x[i, None] - y[None, j]
            if scale != 1.:
                delta.mul_(scale)
            cost = (_sum_squares(delta) if compensate else delta.square_().sum(-1)).mul_(factor)
            del delta
            yield i, j, cost


def _all_pairs_l1(x, y, a, b, f, g, eps, cost_scale, compensate=True):
    """Check the returned standard potentials on the positive support."""
    rows, cols = torch.zeros_like(a), torch.zeros_like(b)
    la, lb = a.log(), b.log()
    for i, j, cost in _cost_tiles(x, y, cost_scale, compensate):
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


def _prepare_balanced(x, y, a, b, g_init):
    """Normalize balanced weights and select their positive supports."""
    if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or min(*x.shape, len(y)) == 0:
        raise ValueError("Expected nonempty clouds with a common feature dimension.")
    n, m = len(x), len(y)
    a = x.new_ones(n) if a is None else a
    b = x.new_ones(m) if b is None else b
    if a.shape != (n,) or b.shape != (m,) or (g_init is not None and g_init.shape != (m,)):
        raise ValueError("Expected one weight and one potential per point.")
    X, Y, a, b = (t.detach().double() for t in (x, y, a, b))
    a, b = _normalize(a), _normalize(b)
    keep_x, keep_y = a > 0, b > 0
    return X, Y, a, b, keep_x, keep_y


def _scaled_geometry(xa, ya, wa, wb, cost_scale):
    """Center the active coordinates, keeping the originals for verification."""
    scale, factor = _split_scale(cost_scale)
    xs, ys = (xa * scale, ya * scale) if scale < 1. else (xa, ya)
    center = .5 * (wa @ xs) + .5 * (wb @ ys)
    xs, ys = xs - center, ys - center
    if scale > 1.:
        xs, ys = xs * scale, ys * scale
    return xs, ys, factor


def _extend_potentials(X, Y, a, b, keep_x, keep_y, active_f, active_g, eps, cost_scale):
    # Zero-weight points receive the c-transform of the active potentials.
    f, g = torch.empty_like(a), torch.empty_like(b)
    f[keep_x], g[keep_y] = active_f, active_g
    if len(active_f) < len(X):
        f[~keep_x] = _c_transform(X[~keep_x], Y[keep_y], b[keep_y], active_g, eps, cost_scale)
    if len(active_g) < len(Y):
        g[~keep_y] = _c_transform(Y[~keep_y], X[keep_x], a[keep_x], active_f, eps, cost_scale)
    return f, g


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
    compare_warm_start: bool = False,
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
    compare_warm_start : bool
        With positive weights, accept a verified solution meeting tol by
        default. Set True to prefer a more accurate starting point even
        on success. Both modes retain the comparison on failure or when
        zero-weight points require extension. Ignored without g_init.

    Notes
    -----
    The plan uses separately normalized weights. Zero-mass points receive the
    c-transform from the opposite active support. Outputs are detached. The solver
    stores up to two ``n x m`` FP64 plans when they take at most half of the free GPU
    memory and otherwise re-evaluates the plan in every inner iteration.
    """
    if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (sweeps, max_steps, topk)):
        raise ValueError("sweeps, max_steps and topk must be integers.")
    if not isinstance(compare_warm_start, bool):
        raise ValueError("compare_warm_start must be a bool.")
    if preconditioner not in ("topk", "jacobi") or topk < 1:
        raise ValueError("Use topk or jacobi with a positive topk.")
    if not all(math.isfinite(v) and v > 0 for v in (eps, cost_scale, tol)) or sweeps < 0 or max_steps < 0:
        raise ValueError("eps, cost_scale and tol must be positive, sweeps and max_steps nonnegative.")
    X, Y, a, b, keep_x, keep_y = _prepare_balanced(x, y, a, b, g_init)
    xa, ya, wa, wb = X[keep_x], Y[keep_y], a[keep_x], b[keep_y]
    xs, ys, factor = _scaled_geometry(xa, ya, wa, wb, cost_scale)
    store = fits_in_memory(x.device, len(xs) * len(ys), copies=2)

    def at(g):
        return _Point(xs, ys, wa, wb, g, eps, factor, store)

    rounding = _cost_rounding(xa, ya, eps, cost_scale)
    compensate = xa.shape[1] <= 2 or not math.isfinite(rounding) or rounding > math.log1p(.01 * tol)
    uncertainty = 0. if compensate else math.expm1(rounding)

    def check(f, g, *, force=False):
        error = _all_pairs_l1(xa, ya, wa, wb, f, g, eps, cost_scale, compensate or force)
        # A small exponent error can still reverse a borderline stopping test.
        if not (compensate or force) and abs(error - tol) <= (1 + error) * uncertainty:
            error = _all_pairs_l1(xa, ya, wa, wb, f, g, eps, cost_scale, True)
        return error

    point = at(torch.zeros_like(wb) if g_init is None else g_init.detach().double()[keep_y])
    # Preserve only the two vectors, so a warm start never pins a plan.
    warm = (point.f, point.g) if g_init is not None else None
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
                verified = check(point.f, point.g)
            if math.isfinite(verified) and verified <= tol:
                break
            if point.error == 0 or steps >= max_steps or not math.isfinite(verified):
                reason = "final check"
                break
        if steps >= max_steps:
            reason = "step limit"
            break
        # solve_target removes the sqrt(wb) component before unscaling.
        step, cg, pre = solve_target(point.plan(xs, ys, wa, wb, eps, factor), wa, point.c, wb, omega,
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

    error = check(point.f, point.g) if verified is None else verified
    active_f, active_g = point.f, point.g
    changed = warm is not None and active_g is not warm[1]
    if changed and error == 0. and not compensate:
        error = check(active_f, active_g, force=True)
    # A c-transform at an inactive point can still overflow after the active
    # solve passes. Preserve the fallback there without extending both plans.
    full_support = len(wa) == len(a) and len(wb) == len(b)
    verified_success = not reason and error <= tol and full_support
    compare = changed and (compare_warm_start or not verified_success)
    if compare and error != 0. and (compensate or not _improves(
            wa, wb, warm, (active_f, active_g), error + (1 + error) * uncertainty, eps)):
        start_error = check(*warm)
        if (not compensate and math.isfinite(start_error + error)
                and abs(start_error - error) <= (2 + start_error + error) * uncertainty):
            start_error = check(*warm, force=True)
            error = check(active_f, active_g, force=True)
        if math.isfinite(start_error) and (not math.isfinite(error) or start_error < error):
            active_f, active_g = warm
            error = start_error
            if error <= tol:
                reason = ""

    f, g = _extend_potentials(X, Y, a, b, keep_x, keep_y, active_f, active_g, eps, cost_scale)
    finite = bool(torch.isfinite(f).all() & torch.isfinite(g).all())
    if not reason and not (finite and error <= tol):
        reason = "final check"
    return f, g, NewtonInfo(not reason, error, steps, inner, rejected, omega, fallbacks, reason)

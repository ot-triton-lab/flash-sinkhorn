"""Acc-Sinkhorn for balanced EOT with squared Euclidean costs.

Chen and Xu, Accelerating Sinkhorn for Entropy-Regularized Optimal Transport,
Algorithms 3.1 and 3.2 (arXiv:2605.30267v5). The paper's variable v absorbs
log(b). All public inputs and outputs use the SamplesLoss convention instead.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import Optional, Tuple

import torch

from .kernels._topk import FP64Plan, fits_in_memory
from .newton import _all_pairs_l1, _cost_rounding, _extend_potentials, _prepare_balanced, _scaled_geometry

__all__ = ["AccSinkhornInfo", "sinkhorn_accelerated"]

_SIGMA = 1. / (1. + math.sqrt(2.))


@dataclass(frozen=True)
class AccSinkhornInfo:
    """Diagnostics for the returned potentials. Each restart counts as one iteration."""

    converged: bool
    marginal_l1: float
    iterations: int
    restarts: int
    stages: int
    reason: str = ""


def _center(v):
    return v - v.mean()


@dataclass
class _Rows:
    v: torch.Tensor
    peak: torch.Tensor
    norm: torch.Tensor
    log_z: Optional[torch.Tensor] = None
    log_c: Optional[torch.Tensor] = None
    ratio: Optional[torch.Tensor] = None


class _Kernel:
    """Compute row normalizers and column masses without storing successive plans."""

    def __init__(self, x, y, a, eps, cost_scale, cache):
        self.x, self.y, self.a = x, y, a
        self.cost_scale, self.eps = cost_scale, eps
        self.scale = cost_scale / eps
        self.x2 = x.square().sum(1)
        self.y2 = y.square().sum(1)
        self.log_a = a.log()
        self.matrix = None
        self.reference = None
        # Very small weights can underflow in the scaled matrix-vector products.
        store = fits_in_memory(x.device, len(x) * len(y)) if cache is None else cache
        # After rebasing, exp(v-reference) lies between exp(-64) and
        # exp(64). A column maximum of one keeps the reduced mass positive.
        floor = torch.finfo(a.dtype).tiny * len(y) * math.exp(64.)
        if store and float(a.min()) > floor:
            try:
                self.matrix = x.new_empty((len(x), len(y)))
            except torch.cuda.OutOfMemoryError:
                if cache:
                    raise

    def _scores(self, gram, x2, v):
        gram.mul_(2.).sub_(x2[:, None]).sub_(self.y2)
        if math.isfinite(self.scale):
            gram.mul_(self.scale)
        else:
            # Keep a zero distance at zero when 1 / eps overflows.
            gram.mul_(self.cost_scale).div_(self.eps)
        return gram.add_(v)

    def rows(self, v, increment=None):
        if self.matrix is None:
            # Each row tile supplies the normalizer, the local change in
            # the dual and a partial column sum in one geometry pass.
            peak, norm = torch.empty_like(self.a), torch.empty_like(self.a)
            ratio = torch.empty_like(self.a) if increment is not None else None
            log_c = torch.full_like(v, -torch.inf)
            width = max(1, FP64Plan._TILE_ENTRIES // len(self.y))
            for start in range(0, len(self.x), width):
                i = slice(start, start + width)
                scores = self._scores(self.x[i] @ self.y.T, self.x2[i], v)
                peak[i] = scores.amax(1)
                norm[i] = torch.logsumexp(scores.sub_(peak[i, None]), 1)
                scores.sub_(norm[i, None])
                if increment is not None:
                    ratio[i] = scores.exp().mv(increment)
                scores.add_(self.log_a[i, None])
                log_c = torch.logaddexp(log_c, torch.logsumexp(scores, 0))
            return _Rows(v, peak, norm, log_c=log_c, ratio=ratio)

        # At a new reference, shift both axes so that each row and column
        # has an entry equal to one, including otherwise empty columns.
        if self.reference is None or float((v - self.reference).abs().amax()) > 64.:
            K = self.matrix
            torch.mm(self.x, self.y.T, out=K)
            self._scores(K, self.x2, v)
            self.peak = K.amax(1)
            K.sub_(self.peak[:, None])
            self.bias = K.amax(0)
            K.sub_(self.bias).exp_()
            self.reference = v
        log_z = self.bias + (v - self.reference)
        return _Rows(v, self.peak, self.matrix.mv(log_z.exp()).log(), log_z)

    def columns(self, point):
        if point.log_c is not None:
            return point.log_c
        return point.log_z + self.matrix.T.mv(self.a / point.norm.exp()).log()

    def trial(self, current, v, b):
        # Let h be the potential increment and s = b.T @ h. The dual gain
        # equals the a-weighted mean of s - log(Z_new/Z_old). This is also
        # log E_new[exp(s-h)] per row, stable near zero with expm1/log1p.
        move = v - current.v
        shift = b @ move
        increment = (shift - move).expm1()
        trial = self.rows(v, increment)
        direct = shift - ((trial.peak - current.peak) + (trial.norm - current.norm))
        if self.matrix is None:
            ratio = trial.ratio
        else:
            ratio = self.matrix.mv(trial.log_z.exp() * increment) / trial.norm.exp()
        # A large displacement on a light column need not affect all rows.
        # Use the direct expression only where the relative change is large.
        change = torch.where(ratio.abs() <= .5, ratio.log1p(), direct)
        return trial, self.a @ change


def _stage(gamma):
    alpha = math.sqrt(2. * gamma)
    return alpha, math.ceil(math.log(4.) / math.log1p(alpha))


def _kl(b, log_ratio):
    # KL(b || c) with log_ratio = log(c/b). The generalized form avoids
    # cancellation near c=b and avoids forming the ratio for tiny b.
    small = log_ratio.abs() < .5
    return torch.where(small, b * (log_ratio.expm1() - log_ratio),
                       (b.log() + log_ratio).exp() - b - b * log_ratio).sum()


@torch.no_grad()
def sinkhorn_accelerated(
    x: torch.Tensor,
    y: torch.Tensor,
    a: Optional[torch.Tensor] = None,
    b: Optional[torch.Tensor] = None,
    *,
    eps: float,
    cost_scale: float = 1.,
    g_init: Optional[torch.Tensor] = None,
    tol: float = 1e-6,
    max_iters: int = 1000,
    gamma: Optional[float] = None,
    cache: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, AccSinkhornInfo]:
    """Solve balanced entropic OT by Acc-Sinkhorn at a fixed epsilon.

    The detached FP64 potentials satisfy P_ij = a_i b_j exp((f_i + g_j - C_ij)/eps)
    with separately normalized weights and C_ij = cost_scale * ||x_i-y_j||^2.
    A returned g can initialize another call or sinkhorn_newton without conversion.

    g_init is a target potential in cost units. Without it the initial dual
    variable v = g / eps + log(b) is zero, as in Chen and Xu. By default
    gamma starts at one and halves after each stage (Algorithm 3.2).
    Set gamma in (0, 1] for Algorithm 3.1. max_iters counts both accepted
    momentum steps and restarts. Check info.converged before using a solution.

    cache=None stores one scaled FP64 kernel when it fits in half the available
    CUDA memory. False forces tiled log reductions. True requests a stored
    kernel even on CPU. Very small source weights use log reductions throughout.
    """
    if not all(math.isfinite(t) and t > 0 for t in (eps, tol, cost_scale)):
        raise ValueError("eps, tol and cost_scale must be positive and finite.")
    if isinstance(max_iters, bool) or not isinstance(max_iters, Integral) or max_iters < 0:
        raise ValueError("max_iters must be a nonnegative integer.")
    if gamma is not None and (isinstance(gamma, bool) or not 0. < gamma <= 1.):
        raise ValueError("gamma must be in (0, 1].")
    if cache is not None and not isinstance(cache, bool):
        raise ValueError("cache must be True, False or None.")
    if any(t.device != x.device for t in (y, a, b, g_init) if t is not None):
        raise ValueError("All inputs must be on the same device.")
    X, Y, a, b, ix, iy = _prepare_balanced(x, y, a, b, g_init)
    xa, ya, wa, wb = X[ix], Y[iy], a[ix], b[iy]
    xs, ys, factor = _scaled_geometry(xa, ya, wa, wb, cost_scale)
    log_b = wb.log()
    v = torch.zeros_like(wb)
    if g_init is not None:
        initial = g_init.detach().double()[iy]
        if not bool(torch.isfinite(initial).all()):
            raise ValueError("g_init must be finite on the active target support.")
        # Subtract a common gauge before dividing even a large offset by eps.
        v = _center((initial - initial[0]) / eps + log_b)

    op = _Kernel(xs, ys, wa, eps, factor, cache)
    rounding = _cost_rounding(xa, ya, eps, cost_scale)
    compensate = xa.shape[1] <= 2 or not math.isfinite(rounding) or rounding > math.log1p(.01 * tol)

    def verify(point):
        f = -eps * (point.peak + point.norm)
        g = eps * (point.v - log_b)
        error = _all_pairs_l1(xa, ya, wa, wb, f, g, eps, cost_scale, compensate)
        if not compensate and abs(error - tol) <= (1 + error) * math.expm1(rounding):
            error = _all_pairs_l1(xa, ya, wa, wb, f, g, eps, cost_scale, True)
        return f, g, error

    current = op.rows(v)
    log_c = op.columns(current)
    momentum = v
    parameter = 1. if gamma is None else float(gamma)
    alpha, budget = _stage(parameter)
    iterations = restarts = accepted = stages = 0
    reason = ""
    gate = tol
    while True:
        error = float((log_c.exp() - wb).abs().sum())
        if not math.isfinite(error):
            f, g, actual = verify(current)
            reason = "nonfinite iterate"
            break
        if error <= gate or iterations >= max_iters:
            f, g, actual = verify(current)
            if actual <= tol or iterations >= max_iters or error == 0.:
                break
            # A borderline candidate failed the original-coordinate check.
            # Continue with a tighter internal target while budget remains.
            gate = .5 * error
        if stages == 0:
            stages = 1
        elif gamma is None and accepted >= budget:
            parameter *= .5
            alpha, budget = _stage(parameter)
            accepted = 0
            stages += 1

        # Project onto the mean-zero gauge. The column reduction at an
        # accepted trial supplies the next Sinkhorn map.
        step = _center(v + log_b - log_c)
        trial, gain = op.trial(current, _center((alpha * momentum + step) / (1. + alpha)), wb)
        if bool(gain >= _SIGMA * _kl(wb, log_c - log_b)):
            current = trial
            log_c = op.columns(current)
            v = current.v
            momentum = _center((momentum + alpha*v + (2./alpha) * _center(log_b - log_c)) / (1. + alpha))
            accepted += 1
        else:
            restarts += 1
            if torch.equal(step, v):
                iterations += 1
                f, g, actual = verify(current)
                reason = "stalled"
                break
            current = op.rows(step)
            log_c = op.columns(current)
            v = momentum = step
        iterations += 1

    del op
    f, g = _extend_potentials(X, Y, a, b, ix, iy, f, g, eps, cost_scale)
    finite = bool(torch.isfinite(f).all() & torch.isfinite(g).all())
    ok = finite and math.isfinite(actual) and actual <= tol
    if not ok and not reason:
        reason = "iteration limit" if error > tol else "final check"
    return f, g, AccSinkhornInfo(ok, actual, iterations, restarts, stages, "" if ok else reason)

"""Top-k Chebyshev preconditioning of the target Schur system, in FP64.

The normalized system is ``A = D_w^-1/2 (D_c - P^T D_r^-1 P + omega D_w) D_w^-1/2``
on the complement of ``sqrt(w)``. The preconditioner keeps the exact diagonal for its
own shift (1e-5 when omega is zero, otherwise omega) and approximates the off-diagonal
overlaps from the k largest entries of each plan row. Products and residuals of the
solve keep the full plan. An isolated target has a Schur diagonal far below its mass,
which FP32 subtraction can round to zero, so every quantity here is accumulated in FP64.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import torch

from ..cg import conjugate_gradient
from ._schur import TiledFP64Plan

# Published defaults of the algorithm.
DAMPING = 0.98
POWER_STEPS = 20
TARGET_RESIDUAL = 0.1
MAX_DEGREE = 16
UNSHIFTED_PRECONDITIONER_SHIFT = 1e-5
DEGENERATE_INTERVAL = 1e-12
MIN_POLYNOMIAL = 1e-6


class FP64Plan(TiledFP64Plan):
    """A plan evaluated in FP64 from the original inputs, by blocks of whole rows.

    By default f and g are OTT potentials. With flash_logs=(log_a, log_b)
    they are shifted FlashStyle potentials with the weights still separate.
    Unlike ``TransportPlan`` it never rounds the inputs to FP32. ``cache=None`` stores
    the plan when that takes at most half of the free device memory, ``cache=False``
    re-evaluates it on every pass.
    """
    _TILE_ENTRIES = 1 << 24

    def __init__(self, x, y, f, g, *, eps, cost_scale=1., cache=None, P=None, flash_logs=None):
        if x.ndim != 2 or y.ndim != 2 or x.shape[1] != y.shape[1] or min(*x.shape, len(y)) == 0:
            raise ValueError("Expected nonempty clouds with a common feature dimension.")
        if f.shape != (len(x),) or g.shape != (len(y),):
            raise ValueError("Expected one potential per point.")
        if any(t.device != x.device for t in (y, f, g)):
            raise ValueError("Clouds and potentials must share a device.")
        if not (math.isfinite(cost_scale) and cost_scale > 0 and math.isfinite(eps) and eps > 0):
            raise ValueError("eps and cost_scale must be finite and positive.")
        self.f, self.g = f.double(), g.double()
        self.active_x, self.active_y = ~torch.isneginf(self.f), ~torch.isneginf(self.g)
        self.x = x.double().masked_fill(~self.active_x[:, None], 0.)
        self.y = y.double().masked_fill(~self.active_y[:, None], 0.)
        self.eps, self.cost_scale = float(eps), float(cost_scale)
        self.flash_logs = None
        if flash_logs is None:
            self.f_shift = self.f - self.cost_scale * self.x.square().sum(1)
            self.g_shift = self.g - self.cost_scale * self.y.square().sum(1)
        else:
            la, lb = flash_logs
            if la.shape != f.shape or lb.shape != g.shape or la.device != x.device or lb.device != x.device:
                raise ValueError("Expected one log weight per point on the plan device.")
            self.f_shift, self.g_shift = self.f, self.g
            self.flash_logs = la.double(), lb.double()
        self.P = P
        self.auto_cache = P is None and cache is None
        if P is None and (fits_in_memory(x.device, len(x) * len(y)) if cache is None else cache):
            try:
                self.P = self._materialize()
            except torch.cuda.OutOfMemoryError:
                if not self.auto_cache:
                    raise

    def _materialize(self):
        stored = self.x.new_empty((len(self.x), len(self.y)))
        for i, _, tile in self.tiles():
            stored[i] = tile
        return stored

    def tiles(self):
        every = slice(0, len(self.y))
        step = max(1, self._TILE_ENTRIES // len(self.y))
        for row in range(0, len(self.x), step):
            i = slice(row, row + step)
            if self.P is not None:
                yield i, every, self.P[i]
                continue
            tile = self.x[i] @ self.y.T
            tile.mul_(2 * self.cost_scale).add_(self.f_shift[i, None]).add_(self.g_shift)
            tile.div_(self.eps)
            if self.flash_logs is not None:
                la, lb = self.flash_logs
                tile.add_(la[i, None]).add_(lb)
            yield i, every, tile.exp_()

    def row_flux(self, z, r, source_rhs=None):
        """Yield P_ij (z_j - E_i[z]) with an optional prescribed row sum.

        Center on an actual entry before taking the mean. This keeps the
        small off-diagonal contributions when a row is nearly deterministic.
        """
        for i, _, tile in self.tiles():
            pivot = z[tile.argmax(1)]
            flux = (z[None, :] - pivot[:, None]).mul_(tile)
            correction = -flux.sum(1)
            if source_rhs is None:
                flux.addcmul_(tile, (correction / r[i])[:, None])
            else:
                correction.add_(source_rhs[i])
                flux.addcmul_(tile / r[i, None], correction[:, None])
            yield i, flux

    def coupling(self, z, diag_x):
        out = torch.zeros_like(z)
        for i, _, tile in self.tiles():
            out += tile.T @ ((tile @ z) / diag_x[i])
        return out

    def topk(self, k, diag_x):
        """One scan for the k largest entries of each row and diag(P^T D_r^-1 P)."""
        values, columns, gram = [], [], torch.zeros_like(self.g)
        for i, _, tile in self.tiles():
            gram += (tile.square() / diag_x[i, None]).sum(0)
            if k:
                v, j = tile.topk(k, dim=1)
                values.append(v)
                columns.append(j)
        return (torch.cat(values), torch.cat(columns), gram) if k else (None, None, gram)


def fits_in_memory(device, entries, copies=1):
    """Whether FP64 plan copies take at most half of the free CUDA memory."""
    if torch.device(device).type != "cuda":
        return False
    free = torch.cuda.mem_get_info(device)[0] + (
        torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
    return 8 * entries * copies <= free // 2


@dataclass
class TopKPreconditioner:
    """A positive approximate inverse on the complement of ``gauge``."""
    gauge: torch.Tensor
    inv_sqrt: torch.Tensor
    values: torch.Tensor = None
    columns: torch.Tensor = None
    coefficients: tuple = (1.,)
    radius: float = 0.
    fallback: str = ""

    @property
    def degree(self):
        return len(self.coefficients) - 1

    def overlap(self, v):
        """``D^-1/2 offdiag(Q_k^T Q_k) D^-1/2 v`` without subtracting a diagonal.

        For each kept entry, sum the other entries of its row by prefix and suffix
        sums. Nonnegative inputs then never meet a subtraction.
        """
        terms = self.values * (self.inv_sqrt * v)[self.columns]
        others = torch.zeros_like(terms)
        others[:, 1:] = terms[:, :-1].cumsum(1)
        others[:, :-1] += terms[:, 1:].flip(1).cumsum(1).flip(1)
        out = torch.zeros_like(v)
        out.index_add_(0, self.columns.reshape(-1), (self.values * others).reshape(-1))
        return self.inv_sqrt * out

    def project(self, v):
        return v - self.gauge * (self.gauge @ v)

    def __call__(self, v):
        work = self.inv_sqrt * self.project(v)
        # Clenshaw recurrence in X = -DAMPING * K / radius.
        if self.degree:
            scale = -DAMPING / self.radius
            ahead, current = torch.zeros_like(work), self.coefficients[-1] * work
            for c in self.coefficients[-2:0:-1]:
                current, ahead = c * work + 2 * scale * self.overlap(current) - ahead, current
            work = self.coefficients[0] * work + scale * self.overlap(current) - ahead
        return self.project(self.inv_sqrt * work)


def _chebyshev_residual(degree, radius):
    q = radius / (1 + math.sqrt(1 - radius * radius))
    return 2 * q ** (degree + 1) / (1 + q ** (2 * degree + 2))


def _inverse_coefficients(degree, radius):
    """Interpolate 1 / (1 + radius * t) at the Chebyshev roots."""
    m = degree + 1
    angles = [math.pi * (i + .5) / m for i in range(m)]
    return tuple(
        (2 - (j == 0)) / m * sum(math.cos(j * t) / (1 + radius * math.cos(t)) for t in angles)
        for j in range(m)
    )


def _polynomial_minimum(coefficients):
    p = np.polynomial.Chebyshev(coefficients)
    roots = p.deriv().roots()
    inner = np.clip(roots.real[np.abs(roots.imag) <= 1e-6 * (1 + np.abs(roots.real))], -1, 1)
    return float(np.min(p(np.concatenate(([-1., 1.], inner)))))


@torch.no_grad()
def topk_preconditioner(plan, r, c, w, omega, *, k=40):
    """Build the preconditioner for row sums r, column sums c, weights w and shift omega.

    ``k <= 1`` keeps no overlap and gives Jacobi scaling. Inactive targets carry
    ``c = 0`` and ``w = 1`` and stay outside the gauge.
    """
    omega_pre = omega if omega > 0 else UNSHIFTED_PRECONDITIONER_SHIFT
    k = min(int(k), int(plan.active_y.sum()))
    k = k if k > 1 else 0
    values, columns, gram = plan.topk(k, r)
    root = w.sqrt()
    gauge = root * plan.active_y
    gauge = gauge / gauge.norm()
    diagonal = (c - gram) / w + omega_pre
    diagonal = torch.where(plan.active_y, diagonal, 1.)
    if not bool((torch.isfinite(diagonal) & (diagonal > 0)).all()):
        return TopKPreconditioner(gauge, torch.ones_like(w), fallback="invalid diagonal")
    inv_sqrt = diagonal.rsqrt()
    if not k:
        return TopKPreconditioner(gauge, inv_sqrt)
    result = TopKPreconditioner(gauge, inv_sqrt, values / (r.sqrt()[:, None] * root[columns]), columns)

    # Collatz-Wielandt bounds hold for every positive vector. The shifted
    # iteration I + K never increases them.
    z = root * diagonal.sqrt()
    z = z / z.norm()
    bounds = []
    for step in range(POWER_STEPS + 1):
        image = result.overlap(z)
        if step in (0, POWER_STEPS):
            bounds.append((image / z).max())
        z = z + image
        z = z / z.norm()
    beta = float((c / w).max())
    bounds = torch.stack(bounds).tolist()
    radius = DAMPING * min(*bounds, beta / (beta + omega_pre))
    if not all(map(math.isfinite, bounds)) or not 0 <= radius < 1:
        return TopKPreconditioner(gauge, inv_sqrt, fallback="invalid spectral bound")
    if radius <= DEGENERATE_INTERVAL:
        return TopKPreconditioner(gauge, inv_sqrt, fallback="degenerate interval")
    degree = next((j for j in range(1, MAX_DEGREE) if _chebyshev_residual(j, radius) <= TARGET_RESIDUAL),
                  MAX_DEGREE)
    coefficients = _inverse_coefficients(degree, radius)
    minimum = _polynomial_minimum(coefficients)
    if not math.isfinite(minimum) or minimum <= MIN_POLYNOMIAL:
        return TopKPreconditioner(gauge, inv_sqrt, fallback="nonpositive polynomial")
    result.coefficients, result.radius = coefficients, radius
    return result


@torch.no_grad()
def solve_target(plan, r, c, w, omega, h, *, k=40, max_iter=300, rtol=1e-6, atol=0.):
    """Solve ``(D_c - P^T D_r^-1 P + omega D_w) z = h`` for h summing to zero.

    Tolerances and residuals refer to the equation divided by ``sqrt(w)``. Returns
    ``z`` orthogonal to ``w``, the CG outcome judged on the full residual, and the
    preconditioner.
    """
    pre = topk_preconditioner(plan, r, c, w, omega, k=k)
    root = w.sqrt()
    diagonal = c + omega * w

    def normalized(u):
        z = u / root
        return (diagonal * z - plan.coupling(z, r)) / root

    def centered(z):
        out = omega * w * z
        for _, flux in plan.row_flux(z, r):
            out.add_(flux.sum(0))
        return out / root

    def accurate(u):
        return centered(u / root)

    def solve(operator, **options):
        return conjugate_gradient(lambda v: pre.project(operator(pre.project(v))), pre.project(rhs),
                                  preconditioner=pre, check_preconditioner=True, **options)

    raw = h / root
    # Keep squares in the CG norms and dot products within FP64 range.
    # Powers of two preserve the ordinary significand and the projection.
    peak, active, beta = torch.stack((raw.abs().amax(), plan.active_y.sum(), (c / w).amax())).tolist()
    exponent = math.frexp(peak)[1]
    scale = math.ldexp(1., exponent - 1) if abs(exponent) > 256 else 1.
    rhs = raw / scale
    # With one free direction or one iteration, avoid a restart. Otherwise
    # use the shift as a lower bound and estimate the subtraction error.
    fast = active > 2 and max_iter > 1 and rtol * omega > torch.finfo(w.dtype).eps * beta
    u, info = solve(normalized if fast else accurate, max_iter=max_iter,
                    rtol=rtol, atol=atol / scale)
    limit = max(atol / scale, rtol * info.cg_initial_residual)

    def check(u):
        z = (u / root) * scale
        error = (raw - centered(z)) / scale
        peak = error.abs().amax()
        norm = (error / torch.where(peak > 0, peak, 1.)).norm() * peak
        return z, float(norm)

    u = pre.project(u)
    z, residual = check(u)
    if fast and not (residual <= limit) and info.cg_iters < max_iter and bool(torch.isfinite(u).all()):
        v, more = solve(accurate, x0=u, max_iter=max_iter - info.cg_iters, rtol=0., atol=limit)
        info = replace(more, cg_iters=info.cg_iters + more.cg_iters, cg_initial_residual=info.cg_initial_residual)
        z, residual = check(pre.project(v))
    initial, final = info.cg_initial_residual * scale, residual * scale
    converged = (not info.breakdown and math.isfinite(initial) and math.isfinite(final)
                 and (residual <= limit or (active == 1 and info.cg_converged)))
    return z, replace(info, cg_converged=converged, cg_initial_residual=initial, cg_residual=final), pre

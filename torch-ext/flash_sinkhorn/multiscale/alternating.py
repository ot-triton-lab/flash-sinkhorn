"""Alternating fine updates: over-relaxed, on block masks that are reused while they stay valid.

The target update reads the new source potential, unlike the symmetric update of :mod:`.fine`, where
both sides read the same incoming pair and are averaged. A mask built at reference potentials ``(F, G)``
with the per-tile threshold ``delta`` omits at most ``K delta exp(D)`` of the transported mass at
``(f, g)``, where ``K`` is the larger number of blocks and ``D = (max(f - F)_+ + max(g - G)_+) / eps``,
for weights that sum to at most one (``delta`` is divided by a larger sum).
With ``delta = tol / (MASK_TOL_DIVISOR K DRIFT_SLACK)`` and ``D <= log(DRIFT_SLACK)`` this stays within the
share of ``tol`` that one mask of the symmetric updates may omit. Every update is tested on the mask that
produced it, before it is used. The relaxation factor is a heuristic: its rate estimate ignores mask changes,
and its gain test sees potentials rounded to fp32. Neither affects what is accepted.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch

from ..kernels.sinkhorn_blocksparse_sqeuclid import blocksparse_lse_fused
from ..kernels.sinkhorn_flashstyle_sqeuclid import flashsinkhorn_lse
from .block_mask import LOG_ZERO_SENTINEL, block_log_mass, csr_transpose
from .fine import (MASK_TOL_DIVISOR, REPAIR_COST_RATIO, FineState, MaskTooLarge, UnstableMask, WorkMeter, _attempt,
                   admitted_mask)
from .sparse_step import _half_step

DRIFT_SLACK = 256.0      # an omitted entry may grow by this factor before its mask is rebuilt
REBUILD_FRACTION = 0.75  # rebuild between updates once this share of the allowed drift is used
UPDATE_RETRIES = 4       # new masks tried for one update before it is given up as uncertified
PROBE_INTERVAL = 10      # every tenth update is unrelaxed and measures the marginal error
MAX_RELAXATION = 1.97
REDUCTION_CHUNK = 1 << 24  # points per slice of the fp64 reductions, whose workspace is several arrays of this length
GAIN_FRACTION = 0.5      # a relaxed step must reach this share of the dual gain of its quadratic model


class UncertifiedUpdate(RuntimeError):
    """No mask tried keeps the omitted mass of an update within its bound."""


def _slices(n: int):
    return (slice(i, i + REDUCTION_CHUNK) for i in range(0, max(n, 1), REDUCTION_CHUNK))


class _ReusedMask:
    """A mask with its transpose, the potentials it was built at, and its cost."""

    def __init__(self, geo: dict, f: torch.Tensor, g: torch.Tensor, eps: float, delta: float, meter: WorkMeter):
        B, x, y = geo["B"], geo["x_s"], geo["y_s"]
        self.geo, self.eps, self.f, self.g = geo, eps, f, g
        self.candidates, self.crow, self.col = admitted_mask(geo, FineState(f, g), eps, delta, meter)
        meter.transpose_entries += self.col.numel()
        with meter.measure("transpose", x.device):
            result, err = _attempt(lambda: csr_transpose(self.crow, self.col, geo["N_B"], geo["M_B"]))
        if err:
            raise MaskTooLarge(f"the transpose of a {int(self.col.numel()):,}-tile mask does not fit: {err}")
        self.crow_t, self.col_t = result
        self.live_x = block_log_mass(geo["log_a"], geo["N_B"], B) > LOG_ZERO_SENTINEL / 2
        self.live_y = block_log_mass(geo["log_b"], geo["M_B"], B) > LOG_ZERO_SENTINEL / 2
        empty_x, empty_y = self.crow[1:] == self.crow[:-1], self.crow_t[1:] == self.crow_t[:-1]
        rows_x, rows_y, self.any_empty = torch.stack([(empty_x & self.live_x).sum(), (empty_y & self.live_y).sum(),
                                                      empty_x.any() | empty_y.any()]).tolist()
        self.half = int(self.col.numel()) * B * B
        self.repair_x, self.repair_y = rows_x * len(y) * B, rows_y * len(x) * B
        repair = self.repair_x + self.repair_y
        if repair > REPAIR_COST_RATIO * self.half:
            raise UnstableMask(f"the mask admits no block for {rows_x} source and {rows_y} target block rows of "
                               f"positive mass; repairing them densely ({repair:.3g} pair evaluations) would cost "
                               f"more than a sparse half-step ({self.half:.3g})")

    def _launch(self, x, y, h, log_w, crow, col, live, held, repair, meter):
        B, kw = self.geo["B"], dict(cost_scale=1.0, allow_tf32=True, use_exp2=True)
        meter.charge(self.half + repair, "an alternating half-step and its repairs")
        meter.repair_pairs += repair
        if self.any_empty:
            run = lambda: _half_step(x, y, h, log_w, self.eps, 1.0, crow, col, block=B, live=live, held=held,
                                     meter=meter, **kw)
        else:
            run = lambda: blocksparse_lse_fused(x, y, h, log_w, self.eps, 1.0, crow, col, block_m=B, block_n=B, **kw)
        out, err = _attempt(run)
        if err:
            raise MaskTooLarge(f"a half-step of a {int(self.col.numel()):,}-tile mask does not fit: {err}")
        return out

    def source(self, g, held, meter):
        geo = self.geo
        return self._launch(geo["x_s"], geo["y_s"], g, geo["log_b"], self.crow, self.col, self.live_x, held,
                            self.repair_x, meter)

    def target(self, f, held, meter):
        geo = self.geo
        return self._launch(geo["y_s"], geo["x_s"], f, geo["log_a"], self.crow_t, self.col_t, self.live_y, held,
                            self.repair_y, meter)


class _AlternatingUpdates:
    """Runs from one probe to the next. ``candidate`` is the pair the last plain update measured: the balanced
    source potential with the target potential moved half of its update. The plan of a full update has all its error on one side.
    Half a step splits it between rows and columns, and the acceptance check takes the larger of the two."""

    def __init__(self, f, g, a, b, eps: float, tol: float):
        self.eps, self.tol = eps, tol
        self.a, self.b = a, b
        self.on_x, self.on_y = a > 0, b > 0
        self.f, self.g = f, g
        self.updates, self.relaxation, self.last_error, self.candidate = 0, 1.0, None, None

    def _update(self, q: float) -> float:
        """One update with relaxation ``q``. Returns the column error half way to the plain target update."""
        raise NotImplementedError

    def _half_error(self, g_new):
        total = 0.0
        for s in _slices(len(g_new)):
            half = torch.where(self.on_y[s], (self.g[s] - g_new[s]).double() / (2 * self.eps), 0.0)
            total = total + (self.b[s].double() * torch.expm1(half).abs()).sum()
        return total

    def _relaxed(self, old, new, mass, on, q: float):
        """``old + q (new - old)`` and whether the step as stored in fp32 gains enough."""
        if q == 1.0:
            return new, torch.ones((), device=new.device, dtype=torch.float64)
        out = old + q * (new - old)
        gain = plain = 0.0
        for c in _slices(len(out)):
            w = mass[c].double()
            r = torch.where(on[c], (old[c] - new[c]).double() / self.eps, 0.0)
            ratio = torch.exp(r)
            s = torch.where(on[c], (old[c] - out[c]).double() / self.eps, 0.0)
            gain = gain + (w * (ratio - torch.exp(r - s) - s)).sum()
            plain = plain + (w * (ratio - 1 - r)).sum()
        good = torch.isfinite(gain) & (gain > 0) & (gain >= GAIN_FRACTION * q * (2 - q) * plain)
        return out, good.double()

    def advance(self, last: int) -> float:
        """Relaxed updates and then one plain probe, at most up to update ``last``. Returns the estimated error of
        ``candidate``. Every plain update measures that error, so without relaxation the first update within the
        tolerance ends the call."""
        steps = min(PROBE_INTERVAL, last - self.updates) if self.updates else 1
        for step in range(1, steps + 1):
            plain = step == steps or self.relaxation == 1.0
            error = self._update(1.0 if plain else self.relaxation)
            if plain and (error <= self.tol or not math.isfinite(error)):
                break
        previous, self.last_error = self.last_error, error
        if previous and 0 < error < math.inf:
            rate, w = (error / previous) ** (1 / step), self.relaxation
            # Stay plain if the next probe interval is predicted to suffice.
            if not 0 < rate < 1 or (w == 1.0 and error * rate ** PROBE_INTERVAL <= self.tol):
                self.relaxation = 1.0
            elif w == 1.0 or rate > w - 1 + 1e-3:   # Young's formula for the second eigenvalue
                second = rate if w == 1.0 else min(1.0, (rate + w - 1) ** 2 / (w * w * rate))
                self.relaxation = max(w, min(MAX_RELAXATION, 2 / (1 + math.sqrt(max(0.0, 1 - second)))))
        return error


class AlternatingFine(_AlternatingUpdates):
    """The updates on the points, on certified block masks."""

    def __init__(self, geo: dict, state: FineState, eps: float, tol: float, meter: WorkMeter):
        super().__init__(state.f_hat, state.g_hat, geo["a_s"], geo["b_s"], eps, tol)
        self.geo, self.meter = geo, meter
        excess = max(1.0, *(float(torch.stack([w[s].double().sum() for s in _slices(len(w))]).sum()) for w in (self.a, self.b)))
        self.delta = tol / (MASK_TOL_DIVISOR * max(geo["N_B"], geo["M_B"]) * DRIFT_SLACK * excess)
        if not self.delta > 0:
            raise UncertifiedUpdate(f"tol={tol:g} leaves no per-block omission budget")
        self.limit = math.log(DRIFT_SLACK)
        self.mask_builds = self.mask_retries = self.relaxation_fallbacks = 0
        self.tiles: List[Tuple[int, int, int]] = []   # (update, candidate, admitted) of each mask
        if not (torch.isfinite(self.f[self.on_x]).all() and torch.isfinite(self.g[self.on_y]).all()):
            raise UnstableMask("the potentials are not finite on points of positive mass")
        self.mask: Optional[_ReusedMask] = None       # built when the next update needs it

    def _build(self, f, g):
        self.mask = _ReusedMask(self.geo, f, g, self.eps, self.delta, self.meter)
        self.mask_builds += 1
        self.tiles.append((self.updates, self.mask.candidates, int(self.mask.col.numel())))

    def _retry(self, attempt: int, drift: float, f, g):
        """A new mask at the componentwise maximum, which keeps every tile the old bound needed."""
        if not math.isfinite(drift) or attempt == UPDATE_RETRIES:
            raise UncertifiedUpdate(f"an update left the certified range of {attempt + 1} masks (drift {drift:.3g} eps)")
        self.mask_retries += 1
        f, g = (torch.where(self.on_x, torch.maximum(f, self.mask.f), f),
                torch.where(self.on_y, torch.maximum(g, self.mask.g), g))
        self.mask = None                              # two masks need not fit together
        self._build(f, g)

    def _drift(self, f, g):
        """Growth of any omitted entry in units of eps, from above. A fall on one side does not offset a rise."""
        def rise(new, old, on):
            return torch.stack([torch.where(on[s], new[s].double() - old[s].double(), 0.0).clamp_min(0.0).max()
                                for s in _slices(len(new))]).max()
        finite = torch.isfinite(torch.where(self.on_x, f, 0.0)).all() & torch.isfinite(torch.where(self.on_y, g, 0.0)).all()
        return torch.where(finite, (rise(f, self.mask.f, self.on_x) + rise(g, self.mask.g, self.on_y)) / self.eps, math.inf)

    def _update(self, q: float) -> float:
        if self.mask is None:
            self._build(self.f, self.g)
        for attempt in range(UPDATE_RETRIES + 1):
            f_new = self.mask.source(self.g, self.f, self.meter)
            f_out, good = self._relaxed(self.f, f_new, self.a, self.on_x, q)
            drift, drift_out, good = torch.stack([self._drift(f_new, self.g), self._drift(f_out, self.g), good]).tolist()
            if drift <= self.limit:
                break
            self._retry(attempt, drift, f_new, self.g)
        if not (good and drift_out <= self.limit):
            f_out = f_new
            self.relaxation_fallbacks += 1
        for attempt in range(UPDATE_RETRIES + 1):
            g_new = self.mask.target(f_out, self.g, self.meter)
            g_out, good = self._relaxed(self.g, g_new, self.b, self.on_y, q)
            drift, drift_out, good, error = torch.stack([self._drift(f_out, g_new), self._drift(f_out, g_out), good,
                                                         self._half_error(g_new)]).tolist()
            if drift <= self.limit:
                break
            self._retry(attempt, drift, f_out, g_new)
        if not (good and drift_out <= self.limit):
            g_out, drift_out = g_new, drift
            self.relaxation_fallbacks += 1
        if q == 1.0:
            # Between two certified pairs, so certified as well.
            self.candidate = FineState(f_out, 0.5 * self.g + 0.5 * g_out, self.updates + 1)
        # Commit the update only after the midpoint allocation has succeeded.
        self.f, self.g = f_out, g_out
        self.updates += 1
        if drift_out > REBUILD_FRACTION * self.limit:
            self.mask = None
        return error


class AlternatingCoarse(_AlternatingUpdates):
    """The same updates on the cells, with dense kernels and hence nothing to certify."""

    def __init__(self, state, eps: float, tol: float):
        super().__init__(state.f_hat, state.g_hat, state.a, state.b, eps, tol)
        self.state = state
        self.valid = torch.isfinite(self.f).all() & torch.isfinite(self.g).all()
        for mass in (self.a, self.b):
            self.valid &= torch.isfinite(mass).all() & (mass >= 0).all() & (mass > 0).any()

    def _update(self, q: float) -> float:
        s, eps, kw = self.state, self.eps, dict(cost_scale=1.0, damping=1.0, allow_tf32=True, use_exp2=True, autotune=True)
        f_new = flashsinkhorn_lse(s.x, s.y, (self.g + eps * s.log_b) / eps, eps, **kw)
        f_out, good = self._relaxed(self.f, f_new, self.a, self.on_x, q)
        f_out = torch.where(good > 0, f_out, f_new)
        g_new = flashsinkhorn_lse(s.y, s.x, (f_out + eps * s.log_a) / eps, eps, **kw)
        g_out, good = self._relaxed(self.g, g_new, self.b, self.on_y, q)
        g_out = torch.where(good > 0, g_out, g_new)
        # Remember invalid steps after fallback, including between probes. Synchronize only at a probe.
        self.valid &= torch.isfinite(f_out).all() & torch.isfinite(g_out).all()
        self.updates += 1
        error = 0.0
        if q == 1.0:
            self.candidate = (f_out, 0.5 * self.g + 0.5 * g_out)
            error = float(torch.where(self.valid, self._half_error(g_new), math.inf))
        self.f, self.g = f_out, g_out
        return error

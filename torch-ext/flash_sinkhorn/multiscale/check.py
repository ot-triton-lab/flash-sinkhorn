"""Sampled marginal check.

Screening rows and columns are drawn once per solve and reused. Confirmation
uses the full plan for small problems and fresh stratified draws otherwise. For each sampled row the exact row sum against every target gives
``|r_i/a_i - 1| = |expm1((f_i - T(g)_i)/eps)|``, whose mean estimates
``||P1 - a||_1``; columns estimate ``||P^T 1 - b||_1`` the same way. A screening
stage passes when both means plus three standard errors are below ``tol``. A draw of
that size can miss an error confined to a few points, for example two groups of
points that one coarse cell merged. When the solver passes its coarse cells, a
sampled confirmation is therefore followed by draws in the cells that merge most. This is
an empirical stopping rule, not a bound.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from .._diagnostics import marginal_errors
from ..kernels._common import log_weights
from ..kernels.sinkhorn_splitn_sqeuclid import flashsinkhorn_lse_splitn, splitn_workspace
from .geometry import JointSort, SortedCloud, pad_columns

FULL_CHECK_PAIRS = 2**22
SAMPLE_Z = 3.0
STAGE_ONE = (1024, 0)       # (samples per side, seed)
STAGE_TWO = (8192, 159015)  # drawn only when stage one is inconclusive
CELL_LIMIT = 8192            # coarse cells per side visited by a sampled confirmation
CELL_SEED = 1_000_000_000    # keeps the draws in the cells apart from the stratified ones
SPLIT_N = 64
FP64_ROWS, FP64_COLS = 64, 2**20  # tile of the fp64 re-check


def sample_indices(weights: torch.Tensor, count: int, seed: int) -> torch.Tensor:
    """With-replacement draw ``i ~ weights`` from a seeded CPU generator."""
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    if bool((weights.max() == weights.min()).item()):
        return torch.randint(int(weights.numel()), (count,), generator=generator)
    u = torch.rand(count, dtype=torch.float64, generator=generator)
    cdf = torch.cumsum(weights.detach().double(), 0)
    cdf = cdf / cdf[-1]
    return torch.searchsorted(cdf, u.to(weights.device), right=True).cpu()


@dataclass
class _Target:
    """The opposite cloud of one direction, shared by both stages."""
    points: torch.Tensor      # padded to PAD_K columns
    shift: torch.Tensor       # ||y_j||^2
    log_weight: torch.Tensor  # log b_j, with the zero-weight sentinel


@dataclass
class _Direction:
    idx: torch.Tensor
    x_sample: torch.Tensor
    alpha_sample: torch.Tensor
    bias: torch.Tensor
    workspace: Tuple[torch.Tensor, torch.Tensor]
    importance: torch.Tensor | None = None


def _target(y: torch.Tensor, weight: torch.Tensor) -> _Target:
    return _Target(pad_columns(y), (y.float() * y.float()).sum(dim=1).contiguous(),
                   log_weights(weight).contiguous())


def _direction(x: torch.Tensor, source_weight: torch.Tensor, target: _Target, count: int,
               seed: int, *, confirm=False) -> _Direction:
    importance = None
    if confirm:
        # Stratify a 50:50 mixture of mass and uniform draws. The uniform
        # component visits small-mass regions even when they have little CDF
        # width. Importance weights recover the original L1 statistic.
        gen = torch.Generator().manual_seed(seed)
        u = (torch.arange(count) + torch.rand(count, dtype=torch.float64, generator=gen)) / count
        proposal = source_weight.to(dtype=torch.float64, copy=True)
        proposal.mul_(0.5).add_(0.5 / len(source_weight))
        cdf = proposal.cumsum(0)
        idx = torch.searchsorted(cdf, u.to(x.device) * cdf[-1], right=True).clamp_max_(len(x) - 1)
        importance = source_weight[idx].double() * cdf[-1] / proposal[idx]
    else:
        idx = sample_indices(source_weight, count, seed).to(x.device)
    return _rows(x, idx, target, importance)


def _rows(x: torch.Tensor, idx: torch.Tensor, target: _Target, importance=None) -> _Direction:
    xs = x.float()[idx]
    return _Direction(idx, pad_columns(xs), (xs * xs).sum(dim=1).contiguous(),
                      torch.empty_like(target.log_weight), splitn_workspace(SPLIT_N, len(idx), x.device), importance)


def _cell_draws(cloud: SortedCloud, t: int, eps: float, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Input indices ``i`` and factors ``w`` with ``E[sum w |r_i/a_i - 1|]`` the part of ``||P1 - a||_1`` in the
    ``CELL_LIMIT`` coarse cells with the most room for a merging error (in all cells if there are no more).

    A coarse solution treats a cell as one point, which can be wrong at a point by a factor that grows
    exponentially with its squared distance ``d_i`` from the cell's centroid over eps. The cells are ranked by
    their largest ``a_i exp(d_i / eps)``.

    One point of each cell is drawn by mass and, where the cell has any extent, one by mass times ``d_i``.
    The second finds a few stray points among many. The balance heuristic ``A_c p_i / (p_i + q_i)`` keeps the
    sum of both unbiased.
    """
    # One coordinate at a time: clouds have up to 2^27 points.
    mass = cloud.weights.double()
    _, cell, count = torch.unique_consecutive(cloud.keys >> t, return_inverse=True, return_counts=True)
    last = count.cumsum(0) - 1
    total = torch.zeros(len(last), dtype=torch.float64, device=mass.device).index_add_(0, cell, mass)
    safe = total.masked_fill(total <= 0, 1.)
    spread = torch.zeros_like(mass)
    for k in range(3):
        x = cloud.points[:, k].double()
        center = torch.zeros_like(total).index_add_(0, cell, x * mass) / safe
        spread += x.sub_(center[cell]).square_()
        del x

    def draw(density, generator):
        """Per cell, an index drawn from ``density``, or -1 where the cell vanishes in the running sum.

        The densities sum to about one in each cell, so a cell of tiny mass keeps its share of the sum. A parallel
        running sum can fall by a rounding error, so the index is kept inside its cell and dropped where the
        density is zero."""
        cdf = density.cumsum(0)
        end = cdf[last]
        start = torch.cat((end.new_zeros(1), end[:-1]))
        u = torch.rand(len(end), dtype=torch.float64, generator=generator).to(end.device)
        # Strictly below ``end``, so the index stays in the cell and has a positive density.
        at = torch.minimum(start + u * (end - start), torch.nextafter(end, start))
        idx = torch.searchsorted(cdf, at, right=True)
        idx = torch.maximum(torch.minimum(idx, last), last - count + 1)
        return torch.where((end > start) & (density[idx] > 0), idx, -1)

    generator = torch.Generator().manual_seed(seed)
    by_mass = draw(mass / safe[cell], generator)
    chosen = torch.nonzero(by_mass >= 0).flatten()
    if len(chosen) > CELL_LIMIT:
        room = (spread / eps).add_(mass.log())
        room = torch.full_like(total, -math.inf).scatter_reduce_(0, cell, room, "amax")
        chosen = chosen[room[chosen].topk(CELL_LIMIT).indices]
        del room
    spread.mul_(mass)
    moment = torch.zeros_like(total).index_add_(0, cell, spread)
    by_spread = draw(spread / moment.masked_fill(moment <= 0, 1.)[cell], generator)
    second = chosen[(by_spread[chosen] >= 0) & (moment[chosen] > 0)]
    has_second = torch.zeros_like(total, dtype=torch.bool)
    has_second[second] = True

    def factor(idx, c):
        p = mass[idx]
        q = torch.where(has_second[c], spread[idx] / moment[c].masked_fill(moment[c] <= 0, 1.) * total[c], 0.)
        return total[c] * p / (p + q)

    first = by_mass[chosen]
    idx = torch.cat((first, by_spread[second]))
    return cloud.perm[idx], torch.cat((factor(first, chosen), factor(by_spread[second], second)))


def _direction_stats(ws: _Direction, target: _Target, source_pot, target_pot, eps: float) -> torch.Tensor:
    """(mean, standard error, mean + z * SE) of |expm1((f_i - T(g)_i)/eps)| over the sample."""
    values = _deviation(ws, target, source_pot, target_pot, eps)
    mean = values.mean()
    se = values.std(correction=1) / math.sqrt(values.numel())
    return torch.stack((mean, se, mean + SAMPLE_Z * se))


def _deviation(ws: _Direction, target: _Target, source_pot, target_pot, eps: float, *, tf32=False) -> torch.Tensor:
    """|expm1((f_i - T(g)_i)/eps)| of each sampled point, times its importance if it has one."""
    f_hat = (source_pot.float()[ws.idx] - ws.alpha_sample).contiguous()
    g_hat = (target_pot.float() - target.shift).contiguous()
    torch.add(target.log_weight, g_hat, alpha=1.0 / eps, out=ws.bias)
    transformed = flashsinkhorn_lse_splitn(
        ws.x_sample, target.points, ws.bias, eps, num_splits=SPLIT_N, cost_scale=1.0,
        damping=1.0, allow_tf32=tf32, use_exp2=True, workspace=ws.workspace)
    values = torch.expm1((f_hat.double() - transformed.double()) / eps).abs()
    if ws.importance is not None:
        values = torch.where(ws.importance > 0, values * ws.importance, 0.)
    return values


@torch.no_grad()
def _fp64_deviation(x, source_pot, idx, y, target_pot, target_weight, eps: float) -> torch.Tensor:
    """|r_i/a_i - 1| of the sampled sources ``idx`` against every target, in fp64: the check's statistic without
    the fp32 shifted potentials, whose rounding reads high where ulp(|x|^2) approaches tol * eps."""
    log_b = torch.log(target_weight.double())       # zero weights drop out exactly
    out = []
    for r0 in range(0, len(idx), FP64_ROWS):
        rows = idx[r0:r0 + FP64_ROWS]
        xi, fi = x[rows].double(), source_pot[rows].double()
        top = torch.full((len(rows),), -math.inf, dtype=torch.float64, device=x.device)
        acc = torch.zeros_like(top)
        for c0 in range(0, len(y), FP64_COLS):
            yj = y[c0:c0 + FP64_COLS].double()
            cost = (xi * xi).sum(1)[:, None] + (yj * yj).sum(1)[None, :] - 2.0 * xi @ yj.T
            z = (fi[:, None] + target_pot[c0:c0 + FP64_COLS].double()[None, :] - cost) / eps \
                + log_b[c0:c0 + FP64_COLS][None, :]
            new_top = torch.maximum(top, z.max(1).values)
            shift = torch.where(new_top == -math.inf, 0.0, new_top)  # a tile of zero weights only stays at 0
            acc = acc * torch.exp(top - shift) + torch.exp(z - shift[:, None]).sum(1)
            top = new_top
        out.append(torch.expm1(top + torch.log(acc)).abs())
    return torch.cat(out)


def _stats(values: torch.Tensor) -> list:
    mean = values.mean()
    se = values.std(correction=1) / math.sqrt(values.numel())
    return [float(mean), float(se), float(mean + SAMPLE_Z * se)]


def _stage_one_action(score: dict, tol: float) -> str:
    """accept, reject, or enlarge the sample when the two-sided interval straddles ``tol``."""
    if not score["finite"]:
        return "enlarge"
    sides = (score["row"], score["col"])
    lower = max(max(0.0, v[0] - SAMPLE_Z * v[1]) for v in sides)
    upper = max(v[0] + SAMPLE_Z * v[1] for v in sides)
    if upper <= tol:
        return "accept"
    if lower > tol:
        return "reject"
    return "enlarge"


class SampledCheck:
    """Two-stage sampled check; samples and workspaces are prepared once and reused.

    ``cells`` is the joint sort and the level of the solver's coarse cells. With it, a sampled confirmation
    also needs the estimated error within the cells that merge most to stay within ``tol``.
    """

    def __init__(self, x, y, a, b, eps: float, tol: float, cells: Optional[Tuple[JointSort, int]] = None):
        self.cells = cells
        self.x, self.y, self.a, self.b = x, y, a, b
        self.eps, self.tol = float(eps), float(tol)
        self._confirmation = 0
        self._targets = (_target(y, b), _target(x, a))  # row direction reads y, column direction x
        self._stages: Dict[int, Tuple[_Direction, _Direction]] = {}

    def _stage(self, stage: Tuple[int, int], f, g) -> dict:
        count, seed = stage
        if count not in self._stages:
            self._stages[count] = (_direction(self.x, self.a, self._targets[0], count, seed),
                                   _direction(self.y, self.b, self._targets[1], count, seed + 1))
        rows, cols = self._stages[count]
        values = torch.stack((_direction_stats(rows, self._targets[0], f, g, self.eps),
                              _direction_stats(cols, self._targets[1], g, f, self.eps))).cpu()
        finite = bool(torch.isfinite(values).all())
        return dict(finite=finite, row=values[0].tolist() if finite else None,
                    col=values[1].tolist() if finite else None,
                    score=max(float(values[0, 2]), float(values[1, 2])) if finite else None)

    def _confirm(self, f, g, *, fp64):
        if len(self.x) * len(self.y) <= FULL_CHECK_PAIRS:
            errors = marginal_errors(self.x, self.y, self.a, self.b, f, g, self.eps)
            row, col = errors["row_l1"], errors["col_l1"]
            score = max(row, col)
            return dict(strategy="full_fp64", row=row, col=col, score=score,
                        accepted=math.isfinite(row) and math.isfinite(col) and score <= self.tol)

        # Reserve new random draws for every candidate reaching confirmation.
        self._confirmation += 1
        seed = 1_000_000 + 2 * self._confirmation
        count = STAGE_ONE[0]
        sides = []
        for k, (x, a, y, b, u, v) in enumerate(((self.x, self.a, self.y, self.b, f, g),
                                                 (self.y, self.b, self.x, self.a, g, f))):
            ws = _direction(x, a, self._targets[k], count, seed + k, confirm=True)
            if fp64:
                values = _fp64_deviation(x, u, ws.idx, y, v, b, self.eps)
                sides.append(_stats(torch.where(ws.importance > 0, values * ws.importance, 0.)))
            else:
                sides.append(_direction_stats(ws, self._targets[k], u, v, self.eps).tolist())
        score = max(side[2] for side in sides)
        finite = all(math.isfinite(t) for side in sides for t in side)
        record = dict(strategy="stratified_fp64" if fp64 else "stratified", seeds=(seed, seed + 1),
                      count=count, row=sides[0], col=sides[1], score=score if finite else None,
                      accepted=finite and score <= self.tol)
        if record["accepted"] and self.cells is not None:
            record["cells"] = self._confirm_cells(f, g, seed, fp64=fp64)
            record["accepted"] = all(math.isfinite(v) and v <= self.tol for v in record["cells"])
        return record

    def _confirm_cells(self, f, g, seed: int, *, fp64) -> Tuple[float, float]:
        """Estimates of both marginal L1 errors within the coarse cells that merge most."""
        joint, t = self.cells
        out = []
        for k, (cloud, x, y, b, u, v) in enumerate(((joint.source, self.x, self.y, self.b, f, g),
                                                     (joint.target, self.y, self.x, self.a, g, f))):
            idx, weight = _cell_draws(cloud, t, self.eps, CELL_SEED + seed + k)
            if fp64:
                values = torch.where(weight > 0, _fp64_deviation(x, u, idx, y, v, b, self.eps) * weight, 0.)
            else:
                # The coordinates are exact in TF32. It changes the transform by about 1e-5 eps and is four times faster.
                values = _deviation(_rows(x, idx, self._targets[k], weight), self._targets[k], u, v, self.eps, tf32=True)
            out.append(float(values.sum()))
        return tuple(out)

    def evaluate_fp64(self, f: torch.Tensor, g: torch.Tensor) -> dict:
        """The same two-stage decision on the same samples, with the statistic in fp64 (much slower: it is meant
        for one candidate, not for scheduling)."""
        def stage(spec):
            count, seed = spec
            if count not in self._stages:
                self._stages[count] = (_direction(self.x, self.a, self._targets[0], count, seed),
                                       _direction(self.y, self.b, self._targets[1], count, seed + 1))
            rows, cols = self._stages[count]
            row = _stats(_fp64_deviation(self.x, f, rows.idx, self.y, g, self.b, self.eps))
            col = _stats(_fp64_deviation(self.y, g, cols.idx, self.x, f, self.a, self.eps))
            finite = all(math.isfinite(v) for v in row + col)
            return dict(finite=finite, row=row if finite else None, col=col if finite else None,
                        score=max(row[2], col[2]) if finite else None)

        pair_finite = bool(torch.isfinite(f).all()) and bool(torch.isfinite(g).all())
        first = stage(STAGE_ONE)
        action = _stage_one_action(first, self.tol)
        final = stage(STAGE_TWO) if action == "enlarge" else first
        accepted = bool(pair_finite and final["finite"] and final["score"] <= self.tol)
        rank = first["score"] if (pair_finite and first["finite"] and first["score"] >= 0) else None
        confirmation = self._confirm(f, g, fp64=True) if accepted else None
        return dict(accepted=accepted and confirmation["accepted"], confirmation=confirmation,
                    first=first, final=final, enlarged=action == "enlarge",
                    rank=rank, pair_finite=pair_finite)

    def evaluate(self, f: torch.Tensor, g: torch.Tensor) -> dict:
        """``accepted``; ``rank``, the stage-one score used for scheduling and for the fallback
        return (None unless the pair and the score are finite); and both stage scores."""
        pair_finite = bool(torch.isfinite(f).all()) and bool(torch.isfinite(g).all())
        first = self._stage(STAGE_ONE, f, g)
        action = _stage_one_action(first, self.tol)
        final = self._stage(STAGE_TWO, f, g) if action == "enlarge" else first
        accepted = pair_finite and final["finite"] and final["score"] <= self.tol
        rank = first["score"] if (pair_finite and first["finite"] and first["score"] >= 0) else None
        confirmation = self._confirm(f, g, fp64=False) if accepted else None
        return dict(accepted=accepted and confirmation["accepted"], confirmation=confirmation,
                    first=first, final=final, enlarged=action == "enlarge",
                    rank=rank, pair_finite=pair_finite)

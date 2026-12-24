"""The part of the sampled confirmation that visits coarse cells: a coarse solution merges the points of a cell,
which can leave a large error on a few points that no plain sample of the clouds meets."""

import pytest
import torch

from flash_sinkhorn._diagnostics import marginal_errors
from flash_sinkhorn.multiscale import check, preprocess_coordinates, solve_multiscale
from flash_sinkhorn.multiscale.geometry import joint_sort

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
on_both = pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])


def _merged_pair(total, offset, seed=7):
    """A 16 x 16 x 32 grid of single points. One site holds ``total - 8191`` points, of which the first and the last
    lie ``offset`` to either side. The cloud is just above the size at which cells merge points."""
    grid = torch.cartesian_prod(*[(torch.arange(s) + .5) / s for s in (16, 16, 32)])
    grid[0], grid[-1] = 0., 1.
    k = 3000
    site = grid[k].repeat(total - 8191, 1)
    site[0, 0] -= offset
    site[-1, 0] += offset
    x = torch.cat((grid[:k], site, grid[k + 1:]))
    return x[torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))]


@on_both
@pytest.mark.parametrize("level", [30, 48, 54])
def test_draws_estimate_the_marginal_error(level, device):
    gen = torch.Generator().manual_seed(0)
    x = torch.rand(4000, 3, generator=gen)
    x[:300] = x[0]
    x[300:310] = x[0] + .002                       # strays next to many copies of one point
    a = torch.rand(4000, generator=gen) ** 4
    a[torch.randperm(4000, generator=gen)[:500]] = 0.
    a /= a.sum()
    error = torch.rand(4000, generator=gen, dtype=torch.float64).to(device)
    x, a = x.to(device), a.to(device)
    cloud = joint_sort(x, x, a, a).source
    values = []
    for seed in range(100):
        idx, weight = check._cell_draws(cloud, level, .01, seed)
        assert bool((a[idx] > 0).all()) and bool((weight > 0).all())
        values.append((error[idx] * weight).sum())
    values = torch.stack(values)
    exact = (a.double() * error).sum()             # not divided by the total mass, which may differ from one
    assert abs(values.mean() - exact) < 5 * values.std() / 10 + 1e-6


def test_factors_keep_the_total_mass():
    """The solver accepts weights that sum to one within a tolerance. The error is not divided by their sum."""
    x, a = torch.tensor([[0., 0., 0.]]), torch.tensor([1 + 2 ** -10])
    idx, weight = check._cell_draws(joint_sort(x, x, a, a).source, 0, .01, 0)
    assert idx.tolist() == [0] and weight.tolist() == [1 + 2 ** -10]


@on_both
def test_a_cell_of_vanishing_mass_is_drawn(device):
    """Both points of the pair weigh less than the rounding error of a sum over the cloud."""
    x = _merged_pair(8193, .02)
    pair = ((x[:, 0] * 16) % 1 - .5).abs().sub(.32).abs() < .01
    assert int(pair.sum()) == 2
    a = torch.ones(len(x))
    a[pair] = 1e-20
    x, a = x.to(device), (a / a.sum()).to(device)
    cloud = joint_sort(x, x, a, a).source
    level = next(t for t in range(63) if len(torch.unique(cloud.keys >> t)) <= 8192)
    idx, weight = check._cell_draws(cloud, level, .007 ** 2, 0)
    assert bool(pair.to(device)[idx].any()) and bool((weight > 0).all())


@pytest.mark.parametrize("blur,kept", [(.0075, True), (.01, False)])
def test_the_limit_weighs_extent_against_mass(monkeypatch, blur, kept):
    """Four heavier cells without extent compete with the pair for four places."""
    x = _merged_pair(8193, .01)
    pair = ((x[:, 0] * 16) % 1 - .5).abs().sub(.16).abs() < .01
    a = torch.ones(len(x))
    a[torch.nonzero(~pair).flatten()[:4]] = 4.
    a /= a.sum()
    cloud = joint_sort(x, x, a, a).source
    level = next(t for t in range(63) if len(torch.unique(cloud.keys >> t)) <= 8192)
    monkeypatch.setattr(check, "CELL_LIMIT", 4)
    idx, _ = check._cell_draws(cloud, level, blur ** 2, 0)
    assert bool(pair[idx].any()) == kept


def test_the_limit_keeps_the_cells_that_merge_most(monkeypatch):
    # Every other site holds 20 copies of its point, so the cell with the pair is the lightest one.
    x = _merged_pair(8193, .01)
    pair = ((x[:, 0] * 16) % 1 - .5).abs().sub(.16).abs() < .01
    assert int(pair.sum()) == 2
    x = torch.cat((x[~pair].repeat(20, 1), x[pair]))
    a = torch.full((len(x),), 1 / len(x))
    cloud = joint_sort(x, x, a, a).source
    level = next(t for t in range(63) if len(torch.unique(cloud.keys >> t)) <= 8192)
    monkeypatch.setattr(check, "CELL_LIMIT", 4)
    idx, _ = check._cell_draws(cloud, level, .005 ** 2, 0)
    assert len(idx) <= 8 and bool((idx >= len(x) - 2).any())


@on_both
def test_vanishing_weights_do_not_hide_an_error(device):
    """Weights lost in the running sum must not spoil the centroids of other cells."""
    x = _merged_pair(9191, .022, 8)
    a = torch.rand(len(x), generator=torch.Generator().manual_seed(9)) ** 4
    a[::50] = 1e-30
    a[1::50] = 0.
    a /= a.sum()
    x, a = x.to(device), a.to(device)
    cloud = joint_sort(x, x, a, a).source
    level = next(t for t in range(63) if len(torch.unique(cloud.keys >> t)) <= 8192)
    far = torch.nonzero(((x[:, 0] * 16) % 1 - .5).abs().sub(.352).abs() < .01).flatten()
    assert len(far) == 2
    for seed in range(5):
        idx, weight = check._cell_draws(cloud, level, .008 ** 2, seed)
        assert bool(torch.isfinite(weight).all()) and bool((weight > 0).all()) and bool((a[idx] > 0).all())
        assert bool(torch.isin(idx, far).any())    # two strays next to 998 copies: the draw by distance


@gpu
@pytest.mark.parametrize("total,offset,seed", [(8193, .36 / 32, 7), (9191, .015, 8)])  # a pair; two strays at 998 points
def test_an_error_inside_one_cell_is_not_accepted(monkeypatch, total, offset, seed):
    x = _merged_pair(total, offset, seed).cuda()
    a = torch.full((len(x),), 1 / len(x), device="cuda")
    x, y = preprocess_coordinates(x, x.clone(), a, a)
    eps, tol = .005 ** 2, .002

    def solve():
        f, g, info = solve_multiscale(x, y, a, a, eps, tol)
        errors = marginal_errors(x, y, a, a, f, g, eps)
        return max(errors["row_l1"], errors["col_l1"]), info

    error, info = solve()
    assert info.accepted and error <= tol
    assert any(c["confirmation"] and not c["accepted"] and max(c["confirmation"].get("cells", (0.,))) > tol
               for c in info.checks)
    # Without the cells the lift passes with a wrong plan.
    monkeypatch.setattr(check.SampledCheck, "_confirm_cells", lambda self, f, g, seed, *, fp64: (0., 0.))
    error, info = solve()
    assert info.accepted and info.returned == "lift" and error > 10 * tol

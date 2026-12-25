"""The default HVP solves with a stored FP64 plan when it fits, and SamplesLoss reports unconverged potentials."""

import math
import warnings

import pytest
import torch

import flash_sinkhorn.hvp as hvp_module
from flash_sinkhorn import (SamplesLoss, hvp_x_sqeuclid_from_potentials, inverse_hvp_x_sqeuclid_from_potentials,
                            sinkhorn_newton)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
EPS = 0.05 ** 2


@pytest.fixture(scope="module")
def problem():
    """A small-blur problem with accurate potentials. Streaming FP32 products are off by about 1% here."""
    gen = torch.Generator().manual_seed(0)
    x, y, v = (torch.rand(2000, 2, generator=gen).cuda() for _ in range(3))
    y = y ** 1.5
    _, g = SamplesLoss(blur=0.05, half_cost=True, debias=False, allow_tf32=False, autotune=False,
                       potentials=True)(x, y)
    f, g, info = sinkhorn_newton(x, y, eps=EPS, cost_scale=0.5, g_init=g, tol=1e-10)
    assert info.converged
    potentials = f - EPS * math.log(2000), g - EPS * math.log(2000)
    reference, info = hvp_x_sqeuclid_from_potentials(
        x.double(), y.double(), *potentials, v.double() - 0.5, eps=EPS, cost_scale=0.5, preconditioner="topk",
        cg_rtol=1e-11, cg_atol=1e-11, max_cg_iter=2000)
    assert info.cg_converged
    return x, y, potentials, v - 0.5, reference


def product(problem, **options):
    x, y, (f, g), v, _ = problem
    return hvp_x_sqeuclid_from_potentials(x, y, f.float(), g.float(), v, eps=EPS, cost_scale=0.5, autotune=False,
                                          **options)


def relative_error(actual, expected):
    return float((actual.double() - expected).norm() / expected.norm())


def test_default_is_accurate_and_returns_fp32(problem):
    result, info = product(problem)
    assert info.cg_converged and info.cg_fp64_iters == info.cg_iters > 0
    assert result.dtype == torch.float32
    assert relative_error(result, problem[-1]) < 1e-5
    streaming, _ = product(problem, preconditioner="none")
    assert relative_error(streaming, problem[-1]) > 1e-3


def test_return_type_does_not_depend_on_memory(problem, monkeypatch):
    x, y, (f, g), v, _ = problem
    for fits in (True, False):
        monkeypatch.setattr(hvp_module, "fits_in_memory", lambda *_: fits)
        result, _ = hvp_x_sqeuclid_from_potentials(x, y, f, g, v.double(), eps=EPS, cost_scale=0.5, autotune=False)
        assert result.dtype == torch.float32


def test_components_and_damping_add_up(problem):
    whole, _ = product(problem, lambda_indef=0.5)
    psd, other, _ = product(problem, return_components=True)
    torch.testing.assert_close(whole, psd + 0.5 * other, rtol=1e-3, atol=1e-6)


def test_short_budgets_and_opt_outs_do_not_store_the_plan(problem, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("stored a plan")

    monkeypatch.setattr(hvp_module, "_stored_plan", refuse)
    for options in (dict(max_cg_iter=32), dict(preconditioner="none"), dict(preconditioner="jacobi"),
                    dict(use_preconditioner=False), dict(tau2=0.0), dict(rho_y=1.0), dict(cg_backend="dense")):
        _, info = product(problem, **options)
        assert info.cg_fp64_iters == 0


def test_allocation_failures_fall_back(problem, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(hvp_module, "fits_in_memory", lambda *_: False)
        expected, _ = product(problem)
    monkeypatch.setattr(hvp_module, "fits_in_memory", lambda *_: True)
    raised = []

    def out_of_memory(*args, **kwargs):
        raised.append(1)
        raise torch.cuda.OutOfMemoryError("test")

    for owner, name in ((hvp_module.FP64Plan, "_materialize"), (hvp_module, "topk_preconditioner")):
        with monkeypatch.context() as patch:  # while the plan is stored, then later in the solve
            patch.setattr(owner, name, out_of_memory)
            result, info = product(problem)
        assert len(raised) == 1, name
        raised.clear()
        torch.testing.assert_close(result, expected, rtol=1e-3, atol=1e-6)


@pytest.mark.parametrize("fits", [True, False])
def test_marginal_error_and_detached_result(problem, monkeypatch, fits):
    monkeypatch.setattr(hvp_module, "fits_in_memory", lambda *_: fits)
    x, y, (f, g), v, _ = problem
    uniform = x.new_full((2000,), 1 / 2000)
    v = v.clone().requires_grad_(True)

    def solve(**options):
        return hvp_x_sqeuclid_from_potentials(x, y, f.float(), g.float(), v, eps=EPS, cost_scale=0.5,
                                              autotune=False, **options)

    result, info = solve()
    assert info.marginal_l1 is None and not result.requires_grad
    # Uneven target weights that the plan does not have: the error is their L1 distance. A zero tolerance
    # forces the retry when the plan is not stored.
    other = torch.where(torch.arange(2000, device="cuda") < 1000, 1.5 * uniform, 0.5 * uniform)
    _, info = solve(_weights=(uniform, other), cg_rtol=0.0, cg_atol=0.0)
    assert info.cg_fp64_iters > 0
    assert (info.cg_fp64_iters == info.cg_iters) == fits
    assert info.marginal_l1 == pytest.approx(0.5, abs=1e-3)


def test_uneven_and_zero_masses():
    gen = torch.Generator().manual_seed(1)
    x, y, v = (torch.randn(k, 2, generator=gen).cuda() for k in (40, 30, 40))
    f, g = torch.zeros(40).cuda(), torch.zeros(30).cuda()
    f[3], g[5] = -math.inf, -math.inf
    result, info = hvp_x_sqeuclid_from_potentials(x, y, f, g, v, eps=1.0, autotune=False)
    assert info.cg_fp64_iters == info.cg_iters > 0
    assert torch.isfinite(result).all() and bool((result[3] == 0).all())
    # Below the smallest mass that FP64 Top-k accepts, the default must not raise.
    g[6] = -60.0
    result, info = hvp_x_sqeuclid_from_potentials(x, y, f, g, v, eps=1.0, autotune=False)
    assert info.cg_fp64_iters < info.cg_iters or info.cg_iters == 0
    assert torch.isfinite(result).all()


def _inverse_problem():
    gen = torch.Generator().manual_seed(2)
    x, y, rhs = (0.4 * torch.randn(k, 2, generator=gen).cuda() for k in (60, 50, 60))
    f, g, info = sinkhorn_newton(x, y, eps=1.0, tol=1e-10)
    assert info.converged
    return x, y, f.float() - math.log(60), g.float() - math.log(50), rhs


def test_inverse_stores_one_plan(monkeypatch):
    monkeypatch.setattr(hvp_module, "fits_in_memory", lambda *_: True)
    stored, setups = [], []
    materialize, setup = hvp_module.FP64Plan._materialize, hvp_module.topk_preconditioner
    monkeypatch.setattr(hvp_module.FP64Plan, "_materialize", lambda self: stored.append(1) or materialize(self))
    monkeypatch.setattr(hvp_module, "topk_preconditioner", lambda *a, **k: setups.append(1) or setup(*a, **k))
    *points, rhs = _inverse_problem()
    result, info = inverse_hvp_x_sqeuclid_from_potentials(*points, rhs.requires_grad_(), eps=1.0, autotune=False)
    assert info.cg_converged and info.cg_iters > 1
    assert len(stored) == len(setups) == 1
    assert not result.requires_grad  # a graph would miss the detached inner products


def test_inverse_starts_over_when_the_stored_plan_runs_out_of_memory(monkeypatch):
    arguments = _inverse_problem()
    with monkeypatch.context() as patch:
        patch.setattr(hvp_module, "fits_in_memory", lambda *_: False)
        expected, _ = inverse_hvp_x_sqeuclid_from_potentials(*arguments, eps=1.0, autotune=False)
    monkeypatch.setattr(hvp_module, "fits_in_memory", lambda *_: True)
    real, stored, streamed = hvp_module._hvp_from_plan, [], []

    def fail_third_stored_product(plan, direction, **options):
        if isinstance(plan, hvp_module.FP64Plan):
            stored.append(1)
            if len(stored) == 3:
                raise torch.cuda.OutOfMemoryError("test")
        else:
            streamed.append(direction.clone())
        return real(plan, direction, **options)

    monkeypatch.setattr(hvp_module, "_hvp_from_plan", fail_third_stored_product)
    result, info = inverse_hvp_x_sqeuclid_from_potentials(*arguments, eps=1.0, autotune=False)
    assert info.cg_converged and len(stored) == 3
    # The outer iteration started again from its right-hand side.
    assert torch.equal(streamed[0].reshape(-1).float(), arguments[-1].reshape(-1))
    torch.testing.assert_close(result, expected, rtol=1e-4, atol=1e-5)


def _marginal_warnings(points, **options):
    index = 0 if len(points) == 2 else 1  # (x, y) or (a, x, b, y)
    points = list(points)
    x = points[index] = points[index].clone().requires_grad_(True)
    loss = SamplesLoss(half_cost=True, debias=False, autotune=False, allow_tf32=False, **options)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        grad, = torch.autograd.grad(loss(*points), x, create_graph=True)
        torch.autograd.grad(grad.square().sum(), x)
    return [w for w in caught if "potentials have not converged" in str(w.message)]


@pytest.mark.parametrize("weighted", [False, True])
def test_double_backward_warns_about_unconverged_potentials(problem, weighted):
    points = problem[0][:500], problem[1][:400]
    if weighted:  # uneven weights, and a point without mass
        a, b = torch.rand(500).cuda(), torch.rand(400).cuda()
        a[0] = 0
        points = a, points[0], b, points[1]
    annealing = [2.0 * 0.8 ** k for k in range(20) if 2.0 * 0.8 ** k > 0.04]
    assert len(_marginal_warnings(points, blur=0.1)) == 1
    assert not _marginal_warnings(points, eps_list=annealing + [0.04] * 300)


def test_no_marginal_warning_for_relaxed_problems(problem):
    assert not _marginal_warnings((problem[0][:500], problem[1][:400]), blur=0.2, reach=1.0)

"""CPU regressions for the FP64 Top-k solve and Newton verification."""

import math

import pytest
import torch

import flash_sinkhorn.newton as newton
from flash_sinkhorn import (
    SamplesLoss,
    hvp_x_sqeuclid_from_potentials as hvp,
    implicit_grad_x_from_potentials as adjoint,
    sinkhorn_newton as solve,
)
from flash_sinkhorn.kernels._topk import solve_target


def vec(*values):
    return torch.tensor(values, dtype=torch.float64)


def cloud(*values):
    return vec(*values)[:, None]


@pytest.mark.parametrize("y,eps,tol", [
    ((2, 3), 1e-15, 1e-6), ((1, 1), 2.**-50, 1e-6), ((1, 7), 1e-5, 1e-12),
])
def test_exact_squared_cost(y, eps, tol):
    Y = vec(*y)[None]
    f, g, info = solve(torch.zeros_like(Y), Y, eps=eps, tol=tol)
    cost = sum(t*t for t in y)  # exact integer arithmetic
    error = abs(math.expm1(math.fsum([f.item(), g.item(), -cost]) / eps))
    print("distance", cost, f.item(), g.item(), info, "actual", error)
    assert info.converged == (error <= tol)
    assert info.marginal_l1 == pytest.approx(error, abs=1e-15)


@pytest.mark.parametrize("scale", [2., 4.])
def test_pre_scaling_common_translation(scale):
    X = cloud(1e308)
    f, g, info = solve(X, X, eps=1., cost_scale=scale)
    print("translation", scale, info)
    assert info.converged and info.marginal_l1 == 0 and (f + g).item() == 0


@pytest.mark.parametrize("scale,distance", [(1e308, 1e-154), (1e-320, 1e160)])
def test_finite_scaled_cost(scale, distance):
    f, g, info = solve(cloud(0), cloud(distance), eps=1., cost_scale=scale)
    cost = (scale * distance) * distance
    print("scale", scale, cost, f.item(), g.item(), info)
    assert info.converged and (f + g).item() == pytest.approx(cost, rel=1e-14)


def test_newton_streamed_cg_confirmation():
    # The centered inputs to the first solve for x=[0], y=[0, 2**25].
    X, Y = cloud(-2.**24), cloud(-2.**24, 2.**24)
    a, b, g = vec(1), vec(.5, .5), vec(4, 2.**50)
    p = newton._Point(X, Y, a, b, g, 1., 1., False)
    plan = p.plan(X, Y, a, b, 1., 1.)
    P = next(plan.tiles())[2]
    z, cg, _ = solve_target(plan, a, p.c, b, 1e-4, p.r, max_iter=250, rtol=.03)
    # With one source the original row-balanced matrix has just one row c.
    def check(Q):
        A = torch.diag(p.c + 1e-4*b) - Q.T @ Q
        return float(((p.r - A @ z) / b.sqrt()).norm())
    limit = .03 * cg.cg_initial_residual
    print("streamed", P.tolist(), "columns", p.c.tolist(), "z", z.tolist(),
          cg, "limit", limit, "supplied", check(P), "row-balanced", check(p.c[None]))
    assert cg.cg_converged and check(P) <= limit and check(p.c[None]) <= limit
    assert cg.cg_residual == pytest.approx(check(P), abs=1e-13)
    torch.testing.assert_close(P[0], vec(4, 0).softmax(0), rtol=1e-14, atol=1e-15)


@pytest.mark.parametrize("store", [False, True])
def test_newton_large_gauge_row_mass(store):
    X, Y = cloud(0), cloud(0, 0)
    a, b, g = vec(1), vec(.5, .5), vec(2.**53, 2.**53 + 2)
    p = newton._Point(X, Y, a, b, g, 1., 1., store)
    plan = p.plan(X, Y, a, b, 1., 1.)
    P = next(plan.tiles())[2]
    z, cg, _ = solve_target(plan, a, p.c, b, 1e-4, p.r, max_iter=250, rtol=.03)
    A = torch.diag(p.c + 1e-4*b) - P.T @ P
    actual = float(((p.r - A @ z) / b.sqrt()).norm())
    print("gauge", store, P.tolist(), float(P.sum()), cg, "actual", actual)
    assert float(P.sum()) == pytest.approx(1., abs=1e-15)
    torch.testing.assert_close(P[0], vec(0, 2).softmax(0), rtol=1e-14, atol=1e-15)
    assert cg.cg_converged and actual <= .03 * cg.cg_initial_residual


def test_newton_accepted_step_reduces_returned_plan_error():
    X, Y = cloud(0), cloud(0, 2.**26)
    a, b, g0 = vec(1), vec(.25, .75), vec(.125, 2.**52)
    errors = []
    for budget in (0, 1):
        f, g, info = solve(X, Y, a, b, eps=1., g_init=g0, sweeps=0, max_steps=budget, tol=1e-12)
        col = [float(w)*math.exp(math.fsum((f.item(), float(u), -c)))
               for w, u, c in zip(b, g, [0., 2.**52])]
        error = max(abs(sum(col)-1.), sum(abs(q-float(w)) for q, w in zip(col, b)))
        print("trial", budget, info, "actual", error)
        assert info.marginal_l1 == pytest.approx(error, abs=1e-15)
        errors.append(error)
    assert not info.steps or errors[1] < errors[0]


@pytest.mark.parametrize("d", [5.75, 5.80, 5.81])
def test_nearly_deterministic_budget(d):
    X = cloud(-d/2, d/2)
    f = X.new_full((2,), .5*math.log(2/(1+math.exp(-d*d)))) - X[:, 0].square()
    dx, info = adjoint(X, X, f, f, vec(0, 0), vec(1, -1), eps=1., tau2=0., preconditioner="topk")
    print("budget", d, dx.flatten().tolist(), info)
    assert info.cg_converged and info.cg_iters <= 100
    torch.testing.assert_close(dx, torch.full_like(dx, d), atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize("steps", [0, 100])
def test_tiny_eps_residual_units(steps):
    dx, info = adjoint(cloud(0), cloud(-1, 1), vec(0), vec(0, 0), vec(0), vec(1, -1),
                       eps=1e-200, tau2=0., preconditioner="topk", max_cg_iter=steps)
    print("tiny rhs", steps, dx.item(), info)
    if steps:
        assert info.cg_converged and dx.item() == pytest.approx(4., abs=1e-14)
    else:
        assert not info.cg_converged and info.cg_residual == pytest.approx(2., abs=1e-14)


def test_tiny_eps_newton():
    eps = 1e-200
    _, _, info = solve(cloud(0), cloud(0, 0), g_init=vec(eps, -eps), eps=eps, sweeps=0)
    print("tiny newton", info)
    assert info.converged and info.cg_iters > 0 and info.marginal_l1 <= 1e-6


def test_shifted_target_moment():
    L = 2.**54
    dx, info = adjoint(cloud(0), cloud(L, L+4, L+8), vec(0), vec(0, 0, 0),
                       vec(0), vec(-4, -3, 7), eps=1., tau2=0., preconditioner="topk")
    print("target moment", dx.item(), info)
    assert info.cg_converged and dx.item() == pytest.approx(-2*(-3*4+7*8), abs=1e-11)


def test_singleton_hvp_diagonal():
    L = 2.**28
    out, info = hvp(cloud(0), cloud(L), vec(0), vec(L*L), cloud(1), eps=1., preconditioner="topk")
    print("singleton HVP", out.item(), info)
    assert info.cg_converged and out.item() == 2.


@pytest.mark.parametrize("bad", [dict(max_steps=.5), dict(max_steps=math.nan),
                                 dict(sweeps=.5), dict(topk=1.5)])
def test_integer_controls(bad):
    with pytest.raises(ValueError):
        solve(cloud(0), cloud(0, 0), eps=1., g_init=vec(1, -1), **{"sweeps": 0, **bad})


def test_samples_loss_width():
    with pytest.raises(ValueError):
        SamplesLoss(hvp_preconditioner="topk", hvp_topk=1.5)


def test_hvp_width():
    with pytest.raises(ValueError):
        hvp(cloud(0), cloud(0, 0), vec(0), vec(-math.log(2), -math.log(2)), cloud(1),
            eps=1., preconditioner="topk", topk=1.5)

"""Algorithm checks for the Top-k Chebyshev preconditioner against dense FP64 matrices."""
import math

import pytest
import torch

import flash_sinkhorn.hvp as hvp_module
from flash_sinkhorn import SamplesLoss, hvp_x_sqeuclid_from_potentials, inverse_hvp_x_sqeuclid_from_potentials
from flash_sinkhorn.hvp import geomloss_to_ott_potentials
from flash_sinkhorn.kernels import _topk
from flash_sinkhorn.kernels._topk import DAMPING, TARGET_RESIDUAL, FP64Plan, topk_preconditioner

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
devices = ["cpu", pytest.param("cuda", marks=gpu)]


def problem(n=11, m=7, d=2, eps=.3, cost_scale=1., seed=0, device="cpu", iters=2000):
    """A converged rectangular plan with unequal masses, in OTT potentials."""
    gen = torch.Generator().manual_seed(seed)
    x, y, v = (torch.randn(k, d, generator=gen, dtype=torch.float64) for k in (n, m, n))
    a = torch.rand(n, generator=gen, dtype=torch.float64) + .1
    b = torch.rand(m, generator=gen, dtype=torch.float64) + .1
    a, b = a / a.sum(), b / b.sum()
    C = cost_scale * torch.cdist(x, y).square()
    f, g = torch.zeros_like(a), torch.zeros_like(b)
    for _ in range(iters):
        f = eps * a.log() - eps * torch.logsumexp((g - C) / eps, 1)
        g = eps * b.log() - eps * torch.logsumexp((f[:, None] - C) / eps, 0)
    P = torch.exp((f[:, None] + g - C) / eps)
    return tuple(t.to(device) for t in (x, y, f, g, v, P))


def normalized(P, w, omega):
    """Dense A and its gauge."""
    r, c = P.sum(1), P.sum(0)
    A = c.diag() - P.T @ (P / r[:, None]) + omega * w.diag()
    root = w.sqrt()
    return A / root / root[:, None], root / root.norm()


def dense_hvp(x, y, P, v, eps, c, omega_diag):
    """Direct solve of the full block system with a target shift."""
    n = len(x)
    a, b = P.sum(1), P.sum(0)
    diff = x[:, None] - y
    R = 2 * c * (diff * v[:, None]).sum(-1)
    M = torch.cat((torch.cat((a.diag(), P), 1), torch.cat((P.T, (b + omega_diag).diag()), 1)))
    rhs = torch.cat(((P * R).sum(1), (P * R).sum(0)))
    dual = torch.linalg.pinv(M, hermitian=True, rtol=1e-13) @ rhs
    dP = P * (dual[:n, None] + dual[n:] - R) / eps
    return 2 * c * (a[:, None] * v + (dP[..., None] * diff).sum(1))


@pytest.mark.parametrize("entries", [1 << 24, 14, 1])
@pytest.mark.parametrize("cache", [True, False])
def test_plan_scan_matches_dense(monkeypatch, entries, cache):
    monkeypatch.setattr(FP64Plan, "_TILE_ENTRIES", entries)
    x, y, f, g, _, P = problem(cost_scale=.5)
    plan = FP64Plan(x, y, f, g, eps=.3, cost_scale=.5, cache=cache)
    r, c = P.sum(1), P.sum(0)
    torch.testing.assert_close(plan.apply(torch.ones_like(g), 1), r)
    torch.testing.assert_close(plan.apply(torch.ones_like(f), 0), c)
    values, columns, gram = plan.topk(3, r)
    torch.testing.assert_close(gram, (P.square() / r[:, None]).sum(0))
    torch.testing.assert_close(values, P.topk(3).values)
    torch.testing.assert_close(P.gather(1, columns), values)
    z = torch.randn_like(g)
    torch.testing.assert_close(plan.coupling(z, r), P.T @ (P @ z / r))


@pytest.mark.parametrize("k", [2, 4, 40])
@pytest.mark.parametrize("weights", ["mass", "unit", "target"])
@pytest.mark.parametrize("omega", [0., 1e-3])
def test_preconditioner_matches_dense_formula(k, weights, omega):
    x, y, f, g, _, P = problem()
    P = P * torch.linspace(.8, 1.3, len(g), dtype=P.dtype)  # c != b, as in a Newton step
    plan = FP64Plan(x, y, f, g, eps=.3, cache=True)
    plan.P = P
    r, c = P.sum(1), P.sum(0)
    w = {"mass": c, "unit": torch.ones_like(c), "target": torch.full_like(c, 1 / len(c))}[weights]
    A, e = normalized(P, w, omega)
    pre = topk_preconditioner(plan, r, c, w, omega, k=k)
    omega_pre = omega or 1e-5
    J = A.diag() - omega + omega_pre
    kept = P.topk(min(k, len(c)))
    Pk = torch.zeros_like(P).scatter_(1, kept.indices, kept.values)
    G = Pk.T @ (Pk / r[:, None]) / w.sqrt() / w.sqrt()[:, None]
    K = (G - G.diag().diag()) / J.sqrt() / J.sqrt()[:, None]
    assert pre.degree > 0 and not pre.fallback
    assert pre.radius >= DAMPING * torch.linalg.eigvalsh(K).abs().max() * (1 - 1e-12)
    S = torch.eye(len(c), dtype=P.dtype) - DAMPING * K
    lam, V = torch.linalg.eigh(S)
    t = (lam - 1) / pre.radius
    p = sum(q * torch.cos(j * torch.arccos(t.clamp(-1, 1))) for j, q in enumerate(pre.coefficients))
    # The interpolant inverts the surrogate to the residual that chose its degree.
    assert (1 - lam * p).abs().max() <= _topk._chebyshev_residual(pre.degree, pre.radius) + 1e-12
    assert pre.degree == _topk.MAX_DEGREE or _topk._chebyshev_residual(pre.degree, pre.radius) <= TARGET_RESIDUAL
    proj = torch.eye(len(c), dtype=P.dtype) - e[:, None] * e
    B = proj @ (V * p @ V.T / J.sqrt() / J.sqrt()[:, None]) @ proj
    got = torch.stack([pre(col) for col in torch.eye(len(c), dtype=P.dtype)], 1)
    torch.testing.assert_close(got, B, rtol=1e-10, atol=1e-10)
    assert torch.linalg.eigvalsh(got)[1] > 0


def test_isolated_target_keeps_its_diagonal():
    """In FP32 the diagonal of this plan cancels to zero."""
    q = 2. ** -25
    P = torch.tensor([[1., q], [q, 1.]], dtype=torch.float64)
    plan = FP64Plan(*(torch.zeros(2, 1),) * 2, *(torch.zeros(2),) * 2, eps=1., cache=True)
    plan.P = P
    r, c = P.sum(1), P.sum(0)
    _, _, gram = plan.topk(0, r)
    torch.testing.assert_close(c - gram, torch.full((2,), 2 * q / (1 + q), dtype=torch.float64), rtol=1e-7, atol=0.)
    single = P.float()
    assert (single.sum(0) - (single.square() / single.sum(1)[:, None]).sum(0) == 0).all()


def test_degenerate_setups():
    x, y, f, g, _, P = problem()
    r, c = P.sum(1), P.sum(0)
    plan = FP64Plan(x, y, f, g, eps=.3)
    jacobi = topk_preconditioner(plan, r, c, c, 0., k=1)
    A, e = normalized(P, c, 1e-5)
    v = torch.randn_like(c)
    v = v - e * (e @ v)
    t = v / A.diag()
    torch.testing.assert_close(jacobi(v), t - e * (e @ t))
    assert jacobi.degree == 0 and not jacobi.fallback
    separate = FP64Plan(x, y, f, g, eps=.3, cache=True)
    separate.P = torch.eye(len(f), len(c), dtype=P.dtype) + 0.
    row = separate.P.sum(1).clamp_min(1.)
    assert topk_preconditioner(separate, row, separate.P.sum(0), torch.ones_like(c), 1e-3, k=3).degree == 0
    broken = topk_preconditioner(plan, r, c * 0, c, 1e-12, k=3)
    assert broken.fallback == "invalid diagonal"
    torch.testing.assert_close(broken(v), v)


@pytest.mark.parametrize("device", devices)
@pytest.mark.parametrize("shift_mode", ["raw", "mass"])
@pytest.mark.parametrize("tau2,cost_scale", [(0., 1.), (1e-3, .5), (1e-5, 1.)])
@pytest.mark.parametrize("shape", [(11, 7), (6, 9)])
def test_hvp_matches_full_block_solve(device, shift_mode, tau2, cost_scale, shape):
    eps = .3
    x, y, f, g, v, P = problem(*shape, eps=eps, cost_scale=cost_scale, device=device)
    shift = eps * tau2 * (P.sum(0) if shift_mode == "mass" else torch.ones_like(g))
    ref = dense_hvp(x, y, P, v, eps, cost_scale, shift)
    kwargs = dict(eps=eps, cost_scale=cost_scale, tau2=tau2, shift_mode=shift_mode, preconditioner="topk", topk=4,
                  cg_rtol=1e-12, cg_atol=0.)
    out, info = hvp_x_sqeuclid_from_potentials(x, y, f, g, v, **kwargs)
    assert out.dtype == torch.float64 and info.cg_converged and info.topk_degree > 0
    torch.testing.assert_close(out, ref, rtol=1e-8, atol=1e-9)
    first, second, _ = hvp_x_sqeuclid_from_potentials(x, y, f, g, v, return_components=True, **kwargs)
    torch.testing.assert_close(first + second, out)
    start = torch.linspace(-1, 1, len(y), dtype=torch.float64, device=device)
    warm, _ = hvp_x_sqeuclid_from_potentials(x, y, f, g, v, cg_x0=start, **kwargs)
    torch.testing.assert_close(warm, ref, rtol=1e-8, atol=1e-9)
    single, _ = hvp_x_sqeuclid_from_potentials(x, y, f, g, v.float(), **kwargs)
    assert single.dtype == torch.float32


def test_first_step_uses_the_preconditioner(monkeypatch):
    """CG reaches the same answer without preconditioning, so look at one step."""
    x, y, f, g, v, P = problem(eps=.1)
    r, c = P.sum(1), P.sum(0)
    A, e = normalized(P, c, 0.)
    seen = []
    original = hvp_module.conjugate_gradient

    def record(matvec, rhs, **kwargs):
        first = []

        def spy(p):
            first.append(p.clone())
            return matvec(p)
        apply = kwargs["preconditioner"]
        calls = []

        def observe(v):
            calls.append(v.clone())
            return apply(v)

        kwargs["preconditioner"] = observe
        out = original(spy, rhs, **kwargs)
        torch.testing.assert_close(calls[0], rhs)
        seen.append((rhs, first[0], out[0]))
        return out

    monkeypatch.setattr(hvp_module, "conjugate_gradient", record)
    _, info = hvp_x_sqeuclid_from_potentials(x, y, f, g, v, eps=.1, tau2=0., preconditioner="topk", topk=4,
                                             max_cg_iter=1, cg_rtol=0., cg_atol=0.)
    assert info.topk_degree > 0 and not info.topk_fallback
    (h, direction, step), = seen
    Q = torch.eye(len(c), dtype=P.dtype) - e[:, None] * e
    F = P * (2 * (x[:, None] - y) * v[:, None]).sum(-1)
    b = Q @ ((F.sum(0) - P.T @ (F.sum(1) / r)) / c.sqrt())
    b = b / b.norm()
    torch.testing.assert_close(h, b, rtol=1e-9, atol=1e-12)
    J = A.diag() + 1e-5
    idx = P.argsort(dim=1, descending=True)[:, :4]
    kept = torch.zeros_like(P).scatter_(1, idx, P.gather(1, idx))
    K = kept.T @ (kept / r[:, None])
    K.fill_diagonal_(0.)
    z = (c * J).sqrt()
    K = K / z / z[:, None]
    upper = ((K @ z) / z).max().item()
    for _ in range(20):
        z = z + K @ z
        z = z / z.norm()
    radius = .98 * min(upper, ((K @ z) / z).max().item(), 1 / (1 + 1e-5))
    a = math.acosh(1 / radius)
    degree = next((j for j in range(1, 17) if math.cosh((j + 1) * a) >= 10), 16)
    assert info.topk_degree == degree
    lam, V = torch.linalg.eigh(K)
    t = (.98 * lam / radius).clamp(-1, 1)
    R = torch.cos((degree + 1) * t.acos()) / math.cosh((degree + 1) * a)
    p = (1 - R) / (1 - .98 * lam)
    expected = Q @ ((V @ (p * (V.T @ (b / J.sqrt())))) / J.sqrt())
    torch.testing.assert_close(direction, expected, rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(step, expected * (h @ expected) / (expected @ A @ expected), rtol=1e-9, atol=1e-12)

    def angle(z):
        return float(z @ direction / z.norm() / direction.norm())
    jacobi = h / (A.diag() + 1e-5)
    jacobi = jacobi - e * (e @ jacobi)
    assert angle(h) < .999 and angle(jacobi) < .999


def test_preconditioner_reduces_iterations():
    x, y, f, g, v, _ = problem(60, 50, eps=.02, iters=20000)
    counts = {k: hvp_x_sqeuclid_from_potentials(
        x, y, f, g, v, eps=.02, tau2=0., preconditioner="topk", topk=k, max_cg_iter=2000, cg_rtol=1e-8, cg_atol=0.,
    )[1] for k in (1, 20)}
    assert all(i.cg_converged for i in counts.values())
    assert counts[20].cg_iters < counts[1].cg_iters


@pytest.mark.parametrize("mode", ["none", "jacobi", "neumann"])
@pytest.mark.parametrize("tau2", [1e-2, 1e-1])
def test_mass_shift_with_existing_preconditioners(mode, tau2):
    eps = .5
    x, y, f, g, v, P = problem(eps=eps)
    ref = dense_hvp(x, y, P, v, eps, 1., eps * tau2 * P.sum(0))
    out, info = hvp_x_sqeuclid_from_potentials(
        *(t.float() for t in (x, y, f, g, v)), eps=eps, tau2=tau2, shift_mode="mass", preconditioner=mode,
        cg_backend="dense", cg_rtol=5e-6)
    assert info.cg_converged
    torch.testing.assert_close(out.double(), ref, rtol=2e-4, atol=2e-5)
    raw = dense_hvp(x, y, P, v, eps, 1., eps * tau2 * torch.ones_like(g))
    assert (raw - ref).norm() > 1e-2 * ref.norm()


def test_zero_weights_and_constant_mode():
    x, y, f, g, v, P = problem()
    ref, _ = hvp_x_sqeuclid_from_potentials(x, y, f, g, v, eps=.3, preconditioner="topk", topk=4, cg_rtol=1e-12)

    def grow(t, value):
        return torch.cat((t[:2], torch.full_like(t[:1], value), t[2:]))
    out, info = hvp_x_sqeuclid_from_potentials(
        grow(x, 1e30), grow(y, -1e30), grow(f, -math.inf), grow(g, -math.inf), grow(v, 5.),
        eps=.3, preconditioner="topk", topk=4, cg_rtol=1e-12)
    assert info.cg_converged
    torch.testing.assert_close(torch.cat((out[:2], out[3:])), ref, rtol=1e-8, atol=1e-9)
    assert (out[2] == 0).all()
    one, info = hvp_x_sqeuclid_from_potentials(x, y[:1], f, g[:1], v, eps=.3, preconditioner="topk")
    assert info.cg_converged and torch.isfinite(one).all()


def test_setup_is_reused(monkeypatch):
    x, y, f, g, v, _ = problem()
    built = []
    original = hvp_module.topk_preconditioner
    monkeypatch.setattr(hvp_module, "topk_preconditioner", lambda *a, **k: built.append(1) or original(*a, **k))
    plan = FP64Plan(x, y, f, g, eps=.3)
    for scale in (1., 2.):
        hvp_x_sqeuclid_from_potentials(x, y, f, g, v * scale, eps=.3, preconditioner="topk", _plan=plan)
    assert len(built) == 1
    hvp_x_sqeuclid_from_potentials(x, y, f, g, v, eps=.3, tau2=1e-3, preconditioner="topk", _plan=plan)
    assert len(built) == 2


def test_rejected_options():
    x, y, f, g, v, _ = problem()
    for bad in (dict(shift_mode="other"), dict(preconditioner="topk", rho_x=1.), dict(shift_mode="mass", rho_y=1.),
                dict(preconditioner="topk", topk=0), dict(preconditioner="topk", cg_backend="compiled")):
        with pytest.raises(ValueError):
            hvp_x_sqeuclid_from_potentials(x, y, f, g, v, eps=.3, **bad)
    with pytest.raises(ValueError, match="positive mass"):
        hvp_x_sqeuclid_from_potentials(x, y, f - 1e4, g, v, eps=.3, preconditioner="topk")
    with pytest.raises(ValueError):
        SamplesLoss(hvp_shift_mode="other")


@gpu
def test_double_backward_and_inverse():
    gen = torch.Generator(device="cuda").manual_seed(0)
    x, y, v = (torch.randn(200, 3, device="cuda", generator=gen) for _ in range(3))
    x.requires_grad_()
    out = {}
    for mode in ("auto", "topk"):
        loss = SamplesLoss(eps_list=[.5] * 200, hvp_preconditioner=mode, hvp_shift_mode="mass", autotune=False)
        grad, = torch.autograd.grad(loss(x, y), x, create_graph=True)
        out[mode], = torch.autograd.grad((grad * v).sum(), x)
    torch.testing.assert_close(out["topk"], out["auto"], rtol=1e-3, atol=1e-6)
    a = x.new_full((200,), 1 / 200)
    f, g = SamplesLoss(eps_list=[.5] * 200, potentials=True, autotune=False)(x.detach(), y)
    f, g = geomloss_to_ott_potentials(f, g, a, a, eps=.5)
    gr = torch.randn(200, 3, device="cuda", generator=gen) * 1e-3
    _, info = inverse_hvp_x_sqeuclid_from_potentials(x.detach(), y, f, g, gr, eps=.5, preconditioner="topk",
                                                     max_outer_iter=3, autotune=False)
    assert "unconfirmed" not in info.diagnostic_msg


def test_tiny_active_masses_are_rejected():
    """Clamping them would report a converged product of the wrong sign."""
    x = torch.tensor([[0.], [1.]], dtype=torch.float64)
    r = x.new_tensor([1 - 1e-11, 1e-11])
    v = x.new_tensor([[0.], [1e11]])
    for mode in ("none", "auto", "topk"):
        with pytest.raises(ValueError, match="positive mass"):
            hvp_x_sqeuclid_from_potentials(x, x[:1], r.log() + x[:, 0].square(), x.new_zeros(1), v, eps=1.,
                                           cg_backend="dense", shift_mode="mass", preconditioner=mode)


def test_mass_retry_keeps_the_fp32_iterate():
    """The FP64 plan has other column sums, so the iterate must change coordinates."""
    from flash_sinkhorn.kernels._schur import TransportPlan

    gen = torch.Generator().manual_seed(4)
    x = (torch.arange(20, dtype=torch.float64) - 9.5)[:, None]
    y = x + .1 * x.sin()
    a = torch.rand(20, dtype=torch.float64, generator=gen) + .1
    g = x[:, 0].sin()
    f = (a / a.sum()).log() - torch.logsumexp(g - (x - y.T).square(), 1)
    v = torch.randn(20, 1, dtype=torch.float32, generator=gen)
    plan = TransportPlan(x, y, f, g, eps=1., dense=True)
    _, info = hvp_module._hvp_from_plan(plan, v, backend="streaming", mode="auto", mass_shift=True, rho_x=None,
                                        rho_y=None, tau2=1e-5, max_cg_iter=34, cg_atol=0., cg_rtol=1e-8)
    assert info.cg_converged and info.cg_fp64_iters > 0

"""Top-k implicit gradients against autograd through a converged dense Sinkhorn solve."""
import pytest
import torch

from flash_sinkhorn import implicit_grad_x_from_potentials

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def problem(n, m, eps, cost_scale, seed=0, iters=1500):
    gen = torch.Generator().manual_seed(seed)
    draw = lambda *s: torch.randn(*s, generator=gen, dtype=torch.float64)
    x, y, gf, gg = draw(n, 2), draw(m, 2), draw(n), draw(m)
    a, b = draw(n).sigmoid(), draw(m).sigmoid()
    a, b = a / a.sum(), b / b.sum()
    gg = gg + (gf.sum() - gg.sum()) / m
    z = x.clone().requires_grad_()
    C = cost_scale * torch.cdist(z, y).square()
    g = torch.zeros(m, dtype=torch.float64)
    for _ in range(iters):
        f = -eps * torch.logsumexp((g - C) / eps + b.log(), 1)
        g = -eps * torch.logsumexp((f[:, None] - C) / eps + a.log()[:, None], 0)
    f = -eps * torch.logsumexp((g - C) / eps + b.log(), 1)
    ref, = torch.autograd.grad((gf * f).sum() + (gg * g).sum(), z)
    f, g = f.detach() - cost_scale * x.square().sum(1), g.detach() - cost_scale * y.square().sum(1)
    return (x, y, f, g, gf, gg), dict(eps=eps, cost_scale=cost_scale, log_a=a.log(), log_b=b.log()), ref


@pytest.mark.parametrize("shape", [(9, 6), (5, 8)])
@pytest.mark.parametrize("cost_scale", [1., .5])
@pytest.mark.parametrize("k", [1, 4])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_matches_autograd(shape, cost_scale, k, device):
    args, kwargs, ref = problem(*shape, .4, cost_scale)
    args = [t.to(device) for t in args]
    kwargs.update(log_a=kwargs["log_a"].to(device), log_b=kwargs["log_b"].to(device))
    out, info = implicit_grad_x_from_potentials(*args, **kwargs, tau2=0., preconditioner="topk", topk=k,
                                                cg_rtol=1e-11, cg_atol=0.)
    assert info.cg_converged and out.dtype == torch.float64 and (info.topk_degree > 0) == (k > 1)
    torch.testing.assert_close(out.cpu(), ref, rtol=1e-8, atol=1e-9)


@pytest.mark.parametrize("shift_mode", ["raw", "mass"])
def test_shift_matches_full_adjoint_solve(shift_mode):
    (x, y, f, g, gf, gg), kwargs, _ = problem(8, 6, .4, .5)
    eps, c, tau2 = .4, .5, 1e-2
    P = torch.exp((f[:, None] + c * x.square().sum(1)[:, None] + g + c * y.square().sum(1)
                   - c * torch.cdist(x, y).square()) / eps + kwargs["log_a"][:, None] + kwargs["log_b"])
    r, s = P.sum(1), P.sum(0)
    shift = eps * tau2 * (s if shift_mode == "mass" else torch.ones_like(s))
    M = torch.cat((torch.cat((r.diag(), P), 1), torch.cat((P.T, (s + shift).diag()), 1)))
    # The solver leaves the shifted system on the complement of the constant mode.
    lam = torch.linalg.solve(M, eps * torch.cat((gf, gg)))
    ref = (2 * c / eps) * (P[..., None] * (lam[:8, None] + lam[8:])[..., None] * (x[:, None] - y)).sum(1)
    out, info = implicit_grad_x_from_potentials(x, y, f, g, gf, gg, **kwargs, tau2=tau2, shift_mode=shift_mode,
                                                preconditioner="topk", topk=4, cg_rtol=1e-12, cg_atol=0.)
    assert info.cg_converged
    torch.testing.assert_close(out, ref, rtol=1e-8, atol=1e-9)


def test_preconditioner_reaches_cg():
    args, kwargs, _ = problem(40, 30, .05, 1., iters=4000)
    counts = {}
    for k in (1, 12):
        _, info = implicit_grad_x_from_potentials(*args, **kwargs, tau2=0., preconditioner="topk", topk=k,
                                                  max_cg_iter=1000, cg_rtol=1e-8, cg_atol=0.)
        assert info.cg_converged
        counts[k] = info.cg_iters
    assert counts[12] < counts[1]


def test_options_and_marginals():
    args, kwargs, _ = problem(5, 4, .4, 1.)
    for bad in (dict(preconditioner="jacobi"), dict(shift_mode="mass"), dict(preconditioner="topk", topk=0),
                dict(preconditioner="topk", shift_mode="x"), dict()):
        with pytest.raises(ValueError):
            implicit_grad_x_from_potentials(*args, **kwargs, **bad)
    with pytest.raises(ValueError, match="positive marginals"):
        implicit_grad_x_from_potentials(*args[:2], args[2] - 1e5, *args[3:], **kwargs, preconditioner="topk")
    single = [t.float() for t in args]
    out, _ = implicit_grad_x_from_potentials(*single, **kwargs, preconditioner="topk")
    assert out.dtype == torch.float32


@gpu
def test_end_to_end_agrees_with_fp32():
    from flash_sinkhorn import implicit_grad_x
    gen = torch.Generator(device="cuda").manual_seed(0)
    x, y = (torch.randn(300, 3, device="cuda", generator=gen) for _ in range(2))
    a = x.new_full((300,), 1 / 300)
    gf, gg = (torch.randn(300, device="cuda", generator=gen) for _ in range(2))
    gg = gg + (gf.sum() - gg.sum()) / 300
    out = [implicit_grad_x(x, y, a, a, gf, gg, eps=1., n_iters=300, max_cg_iter=1000, autotune=False, **k)
           for k in (dict(), dict(preconditioner="topk"))]
    assert all(info.cg_converged for _, info in out)
    torch.testing.assert_close(out[0][0], out[1][0], rtol=2e-3, atol=2e-3 * float(out[1][0].abs().max()))


def test_nearly_disconnected_two_targets():
    # By symmetry the two cross edges in the adjoint carry -1/2 and +1/2.
    x = torch.tensor([[-3.05], [3.05]], dtype=torch.float64)
    log_w = x.new_full((2,), .5).log()
    f = -.5 * (log_w + torch.exp(x.new_tensor(-6.1 ** 2)).log1p()) - x[:, 0].square()
    dx, info = implicit_grad_x_from_potentials(
        x, x, f, f, x.new_zeros(2), x.new_tensor([1., -1.]), log_a=log_w, log_b=log_w,
        eps=1., tau2=0., preconditioner="topk")
    assert info.cg_converged
    torch.testing.assert_close(dx, torch.full_like(x, 6.1), rtol=1e-11, atol=1e-11)


def test_flashstyle_preserves_weights_at_large_norms():
    x = torch.tensor([[2.**28, 0.], [-2.**28, 0.]], dtype=torch.float64)
    y = x.new_tensor([[0., 0.], [0., 1.]])
    f = x.new_zeros(2)
    a = x.new_tensor([.25, .75])
    dx, info = implicit_grad_x_from_potentials(
        x, y, f, f, f, x.new_tensor([1., -1.]), log_a=a.log(), eps=1., tau2=0., preconditioner="topk")
    assert info.cg_converged
    torch.testing.assert_close(dx, x.new_tensor([[0., .5], [0., 1.5]]), rtol=1e-12, atol=1e-12)


def test_uniform_defaults_and_one_target():
    x = torch.zeros((2, 1), dtype=torch.float64)
    y = x.new_tensor([[-1.], [0.], [1.]])
    f, g = x.new_zeros(2), x.new_zeros(3)
    dx, info = implicit_grad_x_from_potentials(
        x, y, f, g, f, -y[:, 0], eps=1., tau2=1/3, preconditioner="topk")
    assert info.cg_converged
    torch.testing.assert_close(dx, torch.ones_like(x), rtol=1e-12, atol=1e-12)
    x[1] = 1.
    dx, info = implicit_grad_x_from_potentials(
        x, y[1:2], f, g[:1], x[:, 0], g.new_ones(1), eps=1., tau2=0.,
        log_a=x.new_tensor([0., -712.]), preconditioner="topk")
    assert info.cg_converged and info.cg_iters == 0
    torch.testing.assert_close(dx, 2*x)


@pytest.mark.parametrize("mode,tau", [("raw", .3), ("mass", .3), ("raw", 0.)])
def test_implicit_tolerance_and_total(mode, tau):
    x = torch.zeros((1, 1), dtype=torch.float64)
    y = x.new_tensor([[-1.], [0.], [1.]])
    gf = torch.tensor([.8], dtype=torch.float32)
    gg = torch.tensor([1.2, -.4, 2.**-22], dtype=torch.float32)
    c = x.new_tensor([.25, .625, .125])
    w = c if tau == 0 or mode == "mass" else torch.ones_like(c)
    h = gg.double() - c * gf.double()
    norm = float(((h - w * h.sum() / w.sum()) / w.sqrt()).norm())
    for multiple in (.99, 1.01):
        _, info = implicit_grad_x_from_potentials(
            x, y, x[:, 0], torch.zeros_like(c), gf, gg, eps=.125, tau2=tau, log_b=c.log(),
            preconditioner="topk", max_cg_iter=0, cg_rtol=0., cg_atol=multiple*norm, shift_mode=mode)
        assert info.cg_residual == pytest.approx(norm, rel=1e-12)
        assert info.cg_converged == (multiple > 1)


def test_topk_rejects_invalid_settings_and_shapes():
    x = torch.zeros((2, 1), dtype=torch.float64)
    f = x[:, 0]
    for bad in (dict(tau2=-.15), dict(cg_atol=float("inf")), dict(cg_rtol=float("nan")),
                dict(max_cg_iter=-1), dict(topk=1.5), dict(log_a=f[:1]), dict(log_b=f[0])):
        with pytest.raises(ValueError):
            implicit_grad_x_from_potentials(x, x, f, f, f, f, eps=1., preconditioner="topk", **bad)

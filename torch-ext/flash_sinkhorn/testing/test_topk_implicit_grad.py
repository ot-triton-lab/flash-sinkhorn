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

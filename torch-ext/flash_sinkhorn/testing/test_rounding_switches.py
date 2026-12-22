"""Decisions near the switches between fast and careful FP64 evaluation, and extreme scales."""
import math
import sys
from fractions import Fraction as F

import pytest
import torch

from flash_sinkhorn import (
    hvp_x_sqeuclid_from_potentials as hvp,
    implicit_grad_x_from_potentials as adjoint,
    sinkhorn_newton as newton,
)


def vec(*x):
    return torch.tensor(x, dtype=torch.float64)


def read(fn, *args, **kw):
    """Observe the returned physical solution without replacing CG or any product."""
    frames = []
    def profile(frame, event, result):
        if event == 'return' and result is not None and frame.f_code.co_name in ('_hvp_from_plan', '_implicit_from_plan'):
            frames.append(frame.f_locals.copy())
    previous = sys.getprofile()
    sys.setprofile(profile)
    try:
        value, info = fn(*args, **kw)
    finally:
        sys.setprofile(previous)
    return value, info, frames[0]


def cost_case():
    x = torch.zeros(1, 300, dtype=torch.float64)
    y = torch.zeros(2, 300, dtype=torch.float64)
    y[1, 0] = 1.
    y[1, 1:257] = 3 * 2.**-28
    y[1, -3:] = 2.**-24
    C = 1 + 192 * 2.**-52
    assert sum(F(float(t))**2 for t in y[1]) == C
    return x, y, C


def actual(f, g, C, eps):
    # The column L1 bounds the row L1 for a singleton source.
    return .5 * sum(abs(math.expm1(math.fsum([f.item(), float(v), -c])/eps))
                    for v, c in zip(g, (0., C)))


@pytest.mark.parametrize('eps', [3.330e-6, 3.331e-6, 4.e-6])
def test_newton_plain_boundary(eps):
    x, y, C = cost_case()
    start = vec(0., C + 2*eps*1.e-6 + 3*2.**-52)
    f, g, i = newton(x, y, eps=eps, g_init=start)
    error = actual(f, g, C, eps)
    assert not i.converged or error <= 1.e-6


@pytest.mark.parametrize('sweeps', [0, 5])
def test_scaled_start(sweeps):
    x, y, C = cost_case()
    m = 2.**-100
    x, y = x*2.**-550, y*2.**-550
    opt = dict(g_init=m*vec(16, 16+C), cost_scale=2.**1000, eps=m*6.e-10)
    assert sum(F(float(t))**2 for t in y[1])*F(opt['cost_scale']) == C*m
    f0, g0, i0 = newton(x, y, sweeps=0, max_steps=0, **opt)
    f, g, i = newton(x, y, sweeps=sweeps, **opt)
    before, after = (actual(u, v, C*m, opt['eps']) for u, v in [(f0, g0), (f, g)])
    assert before == 0.
    assert (not i.converged or after <= 1.e-6) and after <= before


def test_scaled_cold():
    x = torch.zeros(1, 300, dtype=torch.float64)
    x[0, 0] = 16.
    x[0, 1:289] = 2.**-23
    x *= 2.**-550
    eps, scale = 2.**-100 * 1.e-6, 2.**1000
    f, g, i = newton(x, -x, eps=eps, cost_scale=scale)
    C = (1024 + 72 * 2.**-42) * 2.**-100
    assert sum(F(2*float(t))**2 for t in x[0])*F(scale) == C
    actual = abs(math.expm1(math.fsum([float(f), float(g), -C])/eps))
    assert not i.converged or actual <= 1.e-6


def three():
    X = vec(-.5, .5, 4.)[:, None]
    eps = 1./32
    f = X.new_full((3,), -.5 * eps * math.log(3))
    return X, f, vec(1., 1., 0.)[:, None], eps


@pytest.mark.parametrize('factor', [.999, 1.001, None])
def test_warm_tolerance(factor):
    X, f, A, eps = three()
    tau = 1.e-5 if factor is None else factor * 2.**-52 / (eps * 1.e-6)
    q = math.exp(-1./eps)
    ev = 4*q/(1+q)**2
    z0 = (ev/(ev + eps*tau))*vec(1., -1., 0.)
    _, info = hvp(X, X, f, f, A, eps=eps, preconditioner='topk', shift_mode='mass',
                  tau2=tau, cg_x0=z0, cg_atol=1.e-12)
    assert info.cg_initial_residual < info.cg_tolerance
    assert info.cg_converged and info.cg_iters == 0


@pytest.mark.parametrize('tau', [0., 1.e-5])
@pytest.mark.parametrize('shift', ['raw', 'mass'])
def test_tiny_norm(tau, shift):
    x, eps = vec(-.5, .5)[:, None], .0025
    q = math.exp(-1./eps)
    f = x.new_full((2,), -eps*(math.log(2)+math.log1p(q))/2)
    _, info, loc = read(hvp, x, x, f, f, torch.ones_like(x), eps=eps,
                        preconditioner='topk', shift_mode=shift, tau2=tau)
    # Exact antisymmetric action for the stored plan (diagonals and overlaps as FP64).
    z = loc['z2']
    P = next(loc['plan'].tiles())[2]
    G = (P[:, 0]*(P[:, 1]/P.sum(1))).sum()
    c = P.sum(0)
    w = c if shift == 'mass' or tau == 0. else torch.ones_like(c)
    act = (G*(z-z.flip(0)) + eps*tau*w*z)/w.sqrt()
    size, residual = math.hypot(*loc['rhs']), math.hypot(*(act-loc['rhs']))
    assert not info.cg_converged or residual <= size * 1.e-6
    assert info.cg_initial_residual == pytest.approx(size, rel=1.e-13, abs=0.)


def test_hvp_common_direction():
    x, y = vec(1., 0.)[None], torch.stack([vec(1., -1.), vec(1., 1.)])
    f, g = vec(1.), vec(-math.log(2), -math.log(2))
    _, i, loc = read(hvp, x, y, f, g, vec(2.**54, 1.)[None], eps=1.,
                     preconditioner='topk', shift_mode='mass')
    # Each plan entry is 1/2. The first feature contributes exactly zero to dC.
    z = loc['z2']
    err = math.hypot(*((.5*(1+1.e-5)*z - vec(1.,-1.))*math.sqrt(2)))
    assert not i.cg_converged or err <= 2.e-6


def test_implicit_paired_cancellation():
    X, Y, eps = vec(-.5, -.5, .5, .5)[:, None], vec(-.5, .5)[:, None], .25
    v = .5*eps*(math.log(2)-math.log1p(math.exp(-1./eps)))-.25
    f, g = X.new_full((4,), v), Y.new_full((2,), v)
    a, b = 2.**54 * vec(1., -1., 1., -1.), vec(1., -1.)
    _, i, loc = read(adjoint, X, Y, f, g, a, b, eps=eps, preconditioner='topk', shift_mode='mass')
    # In each pair, identical conditional rows multiply opposite upstream values.
    z, c = loc['lambda_g'], loc['c']
    P = next(loc['plan'].tiles())[2]
    G = (P[:, 0]*(P[:, 1]/P.sum(1))).sum()
    err = math.hypot(*((G*(z-z.flip(0))/eps + 1.e-5*c*z - b)/c.sqrt()))
    assert not i.cg_converged or err <= 2.e-6


@pytest.mark.parametrize("backend", ["dense", "streaming"])
def test_zero_projected_rhs(backend):
    x = torch.tensor([[-.5], [.5]], dtype=torch.float64)
    f = x.new_full((2,), -.5 * math.log(2 * (1 + math.exp(-1.))))
    v = x.new_tensor([1., -1.])
    # The projected RHS vanishes. The full RHS may have small equal entries.
    out, i = hvp(x, x, f, f, v[:, None], eps=1., preconditioner='topk',
                 cg_x0=v * 1.e-12, cg_backend=backend)
    assert torch.isfinite(out).all()
    assert i.cg_iters == 0 and i.cg_projected_residual == 0.
    assert i.cg_initial_residual > 0 and i.cg_tolerance > 0
    assert i.cg_converged == (i.cg_residual <= i.cg_tolerance)
    assert i.cg_discarded_residual == i.cg_residual


@pytest.mark.parametrize("q", [1.e-3, 2.**-28])
@pytest.mark.parametrize("mode", ["none", "auto", "jacobi", "neumann"])
def test_signed_warm_fp32(mode, q):
    # Two isolated targets and two symmetric pairs. In working precision
    # the isolated values cancel, and z_j = -2 A_i y_j on each pair.
    eps = 1 / 256
    x = torch.tensor([[-1.,0.], [1.,0.], [0.,0.], [0.,1.]], dtype=torch.float32)
    y = x.new_tensor([[-1.,0.], [1.,0.], [-.125,0.], [.125,0.], [-.125,1.], [.125,1.]])
    f = x.new_zeros(4)
    g = x.new_tensor([0.,0.,1/64,1/64,1/64,1/64]) + eps * x.new_tensor([.125]*4 + [.25]*2).log()
    A = x.new_tensor([[0.,0.], [0.,0.], [4*q,0.], [4*q,0.]])
    start = x.new_tensor([1.,-1.,q,-q,q,-q])
    out, i = hvp(x, y, f, g, A, eps=eps, cg_backend='dense', preconditioner=mode,
                 tau2=0., cg_x0=start, max_cg_iter=1)
    assert i.cg_initial_residual <= i.cg_tolerance
    assert i.cg_converged and i.cg_iters == 0
    torch.testing.assert_close(out[-2:,0], x.new_tensor([2*q, 4*q]), rtol=1.e-5, atol=0.)


def trace_hvp(*args, **kwargs):
    # Observe only the returned z and assembled system. Leave all products unchanged.
    values = {}
    def watch(frame, event, result):
        if event == 'return' and result is not None and frame.f_code.co_name == '_hvp_from_plan':
            loc = frame.f_locals
            values.update(z=loc['z2'], rhs=loc['rhs'], P=next(loc['plan'].tiles())[2])
    saved = sys.getprofile()
    try:
        sys.setprofile(watch)
        _, info = hvp(*args, **kwargs)
    finally:
        sys.setprofile(saved)
    return info, values['z'], values['rhs'], values['P']


@pytest.mark.parametrize('k', [1, 40])
def test_topk_user_tolerance(k):
    # All coordinates, directions, start values and nominal masses are binary FP32 values.
    eps, q, d = 1/256, 2.**-55, 2.**-23
    x = torch.tensor([[-1.], [1.], [0.]], dtype=torch.float64)
    y = x.new_tensor([[-1.], [1.], [-.125], [.125], [-.0625], [.0625]])
    f = x.new_zeros(3)
    g = x.new_tensor([0.,0.,1/64,1/64,1/256,1/256]) + eps * x.new_tensor(
        [.25,.25,.125+d,.125+d,.125-d,.125-d]).log()
    A = x.new_tensor([[0.], [0.], [4*q]])
    start = x.new_tensor([1.,-1.,q,-q,q/2,-q/2])
    i, z, rhs, P = trace_hvp(x, y, f, g, A, eps=eps, cg_x0=start, tau2=0.,
                              cg_atol=1.e-10, cg_rtol=1.e-6, preconditioner='topk', topk=k)
    c = P.sum(0)
    root = c.sqrt()
    assert (c[::2] == c[1::2]).all() and (start[::2] == -start[1::2]).all()
    # Independently evaluate S in graph form. Each pair has exactly equal
    # masses and opposite start values, so the physical start is already in gauge.
    G = P.T @ (P / P.sum(1, keepdim=True))
    def apply(w):
        return (G * (w[:,None] - w)).sum(1) / root
    def projected(v):
        return v - root * ((root @ v) / c.sum())
    size = math.hypot(*projected(rhs))
    initial = math.hypot(*projected(rhs - apply(start)))
    limit = max(1.e-10*size, 1.e-6*initial)
    final = math.hypot(*(rhs - apply(z)))
    assert initial < 1.e-12 * size
    assert not i.cg_converged or final <= limit
    assert i.cg_tolerance == pytest.approx(limit, rel=1.e-12, abs=0.)
    assert i.cg_initial_residual <= limit
    assert i.cg_converged and i.cg_iters == 0


@pytest.mark.parametrize('mode', ['auto', 'none', 'jacobi', 'neumann'])
@pytest.mark.parametrize('t', [64, 96])
def test_small_rhs_unit_warm(mode, t):
    # The only Y-axis sensitivity in row zero is its exp(-t)/2 edge.
    # At z=0 the norm is already far below the warm-start tolerance.
    # Reflection symmetry makes the first coordinate of the product zero.
    eps = 1/t
    x = torch.tensor([[0.,0.],[0.,1.]], dtype=torch.float32)
    y = x.new_tensor([[-.5,0.],[.5,0.],[0.,1.]])
    g = x.new_tensor([.25-eps*math.log(4)]*2+[-eps*math.log(2)])
    A = x.new_tensor([[0.,1.],[0.,0.]])
    out, i = hvp(x, y, x.new_zeros(2), g, A, eps=eps, cg_backend='dense', preconditioner=mode,
                 cg_x0=x.new_tensor([1.,-1.,0.]))
    assert i.cg_converged and not i.diagnostic_msg
    assert i.cg_projected_residual <= i.cg_tolerance
    assert i.cg_initial_residual == pytest.approx(.3535534, rel=1.e-5)
    torch.testing.assert_close(out, A, rtol=1.e-5, atol=1.e-6)


def weak_edge_problem(t,weights,dtype):
    eps=1./t
    x=torch.tensor([[0.,0.],[0.,1.]],dtype=dtype)
    y=x.new_tensor([[-.5,0.],[.5,0.],[0.,1.]])
    f=x.new_zeros(2)
    g=x.new_tensor([.25,.25,0.])+eps*x.new_tensor(weights).log()
    A=x.new_tensor([[0.,1.],[0.,0.]])
    return (x,y,f,g,A),eps

@pytest.mark.parametrize("backend",["dense","streaming"])
@pytest.mark.parametrize("t,weights,dtype",[(56,[.125,.25,.625],torch.float32),
                                            (64,[.125,.375,.5],torch.float64)])
@pytest.mark.parametrize("shift,tau",[("mass",1.e-5),("raw",0.)])
def test_constant_start_topk(backend,t,weights,dtype,shift,tau):
    args,eps=weak_edge_problem(t,weights,dtype)
    x,y,f,g,A=args
    opts=dict(cg_backend=backend,preconditioner="topk",eps=eps,shift_mode=shift,tau2=tau)
    _,cold=hvp(*args,**opts)
    _,i=hvp(*args,cg_x0=torch.ones_like(g),**opts)
    # Only the third target has a nonzero dot with A[0]. Use cross terms
    # for the RHS to avoid subtracting two nearly equal numbers.
    P=((f.double()[:,None]+g.double()-(x.double()[:,None]-y.double()).square().sum(-1))/eps).exp()
    p,q,r=P[0]
    root=P.sum(0).sqrt()
    rhs=(2*r/(p+q+r))*torch.stack((p,q,-p-q))/root
    size=math.hypot(*rhs)
    limit=1.e-6*size
    assert size>0 and cold.cg_tolerance==pytest.approx(limit,rel=1.e-12,abs=0.)
    assert not i.cg_converged or i.cg_residual<=limit
    assert i.cg_initial_residual==pytest.approx(size,rel=1.e-12,abs=0.)
    assert i.cg_tolerance==cold.cg_tolerance and i.cg_converged==cold.cg_converged
    if tau>0:
        assert cold.cg_converged and i.cg_converged


@pytest.mark.parametrize("q",[1.+2.**-23,.875])
def test_unshifted_equal_pair(q):
    # Equal start values for a strongly coupled pair. The different third value
    # only enters via a weak edge. At zero shift the common offset cancels.
    args,eps=weak_edge_problem(56,[.125,.25,.625],torch.float32)
    x,y,f,g,A=args
    z=x.new_tensor([1.,1.,q])
    _,i=hvp(*args,eps=eps,cg_backend='dense',preconditioner='topk',cg_x0=z,tau2=0.)
    P=((f.double()[:,None]+g.double()-(x.double()[:,None]-y.double()).square().sum(-1))/eps).exp()
    p,s,r=P[0]
    c=P.sum(0)
    root=c.sqrt()
    rhs=(2*r/(p+s+r))*torch.stack((p,s,-p-s))/root
    G=P.T@(P/P.sum(1,keepdim=True))
    err=rhs-(G*(z.double()[:,None]-z.double())).sum(1)/root
    initial=math.hypot(*(err-root*(root@err/c.sum())))
    limit=1.e-6*max(math.hypot(*rhs),initial)
    assert not i.cg_converged or i.cg_residual<=limit
    assert i.cg_initial_residual==pytest.approx(initial,rel=1.e-12,abs=0.)
    assert i.cg_tolerance==pytest.approx(limit,rel=1.e-12,abs=0.)

"""Rounding in FP64: small systems whose exact residuals are known in closed form."""
import math
import sys
from fractions import Fraction

import pytest
import torch

from flash_sinkhorn import hvp_x_sqeuclid_from_potentials, implicit_grad_x_from_potentials, sinkhorn_newton

hvp, adjoint = hvp_x_sqeuclid_from_potentials, implicit_grad_x_from_potentials
F64 = torch.float64


def read_solution(fn, *args, **kwargs):
    """Read the private final physical solution at function return, without replacing the solver."""
    seen = []
    def read(frame, event, arg):
        if event != "return" or arg is None:
            return
        loc = frame.f_locals
        if frame.f_code.co_name == "_hvp_from_plan":
            seen.append((loc["z2"].clone(), loc["rhs"].clone()))
        if frame.f_code.co_name == "_implicit_from_plan":
            seen.append((loc["lambda_g"].clone(), loc["h"].clone()))
    saved = sys.getprofile()
    sys.setprofile(read)
    try:
        result = fn(*args, **kwargs)
    finally:
        sys.setprofile(saved)
    return *result, *seen[-1]


@pytest.mark.parametrize("op", ["hvp", "implicit"])
@pytest.mark.parametrize("a,eps,rtol", [(.025, 1e-4, 1e-10), (.5, .025, 1e-6)])
def test_schur_residual(op, a, eps, rtol):
    x = torch.tensor([[-a], [a]], dtype=F64)
    q = math.exp(-4*a*a/eps)
    # Exact positive balanced plan and two versions of its potential.
    P = x.new_tensor([[1., q], [q, 1.]]) / (2*(1+q))
    fh = x.new_full((2,), -eps*(math.log(2)+math.log1p(q))/2)
    fs = x.new_full((2,), eps*(math.log(2)-math.log1p(q))/2-a*a)
    tau = 1e-5
    kw = dict(eps=eps, preconditioner="topk", shift_mode="mass", tau2=tau, cg_rtol=rtol, cg_atol=0.)
    r, c = P.sum(1), P.sum(0)
    Q = P/r[:, None]
    v = x.new_tensor([1., -1.])
    if op == "hvp":
        out, info, z, used = read_solution(hvp, x, x, fh, fh, torch.ones_like(x), **kw)
        # Edge derivative times the conditional target distribution.
        D = (P * (2*(x - x.T))).T @ Q
        h = (D - D.T).sum(1)
        units = 1.
        ev = 4*q/(1+q)**2
        exact_out = 1 - (2*a*a/eps)*ev*(eps*tau)/(ev+eps*tau)
    else:
        out, info, z, h_used = read_solution(adjoint, x, x, fs, fs, v, v, **kw)
        # (I - Q.T) v via its off-diagonal entries.
        h = (Q.T * (v[:, None] - v)).sum(1)
        units = eps
        used = h_used/c.sqrt()/eps
    G = P.T @ Q
    applied = ((G * (z[:, None]-z)).sum(1) + eps*tau*c*z) / (c.sqrt()*units)
    true_rhs = h/c.sqrt()
    ref_res = float((applied - true_rhs).norm())
    same_rhs = float((applied - used).norm())
    limit = float(true_rhs.norm()) * rtol
    assert info.cg_converged and ref_res <= limit
    if op == "hvp":
        assert same_rhs <= info.cg_tolerance
        assert info.cg_initial_residual == pytest.approx(float(true_rhs.norm()),rel=1.e-12,abs=0.)


@pytest.mark.parametrize("n,m", [(1, 1), (7, 3)])
def test_original_coordinates(n, m):
    x = torch.full((n, 192), 4., dtype=torch.float32)
    x[:, -2:] += 2.**-20
    y = torch.full((m, 192), -4., dtype=torch.float32)
    a, b = (torch.arange(1, k+1, dtype=F64) for k in (n,m))
    a, b = a/a.sum(), b/b.sum()
    eps, tol = 1e-4, 1e-8
    f,g,info = sinkhorn_newton(x, y, a, b, eps=eps, tol=tol)
    C = math.fsum((float(s)-float(t))**2 for s,t in zip(x[0],y[0]))
    assert C == 12288. + 2.**-15 + 2.**-39
    P = a[:,None]*b*(((f[:,None]-C)+g)/eps).exp()
    actual = max(float((P.sum(1)-a).abs().sum()), float((P.sum(0)-b).abs().sum()))
    assert not info.converged or actual <= tol
    assert info.marginal_l1 == pytest.approx(actual, abs=1.e-15)


def vec(*entries):
    return torch.tensor(entries, dtype=torch.float64)

def test_newton_final_cost():
    # The 288 equal squares and the total are all exactly representable.
    x = torch.zeros(1, 300, dtype=torch.float32)
    x[0, 0] = 16.
    x[0, 1:289] = 2.**-23
    eps = 1e-6
    f, g, info = sinkhorn_newton(x, -x, eps=eps)
    exact = sum(Fraction(2*float(u))**2 for u in x[0])
    C = 1024 + 72 * 2.**-42
    assert exact == C
    actual = abs(math.expm1(math.fsum((float(f),float(g),-C))/eps))
    assert not info.converged or actual <= 1e-6
    assert info.marginal_l1 == pytest.approx(actual, abs=1e-15)

@pytest.mark.parametrize('G,eps,tol', [(2.**48,.9,1e-6), (65536.,3e-5,1e-8), (65536.,3e-5,2e-7)])
@pytest.mark.parametrize('compare_warm_start', [False, True])
def test_perfect_start(G,eps,tol,compare_warm_start):
    x, y = vec(0)[:,None], vec(0, 1)[:,None]
    baseline = vec(G,G+1)
    errors=[]
    for steps in (0,1,60):
        f,g,info = sinkhorn_newton(x,y,eps=eps,g_init=baseline,sweeps=0,tol=tol,max_steps=steps,
                                   compare_warm_start=compare_warm_start)
        # For this one row the column L1 error dominates the row error.
        e = .5 * sum(abs(math.expm1(math.fsum((float(f),float(v),-j))/eps)) for j,v in enumerate(g))
        errors.append(e)
        if steps:
            assert info.converged
        assert info.marginal_l1 == pytest.approx(e, abs=1e-15)
    assert errors[0] == 0
    # A large gauge can obscure an exact start in the working coordinates.
    # Both modes must meet tol. Only the explicit comparison promises zero.
    assert max(errors[1:]) <= tol
    if compare_warm_start:
        assert max(errors[1:]) <= errors[0]

@pytest.mark.parametrize('magnitude',[1.,2.**44])
def test_topk_hvp_default_tolerances(magnitude):
    # Physical Schur eigenvalue in the antisymmetric direction, no diagonal subtraction.
    a,eps=.0025,1.e-6
    x=vec(-a,a)[:,None]
    q=math.exp(-4*a*a/eps)
    phi=x.new_full((2,),-eps*(math.log(2)+math.log1p(q))/2)
    direction=torch.full_like(x,magnitude)
    _,i,z,used=read_solution(hvp_x_sqeuclid_from_potentials,x,x,phi,phi,direction,
                             eps=eps,preconditioner='topk',shift_mode='mass')
    gap=2*q/(1+q)**2
    applied=(gap+eps*1e-5*.5)*z/math.sqrt(.5)
    true_h=2*a*gap*vec(magnitude,-magnitude)/math.sqrt(.5)
    same=float((applied-used).norm())
    true=float((applied-true_h).norm())
    assert i.cg_converged and same <= i.cg_tolerance and true <= 1e-6*float(true_h.norm())

def test_topk_implicit_default_tolerances():
    # Even the smaller realized mass is above the HVP mass floor.
    x=vec(-.5,.5)[:,None]
    eps=.02
    logw=vec(1,1e-11).log()-math.log1p(1e-11)
    phi=-.5*eps*logw-x[:,0].square()
    v=vec(0,1.e6)
    _,i,z,used=read_solution(implicit_grad_x_from_potentials,x,x,phi,phi,v,v,eps=eps,log_a=logw,
                            log_b=logw,preconditioner='topk',shift_mode='mass')
    # Evaluate the same FP64 plan as the solver. Write 1-Q[1,1] as Q[1,0].
    P=(((2*x@x.T+phi[:,None])+phi)/eps+logw[:,None]+logw).exp()
    c=P.sum(0)
    r=P.sum(1)
    h=vec(-1.,1.)*(v[1]*P[1,0]/r[1])
    action=(P[:,0]*(P[:,1]/r)).sum()*(z-z.flip(0))/eps + 1.e-5*c*z
    residual=float(((h-action)/c.sqrt()).norm())
    limit=max(1e-6,1e-6*float((h/c.sqrt()).norm()))
    assert i.cg_converged and residual <= limit


def test_exact_start_is_kept():
    x=torch.zeros(1,300,dtype=torch.float32)
    y=torch.zeros(2,300,dtype=torch.float32)
    y[1,0]=1.
    y[1,1:257]=3*2.**-28
    y[1,-3:]=2.**-24
    C=1.+192*2.**-52
    assert C==sum(Fraction(float(u))**2 for u in y[1])
    g0=vec(64.,64.+C)
    eps=2.95e-9
    assert float(g0[1])-64.==C
    f,g,info=sinkhorn_newton(x,y,g_init=g0,sweeps=0,eps=eps)
    e=.5*sum(abs(math.expm1(math.fsum((float(f),float(v),-c))/eps)) for v,c in zip(g,[0.,C]))
    assert not info.converged or e <= 1e-6
    assert e == 0.

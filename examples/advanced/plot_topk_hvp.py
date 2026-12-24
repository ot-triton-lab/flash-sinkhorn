"""
Hessian-vector products at small blur: the Top-k preconditioner
===============================================================

**When to use:** Hessian-vector products of a balanced OT cost are slow, inaccurate or do not converge because the
blur is small. ``hvp_preconditioner="topk"`` solves their linear system in FP64 with a sparse preconditioner.

**What you will see:** time, iterations and error of the available preconditioners as the blur decreases, all on the
same potentials; a case in eight dimensions where diagonal scaling is enough; the bias of the default shift; and why
the potentials must converge before any of this matters.

**Version:** this example needs a version newer than 0.4.2. Until the next release, install the package from the
main branch:
``pip install --upgrade "flash-sinkhorn[notebooks] @ git+https://github.com/ot-triton-lab/flash-sinkhorn"``.
"""

# %%
# Setup
# -----
import math
import sys
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from flash_sinkhorn import SamplesLoss, hvp_x_sqeuclid_from_potentials, sinkhorn_newton

sys.path.append(str(Path(__file__).resolve().parents[1]))  # the gallery's shared helpers
from _plotting import ARROW, SOURCE, TARGET, dense_size, images_dir, require_cuda, save, timed  # noqa: E402

device = require_cuda()
torch.manual_seed(0)
n = 10_000
print(dense_size(n, n))


def clouds(d):
    """Two Gaussian clouds whose typical distances do not depend on the dimension."""
    x = torch.randn(n, d, device=device) / math.sqrt(d)
    y = 0.8 * torch.randn(n, d, device=device) / math.sqrt(d) + 0.3 / math.sqrt(d)
    return x, y, torch.randn_like(x)


# %%
# What an HVP solves
# ------------------
# A Hessian-vector product differentiates the optimality conditions of the solver. It needs converged potentials and
# the solution of one linear system with one unknown per target point, the Schur complement of the marginal equations,
# by conjugate gradients (CG).
# The system becomes ill conditioned as the blur decreases. To compare the linear solvers alone, every method below
# receives the same accurate potentials, computed once by ``sinkhorn_newton``.
def potentials(x, y, blur):
    _, g = SamplesLoss(blur=blur, half_cost=True, debias=False, backend="symmetric", allow_tf32=False,
                       autotune=False, potentials=True)(x, y)
    f, g, info = sinkhorn_newton(x, y, eps=blur ** 2, cost_scale=0.5, g_init=g, tol=1e-9)
    assert info.converged, info.reason
    # The low-level HVP includes the weights 1/n in its potentials: P = exp((f_hat + g_hat - C) / eps).
    return f - blur ** 2 * math.log(n), g - blur ** 2 * math.log(n)


def hvp(x, y, f_hat, g_hat, v, blur, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the returned info reports convergence
        return hvp_x_sqeuclid_from_potentials(x, y, f_hat, g_hat, v, eps=blur ** 2, cost_scale=0.5, autotune=False,
                                              **options)


# %%
# Four ways to solve the same system
# ----------------------------------
# ``"none"`` is plain CG in FP32. ``"auto"``, the default, can use the diagonal and retry in FP64, but only for smaller
# problems: at 10,000 points per side it does the same as ``"none"``. ``"topk"`` keeps the 40 largest entries of each
# plan row to build a polynomial preconditioner, and evaluates the full plan and CG in FP64. With ``topk=1`` it reduces
# to diagonal (Jacobi) scaling in FP64, so the last two methods differ only in the preconditioner. All methods return
# FP32 here, like the direction v. The reference solves the same system in FP64 to 1e-11. Times are the median of three
# calls after a first call that compiles the kernels.
methods = {
    "none (FP32)": dict(preconditioner="none"),
    "auto (default)": dict(preconditioner="auto"),
    "Jacobi (FP64)": dict(preconditioner="topk", topk=1),
    "Top-40 (FP64)": dict(preconditioner="topk"),
}


def compare(d, blurs):
    x, y, v = clouds(d)
    results = {name: [] for name in methods}
    for blur in blurs:
        f_hat, g_hat = potentials(x, y, blur)
        reference, info = hvp(x.double(), y.double(), f_hat, g_hat, v.double(), blur, preconditioner="topk",
                              cg_rtol=1e-11, cg_atol=1e-11, max_cg_iter=2000)
        assert info.cg_converged
        for name, options in methods.items():
            seconds = []
            for _ in range(4):
                torch.cuda.synchronize()
                start = time.perf_counter()
                product, info = hvp(x, y, f_hat, g_hat, v, blur, **options)
                torch.cuda.synchronize()
                seconds.append(time.perf_counter() - start)
            error = ((product.double() - reference).norm() / reference.norm()).item()
            results[name].append((sorted(seconds[1:])[1], error, info.cg_iters))
            print(f"d={d}, blur={blur}, {name}: {sorted(seconds[1:])[1]:.2f} s, {info.cg_iters} iterations, "
                  f"converged {info.cg_converged}, relative error {error:.1e}")
    return results


# %%
# Two dimensions, decreasing blur
# -------------------------------
# At blur 0.05 both FP32 runs report convergence, yet their product is 4.8% away from the reference; at 0.03 they use
# all 300 iterations without converging. The two FP64 methods stay within about 1e-6. They are also faster here: at
# this size they store the plan and reuse it in every iteration, while the FP32 runs evaluate it again each time. From
# blur 0.2 to 0.03, Jacobi scaling needs 22, 43, 81 and 201 iterations, and Top-40 needs 17, 27, 34 and 33. A Top-40
# iteration costs more and the preconditioner has to be built, so Jacobi scaling is the faster of the two down to blur
# 0.05 and Top-40 at 0.03.
blurs_2d = [0.2, 0.1, 0.05, 0.03]
results_2d = compare(2, blurs_2d)

# %%
# Eight dimensions, moderate blur
# -------------------------------
# Here all four methods converge within 16 iterations and the FP32 error stays below 1e-4, so the default is a
# reasonable choice. The polynomial does not pay: Top-40 saves a few iterations over Jacobi scaling and still takes
# longer. If you want FP64 accuracy on such a problem, use ``topk=1``.
blurs_8d = [0.5, 0.3, 0.2]
results_8d = compare(8, blurs_8d)

# %%
# The shift is a separate choice
# ------------------------------
# The system carries a small shift ``tau2`` (1e-5 by default) that keeps CG stable but changes the product. A
# preconditioner can reduce the number of iterations; it does not remove this bias. The default ``shift_mode="raw"``
# adds ``eps * tau2`` to every target. ``"mass"`` multiplies this by the mass of the target and needs ``"topk"``. With
# n targets of mass 1/n, the raw shift equals a mass shift with an n times larger ``tau2``.
x, y, v = clouds(2)
blur = 0.05
f_hat, g_hat = potentials(x, y, blur)
tight = dict(preconditioner="topk", cg_rtol=1e-11, cg_atol=1e-11, max_cg_iter=2000)
unshifted, info = hvp(x.double(), y.double(), f_hat, g_hat, v.double(), blur, tau2=0.0, **tight)
assert info.cg_converged
for mode in ("raw", "mass"):
    shifted, info = hvp(x.double(), y.double(), f_hat, g_hat, v.double(), blur, shift_mode=mode, **tight)
    assert info.cg_converged
    print(f"shift_mode={mode!r}: bias {((shifted - unshifted).norm() / unshifted.norm()).item():.1e}")

# %%
# In SamplesLoss: converge the potentials first
# ---------------------------------------------
# The same choices are options of the loss, but the potentials now come from its own Sinkhorn iterations. The product
# differentiates conditions that hold only at convergence, so no linear solver can repair potentials that are still
# far from it. Below, annealing alone leaves an error of 36%, and 3,000 more iterations at the final blur bring it to
# 0.09%. When these take too long, refine the potentials with ``sinkhorn_newton``, convert them as in ``potentials``
# above and call the low-level function; ``SamplesLoss`` always computes its own potentials.
annealing = [8.0 * 0.81 ** k for k in range(100) if 8.0 * 0.81 ** k > blur ** 2]
for extra in (0, 300, 3000):
    loss = SamplesLoss(half_cost=True, debias=False, backend="symmetric", allow_tf32=False, autotune=False,
                       eps_list=annealing + [blur ** 2] * (1 + extra),
                       hvp_preconditioner="topk", hvp_shift_mode="mass")
    points = x.clone().requires_grad_(True)
    gradient, = torch.autograd.grad(loss(points, y), points, create_graph=True)
    product, = torch.autograd.grad((gradient * v).sum(), points)
    error = ((product.double() - unshifted).norm() / unshifted.norm()).item()
    print(f"SamplesLoss with Top-40, {extra} extra iterations: relative error {error:.1e}")
refined, info = timed("Hessian-vector product with Top-40", lambda: hvp(
    x, y, f_hat, g_hat, v, blur, preconditioner="topk", shift_mode="mass"))
assert info.cg_converged
print(f"Newton potentials with Top-40: relative error {((refined - unshifted).norm() / unshifted.norm()).item():.1e}")

# %%
# Figure
# ------
styles = dict(zip(methods, ((SOURCE, "o--"), ("0.45", "x:"), (ARROW, "^-"), (TARGET, "s-"))))
fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.8))
panels = ((axes[0], blurs_2d, results_2d, 0, "seconds", "2-D: time"),
          (axes[1], blurs_2d, results_2d, 1, "relative error", "2-D: error (none and auto coincide)"),
          (axes[2], blurs_8d, results_8d, 0, "seconds", "8-D: time"))
for ax, blurs, results, column, label, title in panels:
    for name, (color, style) in styles.items():
        ax.plot(blurs, [row[column] for row in results[name]], style, color=color, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(blurs, [str(b) for b in blurs])
    ax.minorticks_off()
    ax.invert_xaxis()
    ax.set_xlabel("blur (smaller to the right)")
    ax.set_ylabel(label)
    if column == 0:
        ax.set_ylim(0.03, 3)
    ax.set_title(title, fontsize=10)
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
save(fig, images_dir(__file__), "topk_hvp")
plt.show()

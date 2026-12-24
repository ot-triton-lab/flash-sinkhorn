"""
Accurate potentials at small blur: Newton refinement
====================================================

**When to use:** Sinkhorn has slowed down at a small blur and you need converged potentials, for example for a
gradient check, a Hessian-vector product or a reference solution. The problem is balanced and has up to a few tens
of thousands of points per side.

**What you will see:** how slowly the marginal error of Sinkhorn falls at blur 0.02; ``sinkhorn_newton`` starting from
the potential of a short solve; which outputs need the extra accuracy, and which do not; and what to check in the
result.

**Version:** this example needs a version newer than 0.4.2. Until the next release, install the package from the
main branch:
``pip install --upgrade "flash-sinkhorn[notebooks] @ git+https://github.com/ot-triton-lab/flash-sinkhorn"``.
"""

# %%
# Setup
# -----
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from flash_sinkhorn import SamplesLoss, sinkhorn_newton

sys.path.append(str(Path(__file__).resolve().parents[1]))  # the gallery's shared helpers
from _plotting import SOURCE, TARGET, dense_size, images_dir, require_cuda, save, timed  # noqa: E402

device = require_cuda()
torch.manual_seed(0)

n = 10_000
blur = 0.02
eps = blur ** 2
x = torch.rand(n, 2, device=device)  # uniform in the unit square
y = torch.rand(n, 2, device=device) ** 1.5  # denser near the axes
print(dense_size(n, n))


def clock(fn):
    """The result of fn and the median wall time of three calls, after one call that compiles the kernels."""
    fn()
    seconds = []
    for _ in range(3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    return result, sorted(seconds)[1]


# %%
# A yardstick in FP64
# -------------------
# Potentials f, g in the ``SamplesLoss`` convention give the plan P = a exp((f + g - C) / eps) b with
# C = |x - y|^2 / 2. The function below forms it in FP64, in blocks of rows, and returns three numbers to compare:
# the larger of the two marginal L1 errors, the dual value and the gradient with respect to x. One call evaluates
# all 10^8 pairs. It scores every solve below in the same way and is not part of any reported time. The gradient
# holds the potentials fixed, which is exact at convergence; the ``SamplesLoss`` gradient can differ before that.
def evaluate(f, g):
    X, Y, f, g = (t.double() for t in (x, y, f, g))
    row_error, column, gradient = 0.0, torch.zeros_like(g), torch.empty_like(X)
    for i in range(0, n, 2000):
        block = slice(i, i + 2000)
        cost = 0.5 * (X[block, None] - Y[None]).square().sum(-1)
        plan = ((f[block, None] + g - cost) / eps).exp() / n ** 2
        row_error += (plan.sum(1) - 1 / n).abs().sum().item()
        column += plan.sum(0)
        gradient[block] = plan.sum(1, keepdim=True) * X[block] - plan @ Y
    dual = (f.mean() + g.mean() + eps * (1 - column.sum())).item()  # the last term vanishes at convergence
    return max(row_error, (column - 1 / n).abs().sum().item()), dual, gradient


# %%
# Sinkhorn alone
# --------------
# The schedule lowers eps from the squared diameter to its final value, then keeps iterating there. The iterations at
# the final eps reduce the error by a nearly constant factor each, and at a small blur this factor is close to one.
annealing = [2.0 * 0.81 ** k for k in range(100) if 2.0 * 0.81 ** k > eps]


def sinkhorn(extra):
    loss = SamplesLoss(half_cost=True, debias=False, backend="symmetric", eps_list=annealing + [eps] * (1 + extra),
                       allow_tf32=False, autotune=False, potentials=True)
    return clock(lambda: loss(x, y))


sinkhorn_runs = []
for extra in (0, 100, 300, 1000, 3000):
    (f, g), seconds = sinkhorn(extra)
    sinkhorn_runs.append((seconds, *evaluate(f, g)))
    if extra == 0:
        g_start, start_seconds = g, seconds
    print(f"Sinkhorn, {extra} extra iterations: {seconds:.2f} s, marginal error {sinkhorn_runs[-1][1]:.1e}")

# %%
# Newton from the short solve
# ---------------------------
# ``sinkhorn_newton`` takes the target potential of the short solve, with the same cost (``cost_scale=0.5`` for
# ``half_cost=True``) and the same eps. It works in FP64 and returns FP64 potentials. Newton is a local method: at a
# small blur always start it from an annealed solve, as here, and not from zero. ``max_steps`` is limited below only to
# draw the path; a normal call leaves it out. The solver keeps only ``g``, computes the matching ``f``, and runs up to
# five Sinkhorn sweeps before its first Newton step. Its error decreases from there, so the first point can lie above
# the error of the short solve.
newton_runs = []
for steps in range(1, 20):
    (f, g, info), seconds = clock(
        lambda: sinkhorn_newton(x, y, eps=eps, cost_scale=0.5, g_init=g_start, tol=1e-10, max_steps=steps))
    newton_runs.append((start_seconds + seconds, *evaluate(f, g)))
    print(f"Newton, at most {steps} steps: {newton_runs[-1][0]:.2f} s with the start, marginal error "
          f"{newton_runs[-1][1]:.1e}")
    if info.converged:
        break

# %%
# Check the result
# ----------------
# ``info.marginal_l1`` is recomputed over all pairs at the end. ``info.converged`` is false when the step limit was
# reached first or no step was acceptable, and ``info.reason`` then says why. The potentials are returned in either
# case, so test the flag before using them.
f, g, info = timed("Newton refinement", lambda: sinkhorn_newton(x, y, eps=eps, cost_scale=0.5, g_init=g_start,
                                                                tol=1e-10))
print(info)
assert info.converged, info.reason

# %%
# What the accuracy is good for
# -----------------------------
# Measured against the Newton solution, the value converges long before the gradient: near the solution its error is of
# second order in the error of the potentials. If you only need the value to a given tolerance, you can stop early.
# The gradient needs more, and the marginal error alone does not tell how much: here Sinkhorn with a marginal error of
# 0.0015 has a gradient error of 0.9%, and Newton with 0.0020 has 0.1%. Test the quantity you use.
_, value_star, gradient_star = evaluate(f, g)


def errors(runs):
    """Rows of (seconds, marginal error, relative value error, relative gradient error)."""
    return [(seconds, marginal, abs(value - value_star) / value_star,
             ((gradient - gradient_star).norm() / gradient_star.norm()).item())
            for seconds, marginal, value, gradient in runs]


sinkhorn_errors, newton_errors = errors(sinkhorn_runs), errors(newton_runs[:-1])
for name, rows in (("Sinkhorn", sinkhorn_errors), ("Newton", newton_errors)):
    for seconds, marginal, value, gradient in rows:
        print(f"{name}: {seconds:.2f} s, errors: marginal {marginal:.1e}, value {value:.1e}, gradient {gradient:.1e}")

# %%
# When to stay with Sinkhorn
# --------------------------
# Unlike the streaming Sinkhorn solvers, Newton stores up to two FP64 plans (0.75 GiB each here), or recomputes the
# plan in every inner iteration when they do not fit. Its cost grows with n times m either way. Check first whether the
# annealed Sinkhorn solve already meets your tolerance, as it often does at a larger blur. For values and potentials of
# millions of 3-D points use ``backend="multiscale"``, with ``blur=blur`` and without ``eps_list`` and ``allow_tf32``.
# ``sinkhorn_newton`` solves balanced, unbatched problems and its outputs are detached from autograd.

# %%
# Figure
# ------
fig, (ax_time, ax_need) = plt.subplots(1, 2, figsize=(10.5, 3.9))
ax_time.loglog([r[0] for r in sinkhorn_runs], [r[1] for r in sinkhorn_runs], "o-", color=SOURCE,
               label="Sinkhorn")
ax_time.loglog([start_seconds] + [r[0] for r in newton_runs], [sinkhorn_runs[0][1]] + [r[1] for r in newton_runs],
               "s-", color=TARGET, label="short Sinkhorn, then Newton")
ax_time.set_xlabel(f"seconds ({torch.cuda.get_device_name()})")
ax_time.set_ylabel("marginal L1 error")
ax_time.legend(frameon=False)
for name, rows, marker, color in (("Sinkhorn", sinkhorn_errors, "o", SOURCE), ("Newton", newton_errors, "s", TARGET)):
    ax_need.loglog([r[1] for r in rows], [r[3] for r in rows], marker + "-", color=color, label=f"gradient, {name}")
    ax_need.loglog([r[1] for r in rows], [max(r[2], 1e-16) for r in rows], marker + ":", color=color,
                   markerfacecolor="white", label=f"value, {name}")
ax_need.set_xlabel("marginal L1 error")
ax_need.set_ylabel("relative error")
ax_need.legend(frameon=False)
fig.tight_layout()
save(fig, images_dir(__file__), "newton_refinement")
plt.show()

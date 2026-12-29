# FlashSinkhorn API Reference

This document describes the `SamplesLoss` API, which provides a GeomLoss-compatible interface for computing entropic optimal transport using Triton kernels.

## SamplesLoss

```python
from flash_sinkhorn import SamplesLoss
```

The main entry point for computing Sinkhorn distances and potentials. Its calling interface follows GeomLoss's
`SamplesLoss`, but the defaults differ (full cost `‖x−y‖²`, `debias=False`): match the cost, debiasing, weights and
solver settings when comparing the two.

### Basic Usage

```python
import torch
from flash_sinkhorn import SamplesLoss

# Create loss function
loss = SamplesLoss("sinkhorn", blur=0.1, scaling=0.5, debias=False)

# Compute OT cost between point clouds
x = torch.randn(4096, 64, device="cuda")
y = torch.randn(4096, 64, device="cuda")
cost = loss(x, y)  # scalar tensor

# With explicit weights
a = torch.ones(4096, device="cuda") / 4096
b = torch.ones(4096, device="cuda") / 4096
cost = loss(a, x, b, y)
```

### Constructor Parameters

#### Core Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `loss` | `str` | `"sinkhorn"` | Loss type. Only `"sinkhorn"` is supported. |
| `p` | `int` | `2` | Cost exponent. Only `p=2` (squared Euclidean) is supported. |
| `blur` | `float` | `0.05` | Blur parameter (epsilon = blur²). Controls regularization strength. |
| `scaling` | `float` | `0.5` | Epsilon-scaling factor ∈ (0,1). Closer to 1 = more annealing steps. At small `blur` the default 0.5 can leave the solve far from converged, as in GeomLoss; no value guarantees convergence. |
| `debias` | `bool` | `False` | Debiased cost OT(x,y) - OT(x,x)/2 - OT(y,y)/2. The symmetric and alternating backends run the three problems on the schedule of OT(x,y), as GeomLoss does; the multiscale backend solves each on its own. With `reach_x != reach_y` it is not a divergence: it need not be symmetric, minimal at x = y, or nonnegative. |
| `potentials` | `bool` | `False` | If `True`, return the potentials `(f, g)` of OT(x,y) instead of the cost, whatever `debias` says (GeomLoss subtracts the self potentials when `debias=True`). |
| `normalize` | `bool` | `True` | Normalize weights to sum to 1. With `False`, supply probability weights that already sum to 1 on each side: dense costs and weight gradients do not support arbitrary input mass totals. |

#### Unbalanced / Semi-Unbalanced OT

> **Unique Feature**: Semi-unbalanced OT (`reach_x ≠ reach_y`) is **not available in GeomLoss**.

Control marginal relaxation via `reach`, `reach_x`, and `reach_y` parameters. The marginal penalty strength is `rho = reach²`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `reach` | `float` or `None` | `None` | Relaxation for both marginals (symmetric unbalanced). |
| `reach_x` | `float` or `None` | `None` | Relaxation for source marginal only. |
| `reach_y` | `float` or `None` | `None` | Relaxation for target marginal only. |

**Marginal Control Modes:**

| Configuration | Behavior |
|--------------|----------|
| `reach=None` (default) | Balanced OT (strict marginal constraints) |
| `reach=r` | Symmetric unbalanced OT (both marginals relaxed equally) |
| `reach_x=r, reach_y=None` | Semi-unbalanced: relax source, strict target |
| `reach_x=None, reach_y=r` | Semi-unbalanced: strict source, relax target |
| `reach_x=r1, reach_y=r2` | Asymmetric unbalanced: different relaxation per marginal |

With probability weights, one common reach, the same cost and converged solves, values and potentials agree with
GeomLoss. GeomLoss's coordinate gradients (checked with 0.3.1) are (rho + eps/2) / (rho + eps) times the OT
gradient, because autograd never calls the backward its `UnbalancedWeight` defines; flash-sinkhorn's carry no such
factor.

#### Backend Selection

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `backend` | `str` | `"symmetric"` | Backend: `"symmetric"` (GeomLoss-style), `"alternating"` (OTT-JAX-style) or `"multiscale"` (large 3-D point clouds, see below). |
| `tol` | `float` or `None` | `None` | Target marginal residual `max(‖P1−a‖₁, ‖Pᵀ1−b‖₁)` for `backend="multiscale"` (default `5e-3`); rejected by the other backends. |
| `fine_method` | `str` or `None` | `None` | Coarse continuation and sparse point updates of `backend="multiscale"`: `"alternating"` (used for `None`) or `"symmetric"`, the updates of v0.4.2 (see [Multiscale Backend](#multiscale-backend-large-3-d-point-clouds)). The other backends do not use it and reject `"alternating"`. |
| `autotune` | `bool` | `True` | Enable Triton autotuning for dense forward, gradient and HVP kernels, including Mat5. |

**Backend comparison:**

| Backend | Iteration Style | LSE kernel launches/iter | Matches |
|---------|-----------------|--------------------------|---------|
| `"symmetric"` (default) | Symmetric | 1 (fused), or 2 for large n without a label cost | GeomLoss |
| `"alternating"` | Alternating | 2 | OTT-JAX |

> **Important**: Both backends solve the same OT problem with different update orders. At convergence they give the same plan (balanced potentials up to an additive constant); unconverged iterates differ. Use `backend="symmetric"` for GeomLoss comparisons and `backend="alternating"` for OTT-JAX comparisons.

**Alternating backend restrictions** (required for OTT-JAX parity):
- `use_epsilon_scaling=False` (fixed epsilon only)
- `eps` and `n_iters` must be specified
- no label cost (`label_cost_matrix`)

Debiasing and relaxed marginals are supported.

#### Epsilon Scheduling

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `use_epsilon_scaling` | `bool` | `True` | Use epsilon-scaling schedule (recommended). |
| `eps` | `float` or `None` | `None` | Fixed epsilon (only if `use_epsilon_scaling=False`). |
| `n_iters` | `int` or `None` | `None` | Length of the fixed-`eps` schedule (`use_epsilon_scaling=False`). An automatic or explicit schedule is truncated to it, never extended. The symmetric backend adds an initialization and, if enabled, the final extrapolation; early stopping can end the run sooner. |
| `diameter` | `float` or `None` | `None` | Point cloud diameter. Auto-computed if `None`. |
| `eps_list` | `list[float]` or `None` | `None` | Custom epsilon schedule, replacing the automatic one (`n_iters` truncates it). The alternating backend requires a fixed `eps` and rejects `eps_list`. |
| `last_extrapolation` | `bool` | `True` | Final full-step extrapolation (GeomLoss convention); symmetric backend only. |

Weights must be finite and nonnegative with positive mass in each batch. With
`normalize=False`, each side must already sum to one. Zero weights contribute
exactly zero to log-sum-exp reductions. A zero automatic diameter gives a
single target epsilon, so label costs still enter the solve. Epsilon values
must be positive and finite. Iteration counts and check intervals must be
positive integers.

The symmetric backend accepts integer label vectors of shape `(N,)` shared by
all batches or `(B,N)` per batch, with the analogous shapes for targets.
Omitting either side disables labels for all three terms of a debiased cost.
The label matrix is a fixed, nonpersistent module buffer. Supply it again
when rebuilding a module from a state dictionary.

#### Early Stopping (like OTT-JAX)

A potential-change or marginal-residual threshold can stop the iterations early; the time it saves depends on the problem and on the
cost of the checks.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `threshold` | `float` or `None` | `None` | Convergence threshold. `None` = run all iterations. |
| `inner_iterations` | `int` | `10` | Check convergence every N iterations. |
| `stop_mode` | `str` | `"potential_linf"` | `"potential_linf"`, `"marginal_l1"`, or `"marginal_linf"`. Marginal modes require balanced OT. |

**How it works:**
- By default, tracks the potential change `max(|f_new - f_old|, |g_new - g_old|)` between checks every `inner_iterations`
  updates, and stops when it falls below `threshold`
- The symmetric backend checks only at the target epsilon, in every mode, so under epsilon scaling the threshold acts
  only where the schedule repeats the target epsilon (`eps_list`); the default potential-change mode needs two
  checks there. The alternating backend checks from the start (the marginal modes from its second update)
- Each check costs a reduction and a host synchronization
- A threshold that is never met gives a `RuntimeWarning`. The change test is not a marginal-residual certificate.
- `threshold=None` runs all iterations

For balanced OT, `stop_mode="marginal_l1"` tests
`sum(abs(P @ 1 - a)) + sum(abs(P.T @ 1 - b)) <= threshold`, and `"marginal_linf"` the largest
absolute entry error of either marginal (not divided by its target weight). The `marginal_l1` sum adds the
two norms, unlike the `tol` of `backend="multiscale"`, which takes their maximum.

- The residual comes from the c-transforms the update already computes, so a check adds no c-transform
  evaluation. It measures the plan of the potentials before that update; the returned update and the optional
  final extrapolation can change it.
- It is the residual of the plan as the kernels compute it, in fp32 or TF32. When `threshold` is below the
  estimated rounding floor for the inputs, the solver warns: the floor grows with the coordinate norms, active
  label-cost magnitude `max(abs(cost_scale * lambda_y * W))`, and `1/eps`. Unrounded TF32 dot products increase
  the coordinate contribution; centering the clouds, rounding them to TF32 (as `SamplesLoss` does by default)
  or `allow_tf32=False` lowers that contribution. Label costs retain an FP32 rounding contribution independently
  of these coordinate settings.
- The residual does not bound the OT objective gap.
- The dense solvers and `SamplesLoss` reject the marginal modes for unbalanced OT and `backend="multiscale"`.
  Without `threshold` they have no effect and warn.

```python
loss = SamplesLoss(
    backend="alternating", eps=0.05, use_epsilon_scaling=False, n_iters=5000,
    threshold=1e-4, stop_mode="marginal_l1", inner_iterations=10,
)
```

Some problems stay unconverged at large iteration counts. On clustered 2-D clouds of 400 points at a fixed
`eps=0.09` with `n_iters=50000`, the symmetric backend's `OT(a, b)` solve still had a marginal residual of 2.1e-4 and
the debiased gradient was 1.7% off, against 0.07% for the alternating backend. Raising `n_iters` alone need not fix
this.

#### Numerical Precision

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `allow_tf32` | `bool` | `True` | Allow TF32 for the dot products in the cost. By default this also enables coordinate rounding through `truncate_tf32`. Set `False` for FP32 dot products and, with `truncate_tf32=None`, unrounded centred coordinates. Multiscale rejects `False`. The error of either setting depends on the geometry, `eps`, conditioning and iteration count. |
| `truncate_tf32` | `bool` or `None` | `None` | `None` follows `allow_tf32`. Both dense solvers centre in FP64 when either cloud is FP64 and in FP32 otherwise. They round the resulting FP32 coordinates to nearest-even TF32 before padding when enabled. Gradients and supported HVPs use an identity derivative through rounding. `False` retains unrounded centred coordinates; `True` rounds even with `allow_tf32=False`. Multiscale always rounds, accepts `None`/`True`, and rejects `False`. |
| `use_exp2` | `bool` | `True` | Compute the log-sum-exp with exp2/log2, as FlashAttention does. |

The symmetric and alternating backends subtract the joint mass-weighted centroid before the FP32 solve.
The multiscale backend preprocesses on its own. Low-level solvers expect preprocessed coordinates. The cost is
translation invariant, so nothing changes in exact arithmetic, and a common offset no longer enters the FP32 rounding
of `|x|^2`, which the solvers subtract explicitly. That rounding is relative to `|x|^2`, so clouds spread far from
their centroid can still lose accuracy at small `eps`. With coordinate rounding enabled, the FP32 norms and TF32
dot products use the same rounded cloud. Rounding must follow centring because the subtraction produces new FP32
values. This changes the solved coordinates; FP32 arithmetic error remains.

#### Performance

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `half_cost` | `bool` | `False` | Use halved cost C(x,y) = ‖x−y‖²/2 (matches GeomLoss p=2 default). |
| `pad_to_multiple` | `int` or `None` | `None` | Pad point clouds with zero-weight points to the next multiple of this value, so that problems of varying (n, m) share kernel shapes and can trigger fewer compilations and autotuning runs. Must be a positive multiple of 32. |

#### Kernel Tuning (Advanced)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `block_m` | `int` or `None` | `None` | Block size for M dimension. |
| `block_n` | `int` or `None` | `None` | Block size for N dimension. |
| `block_k` | `int` or `None` | `None` | Block size for K (feature) dimension. |
| `num_warps` | `int` or `None` | `None` | Number of warps per block. |
| `num_stages` | `int` | `2` | Pipeline stages for memory latency hiding. |

#### HVP / Double Backward (Advanced)

**FlashSinkhorn 2 (FS2, `backend="multiscale"`) does not support Hessian-vector products (HVPs).**
The `hvp_*` options below apply only to `backend="symmetric"` and `backend="alternating"`.
They cannot enable double backward on FS2.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `hvp_tau2` | `float` | `1e-5` | Tikhonov regularization for HVP stability. |
| `hvp_max_cg_iter` | `int` | `300` | Max CG iterations for HVP solve. |
| `hvp_cg_rtol` | `float` | `1e-6` | Relative tolerance for CG. |
| `hvp_cg_atol` | `float` | `1e-6` | Absolute tolerance on the normalized Schur system after projection, when applicable. |
| `hvp_preconditioner` | `str` | `"auto"` | FP64 with a stored plan for balanced problems, if it fits in memory. Choose `"none"`, `"jacobi"` or `"neumann"` for FP32 only, or `"topk"` for a sparse Chebyshev preconditioner in FP64 (see below). |
| `hvp_shift_mode` | `str` | `"raw"` | For balanced OT, `"raw"` adds `eps * hvp_tau2` to the target Schur diagonal. `"mass"` multiplies this shift by each realized target mass and requires `hvp_preconditioner="topk"`, with `hvp_topk=1` for Jacobi scaling. Relaxed problems ignore the raw shift. |
| `hvp_topk` | `int` | `40` | Entries kept per plan row by `hvp_preconditioner="topk"`. |

With `"auto"`, balanced streaming HVPs with positive `hvp_tau2` and more than 32 iterations in the
budget evaluate the plan once in FP64, store it, and solve with Jacobi scaling. This removes FP32
errors that the residual does not show: at small blur, streaming FP32 products were off by up to
24% while CG reported convergence. The plan takes `8 * n * m` bytes (0.75 GiB for 10,000 points per
side) and is stored only if that is at most half of the free CUDA memory; the solve needs some more
for its workspace. Every HVP, and every item of a batch, builds it again. The low-level function
returns FP32. On an A100 this was usually faster than streaming. It was not measured on GPUs
with slow FP64, such as most consumer cards; `"none"` and `"jacobi"` avoid FP64 and the memory.

If the plan does not fit, its allocation fails, or an active point has almost no mass, `"auto"`
streams the plan in FP32 and can retry in FP64. The retry needs at most 64 tiles per sweep
(`ceil(n / 256) * ceil(m / 4096) <= 64`). Larger problems keep the full iteration budget for
unpreconditioned FP32.

Eligible solves use the Schur diagonal as a preconditioner. They start in FP32 for up to
64 steps or half the iteration budget, whichever is smaller. If the recomputed residual
misses the target, the remaining budget goes to an FP64 retry. This pass evaluates the
plan products, right-hand side and HVP contraction in FP64 using the same coordinates and
potentials.

Other balanced calls stay in FP32. FP64 passes ignore `allow_tf32=True`, so their plan can differ
from an FP32 one.

The retry checks the FP32 iterate against the FP64 system. It can reuse the iterate if
it improves on the original starting residual and the change in projected residual
between precisions is smaller than the FP32 residual itself. Otherwise it restarts
from the original guess. The tolerance still uses the original guess evaluated in the
final precision. The output stays FP32. A retry can be substantially slower. To disable
all FP64 work, set `hvp_preconditioner="none"` or `hvp_use_preconditioner=False`.

An HVP assumes converged potentials. For balanced problems, the double backward of `SamplesLoss`
warns when the plan it differentiates has a marginal L1 error above 1% of the mass. The error of
the product can be many times larger, and a smaller marginal error is no guarantee. Iterate longer
(repeat the final eps in `eps_list`, or raise `n_iters` of the alternating backend), or use
`sinkhorn_newton` with the low-level HVP.

`"topk"` approximates off-diagonal overlaps from up to `hvp_topk` entries per row.
It uses the full diagonal with the chosen shift, or a preconditioner-only shift of
`1e-5` at zero system shift. All products and residuals use the full plan.
`"topk"` requires balanced OT and finite active masses of at least
`max(1e-12, eps * 1e-10)`. Zero weights use inactive sites.

Top-k runs the Schur solve in FP64. The low-level HVP and components are FP64
for FP64 directions and FP32 otherwise. Streaming caches the plan if it uses at
most half the estimated free CUDA memory and can retry without the cache after
an allocation failure. The retry starts over with the full `max_cg_iter`, and the
diagnostics describe the retry alone. Dense always materializes the plan. In the Top-k HVP
diagnostics, degree zero means projected Jacobi unless `topk_fallback` is
`"invalid diagonal"`, which selects the projector. Width one selects Jacobi
directly. A degenerate interval sets `topk_fallback="degenerate interval"`.

Hessian-vector products (a double backward) are supported with respect to `x` for the raw OT cost, with `y` and the
weights fixed, `debias=False` and no active label cost; the loss may enter a nonlinear function (`loss ** 2`, ...).
A `y` that requires a gradient, `debias=True` or an active label cost raises `NotImplementedError`; second
derivatives involving the weights, and third derivatives, are not supported and not all of them are caught. The
product assumes converged potentials. For balanced problems `hvp_tau2` regularizes the linear solve and biases the
product. Relaxed marginals ignore it. A `RuntimeWarning` reports a missed tolerance on the
recomputed residual as described under potential and derivative conventions. Meeting it does not certify the product: ill-conditioned
balanced problems (weakly coupled clusters, wide clouds at small `eps`) can have large errors, and lowering
`hvp_tau2` can make them worse.

---

## Examples

### Balanced OT (Default)

```python
from flash_sinkhorn import SamplesLoss
import torch

loss = SamplesLoss("sinkhorn", blur=0.1, scaling=0.5, debias=False)

x = torch.randn(4096, 64, device="cuda")
y = torch.randn(4096, 64, device="cuda")

cost = loss(x, y)
print(f"OT cost: {cost.item():.6f}")
```

### Unbalanced OT (Symmetric)

```python
# Relax both marginals equally
loss = SamplesLoss(
    "sinkhorn",
    blur=0.1,
    reach=1.0,  # rho = reach² = 1.0
    debias=False,
)
cost = loss(x, y)
```

### Semi-Unbalanced OT

```python
# Relax only source marginal (target is strict)
loss_relax_source = SamplesLoss(
    "sinkhorn",
    blur=0.1,
    reach_x=1.0,   # Relax source
    reach_y=None,  # Strict target
    debias=False,
)

# Relax only target marginal (source is strict)
loss_relax_target = SamplesLoss(
    "sinkhorn",
    blur=0.1,
    reach_x=None,  # Strict source
    reach_y=1.0,   # Relax target
    debias=False,
)

# Asymmetric: different relaxation for each
loss_asymmetric = SamplesLoss(
    "sinkhorn",
    blur=0.1,
    reach_x=0.5,  # Strong source relaxation
    reach_y=5.0,  # Weak target relaxation
    debias=False,
)
```

### Get Potentials

```python
loss = SamplesLoss("sinkhorn", blur=0.1, potentials=True)

a = torch.ones(4096, device="cuda") / 4096
b = torch.ones(4096, device="cuda") / 4096

f, g = loss(a, x, b, y)  # Returns potentials instead of cost
print(f"f shape: {f.shape}, g shape: {g.shape}")
```

### Gradient Computation

```python
x = torch.randn(4096, 64, device="cuda", requires_grad=True)
y = torch.randn(4096, 64, device="cuda")

loss = SamplesLoss("sinkhorn", blur=0.1)
cost = loss(x, y)

# Analytic gradient (no backprop through Sinkhorn iterations)
grad_x = torch.autograd.grad(cost, x)[0]
```

At convergence this is the gradient of the OT cost. Before convergence, with the symmetric backend's final
extrapolation, it is the gradient through the stopped final update, as in GeomLoss (without its relaxed-marginal
factor), not the total derivative of the finite run.

### Potential and derivative conventions

| Interface | Input potentials |
|---|---|
| `SamplesLoss(potentials=True)` | Returns detached standard potentials `f, g` |
| `implicit_grad_x_from_potentials` and FlashStyle apply | Shifted standard potentials `f - c*||x||²`, `g - c*||y||²` and separate log weights |
| `hvp_x_sqeuclid_from_potentials` | OTT potentials `f + eps*log(a)`, `g + eps*log(b)` |

Use the same preprocessed coordinates, epsilon and cost coefficient `c` throughout.
For a balanced potential loss, remove zero-mass points first and ensure
`sum(grad_f) == sum(grad_g)` so the derivative is invariant to a gauge shift.
The inverse coordinate HVP requires a positive definite coordinate Hessian.
The returned information flags nonpositive curvature and failed inner solves.
The inner solves of the inverse HVP default to `preconditioner="auto"`, which stores one plan for
all of them if it fits, and to tolerances of `1e-6`, or `1e-8` with `"topk"`. FP32 residual checks often fail at `1e-8`.

The implicit gradient functions default to `preconditioner="none"`. With
`preconditioner="topk"` they solve the adjoint in FP64 and return FP64 if
both upstream derivatives are FP64, otherwise FP32. Only the version from
potentials runs on CPU. The end-to-end forward solve remains FP32 on CUDA.
The width `topk` defaults to 40. The target shift in the original Jacobian
is `tau2 * diag(w)`, with unit weights for a positive raw shift. Top-k uses
realized target masses for `shift_mode="mass"` and for either mode at zero
shift. The mass option requires Top-k.

For Top-k implicit gradients, the solver subtracts any accepted difference
in upstream totals from the target right-hand side in proportion to `w`.
It reports the norm of the corrected Schur residual divided componentwise
by `sqrt(w)`, in the original Jacobian units. The threshold is the larger
of `cg_atol` and `cg_rtol` times the projected initial norm. A single target
leaves no free variable. A small residual measures the adjoint solve at
the supplied potentials and does not establish forward convergence.

The low-level HVP accepts one `cg_backend` from `streaming` (default), `dense`,
`batched` and `compiled`. Dense materializes the plan and uses PyTorch's
matrix precision settings. Disable global CUDA matmul TF32 for strict FP32.
The legacy selectors remain mutually exclusive. The old fused selector
runs two ordered kernels to avoid a grid-wide spin barrier. Choose streaming
or dense for Jacobi, Neumann or Top-k PCG and residual restarts.
With `preconditioner="topk"` and either `shift_mode="mass"` or `tau2=0`, let
`c` be the realized column sums on active targets. For physical target
potential `z`, CG solves for `sqrt(c) * z` orthogonal to `sqrt(c)`.
All reported residuals and tolerances use the equation divided by `sqrt(c)`.
Supply `cg_x0` in physical units. Other balanced solves use the ordinary
mean-zero subspace on active targets.

The low-level HVP and implicit gradient functions do not center the clouds. Move both clouds
near the origin before computing the potentials. A common offset far larger than the clouds
loses digits in the pairwise costs, also in FP64, and `cg_converged` does not detect it.

- `cg_residual` and `cg_relative_residual` report the full equation's residual norm
  and its ratio to the original right-hand-side norm.
- `cg_initial_residual` is the starting residual norm after projecting the original
  guess and residual onto the solved subspace. Compare it with `cg_projected_residual`,
  the recomputed norm on the same subspace. Both can be zero even if `cg_residual` is positive.
  `cg_discarded_residual` is the norm of the removed component. For relaxed systems
  there is no projection and the discarded norm is zero.
- `cg_tolerance` is the larger of `cg_atol` times the projected right-hand-side norm
  and `cg_rtol` times the projected starting residual norm. Top-k
  with multiple active targets, also as the stored solve of `"auto"`, checks `cg_residual`. Other balanced solves check
  `cg_projected_residual`. A balanced problem with a single active target has
  a zero-dimensional solve, even if the raw equation contains rounding error.
- `cg_iters` counts all iterations within the original budget. `cg_fp64_iters`
  counts those that `"auto"` spent in FP64. Residuals describe the final solve.

### Acc-Sinkhorn

The standalone function uses the balanced Acc-Sinkhorn iteration of
[Chen and Xu, Algorithms 3.1 and 3.2](https://arxiv.org/abs/2605.30267v5).
It takes unbatched point clouds, optional weights and one fixed regularization.
The two potentials use the same cost units and weight convention as
`sinkhorn_newton`. The solve uses FP64 and returns detached tensors.

```python
from flash_sinkhorn import sinkhorn_accelerated, sinkhorn_newton

eps = 0.02
f, g, info = sinkhorn_accelerated(x, y, a, b, eps=eps, tol=5e-4, max_iters=2000)
print(info.converged, info.marginal_l1, info.iterations, info.restarts)
if info.converged:
    f, g, final = sinkhorn_newton(x, y, a, b, eps=eps, g_init=g, sweeps=0, tol=1e-8)
    print(final.converged, final.marginal_l1)
```

| Argument | Meaning |
|---|---|
| `eps`, `cost_scale=1.` | Regularization and multiplier on squared Euclidean distance. Use the same multiplier in both calls. |
| `g_init=None` | Initial target potential in cost units. With no input, the paper's dimensionless column potential starts at zero. |
| `tol=1e-6` | Requested maximum of the two marginal L1 errors, after separately normalizing the weights. |
| `max_iters=1000` | Total number of accepted momentum steps and restarts available. A zero budget evaluates the initial state. |
| `gamma=None` | Start at one and halve after each stage. Pass a constant in (0, 1] for fixed-parameter Acc-Sinkhorn. |
| `cache=None` | Cache one scaled kernel if it fits within half the available CUDA memory. Use `False` for tiled reductions or `True` to request caching on CPU as well. Tiny source weights trigger the log-domain path. |

A failed descent test takes a Sinkhorn step and resets momentum. Only accepted
momentum steps advance the stage budget. The automatic schedule changes
`gamma` at fixed `eps`. For continuation in regularization, call the function
again with the next `eps` and the returned `g` as `g_init`.

The descent test uses KL divergence. For the stopping test we use the library's
marginal L1 convention. The same numerical tolerance on the two metrics can
correspond to very different errors. The final check evaluates all pairs on
the original coordinates. Inspect `info.converged` and `info.reason`. A failure
can indicate an iteration limit, a stalled or nonfinite iterate, or a discrepancy
between the internal estimate and the final check.
The descent test controls the dual objective. A warm start that exhausts its
budget can have a larger marginal error than the supplied starting point.

### Newton Refinement

`sinkhorn_newton` takes over when Sinkhorn sweeps slow down at small `eps`. It works in FP64 on
all pairs of balanced problems and returns FP64 potentials in the `SamplesLoss` convention.

```python
from flash_sinkhorn import SamplesLoss, sinkhorn_newton

f, g = SamplesLoss(blur=0.05, potentials=True)(x, y)
f, g, info = sinkhorn_newton(x, y, eps=0.05 ** 2, g_init=g, tol=1e-8)
assert info.converged, info.reason
```

Use the same cost and epsilon in both calls. For `SamplesLoss(half_cost=True)`, pass
`cost_scale=0.5`. Supply unbatched clouds and optional nonnegative weights `a, b`.
Each side is normalized separately. Points of zero mass receive the c-transform from
the opposite active support. The FP64 outputs are detached.

Newton is local. At small `eps`, use a finite active `g_init` from Sinkhorn. By default
five ordinary sweeps precede up to 60 accepted steps. Choose `preconditioner="topk"`
(default, up to 40 entries per row) or `"jacobi"`. A trial must reduce the marginal error of the
solver's plan and satisfy Armijo ascent within an FP64 rounding allowance. A tiny computed dual decrease
can therefore pass. The returned `info.marginal_l1` is the larger of the two marginal
L1 errors recomputed over all pairs. Check `info.converged` before using the potentials.
FP64 rounding limits this check. For `d` features, plain summation of squared differences can
perturb a cost exponent by order `d * 2^-53 * C / eps`. Verification uses compensated sums when
the estimated error is large relative to `tol`. Subtraction, squaring and scaling still round.
In Top-k HVPs and implicit gradients, the reported residual measures the assembled Schur system.
Cancellation while forming its right-hand side can limit accuracy even at ordinary CG tolerances.

With `g_init` and positive weights, the solver accepts a verified result within `tol` by
default. Rounding can make even an exact start appear to need refinement, so the result
can have a larger marginal error than the start while still meeting `tol`.
Set `compare_warm_start=True` to prefer the starting potentials if their marginal error
is smaller, as in v0.5.0. This can require additional passes over all pairs. Both settings preserve
the fallback on failure and the previous comparison for inputs with zero weights,
where the c-transform can still fail after the active solve passes.

On failure, `info.reason` reports `nonfinite starting point`, `step limit`,
`no acceptable step` or `final check`. Rejected trials leave the current iterate unchanged.
The solver stores up to two active FP64 plans if they fit in half the available CUDA memory.
Otherwise it recomputes the plan in each inner iteration. Verification uses temporary tiles.

### Hessian-Vector Product (HVP)

```python
x = torch.randn(4096, 64, device="cuda", requires_grad=True)
y = torch.randn(4096, 64, device="cuda")
v = torch.randn_like(x)

loss = SamplesLoss("sinkhorn", backend="symmetric", blur=0.1, debias=False)
cost = loss(x, y)

# Double backward for HVP
grad_x = torch.autograd.grad(cost, x, create_graph=True)[0]
hvp = torch.autograd.grad((grad_x * v).sum(), x)[0]
```

### Batched Inputs

```python
# Batched point clouds (B, N, D)
x_batch = torch.randn(8, 1024, 64, device="cuda")
y_batch = torch.randn(8, 1024, 64, device="cuda")

loss = SamplesLoss("sinkhorn", blur=0.1)
costs = loss(x_batch, y_batch)  # Returns (B,) tensor
```

### Strict FP32 (No TF32)

```python
loss = SamplesLoss(
    "sinkhorn",
    blur=0.1,
    allow_tf32=False,           # Disable TF32 dot products
    hvp_preconditioner="none",  # Keep double backward in FP32
    use_exp2=True,              # Compute LSE with exp2/log2
)
```

### Fixed Epsilon (No Scaling)

```python
loss = SamplesLoss(
    "sinkhorn",
    blur=0.1,
    use_epsilon_scaling=False,
    eps=0.1,
    n_iters=50,
)
```

### OTT-JAX Backend (Alternating Updates)

```python
# Use OTT-style alternating updates for OTT-JAX parity
loss = SamplesLoss(
    "sinkhorn",
    backend="alternating",              # Use OTT-JAX-style kernel
    use_epsilon_scaling=False,  # Required for Alternating backend
    eps=0.1,                    # Fixed epsilon
    n_iters=10,                 # Fixed iterations
    allow_tf32=False,           # Strict fp32 for parity
)

x = torch.randn(4096, 64, device="cuda")
y = torch.randn(4096, 64, device="cuda")
cost = loss(x, y)  # OTT-JAX's alternating updates
```

**When to use Alternating backend:**
- Benchmarking against OTT-JAX
- Comparing with OTT-JAX (match cost, eps, weights and potential conventions; unconverged iterates need not match)
- Research comparing iteration styles

**When to use symmetric backend (default):**
- Benchmarking against GeomLoss
- Debiased Sinkhorn divergence
- Unbalanced/semi-unbalanced OT
- Epsilon-scaling schedules

### Multiscale Backend (Large 3-D Point Clouds)

```python
loss = SamplesLoss("sinkhorn", blur=0.03, backend="multiscale", tol=5e-3)
cost = loss(a, x, b, y)                 # x: (n, 3), y: (m, 3), CUDA
info = loss.last_multiscale_info        # accepted, stop, detail, envelope, fine_work, B, t, fine_updates, ...
```

The multiscale backend sorts both clouds along a Morton curve, anneals Sinkhorn on
cell centroids and lifts the potentials to the points. When neither the lift nor one
symmetric preview from it passes the check, block-sparse alternating updates follow (dense symmetric
ones when the blur spans most of the cloud).
`fine_method="symmetric"` selects the averaged updates of v0.4.2, which rebuild the mask
at every update. In exact arithmetic, omitting a tile then removes at most `δ a_i`
from each of its rows and `δ b_j` from each of its columns, with `δ = tol / (4 max(N_B, M_B))`,
so no row or column loses more than `tol / 4` of its mass. The alternating updates reuse
masks within the same `tol / 4` (see the limits below). The solver screens candidates with 1,024 independent draws per side,
expanding to 8,192 when the decision is ambiguous. After a screening pass it
checks both marginal L1 norms in FP64 over the full support for up to 2²² pairs.
For larger problems it draws a fresh stratified sample per side from an equal
mixture of mass and uniform probabilities and uses importance weights. If that passes, it
draws up to two points in each coarse cell and requires the L1 error estimated from them to stay within
`tol` as well (`confirmation["cells"]`, rows and columns). A coarse solution treats a cell as one point and
can be wrong on a few points that the other samples miss. With more than 8,192 cells per side, only those
with the largest `a_i exp(d_i / eps)` are visited, `d_i` being the squared distance of a point from its
cell's centroid, and the estimate covers these cells only. Near `tol` the draws can reject a good candidate,
which costs further updates. All of this is empirical and can still miss local errors. The exact tile bound above
applies only to the current mask and potentials.

Each entry in `info.checks` includes the screening scores, candidate index and
a `confirmation` record when the screen passes. A failed solve returns the
lowest finite first-stage score among all candidates, including the first lift.
Use `loss.last_multiscale_result.xy`, `.xx`, `.yy` and `.all_accepted` for the
most recent call. Unused self terms are `None`. `last_multiscale_info` always
refers to the same `MultiscaleInfo` object as `last_multiscale_result.xy`.
Its `.stop`, `.checks` and `.accepted` describe only the cross solve. With
`debias=True`, use `loss.last_multiscale_result.all_accepted` to check all three
solves. It can be false even when the cross solve succeeded.

- It solves the **centered, TF32-rounded** clouds at `eps = blur**2`, with its own
  annealing schedule. `allow_tf32=False`, `truncate_tf32=False`, `use_epsilon_scaling=False`, `eps`, `eps_list`,
  `n_iters`, `diameter`, `threshold`, a marginal `stop_mode`, `pad_to_multiple`, `reach*` and label costs are
  rejected; `scaling`, `last_extrapolation`, `inner_iterations`, `use_exp2`, the kernel
  launch options and the `hvp_*` options do not apply.
- Balanced OT only; `debias` and `half_cost` are supported, and each of the three debiased
  problems is checked against `tol` separately (the warning names any that is not confirmed).
- **FS2 is forward-only.** It does not support gradients or Hessian-vector products (HVPs).
  When a coordinate or weight tensor requires gradients, the cost call raises
  `NotImplementedError` before solving. This includes `torch.autograd.functional.hvp`.
  With `potentials=True`, the call returns detached potentials for OT(a, b), even with
  `debias=True`.
- The coarse cells are kept at most 9 blurs wide where the cell-count limits allow it, even
  beyond the L2 budget but never beyond twice it: wider cells can lift potentials that leave rows
  so short of mass that the fine masks prune them whole, and the dense coarse updates cost the
  square of the cell count. When no level within twice the budget is narrow enough, the finest
  level within the L2 budget is kept. Clouds smaller than about 8192 points per side are annealed
  on the points themselves; a GPU whose L2 budget holds no cell level is refused.
- If the first two lifts fail their checks, the coarse solver continues at the target
  epsilon in batches of 64 updates. With `fine_method="symmetric"`, it computes `D_c` at each batch end from the
  **last single update**. On each side it takes the mass-weighted mean of
  `abs(2 * change_in_potential / eps)` and uses the larger of the two means.
  Two consecutive checks at or below `tol / 2` stop the continuation. It also
  stops after three consecutive comparisons with no decrease, or after 65,536
  extra updates. Any decrease resets the flat counter. A valid coarse exit
  triggers another lift and point-level check. Only the point-level checks can
  establish `info.accepted`.
- With the default `fine_method="alternating"`, coarse continuation uses dense alternating updates with optional relaxation.
  A plain update probes at least every 10 updates and at every batch end. Its `D_c` estimates the column L1
  error on the cells with the target potential moved halfway. The row error may be larger. One probe at or
  below `tol / 2` suffices. Three consecutive batch ends without a new minimum stop the continuation as flat.
  The cap is unchanged. A nonfinite potential retained after fallback ends the continuation as invalid at the next probe.
- `info.continuation_stop` records `"target"`, `"flat"`, `"cap"` or `"invalid"`.
  An invalid statistic discards the extra updates and keeps the previous lift.
  `continuation_updates` counts all attempted extra updates, including discarded
  work. `continuation_D` gives the last statistic or `None` if unavailable.
  `continuation_cap` gives the extra-update limit. If an earlier lift passes,
  the stop string is empty, the update count and cap are zero, and `continuation_D`
  is `None`.
- The default also uses alternating sparse updates on the points. The target update reads the new source potential.
  Steps may be over-relaxed when many more are expected, and a mask can serve several updates. A mask is built with
  a threshold at least 256 times smaller than `δ` and is used only while no omitted entry can have grown by more
  than that factor, so the omitted mass stays within `tol / 4` for each update, in exact arithmetic. It can be
  replaced earlier. When only the relaxed step leaves this range or is not finite, or when the relaxed step gains
  too little in the dual objective, the plain step is used. When the plain step leaves it, the half-step is
  recomputed on a new mask. If five masks fail for one half-step, the growth under the plain step is not finite or a
  mask does not fit in device memory, the symmetric updates continue from the potentials reached. `info.fine_method`
  then reads `"symmetric"`, as it does when no alternating point update was needed. At a plain update that is
  checked, the returned target potential moves half of its last update. This shares the remaining error between rows
  and columns, not always equally. The error measured on the mask schedules the independent check described above
  and sets the relaxation. The check alone accepts. The budget, ceiling and stall rule are shared with the symmetric
  updates. Dense fine updates are always symmetric. With `debias=True` all three problems use the same
  `fine_method`, and each decides on its own about dense updates and the fallback. At a finite `tol` the debiased
  cost of two close clouds can be slightly negative or depend on their order. `info.alternating_updates`,
  `mask_builds`, `mask_retries` and `relaxation_fallbacks` describe the work.
- The default can require several times as many point updates as `fine_method="symmetric"` and run slower when
  updates are expensive. Both methods use the same acceptance check, so try `"symmetric"` if a solve is slow.
- The fine stage stops after three consecutive 64-update windows in which the
  sampled score improves by less than 1% per window, or after 8,192 updates.
  It stops as unstable when densely repairing a mask's empty block rows of
  positive mass would cost more than one of the update's sparse half-steps, and when two checks in a row give no
  finite score. It stops on its budget before any refinement or update that would take its charged work past 4·10⁸
  point pairs per point, (n + m)/2 points, previews and retries included (`info.fine_work` is the work charged;
  screening and checks are not charged). It stops as too large when a mask or an update would exceed the int32
  indices or the device memory; candidates that do not fit one CSR, or whose refinement runs out of memory, are
  screened and refined in smaller chunks of block rows first. Before stopping as stalled, at the ceiling or on the
  budget, the solver rechecks the best candidate in FP64 and requires the same independent confirmation.
  If that fails, the solver warns and returns the best candidate with `accepted=False`
  (`info.stop` is `"stalled"`, `"unstable"`, `"ceiling"`, `"budget"` or `"too large"`, and `info.detail` says
  why).
- Scalar calls skip final c-transforms for zero-weight points. Potential calls
  restore them. `zero_weight_pairs` and `zero_weight_seconds` record this work
  separately. `coarse_seconds`, `check_seconds`, `transpose_entries` and
  `repair_pairs` distinguish other costs from `fine_work`. Pass
  `profile_stages=True` to `solve_multiscale` for CUDA event timings in
  `transpose_seconds` and `repair_seconds`.
- Limits, measured on A100-SXM4-80GB with `fine_method="symmetric"` at tol 1e-2 (looser than the default 5e-3): tests of uniform, clustered (32
  Gaussian clusters), surface and heterogeneous clouds, lognormal weights, LiDAR and N-body data, 2^22 to 2^27
  points, at blurs of 0.35 to 100 median nearest-neighbour spacings.
  `flash_sinkhorn.multiscale.check_limits(x, y, a, b, eps)` reads two warning thresholds from the geometry alone, on
  clouds and weights prepared as for `solve_multiscale` (below), and took seconds in these tests; the solver warns
  above either, then solves anyway.
  - Coarse cells wider than 9 blurs (`envelope.cell_blurs`). Cells that are too wide lose the support of whole block
    rows within the first fine updates, and the width at which that happens depends on the data: uniform clouds kept
    it at 18 blurs, N-body data lost it at 17.8 at a blur where 8.9-blur cells converge (and at 12.8 with a smaller
    blur). Within twice the L2 budget, a cloud filling a cube gets cells of at most 9 blurs up to a side of about
    576 blurs (64 cells per axis), once it has enough points for the per-side cell limit to admit 64³ cells (about
    2^24).
  - ulp32(max |x|²)/eps above 0.05 (`envelope.ulp_over_eps`): no tested problem above it was accepted. Below it the
    sampled check, computed in fp32, can still read high: at 0.019 it read a uniform 2^26 solution at 0.014 whose
    fp64 residual was 0.007 on the same samples; the fp64 re-check above exists for that case.
- Two limits show only while solving, and the solver reports them by its stop:
  - Mask capacity. At 30 median spacings, transposing 1.1e9 to 1.4e9 admitted tiles ran out of memory on 80 GB
    (heterogeneous from 2^24 points, clustered from 2^25, surface at 2^26), and larger masks exceed the int32
    indices (2^31 tiles). In these tests the fine stage stopped as too large within minutes and returned its
    best candidate.
  - Convergence. The clustered clouds stalled at 2^22 points with 3 and 10 median spacings and stopped on the work
    budget at 2^24 with 30 and at 2^26 with 10 (after 4.8 hours on this GPU); a LiDAR pair of 2.8e7 and 8.5e7
    points stalled at 30.
- An unconfirmed solve records its stop in `info.stop` and explains it in `info.detail`; `info.envelope` holds both
  warning numbers.
- `flash_sinkhorn.multiscale.solve_multiscale(x, y, a, b, eps, tol)` is the solver itself.
  Its own `fine_method` defaults to `"symmetric"`.
  It returns `(f, g, info)` for the full cost `||x − y||²` and expects clouds already passed
  through `flash_sinkhorn.multiscale.preprocess_coordinates`; unrounded coordinates are rejected,
  the weights must sum to one within `min(1e-3, tol / 4)` (so must `SamplesLoss` weights with
  `normalize=False`), and each cloud may hold at most 2^27 points.

### Custom Epsilon Schedule

```python
# Geometric schedule from large to small epsilon
eps_schedule = [1.0, 0.5, 0.25, 0.125, 0.1, 0.1, 0.1]

loss = SamplesLoss(
    "sinkhorn",
    blur=0.1,
    eps_list=eps_schedule,
)
```

### Early Stopping (OTT-JAX Style)

```python
# Stop once the potential change between checks falls below the threshold
loss = SamplesLoss(
    "sinkhorn",
    blur=0.1,
    use_epsilon_scaling=False,
    eps=0.1,
    n_iters=100,              # Max iterations
    threshold=1e-3,           # Stop when potential change < 1e-3
    inner_iterations=10,      # Check every 10 iterations
)

# How many iterations this saves depends on the problem and the threshold
cost = loss(x, y)
```

### Adaptive Padding (Variable-Size OT)

```python
# When solving OT many times with different (n, m), Triton JIT
# recompilation can dominate runtime. Pad to fixed multiples to
# share cached kernels across different problem sizes.
loss = SamplesLoss(
    "sinkhorn",
    blur=0.1,
    half_cost=True,
    pad_to_multiple=128,  # Pad n and m to next multiple of 128
)

# Sizes that pad to the same (n, m) reuse the compiled kernels
for x_i, y_i, a_i, b_i in variable_size_problems:
    cost = loss(a_i, x_i, b_i, y_i)
```

**How it works:**
- Appends zero-weight phantom points to reach the next multiple
- Mathematically exact: zero-mass points do not affect the transport plan
- Gradients flow correctly through `torch.cat` (autograd handles trimming)
- Potentials (`potentials=True`) are automatically trimmed to original size
- Early stopping convergence checks are masked to unpadded entries

**Choosing the multiple:** a larger multiple gives fewer distinct shapes but pads more points; `None` (the default)
pads nothing.

---

## Low-Level Kernel API

For direct access to the Triton kernels:

### FlashSinkhorn (Shifted Potentials) — Recommended

```python
from flash_sinkhorn.kernels import (
    sinkhorn_flashstyle_symmetric,
    sinkhorn_flashstyle_alternating,
)

# Symmetric solver (matches GeomLoss interface)
f, g = sinkhorn_flashstyle_symmetric(
    x, y, a, b,
    blur=0.05,
    scaling=0.9,
    cost_scale=0.5,  # half_cost for GeomLoss parity
)

# Alternating solver (matches OTT-JAX interface)
f, g = sinkhorn_flashstyle_alternating(
    x, y, a, b,
    eps=0.1,
    n_iters=100,
)
```

Both low-level solvers support `return_diagnostics=True`. This appends a dictionary
to the usual outputs with `updates`, `last_extrapolation`, `eps`, `row_l1`,
`col_l1`, `row_linf` and `col_linf`. The check evaluates the returned potentials
after any extrapolation, in tiled FP64 with O(nm) work. The errors compare to
the supplied weights, which need not be the optimal marginals in relaxed OT.

#### Shifted Potential Transport Plan Application

```python
from flash_sinkhorn.kernels import apply_plan_vec_flashstyle, apply_plan_mat_flashstyle

# Apply transport plan to a vector: result_i = sum_j P(i,j) * v_j
result = apply_plan_vec_flashstyle(
    x, y, f_shift, g_shift, log_a, log_b, v,
    eps=0.1, axis=1, cost_scale=0.5,
)

# Apply transport plan to a matrix: result_i = sum_j P(i,j) * M_j
result = apply_plan_mat_flashstyle(
    x, y, f_shift, g_shift, log_a, log_b, M,
    eps=0.1, axis=1, cost_scale=0.5,
)
```

#### Potential Conversion

```python
from flash_sinkhorn.kernels.sinkhorn_flashstyle_sqeuclid import (
    standard_to_shifted_potentials,
    shifted_to_standard_potentials,
)

# The conversion helpers take the precomputed (scaled) squared norms, not x/y:
cost_scale = 0.5  # 0.5 for half_cost (GeomLoss parity), else 1.0
alpha = cost_scale * (x ** 2).sum(dim=1)  # [n]
beta = cost_scale * (y ** 2).sum(dim=1)   # [m]

# Convert GeomLoss potentials to shifted (for flashstyle apply kernels)
f_shift, g_shift = standard_to_shifted_potentials(f, g, alpha, beta)

# Convert shifted back to GeomLoss standard
f, g = shifted_to_standard_potentials(f_shift, g_shift, alpha, beta)
```

### GeomLoss-Style (Symmetric Updates) — Legacy

```python
from flash_sinkhorn.kernels.sinkhorn_triton_geomloss_sqeuclid import (
    sinkhorn_geomloss_online_potentials_sqeuclid,
)

f, g = sinkhorn_geomloss_online_potentials_sqeuclid(
    x, y, a, b,
    blur=0.1,
    scaling=0.5,
    use_epsilon_scaling=True,
    last_extrapolation=True,
    allow_tf32=False,
    use_exp2=True,
    # Semi-unbalanced parameters
    reach_x=1.0,
    reach_y=None,
    # Kernel tuning
    block_m=64,
    block_n=64,
    block_k=32,
    num_warps=4,
    autotune=False,
)
```

### OTT-Style (Alternating Updates)

```python
from flash_sinkhorn.kernels.sinkhorn_triton_ott_sqeuclid import sinkhorn_potentials_sqeuclid

# OTT-style uses log-weights (loga, logb) instead of weights (a, b)
import torch
loga = torch.log(a)  # a = uniform weights
logb = torch.log(b)

f, g = sinkhorn_potentials_sqeuclid(
    x, y, loga, logb,
    eps=0.1,       # Fixed epsilon
    n_iters=10,    # Fixed iterations
    autotune=True,
    allow_tf32=False,
)
```

### C-Transform / Semi-Dual OT (Non-Entropic)

The hard (non-entropic) Kantorovich c-transform and its differentiable semi-dual
objective — building blocks for the Wasserstein Patch Prior (WPP) and other semi-dual
OT methods. The `n×m` cost matrix is never materialized (O(nd) memory), and gradients
are analytic via Danskin's theorem (no entropic smoothing).

```python
import torch
from flash_sinkhorn import c_transform_fwd, c_transform_cost

x   = torch.randn(4096, 64, device="cuda")   # source points  [n, d]
y   = torch.randn(2048, 64, device="cuda")   # target points  [m, d]
psi = torch.randn(2048,     device="cuda")   # dual potential [m]

# --- (1) c_transform_fwd: raw values + argmin (non-differentiable) ---
#   c_i   = min_j    [ cost_scale * ||x_i - y_j||² - psi_j ]
#   idx_i = argmin_j [ cost_scale * ||x_i - y_j||² - psi_j ]
c_values, argmin_idx = c_transform_fwd(
    x, y, psi,
    cost_scale=1.0,     # 1.0 -> ||x-y||²,  0.5 -> ||x-y||²/2 (GeomLoss convention)
    allow_tf32=True,
    autotune=True,
)
# c_values: [n] float32   argmin_idx: [n] int64

# --- (2) c_transform_cost: differentiable semi-dual objective ---
#   L(x, psi) = Σ_i a_i * c^psi(x_i) + Σ_j b_j * psi_j
x   = x.requires_grad_(True)
psi = psi.requires_grad_(True)
loss = c_transform_cost(
    x, y, psi,
    cost_scale=1.0,
    a=None,             # source weights [n], default uniform 1/n
    b=None,             # target weights [m], default uniform 1/m
)
grad_x, grad_psi = torch.autograd.grad(loss, [x, psi])
#   grad_x_i   = a_i * 2 * cost_scale * (x_i - y_{j*(i)})
#   grad_psi_j = b_j - Σ_{i: j*(i)=j} a_i
```

**Notes**
- Differentiable w.r.t. `x` and `psi` only; `y` must not require grad (raises `NotImplementedError`).
- Weights `a`, `b` must not require grad.
- Tie-breaking: smallest-`j` wins across tiles.
- With `allow_tf32=False`, the streaming kernel subtracts each coordinate pair before
  squaring in FP32. It preserves FP64 inputs through the subtraction. Use this mode for large offsets or distant outliers. It may be slower
  for many features.
- With `allow_tf32=True` (the default), the solver centres the clouds together before
  rounding to TF32. It clamps the average of the centroids to the overlap or gap
  between the two ranges along each coordinate. Distant
  outliers and near ties can change assignments. The x gradient uses the original
  coordinates at the selected cells.
- The low-level `flash_sinkhorn.kernels.c_transform_kernel` computes
  `min_j[-2*cost_scale*⟨x_i, y_j⟩ + bias_j]` with a caller-supplied bias.
  Its caller supplies the coordinates and adds the source norm term.

---

## Comparison with GeomLoss

| Feature | FlashSinkhorn | GeomLoss |
|---------|-----------|----------|
| Cost function | Squared Euclidean only | Multiple (Euclidean, Laplacian, etc.) |
| Backend | Triton (symmetric, alternating, multiscale) | PyTorch / KeOps (tensorized, online, multiscale) |
| Unbalanced OT | Yes (`reach`, `reach_x`, `reach_y`) | Yes (`reach`) |
| Semi-unbalanced OT | Yes (`reach_x` ≠ `reach_y`) | No |
| Debiased Sinkhorn | Yes (`debias=True`) | Yes |
| Early stopping | Yes (`threshold`) | No (epsilon-scaling only) |
| Adaptive padding | Yes (`pad_to_multiple`, variable-size OT) | No |
| Gradient | Analytic (no backprop; not for multiscale) | Analytic (no backprop) |
| HVP | Yes (CG solver; not for multiscale) | No |
| Memory | O(nd) streaming (multiscale also stores its block masks) | O(n + m) symmetric or O(nm) tensorized |

### Migration from GeomLoss

```python
# GeomLoss
from geomloss import SamplesLoss as GeomLossSamplesLoss
loss_geo = GeomLossSamplesLoss("sinkhorn", blur=0.1, scaling=0.5, debias=False)

# FlashSinkhorn with the same settings
from flash_sinkhorn import SamplesLoss
loss_tri = SamplesLoss("sinkhorn", blur=0.1, scaling=0.5, debias=False, half_cost=True, allow_tf32=False)

# Same cost convention (GeomLoss p=2 is |x-y|^2/2); values agree to numerical tolerance
cost_geo = loss_geo(x, y)
cost_tri = loss_tri(x, y)
```

---

## Notes

### Cost and Epsilon Convention

FlashSinkhorn uses **full squared Euclidean cost**: `C(x,y) = ||x - y||²`

The epsilon schedule uses `eps = blur^p`, as in GeomLoss. To compare raw OT potentials, set `potentials=True` and `debias=False` in both libraries and match the cost, weights, schedule and precision:

```python
# For potential parity with FlashSinkhorn, use full squared cost
def full_sqdist_cost(x, y):
    return ((x[:, :, None, :] - y[:, None, :, :]) ** 2).sum(dim=-1)

loss_geo = GeomLossSamplesLoss("sinkhorn", cost=full_sqdist_cost, ...)
loss_tri = SamplesLoss("sinkhorn", ...)

# Raw potentials agree to numerical tolerance (balanced ones up to an additive constant)
```

### Potential Conventions

**GeomLoss convention:**
```
P = diag(a) * exp((f + g - C) / eps) * diag(b)
```

**OTT convention:**
```
P = exp((f_hat + g_hat - C) / eps)
where f_hat = f + eps * log(a), g_hat = g + eps * log(b)
```

**Shifted convention (FlashSinkhorn):**
```
f_shift = f - cost_scale * ||x||²
g_shift = g - cost_scale * ||y||²
```
The shifted formulation factors out the quadratic norm from the LSE, reducing per-tile operations. The `apply_plan_*_flashstyle` kernels expect shifted potentials.

Convert between conventions:
```python
from flash_sinkhorn.hvp import geomloss_to_ott_potentials
f_hat, g_hat = geomloss_to_ott_potentials(f, g, a, b, eps=0.1)

from flash_sinkhorn.kernels.sinkhorn_flashstyle_sqeuclid import standard_to_shifted_potentials, shifted_to_standard_potentials
alpha = 0.5 * (x ** 2).sum(dim=1)  # cost_scale * ||x||²  (cost_scale=0.5 here for half_cost)
beta = 0.5 * (y ** 2).sum(dim=1)   # cost_scale * ||y||²
f_shift, g_shift = standard_to_shifted_potentials(f, g, alpha, beta)
f, g = shifted_to_standard_potentials(f_shift, g_shift, alpha, beta)
```

### Numerical Stability

- Set `allow_tf32=False` for strict FP32 when comparing against CPU references
- For very small `blur`, use a slower schedule (`scaling` closer to 1) followed by more iterations at the target epsilon (`eps_list`), and check convergence; `n_iters` truncates an annealing schedule and never extends it

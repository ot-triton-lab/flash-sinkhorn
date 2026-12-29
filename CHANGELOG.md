# Changelog

## Unreleased

- `sinkhorn_newton` now accepts a verified solution within `tol` without comparing it
  with `g_init` when all weights are positive. Pass `compare_warm_start=True` to retain
  the previous preference for the smaller marginal error. Verification of the returned
  potentials, failed refinement and zero-weight handling are unchanged.
- The default `hvp_preconditioner="auto"` now solves in FP64 with a stored plan and Jacobi scaling, if
  the plan fits in half of the free GPU memory (0.75 GiB for 10,000 points per side). This applies to
  balanced streaming solves with positive damping and more than 32 iterations in the budget.
  Streaming FP32 products were off by up to 24% at small blur while the solver reported convergence.
  The low-level function still returns FP32. Pass `"none"` or `"jacobi"` to avoid FP64 and the memory.
- `inverse_hvp_x_sqeuclid_from_potentials` returns a detached vector. A backward through it was
  incomplete.
- The double backward of `SamplesLoss` warns when the potentials of a balanced problem have a marginal
  error above 1%, because the product can then be off by far more.
- `inverse_hvp_x_sqeuclid_from_potentials` now defaults to `preconditioner="auto"` and inner
  tolerances of `1e-6`, like the HVP. With `preconditioner="topk"` they stay at `1e-8`. FP32 residual
  checks often failed at the old `1e-8`. The solver then reported no convergence, and for balanced
  problems the returned vector was often inaccurate.
- Prevent drift along the constant mode in balanced FP32 Hessian-vector products. When both CG
  tolerances were below what FP32 can reach, such as `1e-8`, the returned vector could be wrong by
  orders of magnitude. Such a solve can still report no convergence, and its accuracy depends on
  the conditioning.

## 0.5.0

### FlashSinkhorn 2

- `SamplesLoss(backend="multiscale")` now defaults to alternating updates for coarse continuation
  and sparse point updates of OT(x, y). Both stages may use over-relaxation. Sparse updates can
  reuse block masks while keeping omitted mass bounded in exact arithmetic. Both methods use the
  same acceptance check. Costs and potentials can differ from v0.4.2 at the same `tol`, which
  targets the marginal error only. The same updates serve all three problems of a debiased cost.
  Dense point updates and `solve_multiscale` called directly keep the symmetric updates. Pass
  `fine_method="symmetric"` for the updates of v0.4.2.
- `backend="multiscale"`: for more than 2^22 pairs, also estimate the error inside up to 8,192 coarse
  cells per side before accepting, chosen by point mass and distance from the cell centroid. A coarse solution could be accepted with a large error on a few
  points, for example two strays next to many copies of one point. Easy solves take 0.01 to 0.27 s
  longer (2^19 to 2^23 points, A100).

### New for small blur

- Add `preconditioner="topk"` for balanced Hessian-vector products (`hvp_preconditioner` in
  `SamplesLoss`): a Chebyshev polynomial of the target overlaps from the largest plan entries
  of each row, solved in FP64. `implicit_grad_x` and `implicit_grad_x_from_potentials` accept it
  too.
- Add `sinkhorn_newton`, a damped Newton refinement of balanced potentials in FP64 over all
  pairs, with the same preconditioner.
- Add `shift_mode="mass"` (`hvp_shift_mode`) for Top-k, which weights the Schur damping by the
  target masses. The default `"raw"` is unchanged.
- Add notebooks for [Newton refinement](https://github.com/ot-triton-lab/flash-sinkhorn/blob/main/examples/advanced/plot_newton_refinement.ipynb)
  and [Top-k Hessian-vector products](https://github.com/ot-triton-lab/flash-sinkhorn/blob/main/examples/advanced/plot_topk_hvp.ipynb).

### Fixes

- Fix the gradients of the dense `SamplesLoss` backends on Triton 3.1. With `num_stages=2` and
  `allow_tf32=True`, both defaults, the gradient with respect to `x` could be off by several
  percent for `d <= 16` with the default `block_k=16`, or `17 <= d <= 32` with `block_k=32`. With
  `num_stages=2` and `block_k >= d`, at either precision, NaN in the GPU memory after `g` could
  corrupt the gradient with respect to `x`, and NaN after `f` the gradient with respect to `y`.
  NaN after the `scale` vector of `apply_plan_mat_flashstyle` could also corrupt Hessian-vector
  products with `allow_tf32=False`; this was seen with 2, 3, 17, 33, 65 and 513 target points.
  None of these errors was observed with Triton 3.4.
- Tune the plan-matrix and HVP kernels separately for row scaling, `use_exp2`, `allow_tf32` and
  single-point clouds. A configuration tuned for one variant could be reused for another and
  exceed the GPU's shared memory. The keys also work with Triton 3.1.
- Resume conjugate gradients in Hessian-vector products when rounding leaves the residual in
  original units just above the tolerance. These solves reported no convergence.

## 0.4.2

### FlashSinkhorn 2

[FlashSinkhorn 2 (FS2)](https://arxiv.org/abs/2610.02395) was accepted at **ICLR 2027**.

- Continue coarse refinement while the marginal error proxy is decreasing, even if progress is
  below 1% per batch. Check every 64 updates. Stop after two consecutive checks at or below
  `tol / 2`, three consecutive comparisons without a decrease, or 65,536 extra updates.
  The fine stage keeps its separate 1% stall check and work budget, with a ceiling of 8,192 updates.
- Inspect `continuation_stop`, `continuation_D`, `continuation_cap` and `continuation_updates` on
  `MultiscaleInfo`. Invalid continuation statistics roll back the potentials and retain the work count.
- Confirm candidate potentials on the full support for small problems and on fresh stratified
  samples for large ones. Large-problem checks remain empirical. For debiased costs,
  `last_multiscale_info` still describes the cross solve. Use `last_multiscale_result.all_accepted`
  for the combined outcome. FS2 remains forward-only.

### Dense transport and differentiation

- Fix missing high-dimensional HVP columns, half-cost implicit gradients and inconsistent
  marginal weights across CG backends. Recompute the residual on the solved subspace and
  report the full residual separately.
- The default HVP preconditioner is now `"auto"`. Eligible balanced streaming solves can retry
  in tiled FP64 within the original iteration budget. Set `hvp_preconditioner="none"` to stay
  on the unpreconditioned FP32 path. A retry can increase runtime.
- Add `stop_mode="marginal_l1"` and `"marginal_linf"` for balanced OT. Validate weights, labels,
  iteration settings and incompatible schedules. For alternating updates, set
  `use_epsilon_scaling=False` with fixed `eps` and `n_iters`. This backend rejects `eps_list`.
- Improve large-reach values and gradients, zero-weight handling, non-contiguous plan
  applications and c-transform accuracy under translation. Dense TF32 rounding now applies
  to centred FP16 and BF16 inputs after promotion. Returned potentials are detached.
- Distinguish out-of-memory results from unavailable dependencies, compilation errors and
  missing or unconverged benchmark measurements.

## 0.4.1

- Correct unbalanced and semi-unbalanced OT values and derivatives, including half-cost scaling and convergence
  reporting. Centre dense inputs in FP32 to reduce sensitivity to a common coordinate offset.
- Add `SamplesLoss(truncate_tf32=None)`, which follows `allow_tf32`. By default, the symmetric and alternating
  backends round centred FP32/FP64 input coordinates to TF32 before padding, so norms and dot products use the
  same rounded cloud. FP32 arithmetic error remains. Rounding has an identity derivative for gradients and
  supported Hessian-vector products; fp16/bf16 inputs receive no additional rounding.
- Set `truncate_tf32=False` to keep centred dense coordinates unrounded. Set `allow_tf32=False` for FP32
  dot products and no default rounding. Multiscale always rounds and rejects `truncate_tf32=False`.
- Round c-transform coordinates before TF32 dot products, and keep the fused Sinkhorn kernel when label costs
  are active.
- Update the API documentation and add 13 runnable examples covering costs, gradients, parameter choices,
  convergence, large point clouds, embeddings, label costs, Hessian-vector products, and semi-dual transport.
- Provide Jupyter notebooks for all 13 examples and two introductory lessons, with reference figures,
  per-section code cells, and a generator that keeps them synchronized with their Python and Markdown sources.

Dense costs and weight gradients assume probability input weights. With `normalize=False`, each input measure
must already sum to one; arbitrary input mass totals remain unsupported for these outputs.

Version 0.4.1 is archived on [PyPI](https://pypi.org/project/flash-sinkhorn/0.4.1/)
and [GitHub](https://github.com/ot-triton-lab/flash-sinkhorn/releases/tag/v0.4.1).

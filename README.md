<p align="center">
  <img src="https://raw.githubusercontent.com/ot-triton-lab/flash-sinkhorn/main/FlashSinkhorn.png" alt="FlashSinkhorn" width="100%">
</p>

# FlashSinkhorn

[![PyPI](https://img.shields.io/pypi/v/flash-sinkhorn)](https://pypi.org/project/flash-sinkhorn/)
[![Python](https://img.shields.io/pypi/pyversions/flash-sinkhorn)](https://pypi.org/project/flash-sinkhorn/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Hugging Face Kernels](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Kernels%20Hub-ffb000)](https://huggingface.co/kernels/yexf308/flash-sinkhorn)
[![Kernel build](https://github.com/ot-triton-lab/flash-sinkhorn/actions/workflows/build-kernel.yml/badge.svg?branch=main)](https://github.com/ot-triton-lab/flash-sinkhorn/actions/workflows/build-kernel.yml)

**Entropic optimal transport in PyTorch + Triton, without storing the pairwise cost matrix.**

[FlashSinkhorn](https://arxiv.org/abs/2602.03067) (ICML 2026 Oral) introduced the dense streaming kernels.
[FlashSinkhorn 2 (FS2)](https://arxiv.org/abs/2610.02395), **accepted at ICLR 2027**,
introduces the multiscale, block-sparse solver.

Dense backends support balanced and relaxed-marginal OT, gradients, supported Hessian-vector products,
and transport-plan application. A streaming c-transform supports semi-dual objectives.

**v0.5.0** speeds up many FS2 solves with alternating updates, tightens the acceptance check, and adds a
Top-k preconditioner for Hessian-vector products and Newton refinement of potentials at small blur.
[Release notes](https://github.com/ot-triton-lab/flash-sinkhorn/blob/main/CHANGELOG.md).

## Install

```bash
pip install --upgrade flash-sinkhorn
```

Requires Python ≥3.9, PyTorch ≥2.5, Triton ≥3.1 and an NVIDIA CUDA GPU.

## Quick Start

```python
import torch
from flash_sinkhorn import SamplesLoss

x = torch.randn(4096, 64, device="cuda", requires_grad=True)
y = torch.randn(4096, 64, device="cuda")

loss = SamplesLoss(blur=0.1, half_cost=True, debias=True, autotune=False)
value = loss(x, y)
grad_x = torch.autograd.grad(value, x)[0]
```

`half_cost=True` selects squared distance divided by two; `debias=True` gives the balanced Sinkhorn
divergence.

**FlashSinkhorn 2 (FS2, `backend="multiscale"`) is forward-only.** It returns costs or detached
potentials for large balanced 3-D clouds. It does not support gradients or Hessian-vector products
(HVPs). For x-only HVPs of the raw OT cost, use `symmetric` or `alternating` with `debias=False`,
fixed targets and weights, and no label cost. See the
[multiscale notebook](https://github.com/ot-triton-lab/flash-sinkhorn/blob/main/examples/scale/plot_multiscale_3d.ipynb).

By default, dense backends subtract the joint centroid before rounding to TF32 for cost evaluation.
They preserve FP64 coordinates through centring when either cloud is FP64.
FP32 arithmetic error remains. `truncate_tf32=None` follows `allow_tf32`; use `allow_tf32=False`
for FP32 dot products without default coordinate rounding.

The [API reference](https://github.com/ot-triton-lab/flash-sinkhorn/blob/main/API.md) covers weights, batching,
unbalanced OT, stopping criteria, precision controls, HVP limits and low-level kernels.

## Examples

[![Gradient flow of 30,000 particles](https://raw.githubusercontent.com/ot-triton-lab/flash-sinkhorn/main/examples/getting_started/images/gradient_flow.gif)](https://github.com/ot-triton-lab/flash-sinkhorn/blob/main/examples/README.md)

Start with [From two point clouds to a differentiable loss](https://github.com/ot-triton-lab/flash-sinkhorn/blob/main/examples/getting_started/first_steps.ipynb),
then [Choose parameters and check the result](https://github.com/ot-triton-lab/flash-sinkhorn/blob/main/examples/choosing_parameters/guide.ipynb).
The [gallery](https://github.com/ot-triton-lab/flash-sinkhorn/blob/main/examples/README.md) contains 17 notebooks
covering gradients, transport maps, relaxed marginals, embeddings, batches and large 3-D clouds.

```bash
pip install --upgrade "flash-sinkhorn[notebooks]"
git clone https://github.com/ot-triton-lab/flash-sinkhorn.git
cd flash-sinkhorn
jupyter lab examples/getting_started/first_steps.ipynb
```

The examples use the installed package. Reference figures come from previous script runs; running the cells
produces fresh outputs. Each application also has a Python script; install `flash-sinkhorn[examples]`
for its plotting dependencies.

## Hugging Face Kernels Hub

Install `kernels` with pip, then load the [Hub package](https://huggingface.co/kernels/yexf308/flash-sinkhorn/tree/v1):

```python
from kernels import get_kernel

flash_sinkhorn = get_kernel("yexf308/flash-sinkhorn", version=1,
                            trust_remote_code=["yexf308/flash-sinkhorn"])
loss = flash_sinkhorn.SamplesLoss(blur=0.1, half_cost=True, debias=True)
```

`trust_remote_code` names the repository whose code you allow to run; review it first. The Hub uses API
version `1` and can be behind PyPI, so check `flash_sinkhorn.__version__` after loading.

## Citation

Cite [FlashSinkhorn](https://arxiv.org/abs/2602.03067) for the dense streaming kernels and
[FlashSinkhorn 2](https://arxiv.org/abs/2610.02395) (ICLR 2027) for the multiscale method.

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{ye2026flashsinkhorn,
  title={FlashSinkhorn: IO-Aware Entropic Optimal Transport on GPU},
  author={Ye, Felix X.-F. and Li, Xingjie and Yu, An and Chang, Ming-Ching and Chu, Linsong and Wertheimer, Davis},
  booktitle={Proceedings of the 43rd International Conference on Machine Learning (ICML)},
  year={2026},
  url={https://arxiv.org/abs/2602.03067}
}

@inproceedings{ye2027flashsinkhorn2,
  title={FlashSinkhorn 2: Block-Sparse Entropic Optimal Transport on {GPU}},
  author={Ye, Felix X.-F. and Lim, Yu Chin Fabian and Wang, Naigang and Wertheimer, Davis},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  eprint={2610.02395},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url={https://arxiv.org/abs/2610.02395}
}
```

</details>

## License

MIT


## Verification and release

Run `python -m pytest` to collect both test directories. CUDA cases skip when
there is no GPU. The workflow's GPU job requires an isolated Linux CUDA runner
with Python 3.11 or later and a compatible PyTorch installation. Set the
repository variable `FLASH_SINKHORN_GPU_RUNNER` to its runner label (default
`gpu`). Fork pull requests run the CPU job only. Main builds normally
require both jobs to pass for the tested SHA. Only the publishing step uses `HF_TOKEN`.

Without such a runner, check out the head of `main` in a clean directory on a CUDA
machine and record `git rev-parse HEAD`. In a fresh environment, install the packages
listed in the GPU job, run its command that prints the CUDA device, then run `python -m
pytest -q`. If the device is found and all tests pass, with the CUDA tests run and not
skipped, start the workflow by hand on `main` with the recorded SHA as `gpu_tested_sha`.
The run skips the GPU job and still requires the CPU job, which rejects a SHA that is
not the head of `main` when the run starts. Later pushes do not stop the run, and a
re-run keeps its original commit.

Forward and backward benchmark CSVs record `status`, exception details,
the requested iteration count, package source and Git SHA when available.
Only a typed CUDA out-of-memory exception sets `oom=True`. Missing measurements
are blank and speed ratios use successful measurements. Old OOM labels need
their original logs for verification.

Run `python -m flash_sinkhorn.bench.bench_accuracy` for a separate time-to-target
comparison of the two FlashSinkhorn dense solvers. The default measures the
solve alone and checks the sum of both marginal L1 errors after timing.
For an end-to-end measurement, pass `--verified`. This includes one external
FP64 check in `time_to_target_s` and requires the larger of the two errors
to meet the tolerance. The solver's internal stopping rule is unchanged.
The two dense routines return a step count without a native convergence flag.
The verified benchmark records `reached_update_limit` separately. The timestamp
is for the returned potentials after verification. It gives no information
about when the first qualifying iterate occurred.
See [timing through verification](API.md#timing-a-balanced-solve-through-verification)
for the same protocol with a dense plan or Newton potentials. Run the module with
`--csr --n 4096 --degree 64` in a fresh process to measure transpose time,
peak allocated and reserved bytes and row order.

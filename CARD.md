---
library_name: kernels
license: MIT
tags:
  - triton
  - optimal-transport
  - sinkhorn
---

# FlashSinkhorn

FlashSinkhorn provides streaming entropic optimal-transport kernels for PyTorch
and Triton. It computes squared-Euclidean Sinkhorn losses without materializing
the full cost matrix.

[FlashSinkhorn 2 (FS2)](https://arxiv.org/abs/2610.02395) was **accepted at ICLR 2027**.
It introduces a multiscale, block-sparse solver for large balanced 3-D point clouds.
The `multiscale` backend returns forward costs or detached potentials. It does
not support gradients or Hessian-vector products (HVPs).

Python package version **0.5.0** uses Hub API version `1`. Its FS2 solver uses
alternating updates by default; pass `fine_method="symmetric"` for those of 0.4.2.
Coarse continuation runs at most 65,536 extra updates, and fine refinement at most
8,192. Check `loss.last_multiscale_result.all_accepted` after a multiscale solve.
See the [release notes](https://github.com/ot-triton-lab/flash-sinkhorn/blob/v0.5.0/CHANGELOG.md)
for the new defaults, the Top-k preconditioner and Newton refinement.

Source code, documentation, and issues live in the GitHub repository:
[ot-triton-lab/flash-sinkhorn](https://github.com/ot-triton-lab/flash-sinkhorn).

## Usage

`trust_remote_code` names the repository whose code you allow to run
([kernels security](https://huggingface.co/docs/kernels/security)). Review the
[Hub code](https://huggingface.co/kernels/yexf308/flash-sinkhorn/tree/v1) first.
`version=1` is the Hub API version and does not pin a Python release.

```python
from kernels import get_kernel

flash_sinkhorn = get_kernel("yexf308/flash-sinkhorn", version=1,
                            trust_remote_code=["yexf308/flash-sinkhorn"])
loss = flash_sinkhorn.SamplesLoss(loss="sinkhorn", blur=0.1, debias=True)
```

The input tensors must be CUDA tensors and require PyTorch and Triton.

## Inverse HVP

For `inverse_hvp_x_sqeuclid_from_potentials`, check `info.cg_converged` before using
the vector. In versions 0.4.2 and 0.5.0, the default inner tolerances can make it stop
without converging and return an inaccurate vector. There, pass `inner_rtol=1e-6`,
`inner_atol=1e-6` and `preconditioner="auto"`. Test results and a usage example are in the
[0.5.0 release notes](https://github.com/ot-triton-lab/flash-sinkhorn/releases/tag/v0.5.0).

## Links

- **GitHub repository:** https://github.com/ot-triton-lab/flash-sinkhorn
- **FlashSinkhorn:** https://arxiv.org/abs/2602.03067 (dense streaming kernels, ICML 2026 Oral)
- **FlashSinkhorn 2:** https://arxiv.org/abs/2610.02395 (multiscale method, ICLR 2027)

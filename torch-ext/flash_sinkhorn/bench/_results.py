"""Shared measurement records for forward and backward benchmarks."""

import inspect
import math
import os
import subprocess
from dataclasses import asdict, dataclass
from functools import lru_cache, wraps
from pathlib import Path

import torch


class Unconverged(RuntimeError):
    """The solver explicitly reported failure to reach its accuracy target."""


def failure_status(exc):
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return "oom"
    if isinstance(exc, ImportError):
        return "unavailable"
    if isinstance(exc, FloatingPointError):
        return "nonfinite"
    if isinstance(exc, Unconverged):
        return "unconverged"
    if type(exc).__name__ in {"CompilationError", "CompileError", "BackendCompilerFailed", "InductorError"}:
        return "compile_error"
    return "runtime_error"


def check_finite(value):
    """Validate an untimed output, including tuples of potentials or gradients."""
    if isinstance(value, (list, tuple)):
        for tensor in value:
            check_finite(tensor)
    elif value is not None:
        if torch.is_tensor(value):
            finite = torch.isfinite(value).all()
        else:
            import numpy as np
            finite = np.isfinite(value).all()
        if not bool(finite):
            raise FloatingPointError("nonfinite benchmark output")


@lru_cache(maxsize=1)
def source_revision():
    root = Path(__file__).resolve().parents[3]
    if (root / ".git").exists():
        try:
            return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                           text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    return os.getenv("GITHUB_SHA", "")


@dataclass
class Measurement:
    method: str
    n: int
    m: int
    d: int
    eps: float

    @classmethod
    def failure(cls, method, n, m, d, eps, exc):
        status = failure_status(exc)
        return cls(method, n, m, d, eps, status=status, oom=status == "oom",
                   error_type=type(exc).__name__, error_message=" ".join(str(exc).split())[:400])

    def record(self):
        return dict(asdict(self), git_sha=source_revision(), package_source=str(Path(__file__).resolve().parents[1]))


def measured(result_type, method):
    """Include dependency loading, data setup, compilation and timing in one failure boundary."""
    def decorate(fn):
        signature = inspect.signature(fn)

        @wraps(fn)
        def wrapper(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            options = bound.arguments
            name = method.format(**options)
            try:
                result = fn(*args, **kwargs)
                if any(isinstance(v, float) and not math.isfinite(v) for v in vars(result).values()):
                    raise FloatingPointError("nonfinite timing or memory measurement")
            except Exception as exc:
                result = result_type.failure(name, options["n"], options["m"], options["d"], options["eps"], exc)
            result.requested_iterations = options["n_iters"]
            return result

        return wrapper
    return decorate

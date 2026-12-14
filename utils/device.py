"""
utils/device.py
---------------
One place that decides what hardware everything runs on.

Stage      : 6 (introduced)  /  7-9 (used by the training entry points)
Status     : IMPLEMENTED.

Reads the `hardware:` section of the config and resolves it against the machine
that is actually present. Two rules that matter:

  * torch is an OPTIONAL import here. Stage 6 generates data with CPU processes and
    must run on a machine with no torch installed at all, so nothing in this module
    may fail at import time because CUDA is missing.
  * `device: auto` never silently picks CUDA for a CPU-bound job. `resolve_device()`
    takes a `prefer_cpu` flag, and the Stage-6 generator sets it, because moving
    voxel maps onto a GPU to run A* would be slower, not faster.

`resolve_worker_count()` translates `num_workers: auto` into something sane for the
current box (leaving one core for the parent process), which is what keeps the
dataset generator from oversubscribing a 2-core container.
"""

from __future__ import annotations

import contextlib
import os
import random
from dataclasses import dataclass
from typing import Any, Iterator, Mapping

__all__ = [
    "HardwareConfig",
    "autocast_context",
    "describe_hardware",
    "resolve_device",
    "resolve_worker_count",
    "seed_everything",
]


@dataclass(frozen=True)
class HardwareConfig:
    """The `hardware:` section of the config."""

    device: str = "auto"
    gpu_id: int = 0
    amp: bool = False
    num_workers: str | int = "auto"
    pin_memory: bool = True
    deterministic: bool = True
    threads_per_worker: int = 1

    def __post_init__(self) -> None:
        if self.device not in ("auto", "cpu", "cuda", "mps"):
            raise ValueError(
                f"hardware.device must be auto | cpu | cuda | mps, got {self.device!r}"
            )
        if self.gpu_id < 0:
            raise ValueError("hardware.gpu_id must be >= 0")
        if isinstance(self.num_workers, int) and self.num_workers < 0:
            raise ValueError("hardware.num_workers must be >= 0 or 'auto'")
        if not isinstance(self.num_workers, int) and self.num_workers != "auto":
            raise ValueError("hardware.num_workers must be an int or 'auto'")
        if self.threads_per_worker < 1:
            raise ValueError("hardware.threads_per_worker must be >= 1")

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "HardwareConfig":
        section = dict(cfg.get("hardware", {}) or {})
        workers = section.get("num_workers", "auto")
        if isinstance(workers, str) and workers != "auto":
            workers = int(workers)
        runtime = dict(cfg.get("runtime", {}) or {})
        return cls(
            device=str(section.get("device", runtime.get("device", "auto"))),
            gpu_id=int(section.get("gpu_id", 0)),
            amp=bool(section.get("amp", False)),
            num_workers=workers,
            pin_memory=bool(section.get("pin_memory", True)),
            deterministic=bool(section.get("deterministic",
                                           runtime.get("deterministic", True))),
            threads_per_worker=int(section.get("threads_per_worker", 1)),
        )


def _torch():
    """Import torch lazily, returning None when it is not installed."""
    try:
        import torch

        return torch
    except ImportError:
        return None


def resolve_device(config: HardwareConfig | Mapping[str, Any],
                   prefer_cpu: bool = False) -> str:
    """Concrete device string. `prefer_cpu` wins over `auto`, never over an explicit ask."""
    hardware = (
        config if isinstance(config, HardwareConfig) else HardwareConfig.from_config(config)
    )
    if hardware.device == "cpu":
        return "cpu"
    if hardware.device == "cuda":
        torch = _torch()
        if torch is None or not torch.cuda.is_available():
            return "cpu"
        return f"cuda:{hardware.gpu_id}"
    if hardware.device == "mps":
        torch = _torch()
        available = bool(
            torch is not None
            and getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        )
        return "mps" if available else "cpu"

    # auto
    if prefer_cpu:
        return "cpu"
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        return f"cuda:{hardware.gpu_id}"
    return "cpu"


def resolve_worker_count(config: HardwareConfig | Mapping[str, Any],
                         requested: int | None = None,
                         reserve_cores: int = 1) -> int:
    """How many worker processes to start. 1 means "run in this process"."""
    hardware = (
        config if isinstance(config, HardwareConfig) else HardwareConfig.from_config(config)
    )
    if requested is not None:
        return max(1, int(requested))
    if isinstance(hardware.num_workers, int) and hardware.num_workers > 0:
        return max(1, hardware.num_workers)
    cores = os.cpu_count() or 1
    return max(1, cores - max(0, int(reserve_cores)))


def limit_thread_pools(threads: int = 1) -> None:
    """Pin BLAS/OpenMP to `threads` per process.

    Numpy's thread pool fights the process pool: with 8 workers each spawning 8 BLAS
    threads the machine thrashes. Must be called BEFORE numpy is imported in a
    worker, which is why the generator sets it in the worker initialiser.
    """
    value = str(max(1, int(threads)))
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(name, value)


@contextlib.contextmanager
def autocast_context(device: str, enabled: bool) -> Iterator[None]:
    """Mixed-precision context, a no-op without torch or on CPU."""
    torch = _torch()
    if torch is None or not enabled or not device.startswith("cuda"):
        yield
        return
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        yield


def seed_everything(seed: int, deterministic: bool = True) -> int:
    """Seed python / numpy / torch consistently. Returns the seed for logging."""
    seed = int(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32))
    except ImportError:
        pass
    torch = _torch()
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    return seed


def describe_hardware(config: HardwareConfig | Mapping[str, Any],
                      prefer_cpu: bool = False) -> dict[str, Any]:
    """Everything worth printing in a run header or storing in a dataset manifest."""
    hardware = (
        config if isinstance(config, HardwareConfig) else HardwareConfig.from_config(config)
    )
    torch = _torch()
    device = resolve_device(hardware, prefer_cpu=prefer_cpu)
    info: dict[str, Any] = {
        "requested_device": hardware.device,
        "resolved_device": device,
        "gpu_id": hardware.gpu_id,
        "amp": hardware.amp and device.startswith("cuda"),
        "num_workers": resolve_worker_count(hardware),
        "pin_memory": hardware.pin_memory and device.startswith("cuda"),
        "cpu_count": os.cpu_count(),
        "torch_available": torch is not None,
    }
    if torch is not None:
        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            index = min(hardware.gpu_id, torch.cuda.device_count() - 1)
            info["gpu_name"] = torch.cuda.get_device_name(index)
            info["gpu_count"] = torch.cuda.device_count()
    return info

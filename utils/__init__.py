"""
utils -- cross-cutting helpers that belong to no single layer.

    device.py   hardware resolution (CPU / CUDA / AMP / workers), used by the
                Stage 6-9 data generation and training entry points.
"""

from __future__ import annotations

from .device import (
    HardwareConfig,
    autocast_context,
    describe_hardware,
    resolve_device,
    resolve_worker_count,
    seed_everything,
)

__all__ = [
    "HardwareConfig",
    "autocast_context",
    "describe_hardware",
    "resolve_device",
    "resolve_worker_count",
    "seed_everything",
]

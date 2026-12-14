"""
environment/noise.py
--------------------
Shared numeric helpers for procedural field generation (Stage 1).

Stage      : 1
Status     : IMPLEMENTED.

This module holds no classes -- only pure, deterministic array helpers shared by
`terrain.py` and `wind_field.py`, so neither of them duplicates interpolation or
smoothing code. Everything is numpy-only on purpose: the environment layer must
stay importable without scipy so that Stage 1 has no optional dependency.

All functions are deterministic given the `numpy.random.Generator` passed in.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "bilinear_resize",
    "fbm_2d",
    "gaussian_blur_2d",
    "smooth_noise_3d",
    "unit_vector_from_bearing",
]

FloatArray = NDArray[np.float32]


def bilinear_resize(source: FloatArray, shape: tuple[int, int]) -> FloatArray:
    """Bilinearly resample a 2D array onto `shape` (corner-aligned)."""
    if source.ndim != 2:
        raise ValueError(f"source must be 2D, got shape {source.shape}")
    nx, ny = shape
    if nx < 1 or ny < 1:
        raise ValueError(f"target shape must be positive, got {shape}")
    sx, sy = source.shape

    xs = np.linspace(0.0, sx - 1, nx, dtype=np.float32)
    ys = np.linspace(0.0, sy - 1, ny, dtype=np.float32)
    x0 = np.floor(xs).astype(np.intp)
    y0 = np.floor(ys).astype(np.intp)
    x1 = np.minimum(x0 + 1, sx - 1)
    y1 = np.minimum(y0 + 1, sy - 1)
    tx = (xs - x0).astype(np.float32)[:, None]
    ty = (ys - y0).astype(np.float32)[None, :]

    src = source.astype(np.float32, copy=False)
    top = src[np.ix_(x0, y0)] * (1.0 - ty) + src[np.ix_(x0, y1)] * ty
    bottom = src[np.ix_(x1, y0)] * (1.0 - ty) + src[np.ix_(x1, y1)] * ty
    return (top * (1.0 - tx) + bottom * tx).astype(np.float32)


def fbm_2d(
    shape: tuple[int, int],
    rng: np.random.Generator,
    octaves: int = 5,
    roughness: float = 0.55,
    base_resolution: int = 2,
) -> FloatArray:
    """Fractional Brownian motion in [0, 1] by summing bilinear value-noise octaves.

    `roughness` in (0, 1) is the amplitude decay per octave: small values give a
    smooth, rolling landscape, values near 1 give a jagged one.
    """
    if not 0.0 < roughness < 1.0:
        raise ValueError(f"roughness must lie in (0, 1), got {roughness}")
    if octaves < 1:
        raise ValueError(f"octaves must be >= 1, got {octaves}")

    field = np.zeros(shape, dtype=np.float32)
    amplitude = 1.0
    total = 0.0
    resolution = max(1, base_resolution)
    for _ in range(octaves):
        coarse = rng.random((resolution + 1, resolution + 1), dtype=np.float32)
        field += amplitude * bilinear_resize(coarse, shape)
        total += amplitude
        amplitude *= roughness
        resolution *= 2
    field /= total

    lo = float(field.min())
    hi = float(field.max())
    if hi - lo < 1e-12:
        return np.zeros(shape, dtype=np.float32)
    return ((field - lo) / (hi - lo)).astype(np.float32)


def gaussian_blur_2d(field: FloatArray, sigma: float) -> FloatArray:
    """Separable Gaussian blur with edge clamping. `sigma` is in cells."""
    if sigma <= 0.0:
        return field.astype(np.float32, copy=True)
    radius = max(1, int(round(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= kernel.sum()

    out = field.astype(np.float32, copy=True)
    for axis in (0, 1):
        pad_width = [(0, 0), (0, 0)]
        pad_width[axis] = (radius, radius)
        padded = np.pad(out, pad_width, mode="edge")
        length = out.shape[axis]
        accumulator = np.zeros_like(out)
        for offset, weight in enumerate(kernel):
            window: list[slice] = [slice(None), slice(None)]
            window[axis] = slice(offset, offset + length)
            accumulator += weight * padded[tuple(window)]
        out = accumulator
    return out.astype(np.float32)


def _upsample_axis(array: FloatArray, size: int, axis: int) -> FloatArray:
    """Linearly resample `array` along one axis to `size` samples."""
    src = array.shape[axis]
    if src == size:
        return array
    positions = np.linspace(0.0, src - 1, size, dtype=np.float32)
    i0 = np.floor(positions).astype(np.intp)
    i1 = np.minimum(i0 + 1, src - 1)
    weight = (positions - i0).astype(np.float32)
    shape = [1] * array.ndim
    shape[axis] = size
    weight = weight.reshape(shape)
    lower = np.take(array, i0, axis=axis)
    upper = np.take(array, i1, axis=axis)
    return (lower * (1.0 - weight) + upper * weight).astype(np.float32)


def smooth_noise_3d(
    shape: tuple[int, int, int],
    rng: np.random.Generator,
    correlation_cells: float = 4.0,
) -> FloatArray:
    """Spatially correlated noise in [-1, 1] with the given correlation length."""
    correlation = max(1.0, float(correlation_cells))
    coarse_shape = tuple(max(2, int(np.ceil(n / correlation)) + 1) for n in shape)
    field = (rng.random(coarse_shape, dtype=np.float32) * 2.0 - 1.0)
    for axis, size in enumerate(shape):
        field = _upsample_axis(field, size, axis)
    return field.astype(np.float32)


def unit_vector_from_bearing(bearing_deg: float) -> FloatArray:
    """Horizontal unit vector for a compass bearing the flow travels TOWARDS.

    0 deg = +y (north), 90 deg = +x (east), matching the meteorological
    convention used by `environment.wind.direction_deg` in the config.
    """
    radians = np.deg2rad(float(bearing_deg))
    return np.array([np.sin(radians), np.cos(radians), 0.0], dtype=np.float32)

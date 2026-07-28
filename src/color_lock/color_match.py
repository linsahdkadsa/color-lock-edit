"""Bounded local color matching for generated edit pixels."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .composite import CompositeError, validate_pair
from .metrics import srgb_to_lab


@dataclass(frozen=True)
class ColorMatchResult:
    image: Image.Image
    mode: str
    shift: tuple[float, float, float]
    reference_pixels: int
    max_shift: float


def lab_to_srgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE Lab (D65) values to uint8 sRGB."""
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    epsilon = 216 / 24389
    kappa = 24389 / 27

    def inverse_f(value: np.ndarray) -> np.ndarray:
        cube = value**3
        return np.where(cube > epsilon, cube, (116 * value - 16) / kappa)

    xyz = np.stack([inverse_f(fx), inverse_f(fy), inverse_f(fz)], axis=-1)
    xyz *= np.array([0.95047, 1.0, 1.08883])
    matrix = np.array(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        dtype=np.float64,
    )
    linear = xyz @ matrix.T
    srgb = np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.maximum(linear, 0) ** (1 / 2.4) - 0.055,
    )
    return np.clip(np.rint(srgb * 255), 0, 255).astype(np.uint8)


def match_local_color(
    original: Image.Image,
    edited: Image.Image,
    reference_mask: Image.Image,
    apply_mask: Image.Image,
    *,
    mode: str = "lab",
    max_shift: float = 8.0,
) -> ColorMatchResult:
    """Match edited pixels using only statistics from an explicit local ring."""
    validate_pair(original, edited)
    if mode not in {"none", "rgb", "lab", "luminance"}:
        raise CompositeError("Color match mode must be none, rgb, lab, or luminance.")
    if max_shift < 0:
        raise CompositeError("Maximum color shift must be zero or greater.")
    if reference_mask.size != original.size or apply_mask.size != original.size:
        raise CompositeError("Color-match mask size does not match image size.")

    original_values = np.asarray(original, dtype=np.uint8)
    edited_values = np.asarray(edited, dtype=np.uint8)
    reference = np.asarray(reference_mask.convert("L"), dtype=np.uint8) > 0
    apply_alpha = np.asarray(apply_mask.convert("L"), dtype=np.float64) / 255.0
    count = int(reference.sum())
    if mode == "none":
        return ColorMatchResult(edited.copy(), mode, (0.0, 0.0, 0.0), count, max_shift)
    if count < 8:
        raise CompositeError("Local color matching requires at least 8 reference pixels.")

    original_rgb = original_values[..., :3]
    edited_rgb = edited_values[..., :3]
    if mode == "rgb":
        shift = original_rgb[reference].mean(axis=0) - edited_rgb[reference].mean(axis=0)
        shift = np.clip(shift, -max_shift, max_shift)
        corrected_rgb = np.clip(
            edited_rgb.astype(np.float64) + shift,
            0,
            255,
        )
    else:
        original_lab = srgb_to_lab(original_rgb)
        edited_lab = srgb_to_lab(edited_rgb)
        shift = original_lab[reference].mean(axis=0) - edited_lab[reference].mean(axis=0)
        if mode == "luminance":
            shift[1:] = 0.0
        shift = np.clip(shift, -max_shift, max_shift)
        corrected_rgb = lab_to_srgb(edited_lab + shift).astype(np.float64)

    blended_rgb = np.rint(
        edited_rgb * (1.0 - apply_alpha[..., None])
        + corrected_rgb * apply_alpha[..., None]
    ).astype(np.uint8)
    result = original_values.copy() if original.mode == "RGBA" else edited_values.copy()
    result[..., :3] = blended_rgb
    if original.mode == "RGBA":
        result[..., 3] = edited_values[..., 3]
    return ColorMatchResult(
        Image.fromarray(result, original.mode),
        mode,
        tuple(float(value) for value in shift),
        count,
        float(max_shift),
    )

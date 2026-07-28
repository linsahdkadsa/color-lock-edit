"""Pixel and colorimetric verification for protected image regions."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image

from .composite import CompositeError, load_png, validate_pair
from .masks import build_edit_mask


SCHEMA_VERSION = "1.0"


class VerificationError(ValueError):
    """Raised when verification inputs are invalid."""


def srgb_to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 sRGB values to CIE Lab using a D65 white point."""
    rgb = rgb_u8.astype(np.float64) / 255.0
    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float64,
    )
    xyz = linear @ matrix.T
    xyz /= np.array([0.95047, 1.0, 1.08883], dtype=np.float64)
    epsilon = 216 / 24389
    kappa = 24389 / 27
    f = np.where(xyz > epsilon, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    lab = np.empty_like(f)
    lab[..., 0] = 116 * f[..., 1] - 16
    lab[..., 1] = 500 * (f[..., 0] - f[..., 1])
    lab[..., 2] = 200 * (f[..., 1] - f[..., 2])
    return lab


def _max_difference(
    original: np.ndarray,
    result: np.ndarray,
    protected: np.ndarray,
    mode: str,
) -> dict[str, Any] | None:
    abs_delta = np.abs(result.astype(np.int16) - original.astype(np.int16))
    masked = np.where(protected[..., None], abs_delta, -1)
    flat_index = int(np.argmax(masked))
    y, x, channel = np.unravel_index(flat_index, masked.shape)
    difference = int(masked[y, x, channel])
    if difference <= 0:
        return None
    channel_names = list(mode)
    return {
        "x": int(x),
        "y": int(y),
        "channel": channel_names[channel],
        "absolute_difference": difference,
        "original_value": int(original[y, x, channel]),
        "result_value": int(result[y, x, channel]),
    }


def verify_images(
    original: Image.Image,
    result: Image.Image,
    edit_alpha: Image.Image,
) -> dict[str, Any]:
    """Measure changes where the effective edit alpha is exactly zero."""
    try:
        validate_pair(original, result)
    except CompositeError as exc:
        raise VerificationError(str(exc)) from exc
    if edit_alpha.size != original.size:
        raise VerificationError(
            f"Mask size {edit_alpha.size!r} does not match image size {original.size!r}."
        )
    original_values = np.asarray(original, dtype=np.uint8)
    result_values = np.asarray(result, dtype=np.uint8)
    alpha = np.asarray(edit_alpha.convert("L"), dtype=np.uint8)
    protected = alpha == 0
    protected_count = int(protected.sum())
    total_count = int(protected.size)
    if protected_count == 0:
        raise VerificationError("Effective edit mask leaves no protected pixels.")

    delta = result_values.astype(np.int16) - original_values.astype(np.int16)
    abs_delta = np.abs(delta)
    rgb_abs_delta = abs_delta[..., :3]
    any_channel_changed = np.any(abs_delta > 0, axis=2)
    rgb_gt3 = np.max(rgb_abs_delta, axis=2) > 3
    original_rgb = original_values[..., :3]
    result_rgb = result_values[..., :3]
    original_mean_lab = srgb_to_lab(original_rgb)[protected].mean(axis=0)
    result_mean_lab = srgb_to_lab(result_rgb)[protected].mean(axis=0)
    lab_shift = result_mean_lab - original_mean_lab

    changed_count = int(any_channel_changed[protected].sum())
    mean_abs_rgb = float(rgb_abs_delta[protected].mean())
    delta_e76 = float(np.linalg.norm(lab_shift))
    strict_pass = (
        changed_count == 0
        and mean_abs_rgb == 0.0
        and delta_e76 == 0.0
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "image": {
            "width": original.width,
            "height": original.height,
            "mode": original.mode,
        },
        "regions": {
            "total_pixels": total_count,
            "edit_influence_pixels": total_count - protected_count,
            "edit_influence_pct": 100 * (total_count - protected_count) / total_count,
            "protected_pixels": protected_count,
            "protected_pct": 100 * protected_count / total_count,
        },
        "protected_metrics": {
            "changed_pixels": changed_count,
            "changed_pixels_pct": 100 * changed_count / protected_count,
            "max_rgb_channel_gt3_pixels": int(rgb_gt3[protected].sum()),
            "max_rgb_channel_gt3_pct": 100 * float(rgb_gt3[protected].mean()),
            "mean_abs_rgb_channel_difference": mean_abs_rgb,
            "mean_color_delta_e76": delta_e76,
            "delta_l": float(lab_shift[0]),
            "delta_a": float(lab_shift[1]),
            "delta_b": float(lab_shift[2]),
            "max_difference": _max_difference(
                original_values,
                result_values,
                protected,
                original.mode,
            ),
        },
        "strict_zero_difference": {
            "passed": strict_pass,
            "requirements": {
                "changed_pixels_pct": 0.0,
                "mean_abs_rgb_channel_difference": 0.0,
                "mean_color_delta_e76": 0.0,
            },
        },
    }


def verify_paths(
    original_path: str | Path,
    result_path: str | Path,
    *,
    mask_path: str | Path | None = None,
    rect: Sequence[int] | None = None,
    polygon: Iterable[Sequence[int]] | None = None,
    mask_mode: str = "edit",
    feather: float = 0.0,
) -> dict[str, Any]:
    original, _ = load_png(original_path, "Original")
    result, _ = load_png(result_path, "Result")
    try:
        validate_pair(original, result)
    except CompositeError as exc:
        raise VerificationError(str(exc)) from exc
    edit_alpha = build_edit_mask(
        original.size,
        mask_path=mask_path,
        rect=rect,
        polygon=polygon,
        mask_mode=mask_mode,
        feather=feather,
    )
    metrics = verify_images(original, result, edit_alpha)
    metrics["inputs"] = {
        "original": str(Path(original_path)),
        "result": str(Path(result_path)),
        "mask_mode": mask_mode,
        "feather": float(feather),
    }
    return metrics

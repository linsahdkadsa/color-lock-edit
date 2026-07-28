"""Explicitly register a full-frame or cropped AI edit to the original plate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .composite import CompositeError
from .crop import BBox


@dataclass(frozen=True)
class RegistrationResult:
    image: Image.Image
    method: str
    source_size: tuple[int, int]
    target_size: tuple[int, int]
    score: float
    passed: bool


def _gradient_luminance(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722])
    gx = np.zeros_like(luminance)
    gy = np.zeros_like(luminance)
    gx[:, 1:] = np.diff(luminance, axis=1)
    gy[1:, :] = np.diff(luminance, axis=0)
    return np.hypot(gx, gy)


def alignment_score(
    original: Image.Image,
    edited: Image.Image,
    reference_mask: Image.Image | None = None,
) -> float:
    """Return gradient correlation in a reference region, from -1 to 1."""
    if original.size != edited.size:
        raise CompositeError("Alignment score requires equal image sizes.")
    left = _gradient_luminance(original)
    right = _gradient_luminance(edited)
    selected = np.ones(left.shape, dtype=bool)
    if reference_mask is not None:
        if reference_mask.size != original.size:
            raise CompositeError("Registration reference mask size mismatch.")
        selected = np.asarray(reference_mask.convert("L"), dtype=np.uint8) > 0
    selected &= np.isfinite(left) & np.isfinite(right)
    if int(selected.sum()) < 16:
        return 0.0
    a = left[selected]
    b = right[selected]
    a -= a.mean()
    b -= b.mean()
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denominator == 0.0 else float(np.dot(a, b) / denominator)


def register_edited(
    original: Image.Image,
    edited: Image.Image,
    *,
    edit_bbox: BBox | None = None,
    allow_full_frame_resize: bool = False,
    reference_mask: Image.Image | None = None,
    minimum_score: float = 0.0,
) -> RegistrationResult:
    """Register only through an identity, exact crop paste, or explicit resize."""
    if edited.mode != original.mode:
        raise CompositeError(
            f"Image modes differ: original={original.mode!r}, edited={edited.mode!r}."
        )
    source_size = edited.size
    method = "identity"
    if edited.size == original.size:
        registered = edited.copy()
    elif edit_bbox is not None:
        x0, y0, x1, y1 = edit_bbox
        expected = (x1 - x0, y1 - y0)
        if edited.size != expected:
            raise CompositeError(
                f"Edited patch size {edited.size!r} does not match bbox size {expected!r}."
            )
        if not (0 <= x0 < x1 <= original.width and 0 <= y0 < y1 <= original.height):
            raise CompositeError("Edited patch bbox lies outside the original image.")
        registered = original.copy()
        registered.paste(edited, (x0, y0))
        method = "exact_patch"
    elif allow_full_frame_resize:
        registered = edited.resize(original.size, Image.Resampling.LANCZOS)
        method = "explicit_full_frame_resize"
    else:
        raise CompositeError(
            f"Image sizes differ: original={original.size!r}, edited={edited.size!r}. "
            "Provide an exact edited patch bbox or explicitly opt into full-frame resize."
        )

    score = alignment_score(original, registered, reference_mask)
    passed = score >= minimum_score
    if minimum_score > 0 and not passed:
        raise CompositeError(
            f"Registration score {score:.6f} is below required minimum "
            f"{minimum_score:.6f}."
        )
    return RegistrationResult(
        image=registered,
        method=method,
        source_size=source_size,
        target_size=original.size,
        score=score,
        passed=passed,
    )

"""Build explicit object, interaction, seam, and protected image zones."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from .masks import MaskError, file_mask


@dataclass(frozen=True)
class EditZones:
    """Normalized masks used by the orchestration pipeline."""

    object_alpha: Image.Image
    interaction_alpha: Image.Image
    edit_alpha: Image.Image
    protect_mask: Image.Image
    seam_mask: Image.Image


def _binary_filter(values: np.ndarray, width: int, *, dilate: bool) -> np.ndarray:
    if width <= 0:
        return values
    size = width * 2 + 1
    image = Image.fromarray(values.astype(np.uint8) * 255, "L")
    filtered = image.filter(
        ImageFilter.MaxFilter(size) if dilate else ImageFilter.MinFilter(size)
    )
    return np.asarray(filtered, dtype=np.uint8) > 0


def boundary_ring(mask: Image.Image, width: int = 3) -> Image.Image:
    """Return a ring straddling the binary boundary of a non-zero mask."""
    if width < 1:
        raise MaskError("Seam width must be at least 1 pixel.")
    active = np.asarray(mask.convert("L"), dtype=np.uint8) > 0
    if not active.any():
        raise MaskError("The combined edit masks contain no editable pixels.")
    dilated = _binary_filter(active, width, dilate=True)
    eroded = _binary_filter(active, width, dilate=False)
    ring = dilated & ~eroded
    return Image.fromarray(ring.astype(np.uint8) * 255, "L")


def build_zones(
    object_mask: Image.Image,
    interaction_mask: Image.Image | None = None,
    protect_mask: Image.Image | None = None,
    *,
    seam_width: int = 3,
) -> EditZones:
    """Combine explicit masks while treating white protect pixels as immutable."""
    object_alpha = object_mask.convert("L")
    size = object_alpha.size
    interaction_alpha = (
        interaction_mask.convert("L")
        if interaction_mask is not None
        else Image.new("L", size, 0)
    )
    if interaction_alpha.size != size:
        raise MaskError("Interaction mask size does not match object mask size.")

    object_values = np.asarray(object_alpha, dtype=np.uint8)
    interaction_values = np.asarray(interaction_alpha, dtype=np.uint8)
    combined = np.maximum(object_values, interaction_values)

    if protect_mask is not None:
        normalized_protect = protect_mask.convert("L")
        if normalized_protect.size != size:
            raise MaskError("Protect mask size does not match object mask size.")
        explicit_protect = np.asarray(normalized_protect, dtype=np.uint8) > 0
        overlap = explicit_protect & (combined > 0)
        if overlap.any():
            raise MaskError(
                "Protect mask overlaps object/interaction influence; zones must be unambiguous."
            )
        combined[explicit_protect] = 0

    if not np.any(combined > 0):
        raise MaskError("The combined edit masks contain no editable pixels.")
    derived_protect = combined == 0
    edit_alpha = Image.fromarray(combined, "L")
    soft_transition = (combined > 0) & (combined < 255)
    seam = (
        Image.fromarray(soft_transition.astype(np.uint8) * 255, "L")
        if soft_transition.any()
        else boundary_ring(edit_alpha, seam_width)
    )
    return EditZones(
        object_alpha=object_alpha,
        interaction_alpha=interaction_alpha,
        edit_alpha=edit_alpha,
        protect_mask=Image.fromarray(derived_protect.astype(np.uint8) * 255, "L"),
        seam_mask=seam,
    )


def load_zones(
    size: tuple[int, int],
    *,
    object_mask_path: str | Path,
    interaction_mask_path: str | Path | None = None,
    protect_mask_path: str | Path | None = None,
    seam_width: int = 3,
) -> EditZones:
    """Load PNG zone masks without resizing them."""
    object_mask = file_mask(object_mask_path, size)
    interaction = (
        file_mask(interaction_mask_path, size)
        if interaction_mask_path is not None
        else None
    )
    protect = (
        file_mask(protect_mask_path, size)
        if protect_mask_path is not None
        else None
    )
    return build_zones(
        object_mask,
        interaction,
        protect,
        seam_width=seam_width,
    )

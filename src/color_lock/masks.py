"""Build and normalize edit masks."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


class MaskError(ValueError):
    """Raised when a mask specification is invalid."""


def _validate_size(size: tuple[int, int]) -> None:
    width, height = size
    if width <= 0 or height <= 0:
        raise MaskError(f"Image dimensions must be positive, got {size!r}.")


def rectangle_mask(
    size: tuple[int, int],
    rect: Sequence[int],
) -> Image.Image:
    """Return an L mask whose rectangle uses exclusive right/bottom bounds."""
    _validate_size(size)
    if len(rect) != 4:
        raise MaskError("Rectangle must contain x0,y0,x1,y1.")
    x0, y0, x1, y1 = (int(value) for value in rect)
    width, height = size
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise MaskError(
            f"Rectangle {(x0, y0, x1, y1)!r} is outside image size {size!r}."
        )
    values = np.zeros((height, width), dtype=np.uint8)
    values[y0:y1, x0:x1] = 255
    return Image.fromarray(values, mode="L")


def polygon_mask(
    size: tuple[int, int],
    points: Iterable[Sequence[int]],
) -> Image.Image:
    """Return an L mask with a filled polygon."""
    _validate_size(size)
    normalized = [(int(point[0]), int(point[1])) for point in points]
    if len(normalized) < 3:
        raise MaskError("Polygon must contain at least three points.")
    width, height = size
    for x, y in normalized:
        if not (0 <= x < width and 0 <= y < height):
            raise MaskError(
                f"Polygon point {(x, y)!r} is outside image size {size!r}."
            )
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).polygon(normalized, fill=255)
    return mask


def file_mask(path: str | Path, size: tuple[int, int]) -> Image.Image:
    """Load a grayscale PNG mask without resizing it."""
    mask_path = Path(path)
    if mask_path.suffix.lower() != ".png":
        raise MaskError("Mask input must be a PNG file.")
    with Image.open(mask_path) as source:
        if source.format != "PNG":
            raise MaskError("Mask input must be encoded as PNG.")
        mask = source.convert("L")
    if mask.size != size:
        raise MaskError(
            f"Mask size {mask.size!r} does not match image size {size!r}."
        )
    return mask


def normalize_edit_mask(
    mask: Image.Image,
    *,
    mask_mode: str = "edit",
    feather: float = 0.0,
) -> Image.Image:
    """Convert an edit/protect mask to the effective edit alpha."""
    if mask_mode not in {"edit", "protect"}:
        raise MaskError("mask_mode must be 'edit' or 'protect'.")
    if feather < 0:
        raise MaskError("feather must be zero or greater.")
    normalized = mask.convert("L")
    if mask_mode == "protect":
        normalized = Image.fromarray(
            255 - np.asarray(normalized, dtype=np.uint8),
            mode="L",
        )
    if feather > 0:
        normalized = normalized.filter(ImageFilter.GaussianBlur(radius=feather))
    return normalized


def parse_rectangle(value: str) -> tuple[int, int, int, int]:
    try:
        parts = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as exc:
        raise MaskError("Rectangle must be x0,y0,x1,y1.") from exc
    if len(parts) != 4:
        raise MaskError("Rectangle must be x0,y0,x1,y1.")
    return parts


def parse_polygon(value: str) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    try:
        for item in value.replace(";", " ").split():
            x_text, y_text = item.split(",", 1)
            points.append((int(x_text), int(y_text)))
    except (TypeError, ValueError) as exc:
        raise MaskError(
            "Polygon must be formatted as 'x1,y1 x2,y2 x3,y3'."
        ) from exc
    if len(points) < 3:
        raise MaskError("Polygon must contain at least three points.")
    return points


def build_edit_mask(
    size: tuple[int, int],
    *,
    mask_path: str | Path | None = None,
    rect: Sequence[int] | None = None,
    polygon: Iterable[Sequence[int]] | None = None,
    mask_mode: str = "edit",
    feather: float = 0.0,
) -> Image.Image:
    """Build one effective edit alpha from exactly one mask source."""
    sources = sum(value is not None for value in (mask_path, rect, polygon))
    if sources != 1:
        raise MaskError("Provide exactly one of mask_path, rect, or polygon.")
    if mask_path is not None:
        raw = file_mask(mask_path, size)
    elif rect is not None:
        raw = rectangle_mask(size, rect)
    else:
        assert polygon is not None
        raw = polygon_mask(size, polygon)
    return normalize_edit_mask(raw, mask_mode=mask_mode, feather=feather)

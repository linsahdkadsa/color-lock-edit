"""Composite an edited image over a frozen original plate."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

from .masks import build_edit_mask


class CompositeError(ValueError):
    """Raised when images cannot be composited safely."""


def _validate_image(image: Image.Image, label: str) -> None:
    if image.mode not in {"RGB", "RGBA"}:
        raise CompositeError(
            f"{label} image mode must be RGB or RGBA, got {image.mode!r}."
        )


def load_png(path: str | Path, label: str) -> tuple[Image.Image, dict]:
    image_path = Path(path)
    if image_path.suffix.lower() != ".png":
        raise CompositeError(f"{label} input must be a PNG file.")
    with Image.open(image_path) as source:
        if source.format != "PNG":
            raise CompositeError(f"{label} input must be encoded as PNG.")
        image = source.copy()
        info = dict(source.info)
    _validate_image(image, label)
    return image, info


def validate_pair(original: Image.Image, edited: Image.Image) -> None:
    _validate_image(original, "Original")
    _validate_image(edited, "Edited")
    if original.size != edited.size:
        raise CompositeError(
            f"Image sizes differ: original={original.size!r}, edited={edited.size!r}. "
            "Resize explicitly before using color-lock; silent resizing is forbidden."
        )
    if original.mode != edited.mode:
        raise CompositeError(
            f"Image modes differ: original={original.mode!r}, edited={edited.mode!r}."
        )


def composite_images(
    original: Image.Image,
    edited: Image.Image,
    edit_alpha: Image.Image,
) -> Image.Image:
    """Blend only where edit_alpha is non-zero and copy all other pixels."""
    validate_pair(original, edited)
    if edit_alpha.size != original.size:
        raise CompositeError(
            f"Mask size {edit_alpha.size!r} does not match image size {original.size!r}."
        )
    original_values = np.asarray(original, dtype=np.uint8)
    edited_values = np.asarray(edited, dtype=np.uint8)
    alpha = np.asarray(edit_alpha.convert("L"), dtype=np.uint8)
    alpha_16 = alpha.astype(np.uint16)[..., None]
    original_16 = original_values.astype(np.uint16)
    edited_16 = edited_values.astype(np.uint16)
    blended = (
        original_16 * (255 - alpha_16) + edited_16 * alpha_16 + 127
    ) // 255
    result = blended.astype(np.uint8)
    protected = alpha == 0
    result[protected] = original_values[protected]
    return Image.fromarray(result, mode=original.mode)


def save_png(
    image: Image.Image,
    output: str | Path,
    *,
    original_info: dict | None = None,
) -> Path:
    output_path = Path(output)
    if output_path.suffix.lower() != ".png":
        raise CompositeError("Output must use the .png extension.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_args: dict = {}
    if original_info and original_info.get("icc_profile"):
        save_args["icc_profile"] = original_info["icc_profile"]
    image.save(output_path, format="PNG", **save_args)
    return output_path


def composite_paths(
    original_path: str | Path,
    edited_path: str | Path,
    output_path: str | Path,
    *,
    mask_path: str | Path | None = None,
    rect: Sequence[int] | None = None,
    polygon: Iterable[Sequence[int]] | None = None,
    mask_mode: str = "edit",
    feather: float = 0.0,
) -> tuple[Path, Image.Image]:
    """Composite PNG paths, save, reload, and validate protected pixels."""
    original, original_info = load_png(original_path, "Original")
    edited, _ = load_png(edited_path, "Edited")
    validate_pair(original, edited)
    edit_alpha = build_edit_mask(
        original.size,
        mask_path=mask_path,
        rect=rect,
        polygon=polygon,
        mask_mode=mask_mode,
        feather=feather,
    )
    result = composite_images(original, edited, edit_alpha)
    saved_path = save_png(result, output_path, original_info=original_info)
    reloaded, _ = load_png(saved_path, "Output")
    if reloaded.size != original.size or reloaded.mode != original.mode:
        raise CompositeError("Saved PNG changed image size or mode.")
    protected = np.asarray(edit_alpha, dtype=np.uint8) == 0
    if not np.array_equal(
        np.asarray(reloaded, dtype=np.uint8)[protected],
        np.asarray(original, dtype=np.uint8)[protected],
    ):
        raise CompositeError("Saved PNG changed pixels outside the effective edit mask.")
    return saved_path, edit_alpha

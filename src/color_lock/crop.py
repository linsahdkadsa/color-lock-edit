"""Crop explicit edit context without guessing semantic edit regions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .composite import CompositeError, load_png, save_png
from .masks import MaskError
from .zones import load_zones


BBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class CropBundle:
    image: Image.Image
    mask: Image.Image
    bbox: BBox


@dataclass(frozen=True)
class CropManifest:
    """Coordinates required to restore a generated crop without guessing."""

    bbox: BBox
    original_size: tuple[int, int]
    crop_size: tuple[int, int]
    padding: int
    original_mode: str
    schema_version: str = "1.0"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bbox": list(self.bbox),
            "original_size": list(self.original_size),
            "crop_size": list(self.crop_size),
            "padding": self.padding,
            "original_mode": self.original_mode,
        }

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "CropManifest":
        try:
            bbox = tuple(int(value) for value in values["bbox"])
            original_size = tuple(int(value) for value in values["original_size"])
            crop_size = tuple(int(value) for value in values["crop_size"])
            padding = int(values["padding"])
            original_mode = str(values["original_mode"])
            schema_version = str(values["schema_version"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CompositeError("Invalid crop manifest fields.") from exc
        if len(bbox) != 4 or len(original_size) != 2 or len(crop_size) != 2:
            raise CompositeError("Invalid crop manifest coordinate lengths.")
        manifest = cls(
            bbox=bbox,  # type: ignore[arg-type]
            original_size=original_size,  # type: ignore[arg-type]
            crop_size=crop_size,  # type: ignore[arg-type]
            padding=padding,
            original_mode=original_mode,
            schema_version=schema_version,
        )
        manifest.validate()
        return manifest

    def validate(self) -> None:
        x0, y0, x1, y1 = self.bbox
        width, height = self.original_size
        if self.schema_version != "1.0":
            raise CompositeError(
                f"Unsupported crop manifest schema {self.schema_version!r}."
            )
        if self.padding < 0:
            raise CompositeError("Crop manifest padding cannot be negative.")
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise CompositeError("Crop manifest bbox lies outside the original image.")
        if self.crop_size != (x1 - x0, y1 - y0):
            raise CompositeError("Crop manifest size does not match its bbox.")
        if self.original_mode not in {"RGB", "RGBA"}:
            raise CompositeError("Crop manifest mode must be RGB or RGBA.")


@dataclass(frozen=True)
class RestoredCrop:
    image: Image.Image
    method: str
    source_size: tuple[int, int]
    crop_size: tuple[int, int]
    bbox: BBox


def _mask_boundary(values: np.ndarray) -> np.ndarray:
    """Return a one-pixel boundary for a boolean mask."""
    selected = values.astype(bool)
    boundary = np.zeros(selected.shape, dtype=bool)
    vertical = selected[1:, :] != selected[:-1, :]
    boundary[1:, :] |= vertical
    boundary[:-1, :] |= vertical
    horizontal = selected[:, 1:] != selected[:, :-1]
    boundary[:, 1:] |= horizontal
    boundary[:, :-1] |= horizontal
    return boundary


def make_crop_guide(
    image: Image.Image,
    object_mask: Image.Image,
    interaction_mask: Image.Image,
) -> Image.Image:
    """Render a non-input visual guide for external image editors.

    Red marks the object replacement zone. Cyan marks the wider interaction
    influence. The guide is evidence/reference only and must never be used as
    the generated image input.
    """
    if object_mask.size != image.size or interaction_mask.size != image.size:
        raise MaskError("Crop guide masks must match the crop image size.")
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    object_values = np.asarray(object_mask.convert("L"), dtype=np.uint8)
    interaction_values = np.asarray(interaction_mask.convert("L"), dtype=np.uint8)
    object_region = object_values > 0
    interaction_region = (interaction_values > 0) & ~object_region

    def tint(selected: np.ndarray, color: tuple[int, int, int], alpha: float) -> None:
        if not selected.any():
            return
        source = rgb[selected].astype(np.float64)
        target = np.asarray(color, dtype=np.float64)
        rgb[selected] = np.rint(source * (1 - alpha) + target * alpha).astype(
            np.uint8
        )

    tint(interaction_region, (0, 220, 255), 0.22)
    tint(object_region, (255, 50, 50), 0.28)
    rgb[_mask_boundary(interaction_values > 0)] = (0, 220, 255)
    rgb[_mask_boundary(object_region)] = (255, 50, 50)
    guide = Image.fromarray(rgb, "RGB")
    draw = ImageDraw.Draw(guide)
    draw.rectangle((6, 6, 176, 48), fill=(15, 15, 15))
    draw.rectangle((12, 13, 26, 27), fill=(255, 50, 50))
    draw.text((32, 11), "OBJECT", fill=(255, 255, 255))
    draw.rectangle((12, 31, 26, 45), fill=(0, 220, 255))
    draw.text((32, 29), "INTERACTION", fill=(255, 255, 255))
    return guide


def _mask_context(mask: Image.Image) -> dict[str, Any]:
    values = np.asarray(mask.convert("L"), dtype=np.uint8)
    active = values > 0
    height, width = active.shape
    if active.any():
        ys, xs = np.nonzero(active)
        bbox: list[int] | None = [
            int(xs.min()),
            int(ys.min()),
            int(xs.max()) + 1,
            int(ys.max()) + 1,
        ]
        normalized_bbox: list[float] | None = [
            bbox[0] / width,
            bbox[1] / height,
            bbox[2] / width,
            bbox[3] / height,
        ]
    else:
        bbox = None
        normalized_bbox = None
    return {
        "bbox": bbox,
        "normalized_bbox": normalized_bbox,
        "active_pixels": int(active.sum()),
        "coverage_pct": float(active.mean() * 100),
        "soft_pixels": int(((values > 0) & (values < 255)).sum()),
    }


def crop_context_evidence(
    *,
    crop_size: tuple[int, int],
    object_mask: Image.Image,
    interaction_mask: Image.Image,
    protect_mask: Image.Image,
) -> dict[str, Any]:
    """Return stable crop-relative zone data for prompt construction."""
    return {
        "schema_version": "1.0",
        "coordinate_system": "crop pixels, origin top-left, bbox x0,y0,x1,y1",
        "crop_size": list(crop_size),
        "object_zone": _mask_context(object_mask),
        "interaction_zone": _mask_context(interaction_mask),
        "protect_zone": _mask_context(protect_mask),
        "guide_legend": {
            "red": "object zone: full semantic replacement is allowed",
            "cyan": "interaction zone: only shadow/reflection/light spill/soft blending",
            "untinted": "preserve as context; final protection is enforced by compositing",
        },
        "prompt_contract": [
            "Keep the complete edited object inside the red object zone.",
            "Limit contact shadow, reflection, light spill, and blending to the cyan interaction zone.",
            "Preserve untinted structures and all unaffected crop borders.",
            "Match local exposure, white balance, saturation, lighting, perspective, and depth.",
            "Return the same crop framing and aspect ratio.",
        ],
    }


def mask_bbox(mask: Image.Image) -> BBox:
    """Return the exclusive bounding box of non-zero mask pixels."""
    values = np.asarray(mask.convert("L"), dtype=np.uint8)
    ys, xs = np.nonzero(values > 0)
    if len(xs) == 0:
        raise MaskError("Cannot crop an empty edit mask.")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def expand_bbox(bbox: BBox, size: tuple[int, int], padding: int) -> BBox:
    if padding < 0:
        raise MaskError("Crop padding must be zero or greater.")
    x0, y0, x1, y1 = bbox
    width, height = size
    return (
        max(0, x0 - padding),
        max(0, y0 - padding),
        min(width, x1 + padding),
        min(height, y1 + padding),
    )


def crop_context(
    image: Image.Image,
    edit_alpha: Image.Image,
    *,
    padding: int = 64,
) -> CropBundle:
    if image.size != edit_alpha.size:
        raise MaskError("Crop mask size does not match image size.")
    bbox = expand_bbox(mask_bbox(edit_alpha), image.size, padding)
    return CropBundle(
        image=image.crop(bbox),
        mask=edit_alpha.crop(bbox),
        bbox=bbox,
    )


def write_crop_manifest(manifest: CropManifest, output: str | Path) -> Path:
    manifest.validate()
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest.to_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def read_crop_manifest(path: str | Path) -> CropManifest:
    try:
        values = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CompositeError(f"Cannot read crop manifest: {path}") from exc
    if not isinstance(values, dict):
        raise CompositeError("Crop manifest root must be a JSON object.")
    return CropManifest.from_dict(values)


def prepare_crop_paths(
    *,
    original_path: str | Path,
    object_mask_path: str | Path,
    output_dir: str | Path,
    interaction_mask_path: str | Path | None = None,
    protect_mask_path: str | Path | None = None,
    padding: int = 64,
) -> dict[str, Path]:
    """Write a provider-independent crop package and coordinate manifest."""
    original, original_info = load_png(original_path, "Original")
    zones = load_zones(
        original.size,
        object_mask_path=object_mask_path,
        interaction_mask_path=interaction_mask_path,
        protect_mask_path=protect_mask_path,
    )
    bundle = crop_context(original, zones.edit_alpha, padding=padding)
    x0, y0, x1, y1 = bundle.bbox
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "crop_input": output / "crop-input.png",
        "crop_edit_mask": output / "crop-edit-mask.png",
        "crop_object_mask": output / "crop-object-mask.png",
        "crop_interaction_mask": output / "crop-interaction-mask.png",
        "crop_protect_mask": output / "crop-protect-mask.png",
        "crop_guide": output / "crop-guide.png",
        "crop_context": output / "crop-context.json",
        "manifest": output / "crop-manifest.json",
    }
    save_png(bundle.image, paths["crop_input"], original_info=original_info)
    bundle.mask.save(paths["crop_edit_mask"], format="PNG")
    object_crop = zones.object_alpha.crop((x0, y0, x1, y1))
    interaction_crop = zones.interaction_alpha.crop((x0, y0, x1, y1))
    protect_crop = zones.protect_mask.crop((x0, y0, x1, y1))
    object_crop.save(paths["crop_object_mask"], format="PNG")
    interaction_crop.save(paths["crop_interaction_mask"], format="PNG")
    protect_crop.save(paths["crop_protect_mask"], format="PNG")
    make_crop_guide(bundle.image, object_crop, interaction_crop).save(
        paths["crop_guide"],
        format="PNG",
    )
    paths["crop_context"].write_text(
        json.dumps(
            crop_context_evidence(
                crop_size=bundle.image.size,
                object_mask=object_crop,
                interaction_mask=interaction_crop,
                protect_mask=protect_crop,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = CropManifest(
        bbox=bundle.bbox,
        original_size=original.size,
        crop_size=bundle.image.size,
        padding=padding,
        original_mode=original.mode,
    )
    write_crop_manifest(manifest, paths["manifest"])
    return paths


def restore_generated_crop(
    original: Image.Image,
    generated: Image.Image,
    manifest: CropManifest,
    *,
    allow_crop_resize: bool = False,
    aspect_ratio_tolerance: float = 0.01,
) -> RestoredCrop:
    """Restore a generated crop to original coordinates with explicit resize policy."""
    manifest.validate()
    if original.size != manifest.original_size:
        raise CompositeError(
            "Original image size does not match the crop manifest."
        )
    if original.mode != manifest.original_mode:
        raise CompositeError(
            "Original image mode does not match the crop manifest."
        )
    if generated.mode != original.mode:
        raise CompositeError(
            f"Generated crop mode {generated.mode!r} does not match "
            f"original mode {original.mode!r}."
        )
    source_size = generated.size
    method = "exact_crop"
    restored_crop = generated
    if generated.size != manifest.crop_size:
        if not allow_crop_resize:
            raise CompositeError(
                f"Generated crop size {generated.size!r} does not match "
                f"manifest crop size {manifest.crop_size!r}. "
                "Explicitly allow crop resize to continue."
            )
        source_ratio = generated.width / generated.height
        target_ratio = manifest.crop_size[0] / manifest.crop_size[1]
        relative_error = abs(source_ratio - target_ratio) / target_ratio
        if relative_error > aspect_ratio_tolerance:
            raise CompositeError(
                "Generated crop aspect ratio does not match the manifest "
                f"within tolerance ({relative_error:.6f} > "
                f"{aspect_ratio_tolerance:.6f})."
            )
        restored_crop = generated.resize(
            manifest.crop_size,
            Image.Resampling.LANCZOS,
        )
        method = "explicit_crop_resize"
    restored = original.copy()
    restored.paste(restored_crop, manifest.bbox[:2])
    return RestoredCrop(
        image=restored,
        method=method,
        source_size=source_size,
        crop_size=manifest.crop_size,
        bbox=manifest.bbox,
    )


def restore_crop_paths(
    *,
    original_path: str | Path,
    generated_path: str | Path,
    manifest_path: str | Path,
    output_path: str | Path,
    allow_crop_resize: bool = False,
    aspect_ratio_tolerance: float = 0.01,
) -> tuple[Path, dict[str, Any]]:
    original, original_info = load_png(original_path, "Original")
    generated, _ = load_png(generated_path, "Generated crop")
    manifest = read_crop_manifest(manifest_path)
    restored = restore_generated_crop(
        original,
        generated,
        manifest,
        allow_crop_resize=allow_crop_resize,
        aspect_ratio_tolerance=aspect_ratio_tolerance,
    )
    output = save_png(restored.image, output_path, original_info=original_info)
    reloaded, _ = load_png(output, "Restored crop output")
    if reloaded.size != original.size or reloaded.mode != original.mode:
        raise CompositeError("Restored crop failed saved-PNG validation.")
    evidence = {
        "schema_version": "1.0",
        "method": restored.method,
        "source_size": list(restored.source_size),
        "crop_size": list(restored.crop_size),
        "original_size": list(original.size),
        "bbox": list(restored.bbox),
        "aspect_ratio_tolerance": aspect_ratio_tolerance,
        "output": str(output),
    }
    evidence_path = Path(output_path).with_suffix(".restore.json")
    evidence_path.write_text(
        json.dumps(evidence, indent=2) + "\n",
        encoding="utf-8",
    )
    return output, evidence

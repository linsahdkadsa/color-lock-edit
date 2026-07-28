from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from color_lock.cli import main
from color_lock.composite import CompositeError
from color_lock.crop import (
    CropManifest,
    crop_context,
    make_crop_guide,
    prepare_crop_paths,
    restore_generated_crop,
)
from color_lock.masks import rectangle_mask


def test_crop_context_uses_explicit_mask_and_clamped_padding():
    image = Image.new("RGB", (30, 20), (10, 20, 30))
    bundle = crop_context(
        image,
        rectangle_mask(image.size, (2, 3, 10, 12)),
        padding=5,
    )
    assert bundle.bbox == (0, 0, 15, 17)
    assert bundle.image.size == (15, 17)
    assert bundle.mask.size == bundle.image.size


def test_crop_manifest_restores_exact_crop():
    original = Image.new("RGB", (30, 20), (10, 20, 30))
    generated = Image.new("RGB", (12, 10), (200, 100, 50))
    manifest = CropManifest(
        bbox=(5, 4, 17, 14),
        original_size=original.size,
        crop_size=generated.size,
        padding=4,
        original_mode="RGB",
    )
    restored = restore_generated_crop(original, generated, manifest)
    values = np.asarray(restored.image)
    assert restored.method == "exact_crop"
    assert np.all(values[4:14, 5:17] == (200, 100, 50))
    assert np.all(values[:4] == (10, 20, 30))


def test_crop_resize_is_explicit_and_preserves_aspect_ratio():
    original = Image.new("RGB", (40, 30), (10, 20, 30))
    generated = Image.new("RGB", (20, 10), (200, 100, 50))
    manifest = CropManifest(
        bbox=(5, 5, 35, 20),
        original_size=original.size,
        crop_size=(30, 15),
        padding=5,
        original_mode="RGB",
    )
    with pytest.raises(CompositeError, match="Explicitly allow"):
        restore_generated_crop(original, generated, manifest)
    restored = restore_generated_crop(
        original,
        generated,
        manifest,
        allow_crop_resize=True,
    )
    assert restored.method == "explicit_crop_resize"
    bad_ratio = Image.new("RGB", (20, 20), (200, 100, 50))
    with pytest.raises(CompositeError, match="aspect ratio"):
        restore_generated_crop(
            original,
            bad_ratio,
            manifest,
            allow_crop_resize=True,
        )


def test_crop_guide_marks_zones_without_changing_input():
    image = Image.new("RGBA", (24, 18), (40, 80, 120, 200))
    object_mask = Image.new("L", image.size, 0)
    interaction_mask = Image.new("L", image.size, 0)
    object_values = np.asarray(object_mask).copy()
    interaction_values = np.asarray(interaction_mask).copy()
    object_values[7:12, 10:16] = 255
    interaction_values[5:14, 8:19] = 160
    guide = make_crop_guide(
        image,
        Image.fromarray(object_values, "L"),
        Image.fromarray(interaction_values, "L"),
    )
    assert guide.mode == "RGB"
    assert guide.size == image.size
    assert image.getpixel((12, 9)) == (40, 80, 120, 200)
    assert guide.getpixel((12, 9)) != image.convert("RGB").getpixel((12, 9))


def _write_assets(tmp_path: Path) -> dict[str, Path]:
    original = tmp_path / "original.png"
    object_mask = tmp_path / "object.png"
    interaction = tmp_path / "interaction.png"
    protect = tmp_path / "protect.png"
    Image.new("RGB", (50, 40), (40, 80, 120)).save(original)
    obj = np.zeros((40, 50), dtype=np.uint8)
    obj[15:25, 20:30] = 255
    inter = np.zeros((40, 50), dtype=np.uint8)
    inter[10:30, 15:35] = 180
    combined = np.maximum(obj, inter)
    Image.fromarray(obj, "L").save(object_mask)
    Image.fromarray(inter, "L").save(interaction)
    Image.fromarray((combined == 0).astype(np.uint8) * 255, "L").save(protect)
    return {
        "original": original,
        "object": object_mask,
        "interaction": interaction,
        "protect": protect,
    }


def test_crop_prepare_and_restore_cli_end_to_end(tmp_path: Path):
    assets = _write_assets(tmp_path)
    package = tmp_path / "package"
    prepare_code = main(
        [
            "crop-prepare",
            "--original",
            str(assets["original"]),
            "--object-mask",
            str(assets["object"]),
            "--interaction-mask",
            str(assets["interaction"]),
            "--protect-mask",
            str(assets["protect"]),
            "--padding",
            "5",
            "--output-dir",
            str(package),
        ]
    )
    assert prepare_code == 0
    paths = prepare_crop_paths(
        original_path=assets["original"],
        object_mask_path=assets["object"],
        interaction_mask_path=assets["interaction"],
        protect_mask_path=assets["protect"],
        output_dir=tmp_path / "package-direct",
        padding=5,
    )
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["bbox"] == [10, 5, 40, 35]
    assert Image.open(paths["crop_input"]).size == (30, 30)
    assert Image.open(paths["crop_guide"]).size == (30, 30)
    assert Image.open(paths["crop_protect_mask"]).mode == "L"
    context = json.loads(paths["crop_context"].read_text(encoding="utf-8"))
    assert set(context) == {
        "schema_version",
        "coordinate_system",
        "crop_size",
        "object_zone",
        "interaction_zone",
        "protect_zone",
        "guide_legend",
        "prompt_contract",
    }
    assert context["crop_size"] == [30, 30]
    assert context["object_zone"]["bbox"] == [10, 10, 20, 20]
    assert context["object_zone"]["normalized_bbox"] == pytest.approx(
        [1 / 3, 1 / 3, 2 / 3, 2 / 3]
    )

    generated = tmp_path / "generated.png"
    Image.new("RGB", (60, 60), (180, 100, 40)).save(generated)
    restored = tmp_path / "restored.png"
    restore_code = main(
        [
            "crop-restore",
            "--original",
            str(assets["original"]),
            "--generated",
            str(generated),
            "--manifest",
            str(package / "crop-manifest.json"),
            "--allow-crop-resize",
            "--output",
            str(restored),
        ]
    )
    assert restore_code == 0
    assert restored.exists()
    evidence = json.loads(
        restored.with_suffix(".restore.json").read_text(encoding="utf-8")
    )
    assert evidence["method"] == "explicit_crop_resize"
    assert evidence["bbox"] == [10, 5, 40, 35]

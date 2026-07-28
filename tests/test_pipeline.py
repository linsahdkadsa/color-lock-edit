from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from color_lock.cli import main
from color_lock.pipeline import run_pipeline


def _assets(tmp_path: Path, *, mode: str = "RGB") -> dict[str, Path]:
    size = (48, 40)
    channels = 4 if mode == "RGBA" else 3
    original_values = np.zeros((40, 48, channels), dtype=np.uint8)
    original_values[..., :3] = (60, 90, 130)
    original_values[:, :, :3] += np.arange(40, dtype=np.uint8)[:, None, None]
    if mode == "RGBA":
        original_values[..., 3] = 180
    edited_values = original_values.copy()
    edited_values[..., :3] = np.clip(
        edited_values[..., :3].astype(np.int16) + (10, -6, 8),
        0,
        255,
    )
    edited_values[14:30, 17:33, :3] = (210, 120, 35)
    if mode == "RGBA":
        edited_values[14:30, 17:33, 3] = 230

    object_mask = np.zeros((40, 48), dtype=np.uint8)
    object_mask[14:30, 17:33] = 255
    interaction = np.zeros((40, 48), dtype=np.uint8)
    interaction[11:33, 14:36] = 160
    interaction[14:30, 17:33] = 255
    combined = np.maximum(object_mask, interaction)
    protect = (combined == 0).astype(np.uint8) * 255

    paths = {
        "original": tmp_path / "original.png",
        "edited": tmp_path / "edited.png",
        "object": tmp_path / "object.png",
        "interaction": tmp_path / "interaction.png",
        "protect": tmp_path / "protect.png",
    }
    Image.fromarray(original_values, mode).save(paths["original"])
    Image.fromarray(edited_values, mode).save(paths["edited"])
    Image.fromarray(object_mask, "L").save(paths["object"])
    Image.fromarray(interaction, "L").save(paths["interaction"])
    Image.fromarray(protect, "L").save(paths["protect"])
    return paths


def test_pipeline_writes_heatmap_and_preserves_protected_rgba(tmp_path: Path):
    paths = _assets(tmp_path, mode="RGBA")
    output = tmp_path / "result.png"
    _, metrics = run_pipeline(
        original_path=paths["original"],
        edited_path=paths["edited"],
        object_mask_path=paths["object"],
        interaction_mask_path=paths["interaction"],
        protect_mask_path=paths["protect"],
        output_path=output,
        json_path=tmp_path / "metrics.json",
        report_path=tmp_path / "REPORT.md",
        heatmap_path=tmp_path / "heatmap.png",
        color_match_mode="lab",
    )
    assert metrics["pipeline_schema_version"] == "2.0"
    assert metrics["strict_zero_difference"]["passed"] is True
    assert metrics["protected_histogram_l1"] == 0.0
    assert metrics["seam_metrics"]["pixels"] > 0
    assert (tmp_path / "heatmap.png").exists()
    with Image.open(output) as saved, Image.open(paths["original"]) as original:
        protected = np.asarray(Image.open(paths["protect"])) > 0
        assert np.array_equal(np.asarray(saved)[protected], np.asarray(original)[protected])


def test_disabled_match_produces_valid_ab_control(tmp_path: Path):
    paths = _assets(tmp_path)
    common = {
        "original_path": paths["original"],
        "edited_path": paths["edited"],
        "object_mask_path": paths["object"],
        "interaction_mask_path": paths["interaction"],
        "protect_mask_path": paths["protect"],
    }
    no_match, no_metrics = run_pipeline(
        **common,
        output_path=tmp_path / "none.png",
        json_path=tmp_path / "none.json",
        report_path=tmp_path / "none.md",
        heatmap_path=tmp_path / "none-heat.png",
        color_match_mode="none",
    )
    matched, matched_metrics = run_pipeline(
        **common,
        output_path=tmp_path / "matched.png",
        json_path=tmp_path / "matched.json",
        report_path=tmp_path / "matched.md",
        heatmap_path=tmp_path / "matched-heat.png",
        color_match_mode="rgb",
        color_match_scope="all",
        max_color_shift=12,
    )
    assert not np.array_equal(np.asarray(Image.open(no_match)), np.asarray(Image.open(matched)))
    assert no_metrics["strict_zero_difference"]["passed"]
    assert matched_metrics["strict_zero_difference"]["passed"]


def test_benchmark_cli_end_to_end(tmp_path: Path):
    paths = _assets(tmp_path)
    output = tmp_path / "benchmark"
    code = main(
        [
            "benchmark",
            "--original",
            str(paths["original"]),
            "--edited",
            str(paths["edited"]),
            "--object-mask",
            str(paths["object"]),
            "--interaction-mask",
            str(paths["interaction"]),
            "--protect-mask",
            str(paths["protect"]),
            "--color-match",
            "lab",
            "--output-dir",
            str(output),
        ]
    )
    assert code == 0
    expected = {
        "original.png",
        "raw-ai-edit.png",
        "registered-ai-edit.png",
        "direct-ai-metrics.json",
        "crop-stitch-result.png",
        "color-locked-result.png",
        "difference-heatmap.png",
        "metrics.json",
        "REPORT.md",
        "COMPARISON.md",
    }
    assert expected.issubset({path.name for path in output.iterdir()})
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["strict_zero_difference"]["passed"] is True
    direct = json.loads((output / "direct-ai-metrics.json").read_text(encoding="utf-8"))
    assert direct["strict_zero_difference"]["passed"] is False

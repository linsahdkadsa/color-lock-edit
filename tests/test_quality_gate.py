from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageFilter

from color_lock.cli import main
from color_lock.pipeline import run_pipeline
from color_lock.quality_gate import (
    QualityGateConfig,
    boundary_metrics,
    choose_candidate,
    evaluate_quality,
    write_boundary_overlay,
    write_quality_artifacts,
)
from color_lock.registration import RegistrationResult
from color_lock.zones import build_zones


def _metric_stub(
    *,
    seam_mean: float = 2.0,
    seam_p95: float = 6.0,
    changed: int = 0,
    rgb_difference: float = 0.0,
    delta_e: float = 0.0,
) -> dict:
    return {
        "protected_metrics": {
            "changed_pixels": changed,
            "changed_pixels_pct": float(changed),
            "mean_abs_rgb_channel_difference": rgb_difference,
            "mean_color_delta_e76": delta_e,
        },
        "strict_zero_difference": {"passed": changed == 0 and delta_e == 0.0},
        "seam_metrics": {
            "mean_delta_e76": seam_mean,
            "p95_delta_e76": seam_p95,
        },
    }


def _boundary_stub(*, p95: float = 2.0, run_ratio: float = 0.02) -> dict:
    return {
        "worst_change_jump_p95_lstar": p95,
        "longest_straight_anomaly_run_ratio": run_ratio,
    }


def _registration(score: float = 0.9) -> RegistrationResult:
    return RegistrationResult(
        image=Image.new("RGB", (8, 8)),
        method="identity",
        source_size=(8, 8),
        target_size=(8, 8),
        score=score,
        passed=score >= 0.7,
    )


@pytest.mark.parametrize(
    ("score", "metrics", "boundary", "expected"),
    [
        (0.9, _metric_stub(), _boundary_stub(), "PASS"),
        (0.9, _metric_stub(seam_p95=40), _boundary_stub(), "REVIEW"),
        (0.4, _metric_stub(), _boundary_stub(), "FAIL"),
    ],
)
def test_quality_gate_has_pass_review_and_fail(
    score: float,
    metrics: dict,
    boundary: dict,
    expected: str,
):
    quality = evaluate_quality(
        registration=_registration(score),
        selected_metrics=metrics,
        selected_boundary=boundary,
        selected_candidate="no_match",
        rejection_reasons=[],
        candidate_metrics={},
        config=QualityGateConfig(),
    )
    assert quality["quality_status"] == expected


def test_single_protected_pixel_pollution_is_hard_failure():
    quality = evaluate_quality(
        registration=_registration(),
        selected_metrics=_metric_stub(changed=1, rgb_difference=1 / 3),
        selected_boundary=_boundary_stub(),
        selected_candidate="no_match",
        rejection_reasons=[],
        candidate_metrics={},
        config=QualityGateConfig(),
    )
    assert quality["quality_status"] == "FAIL"
    assert "protected_pixels_changed" in quality["hard_failures"]


def test_candidate_selection_accepts_improvement_and_rejects_regression():
    no_match = _metric_stub(seam_mean=4, seam_p95=10)
    improved = _metric_stub(seam_mean=3, seam_p95=8)
    selected, reasons = choose_candidate(
        no_match,
        improved,
        _boundary_stub(p95=5),
        _boundary_stub(p95=4.9),
        color_match_requested=True,
        config=QualityGateConfig(),
    )
    assert selected == "color_matched"
    assert reasons == []

    selected, reasons = choose_candidate(
        no_match,
        improved,
        _boundary_stub(p95=5),
        _boundary_stub(p95=7),
        color_match_requested=True,
        config=QualityGateConfig(),
    )
    assert selected == "no_match"
    assert reasons == ["boundary_change_jump_p95_worsened"]


def test_hard_rectangular_patch_has_long_straight_boundary_anomaly(tmp_path: Path):
    original_values = np.full((64, 64, 3), 100, dtype=np.uint8)
    result_values = original_values.copy()
    result_values[16:48, 16:48] = 145
    mask_values = np.zeros((64, 64), dtype=np.uint8)
    mask_values[16:48, 16:48] = 255
    original = Image.fromarray(original_values, "RGB")
    result = Image.fromarray(result_values, "RGB")
    zones = build_zones(Image.fromarray(mask_values, "L"))
    metrics, anomaly = boundary_metrics(original, result, zones)
    assert metrics["longest_straight_anomaly_run_ratio"] >= 0.45
    assert metrics["per_zone"]["object"]["change_jump_p95_lstar"] > 10
    overlay = write_boundary_overlay(
        result,
        zones,
        anomaly,
        tmp_path / "overlay.png",
    )
    assert overlay.exists()


def test_soft_transition_has_lower_boundary_jump_than_hard_patch():
    original_values = np.full((64, 64, 3), 100, dtype=np.uint8)
    original = Image.fromarray(original_values, "RGB")
    hard_values = original_values.copy()
    hard_values[16:48, 16:48] = 145
    hard = Image.fromarray(hard_values, "RGB")
    mask_values = np.zeros((64, 64), dtype=np.uint8)
    mask_values[16:48, 16:48] = 255
    object_mask = Image.fromarray(mask_values, "L")
    soft_alpha = object_mask.filter(ImageFilter.GaussianBlur(6))
    soft_values = np.asarray(soft_alpha, dtype=np.float64)[..., None] / 255
    soft_result = np.rint(
        original_values * (1 - soft_values) + hard_values * soft_values
    ).astype(np.uint8)
    zones = build_zones(object_mask, soft_alpha)
    hard_metrics, _ = boundary_metrics(original, hard, zones)
    soft_metrics, _ = boundary_metrics(
        original,
        Image.fromarray(soft_result, "RGB"),
        zones,
    )
    assert (
        soft_metrics["per_zone"]["object"]["change_jump_p95_lstar"]
        < hard_metrics["per_zone"]["object"]["change_jump_p95_lstar"]
    )


def _assets(tmp_path: Path, mode: str) -> dict[str, Path]:
    width, height = 72, 60
    channels = 4 if mode == "RGBA" else 3
    yy, xx = np.mgrid[:height, :width]
    original_values = np.zeros((height, width, channels), dtype=np.uint8)
    original_values[..., 0] = 40 + xx
    original_values[..., 1] = 70 + yy
    original_values[..., 2] = 110 + (xx // 2)
    if mode == "RGBA":
        original_values[..., 3] = 220
    edited_values = original_values.copy()
    edited_values[22:39, 27:46, :3] = (180, 115, 55)

    obj = np.zeros((height, width), dtype=np.uint8)
    obj[22:39, 27:46] = 255
    interaction = np.zeros((height, width), dtype=np.uint8)
    interaction[17:44, 22:51] = 255
    protect = (np.maximum(obj, interaction) == 0).astype(np.uint8) * 255
    paths = {
        "original": tmp_path / f"original-{mode}.png",
        "edited": tmp_path / f"edited-{mode}.png",
        "object": tmp_path / f"object-{mode}.png",
        "interaction": tmp_path / f"interaction-{mode}.png",
        "protect": tmp_path / f"protect-{mode}.png",
    }
    Image.fromarray(original_values, mode).save(paths["original"])
    Image.fromarray(edited_values, mode).save(paths["edited"])
    Image.fromarray(obj, "L").save(paths["object"])
    Image.fromarray(interaction, "L").save(paths["interaction"])
    Image.fromarray(protect, "L").save(paths["protect"])
    return paths


@pytest.mark.parametrize("mode", ["RGB", "RGBA"])
def test_quality_pipeline_round_trip_preserves_protected_png(
    tmp_path: Path,
    mode: str,
):
    paths = _assets(tmp_path, mode)
    output = tmp_path / f"result-{mode}.png"
    _, metrics = run_pipeline(
        original_path=paths["original"],
        edited_path=paths["edited"],
        object_mask_path=paths["object"],
        interaction_mask_path=paths["interaction"],
        protect_mask_path=paths["protect"],
        output_path=output,
        json_path=tmp_path / f"metrics-{mode}.json",
        report_path=tmp_path / f"REPORT-{mode}.md",
        heatmap_path=tmp_path / f"heatmap-{mode}.png",
        color_match_mode="lab",
        quality_gate_enabled=True,
        quality_config=QualityGateConfig(
            maximum_seam_p95_delta_e76=100,
            maximum_straight_boundary_run_ratio=1.0,
        ),
        quality_json_path=tmp_path / f"quality-{mode}.json",
        quality_report_path=tmp_path / f"QUALITY-{mode}.md",
        boundary_overlay_path=tmp_path / f"overlay-{mode}.png",
    )
    assert metrics["strict_zero_difference"]["passed"] is True
    assert metrics["quality_gate"]["quality_status"] == "PASS"
    with Image.open(output) as result, Image.open(paths["original"]) as original:
        protected = np.asarray(Image.open(paths["protect"])) > 0
        assert np.array_equal(np.asarray(result)[protected], np.asarray(original)[protected])


def test_quality_benchmark_cli_end_to_end_and_stable_json(tmp_path: Path):
    paths = _assets(tmp_path, "RGB")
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
            "--quality-gate",
            "--quality-max-seam-p95",
            "100",
            "--quality-max-straight-run-ratio",
            "1",
            "--output-dir",
            str(output),
        ]
    )
    assert code == 0
    expected = {
        "result.png",
        "quality.json",
        "QUALITY_REPORT.md",
        "boundary-overlay.png",
    }
    assert expected.issubset(path.name for path in output.iterdir())
    quality = json.loads((output / "quality.json").read_text(encoding="utf-8"))
    assert set(quality) == {
        "quality_schema_version",
        "quality_status",
        "quality_reasons",
        "hard_failures",
        "review_reasons",
        "selected_candidate",
        "rejection_reasons",
        "thresholds",
        "registration",
        "selected_metrics",
        "candidate_comparison",
        "limitations",
        "artifacts",
    }
    assert quality["quality_status"] == "PASS"


def test_quality_cli_returns_nonzero_for_review_and_fail(tmp_path: Path):
    paths = _assets(tmp_path, "RGB")
    review_output = tmp_path / "review"
    review_code = main(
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
            "--quality-gate",
            "--quality-max-seam-p95",
            "100",
            "--quality-max-straight-run-ratio",
            "0",
            "--output-dir",
            str(review_output),
        ]
    )
    assert review_code == 3
    assert json.loads(
        (review_output / "quality.json").read_text(encoding="utf-8")
    )["quality_status"] == "REVIEW"

    fail_output = tmp_path / "fail"
    shifted_path = tmp_path / "shifted.png"
    shifted_values = np.roll(
        np.asarray(Image.open(paths["edited"])),
        3,
        axis=1,
    )
    Image.fromarray(shifted_values, "RGB").save(shifted_path)
    fail_code = main(
        [
            "benchmark",
            "--original",
            str(paths["original"]),
            "--edited",
            str(shifted_path),
            "--object-mask",
            str(paths["object"]),
            "--interaction-mask",
            str(paths["interaction"]),
            "--protect-mask",
            str(paths["protect"]),
            "--quality-gate",
            "--min-registration-score",
            "1",
            "--quality-max-seam-p95",
            "100",
            "--quality-max-straight-run-ratio",
            "1",
            "--output-dir",
            str(fail_output),
        ]
    )
    assert fail_code == 2
    assert json.loads(
        (fail_output / "quality.json").read_text(encoding="utf-8")
    )["quality_status"] == "FAIL"


def test_quality_json_and_markdown_are_written(tmp_path: Path):
    quality = evaluate_quality(
        registration=_registration(),
        selected_metrics=_metric_stub(),
        selected_boundary=_boundary_stub(),
        selected_candidate="color_matched",
        rejection_reasons=[],
        candidate_metrics={},
        config=QualityGateConfig(),
    )
    json_path, report_path = write_quality_artifacts(
        quality,
        json_path=tmp_path / "quality.json",
        report_path=tmp_path / "QUALITY_REPORT.md",
    )
    assert json_path.exists() and report_path.exists()
    assert "Quality status: PASS" in report_path.read_text(encoding="utf-8")

"""Fail-closed quality decisions for saved Color Lock pipeline outputs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .registration import RegistrationResult
from .report import write_json
from .zones import EditZones


QUALITY_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class QualityGateConfig:
    """Conservative, image-independent quality thresholds."""

    minimum_registration_score: float = 0.70
    maximum_seam_p95_delta_e76: float = 30.0
    maximum_straight_boundary_run_ratio: float = 0.10
    boundary_change_threshold_lstar: float = 1.0
    candidate_boundary_absolute_tolerance: float = 0.05
    candidate_boundary_relative_tolerance: float = 0.01

    def __post_init__(self) -> None:
        if not -1.0 <= self.minimum_registration_score <= 1.0:
            raise ValueError("Quality registration score must be between -1 and 1.")
        if self.maximum_seam_p95_delta_e76 < 0:
            raise ValueError("Quality seam P95 threshold cannot be negative.")
        if not 0 <= self.maximum_straight_boundary_run_ratio <= 1:
            raise ValueError("Quality straight-run ratio must be between 0 and 1.")
        if self.boundary_change_threshold_lstar < 0:
            raise ValueError("Boundary L* change threshold cannot be negative.")
        if self.candidate_boundary_absolute_tolerance < 0:
            raise ValueError("Boundary absolute tolerance cannot be negative.")
        if self.candidate_boundary_relative_tolerance < 0:
            raise ValueError("Boundary relative tolerance cannot be negative.")


def _lstar(rgb_u8: np.ndarray) -> np.ndarray:
    rgb = rgb_u8.astype(np.float64) / 255.0
    linear = np.where(
        rgb <= 0.04045,
        rgb / 12.92,
        ((rgb + 0.055) / 1.055) ** 2.4,
    )
    y = (
        0.2126729 * linear[..., 0]
        + 0.7151522 * linear[..., 1]
        + 0.0721750 * linear[..., 2]
    )
    epsilon = 216 / 24389
    kappa = 24389 / 27
    f = np.where(y > epsilon, np.cbrt(y), (kappa * y + 16) / 116)
    return 116 * f - 16


def _longest_true_run(values: np.ndarray) -> int:
    padded = np.pad(values.astype(np.int8), (1, 1))
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    return int((ends - starts).max()) if starts.size else 0


def _zone_boundary_metrics(
    original_l: np.ndarray,
    result_l: np.ndarray,
    selected: np.ndarray,
    *,
    change_threshold: float,
) -> tuple[dict[str, Any], np.ndarray]:
    height, width = selected.shape
    change_l = result_l - original_l
    values: list[np.ndarray] = []
    excess_values: list[np.ndarray] = []
    anomaly_map = np.zeros((height, width), dtype=np.float64)
    longest_run = 0

    vertical_crossing = selected[1:, :] != selected[:-1, :]
    vertical_change = np.abs(change_l[1:, :] - change_l[:-1, :])
    vertical_original = np.abs(original_l[1:, :] - original_l[:-1, :])
    vertical_result = np.abs(result_l[1:, :] - result_l[:-1, :])
    values.append(vertical_change[vertical_crossing])
    excess_values.append(
        np.maximum(vertical_result - vertical_original, 0)[vertical_crossing]
    )
    marked_vertical = vertical_crossing & (vertical_change > change_threshold)
    for row in marked_vertical:
        longest_run = max(longest_run, _longest_true_run(row))
    vertical_anomalies = np.where(vertical_crossing, vertical_change, 0)
    anomaly_map[1:, :] = np.maximum(anomaly_map[1:, :], vertical_anomalies)
    anomaly_map[:-1, :] = np.maximum(anomaly_map[:-1, :], vertical_anomalies)

    horizontal_crossing = selected[:, 1:] != selected[:, :-1]
    horizontal_change = np.abs(change_l[:, 1:] - change_l[:, :-1])
    horizontal_original = np.abs(original_l[:, 1:] - original_l[:, :-1])
    horizontal_result = np.abs(result_l[:, 1:] - result_l[:, :-1])
    values.append(horizontal_change[horizontal_crossing])
    excess_values.append(
        np.maximum(horizontal_result - horizontal_original, 0)[horizontal_crossing]
    )
    marked_horizontal = horizontal_crossing & (horizontal_change > change_threshold)
    for column in marked_horizontal.T:
        longest_run = max(longest_run, _longest_true_run(column))
    horizontal_anomalies = np.where(horizontal_crossing, horizontal_change, 0)
    anomaly_map[:, 1:] = np.maximum(anomaly_map[:, 1:], horizontal_anomalies)
    anomaly_map[:, :-1] = np.maximum(anomaly_map[:, :-1], horizontal_anomalies)

    change = np.concatenate(values)
    excess = np.concatenate(excess_values)
    if change.size == 0:
        return {
            "boundary_pairs": 0,
            "change_jump_mean_lstar": 0.0,
            "change_jump_p95_lstar": 0.0,
            "change_jump_max_lstar": 0.0,
            "excess_gradient_mean_lstar": 0.0,
            "excess_gradient_p95_lstar": 0.0,
            "excess_gradient_max_lstar": 0.0,
            "longest_straight_anomaly_run_pixels": 0,
            "longest_straight_anomaly_run_ratio": 0.0,
            "maximum_anomaly": None,
        }, anomaly_map

    y, x = np.unravel_index(int(np.argmax(anomaly_map)), anomaly_map.shape)
    return {
        "boundary_pairs": int(change.size),
        "change_jump_mean_lstar": float(change.mean()),
        "change_jump_p95_lstar": float(np.percentile(change, 95)),
        "change_jump_max_lstar": float(change.max()),
        "excess_gradient_mean_lstar": float(excess.mean()),
        "excess_gradient_p95_lstar": float(np.percentile(excess, 95)),
        "excess_gradient_max_lstar": float(excess.max()),
        "longest_straight_anomaly_run_pixels": int(longest_run),
        "longest_straight_anomaly_run_ratio": float(
            longest_run / max(1, min(width, height))
        ),
        "maximum_anomaly": {
            "x": int(x),
            "y": int(y),
            "change_jump_lstar": float(anomaly_map[y, x]),
        },
    }, anomaly_map


def boundary_metrics(
    original: Image.Image,
    result: Image.Image,
    zones: EditZones,
    *,
    change_threshold_lstar: float = 1.0,
) -> tuple[dict[str, Any], np.ndarray]:
    """Measure discontinuities across object, interaction, and edit boundaries."""
    original_rgb = np.asarray(original.convert("RGB"), dtype=np.uint8)
    result_rgb = np.asarray(result.convert("RGB"), dtype=np.uint8)
    if original_rgb.shape != result_rgb.shape:
        raise ValueError("Boundary metrics require equal image sizes.")
    original_l = _lstar(original_rgb)
    result_l = _lstar(result_rgb)
    masks = {
        "object": np.asarray(zones.object_alpha.convert("L"), dtype=np.uint8) > 0,
        "interaction": (
            np.asarray(zones.interaction_alpha.convert("L"), dtype=np.uint8) > 0
        ),
        "edit": np.asarray(zones.edit_alpha.convert("L"), dtype=np.uint8) > 0,
    }
    per_zone: dict[str, Any] = {}
    combined_anomaly = np.zeros(original_l.shape, dtype=np.float64)
    for name, selected in masks.items():
        values, anomaly = _zone_boundary_metrics(
            original_l,
            result_l,
            selected,
            change_threshold=change_threshold_lstar,
        )
        per_zone[name] = values
        combined_anomaly = np.maximum(combined_anomaly, anomaly)
    worst_p95 = max(
        values["change_jump_p95_lstar"] for values in per_zone.values()
    )
    worst_excess_p95 = max(
        values["excess_gradient_p95_lstar"] for values in per_zone.values()
    )
    longest_ratio = max(
        values["longest_straight_anomaly_run_ratio"]
        for values in per_zone.values()
    )
    return {
        "change_threshold_lstar": float(change_threshold_lstar),
        "per_zone": per_zone,
        "worst_change_jump_p95_lstar": float(worst_p95),
        "worst_excess_gradient_p95_lstar": float(worst_excess_p95),
        "longest_straight_anomaly_run_ratio": float(longest_ratio),
    }, combined_anomaly


def write_boundary_overlay(
    result: Image.Image,
    zones: EditZones,
    anomaly_map: np.ndarray,
    output: str | Path,
    *,
    change_threshold_lstar: float = 1.0,
) -> Path:
    """Render mask boundaries and high-change boundary locations."""
    rgb = np.asarray(result.convert("RGB"), dtype=np.uint8).copy()
    edit = np.asarray(zones.edit_alpha.convert("L"), dtype=np.uint8) > 0
    object_region = np.asarray(zones.object_alpha.convert("L"), dtype=np.uint8) > 0

    def boundary(selected: np.ndarray) -> np.ndarray:
        edge = np.zeros(selected.shape, dtype=bool)
        crossed = selected[1:, :] != selected[:-1, :]
        edge[1:, :] |= crossed
        edge[:-1, :] |= crossed
        crossed = selected[:, 1:] != selected[:, :-1]
        edge[:, 1:] |= crossed
        edge[:, :-1] |= crossed
        return edge

    edit_boundary = boundary(edit)
    object_boundary = boundary(object_region)
    rgb[edit_boundary] = (0, 220, 255)
    rgb[object_boundary] = (255, 220, 0)
    rgb[anomaly_map > change_threshold_lstar] = (255, 30, 30)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, "RGB").save(path, format="PNG")
    return path


def choose_candidate(
    no_match_metrics: dict[str, Any],
    matched_metrics: dict[str, Any],
    no_match_boundary: dict[str, Any],
    matched_boundary: dict[str, Any],
    *,
    color_match_requested: bool,
    config: QualityGateConfig,
) -> tuple[str, list[str]]:
    """Select color matching only when all registered diagnostics do not worsen."""
    if not color_match_requested:
        return "no_match", ["color_match_disabled"]
    rejection_reasons: list[str] = []
    no_seam = no_match_metrics["seam_metrics"]
    matched_seam = matched_metrics["seam_metrics"]
    if matched_seam["mean_delta_e76"] > no_seam["mean_delta_e76"]:
        rejection_reasons.append("seam_mean_delta_e76_worsened")
    if matched_seam["p95_delta_e76"] > no_seam["p95_delta_e76"]:
        rejection_reasons.append("seam_p95_delta_e76_worsened")
    baseline = no_match_boundary["worst_change_jump_p95_lstar"]
    tolerance = max(
        config.candidate_boundary_absolute_tolerance,
        abs(baseline) * config.candidate_boundary_relative_tolerance,
    )
    if (
        matched_boundary["worst_change_jump_p95_lstar"]
        > baseline + tolerance
    ):
        rejection_reasons.append("boundary_change_jump_p95_worsened")
    return (
        ("no_match", rejection_reasons)
        if rejection_reasons
        else ("color_matched", [])
    )


def evaluate_quality(
    *,
    registration: RegistrationResult,
    selected_metrics: dict[str, Any],
    selected_boundary: dict[str, Any],
    selected_candidate: str,
    rejection_reasons: list[str],
    candidate_metrics: dict[str, Any],
    config: QualityGateConfig,
) -> dict[str, Any]:
    """Return a deterministic PASS/REVIEW/FAIL quality decision."""
    hard_failures: list[str] = []
    review_reasons: list[str] = []
    protected = selected_metrics["protected_metrics"]
    if registration.score < config.minimum_registration_score:
        hard_failures.append("registration_score_below_minimum")
    if protected["changed_pixels"] != 0:
        hard_failures.append("protected_pixels_changed")
    if protected["mean_abs_rgb_channel_difference"] != 0.0:
        hard_failures.append("protected_mean_rgb_difference_nonzero")
    if protected["mean_color_delta_e76"] != 0.0:
        hard_failures.append("protected_delta_e76_nonzero")
    seam_p95 = selected_metrics["seam_metrics"]["p95_delta_e76"]
    if seam_p95 > config.maximum_seam_p95_delta_e76:
        review_reasons.append("seam_p95_delta_e76_exceeds_review_threshold")
    run_ratio = selected_boundary["longest_straight_anomaly_run_ratio"]
    if run_ratio > config.maximum_straight_boundary_run_ratio:
        review_reasons.append("straight_boundary_anomaly_exceeds_review_threshold")
    if hard_failures:
        status = "FAIL"
    elif review_reasons:
        status = "REVIEW"
    else:
        status = "PASS"
    quality_reasons = hard_failures + review_reasons
    if rejection_reasons:
        quality_reasons.append("color_match_rejected_and_fell_back")
    return {
        "quality_schema_version": QUALITY_SCHEMA_VERSION,
        "quality_status": status,
        "quality_reasons": quality_reasons,
        "hard_failures": hard_failures,
        "review_reasons": review_reasons,
        "selected_candidate": selected_candidate,
        "rejection_reasons": rejection_reasons,
        "thresholds": {
            "minimum_registration_score": config.minimum_registration_score,
            "maximum_seam_p95_delta_e76": config.maximum_seam_p95_delta_e76,
            "maximum_straight_boundary_run_ratio": (
                config.maximum_straight_boundary_run_ratio
            ),
            "boundary_change_threshold_lstar": (
                config.boundary_change_threshold_lstar
            ),
            "candidate_boundary_absolute_tolerance": (
                config.candidate_boundary_absolute_tolerance
            ),
            "candidate_boundary_relative_tolerance": (
                config.candidate_boundary_relative_tolerance
            ),
        },
        "registration": {
            "method": registration.method,
            "score": registration.score,
            "source_size": list(registration.source_size),
            "target_size": list(registration.target_size),
            "passed": registration.score >= config.minimum_registration_score,
        },
        "selected_metrics": {
            "protected": protected,
            "strict_zero_difference": selected_metrics[
                "strict_zero_difference"
            ]["passed"],
            "seam": selected_metrics["seam_metrics"],
            "boundary": selected_boundary,
        },
        "candidate_comparison": candidate_metrics,
        "limitations": [
            "Quality gates detect measurable registration, protection, and boundary risks.",
            "They do not prove semantic correctness or discover every valid shadow and reflection.",
        ],
    }


def quality_markdown(quality: dict[str, Any]) -> str:
    selected = quality["selected_metrics"]
    registration = quality["registration"]
    reasons = quality["quality_reasons"] or ["none"]
    rejected = quality["rejection_reasons"] or ["none"]
    return "\n".join(
        [
            "# Color Lock Quality Gate",
            "",
            f"**Quality status: {quality['quality_status']}**",
            "",
            f"- Selected candidate: `{quality['selected_candidate']}`",
            f"- Registration: `{registration['method']}`",
            f"- Registration score: {registration['score']:.6f}",
            f"- Protected strict zero difference: "
            f"{'PASS' if selected['strict_zero_difference'] else 'FAIL'}",
            f"- Seam P95 Delta E76: {selected['seam']['p95_delta_e76']:.6f}",
            (
                "- Longest straight boundary anomaly ratio: "
                f"{selected['boundary']['longest_straight_anomaly_run_ratio']:.6f}"
            ),
            "",
            "## Quality reasons",
            "",
            *[f"- `{reason}`" for reason in reasons],
            "",
            "## Rejected-candidate reasons",
            "",
            *[f"- `{reason}`" for reason in rejected],
            "",
            "## Interpretation",
            "",
            "PASS means the measured safety gates passed. REVIEW means protected",
            "pixels are safe but a boundary needs human inspection. FAIL means the",
            "result must not be presented as a successful delivery.",
            "",
            "This report cannot prove semantic correctness or infer every legitimate",
            "shadow, reflection, or light-spill region.",
            "",
        ]
    )


def write_quality_artifacts(
    quality: dict[str, Any],
    *,
    json_path: str | Path,
    report_path: str | Path,
) -> tuple[Path, Path]:
    json_output = write_json(quality, json_path)
    report_output = Path(report_path)
    report_output.parent.mkdir(parents=True, exist_ok=True)
    report_output.write_text(quality_markdown(quality), encoding="utf-8")
    return json_output, report_output

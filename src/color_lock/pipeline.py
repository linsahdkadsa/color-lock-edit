"""Model-agnostic edit registration, local matching, compositing, and audit."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .color_match import ColorMatchResult, match_local_color
from .composite import CompositeError, load_png, save_png
from .crop import BBox
from .metrics import srgb_to_lab, verify_images
from .registration import RegistrationResult, register_edited
from .report import write_json, write_markdown
from .quality_gate import (
    QualityGateConfig,
    boundary_metrics,
    choose_candidate,
    evaluate_quality,
    write_boundary_overlay,
    write_quality_artifacts,
)
from .zones import EditZones, boundary_ring, load_zones


PIPELINE_SCHEMA_VERSION = "2.0"


def _mask_values(mask: Image.Image) -> np.ndarray:
    return np.asarray(mask.convert("L"), dtype=np.uint8) > 0


def _max_seam_delta(
    delta_e: np.ndarray,
    delta_lab: np.ndarray,
    original_rgb: np.ndarray,
    result_rgb: np.ndarray,
    seam: np.ndarray,
) -> dict[str, Any] | None:
    if not seam.any():
        return None
    masked = np.where(seam, delta_e, -1.0)
    y, x = np.unravel_index(int(np.argmax(masked)), masked.shape)
    return {
        "x": int(x),
        "y": int(y),
        "delta_e76": float(delta_e[y, x]),
        "delta_l": float(delta_lab[y, x, 0]),
        "delta_a": float(delta_lab[y, x, 1]),
        "delta_b": float(delta_lab[y, x, 2]),
        "original_rgb": [int(v) for v in original_rgb[y, x]],
        "result_rgb": [int(v) for v in result_rgb[y, x]],
    }


def _histogram_l1(
    original_rgb: np.ndarray,
    result_rgb: np.ndarray,
    selected: np.ndarray,
) -> float:
    if not selected.any():
        return 0.0
    differences: list[float] = []
    for channel in range(3):
        left = np.bincount(original_rgb[..., channel][selected], minlength=256)
        right = np.bincount(result_rgb[..., channel][selected], minlength=256)
        left = left / left.sum()
        right = right / right.sum()
        differences.append(float(np.abs(left - right).sum() / 2))
    return float(np.mean(differences))


def extended_metrics(
    original: Image.Image,
    result: Image.Image,
    zones: EditZones,
    *,
    registration: RegistrationResult,
    color_match: ColorMatchResult,
    heatmap_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return legacy protected metrics plus separately-scoped seam diagnostics."""
    metrics = verify_images(original, result, zones.edit_alpha)
    original_values = np.asarray(original, dtype=np.uint8)
    result_values = np.asarray(result, dtype=np.uint8)
    original_rgb = original_values[..., :3]
    result_rgb = result_values[..., :3]
    original_lab = srgb_to_lab(original_rgb)
    result_lab = srgb_to_lab(result_rgb)
    delta_lab = result_lab - original_lab
    delta_e = np.linalg.norm(delta_lab, axis=2)

    object_region = _mask_values(zones.object_alpha)
    interaction_region = _mask_values(zones.interaction_alpha) & ~object_region
    protected = _mask_values(zones.protect_mask)
    seam = _mask_values(zones.seam_mask)
    seam_values = delta_e[seam]
    if seam_values.size:
        seam_metrics = {
            "pixels": int(seam_values.size),
            "mean_delta_e76": float(seam_values.mean()),
            "p95_delta_e76": float(np.percentile(seam_values, 95)),
            "max_delta_e76": float(seam_values.max()),
            "mean_delta_l": float(delta_lab[..., 0][seam].mean()),
            "mean_delta_a": float(delta_lab[..., 1][seam].mean()),
            "mean_delta_b": float(delta_lab[..., 2][seam].mean()),
            "max_anomaly": _max_seam_delta(
                delta_e,
                delta_lab,
                original_rgb,
                result_rgb,
                seam,
            ),
        }
    else:
        seam_metrics = {
            "pixels": 0,
            "mean_delta_e76": 0.0,
            "p95_delta_e76": 0.0,
            "max_delta_e76": 0.0,
            "mean_delta_l": 0.0,
            "mean_delta_a": 0.0,
            "mean_delta_b": 0.0,
            "max_anomaly": None,
        }

    total = original.width * original.height
    metrics["pipeline_schema_version"] = PIPELINE_SCHEMA_VERSION
    metrics["zones"] = {
        "object_pixels": int(object_region.sum()),
        "object_pct": 100 * float(object_region.mean()),
        "interaction_pixels": int(interaction_region.sum()),
        "interaction_pct": 100 * float(interaction_region.mean()),
        "protected_pixels": int(protected.sum()),
        "protected_pct": 100 * float(protected.mean()),
        "total_pixels": total,
    }
    metrics["registration"] = {
        "method": registration.method,
        "source_size": list(registration.source_size),
        "target_size": list(registration.target_size),
        "gradient_correlation_score": registration.score,
        "passed": registration.passed,
    }
    metrics["color_match"] = {
        "mode": color_match.mode,
        "shift": list(color_match.shift),
        "reference_pixels": color_match.reference_pixels,
        "max_shift": color_match.max_shift,
    }
    metrics["seam_metrics"] = seam_metrics
    metrics["protected_histogram_l1"] = _histogram_l1(
        original_rgb,
        result_rgb,
        protected,
    )
    metrics["artifacts"] = {
        "difference_heatmap": str(heatmap_path) if heatmap_path else None,
    }
    return metrics


def write_difference_heatmap(
    original: Image.Image,
    result: Image.Image,
    output: str | Path,
) -> Path:
    """Write a compact blue-to-yellow perceptual difference visualization."""
    original_lab = srgb_to_lab(np.asarray(original.convert("RGB"), dtype=np.uint8))
    result_lab = srgb_to_lab(np.asarray(result.convert("RGB"), dtype=np.uint8))
    delta_e = np.linalg.norm(result_lab - original_lab, axis=2)
    positive = delta_e[delta_e > 0]
    scale = float(np.percentile(positive, 95)) if positive.size else 1.0
    normalized = np.clip(delta_e / max(scale, 1e-9), 0.0, 1.0)
    heat = np.zeros((*normalized.shape, 3), dtype=np.uint8)
    heat[..., 0] = np.rint(255 * normalized).astype(np.uint8)
    heat[..., 1] = np.rint(210 * np.sqrt(normalized)).astype(np.uint8)
    heat[..., 2] = np.rint(80 * (1.0 - normalized)).astype(np.uint8)
    heat[delta_e == 0] = (0, 0, 0)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(heat, "RGB").save(path, format="PNG")
    return path


def _color_apply_mask(zones: EditZones, scope: str) -> Image.Image:
    if scope == "all":
        return zones.edit_alpha
    if scope == "interaction":
        interaction = np.asarray(zones.interaction_alpha, dtype=np.uint8).copy()
        object_region = np.asarray(zones.object_alpha, dtype=np.uint8) > 0
        interaction[object_region] = 0
        return Image.fromarray(interaction, "L")
    raise CompositeError("Color match scope must be 'interaction' or 'all'.")


def _color_reference_mask(zones: EditZones) -> Image.Image:
    seam = np.asarray(boundary_ring(zones.edit_alpha, 5), dtype=np.uint8) > 0
    protected = np.asarray(zones.protect_mask, dtype=np.uint8) > 0
    reference = seam & protected
    return Image.fromarray(reference.astype(np.uint8) * 255, "L")


def run_pipeline(
    *,
    original_path: str | Path,
    edited_path: str | Path,
    object_mask_path: str | Path,
    output_path: str | Path,
    json_path: str | Path,
    report_path: str | Path,
    heatmap_path: str | Path,
    interaction_mask_path: str | Path | None = None,
    protect_mask_path: str | Path | None = None,
    color_match_mode: str = "lab",
    color_match_scope: str = "interaction",
    max_color_shift: float = 8.0,
    seam_width: int = 3,
    edited_bbox: BBox | None = None,
    allow_full_frame_resize: bool = False,
    minimum_registration_score: float = 0.0,
    quality_gate_enabled: bool = False,
    quality_config: QualityGateConfig | None = None,
    quality_json_path: str | Path | None = None,
    quality_report_path: str | Path | None = None,
    boundary_overlay_path: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Execute the saved-PNG pipeline and return its extended metrics."""
    original, original_info = load_png(original_path, "Original")
    edited, _ = load_png(edited_path, "Edited")
    zones = load_zones(
        original.size,
        object_mask_path=object_mask_path,
        interaction_mask_path=interaction_mask_path,
        protect_mask_path=protect_mask_path,
        seam_width=seam_width,
    )
    config = quality_config or QualityGateConfig()
    if quality_gate_enabled and minimum_registration_score > 0:
        config = replace(
            config,
            minimum_registration_score=max(
                config.minimum_registration_score,
                minimum_registration_score,
            ),
        )
    registration = register_edited(
        original,
        edited,
        edit_bbox=edited_bbox,
        allow_full_frame_resize=allow_full_frame_resize,
        reference_mask=zones.protect_mask,
        minimum_score=0.0 if quality_gate_enabled else minimum_registration_score,
    )
    if quality_gate_enabled:
        registration = replace(
            registration,
            passed=registration.score >= config.minimum_registration_score,
        )
    no_match = match_local_color(
        original,
        registration.image,
        _color_reference_mask(zones),
        _color_apply_mask(zones, color_match_scope),
        mode="none",
        max_shift=max_color_shift,
    )
    color_match = match_local_color(
        original,
        registration.image,
        _color_reference_mask(zones),
        _color_apply_mask(zones, color_match_scope),
        mode=color_match_mode,
        max_shift=max_color_shift,
    )

    from .composite import composite_images

    no_match_result = composite_images(original, no_match.image, zones.edit_alpha)
    matched_result = composite_images(original, color_match.image, zones.edit_alpha)
    result = matched_result
    selected_match = color_match
    quality: dict[str, Any] | None = None
    if quality_gate_enabled:
        no_match_metrics = extended_metrics(
            original,
            no_match_result,
            zones,
            registration=registration,
            color_match=no_match,
        )
        matched_metrics = extended_metrics(
            original,
            matched_result,
            zones,
            registration=registration,
            color_match=color_match,
        )
        no_match_boundary, _ = boundary_metrics(
            original,
            no_match_result,
            zones,
            change_threshold_lstar=config.boundary_change_threshold_lstar,
        )
        matched_boundary, _ = boundary_metrics(
            original,
            matched_result,
            zones,
            change_threshold_lstar=config.boundary_change_threshold_lstar,
        )
        selected_candidate, rejection_reasons = choose_candidate(
            no_match_metrics,
            matched_metrics,
            no_match_boundary,
            matched_boundary,
            color_match_requested=color_match_mode != "none",
            config=config,
        )
        if selected_candidate == "no_match":
            result = no_match_result
            selected_match = no_match
        candidate_metrics = {
            "no_match": {
                "seam": no_match_metrics["seam_metrics"],
                "boundary": no_match_boundary,
            },
            "color_matched": {
                "seam": matched_metrics["seam_metrics"],
                "boundary": matched_boundary,
            },
        }
    saved = save_png(result, output_path, original_info=original_info)
    reloaded, _ = load_png(saved, "Output")
    heatmap = write_difference_heatmap(original, reloaded, heatmap_path)
    metrics = extended_metrics(
        original,
        reloaded,
        zones,
        registration=registration,
        color_match=selected_match,
        heatmap_path=heatmap,
    )
    if quality_gate_enabled:
        selected_boundary, anomaly_map = boundary_metrics(
            original,
            reloaded,
            zones,
            change_threshold_lstar=config.boundary_change_threshold_lstar,
        )
        quality = evaluate_quality(
            registration=registration,
            selected_metrics=metrics,
            selected_boundary=selected_boundary,
            selected_candidate=selected_candidate,
            rejection_reasons=rejection_reasons,
            candidate_metrics=candidate_metrics,
            config=config,
        )
        output_parent = Path(output_path).parent
        quality_json = Path(quality_json_path or output_parent / "quality.json")
        quality_report = Path(
            quality_report_path or output_parent / "QUALITY_REPORT.md"
        )
        overlay = write_boundary_overlay(
            reloaded,
            zones,
            anomaly_map,
            boundary_overlay_path or output_parent / "boundary-overlay.png",
            change_threshold_lstar=config.boundary_change_threshold_lstar,
        )
        quality["artifacts"] = {
            "result": str(saved),
            "quality_json": str(quality_json),
            "quality_report": str(quality_report),
            "boundary_overlay": str(overlay),
            "difference_heatmap": str(heatmap),
        }
        write_quality_artifacts(
            quality,
            json_path=quality_json,
            report_path=quality_report,
        )
        metrics["quality_gate"] = {
            "quality_status": quality["quality_status"],
            "quality_reasons": quality["quality_reasons"],
            "selected_candidate": quality["selected_candidate"],
            "rejection_reasons": quality["rejection_reasons"],
            "quality_json": str(quality_json),
            "quality_report": str(quality_report),
            "boundary_overlay": str(overlay),
        }
    metrics["inputs"] = {
        "original": str(Path(original_path)),
        "edited": str(Path(edited_path)),
        "object_mask": str(Path(object_mask_path)),
        "interaction_mask": (
            str(Path(interaction_mask_path)) if interaction_mask_path else None
        ),
        "protect_mask": str(Path(protect_mask_path)) if protect_mask_path else None,
    }
    metrics["outputs"] = {
        "result": str(saved),
        "json": str(Path(json_path)),
        "report": str(Path(report_path)),
        "heatmap": str(heatmap),
    }
    write_json(metrics, json_path)
    write_markdown(metrics, report_path)
    return saved, metrics


def _comparison_markdown(
    no_match: dict[str, Any],
    matched: dict[str, Any],
    direct: dict[str, Any],
) -> str:
    def row(label: str, key: str) -> str:
        left = no_match["seam_metrics"][key]
        right = matched["seam_metrics"][key]
        return f"| {label} | {left:.6f} | {right:.6f} |"

    strict = matched["strict_zero_difference"]["passed"]
    registration = matched["registration"]
    direct_protected = direct["protected_metrics"]

    def reduction(key: str) -> float:
        before = float(no_match["seam_metrics"][key])
        after = float(matched["seam_metrics"][key])
        return 0.0 if before == 0 else 100 * (before - after) / before

    return "\n".join(
        [
            "# Color Lock A/B Comparison",
            "",
            "The raw AI edit is preserved as evidence. `crop-stitch-result.png` uses",
            "the frozen original plate without local color matching;",
            "`color-locked-result.png` additionally applies bounded local matching.",
            "",
            "## Protected-region A/B",
            "",
            "| Metric | Registered direct AI edit | Color-locked result |",
            "|---|---:|---:|",
            (
                "| Changed protected pixels (%) | "
                f"{direct_protected['changed_pixels_pct']:.9f}% | "
                f"{matched['protected_metrics']['changed_pixels_pct']:.9f}% |"
            ),
            (
                "| Mean absolute RGB difference | "
                f"{direct_protected['mean_abs_rgb_channel_difference']:.9f} | "
                f"{matched['protected_metrics']['mean_abs_rgb_channel_difference']:.9f} |"
            ),
            (
                "| Mean-color Delta E76 | "
                f"{direct_protected['mean_color_delta_e76']:.9f} | "
                f"{matched['protected_metrics']['mean_color_delta_e76']:.9f} |"
            ),
            "",
            "## Seam A/B after frozen-plate compositing",
            "",
            "| Metric | Plate composite | Color-matched composite |",
            "|---|---:|---:|",
            row("Seam mean Delta E76", "mean_delta_e76"),
            row("Seam P95 Delta E76", "p95_delta_e76"),
            row("Seam max Delta E76", "max_delta_e76"),
            "",
            f"- Seam mean reduction: {reduction('mean_delta_e76'):.3f}%",
            f"- Seam P95 reduction: {reduction('p95_delta_e76'):.3f}%",
            f"- Seam maximum reduction: {reduction('max_delta_e76'):.3f}%",
            f"- Protected strict zero difference: {'PASS' if strict else 'FAIL'}",
            f"- Registration method: `{registration['method']}`",
            (
                "- Registration gradient correlation: "
                f"{registration['gradient_correlation_score']:.6f}"
            ),
            f"- Registration threshold result: {'PASS' if registration['passed'] else 'FAIL'}",
            "",
            "A strict protected-region pass does not prove that the seam is visually",
            "natural or that the masks include every legitimate interaction.",
            "",
        ]
    )


def run_benchmark(
    *,
    original_path: str | Path,
    edited_path: str | Path,
    object_mask_path: str | Path,
    output_dir: str | Path,
    interaction_mask_path: str | Path | None = None,
    protect_mask_path: str | Path | None = None,
    prompt_only_path: str | Path | None = None,
    color_match_mode: str = "lab",
    color_match_scope: str = "interaction",
    max_color_shift: float = 8.0,
    seam_width: int = 3,
    edited_bbox: BBox | None = None,
    allow_full_frame_resize: bool = False,
    minimum_registration_score: float = 0.0,
    quality_gate_enabled: bool = False,
    quality_config: QualityGateConfig | None = None,
) -> dict[str, Path]:
    """Write an auditable no-match versus local-match benchmark bundle."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "original": output / "original.png",
        "raw": output / "raw-ai-edit.png",
        "registered_raw": output / "registered-ai-edit.png",
        "direct_metrics": output / "direct-ai-metrics.json",
        "no_match": output / "crop-stitch-result.png",
        "matched": output / "color-locked-result.png",
        "heatmap": output / "difference-heatmap.png",
        "metrics": output / "metrics.json",
        "report": output / "REPORT.md",
        "comparison": output / "COMPARISON.md",
        "object_mask": output / "object-mask.png",
        "interaction_mask": output / "interaction-mask.png",
        "protect_mask": output / "protect-mask.png",
    }
    if quality_gate_enabled:
        artifacts.update(
            {
                "selected": output / "result.png",
                "quality": output / "quality.json",
                "quality_report": output / "QUALITY_REPORT.md",
                "boundary_overlay": output / "boundary-overlay.png",
                "matched_heatmap": output / "color-matched-heatmap.png",
            }
        )
    shutil.copy2(original_path, artifacts["original"])
    shutil.copy2(edited_path, artifacts["raw"])
    shutil.copy2(object_mask_path, artifacts["object_mask"])
    if interaction_mask_path:
        shutil.copy2(interaction_mask_path, artifacts["interaction_mask"])
    else:
        with Image.open(original_path) as source:
            Image.new("L", source.size, 0).save(artifacts["interaction_mask"])

    with Image.open(original_path) as source:
        original_size = source.size
    zones = load_zones(
        original_size,
        object_mask_path=object_mask_path,
        interaction_mask_path=interaction_mask_path,
        protect_mask_path=protect_mask_path,
        seam_width=seam_width,
    )
    zones.protect_mask.save(artifacts["protect_mask"])
    if prompt_only_path:
        shutil.copy2(prompt_only_path, output / "prompt-only-result.png")

    original, original_info = load_png(original_path, "Original")
    edited, _ = load_png(edited_path, "Edited")
    config = quality_config or QualityGateConfig()
    if quality_gate_enabled and minimum_registration_score > 0:
        config = replace(
            config,
            minimum_registration_score=max(
                config.minimum_registration_score,
                minimum_registration_score,
            ),
        )
    direct_registration = register_edited(
        original,
        edited,
        edit_bbox=edited_bbox,
        allow_full_frame_resize=allow_full_frame_resize,
        reference_mask=zones.protect_mask,
        minimum_score=0.0 if quality_gate_enabled else minimum_registration_score,
    )
    if quality_gate_enabled:
        direct_registration = replace(
            direct_registration,
            passed=direct_registration.score >= config.minimum_registration_score,
        )
    save_png(
        direct_registration.image,
        artifacts["registered_raw"],
        original_info=original_info,
    )
    direct_metrics = verify_images(
        original,
        direct_registration.image,
        zones.edit_alpha,
    )
    direct_metrics["registration"] = {
        "method": direct_registration.method,
        "source_size": list(direct_registration.source_size),
        "target_size": list(direct_registration.target_size),
        "gradient_correlation_score": direct_registration.score,
        "passed": direct_registration.passed,
    }
    write_json(direct_metrics, artifacts["direct_metrics"])

    _, no_match = run_pipeline(
        original_path=original_path,
        edited_path=edited_path,
        object_mask_path=object_mask_path,
        interaction_mask_path=interaction_mask_path,
        protect_mask_path=protect_mask_path,
        output_path=artifacts["no_match"],
        json_path=output / "no-match-metrics.json",
        report_path=output / "NO_MATCH_REPORT.md",
        heatmap_path=output / "no-match-heatmap.png",
        color_match_mode="none",
        color_match_scope=color_match_scope,
        max_color_shift=max_color_shift,
        seam_width=seam_width,
        edited_bbox=edited_bbox,
        allow_full_frame_resize=allow_full_frame_resize,
        minimum_registration_score=(
            0.0 if quality_gate_enabled else minimum_registration_score
        ),
    )
    _, matched = run_pipeline(
        original_path=original_path,
        edited_path=edited_path,
        object_mask_path=object_mask_path,
        interaction_mask_path=interaction_mask_path,
        protect_mask_path=protect_mask_path,
        output_path=artifacts["matched"],
        json_path=artifacts["metrics"],
        report_path=artifacts["report"],
        heatmap_path=artifacts["heatmap"],
        color_match_mode=color_match_mode,
        color_match_scope=color_match_scope,
        max_color_shift=max_color_shift,
        seam_width=seam_width,
        edited_bbox=edited_bbox,
        allow_full_frame_resize=allow_full_frame_resize,
        minimum_registration_score=(
            0.0 if quality_gate_enabled else minimum_registration_score
        ),
    )
    if quality_gate_enabled:
        no_match["registration"]["passed"] = direct_registration.passed
        matched["registration"]["passed"] = direct_registration.passed
        shutil.copy2(artifacts["heatmap"], artifacts["matched_heatmap"])
        matched["artifacts"]["difference_heatmap"] = str(
            artifacts["matched_heatmap"]
        )
        write_json(no_match, output / "no-match-metrics.json")
        write_markdown(no_match, output / "NO_MATCH_REPORT.md")
        write_json(matched, artifacts["metrics"])
        write_markdown(matched, artifacts["report"])
        no_image, _ = load_png(artifacts["no_match"], "No-match candidate")
        matched_image, _ = load_png(artifacts["matched"], "Color-matched candidate")
        no_boundary, _ = boundary_metrics(
            original,
            no_image,
            zones,
            change_threshold_lstar=config.boundary_change_threshold_lstar,
        )
        matched_boundary, _ = boundary_metrics(
            original,
            matched_image,
            zones,
            change_threshold_lstar=config.boundary_change_threshold_lstar,
        )
        selected_candidate, rejection_reasons = choose_candidate(
            no_match,
            matched,
            no_boundary,
            matched_boundary,
            color_match_requested=color_match_mode != "none",
            config=config,
        )
        selected_image = (
            no_image if selected_candidate == "no_match" else matched_image
        )
        selected_metrics = no_match if selected_candidate == "no_match" else matched
        selected_saved = save_png(
            selected_image,
            artifacts["selected"],
            original_info=original_info,
        )
        selected_reloaded, _ = load_png(selected_saved, "Selected result")
        write_difference_heatmap(
            original,
            selected_reloaded,
            artifacts["heatmap"],
        )
        selected_boundary, anomaly_map = boundary_metrics(
            original,
            selected_reloaded,
            zones,
            change_threshold_lstar=config.boundary_change_threshold_lstar,
        )
        final_check = verify_images(original, selected_reloaded, zones.edit_alpha)
        selected_metrics = dict(selected_metrics)
        selected_metrics["protected_metrics"] = final_check["protected_metrics"]
        selected_metrics["strict_zero_difference"] = final_check[
            "strict_zero_difference"
        ]
        quality = evaluate_quality(
            registration=direct_registration,
            selected_metrics=selected_metrics,
            selected_boundary=selected_boundary,
            selected_candidate=selected_candidate,
            rejection_reasons=rejection_reasons,
            candidate_metrics={
                "no_match": {
                    "seam": no_match["seam_metrics"],
                    "boundary": no_boundary,
                },
                "color_matched": {
                    "seam": matched["seam_metrics"],
                    "boundary": matched_boundary,
                },
            },
            config=config,
        )
        overlay = write_boundary_overlay(
            selected_reloaded,
            zones,
            anomaly_map,
            artifacts["boundary_overlay"],
            change_threshold_lstar=config.boundary_change_threshold_lstar,
        )
        quality["artifacts"] = {
            "result": str(selected_saved),
            "quality_json": str(artifacts["quality"]),
            "quality_report": str(artifacts["quality_report"]),
            "boundary_overlay": str(overlay),
            "difference_heatmap": str(artifacts["heatmap"]),
        }
        write_quality_artifacts(
            quality,
            json_path=artifacts["quality"],
            report_path=artifacts["quality_report"],
        )
    artifacts["comparison"].write_text(
        _comparison_markdown(no_match, matched, direct_metrics),
        encoding="utf-8",
    )
    return artifacts

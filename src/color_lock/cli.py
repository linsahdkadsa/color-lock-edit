"""Command-line interface for color-lock-edit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .composite import CompositeError, composite_paths
from .crop import prepare_crop_paths, restore_crop_paths
from .masks import MaskError, parse_polygon, parse_rectangle
from .metrics import VerificationError, verify_paths
from .pipeline import run_benchmark, run_pipeline
from .quality_gate import QualityGateConfig
from .report import read_json, write_json, write_markdown


def _add_mask_arguments(parser: argparse.ArgumentParser) -> None:
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--mask", help="Grayscale PNG mask path.")
    sources.add_argument("--rect", help="Rectangle x0,y0,x1,y1; right/bottom exclusive.")
    sources.add_argument(
        "--polygon",
        help="Polygon points: 'x1,y1 x2,y2 x3,y3'.",
    )
    parser.add_argument(
        "--mask-mode",
        choices=("edit", "protect"),
        default="edit",
        help="Whether white mask pixels describe the edit or protected region.",
    )
    parser.add_argument(
        "--feather",
        type=float,
        default=0.0,
        help="Optional Gaussian blur radius applied to the effective edit alpha.",
    )


def _add_pipeline_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--original", required=True)
    parser.add_argument("--edited", required=True)
    parser.add_argument("--object-mask", required=True)
    parser.add_argument("--interaction-mask")
    parser.add_argument("--protect-mask")
    parser.add_argument(
        "--color-match",
        choices=("none", "rgb", "lab", "luminance"),
        default="lab",
    )
    parser.add_argument(
        "--color-match-scope",
        choices=("interaction", "all"),
        default="interaction",
    )
    parser.add_argument("--max-color-shift", type=float, default=8.0)
    parser.add_argument("--seam-width", type=int, default=3)
    parser.add_argument(
        "--edited-bbox",
        help="Exact destination bbox x0,y0,x1,y1 when --edited is a crop.",
    )
    parser.add_argument(
        "--allow-full-frame-resize",
        action="store_true",
        help="Explicitly resize a mismatched full-frame edit and record the method.",
    )
    parser.add_argument("--min-registration-score", type=float, default=0.0)
    parser.add_argument(
        "--quality-gate",
        action="store_true",
        help="Select the safer candidate and emit PASS/REVIEW/FAIL quality evidence.",
    )
    parser.add_argument("--quality-max-seam-p95", type=float, default=30.0)
    parser.add_argument(
        "--quality-max-straight-run-ratio",
        type=float,
        default=0.10,
    )
    parser.add_argument(
        "--quality-boundary-change-threshold",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--quality-candidate-boundary-abs-tolerance",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--quality-candidate-boundary-rel-tolerance",
        type=float,
        default=0.01,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="color-lock",
        description="Composite local image edits over a frozen plate and verify protected pixels.",
    )
    parser.add_argument("--version", action="version", version="color-lock 0.3.0a3")
    subparsers = parser.add_subparsers(dest="command", required=True)

    composite = subparsers.add_parser("composite", help="Create a protected PNG composite.")
    composite.add_argument("--original", required=True)
    composite.add_argument("--edited", required=True)
    composite.add_argument("--output", required=True)
    _add_mask_arguments(composite)

    verify = subparsers.add_parser("verify", help="Measure protected-region differences.")
    verify.add_argument("--original", required=True)
    verify.add_argument("--result", required=True)
    verify.add_argument("--json", required=True, dest="json_output")
    verify.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 2 when strict zero-difference verification fails.",
    )
    _add_mask_arguments(verify)

    report = subparsers.add_parser("report", help="Render a Markdown report from metrics JSON.")
    report.add_argument("--metrics", required=True)
    report.add_argument("--output", required=True)

    crop_prepare = subparsers.add_parser(
        "crop-prepare",
        help="Write a local AI-edit crop package and coordinate manifest.",
    )
    crop_prepare.add_argument("--original", required=True)
    crop_prepare.add_argument("--object-mask", required=True)
    crop_prepare.add_argument("--interaction-mask")
    crop_prepare.add_argument("--protect-mask")
    crop_prepare.add_argument("--padding", type=int, default=64)
    crop_prepare.add_argument("--output-dir", required=True)

    crop_restore = subparsers.add_parser(
        "crop-restore",
        help="Restore a generated crop to its manifest coordinates.",
    )
    crop_restore.add_argument("--original", required=True)
    crop_restore.add_argument("--generated", required=True)
    crop_restore.add_argument("--manifest", required=True)
    crop_restore.add_argument("--output", required=True)
    crop_restore.add_argument("--allow-crop-resize", action="store_true")
    crop_restore.add_argument(
        "--aspect-ratio-tolerance",
        type=float,
        default=0.01,
    )

    run = subparsers.add_parser(
        "run",
        help="Composite, verify the saved PNG, and write JSON and Markdown reports.",
    )
    run.add_argument("--original", required=True)
    run.add_argument("--edited", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--json", required=True, dest="json_output")
    run.add_argument("--report", required=True, dest="report_output")
    _add_mask_arguments(run)

    pipeline = subparsers.add_parser(
        "pipeline",
        help="Register, locally color-match, composite, and audit an AI edit.",
    )
    _add_pipeline_arguments(pipeline)
    pipeline.add_argument("--output", required=True)
    pipeline.add_argument("--json", required=True, dest="json_output")
    pipeline.add_argument("--report", required=True, dest="report_output")
    pipeline.add_argument("--heatmap", required=True)
    pipeline.add_argument("--quality-json")
    pipeline.add_argument("--quality-report")
    pipeline.add_argument("--boundary-overlay")

    benchmark = subparsers.add_parser(
        "benchmark",
        help="Write no-match and local-color-match comparison artifacts.",
    )
    _add_pipeline_arguments(benchmark)
    benchmark.add_argument("--output-dir", required=True)
    benchmark.add_argument(
        "--prompt-only",
        help="Optional prompt-only result to preserve in the comparison bundle.",
    )
    return parser


def _mask_kwargs(args: argparse.Namespace) -> dict:
    kwargs = {
        "mask_path": args.mask,
        "rect": parse_rectangle(args.rect) if args.rect else None,
        "polygon": parse_polygon(args.polygon) if args.polygon else None,
        "mask_mode": args.mask_mode,
        "feather": args.feather,
    }
    return kwargs


def _pipeline_kwargs(args: argparse.Namespace) -> dict:
    quality_config = QualityGateConfig(
        minimum_registration_score=max(0.70, args.min_registration_score),
        maximum_seam_p95_delta_e76=args.quality_max_seam_p95,
        maximum_straight_boundary_run_ratio=args.quality_max_straight_run_ratio,
        boundary_change_threshold_lstar=args.quality_boundary_change_threshold,
        candidate_boundary_absolute_tolerance=(
            args.quality_candidate_boundary_abs_tolerance
        ),
        candidate_boundary_relative_tolerance=(
            args.quality_candidate_boundary_rel_tolerance
        ),
    )
    return {
        "original_path": args.original,
        "edited_path": args.edited,
        "object_mask_path": args.object_mask,
        "interaction_mask_path": args.interaction_mask,
        "protect_mask_path": args.protect_mask,
        "color_match_mode": args.color_match,
        "color_match_scope": args.color_match_scope,
        "max_color_shift": args.max_color_shift,
        "seam_width": args.seam_width,
        "edited_bbox": parse_rectangle(args.edited_bbox) if args.edited_bbox else None,
        "allow_full_frame_resize": args.allow_full_frame_resize,
        "minimum_registration_score": args.min_registration_score,
        "quality_gate_enabled": args.quality_gate,
        "quality_config": quality_config,
    }


def _quality_exit_code(status: str) -> int:
    if status == "FAIL":
        return 2
    if status == "REVIEW":
        return 3
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "composite":
            output, _ = composite_paths(
                args.original,
                args.edited,
                args.output,
                **_mask_kwargs(args),
            )
            print(f"Composite saved: {output}")
            return 0

        if args.command == "verify":
            metrics = verify_paths(
                args.original,
                args.result,
                **_mask_kwargs(args),
            )
            output = write_json(metrics, args.json_output)
            passed = metrics["strict_zero_difference"]["passed"]
            print(f"Metrics saved: {output}")
            print(f"Strict zero-difference: {'PASS' if passed else 'FAIL'}")
            return 2 if args.strict and not passed else 0

        if args.command == "report":
            output = write_markdown(read_json(args.metrics), args.output)
            print(f"Report saved: {output}")
            return 0

        if args.command == "crop-prepare":
            artifacts = prepare_crop_paths(
                original_path=args.original,
                object_mask_path=args.object_mask,
                interaction_mask_path=args.interaction_mask,
                protect_mask_path=args.protect_mask,
                padding=args.padding,
                output_dir=args.output_dir,
            )
            print(f"Crop package saved: {Path(args.output_dir)}")
            for name, path in artifacts.items():
                print(f"{name}: {path}")
            return 0

        if args.command == "crop-restore":
            output, evidence = restore_crop_paths(
                original_path=args.original,
                generated_path=args.generated,
                manifest_path=args.manifest,
                output_path=args.output,
                allow_crop_resize=args.allow_crop_resize,
                aspect_ratio_tolerance=args.aspect_ratio_tolerance,
            )
            print(f"Restored edit saved: {output}")
            print(f"Restore method: {evidence['method']}")
            print(f"Restore bbox: {evidence['bbox']}")
            return 0

        if args.command == "run":
            output, _ = composite_paths(
                args.original,
                args.edited,
                args.output,
                **_mask_kwargs(args),
            )
            metrics = verify_paths(
                args.original,
                output,
                **_mask_kwargs(args),
            )
            json_output = write_json(metrics, args.json_output)
            report_output = write_markdown(metrics, args.report_output)
            print(f"Composite saved: {output}")
            print(f"Metrics saved: {json_output}")
            print(f"Report saved: {report_output}")
            print("Strict zero-difference: PASS")
            return 0

        if args.command == "pipeline":
            output, metrics = run_pipeline(
                **_pipeline_kwargs(args),
                output_path=args.output,
                json_path=args.json_output,
                report_path=args.report_output,
                heatmap_path=args.heatmap,
                quality_json_path=args.quality_json,
                quality_report_path=args.quality_report,
                boundary_overlay_path=args.boundary_overlay,
            )
            print(f"Composite saved: {output}")
            print(f"Metrics saved: {args.json_output}")
            print(f"Report saved: {args.report_output}")
            print(f"Heatmap saved: {args.heatmap}")
            print(
                "Strict zero-difference: "
                + ("PASS" if metrics["strict_zero_difference"]["passed"] else "FAIL")
            )
            if args.quality_gate:
                status = metrics["quality_gate"]["quality_status"]
                print(f"Quality gate: {status}")
                return _quality_exit_code(status)
            return 0

        if args.command == "benchmark":
            artifacts = run_benchmark(
                **_pipeline_kwargs(args),
                output_dir=args.output_dir,
                prompt_only_path=args.prompt_only,
            )
            print(f"Benchmark saved: {Path(args.output_dir)}")
            for name, path in artifacts.items():
                print(f"{name}: {path}")
            if args.quality_gate:
                quality = read_json(artifacts["quality"])
                status = quality["quality_status"]
                print(f"Quality gate: {status}")
                return _quality_exit_code(status)
            return 0

        parser.error(f"Unknown command: {args.command}")
    except (CompositeError, MaskError, VerificationError, OSError, ValueError) as exc:
        print(f"color-lock: error: {exc}", file=sys.stderr)
        return 1
    return 1

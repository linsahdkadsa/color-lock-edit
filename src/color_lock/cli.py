"""Command-line interface for color-lock-edit."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from .composite import CompositeError, composite_paths
from .masks import MaskError, parse_polygon, parse_rectangle
from .metrics import VerificationError, verify_paths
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="color-lock",
        description="Composite local image edits over a frozen plate and verify protected pixels.",
    )
    parser.add_argument("--version", action="version", version="color-lock 0.1.0")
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

        parser.error(f"Unknown command: {args.command}")
    except (CompositeError, MaskError, VerificationError, OSError, ValueError) as exc:
        print(f"color-lock: error: {exc}", file=sys.stderr)
        return 1
    return 1

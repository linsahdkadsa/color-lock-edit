from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from color_lock.cli import main


def test_run_command_creates_composite_metrics_and_report(png_pair, tmp_path: Path):
    original, edited = png_pair
    result = tmp_path / "result.png"
    metrics = tmp_path / "metrics.json"
    report = tmp_path / "REPORT.md"
    code = main(
        [
            "run",
            "--original",
            str(original),
            "--edited",
            str(edited),
            "--rect",
            "3,2,8,6",
            "--mask-mode",
            "edit",
            "--output",
            str(result),
            "--json",
            str(metrics),
            "--report",
            str(report),
        ]
    )
    assert code == 0
    assert result.exists() and metrics.exists() and report.exists()
    data = json.loads(metrics.read_text(encoding="utf-8"))
    assert data["strict_zero_difference"]["passed"] is True
    assert "Strict zero-difference result: PASS" in report.read_text(encoding="utf-8")


def test_verify_strict_returns_two_for_pollution(png_pair, tmp_path: Path):
    original_path, _ = png_pair
    polluted_values = np.asarray(Image.open(original_path)).copy()
    polluted_values[0, 0, 0] += 5
    polluted = tmp_path / "polluted.png"
    Image.fromarray(polluted_values).save(polluted)
    metrics = tmp_path / "failed.json"
    code = main(
        [
            "verify",
            "--original",
            str(original_path),
            "--result",
            str(polluted),
            "--rect",
            "3,2,8,6",
            "--json",
            str(metrics),
            "--strict",
        ]
    )
    assert code == 2
    data = json.loads(metrics.read_text(encoding="utf-8"))
    assert data["strict_zero_difference"]["passed"] is False


def test_report_command_renders_existing_metrics(png_pair, tmp_path: Path):
    original_path, _ = png_pair
    metrics = tmp_path / "metrics.json"
    report = tmp_path / "REPORT.md"
    verify_code = main(
        [
            "verify",
            "--original",
            str(original_path),
            "--result",
            str(original_path),
            "--rect",
            "3,2,8,6",
            "--json",
            str(metrics),
        ]
    )
    report_code = main(
        [
            "report",
            "--metrics",
            str(metrics),
            "--output",
            str(report),
        ]
    )
    assert verify_code == 0
    assert report_code == 0
    assert "Strict zero-difference result: PASS" in report.read_text(encoding="utf-8")

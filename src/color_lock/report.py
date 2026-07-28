"""Write machine-readable metrics and a compact Markdown report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(metrics: dict[str, Any], output: str | Path) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def markdown_report(metrics: dict[str, Any]) -> str:
    image = metrics["image"]
    regions = metrics["regions"]
    protected = metrics["protected_metrics"]
    strict = metrics["strict_zero_difference"]
    status = "PASS" if strict["passed"] else "FAIL"
    maximum = protected["max_difference"]
    if maximum is None:
        maximum_text = "None"
    else:
        maximum_text = (
            f"({maximum['x']}, {maximum['y']}) channel {maximum['channel']}: "
            f"{maximum['original_value']} → {maximum['result_value']} "
            f"(abs {maximum['absolute_difference']})"
        )
    return f"""# Color Lock Verification Report

**Strict zero-difference result: {status}**

## Image

- Size: {image['width']}×{image['height']}
- Mode: {image['mode']}
- Schema version: {metrics['schema_version']}

## Regions

- Edit influence: {regions['edit_influence_pct']:.6f}% ({regions['edit_influence_pixels']} pixels)
- Protected: {regions['protected_pct']:.6f}% ({regions['protected_pixels']} pixels)

## Protected-region metrics

| Metric | Value |
|---|---:|
| Changed pixels | {protected['changed_pixels']} |
| Changed pixels (%) | {protected['changed_pixels_pct']:.9f}% |
| Max RGB channel difference > 3/255 | {protected['max_rgb_channel_gt3_pct']:.9f}% |
| Mean absolute RGB-channel difference | {protected['mean_abs_rgb_channel_difference']:.9f} |
| Mean-color ΔE76 | {protected['mean_color_delta_e76']:.9f} |
| ΔL* | {protected['delta_l']:+.9f} |
| Δa* | {protected['delta_a']:+.9f} |
| Δb* | {protected['delta_b']:+.9f} |

Maximum protected difference: {maximum_text}

## Interpretation

A pass means every decoded RGB/RGBA pixel outside the effective edit influence
mask is identical to the decoded original plate. It does not claim that pixels
inside the edit influence are color-locked or that the mask is semantically
complete.
"""


def write_markdown(metrics: dict[str, Any], output: str | Path) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown_report(metrics), encoding="utf-8")
    return path

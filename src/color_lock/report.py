"""Write machine-readable metrics and Markdown verification reports."""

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


def _pipeline_sections(metrics: dict[str, Any]) -> str:
    if "pipeline_schema_version" not in metrics:
        return ""
    zones = metrics["zones"]
    seam = metrics["seam_metrics"]
    registration = metrics["registration"]
    match = metrics["color_match"]
    anomaly = seam["max_anomaly"]
    anomaly_text = (
        "None"
        if anomaly is None
        else (
            f"({anomaly['x']}, {anomaly['y']}), "
            f"Delta E76 {anomaly['delta_e76']:.6f}"
        )
    )
    return f"""
## Pipeline diagnostics

- Pipeline schema: {metrics['pipeline_schema_version']}
- Registration: `{registration['method']}`
- Registration gradient correlation: {registration['gradient_correlation_score']:.9f}
- Registration threshold: {'PASS' if registration['passed'] else 'FAIL'}
- Color match: `{match['mode']}`
- Applied shift: {match['shift']}
- Protected histogram L1 difference: {metrics['protected_histogram_l1']:.9f}

## Explicit zones

| Zone | Pixels | Coverage |
|---|---:|---:|
| Object | {zones['object_pixels']} | {zones['object_pct']:.6f}% |
| Interaction outside object | {zones['interaction_pixels']} | {zones['interaction_pct']:.6f}% |
| Protected | {zones['protected_pixels']} | {zones['protected_pct']:.6f}% |

## Seam-ring diagnostics

| Metric | Value |
|---|---:|
| Pixels | {seam['pixels']} |
| Mean Delta E76 | {seam['mean_delta_e76']:.9f} |
| P95 Delta E76 | {seam['p95_delta_e76']:.9f} |
| Maximum Delta E76 | {seam['max_delta_e76']:.9f} |
| Mean Delta L* | {seam['mean_delta_l']:+.9f} |
| Mean Delta a* | {seam['mean_delta_a']:+.9f} |
| Mean Delta b* | {seam['mean_delta_b']:+.9f} |

Maximum seam anomaly: {anomaly_text}

Difference heatmap: `{metrics['artifacts']['difference_heatmap']}`

The seam values measure change against original pixels in a boundary ring.
They are diagnostics, not a universal perceptual quality score: object removal
can legitimately replace large values inside the ring.
"""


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
            f"{maximum['original_value']} -> {maximum['result_value']} "
            f"(abs {maximum['absolute_difference']})"
        )
    return f"""# Color Lock Verification Report

**Strict zero-difference result: {status}**

## Image

- Size: {image['width']}x{image['height']}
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
| Mean-color Delta E76 | {protected['mean_color_delta_e76']:.9f} |
| Delta L* | {protected['delta_l']:+.9f} |
| Delta a* | {protected['delta_a']:+.9f} |
| Delta b* | {protected['delta_b']:+.9f} |

Maximum protected difference: {maximum_text}
{_pipeline_sections(metrics)}

## Interpretation

A pass means every decoded RGB/RGBA pixel outside the effective edit influence
mask is identical to the decoded original plate. It does not claim that pixels
inside the edit influence are color-locked, that a seam is visually natural,
or that the masks are semantically complete.
"""


def write_markdown(metrics: dict[str, Any], output: str | Path) -> Path:
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown_report(metrics), encoding="utf-8")
    return path

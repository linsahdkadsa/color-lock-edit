# Methodology

## Two separate questions

The pipeline never treats one metric as proof of everything:

1. **Invariant**: did any protected decoded pixel change?
2. **Integration**: does the generated region meet the original naturally?

The first can be answered deterministically. The second is measured through
registration and seam diagnostics but still requires visual review.

## Explicit zones

An object mask and interaction mask are combined by per-pixel maximum. A
protect mask, when supplied, must not overlap either editable zone. Effective
alpha zero defines the protected region.

Soft interaction values implement the transition. If the mask contains such
values, they define the seam measurement band. A hard mask uses a
morphological boundary ring.

## Crop and registration

`crop_context` derives a bounding box only from an explicit mask and adds
bounded padding. It does not infer the semantic target.

`crop-prepare` writes the crop, crop-relative object/interaction masks, and a
manifest containing original size, mode, bbox, crop size, and padding.
`crop-restore` requires that manifest. Exact-size crops paste directly;
dimension-only changes require an explicit opt-in and a near-equal aspect
ratio. The saved restoration sidecar makes the coordinate method auditable.

The crop package also writes:

- a clean protect mask;
- a visual guide with red object and cyan interaction zones;
- JSON evidence with crop-relative and normalized zone coordinates.

The guide is never composited into the result and is not a trusted model mask.
It can be supplied as a separately labeled reference to editors that accept
multiple inputs. A model may still ignore it, so registration, frozen-plate
compositing, and quality gates remain mandatory.

Registration accepts:

- identity for equal-size images;
- exact patch insertion for an explicitly supplied destination box;
- explicitly opted-in full-frame resizing.

A luminance-gradient correlation over the protected reference region detects
large layout disagreement while remaining less sensitive than RGB comparison
to a global color shift. It is a diagnostic, not a general image registration
algorithm.

## Local color matching

Color statistics are estimated only from a narrow protected ring outside the
edit influence. The correction may use RGB means, Lab means, or L* only.
Shifts are bounded, and an alpha mask controls where the correction applies.

For object insertion, interaction-only scope avoids recoloring the new object.
For removal, all-scope may be useful because the former object region becomes
new background.

## Integer compositing

Each channel is blended as:

```text
result = (original * (255 - alpha) + edited * alpha + 127) // 255
```

Pixels with alpha zero are explicitly overwritten with original decoded
values. The PNG is saved, reloaded, and verified again.

## Protected metrics

Protected RGB/RGBA values are compared directly. Strict pass requires:

- zero changed pixels;
- zero mean absolute RGB-channel difference;
- zero mean-color Delta E76.

For RGBA, an alpha-only protected change also fails.

## Seam diagnostics

Original and final RGB pixels are converted from sRGB to CIE Lab with a D65
white point. The seam band reports per-pixel Delta E76 mean, P95, maximum, and
mean component shifts.

These values measure change against the original, not semantic correctness.
Large differences can be legitimate when a boundary band includes removed
content. Always inspect the final image and heatmap.

## Boundary discontinuity diagnostics

The quality gate also measures adjacent pixel pairs that cross the object,
interaction, and combined edit boundaries. It compares the result's L* change
field with the original and reports:

- mean, P95, and maximum boundary change jumps;
- mean, P95, and maximum excess gradient over the original;
- the longest continuous horizontal or vertical anomalous run;
- the maximum anomaly position.

The overlay draws the combined edit boundary in cyan, the object boundary in
yellow, and changes over the configured L* threshold in red. Straight-run
detection is useful for rectangular patch artifacts, but it can also flag a
legitimate long edge. It therefore produces REVIEW rather than claiming a
semantic failure.

## Candidate selection and quality states

The no-match plate composite is the baseline. Local matching is selected only
when it does not worsen seam mean Delta E76, seam P95 Delta E76, or boundary
change P95 beyond a small numeric tolerance. Otherwise the pipeline records
the rejection reasons and falls back to the baseline.

- `PASS`: measured registration, protected pixels, seam, and boundary gates
  pass.
- `REVIEW`: protected pixels are safe, but a seam or boundary needs human
  inspection.
- `FAIL`: registration or protected-pixel evidence is unsafe.

Invalid, empty, conflicting, or mismatched masks remain input errors. A
quality status is evidence for the measured gates, not proof of semantic
correctness.

## Heatmap

The heatmap visualizes per-pixel Delta E76. Exact zero pixels are black.
Positive differences are scaled by the image's 95th percentile so local
changes remain visible without claiming a fixed perceptual threshold.

## Reproducible public validation

Public tests use generated arrays and shapes. They cover the legacy workflow,
three-zone masks, RGB/RGBA, bounded matching, registration failures, saved PNG
verification, heatmaps, stable JSON, and end-to-end benchmark commands.
Quality-gate tests additionally cover boundary anomalies, candidate fallback,
PASS/REVIEW/FAIL decisions, RGB/RGBA, and saved-PNG re-verification.

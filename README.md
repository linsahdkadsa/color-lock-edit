# color-lock-edit

Model-agnostic orchestration, deterministic pixel protection, and measurable
seam diagnostics for local AI image edits.

Generative editors commonly re-encode or regenerate the whole frame even when
the request names one object. A prompt such as "keep the background color
unchanged" is a semantic preference. It is not a pixel constraint.

`color-lock-edit` separates the two:

- a **prompt constraint** asks the model to preserve something;
- a **pixel constraint** copies decoded pixels from the original plate and
  verifies that they are identical after the PNG is saved and reloaded.

Version 0.2 added a model-independent pipeline for raw AI edits, explicit
object/interaction/protect zones, bounded local color matching, registration
diagnostics, seam-ring measurements, heatmaps, and A/B benchmark bundles.

Version 0.3-alpha1 adds a fail-closed quality gate. It compares the no-match
and locally matched candidates, keeps color matching only when seam mean,
seam P95, and boundary discontinuity do not worsen, and labels the result
`PASS`, `REVIEW`, or `FAIL`.

Version 0.3-alpha2 adds a provider-independent local-crop package and explicit
coordinate restoration. It also documents a tested prompt contract for
object containment, local rendering match, and crop-border invariants. Prompt
wording remains a soft constraint; the plate composite is the hard lock.

Version 0.3-alpha3 adds a visual mask guide and machine-readable crop context.
Editors that accept multiple image references can receive the clean crop as
the edit target and the guide as a spatial-only reference. This helps the
model distinguish full object replacement from interaction-only pixels.

## What it does

- Preserves the original `composite`, `verify`, `report`, and `run` commands.
- Accepts RGB and RGBA PNG images.
- Accepts grayscale, rectangle, and polygon masks in the legacy workflow.
- Accepts separate object, interaction, and protect masks in the pipeline.
- Registers same-size edits, exact edited crops, or explicitly opted-in
  full-frame resizes.
- Prepares local edit crops with object/interaction masks and a coordinate
  manifest, then restores model output without guessing its placement.
- Writes `crop-guide.png`, `crop-protect-mask.png`, and `crop-context.json` so
  an external editor can be told exactly where object and interaction effects
  belong.
- Uses only a local boundary reference for optional RGB, luminance, or Lab
  matching.
- Composites over a frozen original plate.
- Saves and reloads the PNG before final verification.
- Proves decoded protected pixels are unchanged.
- Reports seam mean/P95/maximum Delta E76, Delta L*, Delta a*, and Delta b*.
- Writes JSON, Markdown, and a perceptual-difference heatmap.
- Creates no-match versus color-matched benchmark bundles.
- Detects measurable straight or hard mask-boundary discontinuities.
- Automatically falls back when local color matching worsens a candidate.
- Emits machine-readable quality decisions without claiming semantic proof.

It does not generate images, infer correct masks, automatically align arbitrary
compositions, or promise that pixels inside the edit influence stay unchanged.

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/linsahdkadsa/color-lock-edit.git
cd color-lock-edit
python -m venv .venv
python -m pip install -e ".[dev]"
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\color-lock.exe --version
```

## Quick start: deterministic legacy workflow

Generate the copyright-safe example:

```bash
python examples/synthetic-product/generate_example.py
```

Then run:

```bash
color-lock run \
  --original examples/synthetic-product/original.png \
  --edited examples/synthetic-product/edited.png \
  --mask examples/synthetic-product/edit-mask.png \
  --mask-mode edit \
  --output examples/synthetic-product/result.png \
  --json examples/synthetic-product/metrics.json \
  --report examples/synthetic-product/REPORT.md
```

## AI edit pipeline

The pipeline receives an already-produced AI edit. The core package does not
upload images or call a model.

```bash
color-lock pipeline \
  --original original.png \
  --edited raw-ai-edit.png \
  --object-mask object-mask.png \
  --interaction-mask interaction-mask.png \
  --protect-mask protect-mask.png \
  --color-match lab \
  --color-match-scope interaction \
  --max-color-shift 8 \
  --quality-gate \
  --output result.png \
  --json metrics.json \
  --report REPORT.md \
  --heatmap difference.png
```

With `--quality-gate`, the output directory also receives `quality.json`,
`QUALITY_REPORT.md`, and `boundary-overlay.png`. The CLI exits with `0` for
`PASS`, `3` for `REVIEW`, and `2` for `FAIL`. Diagnostic artifacts are still
written for REVIEW and FAIL so the decision remains auditable.

Use `--color-match-scope interaction` for inserting or replacing a colored
object so that the correction does not recolor its interior. For object
removal, the object region becomes generated background, so
`--color-match-scope all` can be appropriate.

### Size and registration

The safe defaults do not resize.

- Same-size full frame: identity registration.
- Exact generated crop: provide `--edited-bbox x0,y0,x1,y1`; the crop size must
  exactly equal the destination box.
- Mismatched full frame: fails unless `--allow-full-frame-resize` is explicitly
  provided. The report records `explicit_full_frame_resize`, original/target
  sizes, and the protected-region gradient correlation.
- `--min-registration-score` makes low-correlation registration fail instead
  of producing a misleading result.

Explicit resizing is a documented fallback, not a claim of geometric
equivalence. Crop generation is preferred.

### Local crop generation

Prepare a provider-independent package before calling an image editor:

```bash
color-lock crop-prepare \
  --original original.png \
  --object-mask object-mask.png \
  --interaction-mask interaction-mask.png \
  --protect-mask protect-mask.png \
  --padding 96 \
  --output-dir crop-package
```

The package contains:

- `crop-input.png`: the clean model edit target;
- object, interaction, edit, and protect crop masks;
- `crop-guide.png`: red object zone plus cyan interaction-only zone;
- `crop-context.json`: crop-relative bboxes, normalized coordinates, coverage,
  legend, and prompt constraints;
- `crop-manifest.json`: original coordinates required for restoration.

When the editor accepts multiple image references, pass `crop-input.png` as
the only edit target and `crop-guide.png` as a spatial guide. Explicitly tell
the model never to render the guide tint, outlines, legend, or text. If the
editor cannot accept a guide, use the clean crop alone. Never substitute the
guide for the edit target.

Restore the returned clean image to the recorded coordinates:

```bash
color-lock crop-restore \
  --original original.png \
  --generated generated-crop.png \
  --manifest crop-package/crop-manifest.json \
  --allow-crop-resize \
  --output restored-ai-edit.png
```

`--allow-crop-resize` is explicit and accepts only a near-equal aspect ratio;
otherwise restoration fails. The sidecar `restored-ai-edit.restore.json`
records the source size, target crop size, bbox, method, and tolerance.

Use the [prompt contract](docs/PROMPT_CONTRACT.md) to reduce model freedom:
state one local change, contain the object and contact effects, match local
rendering, preserve crop borders, and prohibit global recolor/reframing. Do not
confuse this probabilistic instruction with pixel protection.

## A/B benchmark

```bash
color-lock benchmark \
  --original original.png \
  --edited raw-ai-edit.png \
  --object-mask object-mask.png \
  --interaction-mask interaction-mask.png \
  --protect-mask protect-mask.png \
  --color-match lab \
  --quality-gate \
  --output-dir benchmark-output
```

The bundle includes:

- `original.png`
- `raw-ai-edit.png`
- `registered-ai-edit.png` and `direct-ai-metrics.json`
- `crop-stitch-result.png` (frozen plate, no local match)
- `color-locked-result.png`
- `object-mask.png`, `interaction-mask.png`, `protect-mask.png`
- `difference-heatmap.png`
- `metrics.json`
- `REPORT.md`
- `COMPARISON.md`
- `result.png`, containing the automatically selected candidate
- `quality.json`, `QUALITY_REPORT.md`, and `boundary-overlay.png`

An optional `--prompt-only prompt-only.png` preserves another model result in
the same bundle.

## Zone semantics

Three masks separate different responsibilities:

1. **Object mask**: the inserted, removed, or replaced object. White allows
   full replacement.
2. **Interaction mask**: contact shadow, reflection, light spill, occlusion,
   fog, and soft transition pixels. Grayscale values blend the edit.
3. **Protect mask**: immutable pixels. White must not overlap either editable
   zone.

The effective edit alpha is the maximum of the object and interaction masks.
Pixels whose effective alpha is zero are protected. If an explicit protect
mask is omitted, it is derived from that rule.

A semantically incomplete mask can still pass the pixel invariant while
looking wrong. Mask design remains a human or upstream-tool responsibility.

## Rendering model

The pipeline mirrors controlled compositing:

1. **Frozen beauty plate**: decoded original pixels are immutable.
2. **Object pass**: generated or retouched subject/background fill.
3. **Contact pass**: contact shadow and ambient occlusion.
4. **Interaction pass**: reflections, fog, occlusion, and local light spill.
5. **Explicit matte**: union of every legitimately affected pixel.
6. **Local match**: bounded correction estimated only from a nearby reference.
7. **Invariant check**: every protected pixel must equal the plate.

Color-match generated passes, never the final full frame.

## Metrics

The legacy schema remains `1.0`. Pipeline reports add schema `2.0` fields.

Protected-region strict pass requires:

```text
changed pixel rate = 0
mean absolute RGB-channel difference = 0
mean-color Delta E76 = 0
```

Pipeline diagnostics also report:

- object, interaction, and protected coverage;
- registration method, source/target size, and gradient correlation;
- local color-match mode and bounded shift;
- seam mean, P95, and maximum Delta E76;
- seam mean Delta L*, Delta a*, and Delta b*;
- protected RGB histogram L1 difference;
- maximum seam anomaly and heatmap path.

Quality-gate diagnostics additionally report:

- selected and rejected candidates;
- candidate rejection reasons;
- object, interaction, and edit-boundary luminance jumps;
- excess gradient mean/P95/maximum relative to the original;
- the longest straight anomalous boundary run;
- PASS/REVIEW/FAIL reasons and thresholds.

Boundary metrics catch measurable transition risks; they do not understand
whether a new contour is semantically correct.

Seam Delta E measures change relative to the original in the explicit
transition band. It is a useful A/B diagnostic, not a universal visual-quality
score: removing an object can legitimately create large differences.

## Prior art and related projects

- [ComfyUI-Inpaint-CropAndStitch](https://github.com/lquesada/ComfyUI-Inpaint-CropAndStitch)
  crops masked context and stitches an inpainted result back into the source.
  It is the closest related mechanism. This project independently adds a
  standalone CLI, strict decoded-pixel evidence, explicit multi-zone masks,
  registration reporting, Delta E diagnostics, and machine-readable reports.
- [Krita AI Diffusion](https://github.com/Acly/krita-ai-diffusion) provides a
  mature editor-integrated selection and inpainting workflow.
- [IOPaint](https://github.com/Sanster/IOPaint) focuses on interactive object
  removal and replacement.

Those projects help validate the workflow and user need. Their code is not
copied. In particular, GPL code must not be incorporated into this MIT
repository.

## Claims and limitations

This project can claim:

- protected pixels can be deterministically copied from the original plate;
- the tool can verify whether an AI edit polluted protected pixels;
- it can measure local boundary color/lightness differences;
- bounded local matching can reduce measured transition drift in suitable
  cases.

It cannot claim:

- every AI model drifts by the same amount;
- every edit becomes color-stable automatically;
- editable pixels keep their original color;
- the correct shadow/reflection region is discovered automatically;
- arbitrary composition changes can be reliably registered;
- a strict pixel pass proves visual quality.

See [claims and limitations](docs/CLAIMS_AND_LIMITATIONS.md).

## Codex Skill

The thin adapter lives at `skills/color-lock/`. Install it from:

```text
https://github.com/linsahdkadsa/color-lock-edit/tree/main/skills/color-lock
```

The Skill discovers explicit image and mask inputs and delegates all
deterministic work to this CLI. It does not reimplement algorithms or call an
image generator.

## Development

```bash
python -m pytest
```

All public tests and example images are program-generated. Private or
license-uncertain experiments belong under `local-data/` or `local-results/`,
both ignored by Git.

See [methodology](docs/METHODOLOGY.md) and
[contributing](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).

---
name: color-lock
description: Deterministically composite local PNG image edits over an original plate, optionally apply bounded local color matching, and verify decoded protected pixels plus seam diagnostics. Use for preserving background/product colors, accepting an external AI edit, auditing unintended changes, or creating JSON/Markdown/heatmap evidence. Requires explicit masks and does not generate images or infer semantic regions.
---

# Color Lock

Use the installed `color-lock` CLI as a thin adapter. Do not reimplement its
compositing, registration, color matching, or metrics in ad hoc scripts.

## Resolve the CLI

Use the first available command:

1. `color-lock`;
2. project-local `.venv/Scripts/color-lock.exe` on Windows;
3. project-local `.venv/bin/color-lock` on macOS or Linux;
4. `python -m color_lock` from an environment where the package is installed.

## Choose the workflow

Use the legacy `run` command for one same-size edit/protect mask.

Use `pipeline` when the user supplies:

- an original PNG;
- a raw AI-edited PNG or exact edited crop;
- an object mask;
- optionally an interaction mask and explicit protect mask.

Use `benchmark` when the user requests a no-match versus local-match A/B
comparison.

Use `crop-prepare` before an external AI editing step when the user wants to
reduce full-frame regeneration. Use `crop-restore` after that editor returns a
PNG. The model call remains separate from this Skill's deterministic core.

## Crop-first AI edit workflow

1. Resolve the original and explicit object/interaction/protect masks.
2. Run `crop-prepare` with enough padding to include local context.
3. Keep `crop-manifest.json` local. Provide the editor only the crop it needs.
   If the editor accepts multiple image references, provide `crop-input.png`
   as the only edit target and `crop-guide.png` as a spatial-only reference.
   Never use the guide as the output source or appearance reference.
4. Build the edit request with this soft prompt contract:
   - identify a precise local add/remove/replace use case;
   - request one positive change and its local placement;
   - contain the complete object, shadow, reflection, and light spill;
   - match the crop's exposure, white balance, saturation, light direction,
     perspective, depth, haze, and reflection behavior;
   - preserve named neighbors and unaffected crop borders;
   - prohibit global recolor/relight, reframing, zoom, crop, extra objects,
     altered text, invented text, and watermarks;
   - explain that red means object zone, cyan means interaction-only, and the
     guide tint/outlines/legend must never appear in the output;
   - request the same crop framing and aspect ratio.
5. Run `crop-restore`. Do not enable `--allow-crop-resize` unless the user has
   accepted explicit dimension restoration. Aspect-ratio mismatch must fail.
6. Run `benchmark --quality-gate` with the restored full-frame edit.
7. State clearly that prompt wording reduced model freedom but did not create
   the protected-pixel guarantee.

## Pipeline workflow

1. Discover or ask for the original, raw edit, and explicit masks.
2. If no mask exists, require a user-provided rectangle, polygon, or grayscale
   mask. Do not infer it automatically.
3. Include legitimate shadow, reflection, fog, occlusion, and light spill in
   the interaction influence.
4. Prefer same-size edits or exact crops with `--edited-bbox`.
5. Do not silently resize. Use `--allow-full-frame-resize` only when the user
   has explicitly accepted it, and report the recorded method and score.
6. For object insertion/replacement, prefer
   `--color-match-scope interaction`. For object removal, `all` may be
   appropriate because the object region becomes generated background.
7. Enable the safety gate for user-facing delivery:

```bash
color-lock pipeline \
  --original ORIGINAL.png \
  --edited RAW_EDIT.png \
  --object-mask OBJECT_MASK.png \
  --interaction-mask INTERACTION_MASK.png \
  --protect-mask PROTECT_MASK.png \
  --color-match lab \
  --quality-gate \
  --output RESULT.png \
  --json metrics.json \
  --report REPORT.md \
  --heatmap difference.png
```

8. Read `quality.json`, the verification JSON, and both reports:
   - quality status and reasons;
   - selected candidate and rejection reasons;
   - result/report/heatmap paths;
   - registration method and threshold status;
   - protected coverage and strict pass/fail;
   - seam mean/P95/maximum Delta E76.
9. Treat `REVIEW` as requiring visual inspection. Treat `FAIL` as
   non-deliverable even though diagnostic images were written. Never expand a
   mask silently or claim success.

## Guardrails

- Core processing is local; this Skill does not upload user images.
- This Skill does not call an image generator. A separate image-editing step
  may produce the raw input.
- Prompt constraints cannot provide a hard pixel lock.
- A strict pass does not prove that a mask is complete or a seam is natural.
- Pixels inside editable zones are not guaranteed to preserve color.
- Do not promise automatic shadow/reflection/light-spill discovery.
- Preserve input files and write new outputs.

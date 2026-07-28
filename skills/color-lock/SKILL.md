---
name: color-lock
description: Deterministically composite local PNG image edits over an original plate and verify that decoded RGB/RGBA pixels outside an explicit edit mask are unchanged. Use when a user asks to preserve product colors, lock a background or non-edit region, combine an AI-edited PNG with its original, audit unintended image changes, or produce JSON/Markdown pixel-protection evidence. Requires a user-provided grayscale PNG mask, rectangle, or polygon; it does not infer masks or generate images.
---

# Color Lock

Use the installed `color-lock` CLI. Keep this Skill as a thin orchestration
layer; do not reimplement compositing or metrics in ad hoc scripts.

## Resolve the CLI

Use the first available command:

1. `color-lock`;
2. the project-local `.venv/Scripts/color-lock.exe` on Windows;
3. the project-local `.venv/bin/color-lock` on macOS or Linux;
4. an installed interpreter with `python -m color_lock`.

The project root is two directories above this `SKILL.md`. If none of these
commands is available, tell the user to install the package. Do not copy the
core implementation into the Skill as a fallback.

## Workflow

1. Identify the original PNG and the same-size edited PNG.
2. Identify exactly one edit influence:
   - grayscale PNG mask;
   - rectangle `x0,y0,x1,y1`;
   - polygon `"x1,y1 x2,y2 x3,y3"`.
3. If no edit influence exists, ask the user to provide or confirm one. Do not
   infer it automatically.
4. Confirm whether white describes the editable region (`edit`) or protected
   region (`protect`).
5. Include all legitimate shadows, reflections, fog, occlusion, and local
   light spill in the edit influence.
6. Run the full local pipeline using the resolved CLI command:

```bash
color-lock run \
  --original ORIGINAL.png \
  --edited EDITED.png \
  --mask EDIT-MASK.png \
  --mask-mode edit \
  --output RESULT.png \
  --json metrics.json \
  --report REPORT.md
```

Use `--rect`, `--polygon`, or `--feather` when the confirmed input requires
them. Do not combine multiple mask sources in one command.

7. Read the JSON result. Report the composite path, report path, protected
   coverage, and strict pass/fail.
8. If verification fails, report the maximum changed location and value. Do
   not silently expand the mask or claim success.

## Guardrails

- Process files locally. Do not upload user images to an external service.
- Do not call an image generator on behalf of this Skill.
- Reject non-PNG inputs and size/mode mismatches instead of silently
  converting or resizing.
- State that prompt constraints cannot provide a hard pixel lock.
- State that a passing report does not prove the mask is semantically complete
  or that pixels inside the influence are color-locked.
- Do not promise automatic handling of shadows, reflections, or light spill.
- Preserve the user's input files. Write new outputs unless replacement is
  explicitly requested.

## Common requests

- "Keep the product exactly unchanged while accepting this background edit."
- "Composite this AI edit and prove the rest of the image did not move."
- "Verify whether the protected region of these PNGs is pixel-identical."
- "Use a polygon around the edited object and create a color-lock report."

# Claims and limitations

## Supported claims

- Given decoded PNG images and explicit editable zones, the compositor can
  deterministically copy original pixels outside those zones.
- The verifier can prove whether protected decoded RGB/RGBA pixels changed.
- Registration method, sizes, and reference correlation can be recorded.
- Local boundary Delta E and Lab component changes can be measured.
- A bounded local correction can reduce measured color drift in suitable
  edits.
- The quality gate can reject a color-matched candidate when measured seam or
  boundary diagnostics worsen.
- The CLI can fail closed on low registration scores or non-zero protected
  differences.
- Prompt wording alone is not a hard pixel constraint.
- The crop package can describe explicit zones through masks, a visual guide,
  and machine-readable crop-relative coordinates.

## Unsupported claims

- Every image-generation model produces the same amount or kind of drift.
- All AI edits become color-stable automatically.
- The project automatically discovers correct object, shadow, reflection, or
  light-spill masks.
- Pixels inside editable zones retain their original colors.
- A zero protected difference proves that an edit is visually correct.
- Seam Delta E is a universal perceptual-quality score.
- Boundary jump metrics can determine whether every generated contour is
  semantically correct.
- PASS means no human review is ever needed.
- Arbitrary composition changes can be aligned by the built-in registration.
- Explicit full-frame resizing proves geometric equivalence.
- Every image editor will obey the visual mask guide.
- JPEG files can be round-tripped with a decoded zero-difference guarantee.
- GPL implementation code from related projects is included in this MIT
  repository.

## Human responsibility

The user or an upstream tool must decide which shadows, reflections, fog,
occlusions, displaced objects, and light-spill pixels legitimately belong to
the edit. An incomplete mask can pass the protected invariant while producing
missing interactions or obvious seams.

## Registration interpretation

Gradient correlation is evidence about protected structural similarity. It is
not feature matching, optical flow, or homography estimation. Low scores
should fail when a meaningful threshold is requested.

## Research scope

The motivating experiments are finite and do not support universal claims
about all models. Public automated tests use copyright-safe synthetic data.
License-uncertain user experiments are excluded from version control.

## Security and privacy

The core package performs local file processing and does not upload images.
Any separate model provider or Codex image-editing step has its own privacy and
service terms and must be evaluated independently.

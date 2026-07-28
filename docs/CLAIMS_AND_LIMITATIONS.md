# Claims and limitations

## Supported claims

- Given same-size decoded PNG images and an explicit edit influence, the
  compositor can deterministically copy original pixels outside that influence.
- The verifier can measure whether protected decoded RGB/RGBA pixels changed.
- Prompt wording alone is not a hard pixel constraint.
- An original-plate workflow can separate generated content from protected
  pixels.

## Unsupported claims

- Every image-generation model produces the same amount or type of drift.
- This project automatically discovers a correct edit influence.
- Pixels inside the edit influence retain original colors.
- A zero protected difference proves that an edit is visually correct.
- A mask is complete merely because verification passes.
- JPEG files can be round-tripped with a decoded zero-difference guarantee.
- A prompt can replace an explicit matte.

## Human responsibility

The user must decide which shadows, reflections, fog, occlusions, displaced
objects, and light-spill pixels legitimately belong to the edit. An incomplete
mask can produce a technically passing result with visibly missing
interactions.

## Research scope

The motivating experiments used a limited number of images and one available
generation workflow without exposed fixed seeds. They support the engineering
need for deterministic protection, not universal statistical claims about all
models or images.

## Security and privacy

The core package performs local file processing and does not upload images.
Review any separate image-generation tool independently before giving it
sensitive assets.

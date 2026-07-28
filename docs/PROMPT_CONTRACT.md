# Prompt contract for local AI edits

Prompt wording can reduce unnecessary regeneration, but it cannot provide a
pixel guarantee. Use this contract together with `crop-prepare`,
`crop-restore`, frozen-plate compositing, and `--quality-gate`.

## Recommended structure

Write the edit prompt in this order:

1. **Use case**: say that this is a precise local object edit, removal, or
   replacement.
2. **Canvas contract**: say that the input is a local crop from a larger image
   and request the same framing and aspect ratio.
3. **Single positive change**: name the one object/action and its exact local
   placement.
4. **Containment**: keep the complete object, contact shadow, reflection, and
   light spill inside the described editable area.
5. **Local rendering match**: name the existing illumination direction,
   exposure, white balance, saturation, perspective, depth, shadow softness,
   haze, and reflection strength that matter in this crop.
6. **Border invariants**: identify structures and crop borders that must remain
   stable. If the target touches a border, allow changes only to target pixels
   on that border.
7. **Failure exclusions**: no global recolor, global relight, reframing, zoom,
   crop, extra subjects, invented text, or watermark.

If the editor accepts a second reference image, use `crop-guide.png` as a
spatial-only reference:

- Image 1 is the clean edit target.
- Image 2 is a guide, never an appearance reference.
- Red is the object zone.
- Cyan is interaction-only: shadow, reflection, light spill, and blending.
- Untinted structures should remain visually stable.
- The output must not contain the guide tint, outlines, legend, or labels.

## Template

```text
Use case: precise [object edit | object removal | object replacement].
This image is a local crop from a larger [scene type].

[Add/remove/replace] [one explicit target] [at/in explicit local position].
Keep [the complete target and legitimate contact effects] inside [editable
area description].

Match the existing [light direction], exposure, white balance, saturation,
perspective, depth of field, shadow softness, and reflection/haze behavior.
Preserve [named neighboring structures] and all unaffected crop borders.
Change only [target plus minimal interaction pixels].

Do not globally recolor or relight, reframe, zoom, crop, add extra subjects,
alter existing text, add text, or add a watermark. Return the same crop
framing and aspect ratio.
```

## Why this is stronger than “keep colors unchanged”

“Keep colors unchanged” is underspecified. A generative editor may interpret
it as a visual preference while still resynthesizing the canvas. The contract
reduces degrees of freedom:

- a smaller crop limits distant content available for rewriting;
- object containment reduces mask overflow;
- local rendering attributes tell the model what must be matched;
- border invariants make the eventual stitch boundary explicit;
- negative exclusions prevent common composition changes.

The request is still probabilistic. Models can ignore it, return a different
pixel size, or rewrite protected pixels inside the crop.

## Safe workflow

```bash
color-lock crop-prepare \
  --original original.png \
  --object-mask object-mask.png \
  --interaction-mask interaction-mask.png \
  --protect-mask protect-mask.png \
  --padding 96 \
  --output-dir crop-package
```

Send `crop-package/crop-input.png` to the editor with the prompt contract.
When multiple image references are supported, also send
`crop-package/crop-guide.png`, clearly labeled as a spatial-only guide. Keep
`crop-manifest.json` locally.

If the returned PNG has the exact crop size:

```bash
color-lock crop-restore \
  --original original.png \
  --generated generated-crop.png \
  --manifest crop-package/crop-manifest.json \
  --output restored-ai-edit.png
```

If only the pixel dimensions differ but the aspect ratio is within the
configured tolerance, opt in explicitly:

```bash
color-lock crop-restore \
  --original original.png \
  --generated generated-crop.png \
  --manifest crop-package/crop-manifest.json \
  --allow-crop-resize \
  --output restored-ai-edit.png
```

An aspect-ratio mismatch fails instead of guessing a crop or stretching the
image. Run `benchmark --quality-gate` after restoration.

## Interpreting prompt experiments

Compare at least:

- the original full-frame prompt result;
- an optimized full-frame prompt result;
- the optimized local-crop result;
- the final frozen-plate composite.

If the optimized full-frame result still fails registration while the crop
passes, the improvement comes mainly from spatial constraint, not wording
alone. If the raw crop rewrites protected pixels but the final composite
passes, the hard guarantee comes from compositing, not the prompt.

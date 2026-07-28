# Methodology

## Objective

Verify a narrow invariant: decoded pixels outside an explicit local edit
influence must be identical to the decoded original PNG.

The method separates two questions:

1. Is the edit mask semantically complete?
2. Given that mask, did the compositor preserve every protected pixel?

`color-lock-edit` answers the second question deterministically. A human or
another upstream tool remains responsible for the first.

## Effective edit influence

The input mask is normalized to an 8-bit edit alpha:

- edit mode uses the mask directly;
- protect mode subtracts it from 255;
- optional feathering blurs the normalized edit alpha.

Pixels with effective alpha greater than zero are edit-influence pixels.
Pixels with effective alpha equal to zero are protected pixels.

This definition prevents soft-mask edges from being incorrectly scored as
protected.

## Integer compositing

Each channel is blended as:

```text
result = (original × (255 - alpha) + edited × alpha + 127) // 255
```

Pixels with alpha zero are explicitly overwritten with the original values.
The saved PNG is reloaded, then verified again.

## Color metrics

RGB values are interpreted as sRGB and converted to CIE Lab using a D65 white
point. `mean_color_delta_e76` is the Euclidean distance between the mean Lab
color of the original protected region and the mean Lab color of the result
protected region.

This scene-mean color metric detects global tone drift. It does not measure
structural similarity. The pixel-change and mean absolute RGB metrics detect
texture, geometry, resampling, and alpha changes.

## PNG and decoded-pixel scope

The guarantee concerns decoded RGB/RGBA pixels, not byte-identical PNG files.
PNG encoders may use different chunk order or compression while decoding to
the same pixels.

JPEG output is outside scope because lossy encoding can alter protected pixels
even when the in-memory composite was exact.

## Reproducible validation

Public tests use program-generated synthetic images. They cover:

- rectangle, polygon, grayscale, edit, and protect masks;
- hard and feathered alpha;
- RGB and RGBA;
- size mismatch rejection;
- exact protected compositing;
- deliberate protected-pixel pollution;
- stable JSON fields;
- end-to-end CLI operation.

# color-lock-edit

Deterministic pixel protection and verification for local AI image edits.

Generative image editing commonly re-encodes the whole frame. A prompt such as
"do not change the background color" is a semantic preference, not a pixel
constraint. `color-lock-edit` treats the decoded original image as a frozen
beauty plate, accepts edited pixels only inside an explicit mask, and verifies
that every protected RGB/RGBA pixel is unchanged.

## What it does

- Composites a same-size edited PNG over an original PNG.
- Accepts grayscale PNG, rectangle, or polygon masks.
- Supports masks that describe either the edit or protected region.
- Supports RGB and RGBA images.
- Optionally feathers the effective edit alpha.
- Saves PNG and reloads it before final verification.
- Reports protected-region pixel changes, RGB difference, mean-color CIE76,
  and Lab component shifts.
- Fails explicitly instead of silently resizing images.

It does not generate images, infer masks, remove backgrounds, or promise that
pixels inside the edit influence are color-locked.

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/linsahdkadsa/color-lock-edit.git
cd color-lock-edit
python -m venv .venv
python -m pip install -e ".[dev]"
```

Activate the virtual environment using the command appropriate for your shell,
or prefix the commands below with the environment's Python executable.

## Quick start

Generate the copyright-safe example assets:

```bash
python examples/synthetic-product/generate_example.py
```

Run the complete pipeline:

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

The multiline examples use POSIX shell continuation. In PowerShell, put the
command on one line or replace each trailing `\` with a backtick.

The synthetic edited image intentionally contains a global color shift. The
result accepts its local masked prop but copies decoded original pixels
everywhere else.

## Commands

### Composite

```bash
color-lock composite \
  --original original.png \
  --edited edited.png \
  --mask edit-mask.png \
  --mask-mode edit \
  --output result.png
```

### Verify

```bash
color-lock verify \
  --original original.png \
  --result result.png \
  --mask edit-mask.png \
  --mask-mode edit \
  --json metrics.json \
  --strict
```

`--strict` exits with status `2` if any decoded RGB/RGBA pixel in the protected
region changed.

### Report

```bash
color-lock report --metrics metrics.json --output REPORT.md
```

### Rectangle and polygon masks

The right and bottom rectangle coordinates are exclusive:

```bash
color-lock run ... --rect 120,80,420,360
```

Polygon points use image pixel coordinates:

```bash
color-lock run ... --polygon "120,80 420,95 390,360 140,330"
```

Exactly one of `--mask`, `--rect`, or `--polygon` is required.

## Mask semantics

With `--mask-mode edit`:

- `0` means copy the original pixel.
- `255` means use the edited pixel.
- Intermediate values alpha-blend original and edited pixels.

With `--mask-mode protect`, those meanings are inverted before compositing.

`--feather N` applies a Gaussian blur of radius `N` to the effective edit
alpha. Any pixel whose final alpha is non-zero belongs to the edit influence.
Only pixels whose final alpha is exactly zero are verified as protected.

Shadows, reflections, fog, occlusion, and light spill are legitimate edit
effects. Include them in the edit mask instead of expecting them to change
protected pixels.

## Verification metrics

The JSON and Markdown reports include:

- image width, height, and mode;
- edit-influence and protected-region coverage;
- protected pixels changed by any RGB/RGBA channel;
- protected pixels whose maximum RGB-channel difference exceeds `3/255`;
- mean absolute protected RGB-channel difference;
- CIE76 distance between protected-region mean Lab colors;
- `ΔL*`, `Δa*`, and `Δb*`;
- the location and values of the maximum protected difference;
- strict zero-difference pass/fail.

Strict pass requires:

```text
protected changed-pixel rate = 0
protected mean absolute RGB difference = 0
protected mean-color ΔE76 = 0
```

For RGBA input, an alpha-only change also fails strict verification.

## Rendering model

The workflow mirrors a controlled rendering pipeline:

1. **Frozen beauty plate** — the original decoded image is immutable.
2. **Object pass** — the generated or retouched subject.
3. **Contact pass** — contact shadow and ambient occlusion.
4. **Interaction pass** — reflections, fog, occlusion, and local light spill.
5. **Explicit matte** — the union of every legitimately affected pixel.
6. **Invariant check** — every pixel outside that union must equal the plate.

Color-match generated layers, not the final full frame.

## Exploratory evidence

The workflow was developed after 30 direct generative edits across a forest
insertion, a large science-fiction replacement, and a saturated product scene.
Prompt-only color constraints changed the amount of drift but did not create a
hard pixel lock. Original-plate compositing produced zero protected-region
difference in the tested cases.

Those source images are not included because their redistribution rights have
not been confirmed. Public tests and examples use only program-generated
synthetic assets.

## Codex Skill

The thin adapter lives at `skills/color-lock/`.

Ask Codex:

> Install the `color-lock` Skill from
> `https://github.com/linsahdkadsa/color-lock-edit/tree/main/skills/color-lock`.

Alternatively, copy or link `skills/color-lock/` into your Codex skills
directory. The Skill delegates all deterministic work to this package; it does
not duplicate the implementation. Install this package in the same environment
or retain the project-local `.venv` so the Skill can resolve the CLI.

## Development

```bash
python -m pytest
```

See [methodology](docs/METHODOLOGY.md),
[claims and limitations](docs/CLAIMS_AND_LIMITATIONS.md), and
[contributing](CONTRIBUTING.md).

## License

MIT. See [LICENSE](LICENSE).

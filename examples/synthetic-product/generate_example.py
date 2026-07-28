"""Generate copyright-safe assets for the public color-lock example."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
SIZE = (320, 240)


def main() -> None:
    width, height = SIZE
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
    x = np.linspace(0, 1, width, dtype=np.float32)[None, :]
    original_values = np.zeros((height, width, 3), dtype=np.uint8)
    original_values[..., 0] = 30 + (25 * x).astype(np.uint8)
    original_values[..., 1] = 48 + (35 * y).astype(np.uint8)
    original_values[..., 2] = 60 + (20 * x + 20 * y).astype(np.uint8)
    original = Image.fromarray(original_values, "RGB")
    draw = ImageDraw.Draw(original)
    draw.rounded_rectangle((88, 38, 230, 205), radius=26, fill=(22, 128, 150))
    draw.rounded_rectangle((105, 88, 213, 156), radius=8, fill=(238, 236, 224))
    draw.rectangle((122, 108, 196, 119), fill=(33, 72, 85))
    draw.rectangle((122, 128, 180, 137), fill=(80, 120, 130))
    draw.ellipse((132, 18, 186, 56), fill=(24, 112, 134))

    edited = original.copy()
    edited_values = np.asarray(edited, dtype=np.int16)
    edited_values = np.clip(
        edited_values + np.array([7, -4, 8], dtype=np.int16),
        0,
        255,
    ).astype(np.uint8)
    edited = Image.fromarray(edited_values, "RGB")
    draw = ImageDraw.Draw(edited)
    draw.rounded_rectangle((235, 56, 300, 124), radius=12, fill=(240, 145, 32))
    draw.ellipse((252, 73, 283, 104), fill=(255, 221, 115))

    mask = Image.new("L", SIZE, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (229, 50, 306, 130),
        radius=16,
        fill=255,
    )

    original.save(ROOT / "original.png")
    edited.save(ROOT / "edited.png")
    mask.save(ROOT / "edit-mask.png")
    print(f"Generated assets in {ROOT}")


if __name__ == "__main__":
    main()

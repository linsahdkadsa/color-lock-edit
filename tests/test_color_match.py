from __future__ import annotations

import numpy as np
from PIL import Image

from color_lock.color_match import match_local_color
from color_lock.masks import rectangle_mask
from color_lock.metrics import srgb_to_lab


def _mean_delta_e(left: Image.Image, right: Image.Image, mask: Image.Image) -> float:
    selected = np.asarray(mask) > 0
    a = srgb_to_lab(np.asarray(left.convert("RGB")))[selected].mean(axis=0)
    b = srgb_to_lab(np.asarray(right.convert("RGB")))[selected].mean(axis=0)
    return float(np.linalg.norm(a - b))


def test_local_lab_matching_reduces_reference_color_difference():
    original = Image.new("RGB", (24, 20), (90, 110, 140))
    edited = Image.new("RGB", (24, 20), (115, 95, 125))
    reference = rectangle_mask(original.size, (2, 2, 22, 18))
    apply_mask = rectangle_mask(original.size, (4, 4, 20, 16))
    result = match_local_color(
        original,
        edited,
        reference,
        apply_mask,
        mode="lab",
        max_shift=20,
    )
    assert _mean_delta_e(original, result.image, apply_mask) < _mean_delta_e(
        original, edited, apply_mask
    )


def test_color_match_shift_is_bounded():
    original = Image.new("RGB", (12, 12), (250, 250, 250))
    edited = Image.new("RGB", (12, 12), (10, 10, 10))
    mask = Image.new("L", original.size, 255)
    result = match_local_color(
        original,
        edited,
        mask,
        mask,
        mode="rgb",
        max_shift=4,
    )
    assert all(abs(value) <= 4 for value in result.shift)
    assert tuple(np.asarray(result.image)[0, 0]) == (14, 14, 14)


def test_disabled_color_match_is_exact_noop_for_rgba():
    original = Image.new("RGBA", (10, 10), (20, 30, 40, 80))
    edited = Image.new("RGBA", (10, 10), (100, 110, 120, 200))
    mask = Image.new("L", original.size, 255)
    result = match_local_color(original, edited, mask, mask, mode="none")
    assert np.array_equal(np.asarray(result.image), np.asarray(edited))


def test_luminance_mode_does_not_apply_chroma_shift():
    original = Image.new("RGB", (10, 10), (150, 120, 90))
    edited = Image.new("RGB", (10, 10), (80, 100, 130))
    mask = Image.new("L", original.size, 255)
    result = match_local_color(
        original,
        edited,
        mask,
        mask,
        mode="luminance",
        max_shift=5,
    )
    assert result.shift[0] != 0
    assert result.shift[1:] == (0.0, 0.0)

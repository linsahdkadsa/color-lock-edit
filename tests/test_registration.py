from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from color_lock.composite import CompositeError
from color_lock.registration import alignment_score, register_edited


def _structured(size=(32, 24)) -> Image.Image:
    values = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    values[4:10, 5:14] = (220, 80, 30)
    values[14:20, 18:28] = (30, 180, 220)
    return Image.fromarray(values, "RGB")


def test_exact_patch_registration_restores_original_canvas():
    original = _structured()
    patch = Image.new("RGB", (8, 6), (10, 200, 40))
    registered = register_edited(original, patch, edit_bbox=(10, 8, 18, 14))
    assert registered.method == "exact_patch"
    assert registered.image.size == original.size
    assert tuple(np.asarray(registered.image)[8, 10]) == (10, 200, 40)


def test_mismatched_full_frame_fails_without_explicit_resize():
    original = _structured()
    with pytest.raises(CompositeError, match="explicitly opt"):
        register_edited(original, Image.new("RGB", (20, 20)))


def test_registration_score_detects_large_shift():
    original = _structured()
    shifted_values = np.roll(np.asarray(original), 8, axis=1)
    shifted = Image.fromarray(shifted_values, "RGB")
    assert alignment_score(original, original) > 0.99
    assert alignment_score(original, shifted) < 0.5
    with pytest.raises(CompositeError, match="below required"):
        register_edited(original, shifted, minimum_score=0.8)

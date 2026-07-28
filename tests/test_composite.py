from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageCms

from color_lock.composite import CompositeError, composite_images, composite_paths
from color_lock.masks import rectangle_mask


def test_rgb_composite_copies_protected_pixels_exactly(rgb_pair):
    original, edited = rgb_pair
    mask = rectangle_mask(original.size, (3, 2, 8, 6))
    result = np.asarray(composite_images(original, edited, mask))
    source = np.asarray(original)
    assert np.array_equal(result[:2], source[:2])
    assert np.array_equal(result[6:], source[6:])
    assert np.all(result[2:6, 3:8] == (210, 120, 30))


def test_rgba_composite_preserves_alpha_outside_mask():
    original = Image.new("RGBA", (6, 6), (10, 20, 30, 80))
    edited = Image.new("RGBA", (6, 6), (200, 100, 50, 255))
    result = np.asarray(
        composite_images(original, edited, rectangle_mask((6, 6), (2, 2, 4, 4)))
    )
    assert tuple(result[0, 0]) == (10, 20, 30, 80)
    assert tuple(result[2, 2]) == (200, 100, 50, 255)


def test_soft_mask_blends_integer_channels():
    original = Image.new("RGB", (1, 1), (0, 0, 0))
    edited = Image.new("RGB", (1, 1), (255, 127, 1))
    mask = Image.new("L", (1, 1), 128)
    result = np.asarray(composite_images(original, edited, mask))[0, 0]
    assert tuple(result) == (128, 64, 1)


def test_size_mismatch_fails_explicitly(rgb_pair):
    original, _ = rgb_pair
    edited = Image.new("RGB", (9, 8))
    with pytest.raises(CompositeError, match="sizes differ"):
        composite_images(original, edited, Image.new("L", original.size))


def test_saved_png_reloads_with_zero_protected_difference(tmp_path, png_pair):
    original_path, edited_path = png_pair
    output = tmp_path / "result.png"
    composite_paths(
        original_path,
        edited_path,
        output,
        rect=(3, 2, 8, 6),
    )
    original = np.asarray(Image.open(original_path))
    result = np.asarray(Image.open(output))
    protected = np.ones((8, 10), dtype=bool)
    protected[2:6, 3:8] = False
    assert np.array_equal(original[protected], result[protected])


def test_original_icc_profile_is_preserved(tmp_path):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    original_path = tmp_path / "original.png"
    edited_path = tmp_path / "edited.png"
    output = tmp_path / "result.png"
    Image.new("RGB", (4, 4), (10, 20, 30)).save(
        original_path,
        icc_profile=profile,
    )
    Image.new("RGB", (4, 4), (40, 50, 60)).save(edited_path)
    composite_paths(
        original_path,
        edited_path,
        output,
        rect=(1, 1, 3, 3),
    )
    with Image.open(output) as result:
        assert result.info["icc_profile"] == profile

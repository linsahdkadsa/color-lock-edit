from __future__ import annotations

import numpy as np
from PIL import Image

from color_lock.masks import rectangle_mask
from color_lock.metrics import verify_images


def test_strict_verification_passes_for_protected_composite(rgb_pair):
    original, edited = rgb_pair
    mask = rectangle_mask(original.size, (3, 2, 8, 6))
    result_values = np.asarray(original).copy()
    result_values[2:6, 3:8] = np.asarray(edited)[2:6, 3:8]
    metrics = verify_images(original, Image.fromarray(result_values), mask)
    assert metrics["schema_version"] == "1.0"
    assert metrics["strict_zero_difference"]["passed"] is True
    assert metrics["protected_metrics"]["changed_pixels_pct"] == 0.0
    assert metrics["protected_metrics"]["mean_color_delta_e76"] == 0.0
    assert metrics["protected_metrics"]["max_difference"] is None


def test_single_polluted_protected_pixel_is_reported(rgb_pair):
    original, _ = rgb_pair
    result_values = np.asarray(original).copy()
    result_values[0, 1, 2] += 9
    metrics = verify_images(
        original,
        Image.fromarray(result_values),
        rectangle_mask(original.size, (3, 2, 8, 6)),
    )
    assert metrics["strict_zero_difference"]["passed"] is False
    maximum = metrics["protected_metrics"]["max_difference"]
    assert maximum == {
        "x": 1,
        "y": 0,
        "channel": "B",
        "absolute_difference": 9,
        "original_value": 60,
        "result_value": 69,
    }


def test_rgba_alpha_change_fails_strict_verification():
    original = Image.new("RGBA", (4, 4), (20, 40, 60, 100))
    result_values = np.asarray(original).copy()
    result_values[0, 0, 3] = 120
    metrics = verify_images(
        original,
        Image.fromarray(result_values, "RGBA"),
        rectangle_mask((4, 4), (1, 1, 3, 3)),
    )
    assert metrics["strict_zero_difference"]["passed"] is False
    assert metrics["protected_metrics"]["mean_abs_rgb_channel_difference"] == 0.0
    assert metrics["protected_metrics"]["max_difference"]["channel"] == "A"


def test_metrics_schema_top_level_keys_are_stable(rgb_pair):
    original, _ = rgb_pair
    metrics = verify_images(
        original,
        original.copy(),
        rectangle_mask(original.size, (3, 2, 8, 6)),
    )
    assert list(metrics) == [
        "schema_version",
        "image",
        "regions",
        "protected_metrics",
        "strict_zero_difference",
    ]

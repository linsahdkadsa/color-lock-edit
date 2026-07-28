from __future__ import annotations

import numpy as np
from PIL import Image

from color_lock.masks import (
    build_edit_mask,
    normalize_edit_mask,
    parse_polygon,
    parse_rectangle,
    polygon_mask,
    rectangle_mask,
)


def test_rectangle_uses_exclusive_right_and_bottom_bounds():
    mask = np.asarray(rectangle_mask((10, 8), (3, 2, 8, 6)))
    assert int((mask == 255).sum()) == 20
    assert mask[2, 3] == 255
    assert mask[5, 7] == 255
    assert mask[6, 8] == 0


def test_polygon_mask_contains_interior():
    mask = np.asarray(polygon_mask((10, 10), [(2, 2), (8, 2), (5, 8)]))
    assert mask[4, 5] == 255
    assert mask[0, 0] == 0


def test_protect_mode_inverts_mask():
    raw = Image.new("L", (6, 6), 0)
    values = np.asarray(raw).copy()
    values[2:4, 2:4] = 255
    normalized = np.asarray(
        normalize_edit_mask(Image.fromarray(values), mask_mode="protect")
    )
    assert normalized[2, 2] == 0
    assert normalized[0, 0] == 255


def test_feather_expands_effective_edit_influence():
    raw = rectangle_mask((20, 20), (8, 8, 12, 12))
    sharp = np.asarray(normalize_edit_mask(raw))
    feathered = np.asarray(normalize_edit_mask(raw, feather=2))
    assert int((feathered > 0).sum()) > int((sharp > 0).sum())
    assert feathered[0, 0] == 0


def test_grayscale_file_mask_and_parsers(tmp_path):
    path = tmp_path / "mask.png"
    Image.new("L", (5, 4), 128).save(path)
    mask = np.asarray(build_edit_mask((5, 4), mask_path=path))
    assert np.all(mask == 128)
    assert parse_rectangle("1,2,3,4") == (1, 2, 3, 4)
    assert parse_polygon("1,1 4,1; 2,3") == [(1, 1), (4, 1), (2, 3)]

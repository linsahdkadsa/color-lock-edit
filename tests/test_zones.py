from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from color_lock.masks import MaskError, rectangle_mask
from color_lock.zones import boundary_ring, build_zones


def test_object_interaction_and_protect_zones_are_explicit():
    object_mask = rectangle_mask((20, 16), (7, 5, 13, 11))
    interaction = rectangle_mask((20, 16), (5, 3, 15, 13))
    combined = np.maximum(np.asarray(object_mask), np.asarray(interaction))
    protect = Image.fromarray((combined == 0).astype(np.uint8) * 255, "L")
    zones = build_zones(object_mask, interaction, protect, seam_width=2)
    assert np.asarray(zones.edit_alpha)[4, 6] == 255
    assert np.asarray(zones.protect_mask)[0, 0] == 255
    assert np.asarray(zones.seam_mask).max() == 255


def test_overlapping_protect_zone_is_rejected():
    object_mask = rectangle_mask((10, 10), (2, 2, 8, 8))
    protect = rectangle_mask((10, 10), (4, 4, 9, 9))
    with pytest.raises(MaskError, match="overlaps"):
        build_zones(object_mask, protect_mask=protect)


def test_boundary_ring_requires_nonempty_mask():
    with pytest.raises(MaskError, match="no editable"):
        boundary_ring(Image.new("L", (8, 8), 0))

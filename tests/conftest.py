from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def rgb_pair() -> tuple[Image.Image, Image.Image]:
    original_values = np.zeros((8, 10, 3), dtype=np.uint8)
    original_values[..., 0] = 20
    original_values[..., 1] = 40
    original_values[..., 2] = 60
    edited_values = original_values.copy()
    edited_values[2:6, 3:8] = (210, 120, 30)
    return (
        Image.fromarray(original_values, "RGB"),
        Image.fromarray(edited_values, "RGB"),
    )


@pytest.fixture
def png_pair(tmp_path: Path, rgb_pair):
    original, edited = rgb_pair
    original_path = tmp_path / "original.png"
    edited_path = tmp_path / "edited.png"
    original.save(original_path)
    edited.save(edited_path)
    return original_path, edited_path

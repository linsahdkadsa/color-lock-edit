"""Deterministic pixel protection for local image edits."""

from .composite import composite_images, composite_paths
from .metrics import verify_images, verify_paths

__all__ = [
    "composite_images",
    "composite_paths",
    "verify_images",
    "verify_paths",
]

__version__ = "0.1.0"

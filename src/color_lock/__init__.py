"""Deterministic pixel protection for local image edits."""

from .composite import composite_images, composite_paths
from .crop import (
    crop_context_evidence,
    make_crop_guide,
    prepare_crop_paths,
    restore_crop_paths,
)
from .metrics import verify_images, verify_paths
from .pipeline import run_benchmark, run_pipeline

__all__ = [
    "composite_images",
    "composite_paths",
    "prepare_crop_paths",
    "restore_crop_paths",
    "make_crop_guide",
    "crop_context_evidence",
    "verify_images",
    "verify_paths",
    "run_pipeline",
    "run_benchmark",
]

__version__ = "0.3.0a3"

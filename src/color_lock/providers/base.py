"""A deliberately small interface for optional external image editors."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol


class ImageEditProvider(Protocol):
    """External adapters return a local PNG; the core never uploads images."""

    def edit(
        self,
        *,
        original: Path,
        mask: Path,
        prompt: str,
        output: Path,
    ) -> Path:
        """Produce an edited PNG without performing color-lock compositing."""

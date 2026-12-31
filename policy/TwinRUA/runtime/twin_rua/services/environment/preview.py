"""Read-only batch previews sharing a planned starting state."""
from pydantic import Field

from .contracts import PathCommand, PreviewRequest


class ChainedPreviewRequest(PreviewRequest):
    """Plan the prefix once, then evaluate each independent path from its predicted endpoint."""

    prefix: PathCommand
    paths: list[PathCommand] = Field(min_length=1, max_length=8)

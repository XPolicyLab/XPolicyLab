"""Request-scoped labels for derived snapshot previews, never model observations."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
import re


PREVIEW_LABELS_HEADER = "X-Snapshot-Preview-Labels"
EXECUTION_STEP_START_LABEL = "execution_step_start"
EXECUTION_STEP_END_LABEL = "execution_step_end"
PREDICTION_CHUNK_LABEL = "prediction_chunk"
_preview_labels: ContextVar[dict[str, str] | None] = ContextVar("snapshot_preview_labels", default=None)


def is_capture_id(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{32}", value) is not None


def is_chunk_name(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"chunk_[0-9]{4,}", value) is not None


def current_preview_labels() -> dict[str, str]:
    return dict(_preview_labels.get() or {})


@contextmanager
def snapshot_preview_labels(labels: Mapping[str, str]) -> Iterator[None]:
    token = _preview_labels.set(dict(labels))
    try:
        yield
    finally:
        _preview_labels.reset(token)

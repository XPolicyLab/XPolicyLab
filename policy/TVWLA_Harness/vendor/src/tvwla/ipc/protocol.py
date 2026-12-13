"""IPC protocol and lock-free AtomicBox for fast/slow loop decoupling."""

from __future__ import annotations

import threading
from typing import Generic, Optional, Protocol, TypeVar

from tvwla.schemas.ipc import ExecutionEvent, SkillCommand

T = TypeVar("T")


class AtomicBox(Generic[T]):
    """Thread-safe atomic snapshot container for sharing 50 Hz tensors with 500 Hz servo."""

    def __init__(self, initial: T) -> None:
        self._value: T = initial
        self._lock = threading.Lock()

    def write(self, value: T) -> None:
        with self._lock:
            self._value = value

    def read(self) -> T:
        with self._lock:
            return self._value


class IPCBus(Protocol):
    """Abstract bidirectional contract between Slow Loop StateGraph and Fast Loop Runtime."""

    def send_command(self, cmd: SkillCommand) -> None: ...

    def poll_command(self, timeout_s: float = 0.01) -> Optional[SkillCommand]: ...

    def publish_event(self, event: ExecutionEvent) -> None: ...

    async def wait_for_event(self, cmd_id: int, timeout_s: float = 15.0) -> ExecutionEvent: ...

    def close(self) -> None: ...

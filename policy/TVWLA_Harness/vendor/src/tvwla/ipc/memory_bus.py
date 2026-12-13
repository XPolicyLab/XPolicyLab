"""Low-latency in-process async IPC bus with event-driven preemption wakeup."""

from __future__ import annotations

import asyncio
import queue
import threading
from typing import Dict, Optional, Tuple

from tvwla.schemas.ipc import ExecutionEvent, ExecutionStatus, FailureType, SkillCommand


class InProcessIPCBus:
    """Zero-polling async IPC bus bridging Slow Loop coroutines and Fast Loop worker."""

    def __init__(self) -> None:
        self._cmd_q: queue.Queue[SkillCommand] = queue.Queue()
        self._lock = threading.Lock()
        self._events_by_cmd: Dict[int, ExecutionEvent] = {}
        self._waiters: Dict[int, Tuple[asyncio.AbstractEventLoop, asyncio.Future[ExecutionEvent]]] = {}

    def send_command(self, cmd: SkillCommand) -> None:
        self._cmd_q.put(cmd)

    def poll_command(self, timeout_s: float = 0.01) -> Optional[SkillCommand]:
        try:
            return self._cmd_q.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def publish_event(self, event: ExecutionEvent) -> None:
        with self._lock:
            waiter = self._waiters.pop(event.cmd_id, None)
            if waiter is None:
                self._events_by_cmd[event.cmd_id] = event
                return
        loop, fut = waiter
        if not fut.done():
            loop.call_soon_threadsafe(fut.set_result, event)

    async def wait_for_event(self, cmd_id: int, timeout_s: float = 15.0) -> ExecutionEvent:
        loop = asyncio.get_running_loop()
        with self._lock:
            cached = self._events_by_cmd.pop(cmd_id, None)
            if cached is not None:
                return cached
            fut: asyncio.Future[ExecutionEvent] = loop.create_future()
            self._waiters[cmd_id] = (loop, fut)

        try:
            return await asyncio.wait_for(fut, timeout=timeout_s)
        except asyncio.TimeoutError:
            with self._lock:
                self._waiters.pop(cmd_id, None)
            return ExecutionEvent(
                cmd_id=cmd_id,
                status=ExecutionStatus.SOFT_FAIL,
                failure_type=FailureType.TIMEOUT,
                message=f"IPC event wait timed out after {timeout_s:.2f}s",
            )

    def close(self) -> None:
        with self._lock:
            for _, (loop, fut) in list(self._waiters.items()):
                if not fut.done():
                    loop.call_soon_threadsafe(fut.cancel)
            self._waiters.clear()

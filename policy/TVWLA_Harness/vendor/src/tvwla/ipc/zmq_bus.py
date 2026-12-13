"""ZeroMQ IPC transport implementing IPCBus for isolated slow/fast processes or threads."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, Dict, List, Optional

import numpy as np
import zmq

from tvwla.schemas.ipc import (
    ExecutionEvent,
    ExecutionStatus,
    FailureType,
    SE3Waypoint,
    SkillCommand,
)


def _encode_command(cmd: SkillCommand) -> bytes:
    payload: Dict[str, Any] = {
        "cmd_id": cmd.cmd_id,
        "skill_name": cmd.skill_name,
        "o_grasp_compact": cmd.o_grasp_compact.tolist(),
        "target_obj_pos": cmd.target_obj_pos.tolist(),
        "enable_ppo_residual": cmd.enable_ppo_residual,
        "is_preparatory": cmd.is_preparatory,
        "timeout_s": cmd.timeout_s,
        "waypoints": [
            {
                "t_sec": w.t_sec,
                "position": w.position.tolist(),
                "rotation": w.rotation.tolist(),
                "grip_width": w.grip_width,
                "nominal_force": w.nominal_force,
                "phase": w.phase,
                "check_contact": w.check_contact,
            }
            for w in cmd.waypoints
        ],
    }
    return json.dumps(payload).encode("utf-8")


def _decode_command(raw: bytes) -> SkillCommand:
    d = json.loads(raw.decode("utf-8"))
    wps: List[SE3Waypoint] = [
        SE3Waypoint(
            t_sec=float(w["t_sec"]),
            position=np.asarray(w["position"], dtype=np.float64),
            rotation=np.asarray(w["rotation"], dtype=np.float64),
            grip_width=float(w["grip_width"]),
            nominal_force=float(w["nominal_force"]),
            phase=str(w["phase"]),
            check_contact=bool(w["check_contact"]),
        )
        for w in d["waypoints"]
    ]
    return SkillCommand(
        cmd_id=int(d["cmd_id"]),
        skill_name=str(d["skill_name"]),
        waypoints=wps,
        o_grasp_compact=np.asarray(d["o_grasp_compact"], dtype=np.float32),
        target_obj_pos=np.asarray(d["target_obj_pos"], dtype=np.float64),
        enable_ppo_residual=bool(d["enable_ppo_residual"]),
        is_preparatory=bool(d["is_preparatory"]),
        timeout_s=float(d["timeout_s"]),
    )


def _encode_event(ev: ExecutionEvent) -> bytes:
    return json.dumps(
        {
            "cmd_id": ev.cmd_id,
            "status": ev.status.value,
            "failure_type": ev.failure_type.value,
            "episode_trace_path": ev.episode_trace_path,
            "peak_surprise": ev.peak_surprise,
            "max_slip_prob": ev.max_slip_prob,
            "duration_s": ev.duration_s,
            "message": ev.message,
            "metrics": ev.metrics,
        }
    ).encode("utf-8")


def _decode_event(raw: bytes) -> ExecutionEvent:
    d = json.loads(raw.decode("utf-8"))
    return ExecutionEvent(
        cmd_id=int(d["cmd_id"]),
        status=ExecutionStatus(d["status"]),
        failure_type=FailureType(d["failure_type"]),
        episode_trace_path=d.get("episode_trace_path"),
        peak_surprise=float(d.get("peak_surprise", 0.0)),
        max_slip_prob=float(d.get("max_slip_prob", 0.0)),
        duration_s=float(d.get("duration_s", 0.0)),
        message=str(d.get("message", "")),
        metrics=dict(d.get("metrics", {})),
    )


class ZmqIPCBus:
    """ZeroMQ PAIR-based IPC bus supporting inproc:// or ipc:// endpoints."""

    def __init__(self, endpoint_prefix: Optional[str] = None) -> None:
        uid = uuid.uuid4().hex[:8]
        prefix = endpoint_prefix or f"inproc://tvwla_{uid}"
        self._cmd_ep = f"{prefix}_cmd"
        self._evt_ep = f"{prefix}_evt"

        self._ctx = zmq.Context()
        self._cmd_tx = self._ctx.socket(zmq.PUSH)
        self._cmd_tx.bind(self._cmd_ep)
        self._cmd_rx = self._ctx.socket(zmq.PULL)
        self._cmd_rx.connect(self._cmd_ep)

        self._evt_tx = self._ctx.socket(zmq.PUSH)
        self._evt_tx.bind(self._evt_ep)
        self._evt_rx = self._ctx.socket(zmq.PULL)
        self._evt_rx.connect(self._evt_ep)

    def send_command(self, cmd: SkillCommand) -> None:
        self._cmd_tx.send(_encode_command(cmd))

    def poll_command(self, timeout_s: float = 0.01) -> Optional[SkillCommand]:
        if self._cmd_rx.poll(int(timeout_s * 1000)) == 0:
            return None
        return _decode_command(self._cmd_rx.recv())

    def publish_event(self, event: ExecutionEvent) -> None:
        self._evt_tx.send(_encode_event(event))

    async def wait_for_event(self, cmd_id: int, timeout_s: float = 15.0) -> ExecutionEvent:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while loop.time() < deadline:
            if self._evt_rx.poll(5):
                ev = _decode_event(self._evt_rx.recv())
                if ev.cmd_id == cmd_id:
                    return ev
            await asyncio.sleep(0.002)
        return ExecutionEvent(
            cmd_id=cmd_id,
            status=ExecutionStatus.SOFT_FAIL,
            failure_type=FailureType.TIMEOUT,
            message=f"ZeroMQ IPC timeout after {timeout_s:.2f}s",
        )

    def close(self) -> None:
        for sock in (self._cmd_tx, self._cmd_rx, self._evt_tx, self._evt_rx):
            sock.close(linger=0)
        self._ctx.term()

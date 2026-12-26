"""Adapt the existing executor to blocking program calls without owning it."""
from __future__ import annotations

from threading import Event, Lock
from uuid import uuid4

from XPolicyLab.policy.HoloAgent_1_preview.agent.events import ToolCall as ToolCallEvent
from XPolicyLab.policy.HoloAgent_1_preview.agent.execution import ExecutionResult, ToolExecutor
from XPolicyLab.policy.HoloAgent_1_preview.agent.execution.correlation import call_context
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.mcp.http import HttpMcpServer
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.mcp.results import encode_call_result
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.client import ToolClient, ToolJob
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.toolkit import ToolOutput


class DirectSkillTools(ToolExecutor):
    """Expose registered skill readers while robot operations stay in programs."""

    def __init__(self, bridge: CodePolicyBridge):
        self._bridge = bridge

    def get_tool_schemas(self):
        return [spec for spec in self._bridge.get_tool_schemas()
                if spec["name"] in {"list_skills", "read_skill"}]

    def call(self, name, arguments):
        if name not in {spec["name"] for spec in self.get_tool_schemas()}:
            raise RuntimeError("Only skill discovery and reading are available directly in code_as_policy mode")
        return self._bridge.call(name, arguments)

    @property
    def tool_execution_seq(self):
        return self._bridge.tool_execution_seq


class CodePolicyBridge(ToolExecutor):
    """Serialize program calls and retain only an executed finish receipt."""

    def __init__(self, executor: ToolExecutor, *, event_bus=None, interruptible_wait=False):
        self._executor = executor
        self._closed = Event()
        self._lock = Lock()
        self._client = ToolClient(executor, self._require_active)
        self._interruptible_wait = interruptible_wait
        self._event_bus = event_bus
        self._server = HttpMcpServer(self, event_bus=event_bus)
        self.finish_request: dict | None = None

    def start(self) -> str:
        return self._server.start()

    def revoke(self) -> None:
        # Never wait behind a physical action to revoke subsequent admissions.
        self._closed.set()

    @property
    def revoked(self) -> bool:
        return self._closed.is_set()

    def _require_active(self) -> None:
        if self._closed.is_set():
            raise RuntimeError("Code-as-policy session no longer accepts calls")

    def get_tool_schemas(self):
        return self._executor.get_tool_schemas()

    @property
    def tool_execution_seq(self):
        return self._executor.tool_execution_seq

    def call(self, name, arguments):
        with self._lock:
            self._require_active()
            try:
                job = self._client.submit(name, arguments)
                output = self._wait(job)
            except Exception:
                # An exception after submission does not establish zero execution.
                self.revoke()
                raise
            if (output.extra.get("execution_uncertain")
                    or output.extra.get("execution", {}).get("execution_uncertain")):
                self.revoke()
            if name == "finish" and output.success and not output.error and output.extra.get("submitted"):
                self.finish_request = dict(arguments)
                self.revoke()
            return ExecutionResult.completed(output)

    def _wait(self, job: ToolJob) -> ToolOutput:
        while True:
            try:
                return job.result(timeout=0.25 if self._interruptible_wait else None)
            except TimeoutError:
                if not self._interruptible_wait or job.job_id is None:
                    raise
                self._require_active()

    def submit_cell_job(self, name: str, arguments: dict) -> tuple[str, ToolJob]:
        self._require_active()
        call_id = 'cell_' + uuid4().hex
        if self._event_bus:
            self._event_bus.emit(ToolCallEvent(tool_name=name, arguments=arguments, call_id=call_id,
                                              source_step=self.tool_execution_seq + 1))
        with call_context(call_id):
            return call_id, self._client.submit(name, arguments)

    def wait_cell_job(self, call_id: str, job: ToolJob) -> dict:
        self._require_active()
        output = self._wait(job)
        result = encode_call_result(ExecutionResult.completed(output))
        result['_meta'] = {'horizon_robot_agent/call_id': call_id}
        return result

    def close(self) -> None:
        self.revoke()
        self._server.stop()
        # Session owns executor draining and environment interruption/cleanup.

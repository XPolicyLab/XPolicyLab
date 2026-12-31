"""Single-tool planner loop with an episode-owned cell interpreter."""
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

from XPolicyLab.policy.HoloAgent_1_preview.agent.agents.contracts import AgentCapabilities, AgentInterrupted, AgentResult
from XPolicyLab.policy.HoloAgent_1_preview.agent.agents.runtime import ModelRuntime
from XPolicyLab.policy.HoloAgent_1_preview.agent.agents.cells_planning import CellsPlanning, PlannedCellRobot
from XPolicyLab.policy.HoloAgent_1_preview.agent.events import AgentRunStarted
from XPolicyLab.policy.HoloAgent_1_preview.agent.execution.code_as_policy.bridge import CodePolicyBridge
from XPolicyLab.policy.HoloAgent_1_preview.agent.execution.code_as_policy.cells import CellKernel
from XPolicyLab.policy.HoloAgent_1_preview.agent.provider.cells import CellConversation
from XPolicyLab.policy.HoloAgent_1_preview.agent.provider.client import ModelClient
from XPolicyLab.policy.HoloAgent_1_preview.agent.provider.protocols.messages import MessagesProtocol
from XPolicyLab.policy.HoloAgent_1_preview.agent.provider.protocols.responses import ResponsesProtocol
from XPolicyLab.policy.HoloAgent_1_preview.agent.provider.recording.exchanges import get_model_exchange_error
from XPolicyLab.policy.HoloAgent_1_preview.agent.provider.registry import build_provider_adapter
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.subtask_plan.controller import PlanningStopped


class CellsAgent:
    capabilities = AgentCapabilities(tool_event_source='execution')

    def __init__(self, *, model, protocol, api_key, effort, timeout_s, plan_checks,
                 background=False, defer_on_limit=False, self_planning=False,
                 episode_ended: Callable[[], bool] | None = None):
        self.model, self.model_protocol, self.api_key, self.effort = model, protocol, api_key, effort
        self.protocol = {'responses': ResponsesProtocol, 'messages': MessagesProtocol}[protocol]()
        self.deadline = time.monotonic() + timeout_s
        self.cancelled = threading.Event()
        self.plan_checks = plan_checks
        self.background = background
        self.defer_on_limit = defer_on_limit
        self.self_planning = self_planning
        self.episode_ended = episode_ended if self_planning else None
        self.reason = 'cancelled'
        self.bridge = self.kernel = self.client = None

    def model_runtime(self, profile, event_bus=None):
        return ModelRuntime('cells_model', build_provider_adapter(profile, client_protocol=self.model_protocol),
                            self.protocol, None, _finalize)

    def cancel(self, reason):
        self.reason = reason
        self.cancelled.set()
        if self.bridge:
            self.bridge.revoke()
        if self.kernel:
            self.kernel.interrupt()
        if self.client:
            self.client.cancel()

    def close(self):
        """Resources are scoped to run(), including startup failures."""

    def finalize_without_provider(self, result, session_dir):
        result.train_error = 'Cells require a provider endpoint'

    def _active(self):
        if self.cancelled.is_set() or time.monotonic() >= self.deadline:
            raise RuntimeError('Cell episode stopped')

    def run(self, *, prompt, task, toolkit, executor, max_turns, session_dir, model_endpoint,
            model_request_timeout_s=600, event_bus=None):
        started = time.monotonic()
        result = AgentResult(trace_format='cells_model', main_thread_id='cells')
        root = Path(session_dir)
        names = {item['name'] for item in executor.get_tool_schemas()}
        review_tool = 'view_env_state' if 'view_env_state' in names else 'capture_scene'
        if not {review_tool, 'finish'} <= names:
            raise ValueError('Cells subtask planning requires view_env_state or capture_scene, and finish')
        planning = None if self.self_planning else CellsPlanning(self.plan_checks, root, prompt.user, review_tool=review_tool,
                                 actor_enabled='actor_act' in names, locate_enabled='locate' in names,
                                 defer_on_limit=self.defer_on_limit)
        conversation = CellConversation(prompt, self.model, self.model_protocol, self.effort)
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        if self.model_protocol == 'messages':
            headers['anthropic-version'] = '2023-06-01'
            if self.api_key:
                headers['x-api-key'] = self.api_key
        if event_bus:
            event_bus.emit(AgentRunStarted(instruction=task, model=self.model, agent_backend='code-as-policy-subtask-planner',
                                          tool_event_source='execution'))
        with ExitStack() as stack:
            self.bridge = CodePolicyBridge(executor, event_bus=event_bus, interruptible_wait=True)
            stack.callback(self.bridge.close)
            robot = stack.enter_context(PlannedCellRobot(self.bridge.start(), image_dir=root / 'images' / 'cells',
                                                       state=planning.state if planning else None))
            self.kernel = CellKernel(robot, root / 'cells', background=self.bridge if self.background else None,
                                     allow_finish=self.self_planning)
            stack.callback(self.kernel.close)
            self.client = ModelClient(model_endpoint, protocol=self.protocol, request_timeout_s=model_request_timeout_s)
            stack.callback(self.client.close)
            timer = threading.Timer(max(0, self.deadline - time.monotonic()), self.cancel, args=('wall_time_limit',))
            timer.start()
            try:
                while True:
                    self._active()
                    if self.episode_ended is not None and self.episode_ended():
                        result.stop_reason = 'native_end'
                        result.message = 'Environment episode ended; task outcome is determined by the environment.'
                        break
                    if max_turns and result.turns_used >= max_turns:
                        result.stop_reason = 'max_turns'
                        break
                    result.turns_used += 1
                    if planning and planning.needs_review:
                        planning.review(self, robot, conversation, result.turns_used)
                        if planning.state.finished:
                            result.success = True
                            result.message = self.bridge.finish_request['summary']
                            break
                        continue
                    reply = self.client.request(conversation.request_body(), headers=headers)
                    if not 200 <= reply.status < 300:
                        raise RuntimeError(f'Model request failed: HTTP {reply.status}')
                    call_id, code = conversation.accept(reply.body)
                    self._active()
                    result.tool_calls += 1
                    text, images, ok = (planning.execute(self.kernel, code, result.turns_used) if planning
                                        else self.kernel.run(code))
                    self._active()
                    if self.self_planning and self.bridge.finish_request is not None:
                        result.success = self.bridge.finish_request['status'] == 'success'
                        result.message = self.bridge.finish_request['summary']
                        break
                    if self.bridge.revoked:
                        raise RuntimeError('Robot execution uncertain; no further cells allowed')
                    conversation.feedback(call_id, text, images, ok)
            except KeyboardInterrupt:
                self.cancel('interrupted')
                result.stop_reason = 'interrupted'
                raise AgentInterrupted(result)
            except PlanningStopped as error:
                result.stop_reason, result.message = error.reason, str(error)
            except Exception as error:
                result.stop_reason = self.reason if self.cancelled.is_set() else 'cells_error'
                result.error = str(error)
            finally:
                self.bridge.revoke()
                timer.cancel()
                timer.join()
                result.steps_used = len(self.kernel.receipts)
                result.elapsed_s = time.monotonic() - started
        self.bridge = self.kernel = self.client = None
        return result


def _finalize(gateway, result, session_dir, event_bus):
    records = gateway.trace_records
    result.provider_error = get_model_exchange_error(records, interrupted=bool(result.stop_reason))
    result.error = result.error or result.provider_error
    result.provider_log_path = str(Path(session_dir) / 'cells_model')
    result.train_error = 'Cell exchanges are archived; SFT export is not implemented'
    gateway.persist_report({'trace_format': result.trace_format, 'records_frozen': True, 'exchange_count': len(records),
                            'provider_error': result.provider_error, 'agent_error': result.error, 'train_error': result.train_error})

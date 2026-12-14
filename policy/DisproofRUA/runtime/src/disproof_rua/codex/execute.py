"""Codex process/RPC transport and result dataclasses."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import threading
import time
from typing import Any, TYPE_CHECKING

from disproof_rua.client import request
from disproof_rua.codex import tomllib
from disproof_rua.codex.recovery import recovery_delays
from disproof_rua.settings import Settings

if TYPE_CHECKING:
    from disproof_rua.runner import Session


RPC_TIMEOUT_S = 240
TURN_EVENT_TIMEOUT_S = 1900
SHUTDOWN_TIMEOUT_S = 10
TERMINATE_TIMEOUT_S = 5


def error_text(value: Any) -> str | None:
    """Normalize external RPC errors at the protocol boundary."""
    if value is None or isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


@dataclass(frozen=True)
class AgentResult:
    codex_status: str | None = None
    error: str | None = None
    native_tool_calls: int = 0


def error_message(exc: Exception, settings: Settings) -> str:
    if isinstance(exc, queue.Empty):
        return "Timed out waiting for Codex RPC response"
    message = f"{type(exc).__name__}: {exc}"
    return message.replace(settings.api_key, "[REDACTED]") if settings.api_key else message


def local_chatgpt_tokens(path: Path) -> dict[str, str]:
    """Read the existing login without copying or rotating its refresh token."""
    auth = json.loads(path.read_text())
    tokens = auth.get('tokens') or {}
    if auth.get('auth_mode') != 'chatgpt' or not tokens.get('access_token') or not tokens.get('account_id'):
        raise ValueError('Local Codex needs an existing ChatGPT login')
    return {'accessToken': tokens['access_token'], 'chatgptAccountId': tokens['account_id']}


def shutdown_process(process: subprocess.Popen[str], *, terminate: bool = False) -> None:
    assert process.stdin is not None
    try:
        process.stdin.close()
    except OSError:
        pass
    if terminate:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=TERMINATE_TIMEOUT_S if terminate else SHUTDOWN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=TERMINATE_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def run_agent(session: Session) -> AgentResult:
    """Drive Codex turns until the attempt ends or stops making progress."""
    settings = session.settings
    tool_calls = 0
    model_recoveries = 0
    idle_completions = 0
    task_started: float | None = None
    q: queue.Queue[dict[str, Any]] = queue.Queue()
    turn, failure, thread_id = None, None, None
    env = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "USER", "LANG", "LC_ALL", "TMPDIR", "SSL_CERT_FILE", "TERM"}}
    # Apply the prepared interpreter before Codex starts, not only to its tool
    # config. Shell startup/snapshot discovery otherwise sees the host Python.
    config = tomllib.loads((session.home / 'config.toml').read_text())
    actor_home = session.home
    credentials = {}
    if settings.agent_user is not None:
        from disproof_rua.codex.isolation import actor_identity, prepare_actor_home
        actor_home = prepare_actor_home(session.output, session.home, config, settings.agent_user,
                                        session.python_runtime['executable'], session.private_paths)
        credentials = actor_identity(settings.agent_user)
        env['HOME'] = str(actor_home)
        env['USER'] = settings.agent_user
    env['CODEX_HOME'] = str(actor_home)
    env.update(config['shell_environment_policy']['set'])
    process = subprocess.Popen([str(settings.codex_path), "app-server", "--stdio"], env=env, cwd=session.output,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1, start_new_session=True, **credentials)
    stdin, stdout, stderr = process.stdin, process.stdout, process.stderr
    assert stdin is not None and stdout is not None and stderr is not None

    def reader():
        for line in stdout:
            try:
                event = json.loads(line)
            except ValueError:
                session.trace.write("app_server", "invalid_line", line)
                continue
            # Keep completed items once, rather than both streamed deltas and final content.
            if 'method' not in event or event['method'] in {'item/completed', 'turn/completed', 'error'}:
                session.trace.write("app_server", "event" if "method" in event else "response", event)
            q.put(event)
        q.put({"process_exited": process.poll()})

    def stderr_reader():
        for line in stderr:
            session.trace.write("app_server", "stderr", line)

    readers = [threading.Thread(target=target, daemon=True) for target in (reader, stderr_reader)]
    for thread in readers:
        thread.start()

    def send(obj, *, sensitive=False):
        recorded = obj
        if sensitive:
            recorded = {'id': obj.get('id'), 'method': obj.get('method'), 'credentials': '[REDACTED]'}
        session.trace.write("app_server", "request" if "id" in obj else "notification", recorded)
        stdin.write(json.dumps(obj) + "\n")
        stdin.flush()

    def receive(timeout: float = RPC_TIMEOUT_S):
        nonlocal tool_calls, turn, model_recoveries
        event = q.get(timeout=session.timeout(timeout))
        session.timeout()  # Continuous events must not reset the whole-case deadline.
        if "process_exited" in event:
            raise RuntimeError("Codex process exited")
        if event.get('method') == 'account/chatgptAuthTokens/refresh' and settings.codex_auth_file is not None:
            # The user's regular Codex login remains the owner of refresh-token rotation.
            tokens = local_chatgpt_tokens(settings.codex_auth_file)
            session.trace.secret = tokens['accessToken']
            send({'id': event['id'], 'result': tokens}, sensitive=True)
        if event.get("method") == "item/completed":
            kind = event.get("params", {}).get("item", {}).get("type")
            # Usable model/tool output starts a fresh recovery streak.
            if kind in {"commandExecution", "fileChange", "imageView"}:
                tool_calls += 1
                model_recoveries = 0
            elif kind == 'agentMessage':
                model_recoveries = 0
        if event.get("method") == "item/tool/call":
            raise RuntimeError("Unexpected dynamic tool callback; use native Codex tools")
        if event.get("method") == "turn/completed":
            turn = event['params']['turn']
        return event

    def rpc(identifier, timeout: float = RPC_TIMEOUT_S):
        deadline = time.monotonic() + timeout
        while True:
            event = receive(timeout=max(0, deadline - time.monotonic()))
            if event.get("id") == identifier:
                if "error" in event:
                    raise RuntimeError(str(event["error"]))
                return event["result"]

    try:
        send({"id": 1, "method": "initialize", "params": {
            "clientInfo": {"name": "disproof_rua_experiment", "version": "0.2.0"},
            "capabilities": {"experimentalApi": True}}})
        rpc(1)
        send({"method": "initialized"})
        if settings.codex_auth_file is not None:
            tokens = local_chatgpt_tokens(settings.codex_auth_file)
            session.trace.secret = tokens['accessToken']
            send({'id': 6, 'method': 'account/login/start', 'params': {
                'type': 'chatgptAuthTokens', **tokens}}, sensitive=True)
            rpc(6)
        send({"id": 2, "method": "thread/start", "params": {
            "cwd": str(session.output), "ephemeral": True,
            "permissions": config['default_permissions'], "runtimeWorkspaceRoots": [str(session.output)],
            "approvalPolicy": "never"}})
        thread_id = rpc(2)["thread"]["id"]
        instruction = session.case['instruction']
        inputs = [{"type": "text", "text": instruction}]
        state = request(session.socket, 'state', timeout=session.timeout())
        budget = state.get('budget')
        previous_progress = budget['used'] if budget is not None else tool_calls
        if budget is not None:
            inputs.append({"type": "text", "text": 'Current native control-step budget: '
                           + json.dumps(budget)
                           + '. Read connection.budget after control to track the remaining steps.'})
        task_started = time.monotonic()
        send({"id": 4, "method": "turn/start", "params": {
            "threadId": thread_id, "input": inputs}})
        turn_id = rpc(4)['turn']['id']
        while True:
            event = receive(timeout=TURN_EVENT_TIMEOUT_S)
            if (event.get('method') == 'item/completed'
                    and event['params']['item'].get('type') == 'commandExecution'):
                # Status shares the serialized service with overlapping camera transfers.
                # Native action limits are enforced by the service; this wait uses the case deadline.
                state = request(session.socket, 'state', timeout=session.timeout())
                if state['episode_ended']:
                    send({'id': 5, 'method': 'turn/interrupt', 'params': {
                        'threadId': thread_id, 'turnId': turn_id}})
                    try:
                        rpc(5, timeout=SHUTDOWN_TIMEOUT_S)
                    except RuntimeError:
                        if turn is None:  # The turn may have finished before the interrupt arrived.
                            raise
                    turn = turn or {'status': 'interrupted'}
                    break
            if event.get("method") == "turn/completed":
                turn = event["params"]["turn"]
                if session.trace.request_limit_reached:
                    break  # A local 200-request cap cannot recover by waiting on the provider.
                if turn.get('status') == 'interrupted':
                    break
                model_error = error_text(turn.get('error')) or ''
                failed = turn.get('status') != 'completed' or bool(model_error)
                delays = recovery_delays(turn.get('error')) if failed else ()
                delay = 0.
                if failed:
                    if model_recoveries >= len(delays):
                        break
                    delay = delays[model_recoveries]
                    model_recoveries += 1
                # With native accounting, camera reads and rejected plans do
                # not count as progress between completed turns.
                state = request(session.socket, 'state', timeout=session.timeout())
                if state['episode_ended'] or (not failed and not state['has_evaluator']):
                    break
                if not failed:
                    budget = state.get('budget')
                    progress = budget['used'] if budget is not None else tool_calls
                    idle_completions = idle_completions + 1 if progress == previous_progress else 0
                    previous_progress = progress
                    if idle_completions >= 3:
                        session.trace.write('harness', 'idle_completion_limit', {
                            'consecutive_completed_turns_without_progress': idle_completions,
                            'native_tool_calls': tool_calls, 'budget': budget})
                        break
                if failed:
                    session.trace.write('harness', 'model_recovery', {
                        'attempt': model_recoveries, 'error': turn.get('error'),
                        'kind': 'transient_provider' if delay else 'model_output',
                        'delay_s': delay})
                    if delay:
                        time.sleep(session.timeout(delay))
                    session.timeout()
                    state = request(session.socket, 'state', timeout=session.timeout())
                    if state['episode_ended']:
                        break
                feedback = ('The previous model response failed. Produce a concise executable next step. '
                            if failed else 'The episode is still open. ')
                feedback += ('Continue this same episode without repeating completed actions '
                            'using ordinary Python scripts and explicitly observe the relevant camera when needed. '
                            'If no useful action fits the remaining budget, call connection.finish() to stop.')
                session.timeout()
                turn = None
                send({'id': 4, 'method': 'turn/start', 'params': {
                    'threadId': thread_id, 'input': [{'type': 'text', 'text': feedback}]}})
                turn_id = rpc(4)['turn']['id']
    except KeyboardInterrupt:
        turn, failure = {'status': 'interrupted'}, 'Interrupted by user'
    except Exception as exc:
        if session.expired:
            turn = {'status': 'case_timeout'}
        else:
            failure = error_message(exc, settings)
    finally:
        if task_started is not None:
            session.trace.write('harness', 'task_timing', {
                'started_s': task_started, 'ended_s': max(task_started, min(time.monotonic(), session.deadline))})
        shutdown_process(process, terminate=session.expired or failure == 'Interrupted by user')
        for reader_thread in readers:
            reader_thread.join(timeout=TERMINATE_TIMEOUT_S)
    error = failure or error_text((turn or {}).get("error"))
    if error and session.trace.secret:
        error = session.trace.redact(error)
    return AgentResult(codex_status=turn.get("status") if turn else None,
                     error=error,
                     native_tool_calls=tool_calls)

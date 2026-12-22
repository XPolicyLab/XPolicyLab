"""Independent ephemeral Codex thread, with a measured-state-only model boundary."""
import base64
import secrets
from uuid import uuid4
from .functions import FrameFunctions
from .features import TwinFeatures, enabled
from twin_rua.services.mcp.http import HttpMcpServer
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from twin_rua.provider.backends.deepseek.chat_completions import DeepSeekChatCompletionsAdapter
from twin_rua.provider.gateway import ProviderGateway

MISSING_RULE = "\nIf a UID in changed_instances is visibly missing (lost) or covered by the robot or another object (occluded), call mark_missing(uid, status, reason) instead of inventing an outline elsewhere."
MARKS_RULE = ("\nInitial images are full native camera frames. Zoom ticks give native coordinates. "
              "Each optional marks entry maps a named camera to ONE [u,v] integer pixel pair (never a list of points). Do not send task_target.")
SUPPORT_STATE_RULE = (
    "\nWhen an object's resting state is visibly clear (especially after release or placement), "
    "call set_support (or include support_state in mark_released) with support_state='on_table' "
    "(resting on the workspace surface), 'on_object' (resting on top of another object, "
    "with supported_by_uid when known), or 'dropped' (fallen onto a lower surface)."
)
GUIDE = """You are the independent RGB digital twin maintainer. Use only the supplied official
instruction, native RGB images, optical-to-world pinhole calibration and measured arms. Register
only newly visible, changed or uncertain task-relevant bodies. The host tracks unchanged instances; omit them entirely. Exclude the robot, walls and platform. Reserve [robot] for explicit robot tags such as [robot] left gripper, never scene objects. Prioritize
the official instruction, then bodies nearest the gripper. Keep separate UIDs for physically
distinct instances even when they look alike. Reuse a previous UID only for the same body.
Mark actual visible material in native [u,v] pixels. A visible grasp patch alone describes
partial material. Start with the simplest visible exterior: box, axial (cylinder), frustum, ellipsoid, bar_union, tray, wall or hole.
Identify the same physical feature in simultaneous views where possible. Never equate separate
silhouette centers to a stereo feature. Use a conditional support height only when justified
by visible support relative to measured robot mounts. Return your current best estimate even
when weak. Distinguish assumptions from observations. Do not plan motion or decide success.
Use boxes for fast SAM3 by default, or inspect_zoom and mode="zoom_sam3" for small or cluttered material.
If SAM3 misses or merges gripper or background, mode="trace" with native views polygons overrides it.
Send the final maintenance calls together in one parallel response. Always call
declare_objects with only this frame's changed or new material, and use the same frame-local
ref in any identity, shape, support, hold or release declarations. Return an empty declaration
if nothing needs revision. The host validates, fits and publishes. No prose report is needed."""
MARK = 'Twin observation\n'
CHECKPOINT = 'Maintainer checkpoint\n'

def _message_text(item):
    content = item.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(c.get('text') or '' for c in content if isinstance(c, dict))
    return ''

def _is_compaction_request(request):
    """Recognize the SDK's tool-free compaction checkpoint turn on the maintainer route."""
    if request.get('tools') or not isinstance(request.get('input'), list):
        return False
    for item in reversed(request['input']):
        if isinstance(item, dict) and item.get('type') in (None, 'message') and item.get('role') == 'user':
            text = _message_text(item)
            return not text.startswith(MARK) and 'CONTEXT CHECKPOINT COMPACTION' in text
    return False
# RD_TWIN_HISTORY: object labels are read by the robot model as Twin evidence, so they stay descriptive.
LABEL_RULE = ("\nWrite each label from appearance only: colour, shape, material, markings and current place. "
              "Never put a task role, order of arrival, intended action or instruction reference in a label.")

class ObservationAdapter(DeepSeekChatCompletionsAdapter):
    """Compact this role on each exposure and expose no ambient SDK tools or context."""
    def __init__(self,functions,guide):
        self.functions=functions
        self.guide=guide
        self.checkpoint = CHECKPOINT + '{}'
        self.compactions = 0

    def open_session(self,transport,base_url):
        from twin_rua.provider.backends.deepseek.files import DeepSeekFiles
        operator=os.environ.get("TWIN_RUA_DEEPSEEK_FILES_STATE_DIR")
        return DeepSeekFiles(transport,base_url,state_dir=Path(operator).with_name("maintainer-files") if operator else None)

    def encode_request(self, request):
        from twin_rua.provider.conversions.tool_names import flatten_request
        flat,routes=flatten_request(request)
        tools=[t for t in flat.get('tools',[]) if t.get('name','').startswith('mcp__twin_writer__')]
        if not tools:
            # Some SDK versions defer the tool listing. These are the exact
            # names and definitions served by this thread's MCP server.
            tools=[dict(type='function',name='mcp__twin_writer__'+t['name'],
                        description=t['description'],parameters=t['input_schema'])
                   for t in self.functions.get_tool_schemas()]
        for index in range(len(flat['input'])-1,-1,-1):
            item=flat['input'][index]
            content=item.get('content')
            if item.get('role')=='user' and isinstance(content,list) and any(c.get('text','').startswith(MARK) for c in content):
                # Keep the SDK's paired calls/results inside this exposure only.
                # Skills and actionable rejection receipts can be inputs to a retry.
                allowed={t['name'] for t in tools}
                messages=[item]
                call_ids=set()
                for entry in flat['input'][index+1:]:
                    kind=entry.get('type')
                    if kind=='function_call' and entry.get('name') in allowed:
                        call_ids.add(entry['call_id'])
                        messages.append(entry)
                    elif kind=='reasoning' or kind=='function_call_output' and entry.get('call_id') in call_ids:
                        messages.append(entry)
                with self.functions.lock:
                    if self.functions.errors:
                        messages.append(dict(role='user',content='Correct the rejected function calls: '+' '.join(self.functions.errors)))
                        self.functions.errors.clear()
                    if self.functions.exchanges >= self.functions.exchange_limit:
                        raise ValueError('Review exchange limit reached')
                    self.functions.exchanges += 1
                encoded=super().encode_request(dict(request,instructions=self.guide,input=messages,tools=tools,tool_choice='auto'))
                for key in encoded.decode_state.get('routes',{}):
                    if key in routes:encoded.decode_state['routes'][key]=routes[key]
                return encoded
        raise ValueError('Missing public observation')

class WriterGateway(ProviderGateway):
    """End a successful MCP batch locally once Codex returns its validated receipts."""
    def _forward(self,path,raw,headers,request):
        from starlette.responses import Response
        from twin_rua.provider.conversions.responses_chat import encode_response,response_json
        if self._protocol.matches(path):
            try:
                body=json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                body=None
            if isinstance(body, dict):
                checkpoint = _is_compaction_request(body)
                if checkpoint or self._adapter.functions.stop_review():
                    if os.environ.get('TWIN_RUA_METRICS_ONLY') and not secrets.compare_digest(headers.get('authorization',''),
                            'Bearer '+os.environ['TWIN_RUA_SESSION_TOKEN']):
                        return Response(status_code=401)
                    if checkpoint:
                        lock = getattr(getattr(self._adapter, 'functions', None), 'lock', None)
                        if lock is not None:
                            with lock:
                                self._adapter.compactions = getattr(self._adapter, 'compactions', 0) + 1
                        else:
                            self._adapter.compactions = getattr(self._adapter, 'compactions', 0) + 1
                    # Local host acknowledgement or deterministic compaction checkpoint. No model usage attributed.
                    reply_text = getattr(self._adapter, 'checkpoint', CHECKPOINT + '{}') if checkpoint else 'Declarations accepted.'
                    ack=response_json(dict(id='resp_'+uuid4().hex,model=body.get('model','deepseek-flash'),
                        choices=[dict(finish_reason='stop',message=dict(role='assistant',content=reply_text))]))
                    stream=bool(body.get('stream',False))
                    return Response(encode_response(ack,stream=stream),media_type='text/event-stream' if stream else 'application/json')
        return super()._forward(path,raw,headers,request)

class Maintainer:
    def __init__(self, endpoint, model, key):
        self.endpoint, self.model, self.key = endpoint, model, key
        self.gateway = self.sdk = self.temp = self.thread = self.mcp = None
        self.past_usage = []
        self.past_compactions = 0
        self.functions=FrameFunctions()

    def start(self):
        import openai_codex as sdk
        from twin_rua.agents.codex import landlock_exec
        from twin_rua.agents.codex.agent import _codex_app_server
        if "TWIN_RUA_MAINTAINER_HOME" in os.environ:
            home = Path(os.environ["TWIN_RUA_MAINTAINER_HOME"])
        else:
            self.temp = TemporaryDirectory(prefix="maintainer-")
            home = Path(self.temp.name)
        codex_home = home / ".codex"
        codex_home.mkdir(parents=True, exist_ok=True)
        token=secrets.token_hex(32)
        self.mcp=HttpMcpServer(self.functions,auth_token=token)
        writer_url=self.mcp.start()
        guide=GUIDE + MISSING_RULE + MARKS_RULE + SUPPORT_STATE_RULE
        if TwinFeatures.from_environment().history:guide+=LABEL_RULE
        self.gateway = WriterGateway(self.endpoint, adapter=ObservationAdapter(self.functions,guide),
                                      save_exchanges=False, request_timeout_s=150, max_retries=1)
        url = self.gateway.start()
        overrides = (f'mcp_servers.twin_writer.url="{writer_url}"', 'mcp_servers.twin_writer.supports_parallel_tool_calls=true',
                     'mcp_servers.twin_writer.bearer_token_env_var="TWIN_WRITER_LOCAL_TOKEN"',
                     'model_provider="twin"', 'model_providers.twin.name="twin"',
                     f'model_providers.twin.base_url="{url}"', 'model_providers.twin.wire_api="responses"',
                     'model_providers.twin.env_key="TWIN_LOCAL_KEY"',
                     'model_reasoning_effort="none"',
                     'web_search="disabled"', 'features.shell_tool=false', 'features.view_image=false')
        env = {k:os.environ[k] for k in ('PATH','TMPDIR','NO_PROXY','no_proxy','LD_LIBRARY_PATH') if k in os.environ}
        env.update(TWIN_WRITER_LOCAL_TOKEN=token, HOME=str(home), CODEX_HOME=str(codex_home), TWIN_RUA_API_KEY="", TWIN_LOCAL_KEY=(
            os.environ['TWIN_RUA_SESSION_TOKEN'] if os.getenv('TWIN_RUA_METRICS_ONLY') else self.key))
        cmd, policy = _codex_app_server(env, overrides)
        policy["rw"].append(str(home))
        policy["tcp_connect_ports"] = [urlsplit(writer_url).port, urlsplit(url).port]
        launch = landlock_exec.build_launch_args(sys.executable, policy, cmd)
        self.sdk = sdk.Codex(config=sdk.CodexConfig(
            launch_args_override=launch, config_overrides=overrides, cwd=str(home), env=env,
        ))
        self.sdk.__enter__()
        # With Sandbox.read_only + ApprovalMode.deny_all, codex-cli 0.147.0 declines
        # non-read-only twin_writer MCP calls.
        # landlock_exec enforces kernel confinement and features.shell_tool=false disables shell access.
        self.thread = self.sdk.thread_start(model=self.model, ephemeral=True,
                                            approval_mode=sdk.ApprovalMode.deny_all, sandbox=sdk.Sandbox.full_access, base_instructions=guide)

    def observe(self, frame, previous):
        import openai_codex as sdk
        self.functions.begin(frame,previous)
        import math
        def _sanitize(v):
            if isinstance(v, float):
                return v if math.isfinite(v) else None
            if isinstance(v, dict):
                return {k: _sanitize(val) for k, val in v.items()}
            if isinstance(v, list):
                return [_sanitize(item) for item in v]
            if isinstance(v, tuple):
                return [_sanitize(item) for item in v]
            return v
        payload = _sanitize({**frame['public'], 'changed_instances': previous})
        if self.gateway is not None and getattr(self.gateway, '_adapter', None) is not None:
            state = _sanitize({'snapshot_id': frame.get('sid'), 'changed_instances': previous})
            self.gateway._adapter.checkpoint = CHECKPOINT + json.dumps(state, separators=(',', ':'), ensure_ascii=False, allow_nan=False)
        parts = [sdk.TextInput(text=MARK + json.dumps(payload, allow_nan=False))]
        for cam, data in frame['rgb'].items():
            parts.extend([sdk.TextInput(text='Native RGB camera ' + cam),
                          sdk.ImageInput(url='data:image/png;base64,' + base64.b64encode(data).decode())])
        try:
            if self.thread is None:
                self.start()
            turn = self.thread.run(parts)
        except Exception:
            self.close()
            raise
        return self.functions.finish()

    def usage(self):
        records = self.gateway.trace_records if self.gateway else []
        return self.past_usage + [dict(input_tokens=(r.get('usage') or {}).get('input_tokens',0),
            output_tokens=(r.get('usage') or {}).get('output_tokens',0),
            cached_tokens=((r.get('usage') or {}).get('input_tokens_details') or {}).get('cached_tokens',0),
            requests=len(r.get('provider_attempts',[])),
            **{k:r[k] for k in ('provider_files_lease','provider_files_wait_s','provider_files_waited') if k in r},
            **{k:v for k,v in ((r.get('usage') or {}).get('output_tokens_details') or {}).items()
               if k=='reasoning_tokens' and isinstance(v,int)}) for r in records]

    def compaction_count(self):
        adapter = getattr(self.gateway, '_adapter', None)
        live = getattr(adapter, 'compactions', 0)
        return self.past_compactions + (live if isinstance(live, int) and not isinstance(live, bool) else 0)

    def close(self):
        try:
            try:
                if self.sdk:
                    try:
                        self.sdk.close()
                    except Exception:
                        pass
            finally:
                try:
                    if self.gateway:
                        try:
                            self.gateway.stop()
                        finally:
                            self.past_usage = self.usage()
                            self.past_compactions = self.compaction_count()
                finally:
                    try:
                        if self.mcp:
                            try:
                                self.mcp.stop()
                            finally:
                                self.mcp = None
                    finally:
                        if self.temp:
                            try:
                                self.temp.cleanup()
                            except Exception:
                                pass
        finally:
            self.gateway = self.sdk = self.thread = self.temp = None

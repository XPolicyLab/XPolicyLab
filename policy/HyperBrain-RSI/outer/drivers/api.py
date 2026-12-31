"""Driver "api": the optimizer model over an HTTP model API, with five file tools.

Supports the same two protocols as the executor (`robo/agent.py`):
- `openai`: OpenAI-compatible chat completions (`<base>/chat/completions`, default `https://zenmux.ai/api/v1`,
  default model `openai/gpt-6.2-astra:openai`)
- `anthropic`: Anthropic Messages API (`<base>/v1/messages`, default `https://zenmux.ai/api/anthropic`,
  default model `anthropic/claude-opus-5.5`)

Settings from the environment (falling back to the executor's `HPP_API_*` variables when `HPP_OPT_*` are unset):
  HPP_OPT_API       openai | anthropic (fallback HPP_API, default openai)
  HPP_OPT_BASE_URL  base URL (fallback HPP_API_BASE_URL)
  HPP_OPT_KEY_FILE  path to API key file (fallback HPP_API_KEY_FILE)
  HPP_OPT_PROXY     optional HTTP(S) proxy (fallback HPP_API_PROXY)
  HPP_OPT_MODEL     model identifier (fallback HPP_MODEL; DriverRequest.model wins)

Tools: list_dir(path), read_file(path, offset, limit), grep(pattern, path, glob), write_file(path, content),
edit_file(path, old, new). Relative paths are relative to the checkout. Reads are allowed inside
the checkout and the read_dirs; writes only inside the checkout on the writable patterns. A PNG or
JPEG read is sent to the model as an image with the tool results. The loop ends when the model
answers without a tool call (that answer is the proposal) or a budget runs out: max_turns,
max_wall_s, max_usd (the cost the platform reports in usage).
"""
import base64
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from outer.drivers import DriverResult, is_writable, resolve_inside

DEFAULT_API = "openai"
DEFAULT_MODELS = {
    "openai": "openai/gpt-6.2-astra:openai",
    "anthropic": "anthropic/claude-opus-5.5",
}
DEFAULT_BASE_URLS = {
    "openai": "https://zenmux.ai/api/v1",
    "anthropic": "https://zenmux.ai/api/anthropic",
}
MAX_READ_CHARS = 60000
MAX_TOKENS = 32000
MAX_GREP_LINES = 200
MAX_GREP_FILE = 2_000_000  # bytes: larger files are skipped
MAX_ATTEMPTS = 6
HTTP_TIMEOUT_S = 300
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}
CACHE = {"type": "ephemeral"}
TOOLS = [
    {"name": "list_dir", "description": "List a directory (names; '/' marks subdirectories).",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "read_file", "description": "Read a text file (lines numbered from 1), or show a PNG/JPEG image.",
     "input_schema": {"type": "object", "properties": {
         "path": {"type": "string"}, "offset": {"type": "integer", "description": "first line, from 1"},
         "limit": {"type": "integer", "description": "number of lines"}}, "required": ["path"]}},
    {"name": "grep",
     "description": "Search text files for a regular expression (Python re): matching lines as path:line: text. "
                    "path: a file or a folder (searched recursively, default the checkout); glob: a file name "
                    "pattern such as '*.py' or '*.jsonl'. At most 200 lines.",
     "input_schema": {"type": "object", "properties": {
         "pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"}}, "required": ["pattern"]}},
    {"name": "write_file", "description": "Create or overwrite a file you are allowed to write.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                      "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace one exact occurrence of old with new in a file you are allowed to write.",
     "input_schema": {"type": "object", "properties": {
         "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
         "required": ["path", "old", "new"]}},
]


class Fatal(Exception):
    pass


def settings():
    api = (os.environ.get("HPP_OPT_API") or os.environ.get("HPP_API") or DEFAULT_API).strip().lower()
    if api not in ("openai", "anthropic"):
        raise Fatal(f"unsupported optimizer API protocol {api!r} (expected 'openai' or 'anthropic')")
    return {
        "api": api,
        "base_url": os.environ.get("HPP_OPT_BASE_URL") or os.environ.get("HPP_API_BASE_URL") or DEFAULT_BASE_URLS[api],
        "key_file": os.environ.get("HPP_OPT_KEY_FILE") or os.environ.get("HPP_API_KEY_FILE") or None,
        "proxy": os.environ.get("HPP_OPT_PROXY") or os.environ.get("HPP_API_PROXY") or None,
        "model": os.environ.get("HPP_OPT_MODEL") or os.environ.get("HPP_MODEL") or DEFAULT_MODELS[api],
        "effort": None,
        "cache": True,
    }


def cached(message):
    """A copy of message with a cache breakpoint on its last content block."""
    content = message.get("content")
    parts = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
    if not parts:
        return message
    return {**message, "content": [*parts[:-1], {**parts[-1], "cache_control": CACHE}]}


def openai_messages(system, messages):
    out = [{"role": "system", "content": system}] if system else []
    for m in messages:
        content = m["content"]
        if isinstance(content, str):
            out.append({"role": m["role"], "content": content})
        elif m["role"] == "assistant":
            calls = [{"id": b.get("id"), "type": "function",
                      "function": {"name": b.get("name"),
                                   "arguments": b["arguments"] if isinstance(b.get("arguments"), str)
                                   else json.dumps(b.get("input"))}}
                     for b in content if b.get("type") == "tool_use"]
            text = "".join(b.get("text") or "" for b in content if b.get("type") == "text")
            out.append({"role": "assistant", "content": text or None, **({"tool_calls": calls} if calls else {})})
        else:
            parts = []
            for p in content:
                if p.get("type") == "tool_result":
                    out.append({"role": "tool", "tool_call_id": p.get("tool_use_id"), "content": p.get("content")})
                elif p.get("type") == "image":
                    source = p["source"]
                    parts.append({"type": "image_url",
                                  "image_url": {"url": f"data:{source['media_type']};base64,{source['data']}"}})
                else:
                    parts.append({"type": "text", "text": p.get("text") or ""})
            if parts:
                out.append({"role": "user", "content": parts})
    return out


def openai_reply(reply):
    choices = reply.get("choices") if isinstance(reply, dict) else None
    message = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        return reply
    blocks = []
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        blocks.append({"type": "thinking", "thinking": reasoning})
    text = message.get("content")
    if isinstance(text, list):
        text = "".join(p.get("text") or "" for p in text if isinstance(p, dict))
    if text:
        blocks.append({"type": "text", "text": text})
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        raw = function.get("arguments")
        raw = raw if isinstance(raw, str) else json.dumps(raw)
        try:
            args = json.loads(raw)
        except ValueError:
            args = None
        blocks.append({"type": "tool_use", "id": call.get("id"), "name": function.get("name"), "input": args,
                       "arguments": raw})
    usage = reply.get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    read, write = int(details.get("cached_tokens") or 0), int(details.get("cache_write_tokens") or 0)
    return {"content": blocks, "stop_reason": choices[0].get("finish_reason"),
            "usage": {"input_tokens": int(usage.get("prompt_tokens") or 0) - read - write,
                      "cache_read_input_tokens": read, "cache_creation_input_tokens": write,
                      "output_tokens": int(usage.get("completion_tokens") or 0),
                      "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                      "cost": usage.get("cost")}}


def build_request(cfg, system, messages):
    if cfg.get("api", DEFAULT_API) == "openai":
        request = {
            "model": cfg["model"],
            "max_tokens": MAX_TOKENS,
            "messages": openai_messages(system, messages),
            "tools": [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                        "parameters": t["input_schema"]}} for t in TOOLS],
            "tool_choice": "auto",
        }
        if cfg.get("effort"):
            request["reasoning_effort"] = cfg["effort"]
        return request
    request = {"model": cfg["model"], "max_tokens": MAX_TOKENS, "thinking": {"type": "adaptive", "display": "summarized"},
               "tools": TOOLS, "tool_choice": {"type": "auto"}, "messages": list(messages),
               "system": [{"type": "text", "text": system, **({"cache_control": CACHE} if cfg.get("cache") else {})}]}
    if cfg.get("effort"):
        request["output_config"] = {"effort": cfg["effort"]}
    if cfg.get("cache") and messages:  # the second breakpoint: the end of the conversation
        request["messages"][-1] = cached(messages[-1])
    return request


def chat(cfg, key, system, messages):
    is_openai = cfg.get("api", DEFAULT_API) == "openai"
    path = "/chat/completions" if is_openai else "/v1/messages"
    url = cfg["base_url"].rstrip("/") + path
    body = json.dumps(build_request(cfg, system, messages)).encode()
    proxies = {"http": cfg["proxy"], "https": cfg["proxy"]} if cfg.get("proxy") else {}
    opener = urllib.request.build_opener(urllib.request.ProxyHandler(proxies))
    problem = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            request = urllib.request.Request(url, data=body, method="POST", headers={  # x-api-key: ZenMux, Anthropic
                "x-api-key": key, "Authorization": f"Bearer {key}", "anthropic-version": "2023-06-01",
                "Content-Type": "application/json"})
            with opener.open(request, timeout=HTTP_TIMEOUT_S) as response:
                reply = json.loads(response.read())
            reply = openai_reply(reply) if is_openai else reply
            if isinstance(reply, dict) and isinstance(reply.get("content"), list):
                return reply
            problem = f"unusable response: {json.dumps(reply)[:300]}"
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and exc.code < 500:
                raise Fatal(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:500]}") from None
            problem = f"HTTP {exc.code}"
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
            problem = f"{type(exc).__name__}: {exc}"
        time.sleep(min(2 ** attempt, 60))
    raise Fatal(f"{path} failed {MAX_ATTEMPTS} times; last: {problem}")


class Files:
    """The file tools, confined to the checkout (read/write) and the read dirs (read only)."""

    def __init__(self, workdir, read_dirs, writable):
        self.workdir = Path(os.path.realpath(workdir))
        self.read_roots = [self.workdir, *(Path(d) for d in read_dirs)]
        self.writable = writable
        self.images = []  # (path, mime) to show in the next user message

    def _path(self, path):
        p = Path(path)
        return p if p.is_absolute() else self.workdir / p

    def readable(self, path):
        real = resolve_inside(self._path(path), self.read_roots)
        if real is None:
            raise PermissionError(f"{path}: outside the folders you may read")
        return real

    def writable_path(self, path):
        real = resolve_inside(self._path(path), [self.workdir])
        if real is None or not is_writable(str(real.relative_to(self.workdir)), self.writable):
            raise PermissionError(f"{path}: not writable; you may write only {', '.join(self.writable)}")
        return real

    def list_dir(self, path):
        real = self.readable(path)
        return "\n".join(sorted(p.name + ("/" if p.is_dir() else "") for p in real.iterdir()))

    def read_file(self, path, offset=None, limit=None):
        real = self.readable(path)
        if real.suffix.lower() in IMAGE_TYPES:
            self.images.append((real, IMAGE_TYPES[real.suffix.lower()]))
            return f"{path}: the image follows in the next message"
        lines = real.read_text(errors="replace").splitlines()
        first = max(int(offset or 1), 1)
        chosen = lines[first - 1:first - 1 + int(limit)] if limit else lines[first - 1:]
        text = "\n".join(f"{i}\t{line}" for i, line in enumerate(chosen, start=first))
        if len(text) > MAX_READ_CHARS:
            text = text[:MAX_READ_CHARS] + f"\n[clipped at {MAX_READ_CHARS} chars; use offset/limit]"
        return text or "(empty file)"

    def grep(self, pattern, path=".", glob=None):
        real = self.readable(path)
        rx = re.compile(pattern)
        files = [real] if real.is_file() else sorted(p for p in real.rglob(glob or "*") if p.is_file())
        out, size = [], 0
        for f in files:
            if ".git" in f.parts or resolve_inside(f, self.read_roots) is None or f.stat().st_size > MAX_GREP_FILE \
                    or f.suffix.lower() in IMAGE_TYPES:
                continue
            try:
                lines = f.read_text(errors="replace").splitlines()
            except OSError:
                continue
            shown = f.relative_to(self.workdir) if f.is_relative_to(self.workdir) else f
            for i, line in enumerate(lines, start=1):
                if rx.search(line):
                    out.append(f"{shown}:{i}: {line[:300]}")
                    size += len(out[-1])
                    if len(out) >= MAX_GREP_LINES or size >= MAX_READ_CHARS:
                        return "\n".join(out) + f"\n[clipped at {len(out)} lines; narrow the pattern, path or glob]"
        return "\n".join(out) or "(no match)"

    def write_file(self, path, content):
        real = self.writable_path(path)
        real.parent.mkdir(parents=True, exist_ok=True)
        real.write_text(content)
        return f"wrote {path} ({len(content)} chars)"

    def edit_file(self, path, old, new):
        real = self.writable_path(path)
        text = real.read_text()
        count = text.count(old)
        if count != 1:
            raise ValueError(f"old text found {count} times in {path}; it must occur exactly once")
        real.write_text(text.replace(old, new, 1))
        return f"edited {path}"

    def call(self, name, args):
        if name not in ("list_dir", "read_file", "grep", "write_file", "edit_file"):
            raise ValueError(f"unknown tool {name}")
        if not isinstance(args, dict):
            raise ValueError(f"tool arguments must be a JSON object, got {type(args).__name__}")
        return getattr(self, name)(**args)

    def image_blocks(self):
        parts = []
        for path, mime in self.images:
            data = base64.b64encode(path.read_bytes()).decode()
            parts += [{"type": "text", "text": str(path)},
                      {"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}}]
        self.images = []
        return parts


def run(req, chat_fn=None):
    """Run the optimizer over the API. chat_fn(cfg, key, system, messages) can replace the HTTP call (tests)."""
    log_dir = Path(req.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    transcript = log_dir / "driver.jsonl"
    result = DriverResult(ok=False, transcript=str(transcript))
    try:
        cfg = settings()
    except Fatal as exc:
        result.error, result.stop_reason = str(exc), "error"
        return result
    if req.model:
        cfg["model"] = req.model
    if req.effort:
        cfg["effort"] = req.effort
    chat_fn = chat_fn or chat
    files = Files(req.workdir, req.read_dirs, req.writable)
    messages = [{"role": "user", "content": req.prompt}]
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "cache_write_tokens": 0}
    cost, turns, start = 0.0, 0, time.monotonic()
    if chat_fn is not chat:
        key = ""
    else:
        if not cfg.get("key_file"):
            result.error = "no API key file: set HPP_OPT_KEY_FILE or HPP_API_KEY_FILE"
            result.stop_reason = "error"
            return result
        try:
            key = Path(cfg["key_file"]).read_text().strip()
        except OSError as exc:
            result.error, result.stop_reason = f"key file: {exc}", "error"
            return result
        if not key:
            result.error, result.stop_reason = "key file is empty", "error"
            return result
    with open(transcript, "w") as log:
        while True:
            if req.max_turns and turns >= req.max_turns:
                result.stop_reason = "max_turns"
                break
            if req.max_wall_s and time.monotonic() - start > req.max_wall_s:
                result.stop_reason = "max_wall_s"
                break
            if cost > req.max_usd:
                result.stop_reason = "max_usd"
                break
            try:
                reply = chat_fn(cfg, key, req.system, messages)
            except Fatal as exc:
                if cfg.get("cache") and "cache_control" in str(exc):
                    cfg["cache"] = False  # the API refused the cache marks: go on without them
                    log.write(json.dumps({"note": f"cache off: {str(exc)[:300]}"}) + "\n")
                    continue
                result.stop_reason, result.error = "error", str(exc)
                break
            turns += 1
            u = reply.get("usage") or {}
            read, write = int(u.get("cache_read_input_tokens") or 0), int(u.get("cache_creation_input_tokens") or 0)
            usage["prompt_tokens"] += int(u.get("input_tokens") or 0) + read + write
            usage["completion_tokens"] += int(u.get("output_tokens") or 0)
            usage["cached_tokens"] += read
            usage["cache_write_tokens"] += write
            cost += float(u.get("cost") or 0.0)
            blocks = reply["content"]  # thinking, text and tool_use blocks, sent back unchanged
            messages.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(empty reply)"}]})
            record = {"turn": turns, "content": blocks, "usage": u, "tools": []}
            calls = [b for b in blocks if b.get("type") == "tool_use"]
            if not calls:
                text = "".join(b.get("text") or "" for b in blocks if b.get("type") == "text")
                result.ok, result.final_text, result.stop_reason = True, text, "done"
                log.write(json.dumps(record) + "\n")
                break
            results = []
            for call in calls:
                try:
                    out = files.call(call.get("name"), call.get("input"))
                except Exception as exc:  # refused paths, bad arguments: tell the model
                    out = f"error: {type(exc).__name__}: {exc}"
                record["tools"].append({"name": call.get("name"), "input": call.get("input"), "output": out[:2000]})
                results.append({"type": "tool_result", "tool_use_id": call.get("id"), "content": out})
            extra = files.image_blocks()
            if req.max_usd and cost >= 0.65 * req.max_usd:
                extra.append({"type": "text", "text": (
                    f"[budget notice: ${cost:.2f} / ${req.max_usd:.2f} spent. Stop further exploration, "
                    "make your targeted edit now (or decide no change), and return your final JSON summary.]"
                )})
            messages.append({"role": "user", "content": results + extra})
            log.write(json.dumps(record) + "\n")
            log.flush()
    result.turns, result.wall_s, result.cost_usd, result.usage = turns, time.monotonic() - start, cost, usage
    return result

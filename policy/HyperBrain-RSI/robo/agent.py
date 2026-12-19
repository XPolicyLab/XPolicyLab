import base64
import contextlib
import datetime
import email.utils
import functools
import http.client
import io
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from robo.__main__ import connect, failure
from robo.client import Robo
from robo.prompt import build_system_prompt

DEFAULTS = {"max_turns": 100, "max_wall_s": 3600, "max_cost_usd": 2.0, "max_text_replies": 20,
            "cache": False, "tool_timeout_s": 900, "max_tokens": 32000}
CACHE = {"type": "ephemeral"}
CLIP = 8000
IDLE_STEPS = 20
IDLE_TURNS = 3
MAX_IMAGES_PER_MESSAGE = 6
MAX_IMAGE_BYTES_PER_MESSAGE = 6 * 1024 * 1024
MAX_EPISODE_IMAGE_BYTES = int(8.5 * 1024 * 1024)
MAX_EPISODE_IMAGES = 140
KEEP_START_IMAGES = 3
KEEP_RECENT_IMAGES = 27
REPLACED = "[this picture was replaced by this note to make room for newer ones; its file is listed below]"
HTTP_TIMEOUT_S = 600
MAX_ATTEMPTS = 14
MAX_BACKOFF_S = 60
MAX_RETRY_AFTER_S = 300
TOOLS = [{
    "name": "run_python",
    "description": ("Run Python code in your persistent session. A ready-made `robo` object controls "
                    "the robot; variables persist between calls."),
    "input_schema": {
        "type": "object",
        "properties": {"code": {"type": "string", "description": "The Python code to run."}},
        "required": ["code"],
    },
}]
REMINDER = ("You replied without calling a tool. Act on the robot by calling run_python with Python code "
            "that uses `robo`.")

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _opener(proxy):
    if not proxy:
        return _OPENER
    return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))


class Fatal(Exception):
    pass


class DeadlineExpired(Fatal):
    pass


class Terminated(BaseException):
    pass


def _terminate(signum, frame):
    raise Terminated()


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def load_config(arg):
    text = arg if arg.lstrip().startswith("{") else Path(arg).read_text(encoding="utf-8")
    cfg = json.loads(text)
    for k, v in DEFAULTS.items():
        if cfg.get(k) is None:
            cfg[k] = v
    return cfg


def _body(exc):
    try:
        return exc.read().decode("utf-8", "replace")
    except Exception:
        return ""


def retry_after(headers, default):
    value = headers.get("Retry-After") if headers else None
    if not value:
        return default
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = email.utils.parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError):
            return default
    return min(max(seconds, 0.0), MAX_RETRY_AFTER_S)


def _retryable_code(code):
    return not isinstance(code, int) or code == 429 or code >= 500


def remaining(deadline):
    left = deadline - time.monotonic() if deadline is not None else float("inf")
    if left <= 0:
        raise DeadlineExpired("max_wall_s")
    return left


@contextlib.contextmanager
def wall_alarm(deadline):
    if deadline is None:
        yield
        return
    left = remaining(deadline)
    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    def expired(signum, frame):
        raise DeadlineExpired("max_wall_s")
    signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, left)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *old_timer)
        signal.signal(signal.SIGALRM, old_handler)


def openai_messages(messages):
    out = []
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


def chat(cfg, key, messages, anchors=(), deadline=None):
    openai = cfg.get("api") == "openai"
    max_tokens = int(cfg.get("max_tokens") or DEFAULTS["max_tokens"])
    if openai:
        path = "/chat/completions"
        request = {"model": cfg["model"], "max_tokens": max_tokens, "messages": openai_messages(messages),
                   "tools": [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                               "parameters": t["input_schema"]}} for t in TOOLS],
                   "tool_choice": "auto"}
        if cfg.get("reasoning_effort"):
            request["reasoning_effort"] = cfg["reasoning_effort"]
    else:
        path = "/v1/messages"
        marks = {id(m) for m in anchors} if cfg.get("cache") else set()
        request = {"model": cfg["model"], "max_tokens": max_tokens,
                   "thinking": {"type": "adaptive", "display": "summarized"}, "tools": TOOLS, "tool_choice": {"type": "auto"},
                   "messages": [anchored(m) if id(m) in marks else m for m in messages if m.get("role") != "system"]}
        system = [m["content"] for m in messages if m.get("role") == "system"]
        if system:
            request["system"] = [{"type": "text", "text": system[0], **({"cache_control": CACHE} if cfg.get("cache") else {})}]
        if cfg.get("reasoning_effort"):
            request["output_config"] = {"effort": cfg["reasoning_effort"]}
    url = cfg["base_url"].rstrip("/") + path
    body = json.dumps(request).encode()
    headers = {"x-api-key": key, "Authorization": f"Bearer {key}", "anthropic-version": "2023-06-01",
               "Content-Type": "application/json"}
    opener = _opener(cfg.get("proxy"))
    problem = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        left = remaining(deadline)
        wait = min(2 ** attempt, MAX_BACKOFF_S) * random.uniform(0.75, 1.25)
        try:
            request = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with wall_alarm(deadline):
                with opener.open(request, timeout=min(HTTP_TIMEOUT_S, left)) as response:
                    reply = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            text = _body(exc)
            if not _retryable_code(exc.code):
                print(f"[agent] HTTP {exc.code} from {path}: {text}", flush=True)
                raise Fatal(f"HTTP {exc.code}: {text[:500]}") from None
            problem = f"HTTP {exc.code}: {text[:200]}"
            wait = retry_after(exc.headers, wait)
        except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as exc:
            problem = f"{type(exc).__name__}: {exc}"
        else:
            reply = openai_reply(reply) if openai else reply
            if isinstance(reply, dict) and isinstance(reply.get("content"), list):
                return reply
            error = reply.get("error") if isinstance(reply, dict) else None
            if isinstance(error, dict) and not _retryable_code(error.get("code")):
                print(f"[agent] API error from {path}: {json.dumps(error)}", flush=True)
                raise Fatal(f"API error: {json.dumps(error)[:500]}")
            problem = f"unusable response: {json.dumps(reply)[:200]}"
        if attempt < MAX_ATTEMPTS:
            wait = min(wait, remaining(deadline))
            print(f"[agent] attempt {attempt} failed ({problem}); retrying in {wait:.0f} s", flush=True)
            time.sleep(wait)
    raise Fatal(f"{path} failed {MAX_ATTEMPTS} times; last: {problem}")


_SESSION_PROCS = {}


def start_agent_session(path, timeout_s=15):
    old = _SESSION_PROCS.pop(path, None)
    if old is not None:
        if old.poll() is None:
            old.kill()
        old.wait()
    with open(path + ".log", "ab") as log:
        proc = subprocess.Popen([sys.executable, "-m", "robo.session", path],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log)
    _SESSION_PROCS[path] = proc
    end = time.monotonic() + min(15.0, timeout_s)
    while time.monotonic() < end:
        sock = connect(path)
        if sock is not None:
            return sock
        if proc.poll() is not None:
            break
        time.sleep(min(0.1, max(end - time.monotonic(), 0)))
    _SESSION_PROCS.pop(path, None)
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    return None


def restart_session(path, timeout_s):
    proc = _SESSION_PROCS.pop(path, None)
    if proc is not None:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    if timeout_s > 0:
        sock = start_agent_session(path, timeout_s)
        if sock is not None:
            sock.close()


def run_code(path, code, name, timeout_s=300, deadline=None):
    end = time.monotonic() + timeout_s
    try:
        sock = connect(path) or start_agent_session(path, min(timeout_s, remaining(deadline)))
    except OSError as exc:
        return failure(f"could not start the robo session: {exc}")
    if sock is None:
        return failure(f"the robo session did not start; see {path}.log")
    try:
        with sock:
            sock.settimeout(max(min(end - time.monotonic(), remaining(deadline)), 0.001))
            sock.sendall(json.dumps({"code": code, "name": name}).encode())
            sock.shutdown(socket.SHUT_WR)
            chunks = []
            while True:
                left = end - time.monotonic()
                if left <= 0:
                    raise socket.timeout("tool deadline reached")
                sock.settimeout(min(left, remaining(deadline)))
                chunk = sock.recv(65536)
                if not chunk:
                    return json.loads(b"".join(chunks))
                chunks.append(chunk)
    except socket.timeout:
        restart_session(path, max(min(timeout_s, (deadline - time.monotonic()) if deadline is not None else timeout_s), 0))
        return failure(f"run_python timed out after {timeout_s:g} s; the session was restarted")
    except (OSError, ValueError) as exc:
        return failure(f"the robo session closed without a reply ({exc}); see {path}.log")


def parse_call(call):
    if call.get("name") != "run_python":
        return None, f"unknown tool {call.get('name')!r}; the only tool is run_python"
    args = call.get("input")
    if not isinstance(args, dict) or not isinstance(args.get("code"), str):
        return None, 'the tool input must be a JSON object with a string field "code"'
    return args["code"], None


def clip(text):
    if not isinstance(text, str) or len(text) <= CLIP:
        return text
    return f"[truncated: the first {len(text) - CLIP} characters are omitted]\n" + text[-CLIP:]


def tool_content(reply, turns_left=None):
    content = {"ok": reply.get("ok"), "stdout": clip(reply.get("stdout")), "stderr": clip(reply.get("stderr")),
               "error": clip(reply.get("error"))}
    for k in ("steps_used", "steps_left", "sim_s_left"):
        content[k] = reply.get(k)
    content["turns_left"] = turns_left
    return json.dumps(content, ensure_ascii=False)


def encoded_size(path):
    return 4 * ((len(jpeg_bytes(str(path))) + 2) // 3) + 32


def choose_views(shots, budget, count):
    views = [(camera if len(shots) == 1 else f"obs() call {i}: {camera}", path)
             for i, shot in enumerate(shots, 1) for camera, path in shot.items()]
    chosen, total = set(), 0
    for index in range(len(views) - 1, -1, -1):
        try:
            size = encoded_size(views[index][1])
        except OSError:
            continue
        if len(chosen) < min(MAX_IMAGES_PER_MESSAGE, count) and total + size <= min(MAX_IMAGE_BYTES_PER_MESSAGE, budget):
            chosen.add(index)
            total += size
    return ([view for i, view in enumerate(views) if i in chosen],
            [view for i, view in enumerate(views) if i not in chosen], total)


def image_set(shots, turn, step, budget, count):
    views, left_out, size = choose_views(shots, budget, count)
    return {"turn": turn, "step": step, "views": views, "left_out": left_out, "bytes": size}


def set_record(image_set, head):
    lines = [f"{head} (step {image_set['step']}), saved as:"]
    lines += [f"- {label}: {path}" for label, path in image_set["views"]]
    lines += [f"- {label}: {path} (not shown: image limit reached)" for label, path in image_set["left_out"]]
    return "\n".join(lines)


JPEG_QUALITY = 90


@functools.lru_cache(maxsize=512)
def jpeg_bytes(path):
    if str(path).lower().endswith((".jpg", ".jpeg")):
        return Path(path).read_bytes()
    with Image.open(path) as im:
        out = io.BytesIO()
        im.convert("RGB").save(out, "JPEG", quality=JPEG_QUALITY)
    return out.getvalue()


def image_part(path):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.b64encode(jpeg_bytes(str(path))).decode("ascii")}}


def image_parts(image_set):
    parts = []
    for label, path in image_set["views"]:
        parts.append({"type": "text", "text": f"{label}:"})
        try:
            parts.append(image_part(path))
        except OSError as exc:
            parts.append({"type": "text", "text": f"[image unavailable: {exc}]"})
    return parts


def make_room(messages):
    spots = [(m["content"], k) for m in messages if m.get("role") == "user" and isinstance(m.get("content"), list)
             for k, part in enumerate(m["content"]) if part.get("type") == "image"]
    old = spots[KEEP_START_IMAGES:max(KEEP_START_IMAGES, len(spots) - KEEP_RECENT_IMAGES)]
    removed = 0
    if old:
        for content, k in old:
            content[k] = {"type": "text", "text": REPLACED}
        for m in messages:
            if m.get("role") == "assistant" and isinstance(m.get("content"), list):
                kept = [b for b in m["content"] if b.get("type") not in ("thinking", "redacted_thinking")]
                removed += len(m["content"]) - len(kept)
                m["content"] = kept or [{"type": "text", "text": "(empty reply)"}]
    left = [content[k] for content, k in spots if content[k].get("type") == "image"]
    return len(old), len(left), sum(len(part["source"]["data"]) + 32 for part in left), removed


def anchored(message):
    content = message["content"]
    parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
    return {**message, "content": [*parts[:-1], {**parts[-1], "cache_control": CACHE}]}


class Agent:
    def __init__(self, cfg):
        self.cfg = cfg
        self.run_dir = Path(cfg["run_dir"])
        self.dir = self.run_dir / "agent"
        self.start = time.monotonic()
        self.messages = []
        self.image_bytes = 0
        self.image_count = 0
        self.shown = []
        self.anchor = None
        self.finished = False
        self.steps_left = None
        self.idle = 0
        self.stats = {"turns": 0, "text_replies": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0,
                      "wall_s": 0.0, "model": cfg.get("model"), "end_reason": None}

    def run(self):
        try:
            reason = self.loop()
        except Terminated:
            reason = "terminated"
        except DeadlineExpired:
            reason = "max_wall_s"
        except Exception as exc:
            print(traceback.format_exc(), end="", flush=True)
            reason = f"error: {type(exc).__name__}: {exc}"
        self.stats["end_reason"] = reason
        try:
            self.write_summary()
        except OSError as exc:
            print(f"[agent] could not write the summary: {exc}", flush=True)
        print(f"[agent] stop: {reason}", flush=True)
        if not self.finished and reason != "terminated":
            self.robo_done(reason)
        return 1 if reason.startswith("error") else 0

    def loop(self):
        cfg = self.cfg
        os.environ["HPP_TASK"] = str(cfg.get("task") or "")
        self.dir.mkdir(parents=True, exist_ok=True)
        if not cfg.get("key_file"):
            raise Fatal("no API key file: set HPP_API_KEY_FILE or deploy.yml key_file")
        key = Path(cfg["key_file"]).read_text().strip()
        if not key:
            raise Fatal("the key file is empty")
        system = build_system_prompt(cfg)
        (self.run_dir / "prompt.md").write_text(system, encoding="utf-8")
        self.messages = [{"role": "system", "content": system},
                         {"role": "user", "content": f"Task instruction: {cfg['instruction']}\n"
                                                     "Begin. Act by calling run_python."}]
        self.anchor = self.messages[-1]
        self.start_look()
        self.write_summary()
        while True:
            reason = self.budget_stop() or self.turn(key)
            if reason:
                return reason

    def budget_stop(self):
        if self.stats["turns"] >= self.cfg["max_turns"]:
            return "max_turns"
        if self.wall() >= self.cfg["max_wall_s"]:
            return "max_wall_s"
        if self.stats["cost_usd"] > self.cfg["max_cost_usd"]:
            return "max_cost_usd"
        return None

    def turn(self, key):
        self.stats["turns"] += 1
        anchors = [self.anchor] if self.cfg.get("cache") and self.cfg.get("cache_anchors", True) and self.anchor else []
        request = {"messages": len(self.messages), "images": self.shown}
        t0 = time.monotonic()
        try:
            response = chat(self.cfg, key, self.messages, anchors, deadline=self.deadline)
        except Fatal as exc:
            if not anchors or "cache_control" not in str(exc):
                raise
            print(f"[agent] the API refused the cache anchors ({str(exc)[:200]}); continuing without them", flush=True)
            self.cfg["cache_anchors"] = False
            response = chat(self.cfg, key, self.messages, deadline=self.deadline)
        latency = time.monotonic() - t0
        usage = response.get("usage") or {}
        self.add_usage(usage)
        self.write_summary()
        blocks = response["content"]
        calls = [b for b in blocks if b.get("type") == "tool_use"]
        assistant = {"content": "".join(b.get("text") or "" for b in blocks if b.get("type") == "text"),
                     "reasoning": "".join(b.get("thinking") or "" for b in blocks if b.get("type") == "thinking"),
                     "tool_calls": calls}
        record = {"turn": self.stats["turns"], "time": now(), "latency_s": round(latency, 2), "request": request,
                  "assistant": {k: v for k, v in assistant.items() if v},
                  "finish_reason": response.get("stop_reason"), "usage": usage, "tools": []}
        self.messages.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "(empty reply)"}]})
        if calls:
            reason = self.run_calls(calls, record["tools"])
        else:
            self.stats["text_replies"] += 1
            reason = "max_text_replies" if self.stats["text_replies"] >= self.cfg["max_text_replies"] else None
            if reason is None:
                self.note(REMINDER)
        reason = reason or self.idle_stop(record["tools"])
        self.log(record)
        self.write_summary()
        self.progress(record)
        return reason

    def idle_stop(self, tools):
        left = next((t["reply"]["steps_left"] for t in reversed(tools)
                     if isinstance(t.get("reply"), dict) and t["reply"].get("steps_left") is not None), self.steps_left)
        stuck = left is not None and left == self.steps_left and left < IDLE_STEPS
        self.idle = self.idle + 1 if stuck else 0
        self.steps_left = left
        return "idle_few_steps" if self.idle >= IDLE_TURNS else None

    def note(self, text, parts=(), images=None):
        self.shown = [path for _, path in images["views"]] if images else []
        self.image_bytes += images["bytes"] if images else 0
        self.image_count += len(images["views"]) if images else 0
        self.anchor = {"role": "user", "content": [*parts, *(image_parts(images) if images else []),
                                                   {"type": "text", "text": text}]}
        self.messages.append(self.anchor)

    def start_look(self):
        try:
            reply = Robo(self.cfg["robo_url"]).obs()
        except Exception as exc:
            print(f"[agent] start obs failed: {type(exc).__name__}: {exc}", flush=True)
            return
        result = reply.get("result") if isinstance(reply, dict) and reply.get("ok") else None
        if not isinstance(result, dict) or not isinstance(result.get("images"), dict):
            print(f"[agent] start obs failed: {reply.get('error') if isinstance(reply, dict) else reply}", flush=True)
            return
        arms = {arm: {"tcp": s.get("tcp"), "gripper": s.get("gripper")}
                for arm, s in (result.get("arms") or {}).items() if isinstance(s, dict)}
        start = image_set([result["images"]], 0, reply.get("steps_used"),
                          MAX_EPISODE_IMAGE_BYTES, MAX_EPISODE_IMAGES)
        self.note(set_record(start, "The scene at the start (robo.obs(), taken for you; it used no steps)")
                  + f"\nArms: {json.dumps(arms)}. steps_left: {reply.get('steps_left')}.", images=start)

    def run_calls(self, calls, results):
        shots, steps, reason, answers = [], None, None, []
        for k, call in enumerate(calls, 1):
            code, problem = parse_call(call)
            t0 = time.monotonic()
            if problem:
                reply, content = None, json.dumps({"ok": False, "error": problem})
            else:
                timeout = min(float(self.cfg.get("tool_timeout_s", 900)), remaining(self.deadline))
                reply = run_code(self.cfg["session"], code, f"turn {self.stats['turns']} call {k}",
                                 timeout_s=timeout, deadline=self.deadline)
                content = tool_content(reply, self.cfg["max_turns"] - self.stats["turns"])
                shots.extend(shot for shot in reply.get("images") or [] if isinstance(shot, dict))
                steps = reply.get("steps_used", steps)
            answers.append({"type": "tool_result", "tool_use_id": call.get("id"), "content": content})
            results.append({"id": call.get("id"), "code": code, "error": problem,
                            "exec_s": round(time.monotonic() - t0, 2), "reply": reply})
            if reply and (reply.get("done") or reply.get("ended")):
                self.finished = True
                reason = "ended" if reply.get("ended") else "done"
                break
        turn = self.stats["turns"]
        images, room = None, ""
        if shots:
            views, _, size = choose_views(shots, MAX_EPISODE_IMAGE_BYTES, MAX_EPISODE_IMAGES)
            if (self.image_count + len(views) > MAX_EPISODE_IMAGES
                    or self.image_bytes + size > MAX_EPISODE_IMAGE_BYTES):
                room = self.make_room()
            images = image_set(shots, turn, steps, MAX_EPISODE_IMAGE_BYTES - self.image_bytes,
                               MAX_EPISODE_IMAGES - self.image_count)
        self.note((set_record(images, f"Turn {turn} images") if images else f"Turn {turn}: no new images.") + room,
                  answers, images)
        return reason

    def make_room(self):
        replaced, self.image_count, self.image_bytes, thinking = make_room(self.messages)
        if not replaced:
            return ""
        self.stats["image_trims"] = self.stats.get("image_trims", 0) + 1
        print(f"[agent] made room: {replaced} images replaced by notes, {self.image_count} kept, "
              f"{thinking} thinking blocks removed", flush=True)
        return (f"\nTo make room for these, {replaced} older pictures in this conversation were replaced by notes; "
                "their files are still where the messages list them.")

    def add_usage(self, usage):
        s = self.stats
        read = int(usage.get("cache_read_input_tokens") or 0)
        write = int(usage.get("cache_creation_input_tokens") or 0)
        s["prompt_tokens"] += int(usage.get("input_tokens") or 0) + read + write
        s["completion_tokens"] += int(usage.get("output_tokens") or 0)
        s["cost_usd"] = round(s["cost_usd"] + float(usage.get("cost") or 0.0), 6)
        s["cached_tokens"] = s.get("cached_tokens", 0) + read
        s["cache_write_tokens"] = s.get("cache_write_tokens", 0) + write

    def robo_done(self, reason):
        try:
            robo = Robo(self.cfg["robo_url"])
            reply = robo.done(note=reason)
            if (reply.get("error") or {}).get("code") == "confirm":
                reply = robo.done(note=reason)
            print(f"[agent] robo.done: ok={reply.get('ok')}", flush=True)
        except Exception as exc:
            print(f"[agent] robo.done failed: {type(exc).__name__}: {exc}", flush=True)

    def wall(self):
        return time.monotonic() - self.start

    @property
    def deadline(self):
        return self.start + float(self.cfg["max_wall_s"])

    def write_summary(self):
        self.stats["wall_s"] = round(self.wall(), 1)
        path = self.dir / "summary.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.stats, indent=1) + "\n")
        os.replace(tmp, path)

    def log(self, record):
        with open(self.dir / "transcript.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def progress(self, record):
        line = f"[agent] turn {record['turn']} {record['latency_s']:.1f}s ${self.stats['cost_usd']:.4f}"
        if not record["tools"]:
            line += f" | text reply {self.stats['text_replies']}/{self.cfg['max_text_replies']}"
        for t in record["tools"]:
            reply = t["reply"] or {}
            head = (t["code"] or t["error"] or "").strip().splitlines()
            line += (f" | {'ok' if reply.get('ok') else 'FAIL'} {t['exec_s']:.1f}s"
                     f" steps_left={reply.get('steps_left')} {head[0][:60] if head else ''}")
        print(line, flush=True)


def main(argv):
    if len(argv) != 1:
        print("usage: python -m robo.agent CONFIG_JSON", file=sys.stderr)
        return 2
    cfg = load_config(argv[0])
    signal.signal(signal.SIGTERM, _terminate)
    print(f"[agent] {now()} model {cfg.get('model')}, task {cfg.get('task')}", flush=True)
    return Agent(cfg).run()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

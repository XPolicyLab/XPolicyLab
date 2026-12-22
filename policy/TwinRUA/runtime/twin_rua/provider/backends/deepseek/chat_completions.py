"""DeepSeek Chat settings and session-owned Files API image transport."""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any

from twin_rua.provider.conversions import responses_chat
from twin_rua.provider.contracts import DecodedResponse, EncodedRequest
from twin_rua.provider.backends.deepseek.files import DeepSeekFiles
from twin_rua.services.http import HttpTransport


def _static_cal_dedup_enabled() -> bool:
    value = os.environ.get("RD_TWIN_BATCH9_GUARD", "0").strip().casefold()
    if value in ("1", "true", "on"):
        return True
    if value in ("0", "false", "off", ""):
        return False
    raise ValueError("RD_TWIN_BATCH9_GUARD must be on or off")


def _skill_dedup_enabled() -> bool:
    value = os.environ.get("RD_SKILL_DEDUP", "0").strip().casefold()
    if value in ("1", "true", "on"):
        return True
    if value in ("0", "false", "off", ""):
        return False
    raise ValueError("RD_SKILL_DEDUP must be on or off")


def _static_cal_paths(receipt: dict[str, Any]):
    cams = receipt.get("camera_calibration")
    if isinstance(cams, dict):
        for cname, cam in cams.items():
            if not isinstance(cam, dict):
                continue
            if isinstance(cam.get("intrinsic_K"), list):
                yield ("camera_calibration", cname, "intrinsic_K"), cam, "intrinsic_K"
            if cname == "head" and isinstance(cam.get("T_world_from_optical"), list):
                yield ("camera_calibration", "head", "T_world_from_optical"), cam, "T_world_from_optical"
    arms = (receipt.get("state") or {}).get("arms") if isinstance(receipt.get("state"), dict) else None
    if isinstance(arms, dict):
        for aname, arm in arms.items():
            meta = arm.get("metadata") if isinstance(arm, dict) else None
            if isinstance(meta, dict) and isinstance(meta.get("T_world_from_root"), list):
                yield ("state", "arms", aname, "metadata", "T_world_from_root"), meta, "T_world_from_root"


def _dedup_tool_text(
    text: str,
    call_id: str,
    batch: int,
    anchors: dict[tuple, tuple[str, int, str]],
    *,
    dedup_cal: bool = True,
    dedup_skill: bool = False,
) -> str:
    has_cal = dedup_cal and ("camera_calibration" in text or "T_world_from_root" in text)
    has_skill = dedup_skill and ('"sha256"' in text and '"content"' in text and '"path"' in text)
    if not call_id or (not has_cal and not has_skill):
        return text
    prefix, body = "", text
    if text.startswith("Wall time: "):
        prefix, sep, body = text.partition("\nOutput:\n")
        if not sep:
            return text
        prefix += sep
    try:
        outer = json.loads(body)
        wrapped = isinstance(outer, list)
        if wrapped:
            if len(outer) != 1 or not isinstance(outer[0], dict) or outer[0].get("type") != "text" or not isinstance(outer[0].get("text"), str):
                return text
            receipt = json.loads(outer[0]["text"])
        else:
            receipt = outer
        if not isinstance(receipt, dict):
            return text
        changed = False
        if has_cal:
            for path, parent, key in _static_cal_paths(receipt):
                sig = json.dumps(parent[key], separators=(",", ":"), allow_nan=False)
                prev = anchors.get(path)
                if prev is None or prev[0] != sig:
                    anchors[path] = (sig, batch, call_id)
                elif prev[1] < batch:
                    parent[key] = {"same_as_call": prev[2]}
                    changed = True
        if has_skill:
            spath = receipt.get("path")
            sha = receipt.get("sha256")
            content = receipt.get("content")
            if (isinstance(spath, str) and spath.endswith(".md")
                    and isinstance(sha, str) and len(sha) == 64
                    and isinstance(content, str) and len(content) > 256):
                skey = ("read_skill", spath)
                prev = anchors.get(skey)
                if prev is None or prev[0] != sha:
                    anchors[skey] = (sha, batch, call_id)
                elif prev[1] < batch:
                    receipt["content"] = (
                        f"[Skill {spath!r} (sha256={sha[:12]}) is already loaded in full in this context window "
                        f"at call {prev[2]}; reuse that earlier read.]"
                    )
                    receipt["same_as_call"] = prev[2]
                    changed = True
        if not changed:
            return text
        encoded = json.dumps(receipt, ensure_ascii=False, separators=(",", ":"))
        if wrapped:
            outer[0]["text"] = encoded
            encoded = json.dumps(outer, ensure_ascii=False, separators=(",", ":"))
        return prefix + encoded
    except (ValueError, TypeError):
        return text


_CHECKPOINT_SKILL_SPLIT = re.compile(r"(?:^|\n\n)Earlier read_skill result for ([^\n]+\.md)\n")


def _msg_text(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


def _seed_checkpoint_skill_anchors(
    msg: dict[str, Any],
    batch: int,
    anchors: dict[tuple, tuple[str, int, str]],
) -> None:
    text = _msg_text(msg)
    if "Earlier read_skill result for " not in text:
        return
    parts = _CHECKPOINT_SKILL_SPLIT.split(text)
    for i in range(1, len(parts) - 1, 2):
        spath, content = parts[i].strip(), parts[i + 1]
        if spath.endswith(".md") and len(content) > 256:
            sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
            anchors[("read_skill", spath)] = (sha, batch, "operator_checkpoint")


def dedup_static_calibration_messages(
    messages: list[dict[str, Any]],
    *,
    dedup_cal: bool = True,
    dedup_skill: bool = False,
) -> None:
    """Prefix-preserving wire dedup of static calibration matrices & duplicate read_skill within one compaction window."""
    anchors: dict[tuple, tuple[str, int, str]] = {}
    checkpoint_skill_anchors: dict[tuple, tuple[str, int, str]] = {}
    batch = 0
    for msg in messages:
        role = msg.get("role")
        if role in ("system", "developer", "user"):
            text = _msg_text(msg)
            if role in ("system", "developer") and text.lstrip().startswith("<OPERATOR_AUTHORITATIVE_CHECKPOINT_STATE>"):
                continue
            anchors.clear()
            if dedup_skill and role == "user":
                if text.startswith("Another language model started to solve this problem"):
                    checkpoint_skill_anchors.clear()
                elif "Earlier read_skill result for " in text:
                    checkpoint_skill_anchors.clear()
                    _seed_checkpoint_skill_anchors(msg, batch, checkpoint_skill_anchors)
                if checkpoint_skill_anchors:
                    anchors.update(checkpoint_skill_anchors)
        elif role == "assistant":
            batch += 1
        elif role == "tool":
            call_id = msg.get("tool_call_id") or ""
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"] = _dedup_tool_text(
                    content, call_id, batch, anchors, dedup_cal=dedup_cal, dedup_skill=dedup_skill
                )
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        part["text"] = _dedup_tool_text(
                            part["text"], call_id, batch, anchors, dedup_cal=dedup_cal, dedup_skill=dedup_skill
                        )


def _is_compaction_messages(messages: list[dict[str, Any]], tools: Any) -> bool:
    if tools or not messages:
        return False
    msg = messages[-1]
    if not isinstance(msg, dict) or msg.get("role") != "user":
        return False
    content = msg.get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    else:
        text = ""
    return "CONTEXT CHECKPOINT COMPACTION" in text


def preserve_compaction_reasoning(messages: list[dict[str, Any]]) -> None:
    """Fold prior assistant reasoning_content into content for compaction calls so DeepSeek retains it."""
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        reasoning = msg.pop("reasoning_content", None)
        if not isinstance(reasoning, str) or not reasoning.strip():
            continue
        block = f"[prior reasoning]\n{reasoning.strip()}\n[/prior reasoning]"
        content = msg.get("content")
        if isinstance(content, str):
            msg["content"] = f"{block}\n\n{content}" if content.strip() else block
        elif isinstance(content, list):
            msg["content"] = [{"type": "text", "text": block}, *content]
        else:
            msg["content"] = block


class DeepSeekChatCompletionsAdapter:
    profile_name = "deepseek.chat_completions"

    def target_url(self, upstream_base_url: str, request_path: str) -> str:
        return responses_chat.target_url(upstream_base_url, request_path)

    def encode_request(self, request: dict[str, Any]) -> EncodedRequest:
        encoded = responses_chat.encode_request(request)
        body = encoded.body
        dedup_cal = _static_cal_dedup_enabled()
        dedup_skill = _skill_dedup_enabled()
        if (dedup_cal or dedup_skill) and isinstance(body.get("messages"), list):
            dedup_static_calibration_messages(body["messages"], dedup_cal=dedup_cal, dedup_skill=dedup_skill)
        if isinstance(body.get("messages"), list) and _is_compaction_messages(body["messages"], body.get("tools")):
            preserve_compaction_reasoning(body["messages"])
        effort = (request.get("reasoning") or {}).get("effort", "high")
        effort = "high" if effort == "max" else effort
        body["thinking"] = {"type": "disabled" if effort == "none" else "enabled"}
        if effort != "none":
            body["reasoning_effort"] = effort
        body.setdefault("max_tokens", 65536)
        if body["stream"]:
            body["stream_options"] = {"include_usage": True}
        return encoded

    def decode_response(self, response: bytes, decode_state: dict[str, Any]) -> DecodedResponse:
        return responses_chat.decode_response(response, decode_state)

    def open_session(self, transport: HttpTransport, base_url: str) -> DeepSeekFiles:
        return DeepSeekFiles(transport, base_url)

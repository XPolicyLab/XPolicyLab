"""Qwen-3.8-Max-0902 client via DashScope MultiModalConversation API."""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import dashscope
import numpy as np
from PIL import Image

from tvwla.llm.protocol import extract_json_object


class QwenMultimodalClient:
    """Frozen VLM/LLM adapter invoking `qwen3.8-max-0902` via DashScope MultiModalConversation."""

    DEFAULT_BASE_URL = "https://llm-rjwzwzgyuh2m7sfv.cn-beijing.maas.aliyuncs.com/api/v1"
    DEFAULT_MODEL = "qwen3.8-max-0902"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        enable_thinking: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 384,
        max_image_side: int = 320,
    ) -> None:
        self.api_key = api_key or os.getenv("DASHSCOPE_API_KEY", "")
        self.model = model
        self.base_url = base_url
        self.enable_thinking = enable_thinking
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_image_side = max_image_side

    def call_raw(
        self,
        prompt: str,
        image: Optional[np.ndarray | str | Path] = None,
        system_prompt: Optional[str] = None,
        enable_thinking: Optional[bool] = None,
        max_tokens: Optional[int] = None,
        images: Optional[List[Tuple[str, np.ndarray | str | Path]]] = None,
        history: Optional[List[Dict[str, str]]] = None,
        max_image_side: Optional[int] = None,
    ) -> str:
        """Invoke DashScope MultiModalConversation (single- or multi-image, optional text history)."""
        if not self.api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is not set; configure .env or environment.")

        dashscope.base_http_api_url = self.base_url
        img_side = self.max_image_side if max_image_side is None else int(max_image_side)

        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": [{"text": system_prompt}]})
        if history:
            for turn in history:
                role = turn.get("role", "user")
                text = str(turn.get("text", ""))
                if text:
                    messages.append({"role": role, "content": [{"text": text}]})

        user_content: List[Dict[str, Any]] = []
        if images:
            for label, img_item in images:
                user_content.append({"text": f"[Image: {label}]"})
                user_content.append({"image": self._encode_image(img_item, img_side)})
        elif image is not None:
            user_content.append({"image": self._encode_image(image, img_side)})
        user_content.append({"text": prompt})
        messages.append({"role": "user", "content": user_content})

        call_kwargs: Dict[str, Any] = {
            "api_key": self.api_key,
            "model": self.model,
            "messages": messages,
            "enable_thinking": self.enable_thinking if enable_thinking is None else enable_thinking,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens if max_tokens is None else max_tokens,
        }
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                response = dashscope.MultiModalConversation.call(**call_kwargs)
                status = getattr(response, "status_code", 200)
                if status != 200:
                    code = getattr(response, "code", "UNKNOWN")
                    msg = getattr(response, "message", str(response))
                    raise RuntimeError(f"Qwen-3.8-Max API error (status={status}, code={code}): {msg}")
                return self._extract_text(response)
            except Exception as exc:
                last_err = exc
                if attempt < 2:
                    import time

                    time.sleep(1.0 * (attempt + 1))
        assert last_err is not None
        raise last_err

    def infer_json(
        self,
        prompt: str,
        image: Optional[np.ndarray | str | Path] = None,
        system_prompt: Optional[str] = None,
        images: Optional[List[Tuple[str, np.ndarray | str | Path]]] = None,
        history: Optional[List[Dict[str, str]]] = None,
        max_tokens: Optional[int] = None,
        max_image_side: Optional[int] = None,
        enable_thinking: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Call Qwen-3.8-Max-0902 and strictly parse a JSON dictionary from its response."""
        raw = self.call_raw(
            prompt=prompt,
            image=image,
            system_prompt=system_prompt,
            enable_thinking=enable_thinking,
            max_tokens=max_tokens,
            images=images,
            history=history,
            max_image_side=max_image_side,
        )
        return extract_json_object(raw)

    @staticmethod
    def _encode_image(image: np.ndarray | str | Path, max_side: int = 320) -> str:
        if isinstance(image, str) and image.startswith(("http://", "https://", "data:")):
            return image
        if isinstance(image, (Path, str)):
            p = Path(str(image).removeprefix("file://"))
            mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
            b64_raw = base64.b64encode(p.read_bytes()).decode("ascii")
            return f"data:{mime};base64,{b64_raw}"
        pil_img = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB")
        if max(pil_img.size) > max_side:
            pil_img.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=78, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    @staticmethod
    def _extract_text(response: Any) -> str:
        choices = response.output.choices
        if not choices:
            raise RuntimeError(f"Empty choices in DashScope response: {response}")
        content = choices[0].message.content
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict) and "text" in block:
                    parts.append(str(block["text"]))
                elif isinstance(block, str):
                    parts.append(block)
            return "\n".join(parts)
        return str(content)

"""VLM / LLM client layer powered by Qwen-3.8-Max-0902 (DashScope MultiModalConversation)."""

from tvwla.llm.protocol import VLMClientProtocol, extract_json_object
from tvwla.llm.qwen_client import QwenMultimodalClient
from tvwla.llm.rule_fallback import DeterministicFallbackVLM

__all__ = [
    "DeterministicFallbackVLM",
    "QwenMultimodalClient",
    "VLMClientProtocol",
    "extract_json_object",
]

"""Structured multimodal generation with vLLM."""

import json
import os
from pathlib import Path


class LocalVLLM:
    name = "vllm"

    def __init__(self, path: Path, *, samples: int, seed: int, options: dict):
        path = path.resolve(strict=True)
        if not path.is_dir() or not (path / "config.json").is_file():
            raise ValueError(f"Expected a local model directory containing config.json: {path}")

        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        # Greedy annotation does not need FlashInfer sampling. Its startup profiler
        # can otherwise JIT-compile that sampler even before the first request.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        self.model_id = path.name
        self.annotation_source = f"vLLM with local checkpoint {self.model_id}"
        self.seed = seed
        self.llm = LLM(model=str(path), seed=seed, limit_mm_per_prompt={"image": samples, "video": 0},
                       **options)
        self.sampling_params = SamplingParams
        self.structured_outputs = StructuredOutputsParams

    def annotate(self, messages: list[dict], schema: dict) -> dict:
        params = self.sampling_params(
            seed=self.seed, temperature=0, max_tokens=2048,
            structured_outputs=self.structured_outputs(json=schema),
        )
        result = self.llm.chat(messages, params, chat_template_kwargs={"enable_thinking": False},
                               use_tqdm=False)[0].outputs[0]
        if result.finish_reason != "stop":
            raise ValueError(f"vLLM annotation did not complete ({result.finish_reason})")
        return json.loads(result.text)


class ServedVLLM:
    name = "served"

    def __init__(self, base_url: str, model: str, seed: int):
        from openai import OpenAI

        self.model_id = model
        self.annotation_source = f"vLLM service model {model}"
        self.seed = seed
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get("VLM_API_KEY") or "EMPTY",
                             timeout=180)

    def annotate(self, messages: list[dict], schema: dict) -> dict:
        response = self.client.chat.completions.create(
            model=self.model_id, messages=messages, seed=self.seed, temperature=0,
            max_tokens=2048, extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            response_format={"type": "json_schema", "json_schema": {
                "name": "rollout_annotation", "schema": schema, "strict": True,
            }},
        )
        choice = response.choices[0]
        if choice.finish_reason != "stop" or not choice.message.content:
            raise ValueError(f"vLLM annotation did not complete ({choice.finish_reason})")
        return json.loads(choice.message.content)

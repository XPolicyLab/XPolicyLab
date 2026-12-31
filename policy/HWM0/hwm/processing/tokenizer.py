"""Prepare Qwen prompts and select conditioning tokens."""

from dataclasses import dataclass

import torch


@dataclass
class QwenPromptPreparer:
    """Pickleable CPU prompt preparation; owns no model or CUDA tensors."""

    processor: object
    tokenizer_max_length: int
    system_prompt: str | None
    chat_template: str | None
    add_generation_prompt: bool
    feature_selection: str
    enable_thinking: bool | None

    @property
    def tokenizer(self):
        return self.processor.tokenizer

    def prepare_condition_inputs(
        self,
        conditions,
        images=None,
        *,
        observation_prompt="",
        max_pixels=448 * 448,
        continue_final_message=False,
        padding_side=None,
        append_to_generation_prompt=False,
        defer_length_check=False,
    ):
        """Render framework-owned roles and optional images, retaining protected tokens."""
        if not conditions or (images is not None and len(conditions) != len(images)):
            raise ValueError("Chat conditioning needs one condition and optional image group per sample")
        if self.feature_selection not in {"all", "user_text_and_suffix", "current_observation_and_suffix"}:
            raise ValueError(f"Unsupported role/image feature selection: {self.feature_selection}")
        select_user = self.feature_selection == "user_text_and_suffix"
        if select_user and not self.tokenizer.is_fast:
            raise ValueError("User feature selection requires a fast tokenizer with character offsets")
        options = {"tokenize": False}
        if self.enable_thinking is not None:
            options["enable_thinking"] = self.enable_thinking
        if self.chat_template is not None:
            options["chat_template"] = self.chat_template
        chats, prefixes = [], []
        groups = [[] for _ in conditions] if images is None else images
        observation_prompts = (
            [observation_prompt] * len(conditions)
            if isinstance(observation_prompt, str)
            else observation_prompt
        )
        for condition, group, observation in zip(conditions, groups, observation_prompts, strict=True):
            if (
                not isinstance(condition, dict)
                or not isinstance(condition.get("user"), str)
                or any(value is not None and not isinstance(value, str) for value in condition.values())
            ):
                raise ValueError("Chat role contents must be strings (system/assistant may be null)")
            if images is not None and (not group or any(image is None for image in group)):
                raise ValueError("Image conditioning requires current observation images")
            system = [{"role": "system", "content": condition["system"]}] if condition.get("system") else []
            content = []
            if group:
                if "<image>" in observation:
                    chunks = observation.split("<image>")
                    if len(chunks) != len(group) + 1:
                        raise ValueError("Observation placeholders must match the image count")
                    for chunk in chunks[:-1]:
                        content.extend([{"type": "text", "text": chunk}, {"type": "image"}])
                    content.append({"type": "text", "text": chunks[-1]})
                else:
                    if observation:
                        content.append({"type": "text", "text": observation})
                    content.extend({"type": "image"} for _ in group)
            content.append({"type": "text", "text": condition["user"]})
            messages = [*system, {"role": "user", "content": content}]
            continuation_marker = None
            if condition.get("assistant") is not None and not append_to_generation_prompt:
                assistant = condition["assistant"]
                if continue_final_message:
                    # Qwen templates normalize explicit think blocks, so HF's
                    # raw-final-message lookup can fail. Cut at a unique marker
                    # in the template-rendered assistant, preserving its format.
                    continuation_marker = "__HWM_ASSISTANT_CONTINUATION__"
                    while any(continuation_marker in (value or "") for value in condition.values()):
                        continuation_marker += "_"
                    assistant += continuation_marker
                messages.append({"role": "assistant", "content": [{"type": "text", "text": assistant}]})
            elif continue_final_message:
                raise ValueError("Assistant continuation requires an assistant prefix")
            chat = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=(
                    True
                    if append_to_generation_prompt
                    else (False if continue_final_message else self.add_generation_prompt)
                ),
                **options,
            )
            if continuation_marker is not None:
                if chat.count(continuation_marker) != 1:
                    raise ValueError("Cannot resolve the rendered assistant continuation boundary")
                chat = chat.partition(continuation_marker)[0]
            if append_to_generation_prompt:
                chat += condition.get("assistant") or ""
            if select_user:
                marker = "__HWM_CHAT_CONTENT_BOUNDARY__"
                while marker in chat:
                    marker += "_"
                marked = self.processor.apply_chat_template(
                    [*system, {"role": "user", "content": [{"type": "text", "text": marker}]}],
                    add_generation_prompt=self.add_generation_prompt,
                    **options,
                )
                if marked.count(marker) != 1:
                    raise ValueError("Cannot locate user content in chat template")
                prefix = marked.partition(marker)[0]
                if not chat.startswith(prefix):
                    raise ValueError("Chat template has a content-dependent prefix")
                prefixes.append(len(prefix))
            chats.append(chat)
        inputs = self.processor(
            text=chats,
            images=None if images is None else [image for group in groups for image in group],
            padding=True,
            truncation=False,
            return_tensors="pt",
            **({"padding_side": padding_side} if padding_side is not None else {}),
            **({"return_offsets_mapping": True} if select_user else {}),
            **(
                {"images_kwargs": {"max_pixels": max_pixels, "do_resize": True}} if images is not None else {}
            ),
        )
        if not defer_length_check and inputs["input_ids"].shape[1] > self.tokenizer_max_length:
            raise ValueError("tokenizer_max_len would truncate chat conditions; increase it")
        selected = inputs["attention_mask"].bool()
        if self.feature_selection == "current_observation_and_suffix":
            # Images expand to varying token counts. Current begins immediately after
            # the first (anchor) image's closing token in the two-image prompt.
            ends = inputs["input_ids"].eq(self.tokenizer.convert_tokens_to_ids("<|vision_end|>")) & selected
            if not (ends.sum(1) == 2).all():
                raise ValueError("Current observation selection requires an anchor and a current image")
            selected = selected & (torch.arange(selected.shape[1])[None] > ends.long().argmax(1)[:, None])
        if select_user:
            offsets = inputs.pop("offset_mapping")
            content_tokens = selected & (offsets[..., 1] > torch.tensor(prefixes)[:, None])
            if not content_tokens.any(dim=1).all():
                raise ValueError("No user content tokens remain")
            first = content_tokens.long().argmax(dim=1)
            selected &= torch.arange(selected.shape[1], device=selected.device)[None] >= first[:, None]
        return inputs, selected

"""Three-view Qwen inputs for the RoboDojo joint T5/VLM policy."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .qwen_features import QwenFeatureEncoder, prepare_images
from .qwen_prompt import QwenObservationProcessor

IMAGE_SIZE = (448, 512)
QUESTION = "Based on the robot's progress, give one specific command for the current step."


def compose_tshape(head, left_wrist, right_wrist):
    canvas = Image.new("RGB", IMAGE_SIZE)
    for view, size, xy in ((head, (448, 336), (0, 4)),
                           (left_wrist, (224, 168), (0, 340)),
                           (right_wrist, (224, 168), (224, 340))):
        if not isinstance(view, Image.Image):
            view = np.asarray(view)
            if view.dtype != np.uint8 or view.ndim != 3 or view.shape[-1] != 3:
                raise ValueError("Expected three native uint8 RGB camera views")
            view = Image.fromarray(view)
        canvas.paste(view.convert("RGB").resize(size, Image.Resampling.BILINEAR), xy)
    return canvas


class TShapePromptCodec(QwenObservationProcessor):
    def __init__(self, processor):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.pad_id = self.tokenizer.pad_token_id
        self.image_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.merge = processor.image_processor.merge_size
        if (processor.image_processor.patch_size, self.merge) != (16, 2):
            raise ValueError("Three-view Qwen requires patch size 16 and merge size 2")

    @lru_cache(maxsize=256)
    def prompt(self, instruction, history_count=0):
        instruction = instruction.strip()
        if not instruction or not 0 <= history_count <= 20:
            raise ValueError("Expected an instruction and at most 20 history frames")
        image = "<|vision_start|><|image_pad|><|vision_end|>"
        history = f"Recent views (1 fps, oldest first): {image * history_count}\n" if history_count else ""
        content = f"{history}Current view: {image}\nOverall goal: {instruction}\n{QUESTION}"
        text = self.processor.apply_chat_template([{"role": "user", "content": content}],
                                                  tokenize=False, add_generation_prompt=True)
        encoded = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        start = text.index("Overall goal: ") + len("Overall goal: ")
        end = start + len(instruction)
        tokens, positions, image_index = [], [], 0
        for token, (lo, hi) in zip(encoded["input_ids"], encoded["offset_mapping"], strict=True):
            if token == self.image_id:
                tokens.extend([token] * (16 if image_index < history_count else 224))
                image_index += 1
            else:
                if lo < end and hi > start:
                    positions.append(len(tokens))
                tokens.append(token)
        if image_index != history_count + 1 or not positions or len(tokens) > 1024:
            raise ValueError("Invalid image count, instruction span or prompt length for three-view Qwen")
        return torch.tensor(tokens), torch.tensor(positions)

    def images(self, current, history):
        frames = [*history, current]
        if any(frame.size != IMAGE_SIZE or frame.mode != "RGB" for frame in frames):
            raise ValueError("Expected RGB mosaics of size 448 by 512")
        encoded = self.processor.image_processor(images=frames, return_tensors="pt", do_resize=False)
        grids = encoded["image_grid_thw"]
        if grids.tolist() != [[1, 32, 28]] * len(frames):
            raise ValueError("Unexpected three-view Qwen vision grid")
        language_grids = grids.clone()
        language_grids[:-1] = grids.new_tensor([1, 8, 8])
        return {"pixel_values": encoded["pixel_values"], "vision_grid": grids,
                "language_grid": language_grids, "history_mask": torch.tensor([True] * len(history) + [False])}


class TShapeVLMFeatureEncoder(QwenFeatureEncoder):
    processor_class = TShapePromptCodec

    def __init__(self, *, checkpoint_dir, input_color_order="rgb", feature_identity=None):
        if input_color_order != "rgb":
            raise ValueError("Three-view Qwen requires RGB")
        super().__init__(checkpoint_dir=checkpoint_dir, input_color_order=input_color_order)

    @staticmethod
    def _processor_dir(checkpoint_dir):
        return Path(checkpoint_dir) / "qwen_processor"

    @staticmethod
    def _prepare_images(images, input_range, color_order):
        if images.shape[-2:] != (512, 448):
            raise ValueError("Expected precomposed three-view mosaics")
        return prepare_images(images, input_range, color_order, size=None)

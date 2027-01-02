"""Online UMT5 conditioning for positive instructions and the empty CFG prompt."""

import html
from pathlib import Path

import ftfy
import regex
import torch
from tokenizers import Tokenizer
from transformers import UMT5EncoderModel


class TextEncoder:
    """Encode the last instruction once and reuse its UMT5 features across replans."""

    def __init__(self, directory: Path, tokenizer: Path, config: dict, device: torch.device) -> None:
        self.tokenizer = Tokenizer.from_file(str(tokenizer / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=config["max_length"])
        self.tokenizer.enable_padding(
            length=config["max_length"], pad_id=config["pad_token_id"], pad_token="<pad>"
        )
        model = UMT5EncoderModel.from_pretrained(directory, local_files_only=True, dtype=torch.bfloat16)
        if model.config.d_model != 4096 or model.config.pad_token_id != config["pad_token_id"]:
            raise ValueError("Incompatible UMT5 feature size or padding token")
        self.model = model.to(device).eval()
        self.device = device
        self._last_instruction: str | None = None
        self._features: torch.Tensor

    @torch.no_grad()
    def encode(self, instruction: str) -> torch.Tensor:
        """Return FP32 [tokens, hidden] features without padding, including special tokens."""
        if instruction != self._last_instruction:
            # Some prompts contain nested HTML escapes. Resolve both levels before collapsing whitespace.
            text = html.unescape(html.unescape(ftfy.fix_text(instruction))).strip()
            tokens = self.tokenizer.encode(regex.sub(r"\s+", " ", text).strip())
            ids = torch.tensor([tokens.ids], device=self.device)
            mask = torch.tensor([tokens.attention_mask], device=self.device)
            hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
            # The denoiser pads with zeros, so discard UMT5's hidden states for padding tokens.
            self._features = hidden[0, : sum(tokens.attention_mask)].float()
            self._last_instruction = instruction
        return self._features

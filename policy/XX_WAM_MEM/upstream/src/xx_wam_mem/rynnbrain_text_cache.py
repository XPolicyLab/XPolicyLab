"""Build matching text-only RynnBrain-8B training and inference caches."""

import argparse
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch

from .data import DEFAULT_PROMPT, validate_text_cache
from .inference_text_cache import (
    FORMAT, RYNNBRAIN_FORMAT, file_sha256, tensor_digest, validate_payload,
)
from .joint_data import validate_joint_prepared

REVISION = "04f588d50bf6f31b6b9f03f4d16d98dd0d22bcfe"
MODEL = "Alibaba-DAMO-Academy/RynnBrain-8B"
INFERENCE_FILENAME = "inference_text_cache_bf16_rynnbrain8b.pt"
FEATURE_SCALE = 0.02305


def encoder_assets(directory):
    files = ["config.json", "model.safetensors.index.json", "added_tokens.json", "merges.txt",
             "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"]
    files.extend(f"model-{i:05d}-of-00004.safetensors" for i in range(1, 5))
    hashes = {name: file_sha256(directory / name) for name in files}
    # This is the digest of the sorted SHA-256 inventory for this exact Hub revision.
    if hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != (
        "2e097c07d7ba8846f60edc572e9bcaa56e6f6159e6674a373f427375ef7a40cf"
    ):
        raise ValueError(f"RynnBrain model assets differ from {MODEL}@{REVISION}")
    return dict(model=MODEL, revision=REVISION, sha256=hashes)


def encoding_contract(max_len=128):
    if int(max_len) != 128:
        raise ValueError("RynnBrain inference text cache requires tokenizer_max_len=128")
    encoder_code = inspect.getsource(encode_entry) + inspect.getsource(scale_features)
    return dict(dtype="bfloat16", tokenizer_max_len=128, hidden_dim=4096, batch_size=1,
                prompt_template=DEFAULT_PROMPT, input="full_prompt_text_only", chat_template=False,
                add_special_tokens=False, truncation=False, layer="last_hidden_state",
                attention="sdpa", padding="zero_embeddings_all_true_mask", feature_scale=FEATURE_SCALE,
                encoder_code_sha256=hashlib.sha256(encoder_code.encode()).hexdigest())


def scale_features(hidden):
    return (hidden.float() * FEATURE_SCALE).to(torch.bfloat16)


@torch.inference_mode()
def encode_entry(model, ids):
    inputs = torch.tensor([ids], device=model.device)
    hidden = model(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                   use_cache=False, return_dict=True).last_hidden_state
    if tuple(hidden.shape) != (1, len(ids), 4096) or hidden.dtype != torch.bfloat16:
        raise ValueError("Unexpected RynnBrain text representation")
    context = torch.zeros((1, 128, 4096), dtype=torch.bfloat16)
    context[:, :len(ids)] = scale_features(hidden).cpu()
    mask = torch.ones((1, 128), dtype=torch.bool)
    return dict(context=context, context_mask=mask, sha256=tensor_digest(context, mask))


def build_inference(path, reference, tokens, assets, contract, device):
    reference_sha = file_sha256(reference)

    def read_saved(filename):
        payload = torch.load(filename, weights_only=True, map_location="cpu")
        entries = validate_payload(payload, contract, assets, RYNNBRAIN_FORMAT)
        if entries.keys() != tokens.keys() or payload["provenance"]["reference_sha256"] != reference_sha:
            raise ValueError("RynnBrain inference prompt inventory or source mismatch")
        for prompt, ids in tokens.items():
            if entries[prompt]["context"][:, len(ids):].count_nonzero():
                raise ValueError(f"Nonzero inference padding for {prompt!r}")
        return entries

    if path.exists():
        return read_saved(path)

    import transformers
    from transformers import Qwen3VLForConditionalGeneration

    encoder, info = Qwen3VLForConditionalGeneration.from_pretrained(
        path.parent, local_files_only=True, dtype=torch.bfloat16, device_map={"": device},
        attn_implementation="sdpa", output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Incomplete RynnBrain weights: {info}")
    model = encoder.model.eval()
    entries = {}
    for prompt, ids in tokens.items():
        entries[prompt] = encode_entry(model, ids)
        if len(entries) % 32 == 0:
            print(f"Encoded {len(entries)}/{len(tokens)} prompts", flush=True)
    payload = dict(format=RYNNBRAIN_FORMAT, contract=contract, assets=assets, entries=entries,
                   provenance=dict(reference_sha256=reference_sha, mode="RynnBrain text only"),
                   environment=dict(torch=str(torch.__version__), transformers=transformers.__version__,
                                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device)))
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".rynn-cache-") as tmp:
        staged = Path(tmp) / path.name
        torch.save(payload, staged)
        saved = read_saved(staged)
        for prompt, ids in tokens.items():
            if saved[prompt]["sha256"] != encode_entry(model, ids)["sha256"]:
                raise ValueError(f"Serialized cache differs from direct encoding for {prompt!r}")
        os.link(staged, path)
    return saved


def prepare_training(source, output, entries, tokens, assets, contract):
    report = validate_joint_prepared(source)
    prompts = json.loads((source / "prompts.json").read_text())
    if not prompts.keys() <= entries.keys():
        raise ValueError("Reference inference cache is missing joint training prompts")
    identity = {**report["identity"], "text_encoder": dict(assets=assets, contract=contract)}

    def check_training(directory):
        saved = validate_joint_prepared(directory)
        if (saved["identity"] != identity or saved["artifacts"] != report["artifacts"]
                or saved.get("research_artifacts", {}) != report.get("research_artifacts", {})):
            raise ValueError(f"Existing dataset differs from requested sources or encoder: {directory}")
        for prompt, name in prompts.items():
            sample = validate_text_cache(directory / name)
            expected_mask = torch.arange(128) < len(tokens[prompt])
            if (not torch.equal(sample["mask"], expected_mask)
                    or not torch.equal(sample["context"], entries[prompt]["context"][0])):
                raise ValueError(f"Training and inference caches disagree for {prompt!r}")

    if output.exists():
        check_training(output)
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
        staged = Path(tmp) / "prepared"
        for name in (*report["artifacts"], *report.get("research_artifacts", {})):
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, path)
        hashes = {}
        for prompt, name in prompts.items():
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(context=entries[prompt]["context"][0],
                            mask=torch.arange(128) < len(tokens[prompt])), path)
            hashes[name] = file_sha256(path)
        report.update(identity=identity, created_at=datetime.now(timezone.utc).isoformat(),
                      text_cache=dict(prompts=len(prompts), context_length=128, encoded=len(prompts),
                                      reused=0, source="shared RynnBrain inference encodings"),
                      text_cache_sha256=hashes)
        (staged / "preparation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        check_training(staged)
        staged.rename(output)


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("weights/checkpoints/RynnBrain-8B"))
    parser.add_argument("--reference", type=Path, default=Path("weights/inference_text_cache_bf16_261113.pt"))
    parser.add_argument("--source", type=Path, default=Path("data/robodojo_joint_xx_open"))
    parser.add_argument("--output", type=Path, default=Path("data/robodojo_joint_xx_open_rynnbrain8b_text"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    reference = torch.load(args.reference, map_location="cpu", weights_only=True, mmap=True)
    if reference.get("format") != FORMAT or not reference.get("entries"):
        raise ValueError("Expected a v1 inference cache as the prompt reference")
    prompts = list(reference["entries"])
    del reference
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tokens = dict(zip(prompts, tokenizer(prompts, add_special_tokens=False, truncation=False)["input_ids"]))
    invalid = {prompt: len(ids) for prompt, ids in tokens.items() if not 1 <= len(ids) <= 128}
    if invalid:
        raise ValueError(f"Prompts outside the 1..128-token budget: {invalid}")
    assets, contract = encoder_assets(args.model_dir), encoding_contract()
    path = args.model_dir / INFERENCE_FILENAME
    entries = build_inference(path, args.reference, tokens, assets, contract, args.device)
    prepare_training(args.source, args.output, entries, tokens, assets, contract)
    print(f"Verified inference: {path} ({len(entries)} prompts), training: {args.output}", flush=True)


if __name__ == "__main__":
    main()

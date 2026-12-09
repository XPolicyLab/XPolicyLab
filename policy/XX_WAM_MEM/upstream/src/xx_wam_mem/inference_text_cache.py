"""Offline, exact BF16 prompt contexts for the RoboDojo inference service.

The on-disk format differs from the per-prompt training cache. Its zero padding
and all-true mask match training after the dataset's input transformation.
"""

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import torch

from .data import DEFAULT_PROMPT

FORMAT = "xx_wam_mem-inference-text-cache-v1"
RYNNBRAIN_FORMAT = "xx_wam_mem-rynnbrain8b-text-cache-v1"
DEFAULT_INSTRUCTION = "follow the instruction"


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def asset_fingerprints(wan):
    wan = Path(wan)
    tokenizer = wan / "google/umt5-xxl"
    files = sorted(p for p in tokenizer.rglob("*") if p.is_file() and ".cache" not in p.parts)
    if not files:
        raise FileNotFoundError(f"Missing tokenizer assets: {tokenizer}")
    return {
        "encoder_sha256": file_sha256(wan / "models_t5_umt5-xxl-enc-bf16.pth"),
        "tokenizer_sha256": {str(p.relative_to(tokenizer)): file_sha256(p) for p in files},
    }


def encoding_contract(tokenizer_max_len):
    from .models.wan21_14b.xx_wam_mem import XXWAMMem
    from .models.wan21_14b import wan_video_text_encoder

    if int(tokenizer_max_len) != 128:
        raise ValueError("Inference text cache v1 requires tokenizer_max_len=128")
    return dict(
        dtype="bfloat16", tokenizer_max_len=128, hidden_dim=4096, batch_size=1,
        clean="whitespace", add_special_tokens=True, prompt_template=DEFAULT_PROMPT,
        padding="zero_embeddings_all_true_mask",
        encode_prompt_sha256=hashlib.sha256(inspect.getsource(XXWAMMem.encode_prompt).encode()).hexdigest(),
        encoder_code_sha256=file_sha256(wan_video_text_encoder.__file__),
    )


def tensor_digest(context, mask):
    digest = hashlib.sha256(context.contiguous().view(torch.uint8).numpy().tobytes())
    digest.update(mask.contiguous().numpy().tobytes())
    return digest.hexdigest()


def write_json_atomic(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_prompts(path):
    """Read complete prompts; existing training prompt->path maps are accepted."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = list(raw) if isinstance(raw, (dict, list)) else None
    if not items or any(not isinstance(p, str) or not p.strip() for p in items):
        raise ValueError("Prompts must be a nonempty JSON list of full prompts or prompt->path map")
    # Keep every character: keys must match the string passed to encode_prompt.
    return list(dict.fromkeys([*items, DEFAULT_PROMPT.format(task=DEFAULT_INSTRUCTION)]))


def encode_context(encoder, tokenizer, device, prompt):
    from .models.wan21_14b.xx_wam_mem import XXWAMMem

    # encode_prompt only needs these three attributes; reuse its actual method
    # without constructing/loading the video and action model.
    holder = SimpleNamespace(text_encoder=encoder, tokenizer=tokenizer, device=device)
    context, mask = XXWAMMem.encode_prompt(holder, prompt)
    context, mask = context.detach().cpu().contiguous(), mask.detach().cpu().contiguous()
    return dict(context=context, context_mask=mask, sha256=tensor_digest(context, mask))


def load_inference_text_cache(path, wan, tokenizer_max_len=128, dtype=torch.bfloat16):
    """Validate before GPU model loading and retain immutable CPU contexts."""
    if dtype != torch.bfloat16:
        raise ValueError("Inference text cache v1 only supports bf16 inference")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and payload.get("format") == RYNNBRAIN_FORMAT:
        from .rynnbrain_text_cache import encoder_assets, encoding_contract as rynnbrain_contract

        return validate_payload(payload, rynnbrain_contract(tokenizer_max_len),
                                encoder_assets(Path(path).resolve().parent), RYNNBRAIN_FORMAT)
    return validate_payload(payload, encoding_contract(tokenizer_max_len), asset_fingerprints(wan))


def validate_payload(payload, contract, assets, expected_format=FORMAT):
    """Validate a payload against fingerprints already computed by the caller."""
    if not isinstance(payload, dict) or payload.get("format") != expected_format:
        raise ValueError("Not a v1 inference text cache; training caches cannot be used here")
    if payload.get("contract") != contract:
        raise ValueError("Inference text cache encoding contract mismatch; rebuild the cache")
    if payload.get("assets") != assets:
        raise ValueError("Inference text cache encoder/tokenizer fingerprint mismatch; rebuild the cache")
    entries = payload.get("entries")
    if not isinstance(entries, dict) or not entries:
        raise ValueError("Inference text cache contains no prompts")
    for prompt, entry in entries.items():
        if not isinstance(prompt, str) or not prompt.strip() or not isinstance(entry, dict):
            raise ValueError("Invalid inference text cache entry")
        context, mask = entry.get("context"), entry.get("context_mask")
        if (not isinstance(context, torch.Tensor) or context.dtype != torch.bfloat16
                or tuple(context.shape) != (1, 128, 4096) or not torch.isfinite(context).all()):
            raise ValueError(f"Invalid cached context for prompt {prompt!r}")
        if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
                or tuple(mask.shape) != (1, 128) or not mask.all()):
            raise ValueError(f"Invalid cached context mask for prompt {prompt!r}")
        if entry.get("sha256") != tensor_digest(context, mask):
            raise ValueError(f"Inference text cache tensor checksum mismatch for prompt {prompt!r}")
    return entries


def cached_prompt(entries, prompt):
    try:
        entry = entries[prompt]
    except KeyError:
        raise ValueError(
            f"Inference text cache miss for full prompt: {prompt!r}. "
            "Include this exact prompt in the encoder's inference cache and restart the service. "
            "Online text encoding is disabled."
        ) from None
    return entry["context"], entry["context_mask"]


def compare_entries(expected, actual):
    # Byte comparison also distinguishes signed zero in BF16 contexts.
    a, b = expected["context"], actual["context"]
    mask_a, mask_b = expected["context_mask"], actual["context_mask"]
    different = int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())
    mask_different = int((mask_a != mask_b).sum())
    return dict(exact=different == 0 and mask_different == 0,
                differing_context_values=different, differing_mask_values=mask_different,
                max_abs_error=float((a.float() - b.float()).abs().max()),
                expected_sha256=expected["sha256"], actual_sha256=actual["sha256"])


def complete_entries(prompts, base, encode):
    """Reuse every old tensor only if ALL old prompts match the current encoder."""
    current_base = {prompt: encode(prompt) for prompt in base}
    comparisons = {prompt: compare_entries(base[prompt], current_base[prompt]) for prompt in base}
    reuse = all(item["exact"] for item in comparisons.values())
    entries = dict(base if reuse else current_base)
    for prompt in prompts:
        if prompt not in entries:
            entries[prompt] = encode(prompt)
    return entries, dict(mode="incremental" if base and reuse else "full_rebuild",
                         base_prompts=len(base), base_exact=sum(c["exact"] for c in comparisons.values()),
                         reused=len(base) if reuse else 0, new=len(entries) - len(base),
                         rebuilt_base=0 if reuse else len(base),
                         reason="base_contexts_differ_from_current_encoder" if not reuse else None,
                         base_comparisons=comparisons)


def _build_cache(args, report):
    from .checkpoint_compat import action_config
    from .models.wan21_14b.helpers.loader import _load_state_into_model
    from .models.wan21_14b.wan_video_text_encoder import WanTextEncoder, HuggingfaceTokenizer

    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError("Generate inference contexts on CUDA to match the original service")
    wan, output = Path(args.wan).resolve(), Path(args.output).resolve()
    base_path = Path(args.base_cache).resolve() if getattr(args, "base_cache", None) else None
    if base_path == output:
        raise ValueError("The output must not overwrite the base cache")
    coverage_path = Path(args.coverage).resolve() if getattr(args, "coverage", None) else None
    report.update(output=str(output), prompts_input=str(Path(args.prompts).resolve()),
                  prompts_sha256=file_sha256(args.prompts), wan=str(wan),
                  bundle=str(Path(args.bundle).resolve()), device=str(device))
    payload = torch.load(Path(args.bundle) / "action_expert.pt", map_location="cpu", mmap=True, weights_only=True)
    config = action_config(payload)
    max_len = int(config["model"]["tokenizer_max_len"])
    del payload
    contract = encoding_contract(max_len)
    prompts = read_prompts(args.prompts)
    assets = asset_fingerprints(wan)
    base = {}
    if base_path:
        base_payload = torch.load(base_path, map_location="cpu", weights_only=True)
        base = validate_payload(base_payload, contract, assets)
        report["base_cache"] = dict(path=str(base_path), sha256=file_sha256(base_path),
                                     environment=base_payload.get("environment"))
        prompts = list(dict.fromkeys([*base, *prompts]))
    coverage = None
    if coverage_path:
        from .robodojo_text_prompts import validate_coverage

        coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
        if (base_path is None or coverage["base_cache"]["sha256"] != report["base_cache"]["sha256"]
                or set(coverage["base_prompts"]) != set(base)):
            raise ValueError("Coverage was generated for a different base cache")
        report["coverage"] = validate_coverage(coverage, prompts)
        report["coverage"].update(path=str(coverage_path), sha256=file_sha256(coverage_path),
                                  summary=coverage["summary"], per_seed=coverage["per_seed"])
    report.update(contract=contract, assets=assets)
    print(f"Encoding {len(prompts)} full prompts on {device}, BF16, batch size 1", flush=True)
    encoder = WanTextEncoder()
    _load_state_into_model(encoder, str(wan / "models_t5_umt5-xxl-enc-bf16.pth"),
                           torch_dtype=torch.bfloat16, strict=True)
    encoder = encoder.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
    tokenizer = HuggingfaceTokenizer(name=str(wan / "google/umt5-xxl"), seq_len=max_len, clean="whitespace")
    encoded = 0

    def encode(prompt):
        nonlocal encoded
        entry = encode_context(encoder, tokenizer, device, prompt)
        encoded += 1
        if encoded == 1 or encoded % 16 == 0 or encoded == len(prompts):
            print(f"Encoded/compared {encoded}/{len(prompts)} prompts", flush=True)
        return entry

    entries, report["generation"] = complete_entries(prompts, base, encode)
    print(json.dumps({k: v for k, v in report["generation"].items() if k != "base_comparisons"}), flush=True)
    payload = dict(format=FORMAT, contract=contract, assets=assets, entries=entries,
                   environment=dict(torch=str(torch.__version__), cuda=torch.version.cuda,
                                    transformers=importlib.metadata.version("transformers"),
                                    gpu=torch.cuda.get_device_name(device)))
    report["environment"] = payload["environment"]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name + ".", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        # Validate the serialized file, then independently re-encode every prompt
        # before publication. This also checks reused tensors on the target GPU.
        saved = validate_payload(torch.load(temporary, map_location="cpu", weights_only=True), contract, assets)
        if set(saved) != set(prompts):
            raise ValueError("Serialized cache prompt inventory mismatch")
        verification = {}
        report["online_verification"] = verification
        for index, (prompt, entry) in enumerate(saved.items(), 1):
            reference = encode_context(encoder, tokenizer, device, prompt)
            comparison = compare_entries(reference, entry)
            _, token_mask = tokenizer(prompt, return_mask=True, add_special_tokens=True)
            padding_zero = bool((entry["context"][~token_mask.bool()] == 0).all())
            comparison.update(valid_tokens=int(token_mask.sum()), padding_zero=padding_zero)
            verification[prompt] = comparison
            if not comparison["exact"] or not padding_zero:
                raise ValueError(f"Serialized context differs from online encoding or training padding: {prompt!r}")
            if index == 1 or index % 16 == 0 or index == len(saved):
                print(f"Verified online equality and padding {index}/{len(saved)}", flush=True)
        if coverage is not None:
            validate_coverage(coverage, saved)
            if file_sha256(coverage_path) != report["coverage"]["sha256"]:
                raise ValueError("Coverage report changed during generation")
        if base_path and file_sha256(base_path) != report["base_cache"]["sha256"]:
            raise ValueError("Base cache changed during generation")
        if file_sha256(args.prompts) != report["prompts_sha256"]:
            raise ValueError("Prompt input changed during generation")
        report.update(prompts=len(saved), bytes=temporary.stat().st_size, sha256=file_sha256(temporary),
                      all_online_exact=True, all_padding_zero=True,
                      base_file_unchanged=True if base_path else None)
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    report["status"] = "passed"


def build_cache(args):
    report = dict(status="running", started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    started = time.monotonic()
    try:
        _build_cache(args, report)
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        if getattr(args, "verification_output", None):
            write_json_atomic(args.verification_output, report)
    print(json.dumps({key: report[key] for key in
                      ("status", "output", "prompts", "bytes", "sha256", "environment", "elapsed_seconds")},
                     indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("wan", "bundle", "prompts", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--base-cache", help="Validate and reuse an existing cache; rebuild all if any old context differs")
    parser.add_argument("--coverage", help="Optional RoboDojo layout coverage.json to validate before publication")
    parser.add_argument("--verification-output", help="Write generation and online equality checks as JSON")
    build_cache(parser.parse_args())


if __name__ == "__main__":
    main()

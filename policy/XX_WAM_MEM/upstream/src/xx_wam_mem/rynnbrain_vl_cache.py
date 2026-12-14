"""Prepare per-episode RynnBrain contexts from the head-camera anchor and instruction."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import av
import pandas as pd
from PIL import Image
import torch

from .joint_data import FORMAT, HEAD_CONTEXT_FORMAT, sha256, validate_joint_prepared
from .rynnbrain_text_cache import FEATURE_SCALE, encoder_assets, scale_features


def read_head(video, start):
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        for index, frame in enumerate(container.decode(stream)):
            if index == start:
                if (frame.width, frame.height) != (880, 480):
                    raise ValueError(f"Expected an 880x480 T-layout frame at {video}:{start}")
                rgb = Image.fromarray(frame.to_ndarray(format="rgb24"))
                return rgb.crop((0, 0, 640, 480)).resize((256, 192), Image.Resampling.LANCZOS)
    raise ValueError(f"Missing first segment frame at {video}:{start}")


class HeadPromptEncoder:
    def __init__(self, directory, device):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(directory, local_files_only=True)
        self.processor.image_processor.do_resize = False
        encoder, info = Qwen3VLForConditionalGeneration.from_pretrained(
            directory, local_files_only=True, dtype=torch.bfloat16, device_map={"": device},
            attn_implementation="sdpa", output_loading_info=True,
        )
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError(f"Incomplete RynnBrain weights: {info}")
        self.model = encoder.model.eval()

    def prompt_tokens(self, prompt):
        processor = self.processor
        turns = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(turns, tokenize=False, add_generation_prompt=False)
        ids = processor.tokenizer(prompt, add_special_tokens=False, truncation=False).input_ids
        return text, ids

    @torch.inference_mode()
    def encode(self, head, prompt):
        if head.size != (256, 192):
            raise ValueError("Expected a 256x192 head image")
        text, ids = self.prompt_tokens(prompt)
        inputs = self.processor(text=text, images=head, return_tensors="pt", truncation=False)
        seq = inputs.input_ids[0].tolist()
        if len(seq) > 128 or seq.count(self.processor.image_token_id) != 48:
            raise ValueError(f"Unexpected visual or total token count ({len(seq)}) for {prompt!r}")
        start = seq.index(self.model.config.vision_end_token_id) + 1
        if not ids or seq[start:start + len(ids)] != ids:
            raise ValueError(f"Instruction token span mismatch for {prompt!r}")
        # Keep integer token/grid inputs; Transformers casts the pixels to the vision tower dtype.
        hidden = self.model(**inputs.to(self.model.device), use_cache=False).last_hidden_state
        if hidden.dtype != torch.bfloat16 or tuple(hidden.shape) != (1, len(seq), 4096):
            raise ValueError("Unexpected RynnBrain representation")
        context = torch.zeros((128, 4096), dtype=torch.bfloat16)
        context[:len(ids)] = scale_features(hidden[0, start:start + len(ids)]).cpu()
        return dict(context=context, mask=torch.arange(128) < len(ids), input_tokens=len(seq))


def build(source, output, directory, device):
    import transformers

    report = validate_joint_prepared(source)
    if report["format"] != FORMAT:
        raise ValueError("Expected a prompt-indexed source joint dataset")
    assets = encoder_assets(directory)
    assets["processor_sha256"] = {name: sha256(directory / name)
                                  for name in ("preprocessor_config.json", "chat_template.jinja")}
    contract = dict(frame="video_path at trim_start", crop_xyxy=[0, 0, 640, 480],
                    resize_wh=[256, 192], resampling="PIL.LANCZOS", processor_resize=False,
                    chat="user(image, training_prompt)", add_generation_prompt=False,
                    max_input_tokens=128, visual_tokens=48, template_tokens=7,
                    extraction="last_hidden_state at complete instruction token positions",
                    dtype="bfloat16", context_length=128, hidden_dim=4096, attention="sdpa",
                    feature_scale=FEATURE_SCALE)
    identity = dict(report["identity"], format=HEAD_CONTEXT_FORMAT,
                    source_preparation_sha256=sha256(source / "preparation.json"),
                    text_encoder=dict(assets=assets, contract=contract))
    media = Path(report["media_root"])
    if output.exists():
        existing = validate_joint_prepared(output, check_tensors=True)
        if existing["identity"] != identity:
            raise ValueError(f"Different dataset already exists at {output}")
        for row in pd.read_csv(output / "all.csv").itertuples():
            saved = torch.load(output / row.text_embedding_path, map_location="cpu", weights_only=True, mmap=True)
            head = read_head(media / row.video_path, row.trim_start)
            if hashlib.sha256(head.tobytes()).hexdigest() != saved["head_sha256"]:
                raise ValueError(f"First head frame changed for episode {row.episode_index}")
        return existing

    encoder = HeadPromptEncoder(directory, device)
    all_rows = pd.read_csv(source / "all.csv").set_index("episode_index", verify_integrity=True)
    paths = {int(idx): f"text_embeds/episode_{idx:06d}.pt" for idx in all_rows.index}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as tmp:
        stage = Path(tmp) / "prepared"
        (stage / "text_embeds").mkdir(parents=True)
        artifacts = {}
        for name in (*report["artifacts"], *report.get("research_artifacts", {})):
            dest = stage / name
            if name == "prompts.json":
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            if name in ("all.csv", "train.csv", "val.csv"):
                frame = pd.read_csv(source / name)
                frame["text_embedding_path"] = [paths[idx] for idx in frame.episode_index]
                frame.to_csv(dest, index=False)
            else:
                shutil.copyfile(source / name, dest)
            if name in report["artifacts"]:
                artifacts[name] = sha256(dest)
        index = stage / "episode_contexts.json"
        index.write_text(json.dumps(paths, indent=2) + "\n")
        artifacts[index.name] = sha256(index)
        hashes, lengths = {}, []
        for row in all_rows.itertuples():
            head = read_head(media / row.video_path, row.trim_start)
            payload = encoder.encode(head, row.training_prompt)
            payload.update(episode_index=row.Index, video_path=row.video_path, frame_index=row.trim_start,
                           training_prompt=row.training_prompt, head_sha256=hashlib.sha256(head.tobytes()).hexdigest())
            name = paths[row.Index]
            torch.save(payload, stage / name)
            hashes[name] = sha256(stage / name)
            lengths.append(payload["input_tokens"])
            if len(hashes) % 256 == 0 or len(hashes) == len(paths):
                print(f"Encoded {len(hashes)}/{len(paths)} episodes", flush=True)
        report.update(format=HEAD_CONTEXT_FORMAT, identity=identity, artifacts=artifacts,
                      created_at=datetime.now(timezone.utc).isoformat(), text_cache_sha256=hashes,
                      text_cache=dict(index="episode_index", encoded=len(hashes), context_length=128,
                                      prompts=all_rows.training_prompt.nunique(),
                                      input_token_range=[min(lengths), max(lengths)],
                                      transformers=transformers.__version__, torch=str(torch.__version__)))
        (stage / "preparation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        validate_joint_prepared(stage, check_tensors=True)
        stage.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/robodojo_joint_xx_open"))
    parser.add_argument("--output", type=Path, default=Path("data/robodojo_joint_xx_open_rynnbrain8b_vl"))
    parser.add_argument("--model-dir", type=Path, default=Path("weights/checkpoints/RynnBrain-8B"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    report = build(args.source, args.output, args.model_dir, args.device)
    print(f"Verified {args.output}: {report['text_cache']}", flush=True)


if __name__ == "__main__":
    main()

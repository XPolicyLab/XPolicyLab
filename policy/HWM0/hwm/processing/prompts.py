from string import Formatter

import numpy as np

from .history import validate_memory


def format_text_prompt(
    example,
    template,
    *,
    camera_names=(),
    normalize_fields=False,
    camera_aliases=None,
    optional_fields=None,
    optional_separator=" ",
):
    """Format required fields, then append available labeled text sections.

    ``optional_fields`` maps section labels to ordered sample-key fallbacks.
    Camera aliases change text only; input view order and image keys are preserved.
    Recipes without these options retain strict template-field validation.
    """
    fields = {name for _, name, _, _ in Formatter().parse(template) if name is not None}
    values = {}
    for name in fields:
        if not name.isidentifier():
            raise ValueError(f"Text template fields must be simple names, got {name!r}")
        value = example.get(name)
        if name == "cameras":
            names = example.get("cam_names", camera_names)
            if camera_aliases is not None:
                # An explicit mapping must cover the sample, rather than leaking raw keys.
                missing = [camera for camera in names if camera not in camera_aliases]
                if missing:
                    raise ValueError(f"Missing text camera aliases for {missing}")
                value = ", ".join(camera_aliases[camera] for camera in names)
            else:
                value = ", ".join(
                    camera.replace("_", " ").removesuffix(" camera") + " camera" for camera in names
                )
        if not isinstance(value, str) or not value.strip() or value.strip().lower() in {"none", "none."}:
            raise ValueError(f"Text template requires non-empty {name}")
        if normalize_fields:
            value = " ".join(value.strip().rstrip(". ").split())
        values[name] = value
    sections = [template.format_map(values)]
    for label, keys in (optional_fields or {}).items():
        for key in [keys] if isinstance(keys, str) else keys:
            value = example.get(key)
            # Do not turn missing cells, IDs, lists or NaN into language supervision.
            if not isinstance(value, str):
                continue
            value = value.strip().rstrip(". ")
            if not value or value.lower() in {"none", "null", "nan", "n/a"}:
                continue
            if normalize_fields:
                value = " ".join(value.split())
            sections.append(f"{label}: {value}.")
            break
    return optional_separator.join(sections)


def uses_role_templates(text):
    """Whether the framework requests explicit chat roles or current-image inputs."""
    return bool(text.get("include_current_image", False)) or any(
        text.get(key) is not None
        for key in ("system_prompt_template", "user_prompt_template", "assistant_prompt_template")
    )


def _subtask_prefix(assistant, text):
    return (assistant or "").rstrip() + text.get("optional_separator", " ") + "Subtask:"


def subtask_generation_condition(example, text):
    """Use the same assistant continuation boundary for training and serving."""
    roles = format_chat_condition(example, {**text, "assistant_optional_fields": None})
    roles["assistant"] = _subtask_prefix(roles["assistant"], text)
    return roles


def format_chat_condition(example, text):
    """Render configured roles using the same field rules as plain text prompts."""
    example = {**text.get("field_defaults", {}), **example}
    options = dict(
        camera_names=text.get("camera_names", []),
        normalize_fields=text.get("normalize_prompt_fields", False),
        camera_aliases=text.get("camera_aliases"),
    )

    def render(template, fields=None):
        return (
            None
            if template is None
            else format_text_prompt(
                example,
                template,
                optional_fields=fields,
                optional_separator=text.get("optional_separator", " "),
                **options,
            )
        )

    user_template = text.get("user_prompt_template")
    if user_template is None:
        user_template = text.get("prompt_template", "{lang}")
    system = text.get("system_prompt")
    if text.get("system_prompt_template") is not None:
        system = render(text["system_prompt_template"])
    assistant_fields = text.get("assistant_optional_fields") or {}
    assistant = render(text.get("assistant_prompt_template"), assistant_fields)
    return {
        "system": system,
        "user": render(user_template, text.get("optional_fields")),
        "assistant": assistant,
    }


def text_encoder_roles(rows, text_config, texts):
    """Use only the planner's generated text as an optional subtask."""
    if texts is not None:
        rows = [{**row, "current_subtask": text} for row, text in zip(rows, texts, strict=True)]
    else:
        # Even if the caller or bundle supplies a stale annotation, never inject it.
        rows = [{**row, "current_subtask": None, "subtask_text": None} for row in rows]
    return [format_chat_condition(row, text_config) for row in rows]


def _memory_row(example, config, stride=1):
    # Preview validates the physical clock as well as the frame IDs. Keep this
    # row unique even when different current observations share the same donor.
    row = dict(example)
    if row.get("memory_time_offsets_seconds") is None:
        fps = float(row.get("source_fps", config.source_fps))
        row["memory_time_offsets_seconds"] = np.asarray(row.get("memory_frame_offsets", ())) / fps
    if stride > 1:
        # Select physical-time slots relative to now, even for a short or gappy history.
        times = np.asarray(row["memory_time_offsets_seconds"])
        chosen = []
        for slot in range(-config.num_history_frames, 0):
            delta = np.abs(times - slot / config.history_fps)
            if len(delta) and delta.min() < 0.5 / (config.history_fps * stride):
                chosen.append(int(delta.argmin()))
        for key in ("memory_images", "memory_frame_offsets", "memory_time_offsets_seconds"):
            row[key] = [row[key][i] for i in chosen]
    return row


def history_prompt(example, config):
    row = example if example.get("memory_time_offsets_seconds") is not None else _memory_row(example, config)
    images, _ = validate_memory(row, config)
    times = np.asarray(row["memory_time_offsets_seconds"])
    interval = 1 / config.history_fps
    if not images:
        description = "No past frames available."
    elif np.allclose(times, np.arange(-len(times), 0) * interval, rtol=0, atol=1e-5):
        description = (
            f"Past {len(times)} frames, {interval:g} s apart, oldest first. "
            f"The most recent frame is {interval:g} s before the current observation."
            + "\n<image>"
            * len(times)
        )
    else:
        description = "\n".join(f"Head camera, {-t:g} s before current:\n<image>" for t in times)
    return images, f"Visual history (head camera):\n{description}\nCurrent observation:\n<image>"


def prepare_planner_inputs(processor, text_config, system, memory_config, examples, current_images):
    groups, observations, conditions = [], [], []
    for ex, current in zip(examples, current_images, strict=True):
        images, observation = history_prompt(ex, memory_config)
        groups.append([*images, *current])
        observations.append(observation)
        roles = subtask_generation_condition(ex, text_config)
        roles["system"] = system
        conditions.append(roles)
    inputs, _ = processor.prepare_condition_inputs(
        conditions,
        groups,
        observation_prompt=observations,
        max_pixels=text_config.get("max_pixels", 448 * 448),
        continue_final_message=True,
        defer_length_check=True,
    )
    return inputs

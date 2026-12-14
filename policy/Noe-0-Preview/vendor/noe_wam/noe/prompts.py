"""Text formatting shared by NOE WAM training, offline caches and inference.

Provenance:
    Internal source: archived NOE extraction (F076).
    Source SHA256: 944615566881bc50e6a5cf8fa5029bfd5d4efa9fd5fe152c0eba364b1eb6b6a2.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F076 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

VIDEO_INSTRUCTION = "A video recorded from a robot's point of view executing the following instruction: {task}"


def validate_prompt_format(name):
    """Retain the source ``validate_prompt_format`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::validate_prompt_format; see module provenance
        (F076).
    """
    if name not in ("raw", "video_instruction"):
        raise ValueError("prompt_format must be raw or video_instruction")
    return name


def format_prompt(task, prompt_format="raw"):
    """Retain the source ``format_prompt`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::format_prompt; see module provenance (F076).
    """
    validate_prompt_format(prompt_format)
    return task if prompt_format == "raw" else VIDEO_INSTRUCTION.format(task=task)

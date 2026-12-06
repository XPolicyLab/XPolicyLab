"""Official task text only, as supplied by the evaluator at run time; no reward/pose access and no step limit."""


def official_detail_description(obs):
    """obs["extra_info"]["detailed_instruction"] of the current episode, verbatim (None when it is absent)."""
    text = (obs.get('extra_info') or {}).get('detailed_instruction')
    if isinstance(text, (list, tuple)):
        if len(text) != 1:
            raise ValueError('Expected one official Detail Description for the episode')
        text = text[0]
    if text is None:
        return None
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Invalid official Detail Description')
    return text


def task_context(detail):
    """The official Detail Description of the current task, verbatim; nothing written by us and nothing stored
    beforehand. An episode without it is refused."""
    if not detail:
        raise ValueError('The evaluator did not supply obs["extra_info"]["detailed_instruction"]; '
                         'the policy does not run without the official Detail Description')
    return 'Official Detail Description:\n' + detail.strip()

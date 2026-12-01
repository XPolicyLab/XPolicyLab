"""The task text of an episode: what the evaluator supplies through the observation, and nothing else.

Two texts about the task reach the planner, both from the official interface:

* the instruction (``obs["instruction"]``): this episode's goal;
* the official task description (``obs["extra_info"]["detailed_instruction"]``): the benchmark's public
  Description and Scoring of the task, passed on word for word.

No text about any task is kept in this repository: no rules written from a checker, no hints, no examples, no
step limit per task. Nothing is chosen by a task's name or by matching an instruction (RoboDojo Agent Track Rules,
sections 1, 2 and 4). An environment that supplies no description leaves the planner with the instruction alone;
the step limit is the evaluator's (the bridge reports it with every observation).
"""

from __future__ import annotations

import hashlib

#: The two sources a task text can have (the ``source`` of the episode record).
OFFICIAL = "official detailed_instruction"
INSTRUCTION_ONLY = "instruction only"
#: What the planner reads in place of a description when the evaluator supplied none.
NO_DESCRIPTION = "(No task description was supplied with this episode: the instruction is the whole task.)"
#: A description longer than this is not a task description (the official ones are under 2,000 characters).
MAX_CHARACTERS = 20000


def official_description(observation) -> str:
    """The evaluator's task description of a cleaned observation (``detailed_instruction``), or ''."""
    value = observation.get("detailed_instruction") if isinstance(observation, dict) else None
    return value.strip() if isinstance(value, str) else ""


def task_text(description) -> dict:
    """``{'source', 'text', 'sha256', 'characters'}``: the text for the round context, and what the record keeps.

    ``description`` is the evaluator's text; it is passed on unchanged except for surrounding white space.
    """
    text = description.strip() if isinstance(description, str) else ""
    if not text or len(text) > MAX_CHARACTERS:
        return {"source": INSTRUCTION_ONLY, "text": NO_DESCRIPTION, "sha256": None, "characters": 0}
    return {"source": OFFICIAL, "text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "characters": len(text)}

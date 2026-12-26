"""RoboDojo instructions and detailed task requirements."""

import re

from XPolicyLab.policy.HoloAgent_1_preview.agent.context.prompt import (
    Prompt, PromptContext, get_prompts_dir, register_prompt_builder,
)

_SKILL_GUIDANCE = re.compile(r"<!-- skills -->(.*?)<!-- /skills -->", re.DOTALL)


@register_prompt_builder("robodojo")
def build(context: PromptContext) -> Prompt:
    episode = context.episode
    info = episode.description if episode is not None else None
    instruction = context.task or (episode.instruction if episode else "")
    restricted = context.tool_profile in {"minimal", "clean"}
    if restricted:
        prompt = Prompt(user=instruction, system=(
            "Use the registered robot tools to complete the task. Do not inspect simulator "
            "internals or bypass these tools. Positions are world metres; state quaternions "
            "are wxyz at each arm's registered grasp site. Follow the tool schemas."
        ))
    else:
        system_path = get_prompts_dir() / "robodojo" / "system.md"
        skills_enabled = (context.tool_profile not in {"hybrid", "hwm_first"}
                          or context.interaction_mode != "code-as-policy-subtask-planner")
        system = _SKILL_GUIDANCE.sub(r"\1" if skills_enabled else "", system_path.read_text(encoding="utf-8"))
        prompt = Prompt(user=instruction, system=system, sources=(str(system_path),))
    if episode is None:
        return prompt.append(user="No prepared episode is connected. Measured state and calibration are unavailable.")
    prompt = prompt.append(
        system="Environment description:\n" + info.environment.model_dump_json(indent=2, exclude={'max_episode_steps'}),
        user=None if restricted else 'Initial measured environment state: ' + episode.state.model_dump_json(
            exclude={'metadata': {'remaining_steps'}}),
    )
    if info.environment.cameras and not any(camera.has_calibration for camera in info.environment.cameras):
        prompt = prompt.append(system=(
            "Camera calibration is disabled for this episode. Observations provide RGB without depth, "
            "camera intrinsics or camera extrinsics. "
            + ("locate, when exposed, provides 2D segmentation only. " if not restricted else "")
            + "Capturing again does not enable metric localization. Use visible relations and bounded "
            "motions with feedback; keep inferred coordinates distinct from measurements. "
            "Robot proprioception and the published robot geometry remain available."
        ))
    if episode.task_requirements:
        prompt = prompt.append(user=episode.task_requirements)
    return prompt

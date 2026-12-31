"""Build RoboDojo prompts from the supplied instruction and public episode data."""

from twin_rua.context.prompt import (
    Prompt, PromptContext, get_prompts_dir, register_prompt_builder, render_prompt_files,
)


@register_prompt_builder("robodojo")
def build(context: PromptContext) -> Prompt:
    episode = context.episode
    info = episode.description if episode is not None else None
    if context.tool_profile == "clean":
        prompt = Prompt(user=context.task or (episode.instruction if episode else ""), system=(
            "Use the registered robot tools to complete the task. Do not inspect simulator "
            "internals or bypass these tools. Positions are world metres; state quaternions "
            "are wxyz at each arm's registered grasp site. Follow the tool schemas."
        ))
    else:
        prompt = render_prompt_files(get_prompts_dir() / "robodojo", variables={
            "task": info.task if info is not None else context.task,
            "instruction": context.task or (episode.instruction if episode is not None else ""),
        })
    if episode is None:
        return prompt.append(user="No prepared episode is connected. Measured state and calibration are unavailable.")
    prompt = prompt.append(
        system="Environment description:\n" + info.environment.model_dump_json(
            indent=2, exclude={"max_episode_steps"},
        ),
        user=None if context.tool_profile == "clean" else (
            f"Initial measured environment state: {episode.state.model_dump_json()}"
        ),
    )
    if info.environment.cameras and not any(camera.has_calibration for camera in info.environment.cameras):
        prompt = prompt.append(system=(
            "Camera calibration is disabled for this episode. Observations provide RGB without depth, "
            "camera intrinsics or camera extrinsics. "
            + ("locate, when exposed, provides 2D segmentation only. " if context.tool_profile != "clean" else "")
            + "Capturing again does not enable metric localization. Use visible relations and bounded "
            "motions with feedback; keep inferred coordinates distinct from measurements. "
            "Robot proprioception and the published robot geometry remain available."
        ))
    return prompt

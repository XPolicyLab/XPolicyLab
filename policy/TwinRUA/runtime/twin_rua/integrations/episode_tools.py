"""Embodiment-independent tool declarations for prepared episodes."""
from twin_rua.integrations.composition import ToolModule
from twin_rua.tools import episode, skills
from twin_rua.tools.episode import EpisodeTools
from twin_rua.tools.scene import provider as scene
from twin_rua.tools.scene.provider import SceneTools
from twin_rua.tools.skills import SkillTools


def configure_scene(session):
    perception = None
    if session.args.sam3_url:
        from twin_rua.services.perception.client import PerceptionClient
        perception = session.own(PerceptionClient(session.args.sam3_url, tracer=session.context.tracer))
    if getattr(session.args, "perception", "sam3") == "twin":
        from twin_rua.services.twin.maintainer import Maintainer
        from twin_rua.services.twin.host import HostTwin
        from twin_rua.tools.scene.twin import TwinSceneTools
        episode = session.episode
        if any(c.has_depth for c in episode.description.environment.cameras):
            raise ValueError("Twin requires an RGB-only environment")
        maintainer = Maintainer(session.args.provider_url, session.args.model, session.args._api_key)
        import json
        from pathlib import Path
        descriptor = next(r for r in episode.robot_resources() if r['name']=='robot_calibration')
        robot = json.loads(Path(descriptor['path']).read_bytes())
        episode.twin = session.own(HostTwin(episode.output / "twin", episode.instruction,
                                            episode.env.artifact_bytes, maintainer, perception, robot,
                                            artifacts=episode.artifacts))
        episode.twin.offer(episode.latest_snapshot)
        return TwinSceneTools(episode, perception=perception)
    return SceneTools(session.episode, perception=perception)


from twin_rua.execution.scheduler import ToolExecutionPolicy


def configure_episode(session):
    ep = session.episode
    if getattr(ep, "visual_critic", None) is None:
        from twin_rua.services.visual_critic import VisualCritic, visual_critic_enabled
        if visual_critic_enabled() and getattr(session.args, "provider_url", None) and getattr(session.args, "model", None):
            ep.visual_critic = session.own(VisualCritic(
                session.args.provider_url,
                session.args.model,
                getattr(session.args, "_api_key", None),
                getattr(session.args, "provider_profile", None),
                tracer=session.context.tracer,
                output_dir=ep.output,
            ))
    return EpisodeTools(ep)


SKILLS_MODULE = ToolModule("skills",
    lambda session: SkillTools(session.episode, writing=session.args.skill_writing),
    skills.tool_policies())
SCENE_MODULE = ToolModule("scene", configure_scene, {
    **scene.tool_policies(),
    "wrist_align": ToolExecutionPolicy(resource_key="episode", concurrency="exclusive"),
    "visual_audit": ToolExecutionPolicy(resource_key="episode", concurrency="exclusive"),
})
EPISODE_MODULE = ToolModule("episode", configure_episode, episode.tool_policies())

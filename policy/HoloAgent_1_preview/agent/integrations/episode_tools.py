"""Embodiment-independent tool declarations for prepared episodes."""
from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.composition import ToolModule
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools import episode, skills
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.episode import EpisodeTools
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.scene import provider as scene
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.scene.provider import CleanSceneTools, SceneTools
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.skills import SkillTools


def configure_scene(session):
    perception = None
    if session.args.sam3_url:
        from XPolicyLab.policy.HoloAgent_1_preview.agent.services.perception.client import PerceptionClient
        perception = session.own(PerceptionClient(session.args.sam3_url, tracer=session.context.tracer))
    return SceneTools(session.episode, perception=perception)


SKILLS_MODULE = ToolModule("skills",
    lambda session: SkillTools(session.episode, writing=session.args.skill_writing),
    skills.tool_policies())
SCENE_MODULE = ToolModule("scene", configure_scene, scene.tool_policies())
CLEAN_SCENE_MODULE = ToolModule("clean_scene", lambda session: CleanSceneTools(session.episode),
    {name: scene.tool_policies()[name] for name in ("capture_scene", "locate")})
EPISODE_MODULE = ToolModule("episode", lambda session: EpisodeTools(session.episode), episode.tool_policies())

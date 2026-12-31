"""XPolicyLab single-room policy callback for a planner-driven episode."""

import json
import os
from pathlib import Path
import subprocess


HYBRID_OPTIONS = {
    'PLANNER_AGENT': '--agent', 'PLANNER_PROVIDER_PROFILE': '--provider-profile',
    'PLANNER_PROVIDER_TIMEOUT_S': '--provider-timeout-s', 'PLANNER_PROVIDER_RETRIES': '--provider-retries',
    'PLANNER_PROVIDER_RETRY_BACKOFF_S': '--provider-retry-backoff-s', 'PLANNER_REASONING_EFFORT': '--reasoning-effort',
    'INTERACTION_MODE': '--interaction-mode', 'TOOL_PROFILE': '--tool-profile',
    'SUBTASK_MAX_CHECKS': '--subtask-max-checks', 'ACTOR_MAX_CHUNKS': '--actor-max-chunks',
    'CONTEXT_POLICY': '--context-policy', 'CONTEXT_MAX_INPUT_TOKENS': '--context-max-input-tokens',
    'CONTEXT_TARGET_INPUT_TOKENS': '--context-target-input-tokens', 'CONTEXT_MIN_RECENT_TOOL_IMAGES': '--context-min-recent-tool-images',
    'CONTEXT_IMAGE_EVICTION_BATCH_SIZE': '--context-image-eviction-batch-size', 'IMAGE_LAYOUT': '--image-layout',
    'TOOL_RETURN_MODE': '--tool-return-mode', 'MAX_TURNS': '--max-turns',
    'ENV_TIMEOUT_S': '--env-timeout-s', 'EPISODE_TIMEOUT_S': '--episode-timeout-s',
}
HYBRID_ENV_KEYS = (*HYBRID_OPTIONS, 'PLANNER_IMAGE_SIZE')


def check_agent_exit(code: int, output: Path) -> None:
    paths = list(output.glob("*/result.json"))
    if len(paths) != 1 or code not in (0, 1):
        raise RuntimeError(f"Agent exit={code}, expected one result under {output}, found {len(paths)}")
    record = json.loads(paths[0].read_text())
    if (record.get("accepted") is not True or record.get("retryable") is not False
            or record.get("error") or record.get("storage_errors")
            or (record.get("episode_identity") or {}).get("episode_id") != output.parent.name
            or (code == 1 and record.get("task_success") is True)):
        raise RuntimeError(f"Agent exit={code}, invalid episode receipt: {paths[0]}")


def agent_mode_args() -> list[str]:
    settings = {'PLANNER_PROVIDER_PROFILE': 'passthrough.responses', 'EPISODE_TIMEOUT_S': '3600', **os.environ,
                'INTERACTION_MODE': 'code-as-policy-subtask-planner', 'TOOL_PROFILE': 'hwm_first',
                'ACTOR_MAX_CHUNKS': '1'}
    options = [item for name, flag in HYBRID_OPTIONS.items() if settings.get(name) for item in (flag, settings[name])]
    if size := settings.get('PLANNER_IMAGE_SIZE'):
        dimensions = size.split('x')
        if len(dimensions) != 2 or not all(n.isascii() and n.isdecimal() and int(n) > 0 for n in dimensions):
            raise ValueError('PLANNER_IMAGE_SIZE must be WIDTHxHEIGHT with positive integer dimensions')
        options.extend(['--image-size', *dimensions])
    return [*options, '--actor-actions-per-chunk', '32', '--no-vla-review']


def eval_one_episode(TASK_ENV, model_client):
    from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.robodojo.environment.official_episode import run_official_episode

    root = Path(os.environ['OFFICIAL_OUTPUT'])

    def run_agent(url: str, output: Path) -> None:
        result = subprocess.run([
            os.environ["AGENT_PYTHON"], "-m", "XPolicyLab.policy.HoloAgent_1_preview.agent", "run", "--integration", "robodojo",
            "--env-url", url, "--model", os.environ["PLANNER_MODEL"], "--provider-url",
            os.environ["PLANNER_PROVIDER_URL"],
            *agent_mode_args(), *actor_args,
            "--no-sam3", "--output-dir", str(output),
        ], check=False, cwd=output.parent)
        check_agent_exit(result.returncode, output)

    from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.robodojo.eef20 import official_profile
    from XPolicyLab.policy.HoloAgent_1_preview.agent.services.actor.backends.xpolicylab.hwm0 import OfficialHwmActor
    from XPolicyLab.policy.HoloAgent_1_preview.agent.services.actor.routes import build_router
    from XPolicyLab.policy.HoloAgent_1_preview.agent.services.actor.service import ActorService
    from XPolicyLab.policy.HoloAgent_1_preview.agent.services.hosting import HttpServer, create_app

    actor = OfficialHwmActor(model_client, official_profile(), os.environ['HWM0_CHECKPOINT_SHA256'])
    service = ActorService(actor, max_batch_size=1, max_sessions=1)
    server = HttpServer(create_app(build_router(service)))
    try:
        actor_args = ['--action-model-url', server.start_background(), '--action-model-binding',
                      actor.info.profile.name, '--action-model-checkpoint-sha256', actor.info.checkpoint_sha256]
        run_official_episode(TASK_ENV, root, run_agent, hybrid=True)
        (root / 'hwm0-inference.json').write_text(json.dumps({
            'model': actor.info.model_dump(), 'successful_predictions': actor.predictions}, indent=2))
    finally:
        try:
            server.stop()
        finally:
            service.close()

"""Lifecycle and acknowledged state for a prepared environment episode."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from XPolicyLab.policy.HoloAgent_1_preview.agent.artifacts.run import write_json_atomic
from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.base import EpisodeOutcome
from XPolicyLab.policy.HoloAgent_1_preview.agent.integrations.composition import assemble_tools
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.client import EnvironmentClient, EnvironmentRequestError
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.contracts import CaptureRequest, FinishRequest, RequestRejected
from XPolicyLab.policy.HoloAgent_1_preview.agent.services.environment.device_contracts import DeviceEpisodeInfo, parse_state, parse_reply
from XPolicyLab.policy.HoloAgent_1_preview.agent.telemetry.logging import get_logger
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.toolkit import ToolOutput

logger = get_logger("episode")


class Episode:
    """One projection of service receipts, shared by all episode tools."""

    def __init__(self, env, description, output, *, artifacts, image_size=(480, 360),
                 image_layout: Literal["horizontal", "separate"] = "horizontal"):
        self.env, self.description, self.output = env, description, Path(output)
        self.image_size = image_size
        self.image_layout = image_layout
        self.artifacts = artifacts
        # The service owns the authoritative snapshot sequence.  The episode
        # keeps a local mirror so actor/perception/prompt consumers can
        # use local files after the first HTTP fetch instead of downloading the
        # same remote image repeatedly.
        self.artifact_mirror = env.attach_artifact_store(self.artifacts)
        self.task_requirements = description.metadata.get("task_requirements", "")
        self.latest_snapshot = env.record(0)
        self.state = parse_state(self.latest_snapshot["state"], description)
        self.latest_feedback = None
        self.recent_observations = []
        self.finished = False
        self.outcome = None
        self.finish_request = None
        self.storage_errors = {}
        self.instruction = description.metadata.get("instruction", description.task)

    @property
    def remaining_steps(self):
        if isinstance(self.description, DeviceEpisodeInfo):
            return None
        limit = self.description.environment.max_episode_steps
        return None if limit is None else max(0, limit - self.state.native_steps)

    @property
    def task_success(self):
        return None if self.outcome is None else self.outcome["task_success"]

    def require_active(self):
        if self.finished or self.env.uncertain or self.state.ended:
            raise RequestRejected("The episode is not available for a new physical action")

    def invoke(self, handler, **arguments):
        try:
            return handler(**arguments)
        except Exception as error:
            if isinstance(error, EnvironmentRequestError):
                status = error.error.execution_status
                return ToolOutput(success=False, error=str(error), extra={
                    **(error.error.details if isinstance(self.description, DeviceEpisodeInfo) else {}),
                    "no_execution": status == "not_started", "execution_uncertain": status == "unknown",
                    "execution_status": status})
            if isinstance(error, (RequestRejected, ValidationError, ValueError)):
                return ToolOutput(success=False, error=str(error), extra={"no_execution": True})
            logger.exception("Tool %s failed", handler.__name__)
            return ToolOutput(success=False, error="Tool execution failed",
                              extra={"execution_uncertain": self.env.uncertain})

    def publish(self, reply):
        self.state = reply.state_after
        self.latest_feedback = reply.feedback
        # Failed image publication cannot replace an acknowledged state with a stale one.
        self.latest_snapshot = reply.snapshot
        self.recent_observations.append({**({"command_index": self.state.completed_commands} if isinstance(self.description, DeviceEpisodeInfo)
                   else {"step_id": self.state.native_steps}),
            "state": self.state.model_dump(mode="json"), "feedback": reply.feedback,
            "snapshot_id": None if reply.snapshot is None else reply.snapshot["snapshot_id"]})
        self.recent_observations = self.recent_observations[-6:]
        return reply

    def accept_primitive(self, reply):
        """Keep acknowledged progress visible if a later step loses its ACK."""
        self.state = reply.state_after.model_copy(deep=True)
        self.latest_feedback = reply.feedback
        if reply.snapshot is not None:
            self.latest_snapshot = reply.snapshot

    def observation(self, cameras=None):
        """Resolve current RGB and same-frame calibration without replaying motion."""
        descriptors = {camera.name: camera for camera in self.description.environment.cameras}
        names = list(descriptors) if cameras is None else cameras
        if not names or not set(names) <= descriptors.keys():
            raise ValueError("Observation requires available cameras")

        def complete(snapshot):
            if snapshot is None or snapshot["state_version"] != self.state.state_version:
                return False
            for name in names:
                frame = snapshot["cameras"].get(name)
                if frame is None or frame.get("rgb") is None:
                    return False
                if descriptors[name].has_calibration and (
                    frame.get("intrinsic_K") is None or frame.get("T_world_from_optical") is None
                ):
                    return False
            return True

        snapshot = self.latest_snapshot
        if not complete(snapshot):
            snapshot = self.env.capture(CaptureRequest(cameras=names))
            if not complete(snapshot):
                raise ValueError("Captured observation lacks current RGB or declared camera calibration")
            self.latest_snapshot = snapshot
            if self.recent_observations and self.recent_observations[-1]["state"]["state_version"] == self.state.state_version:
                self.recent_observations[-1]["snapshot_id"] = snapshot["snapshot_id"]
        self.artifact_mirror.mirror_ref(snapshot["manifest"])
        return snapshot

    def finalize(self, *, reason, status=None, summary=""):
        if not self.finished:
            if not self.env.uncertain:
                self.finish_request = {"reason": reason, "status": status, "summary": summary}
            result = self.env.finish(FinishRequest(reason=reason, status=status))
            self._record_finish(result)
        return self.outcome

    def _record_finish(self, result):
        # A local write failure cannot undo the service's confirmed outcome.
        self.outcome = result["outcome"]
        self.finished = True
        for name, value in (("finish_request.json", self.finish_request),
                            ("native_outcome.json", self.outcome)):
            try:
                write_json_atomic(self.output / name, value, ensure_ascii=True,
                                  allow_nan=False, trailing_newline=True)
            except Exception as error:
                self.storage_errors[name] = f"{type(error).__name__}: {error}"
                logger.warning("Could not persist %s: %s", name, error)

    def image_paths(self, manifest):
        return {camera: str(self.artifact_mirror.local_path(item["rgb"]))
                for camera, item in manifest["cameras"].items()}

    def close(self):
        self.env.close()


class PreparedEpisodeSession:
    """Own connections and assemble explicitly supplied tool providers."""

    def __init__(self, context, *, binding_factory=None, validate_episode=None):
        self.context, self.args = context, context.args
        self.binding_factory = binding_factory
        self.validate_episode = validate_episode
        self.tool_assembly = None
        self.episode = self.result = None
        self.tool_providers = ()
        self.action_model_name = None
        self._resources = []
        self.closed = False

    def own(self, resource):
        self._resources.append(resource)
        return resource

    def start(self):
        args = self.args
        env = EnvironmentClient(args.env_url, tracer=self.context.tracer, timeout_s=args.env_timeout_s)
        try:
            info = env.connect()
            if args.tool_profile in {"minimal", "clean"} and any(camera.has_depth for camera in info.environment.cameras):
                raise ValueError(f"{args.tool_profile} supports RGB only; start the environment service with depth disabled")
            args._episode_identity = info.model_dump(mode="json")
            args.camera_depth_enabled = {camera.name: camera.has_depth
                                         for camera in info.environment.cameras}
            for key, actual in (("run_id", info.episode_id), ("task", info.metadata.get("task_id", info.metadata.get("task", info.task))),
                                ("suite", info.metadata.get("suite")), ("seed", info.metadata.get("seed"))):
                expected = getattr(args, key, None)
                if expected is not None and str(expected) != str(actual):
                    raise ValueError(f"Episode {key} does not match the expected configuration value")
            self.episode = Episode(env, info, self.context.session_dir, artifacts=self.context.artifacts,
                                   image_size=args.image_size, image_layout=args.image_layout)
            if getattr(args, "instruction", None) is not None:
                self.episode.instruction = args.instruction
            if self.validate_episode is not None:
                self.validate_episode(self)
            self.tool_assembly = assemble_tools(self, self.context.tool_modules)
            self.tool_providers = self.tool_assembly.providers
        except BaseException:
            self.close()
            if self.episode is None:
                env.close()
            raise

    def task_succeeded(self):
        return self.episode.task_success

    def finalize(self, *, agent_result, error):
        if self.result is None:
            episode = self.episode
            error = error or getattr(agent_result, "error", None)
            if episode.env.uncertain:
                try:
                    receipt = episode.env.reconcile()
                    if receipt and receipt.get("status") == "completed":
                        result = receipt["result"]
                        if "state_after" in result:
                            episode.publish(parse_reply(result, episode.description))
                        elif "outcome" in result:
                            episode._record_finish(result)
                except Exception:
                    logger.exception("Could not reconcile the pending episode request")
            if episode.env.uncertain:
                self.result = EpisodeOutcome(success=None, accepted=False, retryable=True,
                    failure_category="execution_uncertain", metadata={"execution_uncertain": True})
            else:
                reason = "agent_error" if error else getattr(agent_result, "stop_reason", None) or ("session_finished" if agent_result is None else "agent_stopped_early")
                outcome = episode.finalize(reason=reason)
                metadata = dict(outcome)
                if episode.storage_errors:
                    metadata["storage_errors"] = dict(episode.storage_errors)
                self.result = EpisodeOutcome(success=episode.task_success, accepted=True,
                    failure_category=None if episode.task_success else reason, metadata=metadata)
        return self.result

    def close(self):
        if not self.closed:
            self.closed = True
            for resource in reversed(self._resources):
                try:
                    resource.close()
                except Exception:
                    logger.exception("Could not close prepared session resource")
            if self.episode is not None:
                self.episode.close()

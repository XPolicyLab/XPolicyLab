"""Architecture-specific action input/output adapters.

The transformer routing is shared by MoT and the shared-backbone ablation;
only the action-side preparation and projection differ.  Keeping that
difference here prevents ``JointDiT`` from accumulating architecture branches
while preserving the modules and state-dict names owned by each model.

Provenance:
    Internal source: archived NOE extraction (F054).
    Source SHA256: 512b87b204e15458137246aea69a8c75393f6829acce1dcf523a95d0f1e9a7af.
    Upstream: No additional upstream authorship assigned by this audit.
    Local changes: NOE retains the source lineage with portable module and documentation updates.
    Audit record: F054 in docs/CODE_PROVENANCE.md.
    Integration note: source attribution and portable packaging; original hashes refer to archived sources.
"""

from abc import ABC, abstractmethod


class ActionPath(ABC):
    """Prepare action tokens and decode them after the shared joint forward.

    Provenance:
        Extracted from archived NOE source::ActionPath; see module provenance (F054).
    """

    @abstractmethod
    def prepare(
        self,
        action_module,
        video_module,
        action,
        timestep,
        context,
        context_mask,
        *,
        video_state=None,
        action_profiles=None,
    ):
        """Retain the source ``ActionPath.prepare`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ActionPath.prepare; see module provenance (F054).
        """
        raise NotImplementedError

    @abstractmethod
    def project(self, action_module, video_module, tokens, state):
        """Retain the source ``ActionPath.project`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::ActionPath.project; see module provenance (F054).
        """
        raise NotImplementedError

    def condition_context(self, state, context, context_mask):
        """Return the context used by cached action inference.

        Provenance:
            Extracted from archived NOE source::ActionPath.condition_context; see module provenance
            (F054).
        """
        return context, context_mask


class IndependentActionPath(ActionPath):
    """Native ActionDiT path used by the Mutual/IDM MoT architecture.

    Provenance:
        Extracted from archived NOE source::IndependentActionPath; see module provenance
        (F054).
    """

    def prepare(
        self,
        action_module,
        video_module,
        action,
        timestep,
        context,
        context_mask,
        *,
        video_state=None,
        action_profiles=None,
    ):
        """Retain the source ``IndependentActionPath.prepare`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::IndependentActionPath.prepare; see module
            provenance (F054).
        """
        del video_module, video_state
        if not action_module.projection_profiles:
            if action_profiles is not None:
                raise ValueError(
                    "Action profiles supplied but action projection is disabled"
                )
            return action_module.pre_dit(action, timestep, context, context_mask)
        ids = action_module.resolve_projection_ids(
            action_profiles, action.shape[0], action.device
        )
        return action_module.pre_dit(
            action, timestep, context, context_mask, projection_ids=ids
        )

    def project(self, action_module, video_module, tokens, state):
        """Retain the source ``IndependentActionPath.project`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::IndependentActionPath.project; see module
            provenance (F054).
        """
        del video_module
        return action_module.post_dit(tokens, state)


class SharedActionPath(ActionPath):
    """Action IO path for the shared Transformer ablation.

    Provenance:
        Extracted from archived NOE source::SharedActionPath; see module provenance (F054).
    """

    def prepare(
        self,
        action_module,
        video_module,
        action,
        timestep,
        context,
        context_mask,
        *,
        video_state=None,
        action_profiles=None,
    ):
        """Retain the source ``SharedActionPath.prepare`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::SharedActionPath.prepare; see module provenance
            (F054).
        """
        if action_profiles is not None:
            raise ValueError("action_projection requires the mot architecture")
        if video_state is not None:
            context, context_mask = (
                video_state["context"],
                video_state["context_mask"],
            )
        return action_module.pre_dit(
            action,
            timestep,
            context,
            context_mask,
            video=video_module,
        )

    def project(self, action_module, video_module, tokens, state):
        """Retain the source ``SharedActionPath.project`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::SharedActionPath.project; see module provenance
            (F054).
        """
        return action_module.post_dit(tokens, state, video=video_module)

    def condition_context(self, state, context, context_mask):
        """Retain the source ``SharedActionPath.condition_context`` implementation with documented adaptations.

        Provenance:
            Extracted from archived NOE source::SharedActionPath.condition_context; see module
            provenance (F054).
        """
        del context, context_mask
        return state["context"], state["context_mask"]


def build_action_path(architecture: str) -> ActionPath:
    """Retain the source ``build_action_path`` implementation with documented adaptations.

    Provenance:
        Extracted from archived NOE source::build_action_path; see module provenance (F054).
    """
    if architecture == "mot":
        return IndependentActionPath()
    if architecture == "shared":
        return SharedActionPath()
    raise ValueError("Expected mot or shared transformer architecture")

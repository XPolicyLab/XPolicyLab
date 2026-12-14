"""Detect repeated model turns with the same public execution evidence."""

import re

_READS = frozenset({
    "camera", "depth", "find", "image", "look", "measure", "state", "task", "things",
    "to_pixel", "to_world",
})
_MOTIONS = frozenset({"goto", "gripper", "home", "move", "wait"})
_WARN_AFTER = 3
_STOP_AFTER = 6
_MIN_STALLED_SECONDS = 90
_OUTSIDE_MARK = re.compile(r"note: mark .+ is outside the .+ picture region")


class StagnationTracker:
    """Recognize a run of equivalent turns without requesting more observations.

    Inputs also come from episode records for offline analysis. An executed motion
    is eligible only when it reported a failure and both its public pose and
    rendered scene match across the turn. Missing evidence resets that sequence.
    """

    def __init__(self):
        self._signature = None
        self._last_turn = 0
        self._first_turn = 0
        self._first_seconds = 0.0
        self._repeated_turns = 0
        self._reported_stop = False
        self.advanced = False

    def _semantic(self, *, turn, seconds, progress):
        # Rewording a question/phase, fetching old cells, and measuring a pixel
        # again do not replenish a diagnostic budget. Keep bounded novelty sets.
        if not hasattr(self, '_seen_geometry'):
            self._seen_geometry, self._seen_effects = set(), set()
            self._evidence_turn = self._effect_turn = self._notice_turn = turn
            self._semantic_seconds = seconds
        geometry, effects = set(progress['geometry']), set(progress['effects'])
        new_geometry = bool(geometry - self._seen_geometry)
        new_effect = bool(effects - self._seen_effects)
        self.advanced = new_geometry or new_effect
        if new_geometry:
            self._evidence_turn = turn
        if new_effect:
            self._effect_turn = self._evidence_turn = turn
        # Saturation stops accepting novelty, rather than forgetting old evidence.
        if len(self._seen_geometry) < 512:
            self._seen_geometry.update(sorted(geometry)[:512-len(self._seen_geometry)])
        if len(self._seen_effects) < 256:
            self._seen_effects.update(sorted(effects)[:256-len(self._seen_effects)])
        no_evidence = turn - self._evidence_turn >= 6
        no_effect = turn - self._effect_turn >= 12
        if (no_evidence or no_effect) and turn-self._notice_turn >= 6 and seconds-self._semantic_seconds >= 90:
            self._notice_turn = turn
            return {'decision': 'reorganize', 'reason': 'no_stage_effect' if no_effect else 'no_new_evidence',
                    'turn': turn, 'first_turn': self._effect_turn if no_effect else self._evidence_turn,
                    'repeated_turns': turn-(self._effect_turn if no_effect else self._evidence_turn),
                    'stalled_seconds': round(seconds-self._semantic_seconds, 3),
                    'new_geometry': new_geometry, 'new_effect': new_effect}
        return None

    def observe(self, *, turn, seconds, step_before, step_after, images, calls, outputs,
                before_state=None, after_state=None, question=None, evidence=None, progress=None):
        if progress is not None:
            return self._semantic(turn=turn, seconds=seconds, progress=progress)
        signature = self._fingerprint(step_before, step_after, images, calls, outputs,
                                      before_state, after_state)
        if (question and before_state is not None and before_state == after_state
                and step_before == step_after and calls and all(
                    call["name"].rsplit(".", 1)[-1] in {"look", "image", "camera", "state"} or call["name"].startswith("memory.")
                    for call in calls)):
            # State contains raw image hashes, independent of crops/overlays.
            # Rewording a question alone is not evidence of progress.
            signature = ("unresolved_observation", after_state, evidence)
        if signature is None or signature != self._signature or turn != self._last_turn + 1:
            self._first_turn = turn
            self._first_seconds = seconds
            self._repeated_turns = 0
            self._reported_stop = False
        self._signature = signature
        self._last_turn = turn
        if signature is None:
            return None

        self._repeated_turns += 1
        stalled_seconds = seconds - self._first_seconds
        if self._repeated_turns == _WARN_AFTER:
            decision = "warn"
        elif (self._repeated_turns >= _STOP_AFTER and stalled_seconds >= _MIN_STALLED_SECONDS
              and not self._reported_stop):
            decision = "stop"
            self._reported_stop = True
        else:
            return None
        return {"decision": decision, "reason": signature[0], "turn": turn,
                "first_turn": self._first_turn, "repeated_turns": self._repeated_turns,
                "stalled_seconds": round(stalled_seconds, 3)}

    @staticmethod
    def _fingerprint(step_before, step_after, images, calls, outputs, before_state, after_state):
        if (not calls or step_before is None or step_after is None or step_after < step_before
                or before_state != after_state):
            return None

        steps = step_after - step_before
        if not steps and images and all(call["name"].rsplit(".", 1)[-1] == "look"
                                       and not (call.get("error") or call.get("stop")) for call in calls):
            # The pixels include the actual crop and overlays. Rejected marks
            # outside that crop add no visual evidence, even if their list grew.
            lines = [line.strip() for output in outputs for line in output.splitlines() if line.strip()]
            attachments = [line for line in lines if not _OUTSIDE_MARK.fullmatch(line)]
            if all(line == "None" or line.startswith("[picture attached: ") and line.endswith("]")
                   for line in attachments):
                return "repeated_observation", step_after, after_state, tuple(images), tuple(attachments)

        call_keys = []
        failed_motion = False
        for call in calls:
            name = call["name"]
            method = name.rsplit(".", 1)[-1]
            arguments = call.get("args", "")
            error = call.get("error")
            # Compact logs intentionally elide large arguments. They cannot
            # establish that two calls inspected the same target.
            if call.get("stop") or arguments == "?" or "..." in arguments or "<array " in arguments:
                return None
            failed = method in _MOTIONS and bool(error)
            if method not in _READS and "dry_run=True" not in arguments and not failed:
                return None
            failed_motion |= failed
            call_keys.append((name, arguments, error))

        if steps and (not failed_motion or before_state is None):
            return None
        reason = "repeated_failed_motion" if failed_motion else "repeated_observation"
        return reason, step_after if steps == 0 else steps, after_state, tuple(call_keys), tuple(images), tuple(outputs)

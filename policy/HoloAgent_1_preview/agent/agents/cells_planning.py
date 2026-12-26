"""Alternate visual subtask checkpoints with execution in one persistent kernel."""
import ast
import json
from dataclasses import replace
from pathlib import Path

from pydantic import TypeAdapter

from XPolicyLab.policy.HoloAgent_1_preview.agent.context.prompt import Prompt
from XPolicyLab.policy.HoloAgent_1_preview.agent.context.subtask_plan import (
    planning_observation_metadata, planning_receipt_evidence, subtask_planning_prompt,
)
from XPolicyLab.policy.HoloAgent_1_preview.agent.execution.code_as_policy.client import Robot
from XPolicyLab.policy.HoloAgent_1_preview.agent.provider.planning import request_plan
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.subtask_plan.contracts import DeferDecision, PlanDecision
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.subtask_plan.controller import (
    DeferrableSubtaskState, PlanReviewRequired, PlanningStopped, SubtaskState,
)
from XPolicyLab.policy.HoloAgent_1_preview.agent.tools.toolkit import ImageAttachment


_DEFERRABLE_DECISION = TypeAdapter(PlanDecision | DeferDecision)


def _checkpoint_reason(code: str) -> str | None:
    try:
        tree = ast.parse(code.strip())
    except SyntaxError:
        return None
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == 'checkpoint']
    if not calls:
        return None
    error = 'Use checkpoint() or checkpoint("reason") alone in a cell; no code was executed.'
    call = calls[0]
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr) or tree.body[0].value is not call:
        raise ValueError(error)
    if not call.keywords and not call.args:
        return ''
    if not call.keywords and len(call.args) == 1:
        argument = call.args[0]
        if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
            return argument.value
    raise ValueError(error)


class PlannedCellRobot(Robot):
    """Bind actor calls to the current assignment and the binding's full control scope."""

    _actor_budget_fields = ('actions_per_chunk', 'max_chunks')

    def __init__(self, url: str, *, image_dir: Path, state: SubtaskState | None):
        super().__init__(url, image_dir=image_dir)
        self.state = state
        self._actor_groups: tuple[str, ...] = ()
        for spec in self.schemas:
            if spec['name'] == 'actor_act':
                inputs = spec['inputSchema']
                self._actor_groups = tuple(inputs['properties']['active_groups']['items'].get('enum', ()))
                for field in (('instruction', 'active_groups') if state is not None else ('active_groups',)):
                    del inputs['properties'][field]
                    inputs['required'].remove(field)
                for field in self._actor_budget_fields:
                    del inputs['properties'][field]
                if state is None:
                    inputs['properties']['instruction']['description'] = (
                        'One English instruction for a single skill and its completion boundary '
                        'from the Action vocabulary. Use Direct tools for standalone pickup.')
                spec['description'] += ' All declared control groups are enabled; the session sets the chunk budget.'

    def call(self, name: str, **arguments):
        return super().call(name, **self.prepare_arguments(name, arguments))

    def prepare_arguments(self, name: str, arguments: dict) -> dict:
        if name == 'actor_act':
            if self.state is not None:
                if self.state.current is None:
                    raise RuntimeError('Actor execution requires an active planner subtask')
                arguments['instruction'] = self.state.current.instruction
            if not self._actor_groups:
                raise RuntimeError('Actor execution requires a binding with declared control groups')
            arguments['active_groups'] = list(self._actor_groups)
            for field in self._actor_budget_fields:
                arguments.pop(field, None)
        return arguments


class CellsPlanning:
    def __init__(self, max_checks: int, root: Path, task: str, *, review_tool: str, actor_enabled: bool,
                 locate_enabled: bool, defer_on_limit: bool):
        self.state = DeferrableSubtaskState(max_checks) if defer_on_limit else SubtaskState(max_checks)
        self.base = subtask_planning_prompt(task, for_cells=True)
        self.review_tool = review_tool
        if review_tool == 'capture_scene':
            localization = (
                'The executor can use locate to triangulate the same tracked point across calibrated RGB views. '
                'Use it when a verified 3D point would help set a safe approach or placement pose. '
                if locate_enabled else 'Localization is unavailable. '
            )
            guidance = (
                'The executor has RGB capture, pose moves and hold. It can set the gripper opening during '
                'a move, but has no separate grasp or release primitives. Depth is unavailable. '
                f'{localization}'
                'When the executor reports Progress stalled, compare its report and receipts with the fresh '
                'scene. If the subtask is still incomplete and has not progressed, do not continue the '
                'unchanged strategy. Use revise with a materially different, observation-grounded next step '
                'that fits the remaining budget, such as a new view, a safer approach, or a supported '
                'primitive instead of another identical attempt. Explain the change in evidence and say what '
                'to do differently in the revised instruction; rewording alone is not a strategy change. '
                'Use blocked if there is no safe, executable alternative.'
            )
            if actor_enabled:
                guidance += (' For a new grasp, move and visually verify open-pad alignment with the assigned '
                             'target before calling actor_act. This prerequisite overrides the generic actor '
                             'fallback: if alignment cannot be established, request review rather than '
                             'delegating the approach to the actor. '
                             'It also prefers actor_act for precision operations such as insertion and '
                             'constrained placement. For ordinary operations, it uses primitives when they '
                             'can safely complete the operation; otherwise it uses actor_act. '
                             'The actor receives the current subtask instruction and all declared control groups. '
                             'After two confirmed actor misses on the same grasp target, use move for the grasp '
                             'if safe, or revise the plan; do not ask for another actor attempt on that grasp. '
                             'A checkpoint or revision does not reset the miss count for the same grasp.')
            else:
                guidance += ' No actor is available.'
            self.base = self.base.append(system=guidance)
        elif defer_on_limit:
            self.base = self.base.append(system=(
                'When the executor reports Progress stalled, compare the report and receipts with the fresh '
                'scene. If the current strategy has not progressed, do not continue the unchanged strategy. '
                'Use scene.remaining_steps when available to budget the full operation through grasp, '
                'transport, release and clearance, preserving steps for required return and other goals. '
                'If another correction would crowd out safe independent work, prioritize a required goal '
                'that is still untouched over repeated refinement of a partially achieved placement. '
                'Before the window cap, use revise with the same subtask ID to assign that independent goal; '
                'update plan to retain the original goal as unfinished and explain the trade-off in evidence. '
                'This does not reset the execution window budget. Use next only for observed completion. '
                'Only revisit the unfinished goal when a materially different, observation-grounded approach '
                'fits the remaining budget. If no safe alternative fits and the task is incomplete, use blocked.'
            ))
        if review_tool == 'capture_scene' or defer_on_limit:
            self.base = self.base.append(system=(
                'Track confirmed failed attempts for the same unfinished goal in plan across checkpoints, '
                'tool and strategy changes, and revisions. Use the executor report, receipts, and fresh scene. '
                'Count each ended attempt once, not its cells, actor chunks, or intermediate motions. '
                'After three failed attempts on the same goal, stop attempting it. Before the window cap, '
                'use revise with the same subtask ID if there is a safe independent goal that fits the '
                'remaining budget. Record the postponed goal in plan as unfinished with its last observed '
                'state and failure count. Do not mark it complete with next. Revisit it only after independent '
                'work, if a concrete new approach is supported by the scene and budget remains. If there is '
                'no safe independent goal to pursue, use blocked. Do not finish with an unfinished required goal.'
            ))
        if defer_on_limit:
            self.base = self.base.append(system=(
                'At a review with execution_window_exhausted=true, do not start, continue or revise the '
                'exhausted goal. If it is unfinished and a safe independent goal remains, return '
                '{"decision":"defer","evidence":"why the current goal is unfinished and the replacement is safe",'
                '"subtask":{"subtask_id":"new-id","instruction":"independent goal",'
                '"completion_criteria":"visible success"}}. This starts a new execution budget without '
                'marking the old goal complete. Apply the same instruction and holding constraints as for next. '
                'Never retry a goal in deferred_subtasks, even with another ID, strategy or wording. '
                'Use next only if the current goal is visibly complete, and finish only if all required '
                'outcomes are visible, including deferred ones. If no independent goal can safely proceed, '
                'use blocked when the task is incomplete.'
            ))
        self.log = root / 'cells_plan.jsonl'
        self.needs_review = True
        self.call_ids: list[str] = []
        self.feedback = ''
        self.review_reason = ''
        self.review_trigger = 'initial'
        self.decision_rejection = ''

    def record(self, **fields):
        with self.log.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(fields, ensure_ascii=False) + '\n')

    def review(self, agent, robot, conversation, turn):
        receipt = robot.call(self.review_tool)
        agent.kernel.record(receipt)
        version = receipt.data.get('state_version')
        if (agent.bridge.revoked or receipt.data.get('call_ok') is False or not receipt.images or version is None
                or version != receipt.data.get('image_state_version')):
            raise PlanningStopped('observation_unavailable', 'No confirmed current scene; stop without replay')
        mime_types = {'.jpg': 'image/jpeg', '.png': 'image/png', '.webp': 'image/webp'}
        images = tuple(ImageAttachment(path.read_bytes(), mime_types[path.suffix]) for path in receipt.images)
        review_context = {'review_trigger': self.review_trigger}
        if self.review_reason:
            review_context['checkpoint_reason'] = self.review_reason
        if self.decision_rejection:
            review_context['previous_decision_rejected'] = self.decision_rejection
        evidence = [planning_receipt_evidence(key, agent.kernel.receipt_tools[key], agent.kernel.receipts[key].data)
                    for key in self.call_ids]
        scene = planning_observation_metadata(receipt.data)
        checkpoint = replace(self.base, images=images).append(user=json.dumps({
            **self.state.context(), 'scene': scene, 'window_receipts': evidence,
            'last_cell_output': self.feedback, **review_context}))
        agent._active()
        reply = request_plan(agent.client, checkpoint, model=agent.model, api_key=agent.api_key,
                             reasoning_effort=agent.effort)
        agent._active()
        decision = (_DEFERRABLE_DECISION.validate_json(reply.text) if isinstance(self.state, DeferrableSubtaskState)
                    else PlanDecision.model_validate_json(reply.text))
        fields = dict(turn=turn, observation=receipt.call_id, state_version=version,
                      decision=decision.model_dump(exclude_none=True), window_receipts=self.call_ids,
                      window_evidence=evidence, remaining_steps=scene.get('remaining_steps'), **review_context)
        self.decision_rejection = ''
        try:
            self.state.advance(decision)
        except PlanReviewRequired as error:
            self.decision_rejection = str(error)
            fields['decision_rejected'] = self.decision_rejection
            return
        finally:
            self.record(**fields)
        if decision.decision == 'finish':
            finish = robot.call('finish', status='success', summary=decision.evidence)
            agent.kernel.record(finish)
            if agent.bridge.finish_request is None:
                raise PlanningStopped('finish_failed', 'Missing finish acknowledgement')
            self.state.finished = True
            return
        assignment = Prompt(user='Execute only this current subtask: ' + self.state.current.model_dump_json()
                            + '\nUse this current scene, not older images. When ready for review or blocked, '
                            'send checkpoint() or checkpoint("reason") alone as your next cell. In the reason, '
                            'name the target and strategy, what you verified and how, and the first unmet '
                            'criterion or blocker. Say if the result is unclear. Do not finish the episode.',
                            images=images)
        conversation.assign(assignment, agent.model, agent.model_protocol, agent.effort)
        self.needs_review, self.call_ids, self.feedback = False, [], ''
        self.review_reason = ''

    def execute(self, kernel, code: str, turn: int):
        try:
            reason = _checkpoint_reason(code)
        except ValueError as error:
            return str(error), [], False
        if reason is not None:
            self.review_reason = reason
            self.review_trigger = 'checkpoint'
            self.needs_review = True
            return 'Planner review requested.', [], True
        before = len(kernel.receipts)
        output = kernel.run(code)
        ids = list(kernel.receipts)[before:]
        self.call_ids.extend(ids)
        self.feedback, _, ok = output
        self.needs_review = not ok
        if not ok:
            self.review_trigger = 'cell_error'
        self.record(turn=turn, subtask_id=self.state.current.subtask_id, window=self.state.checks, receipts=ids, ok=ok)
        return output

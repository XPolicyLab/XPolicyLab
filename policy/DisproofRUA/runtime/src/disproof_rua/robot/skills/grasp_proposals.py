"""Optional geometric and learned grasp suggestions over public observations."""
from pathlib import Path
from collections.abc import Mapping
import hashlib
from typing import Any

import numpy as np
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

from disproof_rua.camera import library as camera_geometry
from disproof_rua.types import CameraFrame, OperationStopped, Pose, Result
from ..actions import CartesianMotion, GripperControl, GraspInference
from ..base import select_effector
from ..artifacts import save_artifact, record_candidate_result
from .. import library as robot_geometry
from .grasping import execute_grasp
from .scene import region_of_points


class GraspProposals:
    actions: Any
    max_opening_m: dict[str, float]
    required_actions = (CartesianMotion, GripperControl, GraspInference)

    def propose_grasps(self, frame: CameraFrame, bbox: tuple[float, float, float, float], *,
                       seed: tuple[float, float] | None = None, clearance: float = .08,
                       max_candidates: int | None = 12, depth: float = .015,
                       mask: np.ndarray | None = None,
                       geometry: Mapping | None = None,
                       contact_bbox: tuple[float, float, float, float] | None = None,
                       avoid: list[dict] | None = None,
                       opening: float = 1.,
                       save_path: str | Path | None = None,
                       effector: str | None = None) -> dict:
        """Offer geometric and GraspGenX candidates together, without moving.

        bbox/mask should cover the object's visible body, not only a handle tip.
        Optional contact_bbox restricts the desired contact within that cloud.
        Pass camera.frame after observe(), with 0..1000 image coordinates and
        preferably a foreground seed. Pass same-frame geometry from the camera
        reconstruction Skill when native depth is unavailable.
        An optional boolean mask (e.g. segment_region saved sample) must match
        this frame. Each candidate names its source and score_kind. Model scores
        and geometric span margins are NOT comparable or success probabilities.
        max_candidates limits EACH source separately; None returns all screened
        distinct poses. Only near-identical poses merge, with duplicates recorded.
        Endpoint gripper checks do not certify the full arm or approach corridor.
        Inspect suggestions and warnings, then optionally call grasp_proposal().
        avoid can contain previously failed candidates in the same setup. It only
        lowers their rank; omit it after changing station, route or target.
        opening is an explicit normalized entry opening (default fully open).
        Model conditioning, screening and grasp_proposal use that same opening
        calibration; execution still reports actual measured arrival.
        save_path optionally saves this exact batch with fixed candidate_id values.
        A later script can load_grasp_candidate(path, id) instead of regenerating.
        Use a new filename for a new batch; saved data does not refresh the scene.
        """
        if (not np.isfinite([clearance, depth, opening]).all() or clearance <= 0 or depth < 0
                or not 0 < opening <= 1
                or (max_candidates is not None and (isinstance(max_candidates, bool)
                    or not isinstance(max_candidates, int) or max_candidates <= 0))):
            raise ValueError('Use positive clearance, nonnegative depth and a positive per-source limit or None')
        if save_path is not None and Path(save_path).exists():
            raise FileExistsError(f'Choose a new candidate file: {save_path}')
        name = select_effector(self.max_opening_m, effector)
        if geometry is None:
            points, background = camera_geometry.foreground_cloud(frame, bbox, seed, mask=mask)
        else:
            fingerprint = hashlib.sha256(frame.rgb.tobytes()).hexdigest()
            if geometry.get('sequence') != frame.sequence or geometry.get('rgb_sha256') != fingerprint:
                raise ValueError('Reconstructed grasp geometry must match the selected camera frame')
            points = np.asarray(geometry['points'], dtype=float)
            background = np.asarray(geometry['background'], dtype=float)
            for cloud in (points, background):
                if cloud.ndim != 2 or cloud.shape[1] != 3 or not np.isfinite(cloud).all():
                    raise ValueError('Reconstructed grasp geometry requires finite world-metre XYZ points')
        contacts = points if contact_bbox is None else camera_geometry.cloud_in_box(frame, points, contact_bbox)
        if len(contacts) < 9:
            raise ValueError('Too little observed contact geometry; select another patch or view')
        contact_region = region_of_points(contacts, frame.sequence)
        current = self.actions.read_tcp(effector=name)
        binding = self.actions.read_grasp_geometry(effector=name, opening=opening)
        grip = self.actions.read_gripper(effector=name)
        if grip.opening is None and (geometry is None or grip.commanded_opening is None):
            raise ValueError('Observe the current jaw opening before screening candidates')
        if grip.opening is None:
            # The open hand envelope is used only to exclude uncertain robot
            # pixels, never as a measurement of the current jaw width.
            current_binding = self.actions.read_grasp_geometry(effector=name, opening=1.)
        elif binding.get('opening_calibrated', False):
            current_binding = self.actions.read_grasp_geometry(effector=name, opening=grip.opening)
        else:
            current_binding = binding
        width = self.actions.read_gripper_width(effector=name, opening=opening)
        geometric = robot_geometry.geometric_grasps(contacts, current, width,
            clearance, depth, frame.sequence, viewpoint=tuple(frame.world_from_camera[:3, 3]),
            symmetric_jaws=binding.get('symmetric_jaws', False))
        learned, prediction, inference_error = [], None, None
        try:
            prediction = self.actions.infer_grasps(points, effector=name, opening=opening)
        except OperationStopped as exc:
            if exc.status != 'unknown':
                raise
            inference_error = exc.message
        if prediction is not None:
            reference = Rotation.from_quat(current.quaternion)
            for index in np.argsort(-prediction['scores']):
                matrix = prediction['grasps'][index]
                rotation = matrix[:3, :3]
                position = matrix[:3, 3] + rotation @ np.asarray(binding['model_base_to_native_tcp_m'])
                variants = [rotation]
                if binding.get('symmetric_jaws', False):
                    variants.append(rotation @ np.diag([-1., -1., 1.]))
                variants.sort(key=lambda value: (Rotation.from_matrix(value) * reference.inv()).magnitude())
                for variant_index, variant in enumerate(variants):
                    quaternion = tuple(Rotation.from_matrix(variant).as_quat())
                    learned.append({
                        'target': Pose(tuple(position), quaternion),
                        'pregrasp': Pose(tuple(position - variant[:, 2] * clearance), quaternion),
                        'score': float(prediction['scores'][index]), 'score_kind': 'model_confidence',
                        'model_index': int(index), 'variant_index': variant_index,
                        'request_id': prediction['request_id'],
                    })
        observed = robot_geometry.without_current_hand(np.concatenate((points, background)), current, current_binding)
        obstacles = robot_geometry.without_current_hand(background, current, current_binding)
        all_tree = KDTree(observed) if len(observed) else None
        obstacle_tree = KDTree(obstacles) if len(obstacles) else None
        candidates, rejected, sources = [], [], {}
        for source, proposals in (('geometry', geometric), ('graspgenx', learned)):
            valid = []
            for proposal in proposals:
                screen = robot_geometry.check_grasp_geometry(proposal['pregrasp'], proposal['target'],
                                                       contacts, all_tree, obstacle_tree, binding)
                entry = {**proposal, 'source': source, 'effector': name,
                         'observation_sequence': frame.sequence, 'screen': screen, 'opening': opening,
                         'contact_region': contact_region}
                if screen['valid']:
                    valid.append(entry)
                else:
                    rejected.append({'source': source, 'model_index': proposal.get('model_index'),
                                     'variant_index': proposal.get('variant_index'),
                                     'geometry_parameters': proposal.get('geometry_parameters'), **screen})
            ranked = robot_geometry.rank_grasps(valid, current, avoid=avoid, limit=None,
                                          symmetric_jaws=binding.get('symmetric_jaws', False))
            selected = ranked if max_candidates is None else ranked[:max_candidates]
            candidates.extend(selected)
            sources[source] = {'status': 'unavailable' if source == 'graspgenx' and inference_error else 'ok',
                               'generated': len(proposals), 'valid': len(valid), 'distinct': len(ranked),
                               'returned': len(selected), 'omitted_by_limit': len(ranked) - len(selected)}
        if inference_error:
            sources['graspgenx']['error'] = inference_error
        warnings = []
        if grip.opening is None or not binding.get('opening_calibrated', False):
            warnings.append('Current-hand removal uses the calibrated open envelope; '
                            'finger travel was not calibrated. Near-hand obstacles remain uncertain')
        if not any('surface_approach' in c['geometry_parameters'] for c in geometric):
            warnings.append('Observed patch did not establish a stable surface normal; '
                            'geometric entries retain the downward/tilted alternatives')
        if len(points) < 100:
            warnings.append('Sparse visible object cloud; another view may improve proposals')
        if avoid:
            warnings.append('Previously failed approaches are deprioritized, not forbidden; '
                            'reevaluate after changing station, route or target')
        if inference_error:
            warnings.append('Model inference unavailable; only geometric candidates are present: ' + inference_error)
        result = {'candidates': candidates, 'sources': sources, 'rejected': rejected, 'input_points': len(points),
                'contact_points': len(contacts), 'warnings': warnings,
                'provenance': None if prediction is None else prediction['provenance'],
                'request_id': None if prediction is None else prediction['request_id'],
                'score_note': 'Scores are source-specific preferences, NOT comparable across sources or calibrated '
                              'success probabilities. Higher score alone is not a reason to choose a grasp. '
                              'The limit is per source; max_candidates=None exposes all distinct screened poses.',
                'message': 'Reobserve after scene changes. No full-arm reachability or clearance guarantee.'}
        if save_path is not None:
            for index, candidate in enumerate(candidates):
                candidate['candidate_id'] = f'C{index}'
            result['saved_path'] = str(Path(save_path).resolve())
            save_artifact(save_path, result, kind='grasp_proposals')
        return result

    def grasp_proposal(self, proposal: dict, *, effector: str | None = None,
                       resume: bool = False, position_tolerance_m: float | None = None,
                       rotation_tolerance_rad: float | None = None,
                       stop_on_stall: bool = False) -> Result:
        """Execute one chosen suggestion and confirm contact; does not lift.

        Use a candidate from propose_grasps on the current scene. Opening,
        approach, contact and closure use the same native checks as grasp().
        Holding sensors do not identify the object: observe and use lift() only
        for a free object. Existing pick/grasp remain available independently.
        After reobserving, resume=True continues only an open empty hand already
        on this approach; it never releases a load or repeats completed opening.
        None uses the same device arrival tolerances as grasp(); explicitly
        tighter thresholds remain available when the contact geometry needs them.
        stop_on_stall permits yielding to inspect a plateau, as in grasp().
        """
        name = select_effector(self.max_opening_m, effector)
        if proposal.get('effector') != name:
            return Result('failure', 'Proposal belongs to a different effector')
        above, target = proposal['pregrasp'], proposal['target']
        if not isinstance(above, Pose) or not isinstance(target, Pose):
            raise ValueError('Proposal requires measured-frame pregrasp and target Poses')
        result, _ = execute_grasp(self.actions, above, target, name, resume=resume,
                                  opening=proposal.get('opening', 1.),
                                  stop_on_stall=stop_on_stall,
                                  position_tolerance_m=position_tolerance_m,
                                  rotation_tolerance_rad=rotation_tolerance_rad,
                                  contact=proposal.get('contact_region'))
        record_candidate_result(proposal, 'execute', result, inputs={
            'target': target, 'pregrasp': above, 'effector': name,
            'opening': proposal.get('opening', 1.), 'resume': resume,
            'position_tolerance_m': position_tolerance_m,
            'rotation_tolerance_rad': rotation_tolerance_rad, 'stop_on_stall': stop_on_stall,
            'contact': proposal.get('contact_region'),
        })
        return result

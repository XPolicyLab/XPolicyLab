"""Twin-backed implementations of the Direct scene tool contracts."""
import os
import re
import threading
import time
from copy import deepcopy
from io import BytesIO
from dataclasses import replace
import numpy as np
from PIL import Image, ImageDraw
from twin_rua.services.environment.contracts import CaptureRequest, RequestRejected
from twin_rua.services.environment.input_errors import InputRejected
from twin_rua.services.environment.client import EnvironmentRequestError
from twin_rua.telemetry.logging import get_logger

logger = get_logger("scene.twin")
from twin_rua.services.twin.host import compact
from twin_rua.services.twin.features import features
from twin_rua.services.twin.landmark import landmark
from twin_rua.services.twin.refine import BOX, bounds, region, zoom_overlay_png
from twin_rua.services.twin.reconstruct import locate_object, project, NoAttributablePixels, search_region
from twin_rua.services.twin.validation import decode, geometry_status, half_extents, silhouette
from twin_rua.tools.gripper.contracts import MOTION_PROFILES
from twin_rua.tools.presentation import state_for_model as format_state, round_physical
from twin_rua.tools.toolkit import ImageAttachment, ToolOutput, ToolSpec, bind_tools, schema
from twin_rua.context.prompt import PromptContribution
from .perception import snapshot_images, snapshot_metadata
from .provider import SceneTools, tool_specs


def visual_audit_spec(cameras):
    cam_names = list(cameras)
    fields = {
        "question": {
            "type": "string",
            "minLength": 1,
            "maxLength": 1200,
            "description": "Concrete question about current physical scene state, Twin sync, object uprightness/support/grasp, or UID alignment.",
        },
        "uids": {
            "type": "array",
            "minItems": 1,
            "maxItems": 8,
            "uniqueItems": True,
            "items": {"type": "string", "minLength": 1},
            "description": "Optional Twin UIDs to highlight and magnify (side-by-side raw vs Twin overlay crops).",
        },
    }
    if cam_names:
        fields["cameras"] = {
            "type": "array",
            "minItems": 1,
            "maxItems": len(cam_names),
            "uniqueItems": True,
            "items": {"type": "string", "enum": cam_names},
            "description": "Optional camera subset; omit to audit all available cameras.",
        }
    return ToolSpec(
        "visual_audit",
        "Spawn a brand-new independent zero-history visual critic to audit fresh raw multi-view RGB alongside current "
        "Twin state and projected Twin UID overlays (with magnified crops). Use when uncertain whether Twin is synced, "
        "whether a Twin box/label/support_state/held_by matches reality, or whether an object is upright/toppled/dropped. "
        "Read-only; never advances physics and works even when Twin is lagging or unavailable.",
        schema(fields, ("question",)),
        True,
    )

def _attach_refinement(frame, evidence, out, images):
    overlays = {}
    if 'zoom' in evidence:
        name, roi, pixel, z = evidence['zoom']
        if pixel is None and (z.mask is None or not z.mask.any()):
            pixel = [(roi[1]+roi[3])//2, (roi[0]+roi[2])//2]
        overlays[name] = z.crop_box_xyxy, roi, z.mask, pixel
        out['zoom_refine'] = dict(camera=name, crop_box_xyxy=z.crop_box_xyxy, sam_status=z.status, score=z.score, source=z.source)
    if 'foreground' in evidence:
        name, mask, score, source, pixel = evidence['foreground']
        refined = source.startswith('sam3_zoom')
        if refined:
            out['mask_source'] = source
        if not out.get('found') or 'rejection' in out or out.get('quality') == 'inferred':
            roi = bounds(mask)
            out['mask_2d'] = dict(camera=name, box_xyxy=roi, center_rc=np.argwhere(mask).mean(0).tolist(),
                pixel_area=int(mask.sum()), score=score, source=source, refined_by_zoom=refined, sam_status='matched')
            if not refined:
                overlays[name] = region(roi, frame['public']['cameras'][name], .35, 24), roi, mask, pixel
    for name, (crop, roi, mask, pixel) in overlays.items():
        data = zoom_overlay_png(frame['rgb'][name], crop, agent_box=roi, sam_mask=mask, point=pixel)
        images.append(ImageAttachment(data, name='zoom_refine_'+name))
    if overlays:
        out['image_cameras'] = [image.name for image in images]


def state_for_model(state):
    return format_state(state, twin=True)

def _cross_triangulate_enabled() -> bool:
    value = os.environ.get("RD_CROSS_SNAPSHOT_TRIANGULATE", "0").strip().casefold()
    if value not in ("1", "true", "on", "0", "false", "off", ""):
        raise ValueError("RD_CROSS_SNAPSHOT_TRIANGULATE must be on or off")
    return value in ("1", "true", "on")

def _vector(n, **limits):
    return dict(type="array", items=dict(type="number", **limits), minItems=n, maxItems=n)

def _infer_triangulate_snapshot_id(observations):
    if not isinstance(observations, list) or not observations:
        return None
    sids = []
    for obs in observations:
        if not isinstance(obs, dict):
            return None
        sid = obs.get("snapshot_id")
        if not isinstance(sid, str) or not sid.strip():
            return None
        sids.append(sid)
    return sids[-1], sids

def _kinematics_schema(calibrated):
    from twin_rua.services.twin.reach import MOVE_OPTIONS
    text, number, positive = dict(type='string', minLength=1), dict(type='number'), dict(type='number', exclusiveMinimum=0)
    def either(*keys):
        return dict(oneOf=[dict(required=[k]) for k in keys])
    placement = dict(place_pose=_vector(6), receiver_uid=text, place_mode=dict(enum=['on_top', 'inside', 'align']),
                     place_z_clearance_m=number)
    receiver = dict(place_mode=['receiver_uid'], place_z_clearance_m=['receiver_uid'])
    direct = dict(xyz_m=_vector(3), approach=_vector(3), jaw_axis=_vector(3))
    held = schema(dict(held_uid=text, uid=text, delta_xyz_m=_vector(3), delta_rpy_rad=_vector(3), **placement))
    held.update(dependentRequired=receiver, allOf=[either('uid', 'held_uid'), dict(oneOf=[
        dict(required=['place_pose']), dict(required=['receiver_uid']),
        dict(anyOf=[dict(required=[k]) for k in ('delta_xyz_m', 'delta_rpy_rad')])])])
    feature = schema(dict(held_uid=text, arm=text, feature_world=_vector(3), target_world=_vector(3), axis_world=_vector(3),
                          target_axis_world=_vector(3)), ['feature_world', 'target_world'])
    feature['allOf'] = [either('held_uid', 'arm')]
    feature['dependentRequired'] = dict(axis_world=['target_axis_world'], target_axis_world=['axis_world'])
    line = dict(point_world=_vector(3), axis_world=_vector(3), angle_rad={'type': 'number', 'not': {'const': 0}})
    pivot = schema(dict(held_uid=text, arm=text, feature_world=_vector(3), pivot=schema(line, line)), ['pivot'])
    pivot['allOf'] = [either('held_uid', 'arm')]
    poses = dict(type='array', minItems=1, items=_vector(6))
    modes = dict(pose=_vector(6), poses=dict(poses, maxItems=4), waypoints=dict(poses, maxItems=4),
                 transform=dict(oneOf=[schema(direct, direct), held, feature, pivot]))
    modes['transfer'] = schema(dict(uid=text, target_pose=_vector(6), arm=text, force_handover=dict(type='boolean'),
        keep_clear_axis=dict(_vector(3), description='Signed object-local long axis toward the working end.'),
        clearance_m=dict(positive, description='Length reserved at the working end in metres. Requires keep_clear_axis. '
                         'Omit both for ordinary placement.')), ['uid', 'target_pose'])
    modes['transfer']['dependentRequired'] = dict(clearance_m=['keep_clear_axis'])
    if calibrated:
        push = schema(dict(push_uid=text, uid=text, target_uid=text, target_xy_m=_vector(2),
                           turn_deg=number, target_yaw_deg=number, stroke_m=dict(positive, maximum=.12)))
        push['allOf'] = [either('uid', 'push_uid'), either('target_uid', 'target_xy_m'),
                         {'not': dict(required=['turn_deg', 'target_yaw_deg'])}]
        keep_clear = dict(type='array', minItems=1, maxItems=2,
                          items=schema(dict(arm=text, pose=_vector(6)), ('arm', 'pose')),
                          description='Optional 1-2 upcoming working-arm targets [{arm, pose}] to check '
                                      'alongside the observing arm at each vantage.')
        look_at = schema(dict(look_at_uid=text, look_at_xyz_m=_vector(3), distance_m=positive, arm=text,
                              keep_clear_targets=keep_clear))
        modes.update(push=push, look_at=dict(look_at, **either('look_at_uid', 'look_at_xyz_m')))
    arm_prop = dict(type='string', minLength=1,
                    description='Optional preferred arm name (e.g. "left" or "right") for pose/poses/waypoints/uid/look_at previews; all eligible arms are still evaluated and the requested arm is highlighted.')
    grasp = dict(uid=text, approach=_vector(3), **placement)
    kine = schema(dict(**modes, **grasp, arm=arm_prop, profile=dict(type='string', enum=list(MOTION_PROFILES)),
                       max_steps=dict(type='integer', minimum=1, maximum=24),
                       position_tolerance_m=positive, orientation_tolerance_rad=positive))
    if calibrated:
        from .press_aliases import expand_press_camera_names
        named = isinstance(calibrated, (list, tuple))
        cam_note = f" Calibrated views: {', '.join(expand_press_camera_names(calibrated))}." if named else ""
        overlay = dict(
            overlay_direction=dict(type='boolean', default=False, description=(
                'Attach head, active wrist and available observing wrist previews for a turn (green REQ, magenta OPP, '
                'cyan +axis) or TCP displacement of at least 3 mm (MOVE->). OUT is toward the camera, INTO away.')),
            overlay_cameras=dict(type='array', items=text,
                description='Defaults to calibrated head, active wrist and observing wrist views on this snapshot. '
                            'Applies to single kinematics.pose or kinematics.transform previews; skipped with a note on other modes '
                            f'or unavailable views.{cam_note}'))
    else:
        overlay = dict(
            overlay_direction=dict(type='boolean', default=False),
            overlay_cameras=dict(type='array', items=text))
    kine['properties'].update(overlay)
    kine['oneOf'] = []
    for key in modes:
        allowed = [*MOVE_OPTIONS, key, *overlay, *(['arm'] if key in ('pose', 'poses', 'waypoints', 'look_at') else ())]
        kine['oneOf'].append(dict(required=[key], propertyNames=dict(enum=allowed)))
    kine['oneOf'].append({'required': ['uid'], 'propertyNames': dict(enum=[*MOVE_OPTIONS, *grasp, *overlay, 'arm']),
                          'not': dict(required=['place_pose', 'receiver_uid']), 'dependentRequired': receiver})
    return kine

def _query_modes(spec, names, calibrated):
    params, help_text = spec.input_schema, []
    def add(key, fields, text):
        params["properties"][key] = fields
        allowed = ["snapshot_id", key]
        params["oneOf"].append(dict(required=allowed, propertyNames=dict(enum=allowed)))
        help_text.append(f"With snapshot_id and {key} only, {text}")
    if calibrated:
        from .press_aliases import expand_press_camera_names
        pair = dict(camera=dict(enum=expand_press_camera_names(calibrated)), fixed_rc=_vector(2, minimum=0), moving_rc=_vector(2, minimum=0))
        picks = dict(type='array', minItems=1, maxItems=3, items=schema(pair, pair))
        delta = schema(dict(observations=picks, plane_z_m=dict(type='number'), uid=dict(type='string', minLength=1),
                            plane=dict(enum=['center','top','support'])), ['observations'])
        delta['oneOf'] = [dict(properties=dict(observations=dict(minItems=2)), maxProperties=1),
                          dict(properties=dict(observations=dict(maxItems=1)), required=['plane_z_m'], maxProperties=2),
                          dict(properties=dict(observations=dict(maxItems=1)), required=['uid','plane'], maxProperties=3)]
        add('feature_delta', delta, 'measure fixed minus moving in world metres from native [row,col] pairs in 2-3 cameras. '
            'One camera requires a common plane_z_m or uid and plane. Worst-axis uncertainty assumes independent 1 px picks only. No contact inference.')
    if os.getenv("RD_TWIN_QUERY_CROPS") == "1" and names:
        from .twin_crops import CROP_PIXEL_LIMIT, crop_schema
        add("crops", crop_schema(names, calibrated), f"batch up to 4 crops ({CROP_PIXEL_LIMIT:,} pixels total). "
            "For fine contact, first enlarge the working wrist without marks. Show both edges, keep aspect ratio and add a separate gridded copy only for pixel picks. "
            "Use inclusive box_xyxy, optional size_wh, upright_to_head (rotates wrist crop 0/90/180/270 deg CW so canonical head-up is at top for reading orientation-sensitive or 180-deg-ambiguous markings; omit grid_px/isolate_uids/overlay_* when true), "
            "stats (compare_snapshot_id needs fixed camera), isolate_uids, grid_px, overlay_uids, "
            "overlay_xyz_m (up to 16 points, connect_xyz or close_xyz) and overlay_poses (TCP xyz radians, red +X approach, green +Y closing)."
            + (" Optional overlay_direction takes start_world and end_world, or point_world, axis_world, "
               "nonzero signed angle_rad and optional reference_point_world." if calibrated else ""))
    if os.getenv("RD_TWIN_QUERY_COORDS") == "1" and calibrated:
        from .twin_coordinates import coordinates_schema
        camera = 'head' if 'head' in calibrated else calibrated[0]
        add("coordinates", coordinates_schema(calibrated), "list outputs in coordinates.cameras. Batch up to 32 points in coordinates.points with camera inside each pixel point, e.g. "
            f'[{{"camera":"{camera}","pixel_xy":[u,v]}}, {{"world_xyz_m":[x,y,z]}}]. pixel_xy assumes table support. '
            "For other heights use pixel_rc [row,col] and plane_z_m or uid with plane (center, top or support). Check height_provenance. "
            "Pixel points can override snapshot_id. Optional coordinates.directed_axes takes 1-4 zero-based from_index/to_index "
            "pairs for two-point XY headings. Two axes also give the signed +Z directed_turn.")
    return replace(spec, description=" ".join([*help_text, spec.description]))

def _candidate_crops(twin,frame,registry,candidates,out,images):
    crops={}
    for candidate in candidates:
        uid=candidate if isinstance(candidate,str) else candidate['uid']
        obj=registry.get(uid,candidate if isinstance(candidate,dict) else {})
        if uid in crops or obj.get('merged_into') or 'xyz_m' not in obj:continue
        item=twin.mask_evidence.get(uid,{})
        masks=item.get('masks',{}) if item.get('sid')==frame['sid'] else {}
        views=obj.get('views',{}) if obj.get('measurement_snapshot',obj.get('source'))==frame['sid'] else {}
        choices=[]
        for name,cam in frame['public']['cameras'].items():
            if name not in frame['rgb'] or (name in masks and item.get('visible',{}).get(name,1)<=0):continue
            box=views.get(name,{}).get('box')
            mask=masks.get(name)
            measured=mask is not None or box is not None
            if not measured and 'size_m' in obj and name in obj.get('visible_cameras',[name]) and cam.get('intrinsic_K') is not None:
                mask=silhouette({'family':'box','quaternion_wxyz':[1,0,0,0],**obj},cam)
            if mask is not None and np.any(mask):
                y,x=np.nonzero(mask);box=[x.min(),y.min(),x.max(),y.max()]
            if box is not None:
                a,b,c,d=map(int,box)
                choices.append((measured,np.count_nonzero(mask) if mask is not None else (c-a+1)*(d-b+1),name,a,b,c,d))
        if not choices:continue
        _,_,name,a,b,c,d=max(choices)
        im=Image.open(BytesIO(frame['rgb'][name]))
        dx,dy=(c-a+4)//4,(d-b+4)//4
        box=[max(0,a-dx),max(0,b-dy),min(im.width-1,c+dx),min(im.height-1,d+dy)]
        crop=im.crop((*box[:2],box[2]+1,box[3]+1));crop.thumbnail((256,256))
        stream=BytesIO();crop.save(stream,format='PNG')
        label='candidate_crop_'+uid
        images.append(ImageAttachment(stream.getvalue(),name=label))
        crops[uid]=dict(uid=uid,image_camera=label,camera=name,box_xyxy=box,xyz_m=obj['xyz_m'])
        if len(crops)==4:break
    out.update(candidate_crops=list(crops.values()),image_cameras=[i.name for i in images])

class TwinSceneTools(SceneTools):
    def _specs(self):
        configured = {c.name:c for c in self.episode.description.environment.cameras}
        names = list((self.episode.latest_snapshot or {}).get("cameras") or configured)
        cameras=", ".join(names)
        coords=" Pixels default to [row,col]. Boxes use xyxy. World coordinates are slot-local metres."
        checks=" Labels are advisory. Proxy-box axes do not establish semantic orientation or completion. Check raw RGB. Check found, geometry.valid, geometry.reasons, quality and twin.lag. A coarse pose cannot certify contact."
        if features(getattr(self.episode, "twin", None)).geometry:
            checks += " Read geometry_evidence first for position provenance, surface and support. An assumed plane remains conditional."
        details={
            "capture_scene":f"Capture calibrated RGB without depth. Cameras: {cameras}. Returns RGB paths, state, snapshot_id and twin."+coords+checks,
            "view_env_state":f"Read recorded RGB and state by native control step. -1 requests latest; use record_index for a snapshot ordinal. Available views at declaration: {cameras}. Check image_cameras for the selected record."+coords+checks,
            "locate":f"Reuse a stationary tracked instance or reconstruct using this snapshot's image_cameras ({cameras} at declaration). Camera is optional for segment. An explicit camera starts there and falls back after a miss. Omitting camera also attempts calibrated views at the same snapshot to validate geometry; a single view remains provisional. Inspect cameras_used, visible_cameras, visible_count and the returned overlays. An unqualified point uses the first snapshot image grid. Segment accepts prompt, point [row,col], or box [u0,v0,u1,v1] with camera. Combine for zoom refinement. Zoom ticks show native coordinates. For a known unseen UID or label inspect inferred quality, basis, last_seen_snapshot, last_seen_cameras and steps_since_seen. Unknown targets return candidates and search_region. Triangulate requires observations in distinct views."+coords+checks
        }
        specs=[]
        calibrated=[n for n in names if configured[n].has_calibration]
        models=tool_specs(names,segmentation_enabled=True,calibrated_cameras=calibrated,depth_cameras=[])
        for t in models:
            if t.name not in self.names:continue
            fields=t.input_schema["properties"]
            if t.name == "view_env_state":
                t.input_schema["properties"]["record_index"] = {"type": "integer", "minimum": 0}
                t.input_schema["not"] = {"required": ["step", "record_index"]}
            if t.name=="locate":
                from .press_aliases import expand_press_camera_names
                has_arms = bool(getattr(self.episode.description.environment, "arms", None))
                loc_names = expand_press_camera_names(names) if has_arms else list(names)
                loc_cal = expand_press_camera_names(calibrated) if has_arms else list(calibrated)
                t.input_schema["required"]=["method","snapshot_id"]
                fields["camera"]=dict(fields["camera"],enum=loc_names,description="Optional first view; omit to choose by visibility. Fall back on a miss.")
                fields["prompt"].update(minLength=1,pattern=r"\S")
                fields["box"] = BOX
                fields["expected_uid"] = dict(
                    type="string",
                    minLength=1,
                    pattern=r"\S",
                    description="Optional tracked UID expected to be confirmed by this segment call (for example a held object's held_uid after a rejected held transform); reports held_identity_check without forcibly merging distinct UIDs.",
                )
                branches = [dict(dependentRequired=dict(box=["camera"]), properties=dict(method=dict(const="segment"), observations=False),
                                 anyOf=[dict(required=[key]) for key in ("prompt", "point", "box")])]
                t.input_schema["oneOf"] = branches
                if "observations" in fields:
                    branches.append(dict(required=["observations"], properties=dict(method=dict(const="triangulate"),
                                                                                   camera=False, prompt=False, point=False, box=False, expected_uid=False)))
                    obs = fields["observations"]["items"]["properties"]
                    obs["camera"]["enum"] = loc_cal
                    obs["pixel"] = dict(obs["pixel"], items=dict(type="number", minimum=0))
                    if _cross_triangulate_enabled():
                        fields["observations"]["maxItems"] = 4
                        obs["snapshot_id"] = dict(type="string", minLength=1, description="Defaults to the top-level snapshot_id.")
                        details["locate"] += " For triangulate, each observation may include an optional snapshot_id to triangulate the same stationary physical point across multiple captured snapshots (e.g., moving wrist views)."
            specs.append(replace(t,description=details[t.name]))
        text = dict(type="string", minLength=1)
        kine = _kinematics_schema(calibrated)
        flag = dict(type="boolean", default=False)
        objects = dict(uid=text, label=text, term=text, include_vertices=flag, include_asset=flag,
                       asset_history_limit=dict(type="integer", minimum=0, maximum=20))
        if calibrated:
            objects.update(footprint_plane=dict(enum=["auto", "support", "center", "top"]),
                           compare_uid=text, compare_snapshot_id=text)
        from .press_aliases import expand_press_camera_names
        surface = dict(camera=dict(type="string", enum=expand_press_camera_names(names)), point=_vector(2, minimum=0), box=_vector(4, minimum=0))
        params = schema(dict(objects, **surface, kinematics=kine, snapshot_id=text, plane_z_m=dict(type="number")))
        def mode(keys, *required):
            return dict(propertyNames=dict(enum=["snapshot_id", *keys]), required=list(required))
        params["oneOf"] = [mode([*objects, "plane_z_m"]), mode(["kinematics"], "kinematics"),
            dict(mode([*surface, "plane_z_m"], "snapshot_id", "camera"), oneOf=[dict(required=[k]) for k in surface if k != "camera"])]
        params["dependentSchemas"] = dict(compare_uid=dict(required=["uid"]),
            compare_snapshot_id=dict(required=["uid", "compare_uid"]),
            footprint_plane={"not": dict(required=["plane_z_m"]), "anyOf": [dict(required=[k]) for k in ("uid", "label", "term")]},
            plane_z_m=dict(anyOf=[dict(required=[k]) for k in (("camera", "uid", "label", "term") if calibrated else ("camera",))]),
            asset_history_limit=dict(required=["include_asset", "uid"], properties=dict(include_asset=dict(const=True))))
        params["if"] = dict(required=["include_asset"], properties=dict(include_asset=dict(const=True)))
        params["then"] = dict(required=["uid"], properties=dict(label=False, term=False))
        help_text = ("Query uid, label or term at latest or named snapshot. Use include_vertices for local vertices or uid + include_asset "
            "for revisions and evidence (asset_history_limit 0-20). Surface queries take snapshot_id, camera, point [row,col] or box xyxy "
            "(center) and optional plane_z_m. Zero-step kinematics previews from current state take pose, poses (1-4 independent "
            "[x,y,z,rx,ry,rz]), waypoints or uid with optional OBJECT-frame place_pose ([x,y,z,0,0,yaw] for flat/upright, NOT TCP ry=1.5708) or receiver_uid with place_mode. kinematics.approach (local +X in world, default down) is for UID grasp mode only. "
            "Use kinematics.transfer for direct-first pickup or handover from final OBJECT-frame target_pose. To reserve the working end, "
            "supply clearance_m with keep_clear_axis. Omit both for ordinary placement. "
            "Use kinematics.transform for nested approach/jaw_axis to TCP, confirmed held_uid transport, or UID-free arm-rigid feature/pivot turns. "
            "With current snapshot_id and held_uid (or arm), align feature_world to target_world (metres), optionally taking signed axis_world to target_axis_world. "
            "Alternatively with held_uid (or arm), pivot about point_world and axis_world by signed angle_rad. Preview only the next bounded turn. Reach reports [reachable,min_joint_margin_rad] "
            "per arm with +X down, +Y along world Y. " + coords + checks)
        if calibrated:
            help_text = ("For turns or fine translations with kinematics.transform or kinematics.pose, optionally set "
                         "overlay_direction=true inside kinematics for head and available wrist arrows (optional overlay_cameras). "
                         "Prefer native transform and compare_uid before shell math. Query uid + compare_uid for footprints, delta_xy_m "
                         "(source minus target), best_align_rotation_deg (+Z, check rotation_ambiguous) and current_planar_iou. "
                         "Add compare_snapshot_id for a 360° reference footprint from another exposure. "
                         "Check heading_180_resolved and iou_180_margin before using directed yaw. "
                         "Use optional look_at.keep_clear_targets to check observing poses against 1-2 working-arm targets. "
                         "For kinematics.push, descend vertically from approach_pose to stage_pose. After unexpected contact, verify object movement on a fresh snapshot. " + help_text)
        specs.append(_query_modes(ToolSpec("twin_query", help_text, params, True), names, calibrated))
        revision = dict(type="integer", minimum=1)
        common = dict(uid=text, snapshot_id=text, reason=dict(text, maxLength=512, pattern=r"\S"))
        restore = dict(common, revision=revision, expected_asset_revision=revision)
        specs.append(ToolSpec("twin_restore_asset", "Restore an object revision without motion. Query the current revision and latest snapshot first. "
            "Creates a new revision, preserves pose and gripper binding and marks pose unverified. Re-observe before contact.", schema(restore, restore)))
        identity = dict(common, action=dict(enum=["merge", "unmerge"]), expected_scene_version=revision)
        resolve = schema(dict(identity, target_uid=text), identity)
        resolve.update({"if":dict(properties=dict(action=dict(const="merge"))), "then":dict(required=["target_uid"]),
                        "else":dict(properties=dict(target_uid=False))})
        specs.append(ToolSpec("twin_resolve_identity", "Merge duplicate identities with two agreeing calibrated views, appearance, pose and binding. "
            "Both histories remain readable. Unmerge restores an unverified source. Pass latest scene version and snapshot.", resolve))
        env_arms = [a.name if hasattr(a, "name") else str(a)
                    for a in (getattr(self.episode.description.environment, "arms", None) or ())]
        if not env_arms:
            state_arms = (((self.episode.latest_snapshot or {}).get("state") or {}).get("arms")
                          or getattr(getattr(self.episode, "state", None), "arms", None) or {})
            env_arms = list(state_arms)
        arm_field = dict(type="string", enum=env_arms) if env_arms else dict(type="string", minLength=1)
        wrist_orient = schema(dict(
            arm=dict(arm_field, description="Arm to inspect ('left' or 'right'); omit to inspect all wrist-equipped arms."),
            pose=dict(_vector(6), description="Optional candidate TCP pose [x,y,z,roll,pitch,yaw] in metres and XYZ radians to evaluate before moving (requires arm; forbids box_xyxy / return_upright_image)."),
            snapshot_id=dict(text, description="Optional snapshot_id (defaults to latest snapshot / current state)."),
            box_xyxy=dict(type="array", items=dict(type="integer", minimum=0), minItems=4, maxItems=4,
                          description="Optional inclusive native [x0,y0,x1,y1] crop box on <arm>_wrist to rotate upright to match canonical head orientation (requires arm)."),
            return_upright_image=dict(type="boolean", default=False,
                                      description="When true (or when box_xyxy is supplied), attach the <arm>_wrist RGB crop/frame rotated upright (0/90/180/270 deg CW) so top/bottom/left/right match canonical head camera (requires arm)."),
        ))
        wrist_orient["dependentRequired"] = dict(pose=["arm"], box_xyxy=["arm"])
        wrist_orient["if"] = dict(properties=dict(return_upright_image=dict(const=True)), required=["return_upright_image"])
        wrist_orient["then"] = dict(required=["arm"])
        wrist_orient["not"] = dict(anyOf=[
            dict(required=["pose", "box_xyxy"]),
            dict(required=["pose", "return_upright_image"], properties=dict(return_upright_image=dict(const=True))),
        ])
        specs.append(ToolSpec(
            "wrist_view_orientation",
            "Zero-step calculator for wrist-camera rotation/inversion relative to canonical head camera upright orientation, derived from end-effector orientation (control_pose or candidate pose) and calibrated optical pose. "
            "Reports per-arm arms[arm] fields head_up_in_wrist_deg, quadrant ('upright', 'inverted_180', 'rotated_90_cw', 'rotated_90_ccw'), is_inverted_180, upright_rotate_cw_deg (0/90/180/270), and glyph_warning when rotated for orientation-sensitive markings. "
            "Pass arm + box_xyxy (or return_upright_image=true) with snapshot_id to attach the wrist RGB image rotated upright to match head.",
            wrist_orient,
            True,
        ))
        if calibrated:
            wa_schema = schema(dict(
                arm=dict(arm_field, description="Arm whose calibrated wrist camera (<arm>_wrist) to measure."),
                uid=dict(text, description="Optional Twin UID to align against."),
                point_xyz=dict(_vector(3), description="Optional world [x,y,z] reference point to project into <arm>_wrist and refine visually."),
                label=dict(text, description="Optional open-vocabulary target description to segment in <arm>_wrist."),
                mode=dict(type="string", enum=["over_point", "grasp_point"], default="over_point",
                          description="'over_point' centers TCP over fitted target (+above_m); 'grasp_point' targets rim/edge nearest reference or narrow PCA grasp axis."),
                above_m=dict(type="number", minimum=-0.05, maximum=0.25, default=0.0,
                             description="Vertical offset in metres above fitted plane for mode='over_point' (default 0.0)."),
                z_m=dict(type="number", description="Optional explicit horizontal plane Z in metres; omit to use UID/point Z or two-view parallax height."),
                snapshot_id=dict(text, description="Optional snapshot_id (defaults to latest snapshot)."),
            ), ("arm",))
            wa_schema["anyOf"] = [dict(required=[k]) for k in ("uid", "point_xyz", "label")]
            specs.append(ToolSpec(
                "wrist_align",
                "Zero-step closed-loop final-centimeter wrist RGB alignment calculator. Projects the non-robot, non-border outline of the target in <arm>_wrist onto a horizontal plane, "
                "fits a robust circle/PCA footprint (with optional two-view parallax height), suppresses forward advance while lateral error > 5 mm, and returns bounded lateral-first next_pose "
                "plus whole-path preview feasibility and an annotated wrist alignment overlay image.",
                wa_schema,
                True,
            ))
        if names:
            specs.append(visual_audit_spec(names))
        return specs

    @property
    def prompt_contributions(self):
        specs = self._specs()
        methods = next((spec.input_schema["properties"]["method"]["enum"]
                        for spec in specs if spec.name == "locate"), [])
        method_description = ", ".join(methods)
        if "pixels" in methods and "triangulate" not in methods:
            method_description = "segment and pixels" if "segment" in methods else "pixels only; segmentation is unavailable"
        # Preserve static_system_sha256 by keeping the base label list fixed; extra tool semantics live in their ToolSpecs.
        label_names = [spec.name for spec in specs if spec.name not in {"wrist_view_orientation", "wrist_align", "visual_audit"}]
        return (PromptContribution(system=(
            "Scene operation labels (not fixed callable names): " + ", ".join(label_names) + ". "
            + (f"Available locate methods: {method_description}. " if methods else "Feature localization is unavailable. ")
            + "See the tool schema for arguments and result fields. "
            "Snapshots are immutable historical measurements, not promises that objects remain in those locations."
        ), source="tools/scene"),)

    def _invoke(self, handler, **args):
        kin = args.get('kinematics')
        compare_sid = args.get('compare_snapshot_id')
        look_at_arm = isinstance(kin.get('look_at'), dict) and 'arm' in kin['look_at'] if isinstance(kin, dict) else False
        if handler == self.twin_query and (compare_sid is not None or (kin and (kin.get('overlay_direction') or 'overlay_cameras' in kin or 'arm' in kin or look_at_arm))):
            # bind_tools has checked the schema. Reject bad exposures before
            # Episode.invoke can sync Twin or count a same-state rejection.
            try:
                preview = self._preview_inputs(args.get('snapshot_id'), kin) if kin else None
                reference = self.episode.env.snapshot(compare_sid) if compare_sid is not None else None
            except (RequestRejected, EnvironmentRequestError) as exc:
                return ToolOutput(success=False, error=str(exc), extra=dict(no_execution=True))

            def twin_query(**kwargs):
                return self.twin_query(_preview=preview, _compare_manifest=reference, **kwargs)

            handler = twin_query
        return self.episode.invoke(handler, **args) if self.episode.invoke else handler(**args)

    def get_tools(self):
        specs = self._specs()
        tools = bind_tools(specs, provider_id=self.provider_id, handlers={t.name:getattr(self,t.name) for t in specs}, invoke=self._invoke)
        locate_spec = next((t.spec for t in tools if t.name == "locate"), {})
        camera_enum = locate_spec.get("input_schema", {}).get("properties", {}).get("camera", {}).get("enum", [])
        default_camera = camera_enum[0] if camera_enum else "camera"
        last_step, streak = None, 0
        streak_lock = threading.Lock()
        def wrap(name, handler):
            def checked(**args):
                nonlocal last_step, streak
                kin = args.get("kinematics")
                if name == "twin_query" and isinstance(kin, dict):
                    ms = kin.get("max_steps")
                    if isinstance(ms, (int, float)) and not isinstance(ms, bool) and float(ms).is_integer():
                        args["kinematics"] = dict(kin, max_steps=min(int(ms), 24))
                if name == "locate" and args.get("method") == "triangulate" and args.get("snapshot_id") is None:
                    inferred = _infer_triangulate_snapshot_id(args.get("observations"))
                    if inferred is not None:
                        inferred_sid, obs_sids = inferred
                        new_args = {**args, "snapshot_id": inferred_sid}
                        if not _cross_triangulate_enabled() and len(set(obs_sids)) == 1:
                            new_args["observations"] = [
                                {k: v for k, v in o.items() if k != "snapshot_id"}
                                for o in args["observations"]
                            ]
                        args = new_args
                result = handler(**args)
                if name == "locate" and not result.success and "validation" in result.extra:
                    if args.get("method") == "triangulate":
                        disallowed = [k for k in ("camera", "prompt", "point", "box", "expected_uid") if k in args]
                        missing_sid = not args.get("snapshot_id")
                        if missing_sid and disallowed:
                            result.error = (
                                f'snapshot_id is required at top level and method="triangulate" does not accept {", ".join(disallowed)}. '
                                'Supply only method="triangulate", top-level snapshot_id, and observations [{camera, pixel:[row,col]}, ...].'
                            )
                        elif missing_sid:
                            result.error = 'snapshot_id is required at top level for method="triangulate". Supply top-level snapshot_id and observations [{camera, pixel:[row,col]}, ...].'
                        elif disallowed:
                            result.error = (
                                f'method="triangulate" does not accept {", ".join(disallowed)}. '
                                'Supply only method="triangulate", top-level snapshot_id, and observations [{camera, pixel:[row,col]}, ...].'
                            )
                        else:
                            result.error += '. Supply top-level snapshot_id and observations [{camera, pixel:[row,col]}, ...].'
                    else:
                        result.error += f'. Use method="segment", snapshot_id=<id>, camera="{default_camera}", point=[10,10].'
                step = getattr(getattr(self.episode, "state", None), "native_steps", None)
                if step is not None and os.getenv("RD_LIVELOCK_GUARD", "0").strip().casefold() in ("1", "true", "on"):
                    with streak_lock:
                        last_step, streak = step, streak + 1 if last_step == step else 1
                        cur_streak = streak
                    if cur_streak >= 14 and (cur_streak - 14) % 6 == 0 and isinstance(result.extra, dict):
                        result.extra["progress_note"] = (f"No physical arm motion has occurred across the last {cur_streak} consecutive "
                            "observation/query calls. Avoid further repetitive previews or script loops; execute a bounded physical action, "
                            "switch arms, or verify completion.")
                return result
            return checked
        for tool in tools:
            if tool.name in ("locate", "twin_query", "capture_scene", "view_env_state", "wrist_view_orientation"):
                tool.handler = wrap(tool.name, tool.handler)
        return tools

    def _observation(self,m,cameras,record=None):
        ep=self.episode
        latest = getattr(ep, 'latest_snapshot', None) or {}
        past = (record is not None and latest.get('snapshot_id') not in (None, m['snapshot_id'])
                and latest.get('state_version', -1) >= m['state_version'])
        wait = None if past else ep.twin.observe_snapshot(m)
        if record is None and m['state_version'] == getattr(getattr(ep, 'state', None), 'state_version', None):
            ep.latest_snapshot = m
            ep._finish_review = None
        images=snapshot_images(ep.env,m,cameras,mirror=ep.artifact_mirror)
        names=[im.name for im in images]
        available=[name for name,frame in (m.get('cameras') or {}).items()
                   if isinstance(frame,dict) and frame.get('rgb') is not None]
        unattached=[name for name in available if name not in names]
        extra=dict(snapshot_id=m['snapshot_id'],state_version=m['state_version'],state=state_for_model(m['state']),
                   image_cameras=names,**self.robot_reference())
        extra.update(snapshot_metadata(m,names,mirror=ep.artifact_mirror))
        if available:
            extra['available_cameras']=available
        if unattached and names:
            extra['unattached_cameras_note']=(
                f"Also saved in this snapshot_id (no capture_scene needed): {unattached}; "
                "query or inspect these saved cameras directly by referencing this snapshot_id."
            )
        if record is None:extra['cameras']=list(m['cameras'])
        else:extra.update(record_index=m.get('record_index',record),step=m['state']['native_steps'])
        if wait:extra['twin_sync']=wait
        return ToolOutput(extra=extra,images=images)

    def capture_scene(self,cameras=None):
        return self._observation(self.episode.env.capture(CaptureRequest(cameras=cameras)), cameras)

    def view_env_state(self, step=-1, cameras=None, record_index=None):
        env = self.episode.env
        index = -1 if record_index is None else record_index
        manifest = env.record_at_step(step) if record_index is None and step != -1 else env.record(index)
        return self._observation(manifest, cameras, manifest["record_index"])

    def _preview_inputs(self, snapshot_id, kinematics):
        from jsonschema import Draft202012Validator
        m = self.episode.env.snapshot(snapshot_id) if snapshot_id else self.episode.latest_snapshot
        if not m:
            raise RequestRejected("Supply snapshot_id from capture_scene.")
        calibrated = m.get('calibrated', False) or any(
            frame.get('intrinsic_K') is not None and frame.get('T_world_from_optical') is not None
            for frame in (m.get('cameras') or {}).values())
        if not Draft202012Validator(_kinematics_schema(calibrated)).is_valid(kinematics):
            raise RequestRejected("Choose one kinematics mode and one compatible target.")
        req_arm = kinematics.get('arm')
        look_at_arm = kinematics['look_at'].get('arm') if isinstance(kinematics.get('look_at'), dict) else None
        if req_arm is not None and look_at_arm is not None and req_arm != look_at_arm:
            raise RequestRejected("Top-level kinematics.arm and kinematics.look_at.arm disagree.")
        check_arm = req_arm if req_arm is not None else look_at_arm
        if check_arm is not None:
            ep_arms = getattr(getattr(self.episode, 'state', None), 'arms', None)
            if ep_arms and check_arm not in ep_arms:
                raise RequestRejected(f"Unknown arm {check_arm!r}; available arms: {list(ep_arms)}.")
        transform = kinematics.get('transform', {})
        if not snapshot_id and {'feature_world', 'pivot'} & transform.keys():
            raise RequestRejected('Name the current snapshot_id for a measured feature or pivot.')
        preloaded = None
        overlay_note = None
        overlay_req = bool(kinematics.get('overlay_direction')) or ('overlay_cameras' in kinematics)
        if overlay_req:
            modes = kinematics.keys() & {'pose', 'transform', 'poses', 'waypoints', 'uid', 'transfer', 'push', 'look_at'}
            if kinematics.get('overlay_direction') is False:
                overlay_note = {
                    "rendered": False,
                    "skipped_reason": "overlay_disabled",
                    "note": "overlay_direction is false; returned kinematics preview without overlay images.",
                }
            elif modes not in ({'pose'}, {'transform'}):
                overlay_note = {
                    "rendered": False,
                    "skipped_reason": "unsupported_mode",
                    "note": "Direction overlay is only supported for a single kinematics.pose or kinematics.transform preview; returned kinematics preview without overlay images.",
                }
            elif not calibrated or snapshot_id not in (None, 'latest', m['snapshot_id']):
                overlay_note = {
                    "rendered": False,
                    "skipped_reason": "overlay_unavailable",
                    "note": "Direction overlays require a calibrated camera on the preview snapshot; returned kinematics preview without overlay images.",
                }
            else:
                from .direction_overlay import _validate_overlay_cameras
                try:
                    preloaded = _validate_overlay_cameras(self.episode, m, kinematics.get('overlay_cameras'),
                                                          arm=req_arm or transform.get('arm'))
                except RequestRejected as exc:
                    overlay_note = {
                        "rendered": False,
                        "skipped_reason": "overlay_unavailable",
                        "note": f"{exc} Returned kinematics preview without overlay images.",
                    }
                else:
                    if not preloaded:
                        overlay_note = {
                            "rendered": False,
                            "skipped_reason": "overlay_unavailable",
                            "note": "Direction overlays require a calibrated camera in this snapshot; returned kinematics preview without overlay images.",
                        }
        return m, preloaded, overlay_note

    def twin_query(self, uid=None, label=None, term=None, snapshot_id=None, include_vertices=False, camera=None,
                   point=None, box=None, plane_z_m=None, kinematics=None, include_asset=False, asset_history_limit=5,
                   crops=None, coordinates=None, feature_delta=None, footprint_plane=None, compare_uid=None,
                   compare_snapshot_id=None, *, _preview=None, _compare_manifest=None):
        if footprint_plane is not None and plane_z_m is not None:
            raise RequestRejected("Choose either footprint_plane or plane_z_m.")
        if (compare_uid is not None or compare_snapshot_id is not None) and any(
                mode is not None for mode in (coordinates, crops, feature_delta, kinematics, camera, point, box)):
            raise RequestRejected("compare_uid and compare_snapshot_id only apply to object footprint queries.")
        if compare_uid is not None and not uid:
            raise RequestRejected("compare_uid requires uid.")
        if compare_snapshot_id is not None:
            if not compare_uid or not uid:
                raise RequestRejected("compare_snapshot_id requires uid and compare_uid.")
            if _compare_manifest is None:
                _compare_manifest = self.episode.env.snapshot(compare_snapshot_id)
        if feature_delta is not None:
            from .twin_coordinates import measure_pair
            return measure_pair(self.episode, snapshot_id, feature_delta)
        if crops is not None:
            from .twin_crops import rgb_crops
            return rgb_crops(self.episode, snapshot_id, crops)
        if coordinates is not None:
            from .twin_coordinates import convert_coordinates
            return convert_coordinates(self.episode, snapshot_id, coordinates)
        if kinematics is not None:
            from twin_rua.services.twin.reach import prepare_preview, query, preview_guard
            m, preloaded, overlay_note = _preview or self._preview_inputs(snapshot_id, kinematics)
            clean_kin = kinematics
            if 'overlay_direction' in kinematics or 'overlay_cameras' in kinematics:
                clean_kin = {k: v for k, v in kinematics.items() if k not in ('overlay_direction', 'overlay_cameras')}
            manifest_sv = m.get('state_version')
            manifest_sid = m.get('snapshot_id')
            for attempt in range(2):
                prepare_preview(self.episode, m, clean_kin)
                check = preview_guard(self.episode, clean_kin)
                try:
                    result = query(self.episode, m, clean_kin)
                    version = getattr(self.episode.twin, 'version', None)
                    geometry = (dict(valid=False, contact_ready=False, reasons=['advisory_transfer']) if result.get('advisory_only')
                                else dict(valid=True, reasons=['native_path_preview']))
                    extra = dict(snapshot_id=m['snapshot_id'], version=version, objects=[], found=True,
                                 geometry=geometry, kinematics=result)
                    from .direction_overlay import (
                        _validate_overlay_cameras,
                        auto_overlay_plan,
                        render_kinematics_direction_overlay,
                        transit_obstacle_warning,
                    )
                    transit_warn = transit_obstacle_warning(self.episode, m, clean_kin, result)
                    if transit_warn is not None:
                        extra['transit_obstacle_warning'] = transit_warn
                    images = []
                    if preloaded is not None:
                        extra['direction_overlay'], images = render_kinematics_direction_overlay(
                            self.episode, m, clean_kin, result, overlay_cameras=kinematics.get('overlay_cameras'),
                            preloaded=preloaded)
                        if images:
                            extra['image_cameras'] = [image.name for image in images]
                    elif overlay_note is not None:
                        extra['direction_overlay'] = overlay_note
                    elif ('overlay_direction' not in kinematics and 'overlay_cameras' not in kinematics
                          and snapshot_id in (None, 'latest', m['snapshot_id'])):
                        auto_reason, auto_cams, auto_arm = auto_overlay_plan(
                            self.episode, m, clean_kin, result, transit_warning=transit_warn)
                        if auto_reason and auto_cams:
                            try:
                                auto_pre = _validate_overlay_cameras(self.episode, m, auto_cams, arm=auto_arm)
                            except RequestRejected:
                                auto_pre = None
                            if auto_pre:
                                ov_meta, ov_images = render_kinematics_direction_overlay(
                                    self.episode, m, clean_kin, result, overlay_cameras=auto_cams,
                                    preloaded=auto_pre)
                                if ov_images:
                                    ov_meta['auto_attached'] = True
                                    ov_meta['auto_reason'] = auto_reason
                                    extra['direction_overlay'] = ov_meta
                                    images = ov_images
                                    extra['image_cameras'] = [image.name for image in images]
                    check()
                    return ToolOutput(extra=round_physical(extra), images=images)
                except RequestRejected as exc:
                    latest = getattr(self.episode, 'latest_snapshot', None) or {}
                    twin_obj = getattr(self.episode, 'twin', None)
                    same_state = manifest_sv is not None and getattr(self.episode.state, 'state_version', None) == manifest_sv
                    same_snapshot = (
                        latest.get('snapshot_id', manifest_sid) == manifest_sid
                        and getattr(twin_obj, 'snapshot_id', manifest_sid) == manifest_sid
                    )
                    if attempt == 0 and 'State changed during preview.' in str(exc) and same_state and same_snapshot:
                        continue
                    raise
        if camera is not None:
            from .press_aliases import resolve_press_camera
            from twin_rua.services.twin.surface import surface
            from twin_rua.services.twin.store import public_frame
            res_cam = resolve_press_camera(self.episode, snapshot_id, camera)
            snapshot_id, camera = res_cam["snapshot_id"], res_cam["camera"]
            twin=self.episode.twin
            manifest=self.episode.env.snapshot(snapshot_id)
            resolved_sid = manifest['snapshot_id']
            frame=public_frame(manifest,twin.instruction)
            if camera not in frame['cameras']:
                raise RequestRejected(f"Choose a camera from {list(frame['cameras'])} for this snapshot.")
            cam=frame['cameras'][camera]
            h,w=cam['image_size']
            if box is not None:
                x,y,u,v=box
                if not (0<=x<=u<w and 0<=y<=v<h):
                    raise RequestRejected(f"Use ordered xyxy coordinates within {w} by {h}, for example [0,0,2,2].")
                point=[(y+v)/2,(x+u)/2]
            if point is None or not (0<=point[0]<h and 0<=point[1]<w):
                raise RequestRejected("Supply one in-frame point [row,col], for example [1,1].")
            try:
                rows,sid,version,_=twin.rows_at(resolved_sid)
            except RequestRejected:
                rows,sid,version={},resolved_sid,None
            hit=surface(cam,point,camera,rows if sid==resolved_sid else {},frame['arms'],twin.robot)
            if hit['found'] and hasattr(twin, 'focus') and sid == twin.snapshot_id:
                twin.focus([hit['uid']])
            if plane_z_m is not None:
                ray=np.asarray(hit['ray_world'])
                origin=np.asarray(hit['ray_origin_m'])
                distance=(plane_z_m-origin[2])/ray[2] if abs(ray[2])>1e-10 else -1
                hit['plane_estimate']=dict(valid=bool(distance>0),quality='conditional',assumed_z_m=plane_z_m)
                if distance>0:
                    hit['plane_estimate'].update(xyz_m=(origin+distance*ray).tolist(),normal_world=[0,0,1])
            live_now = getattr(getattr(self.episode, 'state', None), 'native_steps', None)
            evidence_now = twin.native_step if live_now is None else live_now
            return ToolOutput(extra=round_physical(dict(snapshot_id=resolved_sid,version=version,
                              objects=[compact(rows[hit['uid']], manifest['state'].get('native_steps'),
                                               evidence_at=(resolved_sid, evidence_now) if features(twin).geometry else None,
                                               stale=features(twin).stale_pose)]
                              if hit['found'] else [],
                              found=hit['found'],geometry=hit['geometry'],surface=hit)))
        live_now = getattr(getattr(self.episode, 'state', None), 'native_steps', None)
        result=self.episode.twin.lookup(uid,label,term,snapshot_id,include_vertices,include_asset,asset_history_limit,live_now)
        if (uid or label or term) and result.get('objects') and result.get('snapshot_id'):
            from .twin_coordinates import footprints
            compare_sid = _compare_manifest['snapshot_id'] if _compare_manifest is not None else None
            footprints(self.episode, result, footprint_plane or "auto", plane_z_m, compare_uid,
                       compare_snapshot_id=compare_sid, compare_manifest=_compare_manifest)
            if (compare_uid and compare_sid in (None, result['snapshot_id'])
                    and hasattr(self.episode.twin, 'focus') and result['snapshot_id'] == self.episode.twin.snapshot_id):
                self.episode.twin.focus([compare_uid])
        return ToolOutput(extra=result)

    def twin_restore_asset(self,uid,revision,expected_asset_revision,snapshot_id,reason):
        live_now = getattr(getattr(self.episode, 'state', None), 'native_steps', None)
        return ToolOutput(extra=self.episode.twin.restore_asset(uid, revision, snapshot_id, expected_asset_revision, reason, now=live_now))

    def twin_resolve_identity(self,uid,action,snapshot_id,expected_scene_version,reason,target_uid=None):
        live_now = getattr(getattr(self.episode, 'state', None), 'native_steps', None)
        return ToolOutput(extra=self.episode.twin.resolve_identity(uid,action,snapshot_id,expected_scene_version,reason,target_uid,now=live_now))

    def wrist_view_orientation(self, arm=None, pose=None, snapshot_id=None, box_xyxy=None, return_upright_image=False):
        from .wrist_orientation import evaluate_wrist_orientation_tool
        payload, images = evaluate_wrist_orientation_tool(
            self.episode, arm=arm, pose=pose, snapshot_id=snapshot_id,
            box_xyxy=box_xyxy, return_upright_image=return_upright_image,
        )
        return ToolOutput(extra=round_physical(payload), images=images)

    def wrist_align(self, arm, uid=None, point_xyz=None, label=None, mode="over_point",
                    above_m=0.0, z_m=None, snapshot_id=None):
        import math
        from twin_rua.services.twin.projection import projected
        from twin_rua.services.twin.reconstruct import segment_detail
        from twin_rua.services.twin.store import public_frame
        from twin_rua.services.twin.wrist_align import (
            measure_wrist_alignment,
            render_alignment_overlay,
            validate_camera_calibration,
        )

        ep = self.episode
        twin = getattr(ep, "twin", None)
        cam_name = f"{arm}_wrist"
        snap_id = snapshot_id or (getattr(ep, "latest_snapshot", None) or {}).get("snapshot_id")
        if not snap_id:
            raise RequestRejected("No captured snapshot available for wrist_align.")
        manifest = ep.env.snapshot(snap_id)
        resolved_sid = manifest.get("snapshot_id", snap_id)
        rgb_map = {}
        for im in snapshot_images(ep.env, manifest, [cam_name], mirror=ep.artifact_mirror):
            rgb_map[im.name] = im.data
        meta = snapshot_metadata(manifest, list(rgb_map), mirror=ep.artifact_mirror)
        cal_map = meta.get("camera_calibration") or {}
        if cam_name not in rgb_map or cam_name not in cal_map:
            raise RequestRejected(f"Calibrated camera {cam_name!r} is unavailable in snapshot {resolved_sid!r}.")
        cam_cal = dict(cal_map[cam_name])
        if validate_camera_calibration(cam_cal) is None:
            return ToolOutput(extra=round_physical({
                "ok": False, "arm": arm, "camera": cam_name, "snapshot_id": resolved_sid,
                "error": "invalid_camera_calibration",
                "message": f"Camera {cam_name!r} has missing or non-finite metric calibration in snapshot {resolved_sid!r}.",
            }))

        # Require snapshot-local proprioception (never substitute live ep.state for missing snapshot pose/step).
        snap_state = manifest.get("state") if isinstance(manifest.get("state"), dict) else {}
        arms_state = snap_state.get("arms") if isinstance(snap_state.get("arms"), dict) else {}
        arm_s = arms_state.get(arm)
        if not (isinstance(arm_s, dict) and isinstance(arm_s.get("control_pose"), dict)):
            raise RequestRejected(f"Arm {arm!r} pose is unavailable in snapshot {resolved_sid!r}.")
        tcp_pos = arm_s["control_pose"]["position"]
        tcp_quat = arm_s["control_pose"]["quaternion"]

        # Require affirmative freshness evidence (both snapshot and live state_version present and equal).
        snap_sv = manifest.get("state_version")
        if snap_sv is None:
            snap_sv = snap_state.get("state_version")
        live_sv = getattr(getattr(ep, "state", None), "state_version", None)
        snapshot_fresh = bool(
            snap_sv is not None and live_sv is not None
            and not isinstance(snap_sv, bool) and not isinstance(live_sv, bool)
            and snap_sv == live_sv
        )
        snapshot_stale = not snapshot_fresh
        raw_step = snap_state.get("native_steps")
        snap_step = int(raw_step) if isinstance(raw_step, (int, np.integer)) and not isinstance(raw_step, bool) else None

        ref_xyz = list(point_xyz) if point_xyz is not None else None
        prompt_text = label
        row = None
        row_depth_trusted = False
        expected_radius_m = None
        held_rows = []
        resolved_uid = uid
        mask = None
        seg_score = None
        table_z = None
        if twin is not None:
            rows_at = getattr(twin, "rows_at", None)
            if rows_at is not None:
                try:
                    exposure_rows, exposure_sid, _, _ = rows_at(resolved_sid)
                except RequestRejected:
                    exposure_rows, exposure_sid = {}, None
            with getattr(twin, "cv", threading.Lock()):
                table_z = getattr(twin, "table_support_z_m", None)
                if rows_at is None:
                    exposure_rows = getattr(twin, "rows", {})
                    exposure_sid = getattr(twin, "snapshot_id", None)
                target_uids = set()
                if uid is not None:
                    # Resolve aliases in the same exposure used to project held objects.
                    target_rows = exposure_rows if exposure_sid == resolved_sid else twin.rows
                    cur_uid = uid
                    while cur_uid not in target_uids:
                        target_uids.add(cur_uid)
                        cand_row = target_rows.get(cur_uid)
                        if not isinstance(cand_row, dict):
                            break
                        merged = cand_row.get("merged_into")
                        if isinstance(merged, str) and merged and merged in target_rows:
                            cur_uid = merged
                            continue
                        row = dict(cand_row)
                        resolved_uid = cur_uid
                        break
                    if not row:
                        raise RequestRejected(f"Unknown Twin UID {uid!r}.")
                    xyz_r = row.get("xyz_m")
                    xyz_valid = (
                        isinstance(xyz_r, (list, tuple)) and len(xyz_r) == 3
                        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in xyz_r)
                    )
                    size_r = row.get("size_m")
                    size_valid = (
                        isinstance(size_r, (list, tuple)) and len(size_r) == 3
                        and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) > 0.0 for v in size_r)
                    )
                    if size_valid:
                        expected_radius_m = 0.5 * math.hypot(size_r[0], size_r[1])
                    # Require affirmative pose_valid=True and verified non-coarse depth provenance to pin z_m!
                    row_depth_trusted = bool(
                        xyz_valid
                        and row.get("pose_valid") is True
                        and not bool(row.get("depth_uncertain", False))
                        and str(row.get("quality") or "") not in {"coarse", "weak", "inferred"}
                        and str(row.get("tracking") or "active") != "lost"
                    )
                    if ref_xyz is None and xyz_valid:
                        ref_xyz = [float(v) for v in xyz_r]
                    if z_m is None and row_depth_trusted and size_valid:
                        if mode == "over_point":
                            try:
                                if row.get("quaternion_wxyz") is not None:
                                    hz = float(half_extents(row)[2])
                                else:
                                    hz = 0.5 * float(size_r[2])
                            except Exception:
                                hz = 0.5 * float(size_r[2])
                            if math.isfinite(hz):
                                z_m = float(xyz_r[2]) + hz
                        else:
                            z_m = float(xyz_r[2])
                    if prompt_text is None:
                        prompt_text = row.get("label")
                    if row.get("measurement_snapshot") == resolved_sid and isinstance(row.get("views"), dict):
                        vw = row["views"].get(cam_name)
                        if isinstance(vw, dict) and vw.get("png"):
                            try:
                                mask = decode(vw)
                            except Exception as exc:
                                logger.warning("wrist_align cached mask decode failed for %s: %s", resolved_uid, exc)
                                mask = None
                held_rows = [
                    dict(obj) for key, obj in exposure_rows.items()
                    if key not in target_uids and isinstance(obj, dict) and obj.get("held_by") == arm
                    and not obj.get("merged_into")
                    and obj.get("pose_valid") is not False
                    and str(obj.get("tracking") or "active") != "lost"
                    and obj.get("identity_state") != "unresolved"
                    and (exposure_sid == resolved_sid or rows_at is None and obj.get("source") == resolved_sid)
                ]

        # Build calibrated robot exclusion mask using public_frame so metadata fields (T_world_from_root, etc.) are lifted!
        robot_mask = None
        robot_mask_applied = False
        robot_mask_error = None
        if twin is not None and isinstance(getattr(twin, "robot", None), dict) and "arms" in twin.robot:
            try:
                img_h, img_w = Image.open(BytesIO(rgb_map[cam_name])).size[::-1]
                pub = public_frame(manifest, getattr(twin, "instruction", "")) if "cameras" in manifest else {
                    "arms": {
                        side: {
                            **{k: a[k] for k in ("control_pose", "joints", "gripper", "gripper_command") if k in a},
                            **{
                                k: a.get("metadata", {})[k]
                                for k in ("T_world_from_root", "gripper_opening_m", "gripper_target_opening_m", "gripper_applied_target_opening_m",
                                          "gripper_in_close_deadband", "gripper_deadband_max_m")
                                if isinstance(a.get("metadata"), dict) and k in a["metadata"]
                            },
                            **{k: a[k] for k in ("T_world_from_root", "gripper_opening_m") if k in a},
                        }
                        for side, a in arms_state.items() if isinstance(a, dict)
                    },
                    "cameras": {},
                }
                pub["cameras"] = {cam_name: {**cam_cal, "image_size": [img_h, img_w]}}
                frame_stub = {"public": pub, "rgb": rgb_map}
                _, rmasks, _ = projected(frame_stub, {}, twin.robot, visual_exclusion=features(twin).robot_visual_mask)
                robot_mask = rmasks.get(cam_name)
                robot_mask_applied = isinstance(robot_mask, np.ndarray)
            except Exception as exc:
                logger.warning("wrist_align robot_mask projection failed: %s: %s", type(exc).__name__, exc)
                robot_mask = None
                robot_mask_error = type(exc).__name__

        if mask is None:
            sam = self.perception or (getattr(twin, "sam", None) if twin is not None else None)
            if sam is None:
                raise RequestRejected("No segmentation backend or cached wrist mask is available for wrist_align.")
            pt_rc = None
            if ref_xyz is not None:
                try:
                    px = project(cam_cal, ref_xyz)
                    if px is not None:
                        pt_rc = [int(px[0]), int(px[1])]
                except Exception:
                    pt_rc = None
            try:
                if point_xyz is not None and pt_rc is not None:
                    mask, seg_score, _ = segment_detail(sam, rgb_map[cam_name], point=pt_rc, min_score=0.2)
                elif pt_rc is not None:
                    mask, seg_score, _ = segment_detail(sam, rgb_map[cam_name], point=pt_rc, min_score=0.2)
                    if prompt_text and (mask is None or not np.any(mask) or float(np.mean(mask)) > 0.60):
                        m_txt, sc_txt, _ = segment_detail(sam, rgb_map[cam_name], prompt=prompt_text, min_score=0.2)
                        if m_txt is not None and np.any(m_txt):
                            mask, seg_score = m_txt, sc_txt
                elif prompt_text:
                    mask, seg_score, _ = segment_detail(sam, rgb_map[cam_name], prompt=prompt_text, min_score=0.2)
            except Exception as exc:
                return ToolOutput(extra=round_physical({
                    "ok": False, "arm": arm, "camera": cam_name, "snapshot_id": resolved_sid,
                    "error": f"segmentation_failed ({type(exc).__name__})",
                    "message": f"Segmentation failed in {cam_name}; retry or pass explicit point_xyz/label.",
                }))
            if mask is None or not np.any(mask):
                return ToolOutput(extra=round_physical({
                    "ok": False, "arm": arm, "camera": cam_name, "snapshot_id": resolved_sid,
                    "error": "target_not_segmented_in_wrist",
                    "message": f"Target could not be segmented in {cam_name}; verify visibility or pass point_xyz/label.",
                }))

        # Project independently so a missing robot model or one bad row cannot drop other exclusions.
        for held in held_rows:
            try:
                xyz = np.asarray(held["xyz_m"], dtype=float)
                size = np.asarray(held["size_m"], dtype=float)
                quat = np.asarray(held["quaternion_wxyz"], dtype=float)
                if (xyz.shape != (3,) or size.shape != (3,) or quat.shape != (4,)
                        or not np.isfinite(np.r_[xyz, size, quat]).all() or np.any(size <= 0)):
                    continue
                held_cam = {"image_size": np.shape(mask), **cam_cal}
                held_mask = silhouette({
                    "family": held.get("family") or "box", "xyz_m": xyz, "size_m": size, "quaternion_wxyz": quat,
                }, held_cam)
                if held_mask.any():
                    robot_mask = held_mask if robot_mask is None else robot_mask | held_mask
                    robot_mask_applied = True
            except Exception as exc:
                logger.warning("wrist_align held silhouette unavailable: %s", type(exc).__name__)

        if robot_mask_applied and mask is not None and robot_mask.shape != np.asarray(mask).shape:
            robot_mask_applied = False

        # Target-specific two-view cache key: never cross-pair anonymous/label-only calls across instances!
        cache_key = None
        if resolved_uid is not None:
            cache_key = (arm, mode, "uid", str(resolved_uid))
        elif point_xyz is not None:
            cache_key = (arm, mode, "pt", tuple(round(float(v), 3) for v in point_xyz))

        align_lock = getattr(self, "_align_lock", None)
        if align_lock is None:
            align_lock = self.__dict__.setdefault("_align_lock", threading.Lock())
        prev_meas = None
        if cache_key is not None and not snapshot_stale:
            with align_lock:
                align_cache = self.__dict__.setdefault("_align_prev", {})
                prev_meas = align_cache.get(cache_key)

        res = measure_wrist_alignment(
            cam_cal, tcp_pos, tcp_quat, mask,
            mode=mode, z_m=z_m, ref_xyz=ref_xyz,
            expected_radius_m=expected_radius_m,
            pin_ref_z=bool(point_xyz is not None or row_depth_trusted),
            above_m=above_m,
            robot_mask=robot_mask if robot_mask_applied else None,
            prev_measurement=prev_meas,
            table_z_m=table_z, seg_score=seg_score, snapshot_step=snap_step,
        )
        res.update(
            arm=arm,
            camera=cam_name,
            snapshot_id=resolved_sid,
            snapshot_stale=snapshot_stale,
            robot_mask_applied=robot_mask_applied,
        )
        if robot_mask_error is not None:
            res["robot_mask_error"] = robot_mask_error
        if resolved_uid is not None:
            res["uid"] = resolved_uid
        radius_m = (res.get("quality") or {}).get("radius_m")
        depth_verified = (res.get("depth") or {}).get("source") in ("pinned_z", "two_view", "two_view_kept")
        if (depth_verified and expected_radius_m is not None and radius_m is not None
                and radius_m > max(0.025, 1.75 * expected_radius_m)):
            res.update(ok=False, error="mask_size_mismatch", aligned=False, next_pose=None, step_reason="mask_size_mismatch")
        if res.get("ok"):
            if snapshot_stale:
                res["next_pose"] = None
                res["aligned"] = False
                res["step_reason"] = "stale_snapshot (recapture wrist RGB before commanding a motion step)"
            elif cache_key is None and not depth_verified:
                res.update(next_pose=None, aligned=False, step_reason=(
                    "Height unverified. target_xyz_m is a placeholder. Use a stable uid or point_xyz "
                    "to pair two views for depth, or pass explicit z_m."
                ))
            else:
                if cache_key is not None:
                    with align_lock:
                        align_cache = self.__dict__.setdefault("_align_prev", {})
                        # Keep ONLY a fresh unverified-depth anchor across short probe steps (never retain an
                        # invalidated two_view/two_view_kept entry!) so parallax baseline accumulates cleanly.
                        keep_anchor = False
                        if ((res.get("depth") or {}).get("source") in ("table", "approx")
                                and isinstance(prev_meas, dict)
                                and (prev_meas.get("depth") or {}).get("source") in ("table", "approx")):
                            prev_step = prev_meas.get("snapshot_step")
                            if (isinstance(snap_step, int) and isinstance(prev_step, int)
                                    and not isinstance(prev_step, bool) and 0 <= snap_step - prev_step <= 20):
                                try:
                                    c0 = np.asarray(res["view"]["cam"], dtype=float)
                                    c1 = np.asarray(prev_meas["view"]["cam"], dtype=float)
                                    if float(np.linalg.norm(c0 - c1)) <= 0.12:
                                        keep_anchor = True
                                except Exception:
                                    keep_anchor = False
                        if not keep_anchor:
                            align_cache[cache_key] = res
                if res.get("next_pose") is not None:
                    # 0-step whole-path feasibility check on next_pose against live state (only when fresh).
                    try:
                        rt = getattr(ep, "reach_tools", None)
                        env = getattr(ep, "env", None)
                        if (rt is not None and env is not None and hasattr(env, "preview")
                                and getattr(env, "info", None) is not None
                                and getattr(ep, "state", None) is not None
                                and ep.description.environment.metadata.get("safe_path_preview")):
                            from twin_rua.tools.gripper.contracts import MoveRequest
                            from twin_rua.tools.gripper.motion import ClientPrimitiveBackend, MotionExecutor
                            motion = MotionExecutor(
                                ClientPrimitiveBackend(env, ep.state),
                                hold_armed=getattr(rt, "_hold_armed", None),
                                twin=getattr(ep, "twin", None),
                            )
                            move_dict = {"profile": "precision", "targets": [{"arm": arm, "pose": res["next_pose"]}], "max_steps": 12}
                            cmd = motion.path_command(MoveRequest(**move_dict), ep.state)
                            key = cmd.model_copy(update={"arms": dict(sorted(cmd.arms.items()))}).model_dump_json()
                            with rt._preview_lock:
                                rt._sync_preview_cache(ep.state)
                                fetched = rt._preview_commands_cached(motion, ep.state, [(key, cmd, move_dict)], cached_only=False)
                                rep = fetched.get(key) or rt._previews.get(key)
                            if isinstance(rep, dict) and isinstance(rep.get("feasible"), bool):
                                res["preview_feasible"] = res["next_pose_reachable"] = rep["feasible"]
                                if not rep["feasible"]:
                                    res.update(next_pose=None, step_reason="Precision preview rejected the proposed step.")
                                if rep.get("planned_native_steps") is not None:
                                    res["next_pose_planned_steps"] = rep.get("planned_native_steps")
                    except Exception:
                        pass
            overlay_bytes = render_alignment_overlay(
                rgb_map[cam_name], mask, cam_cal, tcp_pos, res["target_xyz_m"], res.get("goal_xyz_m"),
            )
            att_name = f"wrist_align_{cam_name}"
            res["image_cameras"] = [att_name]
            return ToolOutput(extra=round_physical(res), images=[ImageAttachment(overlay_bytes, name=att_name)])
        return ToolOutput(extra=round_physical(res))

    def visual_audit(self, question, uids=None, cameras=None):
        """Audit live RGB and Twin evidence once per question, focus and exposure.

        Reuses current RGB or captures all cameras without blocking on Twin sync or mutating ``latest_snapshot``.
        """
        from twin_rua.services.visual_critic import snapshot_twin_for_critic, visual_critic_enabled

        ep = self.episode
        descriptors = {c.name: c for c in ep.description.environment.cameras}
        req_cams = list(descriptors) if cameras is None else list(cameras)
        if not req_cams or not set(req_cams) <= descriptors.keys():
            raise RequestRejected(f"Choose cameras from {list(descriptors)}.")

        critic = getattr(ep, "visual_critic", None)
        configured = callable(getattr(critic, "state_audit", None))
        if not configured or not visual_critic_enabled():
            return ToolOutput(extra={
                "available": False, "mode": "state_audit",
                "error": "critic_disabled" if configured else "critic_not_configured",
            })

        try:
            snapshot = getattr(ep, "latest_snapshot", None)
            version = getattr(getattr(ep, "state", None), "state_version", None)
            current = (isinstance(snapshot, dict) and version is not None
                       and snapshot.get("state_version") == version
                       and set(req_cams) <= (snapshot.get("cameras") or {}).keys())
            # Direct captures do not replace latest_snapshot. Reuse their answers
            # until the episode advances or a new exposure becomes available.
            exposure = (version, snapshot.get("snapshot_id") if isinstance(snapshot, dict) else None)
            if getattr(self, "_audit_exposure", None) != exposure:
                self._audit_exposure = exposure
                self._audit_answers = {}
            key = (question, frozenset(uids or ()), tuple(req_cams))
            if key in self._audit_answers:
                return ToolOutput(extra=deepcopy(self._audit_answers[key]))
            check = getattr(critic, "audit_unavailable_reason", None)
            if check and isinstance(reason := check(), str) and reason:
                return ToolOutput(extra={"available": False, "mode": "state_audit", "error": reason})
            if not current:
                if not hasattr(ep.env, "capture"):
                    return ToolOutput(extra={
                        "available": False,
                        "mode": "state_audit",
                        "error": "direct_capture_unavailable",
                    })
                # Capture appends to record(-1), which must retain every camera for subsequent reads.
                snapshot = ep.env.capture(CaptureRequest(cameras=list(descriptors)))
            if getattr(ep, "artifact_mirror", None) is not None and isinstance(snapshot, dict) and snapshot.get("manifest"):
                try:
                    ep.artifact_mirror.mirror_ref(snapshot["manifest"])
                except Exception:
                    pass
            images = snapshot_images(ep.env, snapshot, req_cams, mirror=ep.artifact_mirror)
            meta = snapshot_metadata(snapshot, [im.name for im in images], mirror=ep.artifact_mirror)
            cal_map = meta.get("camera_calibration") or {}
            snap_state = snapshot.get("state") if isinstance(snapshot, dict) else None
            live_steps = snap_state.get("native_steps") if isinstance(snap_state, dict) else None
            if live_steps is None:
                live_steps = getattr(getattr(ep, "state", None), "native_steps", None)
            measured_arms = {}
            snap_arms = snap_state.get("arms") if isinstance(snap_state, dict) else None
            for name, arm in (snap_arms or {}).items():
                if not isinstance(arm, dict):
                    continue
                metadata = arm.get("metadata") or {}
                reading = {"control_pose": {"position": (arm.get("control_pose") or {}).get("position")}}
                if (metadata.get("gripper_opening_measured") is not False
                        and metadata.get("opening_status") != "unknown"
                        and metadata.get("gripper_opening_status") != "unknown"):
                    reading["gripper_opening_m"] = metadata.get("gripper_opening_m", arm.get("gripper_opening_m"))
                    reading["normalized_opening"] = arm.get("gripper")
                    for key in ("gripper_in_close_deadband", "gripper_deadband_max_m"):
                        if key in metadata:
                            reading[key] = metadata[key]
                measured_arms[name] = reading
            twin_snap = snapshot_twin_for_critic(
                getattr(ep, "twin", None),
                live_snapshot_id=snapshot.get("snapshot_id") if isinstance(snapshot, dict) else None,
                live_state_version=snapshot.get("state_version") if isinstance(snapshot, dict) else None,
                live_native_steps=live_steps,
                focus_uids=set(uids or ()),
            )
        except Exception as exc:
            return ToolOutput(extra={
                "available": False,
                "mode": "state_audit",
                "error": f"audit_prep_{type(exc).__name__}",
            })

        snap_id_out = snapshot.get("snapshot_id") if isinstance(snapshot, dict) else None
        snap_sv_out = snapshot.get("state_version") if isinstance(snapshot, dict) else None
        live_tuples = [(im.name, im.data, im.mime_type) for im in images if getattr(im, "data", None)]
        init_map = None
        init_cal = None
        init_snap = getattr(ep, "initial_snapshot", None)
        if isinstance(init_snap, dict):
            try:
                init_imgs = snapshot_images(ep.env, init_snap, req_cams, mirror=ep.artifact_mirror)
                init_map = {im.name: (im.data, im.mime_type) for im in init_imgs if getattr(im, "data", None)}
                init_meta = snapshot_metadata(init_snap, list(init_map), mirror=ep.artifact_mirror)
                init_cal = init_meta.get("camera_calibration") or {name: init_snap["cameras"][name] for name in init_map}
            except Exception:
                init_map = None
                init_cal = None
        res = critic.state_audit(
            question=question,
            live_images=live_tuples,
            camera_calibration=cal_map,
            twin_snapshot=twin_snap,
            measured_arms=measured_arms,
            uids=uids,
            initial_images=init_map,
            initial_calibration=init_cal,
        )
        answer = {
            **res.to_payload(),
            "snapshot_id": snap_id_out,
            "state_version": snap_sv_out,
            "audited_cameras": [im.name for im in images],
            "twin_sync": {k: v for k, v in twin_snap.items() if k != "rows"},
        }
        if answer.get("available") and version is not None and snap_sv_out == version:
            self._audit_answers[key] = deepcopy(answer)
        return ToolOutput(extra=answer)

    def locate(self,method,snapshot_id=None,camera=None,prompt=None,point=None,min_score=.2,observations=None,box=None,expected_uid=None,**rest):
        if method == 'triangulate' and snapshot_id is None:
            inferred = _infer_triangulate_snapshot_id(observations)
            if inferred is not None:
                snapshot_id = inferred[0]
        if not isinstance(snapshot_id, str) or not snapshot_id.strip():
            if method == 'triangulate':
                raise RequestRejected(
                    'snapshot_id is required at top level for method="triangulate". '
                    'Supply top-level snapshot_id and observations [{camera, pixel:[row,col]}, ...].'
                )
            raise RequestRejected('snapshot_id is required.')
        started, ep, twin = time.monotonic(), self.episode, self.episode.twin
        if isinstance(camera, str) and camera.startswith('press_bottom_'):
            from .press_aliases import resolve_press_camera
            res_c = resolve_press_camera(ep, snapshot_id, camera)
            snapshot_id, camera = res_c['snapshot_id'], res_c['camera']
        elif isinstance(observations, list) and any(isinstance(o, dict) and str(o.get('camera', '')).startswith('press_bottom_') for o in observations):
            from .press_aliases import resolve_press_camera
            cross_en = _cross_triangulate_enabled()
            new_obs, sids_res = [], set()
            for o in observations:
                if isinstance(o, dict) and str(o.get('camera', '')).startswith('press_bottom_'):
                    r_o = resolve_press_camera(ep, o.get('snapshot_id') or snapshot_id, o['camera'])
                    item = dict(o, camera=r_o['camera'])
                    sids_res.add(r_o['snapshot_id'])
                    if cross_en:
                        item['snapshot_id'] = r_o['snapshot_id']
                    new_obs.append(item)
                else:
                    if isinstance(o, dict):
                        sids_res.add(o.get('snapshot_id') or snapshot_id)
                    new_obs.append(o)
            if not cross_en and len(sids_res) > 1:
                raise RequestRejected('Triangulate requires observations from the same snapshot moment unless cross-snapshot triangulate is enabled.')
            if len(sids_res) == 1 and next(iter(sids_res)):
                only_sid = next(iter(sids_res))
                snapshot_id = only_sid
                observations = [{k: v for k, v in o.items() if k != 'snapshot_id'} if isinstance(o, dict) and o.get('snapshot_id') == only_sid else o for o in new_obs]
            else:
                observations = new_obs
        f = twin.frame(ep.env.snapshot(snapshot_id))
        cameras=f['public']['cameras']
        prompt=prompt.strip() if prompt else None
        expected_uid=expected_uid.strip() if isinstance(expected_uid, str) and expected_uid.strip() else None
        requested_camera=camera
        all_views=method=='segment' and camera is None
        if all_views:camera=next(iter(cameras))
        if method=='segment' and camera not in cameras:
            example=next(iter(cameras))
            raise RequestRejected(f"Snapshot cameras are {list(cameras)}. Use camera={example!r} with this snapshot_id, or capture_scene for another view.")
        if method=='triangulate':
            example=[{"camera":n,"pixel":[10,10]} for n in list(cameras)[:2]]
            cross = _cross_triangulate_enabled()
            max_obs = 4 if cross else 3
            if (not observations or not 2<=len(observations)<=max_obs or
                    camera is not None or prompt or point is not None or box is not None or expected_uid is not None):
                raise RequestRejected(f'Triangulate the same point in two distinct available views. Use observations={example}.')
            frames_by_sid, seen_views = {snapshot_id: f}, set()
            for o in observations:
                obs_sid = (o.get('snapshot_id') or snapshot_id) if cross else snapshot_id
                if not cross and o.get('snapshot_id') and o.get('snapshot_id') != snapshot_id:
                    raise RequestRejected('Cross-snapshot triangulate is disabled; supply distinct cameras from snapshot_id.')
                if obs_sid not in frames_by_sid:
                    frames_by_sid[obs_sid] = twin.frame(ep.env.snapshot(obs_sid))
                obs_cams = frames_by_sid[obs_sid]['public']['cameras']
                if o['camera'] not in obs_cams:
                    raise RequestRejected(f"Camera {o['camera']!r} not in snapshot {obs_sid!r}; available: {list(obs_cams)}.")
                key = (obs_sid, o['camera']) if cross else o['camera']
                if key in seen_views:
                    raise RequestRejected(f'Triangulate requires distinct (snapshot_id, camera) views. Use observations={example}.')
                seen_views.add(key)
            return self._triangulate(f, observations, frames_by_sid=frames_by_sid if cross else None)
        elif method!='segment' or not (prompt or point is not None or box is not None) or observations:
            raise RequestRejected(f'segment needs a prompt, point or camera box. Example: method="segment", snapshot_id="{snapshot_id}", camera="{camera}", point=[10,10].')
        if box is not None:
            if not requested_camera:
                raise RequestRejected('Specify the camera containing the native box.')
            try:
                region(box, cameras[camera])
            except ValueError as exc:
                raise RequestRejected(str(exc)) from exc
        coordinates=observations or ([{'camera':camera,'pixel':point}] if point is not None else [])
        for entry in coordinates:
            h,w=cameras[entry['camera']]['image_size']
            y,x=entry['pixel']
            if not (0<=y<h and 0<=x<w):
                raise RequestRejected(f'Use [row,col] inside a {h} by {w} grid, for example [{h//2},{w//2}].')
        import uuid
        f['locate_id']=uuid.uuid4().hex
        twin.log('locate',method=method,locate_id=f['locate_id'],snapshot=snapshot_id)
        with twin.writer:
            registry=twin.rows
            historical = getattr(twin, 'snapshot_id', snapshot_id) not in (None, snapshot_id)
            if historical:
                registry,_,_,_=twin.rows_at(snapshot_id,f['state'])
            f['track_masks'] = {u: item['masks'] for u,item in twin.mask_evidence.items()
                                if item.get('sid') == snapshot_id and item.get('state') == 'tracked'}
            known=[r for r in registry.values() if not r.get('merged_into')]
            pre_existing_uids={r['uid'] for r in known if isinstance(r, dict) and isinstance(r.get('uid'), str)}
            label=registry.get(prompt,{}).get('label',prompt)
            from twin_rua.services.twin.identity import _label_compatible_for_stale
            from twin_rua.services.twin.tracking import stationary_match
            matches=[]
            for obj in known:
                item=twin.mask_evidence.get(obj['uid'],{})
                if prompt and prompt.casefold() in (obj['uid'].casefold(),obj['label'].casefold()):
                    matches.append(obj)
                elif (point is not None
                      and (not prompt or _label_compatible_for_stale(obj, {'label': prompt}))
                      and item.get('sid')==snapshot_id and camera in item['masks']):
                    m_cam = item['masks'][camera]
                    pr, pc = int(round(point[0])), int(round(point[1]))
                    if 0 <= pr < m_cam.shape[0] and 0 <= pc < m_cam.shape[1] and m_cam[pr, pc]:
                        matches.append(obj)
            previous=matches[0] if len(matches)==1 else None
            explicit_uid=bool(previous and prompt and prompt.casefold()==previous['uid'].casefold())
            evidence = {}
            reanchored = False
            def finish(out,images,row):
                _attach_refinement(f, evidence, out, images)
                if historical:
                    out['reanchored_stationary'] = reanchored
                    out['twin_version'] = twin.exposures.get(snapshot_id, {}).get('version')
                    out.get('_locate_meta', {}).pop('source_version', None)
                candidates=matches if prompt and len(matches)>1 and not explicit_uid else []
                if row.get('identity_state')=='unresolved':candidates=row.get('candidates') or candidates
                if candidates:_candidate_crops(twin,f,registry,candidates,out,images)
                from twin_rua.services.twin.reach import evaluate_locate_held_identity
                cur_rows = registry if historical else dict(getattr(twin, 'rows', None) or registry)
                if held_id_chk := evaluate_locate_held_identity(
                    ep, f, out, rows=cur_rows, expected_uid=expected_uid,
                    prompt=prompt, requested_camera=requested_camera,
                    snapshot_id=snapshot_id, historical=historical,
                    pre_existing_uids=pre_existing_uids,
                ):
                    out['held_identity_check'] = held_id_chk
                return ToolOutput(extra=round_physical(out),images=images)
            item=twin.mask_evidence.get(previous['uid'],{}) if previous else {}
            if item.get('sid') != snapshot_id:
                item = {}
            cached={}
            if item:
                minimum=twin.controls().get('min_visible',.3)
                cached={name:(mask,item['scores'][name]) for name,mask in item['masks'].items()
                        if item['visible'].get(name,0)>=minimum and item['scores'].get(name,0)>0}
            order=sorted(cameras,key=lambda name:(
                name!=(requested_camera or (camera if point is not None else None)),
                name not in cached, -item.get('visible',{}).get(name,0),
                name not in (previous or {}).get('last_seen_cameras',[]),
                not(previous and project(cameras[name],previous['xyz_m']) is not None)))
            first=order[0]
            matched=None if historical or box is not None or (prompt and point is not None) else stationary_match(twin,f,first,prompt,coordinates,min_score)
            checked=[first] if matched else []
            meta=dict(reuse=False)
            if matched:
                row,item=matched
                if hasattr(twin, 'focus'):twin.focus([row['uid']])
                n=first;mask=item['masks'][n];score=item['scores'][n]
                ys,xs=np.nonzero(mask)
                box=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]
                meta=dict(reuse=True,source_version=item['version'],iou=item['iou'][n])
                twin.log("locate_reuse",locate_id=f['locate_id'],snapshot=snapshot_id,uid=row['uid'],
                         xyz_m=row['xyz_m'],quaternion_wxyz=row['quaternion_wxyz'],**meta)
            else:
                from twin_rua.services.twin.projection import projected
                feat = features(twin)
                _,robot,_=projected(f,{},twin.robot,visual_exclusion=feat.robot_visual_mask)
                try:
                    row,n,mask,score=locate_object(f,twin.sam,camera,label,point,min_score,known,robot,order=order,cached=cached,checked=checked,previous=previous,collect_views=all_views,
                                                  anchors=twin.appearance_references if feat.recovery
                                                  and f['sid']==twin.snapshot_id else None,
                                                  identity_guard=feat.identity_guard,
                                                  explicit_uid=explicit_uid, box=box, evidence=evidence)
                    row=twin.commit_locate(f,row)
                    if row.get('tracking') == 'occluded':
                        from twin_rua.services.twin.visibility import inferred
                        estimate = compact(inferred(row, f.get('step')), stale=features(twin).stale_pose)
                        twin.log('locate_reuse', occluded=True, inferred=True, locate_id=f['locate_id'], uid=estimate['uid'], snapshot=snapshot_id)
                        twin.log('locate_timing', reuse=True, inferred=True, elapsed_s=time.monotonic()-started, locate_id=f['locate_id'])
                        result = dict(
                            estimate, method=method, snapshot_id=snapshot_id, state_version=f['state'], twin_version=twin.version,
                            requested_camera=requested_camera, camera=None, camera_fallback=False, checked_cameras=checked,
                            found=True, views={}, image_cameras=[], cameras_used=[], score=0., stationary_occluded=True,
                            geometry=dict(valid=False, reasons=['stationary_object_occluded', 'unobserved_inferred_pose'], point_xyz=estimate['xyz_m']),
                            _locate_meta=dict(reuse=True, inferred=True, stationary_occluded=True, source_version=twin.version),
                        )
                        return finish(result, [], row)
                    if historical:
                        try:
                            reanchored = twin.reanchor_locate(f, row, registry)
                        except RequestRejected as exc:
                            twin.log('stationary_locate_rejected', snapshot=snapshot_id, reason=str(exc))
                        except (ValueError, KeyError, OSError, np.linalg.LinAlgError) as exc:
                            logger.exception("stationary reanchor_locate failed on snapshot=%s", snapshot_id)
                            twin.log('stationary_locate_error', snapshot=snapshot_id, error=f"{type(exc).__name__}: {exc}")
                except InputRejected as exc:
                    raise RequestRejected(f"{exc}. Use one interior point=[row,col] or a visible label in {list(cameras)}.") from exc
                except RequestRejected as exc:
                    from twin_rua.services.twin.identity import conflict_details
                    from twin_rua.services.twin.validation import object_kind
                    reason = str(exc)
                    conflicts = getattr(exc, 'conflicts', [])
                    view_diag = evidence.get('view_diagnostics') or {}
                    cand_masks = evidence.get('used_masks') or (
                        {evidence['foreground'][0]: evidence['foreground'][1]} if 'foreground' in evidence else {}
                    )
                    cameras_used = view_diag.get('cameras_used') or list(cand_masks)
                    excluded_cameras = dict(view_diag.get('excluded_cameras') or {})
                    reloc_diag = getattr(exc, 'relocation_diagnostics', None)
                    rejection = dict(
                        reason=reason,
                        conflicting_uids=conflicts,
                        cameras_used=cameras_used,
                        excluded_cameras=excluded_cameras,
                        recovery_hint=(
                            "Inspect a raw crop of each candidate and select one interior pixel in a second view." if conflicts else
                            "Inspect a raw crop for clipping or occlusion. Capture a second calibrated view of the full silhouette."
                        ),
                    )
                    if conflicts:
                        rejection['conflict_details'] = getattr(exc, 'conflict_details', None) or conflict_details(
                            f, cand_masks, conflicts, registry
                        )
                    if reloc_diag:
                        rejection['relocation_diagnostics'] = reloc_diag
                    if len(conflicts) == 1:
                        rejection['conflicting_uid'] = conflicts[0]
                    mismatch = None
                    if prompt and not explicit_uid and len(conflicts) == 1 and (c_row := registry.get(conflicts[0])):
                        pk, mk = object_kind(prompt), object_kind(c_row.get('label', ''))
                        def _subj_tokens(text):
                            head = re.split(
                                r'\b(?:in|inside|into|from|on|at|near|under|above|below|behind|beside|between|with|covering|directly|held|grasped|gripped|carried|by|of)\b',
                                (text or '').casefold(),
                                maxsplit=1,
                            )[0]
                            stop = {
                                'a', 'an', 'the', 'new', 'old', 'same', 'other', 'another', 'current', 'previous',
                                'red', 'yellow', 'blue', 'green', 'orange', 'purple', 'pink', 'white', 'black',
                                'gray', 'grey', 'brown', 'dark', 'light', 'pale', 'bright', 'gold', 'golden',
                                'silver', 'wooden', 'wood', 'plastic', 'metal', 'table', 'tabletop', 'counter',
                                'object', 'item', 'piece', 'thing',
                            }
                            out_tok = set()
                            for tok in re.findall(r'[a-z0-9]+', head):
                                if tok in stop:
                                    continue
                                if len(tok) > 3 and tok.endswith('s') and not tok.endswith('ss'):
                                    tok = tok[:-1]
                                out_tok.add(tok)
                            return out_tok
                        pt, mt = _subj_tokens(prompt), _subj_tokens(c_row.get('label', ''))
                        if (pk and mk and pk != mk) or (pt and mt and not (pt & mt)):
                            mismatch = dict(requested=prompt, matched_uid=conflicts[0], matched_label=c_row.get('label'))
                            rejection['target_label_mismatch'] = mismatch
                            rejection['recovery_hint'] = (
                                f"Your query {prompt!r} matched {conflicts[0]} ({c_row.get('label')!r}) rather than the requested target. "
                                f"Inspect a raw crop and pass an explicit interior pixel or box on {prompt!r} in a second view (not contents or neighboring objects)."
                            )
                    if mismatch is None:
                        occluded_cams = [c for c, r_ex in excluded_cameras.items()
                                         if r_ex in ('robot_occluded_projection', 'robot_occluded_mask')]
                        rival_cams = {c: r_ex for c, r_ex in excluded_cameras.items()
                                      if r_ex.startswith('owned_by_other_uid:') or r_ex == 'appearance_mismatch'}
                        if occluded_cams:
                            rejection['recovery_hint'] = (
                                f"Secondary view(s) {occluded_cams} were occluded by the robot arm/gripper; "
                                "retract or inspect a raw crop and capture an unobstructed second calibrated view."
                            )
                        elif reloc_diag and reloc_diag.get('view_independence') == 'insufficient_inter_camera_angle':
                            rejection['recovery_hint'] = (
                                "Observed calibrated views have too narrow a viewing angle to certify relocation; "
                                "inspect a raw crop and capture a second view from a wider camera angle."
                            )
                        elif rival_cams:
                            rejection['recovery_hint'] = (
                                f"Secondary view corroboration failed in {rival_cams}; inspect a raw crop in that second camera "
                                "and pass an explicit interior point on the target itself."
                            )
                    anchor_pt = point if point is not None else (
                        [(box[1] + box[3]) / 2, (box[0] + box[2]) / 2] if box is not None and len(box) == 4 else None
                    )
                    anchor_bucket = (
                        (int(anchor_pt[0]) // 24, int(anchor_pt[1]) // 24)
                        if anchor_pt is not None and len(anchor_pt) >= 2
                        else None
                    )
                    repeat_key = (snapshot_id, reason, tuple(conflicts), anchor_bucket)
                    rej_lock = self.__dict__.setdefault('_locate_rejection_lock', threading.Lock())
                    with rej_lock:
                        prev_rej = getattr(self, '_last_locate_rejection', None)
                        self._last_locate_rejection = dict(key=repeat_key, cameras_used=list(cameras_used))
                    if prev_rej and prev_rej.get('key') == repeat_key:
                        ev_changed = prev_rej.get('cameras_used') != cameras_used
                        rejection['same_snapshot_repeat'] = dict(
                            previous_cameras_used=prev_rej.get('cameras_used', []),
                            current_cameras_used=cameras_used,
                            evidence_changed=ev_changed,
                        )
                        if not ev_changed and mismatch is None:
                            rejection['recovery_hint'] += (
                                " Swapping primary camera on the same snapshot did not add a second corroborating view; "
                                "capture a clearer view or pick explicit interior pixels."
                            )
                    return finish(dict(method=method,snapshot_id=snapshot_id,found=False,reason=reason,rejection=rejection,
                                       geometry=dict(valid=False,reasons=getattr(exc, 'reasons', [reason])), checked_cameras=checked),[],{})
                except NoAttributablePixels:
                    if previous:
                        from twin_rua.services.twin.visibility import inferred
                        estimate=previous
                        if not historical and twin.prior and f['state']>twin.prior['state'] and previous.get('held_by'):
                            from twin_rua.services.twin.tracking import predict
                            estimate=predict({previous['uid']:previous},f,twin.prior)[previous['uid']]
                        if not historical and previous['uid'] in twin.contact_since_fit:
                            estimate=dict(estimate,contact_after_sighting=True)
                        row=compact(inferred(estimate,f.get('step')),stale=features(twin).stale_pose)
                        twin.log('locate_reuse',inferred=True,locate_id=f['locate_id'],uid=row['uid'],snapshot=snapshot_id)
                        twin.log('locate_timing',reuse=True,inferred=True,elapsed_s=time.monotonic()-started,locate_id=f['locate_id'])
                        result=dict(row,method=method,snapshot_id=snapshot_id,state_version=f['state'],twin_version=twin.version,
                                    requested_camera=requested_camera,camera=None,camera_fallback=False,checked_cameras=checked,
                                    found=True,views={},image_cameras=[],cameras_used=[],score=0.,
                                    geometry=dict(valid=False,reasons=['unobserved_inferred_pose'],point_xyz=row['xyz_m']),
                                    _locate_meta=dict(reuse=True,inferred=True,source_version=twin.version))
                        return finish(result,[],previous)
                    result=search_region(f,prompt or "",[compact(r,f.get("step")) for r in known])
                    twin.commit_history(f,[],'reconstruction',search=result)
                    twin.log("locate_timing",reuse=False,elapsed_s=time.monotonic()-started,locate_id=f["locate_id"])
                    result.update(_locate_meta={"reuse":False},method=method,camera=camera,
                                  state_version=f['state'],twin_version=twin.version)
                    result.update(views={},image_cameras=[],cameras_used=[],visible_cameras=[],visible_count=0,
                                  checked_cameras=checked,requested_camera=requested_camera,camera_fallback=False)
                    return finish(result,[],result)

                if n not in row['views']:
                    n=next(iter(row['views']))
                if 'png' in row['views'][n]:
                    mask=decode(row['views'][n])
                box=row['views'][n]['box']
            version=twin.version
        out=dict(method=method,camera=n,snapshot_id=snapshot_id,state_version=f['state'],
                 **compact(row,stale=features(twin).stale_pose), twin_version=version)
        if features(twin).geometry:
            from twin_rua.services.twin.answers import object_evidence
            live_now = getattr(getattr(ep, 'state', None), 'native_steps', None)
            out['_geometry_evidence'] = object_evidence(dict(row, **out), snapshot_id, f['step'],
                                                       twin.native_step if live_now is None else live_now,
                                                       geometry_status(row)['reasons'])
        images=[]
        others = ({k: v[0] for k, v in cached.items()} if matched
                  else {k: decode(v) for k, v in row['views'].items()
                        if k != n and isinstance(v, dict) and v.get('png')})
        views = self._segment_views(f, {n:mask, **others}, images, n)
        out.update(found=row.get("matched", True), score=score, box=box, coordinate_order='xyxy', views=views,
                   overlay=views[n]['overlay'], image_cameras=[im.name for im in images], cameras_used=list(views),
                   geometry=dict(geometry_status(row), point_xyz=row['xyz_m']), requested_camera=requested_camera,
                   checked_cameras=checked, camera_fallback=bool(requested_camera and requested_camera!=n))
        if matched:
            out['visible_cameras']=list(cached)
            out['visible_count']=len(cached)
        out["_locate_meta"]=meta
        twin.log("locate_timing",reuse=bool(matched),elapsed_s=time.monotonic()-started,locate_id=f["locate_id"])
        return finish(out,images,row)

    def _segment_views(self,frame,masks,images,primary):
        views={}
        for name in masks:
            canvas=np.array(Image.open(BytesIO(frame['rgb'][name])).convert('RGB'))
            mask=masks.get(name)
            box=None
            if mask is not None:
                ys,xs=np.nonzero(mask)
                box=[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())]
                canvas[mask,0]=255
                canvas[mask,1:]//=2
            stream=BytesIO()
            Image.fromarray(canvas).save(stream,format='PNG')
            data=stream.getvalue()
            attachment='locate_overlay' if name==primary else 'locate_overlay_'+name
            images.append(ImageAttachment(data,name=attachment))
            views[name]=dict(found=box is not None,box=box,coordinate_order='xyxy',image_camera=attachment,
                             overlay={'artifact_id':self.episode.artifacts.put_bytes(data,'image/png')['artifact_id']})
        return views

    def _triangulate(self, frame, observations, *, frames_by_sid=None):
        marks, vision, rays, obs_frames = {}, {}, [], {}
        multi_snap = any(o.get('snapshot_id', frame['sid']) != frame['sid'] for o in observations)
        for idx, observation in enumerate(observations):
            obs_sid = (observation.get('snapshot_id') or frame['sid']) if frames_by_sid else frame['sid']
            obs_frame = frames_by_sid[obs_sid] if frames_by_sid else frame
            name = observation['camera']
            camera = obs_frame['public']['cameras'][name]
            v, u = observation['pixel']
            h, w = camera['image_size']
            if not (0 <= v < h and 0 <= u < w):
                raise RequestRejected(f'Use [row,col] inside the {h} by {w} grid for {name}.')
            key = f'{name}@{idx}' if multi_snap else name
            marks[key] = [u, v]
            obs_frames[key] = (obs_frame, name)
            intrinsic, optical = np.asarray(camera['intrinsic_K']), np.asarray(camera['T_world_from_optical'])
            vision[key] = dict(intrinsic_matrix=intrinsic, extrinsic_matrix=optical @ np.diag([1,-1,-1,1]))
            ray = optical[:3,:3] @ np.linalg.solve(intrinsic, [u, v, 1])
            rays.append(ray / np.linalg.norm(ray))
        result = landmark(dict(vision=vision, observation_id=frame['sid'], step=frame['state']), marks)
        errors = list(result.get('per_view_error_px', {}).values())
        angle = max(np.degrees(np.arccos(np.clip(abs(x@y),0,1))) for i,x in enumerate(rays) for y in rays[i+1:])
        valid = result['status'] == 'estimated' and max(errors) <= 3 and angle >= 1
        reasons = [] if valid else ([result.get('reason','weak_correspondence')] if result['status'] != 'estimated'
                                    else (['insufficient_baseline_angle'] if angle < 1 else ['reprojection_error_too_high']))
        geometry = dict(valid=bool(valid), reasons=reasons,
                        reprojection_errors_px=errors, ray_angle_deg=float(angle), min_ray_angle_deg=1,
                        sigma_max_m=result.get("sigma_max_m"), max_allowed_reprojection_error_px=3)
        if valid:
            geometry['point_xyz'] = result['xyz']
        overlays, images = {}, []
        for key, (u, v) in marks.items():
            obs_frame, cam_name = obs_frames[key]
            image = Image.open(BytesIO(obs_frame['rgb'][cam_name])).convert('RGB')
            ImageDraw.Draw(image).ellipse((u-4,v-4,u+4,v+4),outline='red',width=2)
            stream = BytesIO()
            image.save(stream,format='PNG')
            data = stream.getvalue()
            images.append(ImageAttachment(data,name='triangulate_'+key))
            overlays[key] = {'artifact_id':self.episode.artifacts.put_bytes(data,'image/png')['artifact_id']}
        extra = dict(method='triangulate', found=bool(valid),
                     snapshot_id=frame['sid'], state_version=frame['state'], geometry=geometry,
                     coordinate_order='row_col', observations=observations,
                     cameras_used=[obs_frames[k][1] for k in marks],
                     overlays=overlays, image_cameras=[i.name for i in images])
        if multi_snap:
            geometry.update(conditional=True, contact_ready=False, assumption='stationary_correspondence')
            extra['snapshots_used'] = list(dict.fromkeys(obs_frames[k][0]['sid'] for k in marks))
        return ToolOutput(extra=round_physical(extra), images=images)

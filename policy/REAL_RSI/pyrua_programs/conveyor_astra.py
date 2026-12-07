"""Choose a segmentation phrase from the live reference RGB."""
import hashlib
import io
import json
from ..astra_api import landmarks, model_name
from PIL import Image
from XPolicyLab.utils.process_data import decode_image_bit


RGB_SUPPORT_M = 0.7666


def public_observation(obs, *, rgb_only=False):
    camera_keys = ('color',) if rgb_only else ('color', 'intrinsic_matrix', 'extrinsic_matrix', 'extrinsics_matrix')
    state_keys = [arm + suffix for arm in ('left', 'right')
                  for suffix in ('_arm_joint_state', '_ee_joint_state', '_ee_pose')]
    status = (obs.get('additional_info') or {}).get('pyrualean') or {}
    return {
        'vision': {name: {k: cam[k] for k in camera_keys if k in cam}
                   for name, cam in obs['vision'].items()
                   if name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')},
        'state': {k: obs['state'][k] for k in state_keys if k in obs['state']},
        'instruction': obs.get('instruction'),
        'additional_info': {'pyrualean': {k: status[k] for k in
                            ('step', 'step_limit', 'pictures_behind') if k in status}},
    }


def reference_phrase(frame, out):
    stream = io.BytesIO()
    Image.fromarray(decode_image_bit(frame)).save(stream, format="PNG")
    png = stream.getvalue()
    model = model_name()
    record = {"rgb_sha256": hashlib.sha256(png).hexdigest(), "model": model}
    prompt = ("Describe the sample object on the conveyor in this first camera image. "
              "Give a short noun phrase for segmenting the whole sample by color and appearance. Omit position and orientation. If it has a distinct narrower, solid central component, name it with one ordinary noun, otherwise leave part empty. "
              'Return only JSON {"phrase":"...", "part":""} or null if unseen.')
    decision = None
    try:
        raw = landmarks(png, prompt)
        if raw is not None:
            phrase = raw["phrase"].strip()
            if not 0 < len(phrase) <= 100:
                raise ValueError("invalid segmentation phrase")
            decision = {"phrase": phrase}
            part = raw.get("part")
            if isinstance(part, str) and part.isalpha() and 1 < len(part) <= 24:
                decision["part"] = part.lower()
        record["status"] = "returned" if decision else "abstained"
    except Exception as exc:
        record["status"] = type(exc).__name__
        if hasattr(exc, "code"):
            record["http_status"] = exc.code
    out.mkdir(parents=True, exist_ok=True)
    (out / "astra_reference.json").write_text(json.dumps({**record, "decision": decision}, indent=2))
    return decision

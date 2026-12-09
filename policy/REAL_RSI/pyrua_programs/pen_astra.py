"""Locate the holder mouth when the RGB rim contour is occluded."""
import hashlib
import json
from ..astra_api import landmarks, model_name

import cv2
import numpy as np


def opening_center(frame, out, gap_center=None):
    from XPolicyLab.utils.process_data import decode_image_bit
    rgb = decode_image_bit(frame)
    h,w = rgb.shape[:2]
    x0 = y0 = 0
    zoom = 1
    if gap_center is not None:
        x, y = gap_center
        x0, y0 = max(0,x-58), max(0,y-65)
        rgb = rgb[y0:min(h,y+50),x0:min(w,x+58)]
        if not rgb.size:
            return None
        zoom = 4
        rgb = cv2.resize(rgb, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    ok, png = cv2.imencode('.png', cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    if not ok:
        return None
    prompt = (f'In this {w} by {h} RGB frame find the open pen holder. Return only '
              'the midpoint of its mouth as [column,row] in original pixels, or null if hidden. No tools.')
    if gap_center is not None:
        ch, cw = rgb.shape[:2]
        prompt = (f'In this {cw} by {ch} crop of the open orange pen holder, identify the center '
                  'of the largest unobstructed area inside the mouth for lowering another thin pen. '
                  'Avoid the rim and all existing pens. Give only [column,row] in this crop, or null '
                  'if no interior gap is visible. No tools.')
    point = None
    try:
        xy = np.asarray(landmarks(png,prompt),float)
        if xy.shape == (2,) and (xy >= 0).all() and (xy < [rgb.shape[1],rgb.shape[0]]).all():
            point = (xy / zoom + [x0,y0]).tolist()
        status = 'returned' if point else 'abstained'
    except Exception as exc:
        status = type(exc).__name__
    (out/('astra_gap.json' if gap_center is not None else 'astra.json')).write_text(json.dumps(dict(model=model_name(),status=status,
        pixels=point,rgb_sha256=hashlib.sha256(png.tobytes()).hexdigest())))
    return point


def fallen_endpoints(frame, out):
    from XPolicyLab.utils.process_data import decode_image_bit
    rgb = decode_image_bit(frame)
    h,w = rgb.shape[:2]
    ok,png = cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    if not ok:
        return None
    prompt = (f'Inspect this {w} by {h} robot wrist RGB view of a pen holder and a wooden table. '
              'Find one loose pen or marker lying flat on the wooden tabletop outside the holder. '
              'Ignore robot fingers and every pen whose lower end is in the cup. Only if both ends '
              'of a loose pen are visible, return their original pixel coordinates as '
              '[[column,row],[column,row]]. Otherwise return null. No tools.')
    value=None
    try:
        pts=np.asarray(landmarks(png,prompt),float)
        if pts.shape==(2,2) and (pts>=0).all() and (pts<[w,h]).all():
            value=pts.tolist()
        status='returned' if value else 'abstained'
    except Exception as error:
        status=type(error).__name__
    (out/'astra_recovery.json').write_text(json.dumps(dict(model=model_name(),status=status,
        pixels=value,rgb_sha256=hashlib.sha256(png.tobytes()).hexdigest())))
    return value

def paired_shaft(head_frame,wrist_frame,center,out):
    from XPolicyLab.utils.process_data import decode_image_bit
    head=decode_image_bit(head_frame)
    wrist=decode_image_bit(wrist_frame)
    h,w=head.shape[:2]
    wh,ww=wrist.shape[:2]
    if h<240 or w<200 or wh<200 or ww<320:
        return None
    x=int(np.clip(center[0]-100,0,w-200));y=int(np.clip(center[1]-120,0,h-240))
    wx=(ww-320)//2
    image=np.hstack([cv2.resize(head[y:y+240,x:x+200],(400,480)),
                     cv2.resize(wrist[:,wx:wx+320],(320,480))])
    ok,png=cv2.imencode('.png',cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
    if not ok:return None
    prompt=('The two panels show simultaneous RGB views of a robot holding a single thin pen above a pen holder. '
            'The left panel is the fixed head camera, the right is the camera attached to the grasping wrist. '
            'For each panel find the long centerline of the SAME pen actually pinched between the moving gripper fingers. '
            'Choose two visible centerline pixels far apart along that pen in each view, skipping gripper fingers, reflections and any pens in the holder. '
            'Return only [[[x1,y1],[x2,y2]],[[x3,y3],[x4,y4]]] using pixel coordinates in the full 720 by 480 montage '
            '(left x from 0 to 399, right x from 400 to 719). Return null if you cannot distinguish the held shaft in both. No tools.')
    points=None
    try:
        a=np.asarray(landmarks(png,prompt),float)
        if (a.shape==(2,2,2) and np.isfinite(a).all() and (a>=0).all() and
                (a[:,: ,1]<480).all() and (a[0,:,0]<400).all() and (a[1,:,0]>=400).all() and
                (a[1,:,0]<720).all() and np.min(np.linalg.norm(a[:,1]-a[:,0],axis=1))>=30):
            a[0]=a[0]/2+[x,y]
            a[1]=(a[1]-[400,0])*[1,wh/480]+[wx,0]
            points=a.reshape(4,2).tolist()
        status='returned' if points else 'abstained'
    except Exception as err:
        status=type(err).__name__
    (out/'astra_shaft.json').write_text(json.dumps(dict(model=model_name(),status=status,pixels=points,
        rgb_sha256=hashlib.sha256(png.tobytes()).hexdigest())))
    return points

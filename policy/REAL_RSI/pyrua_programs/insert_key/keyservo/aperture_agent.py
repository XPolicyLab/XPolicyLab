"""One wrist crop per handover. Astra supplies two landmarks, refined in RGB."""
import json
import os
import urllib.request

import cv2
import numpy as np

def observe(rgb, cam, K, prior):
    url = os.environ.get('KEY_ASTRA_URL')
    direct = bool(os.environ.get('ASTRA_API_KEY'))
    if not direct and not url:
        return None, {'reason': 'agent_not_configured'}
    camera_point = (np.linalg.inv(cam) @ np.r_[prior[:3, 3], 1])[:3] * [1, -1, -1]
    if camera_point[2] <= 0:
        return None, {'reason': 'behind_camera'}
    projected = K @ camera_point
    u, v = np.rint(projected[:2] / projected[2]).astype(int)
    x, y = max(0, u-55), max(0, v-55)
    crop = rgb[y:min(v+56,rgb.shape[0]), x:min(u+56,rgb.shape[1])]
    if min(crop.shape[:2], default=0) < 40:
        return None, {'reason': 'outside_camera'}
    resized = cv2.resize(crop, (384,384), interpolation=cv2.INTER_CUBIC)
    ok, encoded = cv2.imencode('.png' if direct else '.jpg', resized[:,:,::-1])
    if not ok:
        return None, {'reason': 'encoding'}
    headers = {'Content-Type':'image/jpeg', 'Authorization':'Bearer '+os.environ.get('KEY_ASTRA_TOKEN','')}
    try:
        if direct:
            # runtime.py places the REAL_RSI directory on the controller process's import path.
            from astra_api import landmarks
            prompt = ('Locate the black keyhole in this wrist RGB crop. Return a JSON object '
                      'with visible (boolean), bulb (center of the circular bulb) and tail '
                      '(midpoint of the far end of its narrow tail). Express both points '
                      'as [x,y] from 0 to 1000, x right and y down. If obscured set visible false.')
            reply = landmarks(encoded, prompt)
            if not isinstance(reply, dict) or not reply.get('visible'):
                return None, {'reason':'landmarks_unavailable'}
        else:
            req = urllib.request.Request(url, data=encoded.tobytes(), headers=headers)
            with urllib.request.urlopen(req, timeout=80) as response:
                reply = json.loads(response.read(4096))
        uv = np.asarray([reply['bulb'],reply['tail']],float)
        if not reply['visible'] or uv.shape != (2,2) or not np.all((0<=uv)&(uv<=1000)):
            return None, {'reason':'landmarks_unavailable'}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return None, {'reason':'agent_error','detail':str(exc)[:100]}
    bulb, tail = uv * ([crop.shape[1]-1,crop.shape[0]-1]) / 1000
    gray = cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
    # The marks select the aperture component and sign. Pixel boundaries
    # determine the metric centre and angle.
    _, labels, stats, centers = cv2.connectedComponentsWithStats((gray<65).astype('uint8'))
    ids = [i for i in range(1,len(stats)) if 25<stats[i,4]<2500 and
           np.linalg.norm(centers[i]-(bulb+tail)/2)<15]
    if not ids:
        return None, {'reason':'component_missing','landmarks':reply}
    i=min(ids,key=lambda j:np.linalg.norm(centers[j]-(bulb+tail)/2))
    py,px=np.nonzero(labels==i)
    def plane(points):
        rays=(np.c_[points+[x,y],np.ones(len(points))] @ np.linalg.inv(K).T * [1,-1,-1]) @ cam[:3,:3].T
        return cam[:3,3]+rays*((prior[2,3]-cam[2,3])/rays[:,2])[:,None]
    xy=plane(np.c_[px,py])[:,:2]
    _,_,vt=np.linalg.svd(xy-xy.mean(0),full_matrices=False)
    axis=vt[0]
    anchor,end=plane(np.array([bulb,tail]))[:,:2]
    if axis@(end-anchor)<0: axis=-axis
    normal=np.array([-axis[1],axis[0]])
    along,across=xy@axis,xy@normal
    radius=np.ptp(across)/2
    if not (1.3<np.ptp(along)/max(2*radius,1e-6)<4.5 and 0.001<radius<0.01):
        return None, {'reason':'component_shape','landmarks':reply}
    center=axis*(along.min()+radius)+normal*(across.min()+across.max())/2
    if np.linalg.norm(center-anchor)>radius or np.linalg.norm(center-prior[:2,3])>0.02:
        return None, {'reason':'landmark_disagreement','landmarks':reply}
    pose=prior.copy()
    pose[:2,0]=axis
    pose[:2,1]=normal
    pose[:2,3]=center
    return pose, {'reason':'wrist_landmarks','landmarks':reply,'world':center.tolist(),'axis':axis.tolist()}

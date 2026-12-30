"""Read only the visible equation when the fitted recognizer is uncertain."""
import hashlib
import json
from pathlib import Path

import cv2

from ..astra_api import landmarks, model_name

PROMPT = ('Read the row of pale circular pads, left to right. Return only a JSON array, '
          'one entry per pad: an integer digit, one of "+","-","*","/","=", or null for '
          'an empty pad. Transcribe only visible pieces. Leave the empty pad null. Do not solve.')

def review(out):
    out = Path(out)
    response = None
    record = dict(model=model_name(), prompt=PROMPT)
    try:
        rgb = cv2.imread(str(out/'steps'/'0000'/'cam_head.png'))
        ok, png = cv2.imencode('.png',rgb)
        if not ok:
            raise ValueError('missing RGB')
        record['sha256'] = hashlib.sha256(png).hexdigest()
        values = landmarks(png, PROMPT)
        record['raw'] = values
        if (isinstance(values,list) and len(values) in (5,6) and values[3]=='='
                and values.count(None)==1 and values[1] in (None,'+','-','*','/')
                and all(v is None or type(v) is int and 0<=v<=9
                        for i,v in enumerate(values) if i not in (1,3))):
            response = values
    except Exception as exc:
        record['error'] = str(exc)[:400]
    record['accepted'] = response
    (out/'equation_astra.json').write_text(json.dumps(record,indent=2))
    return response

def choose_recovery(out, request):
    out = Path(out)
    _, step, arm, label, reason, remaining = request.split()
    assert step.isdecimal() and remaining.isdecimal() and arm in ('left','right')
    assert label in [str(i) for i in range(10)]+['disc']
    step = int(step)
    record = dict(step=step, arm=arm, target=label, trigger=reason, remaining=int(remaining))
    action = None
    try:
        frames=out/'steps'/f'{step:04d}'
        head=cv2.imread(str(frames/'cam_head.png'))
        wrist=cv2.imread(str(frames/f'cam_{arm}_wrist.png'))
        import numpy as np
        ok, png=cv2.imencode('.png',np.hstack([head,wrist]))
        if not ok: raise ValueError('RGB missing')
        prompt=(f'Left panel head RGB; right panel active wrist RGB after a failed grasp. Target: {label}. '
                f'{remaining} motion steps remain. Select a regrasp for the visible target. Output only JSON '
                '{"turn":90}, {"turn":45}, {"turn":0} or {"turn":"stop"}. Degrees rotate the jaws relative '
                'to their failed orientation. For a thin stroke try closing across a broader section, '
                'for an empty grasp of a round disc change the approach axis. Stop if target is absent.')
        record.update(sha256=hashlib.sha256(png).hexdigest(),prompt=prompt)
        reply=landmarks(png,prompt)
        record['response']=reply
        choice=reply.get('turn')
        if choice=='stop' or type(choice) is int and choice in (0,45,90):action=choice
    except Exception as exc:
        record['error']=str(exc)[:400]
    record['action']=action
    (out/f'grip_recovery_{step:04d}.json').write_text(json.dumps(record,indent=2))
    return action

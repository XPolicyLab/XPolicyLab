"""Native inclusive xyxy regions and pixel-centred zooms for both Twin roles."""
from io import BytesIO
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from twin_rua.services.environment.input_errors import InputRejected

BOX = dict(type='array', items=dict(type='integer', minimum=0), minItems=4, maxItems=4)


def polygon_mask(points, camera):
    h, w = camera['image_size']
    p = np.asarray(points)
    if p.ndim != 2 or p.shape[1] != 2 or not 3 <= len(p) <= 128 or p.dtype.kind not in 'iu':
        raise InputRejected('Use 3–128 ordered integer [u,v] pairs.')
    if (p < 0).any() or (p >= [w, h]).any():
        raise InputRejected(f'Use native pixels inside {w}x{h}.')
    p = p.astype(np.int64)
    if np.array_equal(p[0], p[-1]):
        p = p[:-1]
    q = np.roll(p, -1, axis=0)
    x, y = p.T
    dx, dy = (q - p).T
    if len(np.unique(p, axis=0)) != len(p) or abs(x @ dy - y @ dx) < 4:
        raise InputRejected('Trace distinct boundary points enclosing at least 2 px².')
    # Non-neighbouring segments intersect iff both straddle and bounds overlap.
    side = np.sign(dx[:, None] * (y-y[:, None]) - dy[:, None] * (x-x[:, None]))
    spans = side * np.roll(side, -1, axis=1) <= 0
    bounds = (np.minimum(p, q)[:, None] <= np.maximum(p, q)).all(axis=2)
    hits = bounds & spans & bounds.T & spans.T
    hits[0, -1] = False
    if np.triu(hits, 2).any():
        raise InputRejected('Crossing edges. Walk once around the exterior in order.')
    image = Image.new('1', (w, h))
    ImageDraw.Draw(image).polygon(list(map(tuple, p.tolist())), fill=1)
    return np.asarray(image, bool)


def bounds(mask):
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()), int(y.max())]


def region(box, camera, pad_ratio=0, min_pad_px=0, *, clamp=False):
    h, w = camera['image_size']
    if len(box) != 4 or any(type(n) is not int for n in box):
        raise InputRejected('Use four integer native pixels [u0,v0,u1,v1].')
    if clamp:
        box = np.clip(box, 0, [w-1,h-1,w-1,h-1]).tolist()
    x, y, u, v = box
    if not (0 <= x <= u < w and 0 <= y <= v < h):
        raise InputRejected(f'Use ordered native xyxy pixels inside {w}x{h}.')
    a, b = (max(min_pad_px, round(n * pad_ratio)) for n in (u-x+1, v-y+1))
    return [max(0, x-a), max(0, y-b), min(w-1, u+a), min(h-1, v+b)]


def centered(point, side, camera):
    h, w = camera['image_size']
    y, x = point
    r = side // 2
    return [max(0,x-r), max(0,y-r), min(w-1,x+r-1), min(h-1,y+r-1)]


def _crop(data, box, limit=640):
    x, y, u, v = box
    image = Image.open(BytesIO(data)).convert('RGB').crop((x, y, u+1, v+1))
    scale = min(4, limit / max(image.size))
    size = tuple(max(1, round(n*scale)) for n in image.size)
    sx, sy = size[0]/image.width, size[1]/image.height
    def xy(a, b):
        return int((a-x+.5)*sx), int((b-y+.5)*sy)
    return image.resize(size, Image.Resampling.LANCZOS), xy


def _png(image):
    buf = BytesIO()
    image.save(buf, 'PNG')
    return buf.getvalue()


class Zoom(NamedTuple):
    mask: np.ndarray | None
    score: float | None
    status: str
    crop_box_xyxy: list[int]
    source: str


def zoom_segment(sam, rgb_bytes, camera, *, box=None, point=None, prompt=None, min_score=0.,
                 pad_ratio=.35, min_pad_px=24, target_max_dim=640):
    from .reconstruct import segment_detail
    h, w = camera['image_size']
    if box is None:
        box = centered(point if point is not None else [h//2, w//2], 96, camera)
    crop = region(box, camera, pad_ratio, min_pad_px, clamp=True)
    x, y, u, v = crop
    image, xy = _crop(rgb_bytes, crop, min(target_max_dim, 640))
    data = _png(image)
    if point is None and not prompt:
        a, b, c, d = region(box, camera, clamp=True)
        point = [(b+d)//2, (a+c)//2]
    if point is not None:
        if not (x <= point[1] <= u and y <= point[0] <= v):
            raise InputRejected('Pick a point inside the crop.')
        mask, score, status = segment_detail(sam, data, point=xy(*point[::-1])[::-1], min_score=min_score)
        source = 'sam3_zoom_point'
    if point is None or status != 'matched' and prompt:
        mask, score, status = segment_detail(sam, data, prompt=prompt, min_score=min_score)
        source = 'sam3_zoom_text'
    if mask is not None:
        native = np.zeros((h, w), bool)
        native[y:v+1, x:u+1] = Image.fromarray(mask).resize((u-x+1,v-y+1), Image.Resampling.NEAREST)
        mask = native
    return Zoom(mask, score, status, crop, source)


def zoom_overlay_png(rgb_bytes, crop_box, *, agent_box=None, agent_poly=None, sam_mask=None, point=None):
    image, xy = _crop(rgb_bytes, crop_box)
    draw = ImageDraw.Draw(image)
    x, y, u, v = crop_box
    w, h = image.size
    if agent_box:
        draw.rectangle([xy(*agent_box[:2]), xy(*agent_box[2:])], outline='lime', width=2)
    if agent_poly:
        draw.polygon([xy(*p) for p in agent_poly], outline='lime', width=2)
    if sam_mask is not None:
        mask = np.asarray(Image.fromarray(sam_mask[y:v+1, x:u+1]).resize(image.size, Image.Resampling.NEAREST), bool)
        image.paste('cyan', mask=Image.fromarray(mask & ~binary_erosion(mask, iterations=2)))
    if point is not None:
        a, b = xy(*point[::-1])
        draw.line((a-7,b,a+7,b), 'red', 2)
        draw.line((a,b-7,a,b+7), 'red', 2)
    for start, end, dim, axis in ((x,u,w,0),(y,v,h,1)):
        step = max(1, int(np.ceil((end-start+1)*48/dim)))
        for i in range(start+step//2, end+1, step):
            t = xy(i,i)[axis]
            for edge, sign in ((0,1), ((w if axis else h)-1,-1)):
                def tick(d):
                    return (edge+sign*d, t) if axis else (t, edge+sign*d)
                draw.line([tick(0),tick(4)], 'white')
                draw.text(tick(11 if not axis else 17), str(i), 'white', anchor='mm', stroke_width=1, stroke_fill='black')
    return _png(image)

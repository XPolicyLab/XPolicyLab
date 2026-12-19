import sys
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.spatial import ConvexHull

PIECES = {"base_link": 6, "link1": 8, "link2": 24, "link3": 20, "link4": 10, "link5": 8, "link6": 16,
          "link7": 6, "link8": 6, "camera_base": 4, "camera": 2}
VISUAL_RPY = {"camera": (0.0, 0.0, -np.pi / 2)}
MAX_VERTICES = 64


def rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def load(path):
    import trimesh
    m = trimesh.load(path, force="mesh")
    return np.asarray(m.vertices, float), np.asarray(m.faces), np.asarray(m.area_faces, float)


def pieces(vertices, faces, areas, k, seed=0):
    tri = vertices[faces]
    centroids = tri.mean(1)
    reps = np.maximum(1, np.round(areas / areas.sum() * 20000)).astype(int)
    _, labels = kmeans2(np.repeat(centroids, reps, 0), k, minit="++", seed=seed)
    centres = np.array([np.repeat(centroids, reps, 0)[labels == i].mean(0) for i in range(k) if (labels == i).any()])
    owner = np.argmin(((centroids[:, None] - centres[None]) ** 2).sum(-1), 1)
    out = []
    for i in range(len(centres)):
        pts = np.unique(tri[owner == i].reshape(-1, 3), axis=0)
        if len(pts) < 4:
            continue
        try:
            pts = pts[ConvexHull(pts).vertices]
        except Exception:
            pass
        out.append(farthest(pts, MAX_VERTICES))
    return out


def farthest(pts, n):
    if len(pts) <= n:
        return pts
    take = [int(np.argmax(np.linalg.norm(pts - pts.mean(0), axis=1)))]
    d = np.linalg.norm(pts - pts[take[0]], axis=1)
    while len(take) < n:
        take.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(pts - pts[take[-1]], axis=1))
    return pts[take]


def main(x5):
    x5 = Path(x5)
    data = {}
    for link, k in PIECES.items():
        name = f"{link}.STL" if (x5 / "meshes" / f"{link}.STL").exists() else f"{link}.glb"
        v, f, a = load(x5 / "meshes" / name)
        if link in VISUAL_RPY:
            v = v @ rpy_matrix(*VISUAL_RPY[link]).T
        ps = pieces(v, f, a, k)
        data[f"{link}_verts"] = np.concatenate(ps).astype(np.float32)
        data[f"{link}_splits"] = np.cumsum([len(p) for p in ps])[:-1]
        print(f"{link}: {len(f)} faces -> {len(ps)} pieces, {len(data[f'{link}_verts'])} vertices")
    out = Path(__file__).with_name("pieces.npz")
    np.savez_compressed(out, **data)
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main(sys.argv[1])

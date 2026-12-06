"""Sheet of the head-camera frames recorded during a wait (watch_every_steps)."""
import cv2
import numpy as np


def sheet(frames, columns=4, tile=(320, 240)):
    tiles = []
    for step, rgb in frames:
        t = cv2.resize(np.ascontiguousarray(rgb), tile, interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (118, 22), (0, 0, 0), -1)
        cv2.putText(t, f'step {int(step)}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(t)
    rows = []
    for i in range(0, len(tiles), columns):
        row = tiles[i:i + columns]
        row += [np.zeros_like(tiles[0])] * (columns - len(row)) if i else []
        rows.append(np.concatenate(row, axis=1))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]
    return np.concatenate(rows, axis=0)

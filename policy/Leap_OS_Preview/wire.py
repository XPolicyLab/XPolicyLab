"""Arrays as plain bytes between XPolicyLab's venv and the skills server's: their numpy versions cannot read each other's pickles."""

import numpy as np


def pack(x):
    if isinstance(x, np.ndarray):
        return {"__nd__": (x.tobytes(), x.shape, str(x.dtype))}
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: pack(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [pack(v) for v in x]
    return x


def unpack(x):
    if isinstance(x, dict):
        if "__nd__" in x:
            data, shape, dtype = x["__nd__"]
            return np.frombuffer(data, dtype=dtype).reshape(shape).copy()
        return {k: unpack(v) for k, v in x.items()}
    if isinstance(x, list):
        return [unpack(v) for v in x]
    return x

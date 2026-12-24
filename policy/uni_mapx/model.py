"""Policy-side entry point. The pinned runtime implements XPolicyLab's ModelTemplate."""

import numpy as np

from XPolicyLab.utils.process_data import get_robot_state_schema
from uni_mapx.model import Model as UniMapX


class Model(UniMapX):
    """Use the benchmark's joint schema for the debug and terminal hold commands."""

    def _extract_hold_action(self, obs):
        schema = get_robot_state_schema("joint", self.dims)
        return {
            key: np.asarray(obs["state"][key], dtype=np.float32).reshape(width).copy()
            for key, width in schema.items()
        }

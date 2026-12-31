from mevoy_wam.robotwin.policy import RoboTwinPolicy


class Model(RoboTwinPolicy):
    variant = "Mutual"

    def __init__(self, model_cfg):
        if model_cfg.get("bench_name") != "RoboTwin":
            raise ValueError("This adapter requires bench_name=RoboTwin")
        super().__init__(model_cfg)

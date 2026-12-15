from mevoy_wam.robodojo.policy import RoboDojoPolicy


class Model(RoboDojoPolicy):
    variant = "Mutual"

    def __init__(self, model_cfg):
        if model_cfg.get("bench_name") != "RoboDojo":
            raise ValueError("This adapter requires bench_name=RoboDojo")
        super().__init__(model_cfg)

# GigaBrain-0.8-WAM inference code

Inference-only source used by `policy/GigaBrain_08_WAM`. `install.sh` installs `requirements-inference.txt`;
the adapter adds `src/` to `sys.path` and loads `world_action_model.models.robodojo_adapter.RoboDojoModel`.

- `src/world_action_model/`: model (video/action transformer, views, history readers, action tokens),
  flow-matching sampler, RoboDojo adapter, contact latch and policy-side IK.
- `src/wan/`: Wan2.2 VAE and text encoder modules.
- `configs/`: serving profile `robodojo_eval.yaml`, runtime and model defaults, X5 robot files.

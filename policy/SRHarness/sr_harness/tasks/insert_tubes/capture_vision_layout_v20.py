import copy, json, os, sys
from pathlib import Path

repo = Path.cwd()
code_dir = Path(__file__).parent
out = Path(os.environ["VISION_OUT_DIR"])
out.mkdir(parents=True, exist_ok=True)
layout = json.loads(Path(os.environ["VISION_LAYOUT_JSON"]).read_text())
src = repo / "src/eval_client/main.py"
s = src.read_text()

needle = '    print("[Eval] evaluation client ready", flush=True)'
assert s.count(needle) == 1
s = s.replace(needle, needle + """
    env.env_seeds = env.seed_manager.get_seeds(max_count=1)
    env.seed_manager.get_seed_scene_info = lambda seed: __import__('copy').deepcopy(PREVIEW_LAYOUT)
    env.reset(seed=env.env_seeds)
    env.obs_manager.render_for_capture()
    from XPolicyLab.utils.process_data import decode_image_bit
    exec((CODE_DIR / 'grasp_steps_vision_v20.py').read_text(), dict(globals(), env=env, decode_image_bit=decode_image_bit))
    import json
    rm = env.reward_manager
    eval_checks = []
    for i in range(3):
        label = f'tube{i}'
        eval_checks.append({
            'tube': label,
            'in_rack': bool(rm.call_func_parser(rm.is_A_in_B(label_A=label, label_B='slot'), 0)),
            'depth_ok': bool(rm.call_func_parser(rm.is_A_depth_in_B(label_A=label, label_B='slot', z_threshold=0.045), 0)),
            'upright': bool(rm.call_func_parser(rm.is_axis_up(label=label, axis=[0, 1, 0], threshold=30), 0)),
        })
    (PREVIEW_DIR / 'vision_eval.json').write_text(json.dumps(eval_checks, indent=2))
    print('VISION_EVAL', json.dumps(eval_checks), flush=True)
    env.close()
    simulation_app.close()
    return
""", 1)

needle2 = '    env = _call_with_timeout(\n        "creating evaluation client"'
assert s.count(needle2) == 1
s = s.replace(needle2, """    import src.eval_client.eval_env as preview_module
    class CaptureOnlyClient:
        def __init__(self, **kwargs): pass
        def call(self, func_name):
            assert func_name == "reset"
    preview_module.WsModelClient = CaptureOnlyClient
""" + needle2, 1)

sys.argv[0] = str(src)
exec(compile(s, str(src), "exec"), {"__name__": "__main__", "__file__": str(src), "CODE_DIR": code_dir, "PREVIEW_DIR": out, "PREVIEW_LAYOUT": layout})

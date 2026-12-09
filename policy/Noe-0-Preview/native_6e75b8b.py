"""NOE websocket bridge for RoboTwin 6e75b8b's native policy callbacks."""
import hashlib
import torch
import numpy as np
from client_server.ws import WsModelClient

def get_model(args):
    return WsModelClient(url=f"ws://{args['host']}:{args['port']}", evaluation_id="noe-native", trial_id=args["task_name"], action_case_id="rollout")

def reset_model(client):
    client.call(func_name="reset")
    client.noe_chunk_index = 0

def eval(env, client, observation):
    pose = observation["endpose"]
    vision = observation["observation"]
    state = {}
    for side in ("left", "right"):
        state[f"{side}_ee_pose"] = np.asarray(pose[f"{side}_endpose"], dtype=np.float32)
        state[f"{side}_ee_joint_state"] = np.asarray([pose[f"{side}_gripper"]], dtype=np.float32).reshape(1)
    obs = {"instruction": env.get_instruction(), "state": state, "vision": {
        dst: {"color": np.ascontiguousarray(vision[src]["rgb"])} for src, dst in
        (("head_camera","cam_head"),("left_camera","cam_left_wrist"),("right_camera","cam_right_wrist"))}}
    # The old RoboTwin task seeds torch from setup_demo(seed=...) in this process.
    episode_seed = torch.initial_seed()
    stream = f"0:{episode_seed}:{client.noe_chunk_index}".encode("ascii")
    obs["seed"] = int.from_bytes(hashlib.sha256(stream).digest()[:4], "big") & 0x7fffffff
    if client.noe_chunk_index == 0:
        print(f"NOE_POLICY_SEED episode={episode_seed} first_noise={obs['seed']}", flush=True)
    client.noe_chunk_index += 1
    client.call(func_name="update_obs", obs=obs)
    chunk = client.call(func_name="get_action")
    if not chunk:
        raise ValueError("Empty NOE action chunk")
    for action in chunk:
        keys = ("left_ee_pose","left_ee_joint_state","right_ee_pose","right_ee_joint_state")
        components = [np.asarray(action[k], dtype=np.float32).reshape(-1) for k in keys]
        if [len(x) for x in components] != [7,1,7,1]:
            raise ValueError("Unexpected EEF16 layout")
        flat = np.concatenate(components)
        if not np.isfinite(flat).all():
            raise ValueError("Non-finite EEF action")
        # The submitted server validates quaternions; the simulator bridge unitizes once.
        for offset in (3, 11):
            quat = flat[offset:offset+4]
            norm = np.linalg.norm(quat)
            if not np.isfinite(norm) or norm < 1e-8:
                raise ValueError("Invalid quaternion")
            quat /= norm
        env.take_action(flat, action_type="ee")
        if env.test_num == 0 and env.take_action_cnt == 1:
            print("NOE_NATIVE_FIRST_ACTION", flush=True)
        if env.eval_success or env.take_action_cnt >= env.step_lim:
            break

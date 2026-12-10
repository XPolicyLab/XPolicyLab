# Architecture

KnowinAgent separates host-side robot control and perception from an isolated coding agent communicating strictly over stdio MCP + a host Unix domain socket.

## Execution Layers

1. **Official Evaluator & Standard RPC Boundary (`deploy.py`, `model.py`, `runtime/knowin_agent/backends/robodojo/rpc.py`, `official.py`)**
   - `deploy.py` matches `policy/demo_policy/deploy.py` directly: calls `model_client.call(func_name="reset")`, streams observations through `model_client.call(func_name="update_obs", obs=obs)`, requests action chunks via `model_client.call(func_name="get_action")`, validates every chunk with `validate_action_chunk(actions, TASK_ENV)`, and interacts with `TASK_ENV` strictly through `is_episode_end()`, `get_obs()`, and `take_action()`.
   - `model.py` hosts the per-episode agent worker over `RpcRoboDojoBackend`, returning 1-step joint action chunks (with 1-tick locked joint-hold keepalive ticks if reasoning exceeds `KNOWIN_AGENT_WS_KEEPALIVE_S`, default `90 s`, safely under the `120 s` WebSocket request timeout).
   - Strict field allowlist over `get_obs()`: RGB frames (`cam_head`, `cam_left`, `cam_right`), joint/EE proprioception, optional explicit `camera_calibration`, and `extra_info["detailed_instruction"]` (single text channel). Never reads step limits, internal step counters, or internal evaluator flags.
   - Online `t=0` proprioceptive arm-base calibration (`T_world_base = T_world_ee @ inv(FK_base(q))`).
   - Exact USD square-pixel head optics (`fx = fy = 288.13254096884566` for 640x480) and kinematic wrist camera extrinsics (`runtime/knowin_agent/backends/robodojo/rig_constants.json`), used only as a static hardware fallback derived from public RoboDojo config/URDF files when `TASK_ENV.get_obs()` omits `camera_calibration` (`intrinsic_matrix: false, extrinsic_matrix: false` in `arx_x5.yml`; disclosed per RoboDojo issue #102 Q9).
   - Evaluator termination is surfaced neutrally as `"episode_ended"`. `reset()` is disabled on the backend.

2. **Kinematics, Collision & Control (`runtime/knowin_agent/robot_model/`, `runtime/knowin_agent/runtime/`)**
   - Singularity-free `SE(3)` operations (`so3_log`, `so3_exp`, `rot_slerp`) with Shepperd quaternion branch selection and exact `pi`-radian axis extraction.
   - Public ARX X5 URDF forward kinematics, damped least-squares analytical Jacobian IK with support-surface clip diagnostics, flush fingertip clearance, and exact 6-link bimanual capsule clearance checking across time-synchronized trajectories.
   - Automatic two-segment elevated clear-arc fallback when straight joint interpolation dips below endpoints.
   - Derivative-aware stall monitoring, calibrated thin-object grasp retention, and concurrent dual-arm motion and synchronized dual-arm gripper actuation (`max(arm_steps)` plus explicit release/lift reserves).

3. **3D Perception & Visual Verification (`runtime/knowin_agent/perception/`)**
   - Calibrated multi-view stereo triangulation (pre-filtered high-gradient texture sampling, epipolar ZNCC, bidirectional geometric check) fused with clutter-safe support-plane calibration and planar contour landmarks (`outline_landmarks`).
   - Three-tier MoGe-3 calibration: multi-view stereo affine/scale fit, head-to-wrist Z-buffer transfer, and calibrated support-plane scaling; falls back cleanly to pure RGB stereo + table ray intersection when depth is disabled.
   - Exact Euclidean inward polygon containment (`points_in_convex_hull`) and honest visibility reporting (`inspect_cavity`).
   - Zero-oracle visual comparison (`compare_with_demo_goal`) pairing live head/wrist views side-by-side with the optional official preview video's final frame (`t=100%`).

4. **Sandboxed Program Execution & Episode-Local Skill Synthesis (`runtime/knowin_agent/program/`)**
   - General robotics SDK (geometry, kinematics, motion, contact, perception, and tracking primitives) executed inside an AST-restricted sandbox.
   - Episode-local parameterized skill compiler (`synthesize_episode_skill`, `run_skill`): enforces parameterized interfaces (blocking hardcoded 3D coordinates while permitting unit axis/direction vectors), logs full source code to host-private `private/episode_skills_trace.jsonl`, and wipes all synthesized skills on episode exit.

5. **Containment & Host Supervision (`runtime/knowin_agent/bridge/`)**
   - Single-threaded episode dispatch queue serializing SDK tool execution over `RpcRoboDojoBackend` while the policy server streams observations and actions over XPolicyLab WebSocket RPC.
   - Read-only `--internal` Docker container mounting only a staged 3-file MCP client bundle, an isolated episode workspace, and a strict allowlisted `CODEX_HOME`.
   - Domain-allowlisted HTTP CONNECT proxy supporting both direct `:443` and upstream proxies. The default allowlist is `api.openai.com`, `auth.openai.com`, `chatgpt.com`, `ab.chatgpt.com`, `wham.chatgpt.com`. `isolation.allowed_hosts` replaces it; the submitted configuration sets it to `omni-gw.local:18765`, the loopback OmniRouters gateway (`services/omni_imgwin_gw.py`), which is then the only reachable authority.
   - Byte-offset incremental Codex log supervision with immediate fresh-thread breakpoint failover on dead-thread errors.

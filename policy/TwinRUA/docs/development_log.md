# TwinRUA development and evaluation log

## Release identity

RoboDojo Agent Track v1 uses the XPolicyLab WebSocket adapter in [policy/TwinRUA](../). The embedded `twin-rua 0.2.0` source comes from commit `25d8b5e8237826831f40bc55b1e299b45d54c6a6`. The reported **62.65%** applies only to that frozen baseline. The submitted XPolicyLab revision has its own Git identity.

## Engineering history

| Stage | Development work | Behavior in this submission |
| --- | --- | --- |
| v0.1 · November 2026 | Separated the Operator from scene maintenance | The Operator requests actions. The Maintainer proposes updates to an episode-local object inventory using calibrated RGB and arm state. |
| v0.2 · December 2026 | Developed robot-only kinematics, collision checks and general gripper primitives | The WebSocket backend uses public ARX-X5 geometry, local IK and FCL. Motion tools include move, grasp, release, hold and press. |
| v0.3 · December 2026 | Added multi-view fitting, tracking and wrist alignment | Local SAM3 supplies segmentation for official evaluation. The Twin uses calibrated geometry, robot masks and visual co-motion evidence. |
| v0.4 · December 2026 | Added independent visual review and provider integration | The Visual Critic starts each request without conversation history. State audits can use focused Twin projections. Completion review uses the instruction and RGB evidence. |
| v0.5 · December 2026 | Integrated single-environment XPolicyLab evaluation | The policy server runs an episode-specific planner. The client polls while it reasons and holds validated joint targets after the action stream closes. |

The agent consumes observations directly. There is no demonstration conversion, policy training or task-specific fine-tuning. The [submission disclosure](submission_compliance.md) records the task text boundary, model settings, tools and assets.

## Changes for the embedded release

- Embedded the runtime, MIT license and both copies of the skills in [runtime/](../runtime/). The installer uses this source by default. Only the runtime distribution is included. The standalone development tree and its test harness are excluded.
- Removed instruction supplements and their loader. Retained the compatibility flag `--no-include-extra-task-requirements`. The system and user templates and the 19 Markdown skill files are unchanged.
- Added the [Landlock launcher](../runtime/twin_rua/agents/codex/landlock_exec.py) for the Operator and Maintainer. Both app-servers inherit their own filesystem and TCP policy at startup.
- Matched the Maintainer's existing `none` reasoning setting in the launcher. Removed cross-provider key fallback. The policy resolves `TWIN_RUA_API_KEY`, `DEEPSEEK_API_KEY`, then `TWIN_RUA_API_KEY_FILE`.
- Pinned the direct SAM3 download to `3c879f39826c281e95690f02c7821c4de09afae7`. Official evaluation requires local SAM3. Running with `sam3_url: null` and no environment endpoint is degraded and unvalidated.
- Restored the shared simulator launcher and both root READMEs to XPolicyLab base revision `4973a1a`. The v1 release keeps the adapter, runtime and submission documents entirely under `policy/TwinRUA/`.
- After embedding, updated two general skills to prefer native `twin_query` push and transform planning and to back-project tight-clearance or custom staging poses onto live RGB with `overlay_poses` and `overlay_xyz_m` or `overlay_direction=true` before descending.

## Operator shell fix

At `2d430cf`, startup succeeded but `exec_command` failed before Python ran. With Ubuntu 24.04's unprivileged user namespace restrictions, Bubblewrap in `codex-cli 0.147.0` reported `loopback: Failed RTM_NEWADDR: Operation not permitted`. The CLI's legacy Landlock mode rejected the permission profile.

Both the Operator and Maintainer now use `Sandbox.full_access` inside separate app-servers confined by `landlock_exec`. The Operator's shells and Python processes inherit Landlock. The Maintainer needs this SDK setting because `codex-cli 0.147.0` declines non-read-only `twin_writer` MCP calls when the SDK's read-only sandbox is combined with `ApprovalMode.deny_all`. The Maintainer keeps `ApprovalMode.deny_all`, `features.shell_tool=false`, `features.view_image=false` and `web_search="disabled"`. Landlock restricts its episode writes to `maintainer-home/` only.

The planner starts in `work/`. The Operator reads the two instruction files, public session artifacts, images, tool receipts and robot resources. Its writable paths include `work/`, session scratch, Codex state and isolated XDG directories. `TMPDIR` points to `scratch/.tmp/` and `TMPPREFIX` to `scratch/.tmp/zsh` for heredocs. Writable roots receive no execute right. The [access table](submission_compliance.md#codex-process-isolation) lists runtime paths and device permissions.

ABI 4+ denies explicit TCP binds and permits connections only to each role's MCP and gateway ports in RoboDojo. The filter applies to ports across all addresses. ABI 1–3 provide filesystem controls only. On ABI 0 the launcher warns and starts both roles without Landlock or an SDK sandbox. Other setup errors stop launch unless the optional fallback is explicitly enabled.

## Behavioral limits

The WebSocket gripper fields echo targets. A close command cannot prove empty closure. The audit omits jaw aperture when `gripper_opening_measured=False`. The open transit path still permits unloaded motion when the command, derived opening and target are all at least 0.95. Explicit focus UIDs can bring stale rows into a visual audit.

With `RD_BLOCK_LIVE_FINISH=1`, success requests after motion in a live camera episode trigger review. The environment controls termination. A closed stream yields passive hold. The application sends empty trial-end data, and the WebSocket layer adds the trial ID.

## Official evaluation record

No new success rate is claimed. Record the submitted XPolicyLab commit, evaluation dates, observed provider metadata, evaluator summary and rollout archive when the official run is available.

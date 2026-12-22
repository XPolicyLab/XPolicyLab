# TwinRUA | RoboDojo Agent Track v1 disclosure

TwinRUA is an eval-only general agent for `RoboDojo / arx_x5 / joint` with one environment per WebSocket policy server. The adapter includes the [evaluation runtime](../runtime/) from `twin-rua 0.2.0` at `25d8b5e` with the [documented submission changes](development_log.md). All tasks use the same prompts, skills, model configuration and controller. No training data or learned action checkpoint is required.

## Observation and control boundary

[deploy.py](../deploy.py) calls `TASK_ENV.is_episode_end()`, `get_obs()` and `take_action()` in the single-environment loop. For hold validation it reads public joint counts from `robot_list` where available, otherwise from `get_robot_action_dim_info("arx_x5")`. The policy process has no `TASK_ENV` handle.

The server decodes RGB. [model.py](../model.py) passes the instruction, detailed instruction, selected arm and gripper fields, RGB and camera metadata to [ws_backend.py](../ws_backend.py). The backend uses head and wrist images without simulator depth. It checks incoming intrinsics and falls back to static calibration. The head mount is fixed. Wrist optical poses use the link6 pose or forward kinematics from the measured joints. The backend uses public robot geometry, URDF inverse kinematics and FCL collision checks.

**Gripper limitation.** The WebSocket `*_ee_joint_state` echoes a command. The backend reports `gripper_opening_measured=False` and `gripper_opening_m=None`. Measured closure checks fail closed, hold evidence can be unknown and `visual_audit` omits measured and normalized jaw aperture. The [transit check](../runtime/twin_rua/integrations/robodojo/environment/safe_path.py) still treats open-command transit as unloaded when the current command, command-derived opening and requested target are all `>= 0.95`. A close command alone cannot establish empty pad contact.

## Official instructions and prompt audit

The planner always receives task ID `robodojo_episode`. The backend trims `obs["instruction"]` and `obs["extra_info"]["detailed_instruction"]`, joining the two with a blank line. A missing short instruction falls back to the detailed text, then to `Complete the manipulation task.`. Missing detail repeats the short instruction.

[system.md](../runtime/twin_rua/resources/prompts/robodojo/system.md) and [user.md](../runtime/twin_rua/resources/prompts/robodojo/user.md) provide the RoboDojo templates. Instruction supplements and their loader were removed entirely from the embedded distribution. The CLI defaults to `include_extra_task_requirements=False` and accepts `--no-include-extra-task-requirements` for compatibility.

With `TWIN_RUA_OFFICIAL_ONLY=1` and `TWIN_RUA_TWIN_AUDIT=1`, the [startup audit](../runtime/twin_rua/integrations/robodojo/official_prompt.py) checks the episode identity and the instruction supplied through the adapter. It verifies the task prefix, exact combined instruction, public state structure, instruction-only state metadata and robot reference section. The environment descriptor must match the native description with `max_episode_steps` removed. Twin mode requires `list_skills` and `read_skill`, forbids `write_skill` and requires `twin_query`. The effective prompt must equal the assembled system and user text joined by a blank line and contain none of the denied strings. A failed check stops SDK startup.

## Roles, tools and skills

**Operator.** The planner starts in the episode's `work/` directory. The Operator uses `exec_command` for local Python geometry under the [process restrictions](#codex-process-isolation) below. Web search, skill writing and multi-agent features are disabled. The host runs the provider and service gateways separately.

The 17 TwinRUA tools are separate from `exec_command`.

| Purpose | Tools |
| --- | --- |
| Scene observations and localization | `view_env_state`, `capture_scene`, `locate` |
| Twin queries and identity | `twin_query`, `twin_restore_asset`, `twin_resolve_identity` |
| Wrist geometry and visual review | `wrist_view_orientation`, `wrist_align`, `visual_audit` |
| Control and episode review | `move`, `grasp`, `release`, `hold`, `press`, `finish` |
| Read-only skills | `list_skills`, `read_skill` |

**Twin Maintainer.** The ephemeral Codex thread uses `Sandbox.full_access` and `ApprovalMode.deny_all` inside an app-server confined by [`landlock_exec`](../runtime/twin_rua/agents/codex/landlock_exec.py). The Maintainer sets `features.shell_tool=false`, `features.view_image=false` and `web_search="disabled"`. Landlock restricts its episode writes to `maintainer-home/`.

The Maintainer receives the current exposure and changed instances. Its eight `twin_writer` MCP tools are `inspect_zoom`, `declare_objects`, `mark_missing`, `propose_identity`, `set_shape_template`, `set_support`, `mark_held` and `mark_released`. The host validates declarations before updating the scene.

**Skill inventory.** [skills/](../runtime/skills/) and [packaged skills](../runtime/twin_rua/resources/skills/) contain identical copies of 19 general Markdown files with no task-specific IDs.

## Codex process isolation

The [launcher](../runtime/twin_rua/agents/codex/landlock_exec.py) sets `no_new_privs` and applies Linux Landlock before executing each `codex app-server`. Children inherit the restrictions across fork and exec. Both roles use `Sandbox.full_access` with `ApprovalMode.deny_all` inside their respective app-servers.

For the Operator, this avoids a Bubblewrap loopback configuration failure on Ubuntu 24.04 hosts that restrict unprivileged user namespaces. For the Maintainer, `codex-cli 0.147.0` declines non-read-only `twin_writer` MCP calls when the SDK's read-only sandbox is combined with `ApprovalMode.deny_all`. Using `Sandbox.full_access` allows those calls while Landlock enforces the access rules below.

| Access | Operator and Maintainer | Operator additions | Maintainer additions |
| --- | --- | --- | --- |
| Read and execute | `/usr`, `/bin`, `/sbin`, `/lib`, `/lib64`, Python prefixes and libraries, site packages, Codex binary and bundled runtime, `twin_rua`, existing `LD_LIBRARY_PATH` directories | Agent Python bin directory and its prefix | None |
| Read only | `/etc`, `/proc`, `/sys`, `/dev`, resolved `/etc/resolv.conf` and its parent, resolved `/etc/localtime` | `codex_base_instructions.md`, `codex_user_input.md`, session `artifacts/`, `images/`, `tool-receipts/` and existing `robot_resources.json` | None |
| Read and write without direct execution | `/dev/null`, `/dev/tty`, `/dev/ptmx`, `/dev/pts` | `work/`, session `scratch/`, `CODEX_HOME`, XDG cache, config and data directories inside the isolated episode home, `/dev/shm` | `maintainer-home/` |
| TCP connect on ABI 4+ | No TCP bind rules | Operator MCP and model gateway ports | Writer MCP and Maintainer gateway ports |

The Operator receives no general access to the session root, `twin/`, `exchanges/`, the environment service's `env/`, `agent.log` or `maintainer-home/`. The launcher resolves symlinks and skips absent paths. It rejects overlap between writable and executable roots. Writable files can still be read by an allowed interpreter. The rules leave device ioctls available. Cross-directory rename support starts at ABI 2 and truncate restrictions at ABI 3.

Both the Operator app-server and its commands use session `scratch/.tmp/` for `TMPDIR`, `TMP` and `TEMP`, with `TMPPREFIX` set to `scratch/.tmp/zsh` and `MPLCONFIGDIR` to `scratch/.tmp/matplotlib`. Without a session directory, `.tmp/` lives under the working directory. The launcher adds no general write grant for `/tmp`.

[Landlock TCP rules](https://docs.kernel.org/userspace-api/landlock.html#network-flags) deny explicit TCP binds and restrict destination ports on ABI 4 and later. RoboDojo uses two ephemeral loopback ports per role, leaving 80 and 443 blocked. Other addresses on allowed ports remain reachable. This policy does not filter UDP or Unix sockets. Outside RoboDojo, an explicit model URL supplies its port or the scheme default (HTTP 80, HTTPS 443). Without a model endpoint the Operator allows 443 alongside MCP.

ABI 1–3 have no TCP controls. On ABI 0 the launcher warns on stderr and starts without Landlock, leaving both roles without an SDK sandbox as well. Other setup failures stop launch unless `TWIN_RUA_LANDLOCK_OPTIONAL=1` allows an unconfined launch with a warning.

## Model requests

The submission uses `deepseek-flash` for all three roles through `deepseek.chat_completions` at `https://api.deepseek.com/chat/completions`. The model name is a provider-managed alias. A fixed provider snapshot cannot be inferred from that name. The policy server checks `TWIN_RUA_API_KEY` → `DEEPSEEK_API_KEY` → `TWIN_RUA_API_KEY_FILE`. It does not use `OPENAI_API_KEY` as a fallback.

| Role | Reasoning and output | Request behavior | Timeout and retries |
| --- | --- | --- | --- |
| Operator | `max` → `reasoning_effort="high"`, thinking enabled, `max_tokens=65536` | `stream=true`, `tool_choice="auto"`, `parallel_tool_calls=true` | 600 s, up to 2 provider retries |
| Twin Maintainer | `none`, thinking disabled, `max_tokens=65536` | `stream=true`, `tool_choice="auto"`, `parallel_tool_calls=true`, eight writer tools | 150 s, up to 1 provider retry |
| Visual Critic | `none`, thinking disabled, `max_output_tokens=2048` | `stream=false`, `store=false` in the Responses request, no tool calls | 120 s budget, no transport retries, at most one retry for invalid output when time permits |

These are normal generation settings. The [DeepSeek adapter](../runtime/twin_rua/provider/backends/deepseek/chat_completions.py) omits the reasoning effort field when thinking is disabled and requests usage on streams. Sampling parameters `temperature` and `top_p` use provider defaults. The [Chat conversion](../runtime/twin_rua/provider/conversions/responses_chat.py) maps the Critic's output limit to `max_tokens=2048` and omits the Responses-only `store` field. Model parallel tool calls and robot execution scheduling are separate. The Operator uses the direct tool profile, immediate returns and the identity context policy.

The [Visual Critic](../runtime/twin_rua/services/visual_critic.py) is conversation-stateless per call. Completion review uses the instruction, current RGB and, when available, a fixed-camera before/after crop plate. State audit can include arm state, Twin overlays and focused crops. By default, lost, missing or pose-invalid tracks are filtered. Explicit focus UIDs bypass that filter. State audits have a 16-audit limit per Critic instance and a 2 s cooldown. Completion review is separate. Unavailable or invalid results supply no visual verdict.

Direct Files uploads request a TTL of 14400 s. Files absent from two consecutive image-bearing requests become eligible for pruning. The optional broker requests a TTL of 86400 s. These settings concern uploaded files. The Operator's local exchange archives are controlled by `save_exchanges`. The Maintainer gateway disables exchange saving and records usage. The Critic can log structured results in `visual_critic.jsonl`.

## Assets and execution

Official evaluation uses local SAM3 with gated `facebook/sam3` weights at revision `3c879f39826c281e95690f02c7821c4de09afae7`. With `sam3_url: null` and no `TWIN_RUA_SAM_URL`, segmentation is degraded and task performance is unvalidated. See [installation](../INSTALLATION.md) for direct launch, ARX-X5 assets and sandbox preflight.

Each episode starts a new planner process and local environment service in a UUID-specific directory. The planner timeout defaults to 10800 s. A wait sentinel requests another poll without moving the robot.

- With the default `RD_BLOCK_LIVE_FINISH=1`, a success-only `finish` call after motion with cameras and `ended=false` returns a fresh review. Even an accepting Critic verdict cannot end that live episode. Repeated attempts without physical manipulation may skip redundant Critic review.
- A closed action stream returns `[]`, including on graceful planner timeout. The client validates a hold from the latest observed joints and gripper commands and applies it until `is_episode_end()`. Missing or invalid hold state raises an error.
- The client sends `trial_end` with empty application data (`obs={}`, conceptually `on_trial_end({})`). The WebSocket transport adds the trial ID. The model ignores the payload and receives no application score or verdict. It signals the native end and allows a 15 s planner flush window by default. Reset also closes an active session. Cleanup normally removes episode scratch while keeping the agent records and log.

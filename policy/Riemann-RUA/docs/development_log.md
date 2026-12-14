# riemann-rua-harness — Public Development & Compliance Log

This public log documents the lineage, eval-only isolation, and compliance revisions of the **Riemann-RUA** inference repository (`https://github.com/bl-wang1/Riemann-RUA`) and its self-contained **XPolicyLab** adapter (`policy/Riemann-RUA/`), maintaining a transparent public development and evaluation log.

---

## 1. Lineage & Branch History

| Milestone | Reference | Summary |
| --- | --- | --- |
| **Core Runtime Base** | Apache-2.0 | Core coding-agent loop, Landlock/seccomp Python sandbox, XPolicyLab bridge, and ARX X5 RGB/IK stack. |
| **RoboDojo Clean-Stack Isolation** | `https://github.com/bl-wang1/Riemann-RUA` | Isolated RoboDojo's pure-RGB control/perception stack into `riemann_rua.adapters.robodojo.clean` and aligned `policy/Riemann-RUA/` with official `XPolicyLab`. |
| **Eval-Only 27B Self-Contained Adapter** | `https://github.com/bl-wang1/Riemann-RUA` (current) | Pruned repository strictly to eval-only RoboDojo inference (removed `projects/`, legacy native/oracle runners, unused `core/memory/` path, scripted execution, and non-RoboDojo adapters), configured serving & adapter configs for `Riemann-RUA-27B` at native `640×480` (`max_pixels=327680`), fixed `clean/host.py` `vlm_geom` imports and residual `R0` constants in `rig.py`, packaged `policy/Riemann-RUA/` as a 100% self-contained XPolicyLab PR directory (vendored `runtime/` + local `docs/`), wired `XPolicyLab.utils.checkpoint_resolver`, and sanitized all documentation. |

---

## 2. Compliance Revisions (Eval-Only Release)

### 2.1 Eval-Only Inference Pruning (Sections 2 & 6)
- **Removed Training & Non-RoboDojo Code**: Deleted `projects/` (training & data-synthesis tooling), legacy native/oracle RoboDojo runner (`adapters/robodojo/{backend,graphics,session}.py`, `xpl/{boot,launcher}.py`), unused stubs (`core/{errors,geometry}.py`), scripted execution (`core/models/script.py`), legacy `R0–R3` robot modules (`robot/{host,proxy,state}.py`, `control/{driver,ik,kinematics,mobile}.py`, `perception/{rim,rgb/scene,rgb/segmenter}.py`), and non-RoboDojo adapters/configs/prompts/docs.
- **Runtime Sandboxing (`runtime/src/riemann_rua/core/runtime/{kernel,worker}.py`)**: Pinned `DEFAULT_PROXY` and `PUBLIC_PROXIES` strictly to `riemann_rua.adapters.robodojo.clean.proxy` with Landlock/seccomp confinement exposing only `clean/` and pure static leaf types.
- **Clean Episode Loop (`runtime/src/riemann_rua/harness/episode.py`)**: Removed `ScriptGateway`, `[PEAR Status: ...]`, `"still receiving observations (task NOT complete yet)"`, and premature-finish refusals entirely from this branch.

### 2.2 Self-Contained XPolicyLab Adapter & 27B Serving Alignment (Section 6)
- **Self-Contained Policy Package (`policy/Riemann-RUA/`)**:
  - Vendored the complete eval-only runtime package under `policy/Riemann-RUA/runtime/` (`src/riemann_rua/`, `prompts/robodojo/`, `pyproject.toml`, `LICENSE`, `NOTICE`) and moved submission documentation to `policy/Riemann-RUA/docs/` so `policy/Riemann-RUA/` can be dropped directly into `<XPolicyLab>/policy/Riemann-RUA/` without requiring any external repository clone (unused `runtime/skills/` removed completely).
  - `policy/Riemann-RUA/install.sh` installs official `XPolicyLab` and the local `./runtime[xpolicylab]` package directly.
  - `policy/Riemann-RUA/README.md` follows the `XPolicyLab/CONTRIBUTING.md` header, verbatim pointer paragraph, section order, local `docs/` links, and explicit eval-only declaration.
  - Added [`download_checkpoint.sh`](../download_checkpoint.sh) for Hugging Face checkpoint retrieval (environment-variable auth only, zero hardcoded tokens).
  - `policy/Riemann-RUA/model.py` directly subclasses `XPolicyLab.model_template.ModelTemplate` (zero fallback stubs, zero `parents[123]`, zero image decoding or channel swaps).
  - `policy/Riemann-RUA/eval.sh` and `policy/Riemann-RUA/setup_eval_env_client.sh` follow stock XPolicyLab 10-argument conventions.
  - `policy/Riemann-RUA/deploy.py` is stdlib-only, interacts with `TASK_ENV` strictly via `is_episode_end()`, `get_obs()`, and `take_action(action)`, sends `{}` to `trial_end`, and passively holds the last observed joint pose on early finish.
- **27B Native `640×480` Serving (`deploy.yml`, `setup_eval_policy_server.sh`, `docs/riemann_rua_27b_serving.md`)**:
  - Configured for `Riemann-RUA-27B` (`BF16`), locking `VLLM_MIN_PIXELS=65536` and `VLLM_MAX_PIXELS=327680` (native `640×480` zero-downscaling), auto-sizing `--tensor-parallel-size` from `policy_gpu_id`, resolving bare checkpoint labels via `XPolicyLab.utils.checkpoint_resolver.resolve_checkpoint_root`, and matching the evaluated client hyperparameters (`temperature=0.0`, `max_tokens=24576`, `context_window_tokens=65536`, `images_max=16`, `images_low=12`, `max_turns=80`, `budget_s=1800.0`, `request_timeout_s=600.0`, `tool_choice=required`, `deduplicate_images=true`, `enable_thinking=true`).

### 2.3 Control, Geometry & Prompt Hygiene (Sections 1, 3, 4, 8)
- **Fixed `clean/host.py` Geometry Import**: Repaired `RobotHost._goto_points()` and `RobotHost._rotate_around_pivot()` to import `riemann_rua.robot.perception.vlm_geom` instead of the removed `clean.vlm_geom` path.
- **Static URDF Constants (`runtime/src/riemann_rua/robot/control/rig.py`)**: Removed all residual `R0` comments, re-fitted base headings, empirical gripper gap curves (`GAP0`/`GAP_PER_UNIT`), and `jammed=0.78`; unified `ROBODOJO` and `CLEAN_ROBODOJO` on exact static ARX X5 URDF constants (`math.pi / 2` base heading, `0.088 m` linear jaw span, `jammed=0.90`).
- **Prompt & Instruction Contract**: Preserved `runtime/prompts/robodojo/01_rules.md`–`06_checking.md` byte-for-byte (SHA-256 `53d8f65e174e172212a8194682c480a6dc23f56304c14a1b26963c0bf4da062b`); both `task_card()` and `robot.task` surface official `obs["instruction"]` and, when present and distinct, `obs["extra_info"]["detailed_instruction"]` verbatim without injecting task names, seeds, or step budgets.

---

## 3. Evaluation & Verification Log

| Date | Scope | Command / Environment | Result |
| --- | --- | --- | --- |
| 2026-12-10 | `Riemann-RUA-27B` Seed-0 full RoboDojo evaluation (2,100 episodes, native `640×480`, pure RGB, `skills=False`) | Official Seed-0 `Eval_Layout` (42 canonical tasks / 54 configs) | `2,085 / 2,100` valid; **5-Dim Avg `52.08%` Strict SR / `61.09` Score**; **4-Dim w/o Open `52.92%` Strict SR / `61.99` Score** (see [`docs/summary.md`](summary.md)). |
| 2026-12-13 | Eval-only static, compliance, standalone-copy PR simulation, sanitization, and unit verification | `riemann_rua.cli check`, `bash -n policy/Riemann-RUA/*.sh`, `py_compile`, XPolicyLab adapter greps, `pytest` | Passed all local compliance, packaging, and unit checks (`76 passed + 36 subtests`). |
| 2026-12-14 | Official XPolicyLab Linux PR-copy simulation (8×RTX 5090): `install.sh`, Landlock+seccomp sandbox, `EVAL_ENV_TYPE=debug` (plain + `DEBUG_OBS_ENCODED=1`), and `EVAL_ENV_TYPE=sim` (auto-launched local BF16 27B vLLM TP=4 + Isaac Sim) | `bash install.sh`, `test_sandbox.py`, `unittest`, `EVAL_ENV_TYPE=debug` (plain & `DEBUG_OBS_ENCODED=1`), `EVAL_ENV_TYPE=sim` (`stack_bowls`, `seed=0`, `EVAL_NUM=1`) | **ALL PASSED**: `riemann-rua-harness==0.2.0` installed cleanly; Landlock ABI 1 + seccomp 48 instructions blocked 6/6 escapes; `61/61` Linux `unittest` passed; both debug modes completed 10×20 steps to `[MAIN] eval finished`; official `sim` ran 6 turns / 5 cells at native `640×480` with `deploy.py` early-finish passive hold and clean GPU release (`0 MiB`). Public weights published & SHA-256 verified at `bolwang/Riemann-RUA-27B` @ `1274c2f9a678e8e8528a687b63132db5fcdd86d4` (27 files, 18 shards). |

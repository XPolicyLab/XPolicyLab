#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
    cat <<'EOF'
Usage:
  bash launch_robotwin_eval.sh --checkpoint CHECKPOINT --policy-env POLICY_ENV --eval-env EVAL_ENV \
    [--setting clean|random] [--gpu-ids 0,1] [--seed 0] [--output-dir DIR] \
    [--env-file FILE] [--dry-run]

Default: 50 tasks, 100 trials/task, clean (demo_clean), sim mode.
Random uses demo_randomized. Output directory must be new for every run.
For one-task evaluation, add --task TASK [--condition debug|sim] and optionally
--policy-gpu ID --env-gpu ID. Multi-task evaluation uses one GPU per local job;
for separate policy/environment GPUs use a separately provisioned remote policy.
For one task distributed across SSH nodes, add --hosts HOST1,HOST2
and optionally --seed-window N --port-base PORT. Each GPU runs a policy server
and simulator client together; results require tools/eval_fleet.py summary.
EOF
}

die() { echo "ERROR: $*" >&2; exit 2; }

CHECKPOINT=""
TASK=""
POLICY_ENV=""
EVAL_ENV=""
SETTING=clean
CONDITION=sim
GPU_IDS=0
HOSTS=""
SEED_WINDOW=""
PORT_BASE=48300
POLICY_GPU=""
ENV_GPU=""
SEED=0
ENV_FILE=""
OUTPUT_DIR=""
DRY_RUN=false

while (($#)); do
    case "$1" in
        --checkpoint|--task|--policy-env|--eval-env|--setting|--condition|--gpu-ids|--policy-gpu|--env-gpu|--seed|--env-file|--output-dir|--hosts|--seed-window|--port-base)
            (($# >= 2)) || die "$1 needs a value"
            case "$1" in
                --checkpoint) CHECKPOINT=$2 ;; --task) TASK=$2 ;;
                --policy-env) POLICY_ENV=$2 ;; --eval-env) EVAL_ENV=$2 ;;
                --setting) SETTING=$2 ;; --condition) CONDITION=$2 ;;
                --gpu-ids) GPU_IDS=$2 ;; --policy-gpu) POLICY_GPU=$2 ;;
                --env-gpu) ENV_GPU=$2 ;; --seed) SEED=$2 ;;
                --env-file) ENV_FILE=$2 ;; --output-dir) OUTPUT_DIR=$2 ;;
                --hosts) HOSTS=$2 ;; --seed-window) SEED_WINDOW=$2 ;;
                --port-base) PORT_BASE=$2 ;;
            esac
            shift 2 ;;
        --dry-run) DRY_RUN=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown argument: $1" ;;
    esac
done

[[ -n "$CHECKPOINT" && -n "$POLICY_ENV" && -n "$EVAL_ENV" ]] || die "--checkpoint, --policy-env and --eval-env are required"
[[ "$SETTING" == clean || "$SETTING" == random ]] || die "--setting must be clean or random"
[[ "$CONDITION" == sim || "$CONDITION" == debug ]] || die "--condition must be sim or debug"
[[ "$CONDITION" == sim || -n "$TASK" ]] || die "Debug evaluation requires --task"
[[ "$SEED" =~ ^[0-9]+$ ]] || die "--seed must be non-negative"
[[ "$GPU_IDS" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "--gpu-ids must be comma-separated GPU IDs"
[[ -z "$POLICY_GPU" || "$POLICY_GPU" =~ ^[0-9]+$ ]] || die "--policy-gpu must be a GPU ID"
[[ -z "$ENV_GPU" || "$ENV_GPU" =~ ^[0-9]+$ ]] || die "--env-gpu must be a GPU ID"
[[ -n "$TASK" || ( -z "$POLICY_GPU" && -z "$ENV_GPU" ) ]] || die "Multi-task mode uses --gpu-ids (one GPU per job)"
[[ -f "$CHECKPOINT" || -f "$CHECKPOINT/native/mp_rank_00_model_states.pt" || -f "$CHECKPOINT/model.pt" ]] || die "--checkpoint requires native model weights or published model.pt"
CHECKPOINT="$(realpath "$CHECKPOINT")"

XPL_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ROBOTWIN_ROOT="$(cd "$XPL_ROOT/.." && pwd)"
[[ "$(basename "$SCRIPT_DIR")" == Noe-0-Preview && -f "$XPL_ROOT/setup_policy_server.py" ]] || die "Install under RoboTwin/XPolicyLab/policy/Noe-0-Preview"


if [[ -n "$ENV_FILE" ]]; then
    [[ -f "$ENV_FILE" ]] || die "Missing --env-file: $ENV_FILE"
    set -a
    source "$ENV_FILE"
    set +a
fi
export NOE_CHECKPOINT_PATH="$CHECKPOINT"
export NOE_CONFIG_PATH="${NOE_CONFIG_PATH:-$SCRIPT_DIR/configs/spaceaug_global.yaml}"
export EVAL_ENV_TYPE="$CONDITION"
python "$SCRIPT_DIR/tools/preflight.py" --mode eval --config "$NOE_CONFIG_PATH" --checkpoint "$CHECKPOINT" --xpl-root "$XPL_ROOT"

if [[ "$CONDITION" == sim && -f "$ROBOTWIN_ROOT/script/eval_policy.py" && ! -f "$ROBOTWIN_ROOT/scripts/eval_policy.sh" ]]; then
    [[ "$(git -C "$ROBOTWIN_ROOT" rev-parse HEAD)" == 6e75b8b80ee32d2f495eb756cf5687e4e16f0eea ]] || die "Unsupported native RoboTwin revision"
    [[ -z "$HOSTS" ]] || die "Use local --gpu-ids for the pinned native launcher"
    OUTPUT_DIR="${OUTPUT_DIR:-${NOE_EVAL_OUTPUT_ROOT:-$ROBOTWIN_ROOT/eval_result/noe-robotwin}/$(date +%Y%m%d_%H%M%S)-$$}"
    args=(--config "$NOE_CONFIG_PATH" --gpu-ids "$GPU_IDS" --output "$OUTPUT_DIR/schedule.yaml")
    [[ -z "$TASK" ]] || args+=(--task "$TASK")
    mkdir -p "$(dirname "$OUTPUT_DIR")"
    mkdir "$OUTPUT_DIR" || die "Evaluation output must be a new directory: $OUTPUT_DIR"
    python "$SCRIPT_DIR/tools/prepare_eval_schedule.py" "${args[@]}"
    [[ "$DRY_RUN" == false ]] || exit 0
    export ROBOTWIN_TASK_CONFIG="demo_$([[ "$SETTING" == clean ]] && echo clean || echo randomized)"
    exec python "$SCRIPT_DIR/tools/native_schedule.py" "$OUTPUT_DIR" "$POLICY_ENV" "$EVAL_ENV" "$SEED" "$POLICY_GPU" "$ENV_GPU"
fi

if [[ -n "$HOSTS" ]]; then
    [[ -n "$TASK" && "$CONDITION" == sim ]] || die "--hosts requires --task and --condition sim"
    [[ -z "$POLICY_GPU" && -z "$ENV_GPU" ]] || die "--hosts uses --gpu-ids for same-GPU server/client jobs"
    [[ -z "$SEED_WINDOW" || "$SEED_WINDOW" =~ ^[1-9][0-9]*$ ]] || die "--seed-window must be positive"
    [[ "$PORT_BASE" =~ ^[0-9]+$ ]] || die "--port-base must be an integer"
    [[ -x "$POLICY_ENV/bin/python" && -x "$EVAL_ENV/bin/python" ]] || die "--hosts requires absolute policy/eval environment paths"
    if [[ -z "$OUTPUT_DIR" ]]; then
        OUTPUT_DIR="${NOE_EVAL_OUTPUT_ROOT:-$ROBOTWIN_ROOT/eval_result/noe-robotwin}/$(date +%Y%m%d_%H%M%S)-$$"
    fi
    args=(launch --root "$ROBOTWIN_ROOT" --policy "$SCRIPT_DIR" --checkpoint "$CHECKPOINT"
          --config "$NOE_CONFIG_PATH" --stats "$(PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" python -c 'import sys; from noe_robotwin.config import load_config; config = load_config(sys.argv[1]); print(config["runtime"].get("inference_norm_stats") or config["datasets"]["vla_data"]["pretrained_norm_stats"])' "$NOE_CONFIG_PATH")"
          --policy-env "$POLICY_ENV" --eval-env "$EVAL_ENV" --output "$OUTPUT_DIR"
          --hosts "$HOSTS" --gpu-ids "$GPU_IDS" --task "$TASK" --setting "$SETTING"
          --seed "$SEED" --port-base "$PORT_BASE" --extra-pythonpath "${NOE_EVAL_PYTHONPATH:-}")
    [[ -z "$SEED_WINDOW" ]] || args+=(--window "$SEED_WINDOW")
    [[ "$DRY_RUN" == false ]] || args+=(--dry-run)
    exec python "$SCRIPT_DIR/tools/eval_fleet.py" "${args[@]}"
fi

if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="${NOE_EVAL_OUTPUT_ROOT:-$ROBOTWIN_ROOT/eval_result/noe-robotwin}/$(date +%Y%m%d_%H%M%S)-$$"
fi
[[ ! -e "$OUTPUT_DIR" ]] || die "Evaluation output already exists: $OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"

if [[ -n "$TASK" ]]; then
    python "$SCRIPT_DIR/tools/prepare_eval_schedule.py" --config "$NOE_CONFIG_PATH" --output "$OUTPUT_DIR/schedule.yaml" --gpu-ids "$GPU_IDS" --task "$TASK"
    [[ -z "$POLICY_GPU" ]] && POLICY_GPU=0
    [[ -z "$ENV_GPU" ]] && ENV_GPU=1
    if [[ "$DRY_RUN" == true ]]; then
        echo "DRY_RUN task=$TASK setting=$SETTING trials=100 output=$OUTPUT_DIR"
        exit 0
    fi
    printf '%s\n' '--task_config' "demo_$([[ "$SETTING" == clean ]] && echo clean || echo randomized)" '--test_num' '100' >"$OUTPUT_DIR/eval.args"
    export ROBOTWIN_EVAL_ARGS_FILE="$OUTPUT_DIR/eval.args"
    echo "EVAL_START task=$TASK setting=$SETTING trials=100 checkpoint=$CHECKPOINT output=$OUTPUT_DIR"
    exec bash "$SCRIPT_DIR/eval.sh" RoboTwin "$TASK" "$(basename "$OUTPUT_DIR")" aloha_agilex ee "$SEED" "$POLICY_GPU" "$ENV_GPU" "$POLICY_ENV" "$EVAL_ENV"
fi

python "$SCRIPT_DIR/tools/prepare_eval_schedule.py" --config "$NOE_CONFIG_PATH" --output "$OUTPUT_DIR/schedule.yaml" --gpu-ids "$GPU_IDS"
echo "EVAL_SCHEDULE tasks=50 trials_per_task=100 setting=$SETTING checkpoint=$CHECKPOINT output=$OUTPUT_DIR"
args=(multitask --config "$OUTPUT_DIR/schedule.yaml" --policy-name Noe-0-Preview
      --ckpt-name "$(basename "$OUTPUT_DIR")" --env-cfg-type aloha_agilex
      --policy-conda-env "$POLICY_ENV" --eval-env-conda-env "$EVAL_ENV"
      --action-type ee --seed "$SEED" --task-config "demo_$([[ "$SETTING" == clean ]] && echo clean || echo randomized)"
      --test-num 100 --output-dir "$OUTPUT_DIR/results")
[[ "$DRY_RUN" == false ]] || args+=(--dry-run)
exec bash "$ROBOTWIN_ROOT/scripts/eval_policy.sh" "${args[@]}"

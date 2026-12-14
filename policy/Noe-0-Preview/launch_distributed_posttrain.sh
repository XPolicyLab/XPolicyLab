#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_PATH="${SCRIPT_DIR}/$(basename "${BASH_SOURCE[0]}")"
DEFAULT_OUTPUT_BASE="${SCRIPT_DIR}/outputs/distributed"
DEFAULT_LOG_BASE="${SCRIPT_DIR}/outputs/logs"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=10 -o ServerAliveCountMax=3)

usage() {
    cat <<'EOF'
Usage:
  bash launch_distributed_posttrain.sh start RUN_ID
  bash launch_distributed_posttrain.sh status RUN_ID
  bash launch_distributed_posttrain.sh stop RUN_ID

Environment overrides:
  NOE_TRAIN_HOSTS         Comma-separated SSH hosts in node-rank order (count sets NOE_NNODES).
  NOE_CONFIG_PATH         Training YAML; default configs/spaceaug_global.yaml.
  NOE_PARENT_CHECKPOINT   Parent checkpoint (YAML must resolve to the same path).
  NOE_ENV_FILE            Private asset-path env file; default configs/local.env.
  NOE_MASTER_ADDR         Internal address of the first host; auto-detected if unset.
  NOE_MASTER_PORT         Rendezvous port; default 29680.
  NOE_FORMAL_OUTPUT_BASE  Parent directory for run outputs.
  NOE_FORMAL_LOG_BASE     Parent directory for logs and PID records.

start launches full training with 8 GPUs per selected host. It is not a smoke test.
EOF
}

die() {
    echo "ERROR: $*" >&2
    exit 2
}

validate_run_id() {
    [[ "$1" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$ ]] ||
        die "RUN_ID must match [A-Za-z0-9][A-Za-z0-9._-]{0,79}"
}

load_hosts() {
    local host csv=${1:-${NOE_TRAIN_HOSTS:-}}
    [[ -n "$csv" ]] || die "NOE_TRAIN_HOSTS must list the training hosts in rank order"
    [[ "$csv" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*(,[A-Za-z0-9][A-Za-z0-9._-]*)*$ ]] ||
        die "NOE_TRAIN_HOSTS must be comma-separated hostnames/IPs without spaces"
    IFS=',' read -r -a HOSTS <<< "$csv"
    local -A seen=()
    for host in "${HOSTS[@]}"; do
        [[ ! ${seen[$host]+present} ]] || die "Duplicate host: $host"
        seen[$host]=1
    done
    NODE_COUNT=${#HOSTS[@]}
    WORLD_SIZE=$((NODE_COUNT * 8))
}

resolve_env_file() {
    ENV_FILE="${NOE_ENV_FILE:-${SCRIPT_DIR}/configs/local.env}"
    [[ "$ENV_FILE" == /* ]] || ENV_FILE="${SCRIPT_DIR}/${ENV_FILE}"
    [[ -f "$ENV_FILE" ]] || die "Environment file not found: $ENV_FILE"
}

set_run_paths() {
    OUTPUT_BASE="${NOE_FORMAL_OUTPUT_BASE:-$DEFAULT_OUTPUT_BASE}"
    LOG_BASE="${NOE_FORMAL_LOG_BASE:-$DEFAULT_LOG_BASE}"
    OUTPUT_ROOT="${OUTPUT_BASE}/${RUN_ID}"
    TRAIN_OUTPUT="${OUTPUT_ROOT}/RoboTwin-posttrain-agilex-ee-42"
    LOG_ROOT="${LOG_BASE}/${RUN_ID}"
}

resolve_training_contract() {
    local requested_config=${NOE_CONFIG_PATH:-}
    local requested_parent=${NOE_PARENT_CHECKPOINT:-}
    set -a
    source "$ENV_FILE"
    set +a
    [[ -z "$requested_parent" ]] || export NOE_PARENT_CHECKPOINT="$requested_parent"
    CONFIG_PATH=${requested_config:-${NOE_CONFIG_PATH:-${SCRIPT_DIR}/configs/spaceaug_global.yaml}}
    [[ "$CONFIG_PATH" == /* ]] || CONFIG_PATH="${SCRIPT_DIR}/${CONFIG_PATH}"
    [[ -f "$CONFIG_PATH" ]] || die "Training YAML not found: $CONFIG_PATH"
    local values
    values=$(cd "$SCRIPT_DIR" && python - "$CONFIG_PATH" <<'PY'
import sys
from noe_robotwin.config import load_config, require_contract

config = load_config(sys.argv[1])
require_contract(config)
for value in (config["training"]["seed"], config["runtime"]["parent_checkpoint"],
              config["runtime"]["video_assets"],
              config["datasets"]["vla_data"]["dataroot_dir"],
              config["training"]["global_batch"], config["training"]["microbatch"]):
    print(value)
PY
    ) || die "Could not load training YAML: $CONFIG_PATH"
    local -a contract
    mapfile -t contract <<< "$values"
    ((${#contract[@]} == 6)) || die "Invalid training YAML contract"
    TRAIN_SEED=${contract[0]}
    PARENT_CHECKPOINT=${contract[1]}
    VIDEO_ASSETS=${contract[2]}
    DATASET_ROOT=${contract[3]}
    local global_batch=${contract[4]} microbatch=${contract[5]}
    [[ "$TRAIN_SEED" =~ ^[0-9]+$ ]] || die "training.seed must be a nonnegative integer"
    [[ "$global_batch" =~ ^[0-9]+$ && "$microbatch" =~ ^[0-9]+$ ]] && ((microbatch > 0)) ||
        die "training.global_batch and training.microbatch must be positive integers"
    ((global_batch % (WORLD_SIZE * microbatch) == 0)) ||
        die "YAML global_batch=$global_batch must be divisible by nodes=$NODE_COUNT × 8 GPUs × microbatch=$microbatch"
    [[ -z "$requested_parent" || "$PARENT_CHECKPOINT" == "$requested_parent" ]] ||
        die "NOE_PARENT_CHECKPOINT differs from resolved YAML runtime.parent_checkpoint"
    export NOE_CONFIG_PATH="$CONFIG_PATH" NOE_PARENT_CHECKPOINT="$PARENT_CHECKPOINT"
    TRAIN_OUTPUT="${OUTPUT_ROOT}/RoboTwin-posttrain-agilex-ee-${TRAIN_SEED}"
}

load_run_contract() {
    local record="${LOG_ROOT}/launch.env" stored_hosts stored_output
    [[ -f "$record" ]] || die "Launch record not found: $record (set NOE_FORMAL_LOG_BASE if customized)"
    stored_hosts=$(sed -n 's/^hosts=//p' "$record" | head -n 1)
    if [[ -n "$stored_hosts" ]]; then
        [[ -z "${NOE_TRAIN_HOSTS:-}" || "$NOE_TRAIN_HOSTS" == "$stored_hosts" ]] ||
            die "NOE_TRAIN_HOSTS differs from this run's recorded hosts"
        load_hosts "$stored_hosts"
    else
        load_hosts
    fi
    stored_output=$(sed -n 's/^train_output=//p' "$record" | head -n 1)
    [[ -z "$stored_output" ]] || TRAIN_OUTPUT="$stored_output"
}

remote_quote() {
    printf '%q ' "$@"
}

node_main() {
    local run_id=$2 node_rank=$3 master_addr=$4 master_port=$5
    local output_root=$6 log_root=$7 env_file=$8
    local config_path=$9 parent_checkpoint=${10}
    local node_count=${11} train_seed=${12}
    local node_log="${log_root}/node_${node_rank}.log"
    local exit_file="${log_root}/node_${node_rank}.exit"

    mkdir -p "$log_root"
    exec >>"$node_log" 2>&1
    printf '%s\n' "$$" >"${log_root}/node_${node_rank}.pid"
    rm -f "$exit_file"
    record_node_exit() {
        local rc=$?
        [[ -f "$exit_file" ]] || printf '%s\n' "$rc" >"$exit_file"
    }
    trap record_node_exit EXIT
    trap 'exit 143' TERM INT

    cd "$SCRIPT_DIR"
    set -a
    # shellcheck disable=SC1090
    source "$env_file"
    set +a
    export NOE_OUTPUT_ROOT="$output_root"
    export NOE_CONFIG_PATH="$config_path" NOE_PARENT_CHECKPOINT="$parent_checkpoint"
    export NOE_NNODES="$node_count" NOE_NODE_RANK="$node_rank"
    export NOE_MASTER_ADDR="$master_addr" NOE_MASTER_PORT="$master_port"
    export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    export TRITON_CACHE_DIR="/tmp/noe_robotwin/${run_id}/triton"
    export TORCHINDUCTOR_CACHE_DIR="/tmp/noe_robotwin/${run_id}/inductor"
    mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

    echo "NODE_START run_id=${run_id} node_rank=${node_rank} host=$(hostname) pid=$$"
    set +e
    bash train.sh RoboTwin posttrain agilex ee "$train_seed" 0,1,2,3,4,5,6,7 8
    local rc=$?
    set -e
    printf '%s\n' "$rc" >"$exit_file"
    echo "NODE_EXIT run_id=${run_id} node_rank=${node_rank} rc=${rc}"
    exit "$rc"
}

stop_run() {
    local host rank pid command_line
    for rank in "${!HOSTS[@]}"; do
        host=${HOSTS[$rank]}
        pid=$(ssh "${SSH_OPTS[@]}" "$host" "test -f $(printf %q "${LOG_ROOT}/node_${rank}.pid") && cat $(printf %q "${LOG_ROOT}/node_${rank}.pid")" 2>/dev/null || true)
        [[ "$pid" =~ ^[0-9]+$ ]] || continue
        command_line=$(ssh "${SSH_OPTS[@]}" "$host" "ps -p $pid -o args=" 2>/dev/null || true)
        if [[ "$command_line" == *"launch_distributed_posttrain.sh"*"_node"*"$RUN_ID"* ]]; then
            ssh "${SSH_OPTS[@]}" "$host" "kill -TERM -- -$pid 2>/dev/null || true"
            echo "TERM host=$host rank=$rank pid=$pid"
        fi
    done
}

status_run() {
    local host rank pid exit_code state alive=0 exited=0 missing=0
    printf '%-7s %-4s %-10s %-8s\n' HOST RANK STATE PID
    for rank in "${!HOSTS[@]}"; do
        host=${HOSTS[$rank]}
        pid=$(ssh "${SSH_OPTS[@]}" "$host" "test -f $(printf %q "${LOG_ROOT}/node_${rank}.pid") && cat $(printf %q "${LOG_ROOT}/node_${rank}.pid")" 2>/dev/null || true)
        exit_code=$(ssh "${SSH_OPTS[@]}" "$host" "test -f $(printf %q "${LOG_ROOT}/node_${rank}.exit") && cat $(printf %q "${LOG_ROOT}/node_${rank}.exit")" 2>/dev/null || true)
        if [[ "$pid" =~ ^[0-9]+$ ]] && ssh "${SSH_OPTS[@]}" "$host" "kill -0 $pid 2>/dev/null"; then
            state=alive
            ((alive += 1))
        elif [[ "$exit_code" =~ ^[0-9]+$ ]]; then
            state="exit:${exit_code}"
            ((exited += 1))
        else
            state=missing
            ((missing += 1))
        fi
        printf '%-7s %-4s %-10s %-8s\n' "$host" "$rank" "$state" "${pid:--}"
    done

    local metrics=0 nonempty=0 ready=0
    if ssh "${SSH_OPTS[@]}" "${HOSTS[0]}" "test -d $(printf %q "$TRAIN_OUTPUT")"; then
        metrics=$(ssh "${SSH_OPTS[@]}" "${HOSTS[0]}" "find $(printf %q "$TRAIN_OUTPUT") -maxdepth 1 -name 'metrics_rank_*.jsonl' | wc -l")
        nonempty=$(ssh "${SSH_OPTS[@]}" "${HOSTS[0]}" "find $(printf %q "$TRAIN_OUTPUT") -maxdepth 1 -name 'metrics_rank_*.jsonl' -size +0c | wc -l")
        ready=$(ssh "${SSH_OPTS[@]}" "${HOSTS[0]}" "find $(printf %q "${TRAIN_OUTPUT}/checkpoints") -mindepth 2 -maxdepth 2 -name READY 2>/dev/null | wc -l")
    fi
    echo "SUMMARY alive=${alive} exited=${exited} missing=${missing} metrics=${metrics} nonempty_metrics=${nonempty} ready_checkpoints=${ready}"
}

start_run() {
    local master_host=${HOSTS[0]}
    local master_port=${NOE_MASTER_PORT:-29680}
    [[ "$master_port" =~ ^[0-9]+$ ]] && ((master_port >= 1024 && master_port <= 65535)) ||
        die "NOE_MASTER_PORT must be an integer from 1024 to 65535"

    local master_addr=${NOE_MASTER_ADDR:-}
    if [[ -z "$master_addr" ]]; then
        master_addr=$(ssh "${SSH_OPTS[@]}" "$master_host" hostname -I | tr ' ' '\n' | awk '/^192\.168\./ {print; exit}')
    fi
    [[ -n "$master_addr" ]] || die "Could not detect NOE_MASTER_ADDR"

    local q_env q_project q_output q_log q_config q_parent q_assets q_dataset
    printf -v q_env '%q' "$ENV_FILE"
    printf -v q_project '%q' "$SCRIPT_DIR"
    printf -v q_output '%q' "$OUTPUT_ROOT"
    printf -v q_log '%q' "$LOG_ROOT"
    printf -v q_config '%q' "$CONFIG_PATH"
    printf -v q_parent '%q' "$PARENT_CHECKPOINT"
    printf -v q_assets '%q' "$VIDEO_ASSETS"
    printf -v q_dataset '%q' "$DATASET_ROOT"

    ssh "${SSH_OPTS[@]}" "$master_host" \
        "test ! -e $q_output || { echo 'Output already exists: $OUTPUT_ROOT' >&2; exit 20; }; test ! -e $q_log || { echo 'Log directory already exists: $LOG_ROOT' >&2; exit 21; }"
    ssh "${SSH_OPTS[@]}" "$master_host" \
        "if ss -ltn | awk '{print \$4}' | grep -Eq ':${master_port}\$'; then echo 'Port is busy: $master_port' >&2; exit 22; fi"

    echo "Running YAML asset preflight and CPU contract tests on $master_host"
    ssh "${SSH_OPTS[@]}" "$master_host" \
        "set -e; cd $q_project; set -a; source $q_env; set +a; export NOE_CONFIG_PATH=$q_config NOE_PARENT_CHECKPOINT=$q_parent; python tools/preflight.py --mode train --config $q_config; bash tests/run.sh"

    local host apps gpu_count check_command
    check_command="set -e; cd $q_project; test -f $q_env; test -f $q_config; test -f $q_parent/READY; test -d $q_assets; test -d $q_dataset"
    for host in "${HOSTS[@]}"; do
        ssh "${SSH_OPTS[@]}" "$host" "$check_command"
        gpu_count=$(ssh "${SSH_OPTS[@]}" "$host" "nvidia-smi --query-gpu=index --format=csv,noheader,nounits | wc -l")
        [[ "$gpu_count" == 8 ]] || die "Expected 8 GPUs on $host, found $gpu_count"
        apps=$(ssh "${SSH_OPTS[@]}" "$host" "nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits")
        [[ -z "$apps" ]] || die "GPU compute processes already exist on $host: $apps"
    done

    ssh "${SSH_OPTS[@]}" "$master_host" "mkdir -p $q_log; printf '%s\n' $(remote_quote "run_id=$RUN_ID" "hosts=$(IFS=,; echo "${HOSTS[*]}")" "nodes=$NODE_COUNT" "master_host=$master_host" "master_addr=$master_addr" "master_port=$master_port" "world_size=$WORLD_SIZE" "config=$CONFIG_PATH" "parent_checkpoint=$PARENT_CHECKPOINT" "train_output=$TRAIN_OUTPUT" "formal_training=true") > $q_log/launch.env"

    local rank remote_command bootstrap
    for rank in "${!HOSTS[@]}"; do
        host=${HOSTS[$rank]}
        bootstrap="${LOG_ROOT}/bootstrap_${rank}.log"
        remote_command=$(remote_quote setsid "$SCRIPT_PATH" _node "$RUN_ID" "$rank" "$master_addr" "$master_port" "$OUTPUT_ROOT" "$LOG_ROOT" "$ENV_FILE" "$CONFIG_PATH" "$PARENT_CHECKPOINT" "$NODE_COUNT" "$TRAIN_SEED")
        if ! ssh "${SSH_OPTS[@]}" "$host" "nohup $remote_command > $(printf %q "$bootstrap") 2>&1 < /dev/null & echo \$!"; then
            echo "LAUNCH_FAILED host=$host rank=$rank; stopping recorded process groups" >&2
            stop_run
            exit 1
        fi
    done

    sleep 8
    local failed=0 pid
    for rank in "${!HOSTS[@]}"; do
        host=${HOSTS[$rank]}
        pid=$(ssh "${SSH_OPTS[@]}" "$host" "test -f $(printf %q "${LOG_ROOT}/node_${rank}.pid") && cat $(printf %q "${LOG_ROOT}/node_${rank}.pid")" 2>/dev/null || true)
        if [[ ! "$pid" =~ ^[0-9]+$ ]] || ! ssh "${SSH_OPTS[@]}" "$host" "kill -0 $pid 2>/dev/null"; then
            echo "EARLY_EXIT host=$host rank=$rank" >&2
            failed=1
        fi
    done
    if ((failed)); then
        echo "A node failed during launch; stopping only this run's recorded process groups" >&2
        stop_run
        exit 1
    fi

    echo "LAUNCHED run_id=$RUN_ID hosts=$NODE_COUNT world_size=$WORLD_SIZE config=$CONFIG_PATH"
    echo "Launch is not proof of an active update. Run: bash $(basename "$SCRIPT_PATH") status $RUN_ID"
}

if [[ "${1:-}" == "_node" ]]; then
    (($# == 12)) || die "Invalid internal node invocation"
    node_main "$@"
fi

ACTION=${1:-help}
RUN_ID=${2:-}
case "$ACTION" in
    help|-h|--help)
        usage
        exit 0
        ;;
    start|status|stop)
        [[ -n "$RUN_ID" ]] || die "RUN_ID is required"
        validate_run_id "$RUN_ID"
        resolve_env_file
        set -a
        source "$ENV_FILE"
        set +a
        set_run_paths
        if [[ "$ACTION" == start ]]; then
            load_hosts
            resolve_training_contract
        else
            load_run_contract
        fi
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac

case "$ACTION" in
    start) start_run ;;
    status) status_run ;;
    stop) stop_run ;;
esac

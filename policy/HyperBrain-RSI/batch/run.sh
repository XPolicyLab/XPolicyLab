#!/usr/bin/env bash
# Run a batch on the server, one task after another, then index and audit its episodes.
#
#   bash batch/run.sh BATCH_NAME LAYOUTS TASK [TASK...]     (BATCH_NAME: a path such as opt/stack_bowls/v0/train)
#
# SEED (environment, default 0) picks the layout set: 0 = training, 1 = validation, 2 = test.
# GPU (environment, default 0) is the GPU for both the simulator and the policy server.
# LAYOUTS is a range of that seed's layouts, k-m (or k): the official evaluator runs layouts k..m
# (ROBODOJO_LAYOUT_START=k in our RoboDojo clone). Several parts of one range can run at once on
# different GPUs into the same batch folder; the evaluator's results are merged per layout.
# Episodes land in $HPP_RUNS/BATCH_NAME/ (default <RoboDojo>/XPolicyLab/runs/<policy>).
set -uo pipefail

if [[ $# -lt 3 ]]; then
    echo "usage: [SEED=0|1|2] [GPU=n] bash batch/run.sh BATCH_NAME LAYOUTS TASK [TASK...]   (LAYOUTS: 0-9 or 0)" >&2
    exit 2
fi
batch=$1
layouts=$2
shift 2
# BATCH_NAME is a path under the runs folder, e.g. opt/stack_bowls/v0/train or dev/smoke-2
if [[ ! "${batch}" =~ ^[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$ || "/${batch}/" == *"/../"* || "/${batch}/" == *"/./"* ]]; then
    echo "[batch] BATCH_NAME is a relative path of letters, digits, '.', '_', '-' and '/': ${batch}" >&2
    exit 2
fi
if [[ ! "${layouts}" =~ ^([0-9]+)(-([0-9]+))?$ ]]; then
    echo "[batch] LAYOUTS must be a range like 0-9 or a single number: ${layouts}" >&2
    exit 2
fi
first=$((10#${BASH_REMATCH[1]}))
last=$((10#${BASH_REMATCH[3]:-${BASH_REMATCH[1]}}))
if (( last < first )); then
    echo "[batch] empty layout range: ${layouts}" >&2
    exit 2
fi

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POLICY_DIR="$(cd "${HERE}/.." && pwd)"
ROBODOJO="$(cd "${HERE}/../../../.." && pwd)"  # <RoboDojo>/XPolicyLab/policy/<policy>/batch
POLICY="${HPP_POLICY:-$(basename "${POLICY_DIR}")}"
POLICY_ENV="${HPP_POLICY_ENV:-${ROBODOJO}/envs/${POLICY}}"
PYTHON_BIN="${POLICY_ENV}/bin/python"
[[ -x "${PYTHON_BIN}" ]] || PYTHON_BIN="$(command -v python3)"
SIM_ENV="${ROBODOJO_SIM_ENV:-RoboDojo}"
CONDA_SH="${ROBODOJO_CONDA_SH:-}"
if [[ -z "${CONDA_SH}" ]] && command -v conda >/dev/null 2>&1; then
    CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh"
fi
RUNS_ROOT="${HPP_RUNS:-${ROBODOJO}/XPolicyLab/runs/${POLICY}}"
seed="${SEED:-0}"
gpu="${GPU:-0}"
if [[ ! "${seed}" =~ ^[0-9]+$ ]]; then
    echo "[batch] SEED must be a number: ${seed}" >&2
    exit 2
fi
RUNS="${RUNS_ROOT}/${batch}/s${seed}"

if [[ -n "${CONDA_SH}" && -f "${CONDA_SH}" ]]; then
    # shellcheck source=/dev/null
    source "${CONDA_SH}" || exit 1
fi
cd "${ROBODOJO}" || exit 1
mkdir -p "${RUNS}" || exit 1
export HPP_BATCH="${batch}/s${seed}"
# The policy's devlog.py records the three camera videos (H.264) next to each episode's truth and logs;
# our RoboDojo clone (hpp branch) then skips its own copy under eval_result.
export ROBODOJO_SAVE_VIDEO=0
unset EVAL_NUM ROBODOJO_RUN_ID  # a stale run id would make the evaluator resume an old manifest

run_task() {
    EVAL_NUM=$((last - first + 1)) ROBODOJO_LAYOUT_START=${first} ROBODOJO_RUN_ID="$2" bash "XPolicyLab/policy/${POLICY}/eval.sh" \
        RoboDojo "$1" null arx_x5 joint "${seed}" "${gpu}" "${gpu}" "${POLICY_ENV}" "${SIM_ENV}"
}

failed=0
for task in "$@"; do
    log="${RUNS}/${task}.console.log"
    echo "===== $(date '+%F %T') batch=${batch} layouts=${layouts} task=${task} =====" >> "${log}"
    echo "[batch] $(date '+%T') ${task}: layouts ${layouts}, log ${log}"
    # Our own run id (the evaluator's default is the start second, which two batches can share) names
    # its result dir, so the evaluator's _result.json can be copied next to the episodes.
    run_id="$(date '+%Y-%m-%d_%H-%M-%S')_${batch//\//_}_s${seed}_l${first}-${last}"  # flat; parts differ
    run_task "${task}" "${run_id}" >> "${log}" 2>&1 < /dev/null
    rc=$?
    echo "[batch] $(date '+%T') ${task}: exit ${rc}"
    result=$(find "eval_result/RoboDojo/${task}/${POLICY}" -path "*/${run_id}/_result.json" 2>/dev/null | head -1)
    if [[ -n "${result}" ]]; then  # merged per layout with what other parts of this batch wrote
        mkdir -p "${RUNS}/${task}"
        ( flock 9; "${PYTHON_BIN}" "${HERE}/merge_result.py" "${result}" "${RUNS}/${task}/official_result.json" ) \
            9> "${RUNS}/${task}/.official_result.lock"
    else
        echo "[batch] ${task}: no evaluator _result.json for run ${run_id}"
    fi
    # the evaluator's own folder and resume manifest of this run: needed while it runs, a duplicate after
    find "eval_result/RoboDojo/${task}/${POLICY}" -mindepth 2 -maxdepth 3 \( -type d -name "${run_id}" -o -name "_resume_${run_id}.json" \) \
        -exec rm -rf {} + 2>/dev/null
    (( rc == 0 )) || failed=$((failed + 1))
done

"${PYTHON_BIN}" "${HERE}/index.py" "${RUNS}"
"${PYTHON_BIN}" "${HERE}/audit.py" "${RUNS}"
echo "[batch] done: $# task(s), ${failed} with a non-zero exit"
(( failed == 0 ))

#!/usr/bin/env bash
# Run via dojo-pro inside a private mount namespace.
set -euo pipefail
task=${1:?task required}
seed=${2:?seed required}
run_id=${3:?run ID required}
base=/mnt/pfs/robodojo/real-rsi-seed0-20261112
bench="$base/official-f57e163/RoboDojo"
source_policy="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
target="$bench/XPolicyLab/policy/REAL_RSI"
[[ "$(readlink /proc/self/ns/mnt)" != "$(readlink /proc/1/ns/mnt)" ]] || { echo "Private mount namespace required" >&2; exit 2; }
mount --bind "$source_policy" "$target"
mount --bind "$source_policy/../GPT_6_Astra_Direct_EEF" "$bench/XPolicyLab/policy/GPT_6_Astra_Direct_EEF"
for module in live_frames openai_responses; do
    mount --bind "$source_policy/../../utils/$module.py" "$bench/XPolicyLab/utils/$module.py"
done
export PATH="/root/miniconda3/bin:$PATH"
source /root/miniconda3/etc/profile.d/conda.sh
export REAL_RSI_MODEL_DIR="$base/model_assets" ROBODOJO_RUN_ID="$run_id"
export PYRUALEAN_RESULT_DIR="$base/official-policy-runs/$run_id"
export ASTRA_BASE_URL="${ASTRA_BASE_URL:-http://api.hexafuture.cn/openai/v1}" ASTRA_MODEL="${ASTRA_MODEL:-gpt-6-astra}"
if [[ -z "${ASTRA_API_KEY:-}" && -r "$HOME/.config/real-rsi/astra.key" ]]; then
    ASTRA_API_KEY=$(cat "$HOME/.config/real-rsi/astra.key")
    export ASTRA_API_KEY
fi
cd "$bench"
if [[ "${4:-}" == --check ]]; then
    PYTHONPATH="$bench:$bench/XPolicyLab" "$base/envs/real-rsi/bin/python" - "$task" <<'PY'
import json,sys
from pathlib import Path
from XPolicyLab.policy.REAL_RSI.model import Model
from XPolicyLab.policy.REAL_RSI import deploy
from XPolicyLab.policy.REAL_RSI.pyrua_programs import organize_stand, laptop_astra
p=Path("XPolicyLab/policy/REAL_RSI"); task=sys.argv[1]
assert task in json.loads((p/"routes.json").read_text())
m=Model(dict(env_cfg_type="arx_x5",task_name=task,action_type="joint",ckpt_name="."))
print("Verified policy initialization:",task)
PY
    (set +u; conda activate RoboDojo-official-f57e163; python -c 'import isaacsim; print("Verified simulator environment")')
    exit
fi
until (( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) > 30720 )); do sleep 30; done
exec bash "$target/eval.sh" RoboDojo "$task" . arx_x5 joint "$seed" 0 0 "$base/envs/real-rsi" RoboDojo-official-f57e163

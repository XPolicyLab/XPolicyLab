#!/usr/bin/env bash
set -euo pipefail
d="$(cd "$(dirname "$0")" && pwd)"
repo=/mnt/nas/zhaoliming/workspace/RoboDojo
isaac=/mnt/nas/hanli/conda-envs/robodojo-isaac51-20261129
runtime=/mnt/nas/zhaoliming/envs/robodojo-runtime/full-eval/robodojo-seed0-full-20261202_111500
layouts=/mnt/nas/zhaoliming/workspace/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0
out_root="$d/eval_batch50_ff_iter5"
rm -rf "$out_root"
mkdir -p "$out_root"
fail_flag="$out_root/FAIL_FAST_TRIGGERED"

cd "$repo"
export PATH="$isaac/bin:$PATH" PYTHONPATH="$repo:$repo/XPolicyLab:$d" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config" XDG_DATA_HOME="$runtime/data"
export LD_LIBRARY_PATH="/tmp/robodojo-glu-20261207/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMNI_KIT_ACCEPT_EULA=YES CUDA_DEVICE_ORDER=PCI_BUS_ID EVAL_NUM=1

run_worker() {
    local gpu="$1"
    shift
    for k in "$@"; do
        if [ -f "$fail_flag" ]; then
            echo "SKIP_LAYOUT_${k}_FAILFAST"
            return 0
        fi
        local out="$out_root/layout_${k}"
        mkdir -p "$out"
        CUDA_VISIBLE_DEVICES="$gpu" VISION_OUT_DIR="$out" VISION_LAYOUT_JSON="$layouts/play_Xylophone_${k}.json"             timeout -k 25 480 "$isaac/bin/python" -u "$d/capture_xylophone_layout.py"             --task_name play_Xylophone --env_cfg_type arx_x5 --num_envs 1 --enable_cameras             --kit_args ' --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera'             --device_id 0 --policy_name Pi_05 --port $((6700 + k)) --protocol ws             --policy_server_url ws://192.168.2.30:$((6700 + k))             --additional_info ckpt_name=scripted-demo,action_type=ee --seed 0 --host 192.168.2.30 --headless             > "$out/run.log" 2>&1 || true
        if [ -f "$out/vision_eval.json" ] && grep -q '"success": true' "$out/vision_eval.json"; then
            echo "PASS_LAYOUT_${k}"
        else
            echo "FAIL_LAYOUT_${k}"
            echo "layout_${k}" >> "$fail_flag"
            return 0
        fi
    done
}

run_worker 0 0 1 2 3 4 5 6 7 8 9 &
p0=$!
run_worker 1 10 11 12 13 14 15 16 17 18 19 &
p1=$!
run_worker 2 20 21 22 23 24 25 26 27 28 29 &
p2=$!
run_worker 3 30 31 32 33 34 35 36 37 38 39 &
p3=$!
run_worker 5 40 41 42 43 44 45 46 47 48 49 &
p5=$!

wait $p0 $p1 $p2 $p3 $p5 || true
if [ -f "$fail_flag" ]; then
    echo "CHARGER_FF_ITER28_STOPPED_ON_FAIL"
else
    echo "CHARGER_FF_ITER28_ALL_50_PASSED"
fi

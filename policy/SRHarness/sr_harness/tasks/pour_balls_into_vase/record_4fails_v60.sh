#!/usr/bin/env bash
set -euo pipefail
d="/mnt/nas/wangdongwei/workspace/pour_balls_vision"
repo=/mnt/nas/zhaoliming/workspace/RoboDojo
isaac=/mnt/nas/hanli/conda-envs/robodojo-isaac51-20261129
runtime=/mnt/nas/zhaoliming/envs/robodojo-runtime/full-eval/robodojo-seed0-full-20261202_111500
layouts=/mnt/nas/zhaoliming/workspace/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5/0
out_root="$d/videos_4fails_v60"
rm -rf "$out_root" 2>/dev/null || true
mkdir -p "$out_root"

cd "$repo"
export PATH="$isaac/bin:$PATH" PYTHONPATH="$repo:$repo/XPolicyLab:$d" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$runtime/cache" XDG_CONFIG_HOME="$runtime/config" XDG_DATA_HOME="$runtime/data"
export LD_LIBRARY_PATH="/tmp/robodojo-glu-20261207/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMNI_KIT_ACCEPT_EULA=YES CUDA_DEVICE_ORDER=PCI_BUS_ID EVAL_NUM=1

run_one() {
    local gpu="$1" k="$2"
    local out="$out_root/layout_${k}"
    mkdir -p "$out"
    CUDA_VISIBLE_DEVICES="$gpu" POUR_RECORD_VIDEO=1 VISION_OUT_DIR="$out" VISION_LAYOUT_JSON="$layouts/pour_balls_into_vase_${k}.json" \
      timeout -k 25 480 "$isaac/bin/python" -u "$d/capture_pour_layout.py" \
      --task_name pour_balls_into_vase --env_cfg_type arx_x5 --num_envs 1 --enable_cameras \
      --kit_args ' --enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera' \
      --device_id 0 --policy_name Pi_05 --port $((6700 + k)) --protocol ws \
      --policy_server_url ws://192.168.2.30:$((6700 + k)) \
      --additional_info ckpt_name=scripted-demo,action_type=ee --seed 0 --host 192.168.2.30 --headless \
      > "$out/run.log" 2>&1 || true
    local mp4
    mp4=$(ls "$out"/*.mp4 2>/dev/null | head -n 1 || true)
    if [ -n "$mp4" ]; then
        ffmpeg -y -loglevel error -i "$mp4" -c:v libx264 -pix_fmt yuv420p -movflags +faststart "$out_root/pour_v60_layout_${k}_h264.mp4"
    fi
}

run_one 0 3 &
run_one 1 6 &
run_one 2 7 &
run_one 3 8 &
wait
ls -lh "$out_root"/pour_v60_layout_*_h264.mp4

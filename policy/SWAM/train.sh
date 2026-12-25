#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 || $# -gt 7 || $1 != RoboTwin || ! $2 =~ ^[a-zA-Z0-9_-]+$ ||
      $3 != aloha_agilex || $4 != ee || ! $5 =~ ^[0-9]+$ ||
      ! $6 =~ ^[0-9]+(,[0-9]+)*$ || ( $# == 7 && $7 != --check ) ]]; then
    echo "Usage: bash train.sh RoboTwin <ckpt_name> aloha_agilex ee <seed> <gpu_ids> [--check]" >&2
    exit 1
fi
here=$(cd "$(dirname "$0")" && pwd)
run="$1-$2-$3-$4-$5"
export SWAM_ROOT=${SWAM_ROOT:-"$here/upstream/dreamzero"}
export SWAM_DATA_ROOT=${SWAM_DATA_ROOT:-"$here/data/lerobot_robotwin_eef_clean_50"}
: "${SWAM_PRETRAIN_PATH:?Provide the pretrain checkpoint, not the policy checkpoint}"
: "${SWAM_TOKENIZER_PATH:?}" "${SWAM_WAN_PATH:?}" "${SWAM_IMAGE_ENCODER_PATH:?}"
nodes=${SWAM_NNODES:-2}
micro=${MICRO_BATCH_SIZE:-8}
global=${GLOBAL_BATCH_SIZE:-128}
steps=${MAX_STEPS:-12000}
IFS=, read -ra devices <<< "$6"
if [[ $(printf '%s\n' "${devices[@]}" | sort -nu | wc -l) != ${#devices[@]} ]]; then
    echo "Duplicate GPU IDs" >&2
    exit 1
fi
if [[ ! $nodes =~ ^[1-9][0-9]*$ || ! $micro =~ ^[1-9][0-9]*$ ||
      ! $steps =~ ^[1-9][0-9]*$ || ! $global =~ ^[1-9][0-9]*$ ]] ||
      (( global % (nodes * ${#devices[@]} * micro) )); then
    echo "Use positive counts with nodes * GPUs per node * micro batch dividing global batch." >&2
    exit 1
fi
dim=$(bash "$here/../../utils/get_action_dim.sh" "$here/../../.." "$3" "$4")
[[ $dim == 16 ]] || { echo "SWAM expects 16D EEF actions, got $dim" >&2; exit 1; }
for file in "$SWAM_PRETRAIN_PATH"/{config.json,model.safetensors.index.json,model-*.safetensors} \
            "$SWAM_WAN_PATH"/{models_t5_umt5-xxl-enc-bf16.pth,Wan2.2_VAE.pth} "$SWAM_IMAGE_ENCODER_PATH"; do
    [[ -s $file ]] || { echo "Missing asset: $file" >&2; exit 1; }
done
[[ -d $SWAM_TOKENIZER_PATH && -d $SWAM_DATA_ROOT ]] || { echo "Missing tokenizer or dataset" >&2; exit 1; }

# Invoke the upstream driver, not the cluster launcher: Ray belongs to the caller.
cd "$SWAM_ROOT/.."
export PYTHONPATH="$SWAM_ROOT:$PWD/dmuon:$PWD:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
sharding=hybrid_shard
# RLinf discovers physical GPU ranks even when Ray advertises fewer GPUs.
if (( nodes == 1 )); then
    sharding=full_shard
    placement=$6
else
    [[ $6 == 0,1,2,3,4,5,6,7 ]] || { echo "Multi-node runs require dedicated 8-GPU nodes" >&2; exit 1; }
    placement="0-$((nodes * 8 - 1))"
fi
logs="$here/checkpoints/training"
output="$here/checkpoints/$run"
args=(
    --config-name posttrain_dmuon
    "cluster.component_placement.actor='$placement'"
    "cluster.num_nodes=$nodes" "actor.seed=$5"
    "actor.micro_batch_size=$micro" "actor.global_batch_size=$global"
    "actor.fsdp_config.sharding_strategy=$sharding"
    "runner.max_steps=$steps" "runner.save_interval=$steps" "runner.save_start_step=$steps"
    "runner.logger.log_path=$logs" "runner.logger.experiment_name=$run"
    "data.train_data_paths=$SWAM_DATA_ROOT" data.dataloader_profile=false
    "actor.model.model_path=$SWAM_PRETRAIN_PATH"
    "actor.model.tokenizer_path=$SWAM_TOKENIZER_PATH"
    "actor.model.diffusion_model_pretrained_path=$SWAM_WAN_PATH"
    "actor.model.text_encoder_pretrained_path=$SWAM_WAN_PATH/models_t5_umt5-xxl-enc-bf16.pth"
    "actor.model.vae_pretrained_path=$SWAM_WAN_PATH/Wan2.2_VAE.pth"
    "actor.model.image_encoder_pretrained_path=$SWAM_IMAGE_ENCODER_PATH"
)
if [[ ${7:-} == --check ]]; then
    exec env CUDA_VISIBLE_DEVICES="" python examples/sft/train_vla_sft.py "${args[@]}" --cfg job --resolve
fi
: "${RAY_ADDRESS:?Start a dedicated Ray cluster and set its head address first}"
[[ $RAY_ADDRESS == *:* ]] || { echo "Use a dedicated Ray head host:port" >&2; exit 1; }
if [[ -e $output || -e $logs/$run ]]; then
    echo "Run already exists. Use a new ckpt_name." >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$6"
python examples/sft/train_vla_sft.py "${args[@]}"
python "$SWAM_ROOT/tools/convert_rlinf_dcp_to_dreamzero_eval.py" \
    --output-mode eval --torch-dtype bf16 --strict-load true \
    --rlinf-checkpoint "$logs/$run/checkpoints/global_step_$steps" \
    --rlinf-root "$PWD" --dreamzero-root "$SWAM_ROOT" --output-dir "$output"
echo "SWAM_MODEL_PATH=$output"

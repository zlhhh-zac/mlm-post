#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  bash scripts/run_chartqa_posttrain.sh sft MODEL_DIR
  bash scripts/run_chartqa_posttrain.sh grpo MODEL_DIR SFT_CHECKPOINT

Set CUDA_VISIBLE_DEVICES to 1–4 allocated GPU IDs (default: 0,1,2,3).
CHARTQA_MAX_STEPS overrides the phase default (SFT 8, GRPO 5).
CHARTQA_SFT_GRAD_ACCUMULATION_STEPS overrides the SFT default of 1.
CHARTQA_DATA_DIR selects a built dataset (default: data/chartqa-cf-pilot).
CHARTQA_EXPERIMENT selects E1/E2/E3 for SFT or E4/E5/E6 for GRPO.
CHARTQA_GRPO_DIR overrides the GRPO selection directory.
CHARTQA_SAVE_STEPS sets the checkpoint interval (default: the full step budget).
CHARTQA_EVAL_STEPS sets the validation interval (default: the full step budget).
CHARTQA_SFT_SELECT_BEST=true evaluates and saves at the same interval and selects by validation loss.
CHARTQA_OUTPUT_DIR sets a new, explicit checkpoint directory.
CHARTQA_LOG_FILE sets a new log file (default: run.log in the checkpoint directory).
CHARTQA_SEED sets the training and data seed (default: 42).
CHARTQA_RESUME_FROM_CHECKPOINT restores optimizer and scheduler state.
MASTER_PORT can select another single-node rendezvous port.
EOF
}

fail() {
    printf 'ChartQA post-training: %s\n' "$*" >&2
    exit 1
}

stage=${1:-}
case "$stage" in
    -h|--help)
        usage
        exit 0
        ;;
    sft)
        [[ $# -eq 2 ]] || { usage >&2; exit 2; }
        default_steps=8
        sft_accumulation=${CHARTQA_SFT_GRAD_ACCUMULATION_STEPS:-1}
        [[ "$sft_accumulation" =~ ^[1-9][0-9]*$ ]] \
            || fail 'CHARTQA_SFT_GRAD_ACCUMULATION_STEPS must be a positive integer.'
        ;;
    grpo)
        [[ $# -eq 3 ]] || { usage >&2; exit 2; }
        default_steps=5
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
[[ -d "$2" ]] || fail "Missing model directory at $2."
model=$(cd "$2" && pwd)
sft_checkpoint=${3:-}
swift="$root/.venv-train/bin/swift"
python="$root/.venv-train/bin/python"
dataset_dir=${CHARTQA_DATA_DIR:-"$root/data/chartqa-cf-pilot"}
[[ -d "$dataset_dir" ]] || fail "Missing built dataset at $dataset_dir."
dataset_dir=$(cd "$dataset_dir" && pwd)
if [[ "$stage" == sft ]]; then
    experiment=${CHARTQA_EXPERIMENT:-E3}
    case "$experiment" in
        E1|E2) train_file="$dataset_dir/experiments/$experiment/sft_train.jsonl" ;;
        E3) train_file="$dataset_dir/sft_train.jsonl" ;;
        *) fail 'Use E1, E2 or E3 for SFT.' ;;
    esac
else
    experiment=${CHARTQA_EXPERIMENT:-E6}
    grpo_dir=${CHARTQA_GRPO_DIR:-"$dataset_dir/grpo_selection"}
    [[ -s "$grpo_dir/manifest.json" ]] || fail "Run SFT rollout selection to create $grpo_dir/manifest.json."
    grpo_dir=$(cd "$grpo_dir" && pwd)
    case "$experiment" in
        E4|E5) train_file="$grpo_dir/original_E4_E5/grpo_train.jsonl" ;;
        E6) train_file="$grpo_dir/mixed_E6/grpo_train.jsonl" ;;
        *) fail 'Use E4, E5 or E6 for GRPO.' ;;
    esac
fi
dev_file="$dataset_dir/${stage}_dev.jsonl"
seed=${CHARTQA_SEED:-42}
[[ "$seed" =~ ^[0-9]+$ ]] || fail 'CHARTQA_SEED must be a nonnegative integer.'
max_steps=${CHARTQA_MAX_STEPS:-$default_steps}
[[ "$max_steps" =~ ^[1-9][0-9]*$ ]] || fail 'CHARTQA_MAX_STEPS must be a positive integer.'
save_steps=${CHARTQA_SAVE_STEPS:-$max_steps}
[[ "$save_steps" =~ ^[1-9][0-9]*$ ]] && (( save_steps <= max_steps )) \
    || fail 'CHARTQA_SAVE_STEPS must be a positive integer within the training step budget.'
eval_steps=${CHARTQA_EVAL_STEPS:-$max_steps}
[[ "$eval_steps" =~ ^[1-9][0-9]*$ ]] && (( eval_steps <= max_steps )) \
    || fail 'CHARTQA_EVAL_STEPS must be a positive integer within the training step budget.'
selection_args=()
if [[ "$stage" == sft && "${CHARTQA_SFT_SELECT_BEST:-false}" == true ]]; then
    (( save_steps == eval_steps && max_steps % save_steps == 0 )) \
        || fail 'Validation and checkpoint intervals must match and divide the SFT step budget.'
    selection_args=(--strict true --template qwen2_5_vl --include_num_input_tokens_seen true
                    --load_best_model_at_end true --metric_for_best_model eval_loss --greater_is_better false)
fi
[[ -s "$model/config.json" ]] || fail "Model config missing at $model/config.json. Finish downloading the local 3B model."
[[ -x "$swift" && -x "$python" ]] || fail "Training environment missing at $root/.venv-train."
for file in "$train_file" "$dev_file" "$dataset_dir/manifest.json"; do
    [[ -s "$file" ]] || fail "Dataset missing or empty: $file."
done
policy_args=()
if [[ "$stage" == grpo ]]; then
    [[ -s "$sft_checkpoint/adapter_config.json" && -s "$sft_checkpoint/adapter_model.safetensors" ]] \
        || fail "Expected a saved SFT LoRA adapter at $sft_checkpoint."
    sft_checkpoint=$(cd "$sft_checkpoint" && pwd)
    policy_args=(--adapters "$sft_checkpoint")
fi
if [[ -n "${CHARTQA_RESUME_FROM_CHECKPOINT:-}" ]]; then
    resume_checkpoint=$CHARTQA_RESUME_FROM_CHECKPOINT
    for file in adapter_config.json adapter_model.safetensors trainer_state.json optimizer.pt scheduler.pt; do
        [[ -s "$resume_checkpoint/$file" ]] || fail "Incomplete training state: $resume_checkpoint/$file"
    done
    resume_checkpoint=$(cd "$resume_checkpoint" && pwd)
    policy_args=(--resume_from_checkpoint "$resume_checkpoint")
fi

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0,1,2,3}
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[^,]+(,[^,]+){0,3}$ ]] || fail 'Set CUDA_VISIBLE_DEVICES to 1–4 GPU IDs.'
IFS=, read -r -a gpu_ids <<< "$CUDA_VISIBLE_DEVICES"
world_size=${#gpu_ids[@]}
export NPROC_PER_NODE=$world_size
export MASTER_PORT=${MASTER_PORT:-29731}
export MAX_PIXELS=401408
export IMAGE_MAX_TOKEN_NUM=512
export SWIFT_MEDIA_ALLOWED_DIRS="$dataset_dir"
export HF_HOME=${HF_HOME:-"$root/.cache/huggingface"}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

"$python" "$root/scripts/check_training_model.py" "$model"
"$python" - "$world_size" <<'PY'
import sys
import torch

if torch.cuda.device_count() != int(sys.argv[1]) or not torch.cuda.is_bf16_supported():
    raise SystemExit("CUDA devices or BF16 support do not match the requested launch.")
PY

mkdir -p "$root/outputs"
if [[ -n "${CHARTQA_OUTPUT_DIR:-}" ]]; then
    mkdir -- "$CHARTQA_OUTPUT_DIR" || fail "Cannot create a new output directory: $CHARTQA_OUTPUT_DIR"
    output=$(cd "$CHARTQA_OUTPUT_DIR" && pwd)
else
    output=$(mktemp -d "$root/outputs/chartqa-posttrain-${stage}-XXXXXX")
fi
log_file=${CHARTQA_LOG_FILE:-"$output/run.log"}
[[ "$log_file" == /* && ! -e "$log_file" ]] || fail "Expected a new absolute log path: $log_file"
printf 'ChartQA %s run directory: %s\n' "$stage" "$output"
cd "$dataset_dir"
common=(
    --model "$model"
    --check_model false
    --dataset "$train_file"
    --val_dataset "$dev_file"
    --tuner_type lora
    --torch_dtype bfloat16
    --attn_impl sdpa
    --freeze_vit true
    --freeze_aligner true
    --gradient_checkpointing true
    --vit_gradient_checkpointing false
    --ddp_find_unused_parameters false
    --output_dir "$output"
    --add_version false
    --max_length 2560
    --truncation_strategy delete
    --per_device_train_batch_size 1
    --per_device_eval_batch_size 1
    --max_steps "$max_steps"
    --save_strategy steps
    --save_steps "$save_steps"
    --save_only_model false
    --save_safetensors true
    --eval_strategy steps
    --eval_steps "$eval_steps"
    --logging_steps 1
    --disable_tqdm true
    --dataloader_num_workers 0
    --report_to none
    --seed "$seed"
    --data_seed "$seed"
)

if [[ "$stage" == sft ]]; then
    "$swift" sft "${common[@]}" "${policy_args[@]}" "${selection_args[@]}" \
        --learning_rate 1e-4 \
        --gradient_accumulation_steps "$sft_accumulation" \
        --lora_rank 8 \
        --lora_alpha 16 \
        --target_modules all-linear \
        2>&1 | tee "$log_file"
else
    # The generation batch is world_size * gradient_accumulation_steps.
    # Keep it a multiple of eight so each prompt has a complete reward group.
    case "$world_size" in
        1|3) accumulation=8 ;;
        2) accumulation=4 ;;
        4) accumulation=2 ;;
    esac
    "$swift" rlhf "${common[@]}" \
        --rlhf_type grpo \
        "${policy_args[@]}" \
        --ref_adapters "$sft_checkpoint" \
        --beta 0.01 \
        --template chartqa_qwen2_5_vl \
        --external_plugins "$root/scripts/chartqa_rewards.py" "$root/scripts/chartqa_rollout.py" \
        --remove_unused_columns false \
        --reward_funcs chartqa_answer chartqa_evidence chartqa_calculation chartqa_format \
        --reward_weights 1.0 0.25 0.15 0.1 \
        --use_vllm false \
        --learning_rate 2e-6 \
        --gradient_accumulation_steps "$accumulation" \
        --num_generations 8 \
        --num_generations_eval 1 \
        --max_completion_length 192 \
        --temperature 0.9 \
        --top_p 0.9 \
        --log_completions true \
        2>&1 | tee "$log_file"
fi

checkpoint="$output/checkpoint-$max_steps"
[[ -s "$checkpoint/adapter_config.json" && -s "$checkpoint/adapter_model.safetensors" ]] \
    || fail "Training exited successfully but the expected LoRA checkpoint was missing: $checkpoint."
"$python" - "$checkpoint" "$train_file" "$dataset_dir/manifest.json" "$experiment" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

checkpoint, training, manifest = map(Path, sys.argv[1:4])
with training.open("rb") as rows, manifest.open("rb") as specification:
    provenance = {
        "experiment": sys.argv[4],
        "training_sha256": hashlib.file_digest(rows, "sha256").hexdigest(),
        "dataset_manifest_sha256": hashlib.file_digest(specification, "sha256").hexdigest(),
    }
(checkpoint / "chartqa_training_source.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
PY
printf 'Completed %s. Checkpoint: %s\n' "$stage" "$checkpoint"

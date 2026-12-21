#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    printf 'Usage: bash %s PROJECT_DIR RUN_DIR E1|E2|E3 [RESUME_CHECKPOINT]\n' "$0" >&2
    exit 2
fi

project=$(cd "$1" && pwd)
run=$(cd "$2" && pwd)
code=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export CHARTQA_DATA_DIR="$project/data/chartqa-cf-formal"
export CHARTQA_EXPERIMENT=$3
model=${CHARTQA_MODEL_DIR:?Set CHARTQA_MODEL_DIR to the verified original checkpoint}
export CUDA_VISIBLE_DEVICES=${CHARTQA_TRAIN_GPUS:?Set CHARTQA_TRAIN_GPUS to two measured GPU indices}
[[ "$CUDA_VISIBLE_DEVICES" =~ ^[0-9]+,[0-9]+$ && "${CUDA_VISIBLE_DEVICES%,*}" != "${CUDA_VISIBLE_DEVICES#*,}" ]]
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CHARTQA_MAX_STEPS=1000 CHARTQA_SAVE_STEPS=250 CHARTQA_EVAL_STEPS=250
export CHARTQA_SFT_GRAD_ACCUMULATION_STEPS=4 CHARTQA_SFT_SELECT_BEST=true CHARTQA_SEED=42

case "$CHARTQA_EXPERIMENT" in
    E1) name=E1_original_4k; train=experiments/E1/sft_train.jsonl ;;
    E2) name=E2_original_8k; train=experiments/E2/sft_train.jsonl ;;
    E3) name=E3_mixed_8k; train=sft_train.jsonl ;;
    *) exit 2 ;;
esac

dest="$run/$name"
mkdir -p "$dest/logs" "$dest/metrics"
attempt=$(date +%Y%m%dT%H%M%S%N)
logs="$dest/logs/sft-$attempt"
mkdir "$logs"
export CHARTQA_LOG_FILE="$logs/swift.log"
export CHARTQA_OUTPUT_DIR="$dest/checkpoints"
unset CHARTQA_RESUME_FROM_CHECKPOINT
sha256sum "$CHARTQA_DATA_DIR/$train" "$CHARTQA_DATA_DIR/sft_dev.jsonl" \
    "$CHARTQA_DATA_DIR/manifest.json" "$model/config.json" "$model/model.safetensors.index.json" > "$logs/inputs.sha256"
if [[ $# -eq 4 ]]; then
    resume=$(realpath "$4")
    [[ "$resume" == "$dest"/checkpoints*/checkpoint-* ]] || exit 2
    sha256sum --check --strict --quiet "$dest/training-inputs.sha256"
    cmp "$logs/inputs.sha256" "$dest/training-inputs.sha256"
    export CHARTQA_RESUME_FROM_CHECKPOINT=$resume
    export CHARTQA_OUTPUT_DIR="$dest/checkpoints-resume-$attempt"
    printf '%s\n' "$resume" > "$logs/resumed-from.txt"
else
    (set -o noclobber; cat "$logs/inputs.sha256" > "$dest/training-inputs.sha256")
fi

{
    printf 'model=%s\ncheckpoints=%s\n' "$model" "$CHARTQA_OUTPUT_DIR"
    for var in CHARTQA_DATA_DIR CHARTQA_EXPERIMENT CUDA_VISIBLE_DEVICES CHARTQA_MAX_STEPS CHARTQA_SAVE_STEPS \
        CHARTQA_EVAL_STEPS CHARTQA_SFT_GRAD_ACCUMULATION_STEPS CHARTQA_SFT_SELECT_BEST CHARTQA_SEED; do
        printf '%s=%s\n' "$var" "${!var}"
    done
} > "$logs/launch.env"

nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,index,memory.total,memory.used,memory.free,utilization.gpu \
    --format=csv,noheader,nounits --loop=5 > "$logs/gpu.csv" 2> "$logs/gpu.stderr" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' EXIT

start=$(date +%s.%N)
set +e
bash "$code/scripts/run_chartqa_posttrain.sh" sft "$model" 2>&1 \
    | awk '{print systime() "\t" $0; fflush()}' | tee "$logs/console.tsv"
status=$?
set -e
printf '%s\t%s\t%s\n' "$start" "$(date +%s.%N)" "$status" > "$logs/timing.tsv"
exit "$status"

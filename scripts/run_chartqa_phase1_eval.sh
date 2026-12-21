#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    printf 'Usage: bash %s PROJECT_DIR RUN_DIR E0|E1|E2|E3 [ADAPTER]\n' "$0" >&2
    exit 2
fi

project=$(cd "$1" && pwd)
run=$(cd "$2" && pwd)
experiment=$3
adapter=${4:-}
case "$experiment" in
    E0) name=E0_base_eval; [[ -z "$adapter" ]] ;;
    E1) name=E1_original_4k; [[ -n "$adapter" ]] ;;
    E2) name=E2_original_8k; [[ -n "$adapter" ]] ;;
    E3) name=E3_mixed_8k; [[ -n "$adapter" ]] ;;
    *) exit 2 ;;
esac

model=${CHARTQA_MODEL_DIR:?Set CHARTQA_MODEL_DIR to the verified original checkpoint}
gpu_list=${CHARTQA_EVAL_GPUS:?Set CHARTQA_EVAL_GPUS to the measured GPU indices}
[[ "$gpu_list" =~ ^[0-9]+(,[0-9]+)*$ ]]
IFS=, read -r -a gpus <<< "$gpu_list"
shards=${#gpus[@]}
batch_size=${CHARTQA_EVAL_BATCH_SIZE:-4}

code=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python="$project/.venv-train/bin/python"
cli="$code/scripts/chartqa_data.py"
formal="$project/data/chartqa-cf-formal"
benchmarks="$project/data/chartqa-benchmarks"
dest="$run/$name"
mkdir -p "$dest/logs" "$dest/predictions" "$dest/metrics"
attempt=$(date +%Y%m%dT%H%M%S%N)
logs="$dest/logs/eval-$attempt"
mkdir "$logs"

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export MAX_PIXELS=401408
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

adapter_args=()
if [[ -n "$adapter" ]]; then adapter_args=(--adapter "$adapter"); fi

nvidia-smi -i "$gpu_list" --query-gpu=timestamp,index,memory.total,memory.used,memory.free,utilization.gpu \
    --format=csv,noheader,nounits --loop=5 > "$logs/gpu.csv" 2> "$logs/gpu.stderr" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' EXIT

run_split() {
    local split=$1 image_root=$2 inputs=$3
    local shard status=0 pid
    local -a worker_pids=()
    printf '%s\t%s\tstart\n' "$split" "$(date +%s.%N)" | tee -a "$logs/timing.tsv"
    for shard in "${!gpus[@]}"; do
        CUDA_VISIBLE_DEVICES=${gpus[$shard]} "$python" -B "$cli" infer \
            --model "$model" "${adapter_args[@]}" --inputs "$inputs" --image-root "$image_root" \
            --output "$dest/predictions/$split-shard-$shard.jsonl" --mode greedy --seed 42 \
            --batch-size "$batch_size" --engine-batch-size "$batch_size" --shard "$shard" --shards "$shards" \
            > "$logs/$split-shard-$shard.log" 2>&1 &
        worker_pids+=("$!")
    done
    for pid in "${worker_pids[@]}"; do
        wait "$pid" || status=1
    done
    printf '%s\t%s\t%s\n' "$split" "$(date +%s.%N)" "exit-$status" | tee -a "$logs/timing.tsv"
    return "$status"
}

run_split test-a "$benchmarks/chartqa" "$benchmarks/chartqa/inputs.jsonl"
run_split test-b "$formal" "$formal/test_inputs.jsonl"
run_split test-c "$benchmarks/chartqapro" "$benchmarks/chartqapro/inputs.jsonl"

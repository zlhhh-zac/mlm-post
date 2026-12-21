#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
    printf 'Usage: bash %s PROJECT_DIR RUN_DIR\n' "$0" >&2
    exit 2
fi

project=$(cd "$1" && pwd)
run=$(cd "$2" && pwd)
code=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
python="$project/.venv-train/bin/python"
names=(E1_original_4k E2_original_8k E3_mixed_8k)
export CHARTQA_MODEL_DIR CHARTQA_EVAL_GPUS CHARTQA_EVAL_BATCH_SIZE
source "$run/E0_base_eval/eval.env"
export CHARTQA_TRAIN_GPUS=${CHARTQA_TRAIN_GPUS:?Set CHARTQA_TRAIN_GPUS to the two assessed GPU indices}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$run/preflight/anls-0.0.2-py3-none-any.whl"
export MPLCONFIGDIR="$run/.cache/matplotlib"

score() {
    "$python" -B "$code/scripts/score_chartqa_phase1.py" "$project" "$1"
}

check_gpu_headroom() {
    local snapshot
    snapshot=$(nvidia-smi -i "$1" --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits)
    printf '%s\n' "$snapshot"
    awk -F, '$2 < 20000 { low = 1 } END { exit low }' <<< "$snapshot" \
        || { printf 'Insufficient free GPU memory for this launch.\n' >&2; return 1; }
}

baseline="$run/E0_base_eval"
if [[ ! -s "$baseline/metrics/evaluation-summary.json" ]]; then
    pid=$(cat "$baseline/worker.pid")
    until grep -q $'^test-c\t.*\texit-0$' "$baseline/logs/controller.log"; do
        status=$(ps -p "$pid" -o stat= || true)
        if [[ -z "$status" || "$status" == Z* ]]; then
            printf 'E0 controller exited before completing Test C.\n' >&2
            exit 1
        fi
        sleep 5
    done
    score "$baseline"
fi

for i in "${!names[@]}"; do
    name=${names[$i]}
    exp="E$((i + 1))"
    dest="$run/$name"
    if [[ ! -s "$dest/metrics/training-summary.json" ]]; then
        printf '%s SFT %s\n' "$(date -Iseconds)" "$exp"
        check_gpu_headroom "$CHARTQA_TRAIN_GPUS"
        bash "$code/scripts/run_chartqa_phase1_sft.sh" "$project" "$run" "$exp"
        "$python" -B "$code/scripts/record_chartqa_sft.py" "$exp" "$dest"
    fi
done

for i in "${!names[@]}"; do
    name=${names[$i]}
    exp="E$((i + 1))"
    dest="$run/$name"
    if [[ ! -s "$dest/metrics/evaluation-summary.json" ]]; then
        printf '%s evaluate %s\n' "$(date -Iseconds)" "$exp"
        check_gpu_headroom "$CHARTQA_EVAL_GPUS"
        adapter=$("$python" -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["best_checkpoint"])' \
                  "$dest/metrics/training-summary.json")
        bash "$code/scripts/run_chartqa_phase1_eval.sh" "$project" "$run" "$exp" "$adapter"
        score "$dest"
    fi
done

printf '%s All formal training and evaluation phases completed.\n' "$(date -Iseconds)"

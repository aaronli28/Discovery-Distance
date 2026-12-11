#!/usr/bin/env bash
# Qwen2.5 on the reaction world (paper Sec. 4, Table 1, App. B "Qwen2.5"): for each size, the tokenizer
# self-test, the few-shot step-0 evaluation of the base model, fine-tuning with data-order seeds 0 and 1,
# evaluation at steps 50, 100, 200, 500, 1000, 2000 (30 questions per type), and the P1-P4 analysis.
# Outputs: runs/qwen_reaction/{ckpt,results,logs}. Resumable: training resumes from <run>_latest.pt,
# evaluation skips finished questions; finished steps are skipped here.
#
#   bash scripts/qwen_reaction.sh [SIZE ...]        # default: 0.5B 1.5B 3B
#
# Hardware used for the paper: 0.5B on an Apple-silicon Mac (MPS; ~10 GB device memory with micro-batch 2,
# PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6); 1.5B and 3B on one A100 (peak ~44 GB at 3B). Checkpoints are bf16 deltas
# (0.7 GB at 0.5B, 3 GB at 1.5B, 6 GB at 3B; six per seed); the resume file is 12 bytes per trained parameter.
# The sampling batch size (--kv_budget_gb) fixes how the random stream is consumed: the 0.5B run used 1.5,
# the 1.5B and 3B runs 4.0. Results reproduce in distribution, not bit for bit, across devices.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export PYTHONUNBUFFERED=1
SIZES=${*:-0.5B 1.5B 3B}
RES=${DD_RUNS:-runs}/qwen_reaction/results
CKPT=${DD_RUNS:-runs}/qwen_reaction/ckpt

for size in $SIZES; do
    case $size in
        0.5B) train_args=(--micro 2); eval_args=(--kv_budget_gb 1.5) ;;   # learning rate 1e-4
        1.5B) train_args=(); eval_args=() ;;                              # 1e-4
        3B)   train_args=(); eval_args=() ;;                              # 3e-5 (pre-registered pilot)
        *) echo "unknown size $size" >&2; exit 2 ;;
    esac
    $PY -m discovery_distance.qwen.textworld --size "$size"
    [ -f "$RES/Q${size}_s0_fs_items.csv" ] || \
        $PY -m discovery_distance.qwen.evaluate --size "$size" --run "Q$size" --step 0 ${eval_args[@]+"${eval_args[@]}"}
    runs=()
    for seed in 0 1; do
        run=Q${size}_seed${seed}
        runs+=("$run")
        [ -f "$CKPT/${run}_s2000.pt" ] || \
            $PY -m discovery_distance.qwen.train --size "$size" --seed "$seed" ${train_args[@]+"${train_args[@]}"}
        for step in 50 100 200 500 1000 2000; do
            [ -f "$RES/${run}_s${step}_items.csv" ] || \
                $PY -m discovery_distance.qwen.evaluate --size "$size" --run "$run" --step "$step" ${eval_args[@]+"${eval_args[@]}"}
        done
    done
    $PY -m discovery_distance.qwen.analyze --prefix "Q$size" --runs "${runs[@]}"
done

#!/usr/bin/env bash
# Qwen2.5 on the inventing corpus (paper Sec. 5, Fig. 2b-e, App. D, Table D.1, Fig. D.4): every reported run
# (split seed 0): fixed and inventing corpora at 0.5B, 1.5B, 3B (data-order seeds 0 and 1) and 7B (seed 0),
# the varied corpus at 0.5B and 1.5B (seeds 0 and 1); one few-shot step-0 evaluation per size; family
# masses at steps 50, 100, 200, 500, 1000, 2000 (30 questions per type); then the L1-L3 / C1-C2 analysis.
# Outputs: runs/qwen_invention/{ckpt,results,logs}. Finished evaluations are skipped.
#
#   bash scripts/qwen_invention.sh [SIZE ...]        # default: 0.5B 1.5B 3B 7B
#
# Hardware used for the paper: one H100 or L40 (48 GB) per run at 0.5B-3B; 7B needs a ~141 GB GPU (H200;
# peak 126.5 GB, 1.4 s per step), both of its embeddings frozen. Checkpoints are bf16 deltas (13 GB each at
# 7B); delete them after evaluation if disk is short. Runs keep no resume state here (--resume_every 0;
# it would be 12 bytes per trained parameter, ~80 GB at 7B).
# For the 7B download, plain HTTP one file at a time avoided host-memory exhaustion:
#   HF_HUB_DISABLE_XET=1 HF_HUB_ENABLE_HF_TRANSFER=0, then HF_HUB_OFFLINE=1 for training and evaluation.
# The trigram comparison (secondary) needs the trigram on the same streams:
#   python -m discovery_distance.invention.counting --corpus {fixed,inventing} --split_seed 0 --qwen_schedule
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export PYTHONUNBUFFERED=1
SIZES=${*:-0.5B 1.5B 3B 7B}
RES=${DD_RUNS:-runs}/qwen_invention/results
CKPT=${DD_RUNS:-runs}/qwen_invention/ckpt

for size in $SIZES; do
    case $size in
        0.5B|1.5B) runs="fixed:0 fixed:1 inventing:0 inventing:1 varied:0 varied:1" ;;
        3B)        runs="fixed:0 fixed:1 inventing:0 inventing:1" ;;
        7B)        runs="fixed:0 inventing:0" ;;
        *) echo "unknown size $size" >&2; exit 2 ;;
    esac
    $PY -m discovery_distance.qwen.textworld --size "$size" --corpus inventing
    [ -f "$RES/Q${size}_s0_fs_families.csv" ] || \
        $PY -m discovery_distance.qwen.evaluate_families --size "$size" --run "Q$size" --step 0
    for spec in $runs; do
        corpus=${spec%:*}; seed=${spec#*:}
        run=Q${size}_${corpus}_seed${seed}
        if [ ! -f "$RES/${run}_s2000_families.csv" ] && [ ! -f "$CKPT/${run}_s2000.pt" ]; then
            $PY -m discovery_distance.qwen.train --size "$size" --corpus "$corpus" --seed "$seed" --resume_every 0
        fi
        for step in 50 100 200 500 1000 2000; do
            [ -f "$RES/${run}_s${step}_families.csv" ] || \
                $PY -m discovery_distance.qwen.evaluate_families --size "$size" --run "$run" --step "$step"
        done
    done
done

# Trigram on the same document streams (secondary comparison; its draws share the analysis's random stream,
# so it is needed for the reported 1.5B-7B intervals to reproduce exactly).
T=${DD_RUNS:-runs}/invention/results
for corpus in fixed inventing; do
    [ -f "$T/counting_qwen_${corpus}_sp0.csv" ] || \
        $PY -m discovery_distance.invention.counting --corpus "$corpus" --split_seed 0 --qwen_schedule
done
$PY -m discovery_distance.qwen.analyze_invention \
    --trigram "$T/counting_qwen_fixed_sp0.csv" "$T/counting_qwen_inventing_sp0.csv"

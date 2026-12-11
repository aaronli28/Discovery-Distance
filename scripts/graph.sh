#!/bin/bash
# Appendix C (graph world): every reported run, measurement and summary.
#     bash scripts/graph.sh            (from the repository root; outputs under ${DD_RUNS:-runs}/graph/)
# Training resumes from runs/graph/ckpt/<name>_latest.pt and is skipped once <name>.pt exists;
# each evaluation is skipped if its output exists. The Qwen arm needs `pip install -e .[qwen]`.
set -e
PY=${PY:-python}
M="$PY -m discovery_distance.graph"
RES=${DD_RUNS:-runs}/graph/results
CK=${DD_RUNS:-runs}/graph/ckpt
STEPS="500 1000 2000 4000 8000"

run() {  # name, training flags...; then evaluate every checkpoint on 30 questions per type
  local name=$1; shift
  $M.train --name "$name" "$@"
  for s in $STEPS; do
    [ -f "$RES/${name}_s${s}_items.csv" ] || $M.evaluate --ckpt "$CK/${name}_s${s}.pt"
  done
  local extra=""; [ "$name" = XM3 ] && extra="--matrix"   # 36 forced shortcuts x 30 gap questions
  [ -f "$RES/${name}_items.csv" ] || $M.evaluate --ckpt "$CK/${name}.pt" $extra
}

run XM3                                   # main run: 3.5M parameters, graph seed 0, model seed 0
run XM3s2  --seed 2                       # model-seed replicate
run XM3r1  --seed 1 --world_seed 1        # second graph and seed
run XM3L   --d 384 --layers 6 --lr 6e-4   # 11.6M parameters
run XM3wd5 --wd 0.5                       # stronger weight decay
run XM3ls  --label_smoothing 0.05         # label-smoothed control

$M.counting                               # Witten-Bell counters of order 2-6 on the same documents
$M.analyze                                # summary numbers and the coverage table
$M.gate                                   # pre-registered gate and the forcing matrix
$M.figure                                 # Figure C.1

# Pretrained arm: Qwen2.5-0.5B fine-tuned on the same world rendered as text (one seed, 1k steps)
$M.qwen.text                              # tokenisation and round-trip self-test
[ -f "$CK/Q05_s1000.pt" ] || $M.qwen.train --name Q05 --steps 1000
for s in 0 50 100 200 500 1000; do
  [ -f "$RES/Q05_s${s}_items.csv" ] || $M.qwen.evaluate --name Q05 --step $s
done
$M.qwen.analyze --name Q05

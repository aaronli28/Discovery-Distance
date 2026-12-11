#!/usr/bin/env bash
# Experiment 2 (Section 5, Appendix D), toy models: the four corpora on four random family splits, plus a
# model-seed replication of the fixed and inventing corpora. Outputs go to $DD_RUNS/invention.
# 24 runs of about an hour each; they are independent, so they can be spread over several GPUs.
set -euo pipefail
PY=${PY:-python}
CK=${DD_RUNS:-runs}/invention/ckpt
RES=${DD_RUNS:-runs}/invention/results
STEPS="500 1000 2000 4000 8000"

run() {  # run CORPUS SPLIT MODEL_SEED
  local name=$1_sp$2; [ "$3" != 0 ] && name=${name}_ms$3
  [ -f "$CK/$name.pt" ] || $PY -m discovery_distance.reaction.train --name "$name" --corpus "$1" --split_seed "$2" --seed "$3"
  for s in $STEPS; do
    [ -f "$RES/${name}_s${s}_families.csv" ] || $PY -m discovery_distance.invention.evaluate --ckpt "$CK/${name}_s$s.pt"
  done
  [ -f "$RES/${name}_families.csv" ] || $PY -m discovery_distance.invention.evaluate --ckpt "$CK/$name.pt" --gate
  # proposing / choosing / executing split at the final checkpoint (Figure D.3)
  [ -f "$RES/${name}_items.csv" ] || $PY -m discovery_distance.reaction.evaluate --ckpt "$CK/$name.pt"
}

$PY -m discovery_distance.invention.world            # built-in checks of the four corpora
for split in 0 1 2 3; do
  for corpus in fixed inventing varied inventing2x; do
    run $corpus $split 0
    [ -f "$RES/counting_${corpus}_sp$split.csv" ] || $PY -m discovery_distance.invention.counting --corpus $corpus --split_seed $split
  done
  run fixed $split 1
  run inventing $split 1
done
$PY -m discovery_distance.invention.analyze

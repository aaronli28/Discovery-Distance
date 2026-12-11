#!/usr/bin/env bash
# Experiment 1 (Section 4, Appendix B): transformers trained from scratch on the reaction world.
# Every reported run, its measurements and the analysis. Outputs go to $DD_RUNS/reaction (default runs/reaction).
# Each 3.47M-parameter run trains in about an hour on one GPU or an Apple-silicon Mac; evaluating a checkpoint
# takes a few minutes. Steps whose output already exists are skipped, so the script can be re-run after a stop.
set -euo pipefail
PY=${PY:-python}
CK=${DD_RUNS:-runs}/reaction/ckpt
RES=${DD_RUNS:-runs}/reaction/results
STEPS="500 1000 2000 4000 8000"

train() {  # train NAME [train.py arguments]
  local name=$1; shift
  [ -f "$CK/$name.pt" ] || $PY -m discovery_distance.reaction.train --name "$name" "$@"
}
evaluate() {  # evaluate NAME: every checkpoint, 40 questions per type
  for s in $STEPS; do
    [ -f "$RES/$1_s${s}_items.csv" ] || $PY -m discovery_distance.reaction.evaluate --ckpt "$CK/$1_s$s.pt"
  done
  [ -f "$RES/$1_items.csv" ] || $PY -m discovery_distance.reaction.evaluate --ckpt "$CK/$1.pt"
  [ -f "$RES/gate_$1_s1000.json" ] || $PY -m discovery_distance.reaction.gate --ckpt "$CK/$1_s1000.pt"
}

# Main runs: (world seed, model seed) = (0, 0), (1, 1), (0, 2), (2, 2).
train RW2   --world_seed 0 --seed 0
train RW2r1 --world_seed 1 --seed 1
train RW2s2 --world_seed 0 --seed 2
train RW2r2 --world_seed 2 --seed 2
for run in RW2 RW2r1 RW2s2 RW2r2; do evaluate $run; done

# Robustness: second never-used family (three-species shortcuts), 0.9M and 11.6M parameters, label smoothing.
train RW2t   --world_seed 0 --seed 0 --held_out triad
train RW2tr1 --world_seed 1 --seed 1 --held_out triad
train RW2S   --world_seed 0 --seed 0 --d 128 --layers 4 --heads 4
train RW2Sr1 --world_seed 1 --seed 1 --d 128 --layers 4 --heads 4
train RW2L   --world_seed 0 --seed 0 --d 384 --layers 6 --heads 8 --lr 6e-4
train RW2Lr1 --world_seed 1 --seed 1 --d 384 --layers 6 --heads 8 --lr 6e-4
train RW2ls  --world_seed 0 --seed 0 --label_smoothing 0.05
for run in RW2t RW2tr1 RW2S RW2Sr1 RW2L RW2Lr1 RW2ls; do evaluate $run; done

# Counting learners on each main run's exact training stream (Proposition 4, Figure 1c).
for spec in "0 0" "1 1" "0 2" "2 2"; do
  set -- $spec
  [ -f "$RES/counting_w$1m$2_items.csv" ] || $PY -m discovery_distance.reaction.counting --world_seed $1 --model_seed $2
done

# Decoding: truncation along training, temperature at the final checkpoint, tilt (closed form).
for run in RW2 RW2r1 RW2s2 RW2r2; do
  [ -f "$RES/truncation_$run.csv" ] || $PY -m discovery_distance.reaction.decoding truncation \
      --ckpts $(for s in $STEPS; do echo "$CK/${run}_s$s.pt"; done) "$CK/$run.pt"
  [ -f "$RES/temperature_$run.csv" ] || $PY -m discovery_distance.reaction.decoding temperature \
      --ckpt "$CK/$run.pt" --temps 1 1.5 2 3
done
$PY -m discovery_distance.reaction.tilt

# Pre-registered weight-decay test (prereg/weight_decay.md): constant learning rate, 48k / 24k steps.
WD_SAVE=500,1000,2000,4000,8000,12000,16000,24000,32000,40000
train RW2c_wd0.1  --steps 48000 --schedule constant --wd 0.1  --save_at $WD_SAVE
train RW2c_wd0.03 --steps 24000 --schedule constant --wd 0.03 --save_at $WD_SAVE
train RW2c_wd0    --steps 24000 --schedule constant --wd 0    --save_at $WD_SAVE
$PY -m discovery_distance.reaction.weight_decay measure RW2c_wd0.1 RW2c_wd0.03 RW2c_wd0
$PY -m discovery_distance.reaction.weight_decay analyze

$PY -m discovery_distance.reaction.analyze

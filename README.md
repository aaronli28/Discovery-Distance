# Discovery Distance

Code for **"Discovery Distance: Imitation Training Moves Models Away from Ideas Absent from Their Data"**
(Aaron Li and Viraj Singh, Harvard CS 2823r).

Benchmarks for AI-driven research report *whether* a model reaches a discovery, not *how far away* it was.
We measure that distance in bits,

$$S_M(D \mid q) = -\log_2 P_M(D \mid q),$$

the negative log-probability that a model's sampling process produces a verifier-accepted solution $D$ to
question $q$. Each bit doubles the budget of a best-of-$N$ search. We study discoveries that need a
**shortcut**: a new technique, built from familiar moves, that the training data never use. In synthetic
worlds whose data-generating program is known exactly, we show that imitation training keeps models able to
*recognize* the right never-used shortcut but teaches them to stop *proposing* one. We also show that a corpus
which keeps introducing new shortcuts slows this recession without stopping it.

## Repository layout

```
discovery_distance/
  common/        transformer, sampling and teacher forcing, the shared training loop, statistics, paths
  reaction/      Experiment 1: the reaction world, with transformers trained from scratch (Section 4, App. B)
  invention/     Experiment 2: the inventing corpus, toy models (Section 5, App. D)
  qwen/          Qwen2.5 fine-tuned on the reaction world (Table 1) and the inventing corpus (Figure 2, App. D)
  graph/         the graph world (App. C), including its Qwen2.5-0.5B arm (graph/qwen/)
  paper_figures.py   draws every figure of the paper from the measurements
scripts/         run recipes reproducing every reported run (reaction.sh, invention.sh, graph.sh, qwen_*.sh)
prereg/          the pre-registrations, verbatim
tests/           fast tests of the worlds, verifiers, samplers and statistics
```

| Paper | Code |
|---|---|
| Distance, Prop. 2 (distance is compute), coverage | `common/stats.py` (`surprisal_ci`, `log2_budget_half`, `coverage`) |
| Shortcuts, base / comb / gap questions, P_*, verifier | `reaction/world.py`, `graph/world.py` |
| Eq. (1): proposal, direction, choice, execution | `reaction/evaluate.py` (exact first-line masses, stratified distance), `reaction/analyze.py` |
| Prop. 4: counting learners (Witten–Bell orders 2–6, unbounded, PPM-C) | `reaction/counting.py`, `graph/counting.py`, `invention/counting.py` |
| Pre-registered gate (can the model use a shortcut it is handed?) | `reaction/gate.py`, `graph/gate.py` |
| Cor. 6: truncation and temperature | `reaction/decoding.py` |
| Label-free and family tilt | `reaction/tilt.py` |
| Weight decay (App. A.4, pre-registered) | `reaction/weight_decay.py` |
| Table 1, App. B Qwen tests P1–P4 | `qwen/train.py`, `qwen/evaluate.py`, `qwen/analyze.py` |
| Section 5 toy tests T1–T3, Addenda A and B | `invention/world.py`, `invention/evaluate.py`, `invention/analyze.py` |
| Section 5 Qwen tests L1–L3, Table D.1, Figure D.4 | `qwen/evaluate_families.py`, `qwen/analyze_invention.py` |
| App. C graph world | `graph/` |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"          # from-scratch experiments
pip install -e ".[qwen]"          # adds transformers for the Qwen2.5 experiments
pytest -q                         # about 20 seconds (Qwen tests skip without transformers)
```

The device is picked automatically (CUDA, then Apple MPS, then CPU); set `DD_DEVICE` to override it. Every
script writes to `$DD_RUNS` (default `./runs`), one directory per experiment:
`runs/<experiment>/{ckpt,results,logs}`.

## Reproducing the paper

Each recipe in `scripts/` lists every reported run in order. Steps whose output already exists are skipped,
so a recipe can be stopped and restarted.

```bash
bash scripts/reaction.sh          # Experiment 1, from scratch: 11 runs, counters, decoding, tilt, weight decay
bash scripts/invention.sh         # Experiment 2, toy models: 4 corpora x 4 family splits + seed replication
bash scripts/graph.sh             # Appendix C
bash scripts/qwen_reaction.sh     # Table 1: Qwen2.5 0.5B / 1.5B / 3B on the reaction world
bash scripts/qwen_invention.sh    # Figure 2 (b)-(e): Qwen2.5 0.5B-7B on the inventing corpora
python -m discovery_distance.paper_figures    # runs/figures/*.pdf (Figure C.1: runs/graph/results/fig_graph.pdf)
```

To run a single step:

```bash
python -m discovery_distance.reaction.train --name RW2 --world_seed 0 --seed 0
python -m discovery_distance.reaction.evaluate --ckpt runs/reaction/ckpt/RW2_s1000.pt
python -m discovery_distance.reaction.gate --ckpt runs/reaction/ckpt/RW2_s1000.pt
python -m discovery_distance.reaction.analyze
```

**Compute.**
- From-scratch models (0.9M–11.6M parameters) train in about an hour each, for 12k steps, on one GPU or an
  Apple-silicon Mac.
- Qwen2.5 fine-tuning runs 2,000 steps with the embeddings frozen. 0.5B–3B fit on one 48–80 GB GPU. 7B
  (untied embeddings, both frozen, fp32 AdamW) needs one 141 GB GPU.

**Determinism.** The worlds, corpora, test questions and training batches are fixed by their seeds. The
from-scratch training loop and the measurement code were checked against the code that produced the paper:
on the same seeds and checkpoints they give identical batches, weights (on CPU), samples and
measurements. The pre-registered analyses consume their bootstrap random streams in the original order, so
they reproduce the reported intervals exactly. GPU kernels are not bit-deterministic, so a retrained model
matches the paper's to within run-to-run noise rather than bit for bit.

## Names

| Paper | Code |
|---|---|
| shortcut | `shortcut` (a DEF line `DEF m o_x o_y [o_z] SEP`) |
| never-used family (the A+B shortcuts) | `world.new` (`held_out="pair"`); the robustness family is `held_out="triad"` |
| proposal bits A | `-log2 p_def_new` |
| main runs | `RW2` (world 0, model 0), `RW2r1` (1, 1), `RW2s2` (0, 2), `RW2r2` (2, 2) |
| Fixed / Inventing / Varied / Inventing 2× corpus | `--corpus fixed / inventing / varied / inventing2x` (pre-registered as A0–A3) |
| families H, C, D1–D4, U | `InventingWorld.members("H")` etc. |

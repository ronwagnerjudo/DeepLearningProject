#!/usr/bin/env bash
# run_all2.sh — remaining experiments after E3, the FID floors, and E1 completed.
#
# Reordered from run_all.sh: Track A runs FIRST. It is the controlled test of the paper's
# central claim and the longest job, and unlike the pretrained-model sweeps it is unaffected by
# the FID floor problem — small models trained for 8K steps score far above the floor, so the
# metric has plenty of resolution there.
#
#   bash scripts/repa/run_all2.sh 2>&1 | tee -a experiments/runs/run_all.log

set -u
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
step() { echo; echo "=============== $* ==============="; date; }

# Track A — identical in every respect but --proj-coeff. SiT-S/2 @ batch 16 chosen by
# measurement (0.92 s/step); SiT-B/2 needs 5.5h/arm, and B/2 @ batch 32 collapses to 69 s/step
# under memory pressure on 16 GB.
TRAIN_ARGS="--model SiT-S/2 --batch-size 16 --max-train-steps 8000 --ckpt-every 2000 --seed 0"

step "Track A: REPA ON (proj-coeff 0.5)"
$PY -u scripts/repa/train_small.py --exp-name repa-on --proj-coeff 0.5 $TRAIN_ARGS \
    || echo "STEP FAILED: train repa-on"

step "Track A: REPA OFF (proj-coeff 0.0)"
$PY -u scripts/repa/train_small.py --exp-name repa-off --proj-coeff 0.0 $TRAIN_ARGS \
    || echo "STEP FAILED: train repa-off"

step "Track A: FID vs training step"
$PY -u scripts/repa/eval_checkpoints.py --runs train-repa-on,train-repa-off --model SiT-S/2 \
    --num-samples 200 --num-steps 50 --cfg-scale 1.8 --batch-size 8 --dtype fp16 \
    --name trackA_fid || echo "STEP FAILED: trackA fid"

step "Track A: alignment probe on both trained arms"
for arm in repa-on repa-off; do
  ckpt="experiments/runs/train-$arm/checkpoint-008000.pt"
  if [ -f "$ckpt" ]; then
    $PY -u scripts/repa/alignment_probe.py --model SiT-S/2 --ckpt "$ckpt" --ckpt-key ema \
        --num-images 256 --timesteps 0.5 --batch 16 --label "$arm" \
        || echo "STEP FAILED: alignment $arm"
  else
    echo "STEP SKIPPED: alignment $arm (no checkpoint)"
  fi
done

# E2 — guidance sweep. n=200 (floor 72.11). The mid-range points may well hit the floor, but the
# extremes (cfg 1.0 and 4.0) should be clearly worse, so the shape stays informative.
step "E2: CFG sweep (200 samples x 5) at NFE=20"
$PY -u scripts/repa/run_sweep.py --sweep cfg --values 1.0,1.35,1.8,2.5,4.0 --num-samples 200 \
    --fixed-steps 20 --batch-size 4 --dtype fp16 --keep-images || echo "STEP FAILED: cfg sweep"

step "Track B: partial fine-tune of SiT-XL/2"
$PY -u scripts/repa/finetune_xl.py --steps 200 --batch-size 4 --grad-accum 4 \
    --train-last-blocks 4 --learning-rate 1e-5 --proj-coeff 0.5 \
    || echo "STEP FAILED: finetune"

step "Track B: baseline vs fine-tuned"
$PY -u scripts/repa/eval_checkpoints.py --model SiT-XL/2 --num-samples 200 \
    --num-steps 20 --cfg-scale 1.8 --batch-size 4 --dtype fp16 --save-grid 10 \
    --name finetune_fid --explicit \
    "baseline:0:paper_code/REPA/pretrained_models/last.pt" \
    "finetuned:200:experiments/runs/finetune-xl/ema_finetuned.pt" \
    || echo "STEP FAILED: finetune eval"

step "Figures + deck"
$PY -u scripts/repa/make_figures.py || echo "STEP FAILED: figures"
$PY -u scripts/presentation_scripter.py --format both || echo "STEP FAILED: deck"

step "ALL DONE"

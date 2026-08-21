#!/usr/bin/env bash
# run_all.sh — the full overnight experiment batch, in dependency order.
#
# One GPU means everything is serial. Ordered so the highest-value, cheapest results land first,
# and so a failure late in the night still leaves the earlier results on disk. Each step is
# allowed to fail without killing the chain: partial results beat no results.
#
#   bash scripts/repa/run_all.sh 2>&1 | tee experiments/runs/run_all.log

set -u
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
step() { echo; echo "=============== $* ==============="; date; }

# E3 first: it is the mechanism result, needs no training, and takes ~20 min.
step "E3: alignment probe (SiT-XL/2, 256 images)"
$PY -u scripts/repa/alignment_probe.py --num-images 256 --timesteps 0.1,0.3,0.5,0.7 \
    --batch 8 --label pretrained-xl2 || echo "STEP FAILED: alignment probe"

# FID floor at the sample count the sweeps use — makes every later FID readable.
step "FID floor at n=200"
$PY -u scripts/repa/eval_fid.py --sanity --sanity-n 200 --sanity-label fid_floor_200 \
    || echo "STEP FAILED: fid floor"

step "E1: NFE sweep (100 samples x 4)"
$PY -u scripts/repa/run_sweep.py --sweep nfe --values 10,20,50,100 --num-samples 100 \
    --fixed-cfg 1.8 --batch-size 4 --dtype fp16 || echo "STEP FAILED: nfe sweep"

# Choose the NFE for E2 by a stated rule: the cheapest setting within 5% of the best FID.
step "Choosing NFE for the CFG sweep"
CHOSEN_NFE=$($PY - <<'PYEOF'
import json, pathlib
p = pathlib.Path("reports/sweeps/nfe_sweep.json")
try:
    pts = json.loads(p.read_text())["points"]
    best = min(x["fid"] for x in pts)
    ok = [x for x in pts if x["fid"] <= 1.05 * best]
    print(int(min(x["num_steps"] for x in ok)))
except Exception:
    print(20)
PYEOF
)
echo "chosen NFE = $CHOSEN_NFE (cheapest within 5% of best FID)"

step "E2: CFG sweep (200 samples x 5) at NFE=$CHOSEN_NFE"
$PY -u scripts/repa/run_sweep.py --sweep cfg --values 1.0,1.35,1.8,2.5,4.0 --num-samples 200 \
    --fixed-steps "$CHOSEN_NFE" --batch-size 4 --dtype fp16 || echo "STEP FAILED: cfg sweep"

# Track A — the controlled comparison. Identical but for --proj-coeff.
# SiT-S/2 @ batch 16 chosen by measurement (0.92 s/step); SiT-B/2 needs 5.5h/arm and
# B/2 @ batch 32 collapses to 69 s/step from memory pressure on 16 GB.
TRAIN_ARGS="--model SiT-S/2 --batch-size 16 --max-train-steps 8000 --ckpt-every 2000 --seed 0"
step "Track A: REPA ON (proj-coeff 0.5)"
$PY -u scripts/repa/train_small.py --exp-name repa-on --proj-coeff 0.5 $TRAIN_ARGS \
    || echo "STEP FAILED: train repa-on"

step "Track A: REPA OFF (proj-coeff 0.0)"
$PY -u scripts/repa/train_small.py --exp-name repa-off --proj-coeff 0.0 $TRAIN_ARGS \
    || echo "STEP FAILED: train repa-off"

step "Track A: FID vs training step"
$PY -u scripts/repa/eval_checkpoints.py --runs train-repa-on,train-repa-off --model SiT-S/2 \
    --num-samples 200 --num-steps 50 --cfg-scale 1.8 --batch-size 4 --dtype fp16 \
    --name trackA_fid || echo "STEP FAILED: trackA fid"

step "Track A: alignment probe on both trained arms"
for arm in repa-on repa-off; do
  ckpt="experiments/runs/train-$arm/checkpoint-008000.pt"
  [ -f "$ckpt" ] && $PY -u scripts/repa/alignment_probe.py --model SiT-S/2 --ckpt "$ckpt" \
      --num-images 256 --timesteps 0.5 --batch 16 --label "$arm" \
      || echo "STEP SKIPPED/FAILED: alignment $arm"
done

# Track B — partial fine-tune of the released XL/2. Effective batch 16 (4 x 4):
# the smoke test measured ~0.62 s per sample, so 200 steps is ~35 min.
step "Track B: partial fine-tune of SiT-XL/2"
$PY -u scripts/repa/finetune_xl.py --steps 200 --batch-size 4 --grad-accum 4 \
    --train-last-blocks 4 --learning-rate 1e-5 --proj-coeff 0.5 \
    || echo "STEP FAILED: finetune"

step "Track B: baseline vs fine-tuned"
$PY -u scripts/repa/eval_checkpoints.py --model SiT-XL/2 --num-samples 200 \
    --num-steps "$CHOSEN_NFE" --cfg-scale 1.8 --batch-size 4 --dtype fp16 --save-grid 10 \
    --name finetune_fid --explicit \
    "baseline:0:paper_code/REPA/pretrained_models/last.pt" \
    "finetuned:200:experiments/runs/finetune-xl/ema_finetuned.pt" \
    || echo "STEP FAILED: finetune eval"

step "Figures + deck"
$PY -u scripts/repa/make_figures.py || echo "STEP FAILED: figures"
$PY -u scripts/presentation_scripter.py --format both || echo "STEP FAILED: deck"

step "ALL DONE"

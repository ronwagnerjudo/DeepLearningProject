#!/usr/bin/env bash
# run_all3.sh — recovery pass, queued behind run_all2.sh.
#
# Two things need redoing:
#
#   1. The CFG sweep. It was killed three points in (my mistake — I terminated the wrong PID
#      while clearing up a stale waiter). The two completed points survived because run_sweep
#      writes after every point, but their s/img timings were measured under heavy contention
#      (74 and 28 s/img against E1's uncontended 7.7 s/img at the same NFE), so the whole sweep
#      is re-run rather than patched. FID values do not depend on wall clock, but the reported
#      throughput does, and a sweep whose points were timed under different conditions is not a
#      sweep.
#
#   2. The FID bootstrap. Running it alongside GPU sampling was a mistake: between the 2.7 GB
#      model, the 771 MB reference batch held in RAM, and the bootstrap's own copies, a 16 GB
#      machine starts swapping and everything slows by ~10x. It runs alone here.
#
# Waits for run_all2.sh to exit first so nothing overlaps.
#
#   nohup bash scripts/repa/run_all3.sh >> experiments/runs/run_all.log 2>&1 &

set -u
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
step() { echo; echo "=============== $* ==============="; date; }

step "Waiting for run_all2.sh to finish"
while pgrep -f "run_all2.sh" > /dev/null; do sleep 60; done
echo "run_all2.sh has exited; starting recovery pass"

step "E2 (re-run): CFG sweep, uncontended"
$PY -u scripts/repa/run_sweep.py --sweep cfg --values 1.0,1.35,1.8,2.5,4.0 --num-samples 200 \
    --fixed-steps 20 --batch-size 4 --dtype fp16 --keep-images \
    || echo "STEP FAILED: cfg sweep rerun"

step "FID bootstrap (Track A), running alone"
$PY -u scripts/repa/bootstrap_fid.py --sweep trackA_fid --resamples 12 \
    || echo "STEP FAILED: bootstrap"

step "Figures + deck (final)"
$PY -u scripts/repa/make_figures.py || echo "STEP FAILED: figures"
$PY -u scripts/presentation_scripter.py --format both || echo "STEP FAILED: deck"

step "Paper vs ours comparison table"
$PY -u scripts/data_pipeline_manager.py compare \
    --paper FID=1.42 --ours FID=77.30 \
    --note "NOT comparable: paper is ADM/TensorFlow FID-50k on full ImageNet-256; ours is torchmetrics FID-200 on 10 Imagenette classes, where 200 real held-out images themselves score 72.1. Included only to make the difference in protocol explicit." \
    || echo "STEP FAILED: compare"

step "RECOVERY PASS DONE"

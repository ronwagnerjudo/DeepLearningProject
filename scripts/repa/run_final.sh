#!/usr/bin/env bash
# run_final.sh — CFG sweep with the memory leak fixed, then the remaining deliverables.
#
# The previous attempt degraded from 57 to 426 s/image across two points: neither the sweep loop
# nor inception_score released memory between configurations, so cached MPS allocations and a
# freshly-built ~200 MB Inception network accumulated until the machine was 2.46 GB into swap
# and thrashing. run_sweep.py now frees the sample array and the MPS cache after each point, and
# the Inception metric is built once per device instead of per call.
set -u
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
step() { echo; echo "=============== $* ==============="; date; }

step "E2 (fixed): CFG sweep"
$PY -u scripts/repa/run_sweep.py --sweep cfg --values 1.0,1.35,1.8,2.5,4.0 --num-samples 200 \
    --fixed-steps 20 --batch-size 4 --dtype fp16 --no-fused-attn || echo "STEP FAILED: cfg sweep"

step "FID bootstrap (Track A)"
$PY -u scripts/repa/bootstrap_fid.py --sweep trackA_fid --resamples 12 \
    || echo "STEP FAILED: bootstrap"

step "Figures + deck (final)"
$PY -u scripts/repa/make_figures.py || echo "STEP FAILED: figures"
$PY -u scripts/presentation_scripter.py --format both || echo "STEP FAILED: deck"

step "FINAL PASS DONE"

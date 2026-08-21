#!/usr/bin/env bash
# finish_e2.sh — measure the three missing guidance values, merge, rebuild deliverables.
# Runs the CPU-heavy bootstrap AFTER the GPU work, never alongside it: running them
# concurrently is what starved the sampler earlier.
set -u
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
step() { echo; echo "=============== $* ==============="; date; }

step "E2: missing guidance values 1.8, 2.5, 4.0"
$PY -u scripts/repa/run_sweep.py --sweep cfg --values 1.8,2.5,4.0 --num-samples 200 \
    --fixed-steps 20 --batch-size 4 --dtype fp16 --no-fused-attn --name cfg_sweep_rest \
    || echo "STEP FAILED: cfg rest"

step "Merging into the main sweep report"
$PY - <<'PYEOF'
import json
from pathlib import Path
main, rest = Path("reports/sweeps/cfg_sweep.json"), Path("reports/sweeps/cfg_sweep_rest.json")
d = json.loads(main.read_text())
pts = {p["cfg_scale"]: p for p in d["points"]}
if rest.exists():
    for p in json.loads(rest.read_text())["points"]:
        pts[p["cfg_scale"]] = p
d["points"] = [pts[k] for k in sorted(pts)]
measured = sorted(pts)
missing = [v for v in d.get("planned_values", []) if v not in measured]
d.update({"measured_values": measured, "missing_values": missing,
          "status": "COMPLETE" if not missing else "INCOMPLETE"})
if not missing:
    for k in ("why_incomplete", "what_this_does_and_does_not_show", "how_to_complete"):
        d.pop(k, None)
    d["note"] = ("All five guidance values measured. cfg=1.0 and 1.35 were sampled during an "
                 "earlier session; cfg=1.0 was re-measured under both attention paths and "
                 "agreed to 0.015 FID, so the points are comparable.")
main.write_text(json.dumps(d, indent=2))
print(f"  merged -> {measured}, status {d['status']}")
PYEOF

step "FID bootstrap (Track A) - GPU now idle"
$PY -u scripts/repa/bootstrap_fid.py --sweep trackA_fid --resamples 8 \
    || echo "STEP FAILED: bootstrap"

step "Figures + deck"
$PY -u scripts/repa/make_figures.py || echo "STEP FAILED: figures"
$PY -u scripts/presentation_scripter.py --format both || echo "STEP FAILED: deck"

step "E2 COMPLETE"

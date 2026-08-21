#!/usr/bin/env bash
# complete_cfg_sweep.sh — finish the guidance sweep once the machine is healthy again.
#
# The sweep stopped at 2 of 5 guidance values because sampling throughput on this machine fell
# from 7.7 s/image to over 200 s/image after ~6 days of continuous load. The regression
# reproduced across fused and unfused attention and across fresh processes, so it is
# environmental (most plausibly sustained thermal throttling on a passively-cooled M1).
#
# BEFORE RUNNING: reboot, or at least leave the machine idle and cool for a few hours.
#
#   bash scripts/repa/complete_cfg_sweep.sh
#
# At a healthy ~8 s/image this takes about 1.3 hours for the three missing values.

set -u
cd "$(dirname "$0")/../.."
PY=.venv/bin/python

echo "=== 1/4  Checking throughput before committing to a long run ==="
$PY -u scripts/repa/bench_throughput.py --steps 20 --batches 4 --dtypes fp16 || exit 1
cat <<'NOTE'

Day-1 reference for this config was ~1.4 s/forward (unfused, fp16).
If the number above is far from that, the machine has not recovered - stop here, because each
sweep point costs 200 images and the run will not finish in useful time.

NOTE
read -r -p "Continue with the sweep? [y/N] " reply
[ "$reply" = "y" ] || { echo "aborted"; exit 0; }

echo "=== 2/4  Sampling the three missing guidance values ==="
$PY -u scripts/repa/run_sweep.py --sweep cfg --values 1.8,2.5,4.0 --num-samples 200 \
    --fixed-steps 20 --batch-size 4 --dtype fp16 --no-fused-attn --name cfg_sweep_rest || exit 1

echo "=== 3/4  Merging into the main sweep report ==="
$PY - <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts/repa"); sys.path.insert(0, "scripts")
main = Path("reports/sweeps/cfg_sweep.json")
rest = Path("reports/sweeps/cfg_sweep_rest.json")
d = json.loads(main.read_text())
pts = {p["cfg_scale"]: p for p in d["points"]}
for p in json.loads(rest.read_text())["points"]:
    pts[p["cfg_scale"]] = p
d["points"] = [pts[k] for k in sorted(pts)]
measured = sorted(pts)
missing = [v for v in d.get("planned_values", []) if v not in measured]
d["measured_values"] = measured
d["missing_values"] = missing
d["status"] = "COMPLETE" if not missing else "INCOMPLETE"
if not missing:
    for key in ("why_incomplete", "what_this_does_and_does_not_show", "how_to_complete"):
        d.pop(key, None)
main.write_text(json.dumps(d, indent=2))
print(f"  merged -> {measured}, status {d['status']}")
PY

echo "=== 4/4  Regenerating figures and the deck ==="
$PY -u scripts/repa/make_figures.py
$PY -u scripts/presentation_scripter.py --format both

echo
echo "Done. The guidance figure and slide 6 now rebuild themselves from the merged report,"
echo "including dropping the INCOMPLETE marker once all five values are present."

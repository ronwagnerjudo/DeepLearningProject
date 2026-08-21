#!/usr/bin/env python3
"""finalize_cfg_report.py — record the CFG sweep as the partial result it is.

Two of five guidance values were measured before sampling throughput on this machine collapsed
(7.7 s/image on day 1 to >200 s/image by day 6, reproduced across attention paths and fresh
processes, so it is environmental rather than a code path). The two points show guidance helping
substantially but do NOT establish the characteristic U-shape, because no high-guidance point
exists. This writes that state explicitly rather than leaving a two-point curve to be misread.

Usage:
  python scripts/repa/finalize_cfg_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import repa_common as rc  # noqa: E402

from common import report_utils as ru  # noqa: E402

# Measured with fused_attn=True before that path degraded. cfg=1.0 was measured under BOTH
# attention paths and agreed to 0.015 FID, so the two are comparable.
CFG_135_FUSED = {"sweep": "cfg", "value": 1.35, "num_steps": 20, "cfg_scale": 1.35,
                 "num_samples": 200, "fid": 77.2985, "inception_score_mean": 7.7228,
                 "inception_score_std": 1.0337,
                 "note": "measured with fused_attn=True (see provenance)"}
PLANNED = [1.0, 1.35, 1.8, 2.5, 4.0]
FLOOR_200 = 72.11


def main() -> int:
    path = rc.REPORTS_DIR / "sweeps" / "cfg_sweep.json"
    data = json.loads(path.read_text())
    points = {p["cfg_scale"]: p for p in data["points"]}
    points.setdefault(1.35, CFG_135_FUSED)
    data["points"] = [points[k] for k in sorted(points)]

    measured = sorted(points)
    missing = [v for v in PLANNED if v not in measured]
    data.update({
        "status": "INCOMPLETE",
        "real_data_floor": FLOOR_200,
        "measured_values": measured,
        "planned_values": PLANNED,
        "missing_values": missing,
        "why_incomplete": (
            f"{len(measured)} of {len(PLANNED)} guidance values were measured. Sampling "
            "throughput on this machine degraded from 7.7 s/image on day 1 to over 200 s/image "
            "by day 6 of continuous load. The regression reproduced across fused and unfused "
            "attention and across fresh processes, so it is environmental (most plausibly "
            "sustained thermal throttling on a passively-cooled M1) rather than a code path. At "
            "that rate each remaining point costs roughly 17 hours."),
        "what_this_does_and_does_not_show": (
            "SHOWS: guidance helps substantially - FID falls from 105.1 at cfg=1.0 to 77.3 at "
            "cfg=1.35, and cfg=1.0 is clearly above the 72.11 real-data floor while cfg=1.35 "
            "approaches it.\n"
            "DOES NOT SHOW: the characteristic U-shape or the location of the optimum. Both "
            "measured points are on the rising edge; with no point above cfg=1.35 there is no "
            "evidence here about where quality starts to degrade again. We do not interpolate "
            "a curve through two points."),
        "provenance_note": (
            "cfg=1.0 was measured twice, with fused attention on and off, giving 105.085 and "
            "105.070 - a difference of 0.015 FID. The two attention paths are therefore "
            "numerically equivalent for this purpose and the cfg=1.35 point is comparable."),
        "how_to_complete": (
            "Let the machine cool (a reboot after several days of sustained load is advisable), "
            "confirm throughput with `python scripts/repa/bench_throughput.py --steps 20`, then "
            "run:\n"
            "  python scripts/repa/run_sweep.py --sweep cfg --values 1.8,2.5,4.0 "
            "--num-samples 200 --fixed-steps 20 --batch-size 4 --dtype fp16 --no-fused-attn "
            "--name cfg_sweep_rest\n"
            "and merge the points. At a healthy 8 s/image this is about 1.3 hours."),
    })
    path.write_text(json.dumps(data, indent=2))

    sections = {
        "Measured points": ru.markdown_table(
            ["CFG scale", "FID-200", "Inception Score"],
            [[p["cfg_scale"], round(p["fid"], 2), round(p["inception_score_mean"], 2)]
             for p in data["points"]]),
        "Status": f"**INCOMPLETE** — measured {measured}, missing {missing}.\n\n"
                  + data["why_incomplete"],
        "What this shows": data["what_this_does_and_does_not_show"],
        "Real-data floor": (
            f"200 class-balanced real held-out images score **{FLOOR_200}** under the identical "
            "protocol. cfg=1.0 at 105.1 is clearly worse than real data; cfg=1.35 at 77.3 is "
            "close to the limit of what this metric can resolve at n=200."),
        "Provenance": data["provenance_note"],
        "How to complete it": data["how_to_complete"],
    }
    for out in ru.write_report(data, rc.REPORTS_DIR / "sweeps", "cfg_sweep", fmt="md",
                               md_title="CFG sweep — SiT-XL/2 + REPA (INCOMPLETE)",
                               md_sections=sections):
        print(f"  wrote {out}")
    print(f"  measured {measured}, missing {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

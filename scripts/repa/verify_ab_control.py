#!/usr/bin/env python3
"""verify_ab_control.py — prove the REPA on/off arms differ only in proj_coeff.

Track A's entire claim rests on the two runs being identical apart from the alignment loss. That
is an assertion about the experiment, so it gets checked mechanically rather than asserted in
prose: this compares the two saved argument fingerprints and fails if anything except
`proj_coeff` differs.

Usage:
  python scripts/repa/verify_ab_control.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import repa_common as rc  # noqa: E402

from common import report_utils as ru  # noqa: E402

EXPECTED_DIFFERENCE = "proj_coeff"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verify the A/B arms are a controlled comparison.")
    p.add_argument("--arm-a", default="train-repa-on")
    p.add_argument("--arm-b", default="train-repa-off")
    p.add_argument("--format", choices=["json", "md", "both"], default="both")
    args = p.parse_args(argv)

    paths = {name: rc.RUNS_DIR / name / "args.json" for name in (args.arm_a, args.arm_b)}
    missing = [str(v) for v in paths.values() if not v.exists()]
    if missing:
        raise SystemExit("missing argument fingerprints: " + ", ".join(missing))

    a, b = (json.loads(paths[name].read_text()) for name in (args.arm_a, args.arm_b))
    keys = sorted(set(a) | set(b))
    differences = {k: [a.get(k, "<absent>"), b.get(k, "<absent>")]
                   for k in keys if a.get(k) != b.get(k)}

    unexpected = {k: v for k, v in differences.items() if k != EXPECTED_DIFFERENCE}
    controlled = (set(differences) == {EXPECTED_DIFFERENCE})

    print(f"comparing {args.arm_a} vs {args.arm_b} over {len(keys)} settings")
    for key, (va, vb) in differences.items():
        flag = "expected" if key == EXPECTED_DIFFERENCE else "UNEXPECTED"
        print(f"  [{flag}] {key}: {va} vs {vb}")
    if not differences:
        print("  no differences at all — the arms are the same run, which is also wrong")
    print(f"\n{'PASS' if controlled else 'FAIL'}: "
          f"{'only proj_coeff differs' if controlled else 'the comparison is confounded'}")

    report = {"timestamp": ru.utc_timestamp(), "arm_a": args.arm_a, "arm_b": args.arm_b,
              "settings_compared": len(keys), "differences": differences,
              "unexpected_differences": unexpected, "controlled": controlled}
    sections = {
        "Result": (f"**{'PASS' if controlled else 'FAIL'}** — compared {len(keys)} settings; "
                   f"{len(differences)} differ."),
        "Differences": ru.markdown_table(
            ["Setting", args.arm_a, args.arm_b, "Expected?"],
            [[k, v[0], v[1], "yes" if k == EXPECTED_DIFFERENCE else "**NO**"]
             for k, v in differences.items()]) if differences else "_none_",
        "Why this matters": (
            "Track A attributes any difference in loss, alignment or FID between these two runs "
            "to the REPA objective. That inference is only valid if the alignment coefficient is "
            "the sole difference — seed, data order, learning rate, batch size, step count, EMA "
            "decay and model size all included. This check enforces that mechanically instead of "
            "relying on the runs having been launched carefully."),
    }
    for path in ru.write_report(report, rc.REPORTS_DIR / "verification", "ab_control",
                                fmt=args.format, md_title="A/B Control Verification",
                                md_sections=sections):
        print(f"  wrote {path}")
    return 0 if controlled else 1


if __name__ == "__main__":
    raise SystemExit(main())

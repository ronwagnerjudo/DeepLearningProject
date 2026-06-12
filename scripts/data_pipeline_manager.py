#!/usr/bin/env python3
"""data_pipeline_manager.py — dataset setup, run logging, and result reporting.

Subcommands (each writes JSON + Markdown under reports/):
  env       Capture the environment (Python/platform/torch, CPU vs Apple-Silicon MPS).
  dataset   Register dataset parameters and preprocessing steps.
  run       Wrap a paper command, capture stdout/stderr + timing, save a RunLog.
  compare   Build a paper-reported vs. our-replication comparison table.

Examples:
  python scripts/data_pipeline_manager.py env
  python scripts/data_pipeline_manager.py dataset --name imagenet-256 --source <url> --split val
  python scripts/data_pipeline_manager.py run --name repa-sample -- python paper_code/REPA/generate.py
  python scripts/data_pipeline_manager.py compare --paper FID=1.42 --ours FID=8.7 --note "1k samples"
"""

from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config_loader import load_config  # noqa: E402
from common import report_utils as ru  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORTS = REPO_ROOT / "reports"
RUNS = REPO_ROOT / "experiments" / "runs"


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #
@dataclass
class EnvironmentReport:
    timestamp: str
    python_version: str
    platform: str
    machine: str
    processor: str
    torch_version: str | None
    device: str               # "mps" | "cuda" | "cpu"
    mps_available: bool
    cuda_available: bool
    pip_freeze_sha256: str | None
    paper_repo_commit: str | None


@dataclass
class DatasetReport:
    timestamp: str
    name: str
    source: str
    splits: list[str]
    size: str
    preprocessing: list[str] = field(default_factory=list)
    checksums: dict[str, str] = field(default_factory=dict)


@dataclass
class RunLog:
    timestamp: str
    name: str
    command: str
    returncode: int
    duration_sec: float
    stdout_tail: str
    stderr_tail: str
    metrics: dict[str, float] = field(default_factory=dict)


@dataclass
class ComparisonReport:
    timestamp: str
    paper_metrics: dict[str, float]
    our_metrics: dict[str, float]
    deltas: dict[str, float]
    notes: str


# --------------------------------------------------------------------------- #
# env
# --------------------------------------------------------------------------- #
def _detect_torch_device() -> tuple[str | None, str, bool, bool]:
    """Return (torch_version, device, mps_available, cuda_available)."""
    try:
        import torch
    except ImportError:
        return None, "cpu", False, False
    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    cuda = bool(torch.cuda.is_available())
    device = "cuda" if cuda else ("mps" if mps else "cpu")
    return torch.__version__, device, mps, cuda


def _pip_freeze_hash() -> str | None:
    try:
        out = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                             capture_output=True, text=True, timeout=60)
        if out.returncode == 0:
            return hashlib.sha256(out.stdout.encode()).hexdigest()
    except (subprocess.SubprocessError, OSError):
        pass
    return None


def _paper_repo_commit() -> str | None:
    repo = REPO_ROOT / "paper_code" / "REPA"
    if not repo.exists():
        return None
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=30)
        if out.returncode == 0:
            return out.stdout.strip()
    except (subprocess.SubprocessError, OSError):
        pass
    return None


def capture_environment() -> EnvironmentReport:
    torch_version, device, mps, cuda = _detect_torch_device()
    return EnvironmentReport(
        timestamp=ru.utc_timestamp(),
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        machine=platform.machine(),
        processor=platform.processor(),
        torch_version=torch_version,
        device=device,
        mps_available=mps,
        cuda_available=cuda,
        pip_freeze_sha256=_pip_freeze_hash(),
        paper_repo_commit=_paper_repo_commit(),
    )


def cmd_env(args: argparse.Namespace) -> int:
    report = capture_environment()
    sections = {
        "Summary": ru.markdown_table(
            ["Field", "Value"],
            [["Device", report.device], ["MPS available", report.mps_available],
             ["CUDA available", report.cuda_available], ["Torch", report.torch_version],
             ["Python", report.python_version], ["Platform", report.platform],
             ["Machine", report.machine], ["Paper repo commit", report.paper_repo_commit]],
        )
    }
    written = ru.write_report(report, REPORTS / "environment", "environment",
                              fmt=args.format, md_title="Environment Report",
                              md_sections=sections)
    print(f"Device detected: {report.device} (mps={report.mps_available}).")
    for p in written:
        print(f"  wrote {p}")
    return 0


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
def cmd_dataset(args: argparse.Namespace) -> int:
    report = DatasetReport(
        timestamp=ru.utc_timestamp(),
        name=args.name,
        source=args.source,
        splits=args.split or [],
        size=args.size or "unknown",
        preprocessing=args.preprocess or [],
    )
    sections = {
        "Parameters": ru.markdown_table(
            ["Field", "Value"],
            [["Name", report.name], ["Source", report.source],
             ["Splits", ", ".join(report.splits)], ["Size", report.size]],
        ),
        "Preprocessing": "\n".join(f"- {s}" for s in report.preprocessing) or "_none recorded_",
    }
    written = ru.write_report(report, REPORTS / "data", f"dataset_{args.name}",
                              fmt=args.format, md_title=f"Dataset: {args.name}",
                              md_sections=sections)
    for p in written:
        print(f"  wrote {p}")
    return 0


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def _tail(text: str, n: int = 40) -> str:
    return "\n".join(text.splitlines()[-n:])


def cmd_run(args: argparse.Namespace) -> int:
    if not args.command:
        print("ERROR: provide a command after '--', e.g. run --name x -- python gen.py",
              file=sys.stderr)
        return 2
    run_dir = RUNS / args.name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running: {' '.join(args.command)}")
    start = time.time()
    proc = subprocess.run(args.command, capture_output=True, text=True)
    duration = time.time() - start

    (run_dir / "stdout.log").write_text(proc.stdout, encoding="utf-8")
    (run_dir / "stderr.log").write_text(proc.stderr, encoding="utf-8")

    log = RunLog(
        timestamp=ru.utc_timestamp(),
        name=args.name,
        command=" ".join(args.command),
        returncode=proc.returncode,
        duration_sec=round(duration, 2),
        stdout_tail=_tail(proc.stdout),
        stderr_tail=_tail(proc.stderr),
        metrics=_parse_metrics(args.metric or []),
    )
    sections = {
        "Run": ru.markdown_table(
            ["Field", "Value"],
            [["Command", f"`{log.command}`"], ["Return code", log.returncode],
             ["Duration (s)", log.duration_sec]],
        ),
        "Metrics": ru.markdown_table(["Metric", "Value"],
                                     [[k, v] for k, v in log.metrics.items()])
        if log.metrics else "_none provided_",
        "stdout (tail)": f"```\n{log.stdout_tail}\n```",
    }
    written = ru.write_report(log, run_dir, "run", fmt=args.format,
                              md_title=f"Run: {args.name}", md_sections=sections)
    print(f"Finished rc={log.returncode} in {log.duration_sec}s. Logs in {run_dir}")
    for p in written:
        print(f"  wrote {p}")
    return 0 if proc.returncode == 0 else proc.returncode


# --------------------------------------------------------------------------- #
# compare
# --------------------------------------------------------------------------- #
def _parse_metrics(pairs: list[str]) -> dict[str, float]:
    """Parse ['FID=1.42', 'NFE=250'] -> {'FID': 1.42, 'NFE': 250.0}."""
    out: dict[str, float] = {}
    for p in pairs:
        if "=" not in p:
            continue
        k, v = p.split("=", 1)
        try:
            out[k.strip()] = float(v)
        except ValueError:
            continue
    return out


def cmd_compare(args: argparse.Namespace) -> int:
    paper = _parse_metrics(args.paper or [])
    ours = _parse_metrics(args.ours or [])
    deltas = {k: round(ours[k] - paper[k], 4) for k in paper if k in ours}

    report = ComparisonReport(
        timestamp=ru.utc_timestamp(),
        paper_metrics=paper, our_metrics=ours, deltas=deltas,
        notes=args.note or "",
    )
    rows = [[k, paper.get(k, "—"), ours.get(k, "—"), deltas.get(k, "—")]
            for k in sorted(set(paper) | set(ours))]
    sections = {
        "Comparison": ru.markdown_table(["Metric", "Paper", "Ours", "Δ (ours-paper)"], rows),
        "Notes": report.notes or "_none_",
    }
    written = ru.write_report(report, REPORTS / "comparison", "comparison",
                              fmt=args.format, md_title="Paper vs. Our Replication",
                              md_sections=sections)
    for p in written:
        print(f"  wrote {p}")
    return 0


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dataset/run/report manager.")
    parser.add_argument("--format", choices=["json", "md", "both"], default="both")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("env", help="Capture the environment").set_defaults(func=cmd_env)

    d = sub.add_parser("dataset", help="Register dataset parameters")
    d.add_argument("--name", required=True)
    d.add_argument("--source", default="")
    d.add_argument("--split", action="append")
    d.add_argument("--size", default="")
    d.add_argument("--preprocess", action="append")
    d.set_defaults(func=cmd_dataset)

    r = sub.add_parser("run", help="Wrap a command and log it")
    r.add_argument("--name", required=True)
    r.add_argument("--metric", action="append", help="e.g. --metric FID=8.7")
    r.add_argument("command", nargs=argparse.REMAINDER,
                   help="Command after '--', e.g. -- python gen.py")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="Paper vs. ours comparison")
    c.add_argument("--paper", action="append", help="e.g. --paper FID=1.42")
    c.add_argument("--ours", action="append", help="e.g. --ours FID=8.7")
    c.add_argument("--note", default="")
    c.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # 'run' uses REMAINDER which keeps a leading '--'; strip it.
    if getattr(args, "command", None) and args.command and args.command[0] == "--":
        args.command = args.command[1:]
    # Touch the config so a malformed config fails early and consistently.
    load_config()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

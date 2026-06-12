"""Centralized JSON + Markdown writers used by data_pipeline_manager.py.

Keeps report formatting consistent across environment / dataset / run / comparison reports.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def to_dict(obj: Any) -> dict:
    """Best-effort conversion of a dataclass (or plain object) to a JSON-friendly dict."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.asdict(obj)
    if isinstance(obj, dict):
        return obj
    return vars(obj)


def write_json(obj: Any, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(to_dict(obj), fh, indent=2, ensure_ascii=False, default=str)
    return out_path


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    """Render a simple GitHub-flavored Markdown table."""
    head = "| " + " | ".join(headers) + " |"
    sep = "| " + " | ".join("---" for _ in headers) + " |"
    body = "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in rows)
    return "\n".join([head, sep, body]) if rows else "\n".join([head, sep])


def write_markdown(title: str, sections: dict[str, str], out_path: str | Path) -> Path:
    """Write a Markdown report: a title, a generated-at line, then ## sections."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", "", f"_Generated: {utc_timestamp()}_", ""]
    for heading, content in sections.items():
        lines.append(f"## {heading}")
        lines.append("")
        lines.append(content.rstrip())
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def write_report(obj: Any, out_dir: str | Path, stem: str,
                 fmt: str = "both", md_title: str | None = None,
                 md_sections: dict[str, str] | None = None) -> list[Path]:
    """Write `obj` as JSON and/or Markdown under out_dir/<stem>.{json,md}.

    fmt: 'json' | 'md' | 'both'. For Markdown, pass md_title + md_sections.
    """
    out_dir = Path(out_dir)
    written: list[Path] = []
    if fmt in ("json", "both"):
        written.append(write_json(obj, out_dir / f"{stem}.json"))
    if fmt in ("md", "both"):
        title = md_title or stem
        sections = md_sections or {"Data": "```json\n" +
                                   json.dumps(to_dict(obj), indent=2, default=str) + "\n```"}
        written.append(write_markdown(title, sections, out_dir / f"{stem}.md"))
    return written

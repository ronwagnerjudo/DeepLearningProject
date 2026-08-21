"""Load and validate config/project_config.yaml — the single source of truth.

Shared by presentation_scripter.py (Slide 1) and data_pipeline_manager.py (report headers).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

# Sentinel used in the config for fields that are intentionally filled in later
# (e.g. the YouTube link, which only exists once the video is uploaded).
TODO_SENTINEL = "TODO"

# Default location: <repo>/config/project_config.yaml relative to this file.
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "project_config.yaml"


@dataclass(frozen=True)
class Member:
    name: str
    id: str


@dataclass
class ProjectConfig:
    course_name: str
    course_code: str
    members: list[Member]
    paper_title: str
    paper_venue: str
    paper_published: str
    paper_arxiv: str
    code_link: str          # OUR repository — the mandatory Slide-1 code link
    paper_code_link: str    # the paper's upstream implementation, shown separately
    youtube_link: str
    registration_deadline: str
    submission_deadline: str
    raw: dict = field(default_factory=dict, repr=False)

    # --- convenience -----------------------------------------------------
    def members_line(self) -> str:
        """e.g. 'Liran Marciano (207448606), Ron Wagner (209399765)'."""
        return ", ".join(f"{m.name} ({m.id})" for m in self.members)

    def youtube_is_placeholder(self) -> bool:
        return (not self.youtube_link) or self.youtube_link.startswith(TODO_SENTINEL)

    def missing_slide1_fields(self) -> list[str]:
        """Return names of mandatory Slide-1 fields that are empty/placeholder.

        The YouTube link is intentionally excluded — it is legitimately filled last
        and is handled with a softer warning by the caller.
        """
        checks = {
            "paper title": self.paper_title,
            "paper venue": self.paper_venue,
            "paper published date": self.paper_published,
            "code link": self.code_link,
        }
        missing = [name for name, val in checks.items()
                   if not val or str(val).startswith(TODO_SENTINEL)]
        if not self.members:
            missing.append("group members")
        else:
            for m in self.members:
                if not m.name or not m.id:
                    missing.append("member name/ID")
                    break
        return missing


def load_config(path: str | Path | None = None) -> ProjectConfig:
    """Parse project_config.yaml into a ProjectConfig. Raises on missing required keys."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}

    try:
        course = data["course"]
        members = [Member(name=m["name"], id=str(m["id"])) for m in data["members"]]
        paper = data["paper"]
        links = data["links"]
        deadlines = data.get("deadlines", {})
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Malformed config {cfg_path}: missing key {exc}") from exc

    return ProjectConfig(
        course_name=course.get("name", ""),
        course_code=str(course.get("code", "")),
        members=members,
        paper_title=paper.get("title", ""),
        paper_venue=paper.get("venue", ""),
        paper_published=str(paper.get("published", "")),
        paper_arxiv=paper.get("arxiv", ""),
        code_link=links.get("code", ""),
        paper_code_link=links.get("paper_code", ""),
        youtube_link=links.get("youtube", ""),
        registration_deadline=deadlines.get("registration", ""),
        submission_deadline=deadlines.get("submission", ""),
        raw=data,
    )

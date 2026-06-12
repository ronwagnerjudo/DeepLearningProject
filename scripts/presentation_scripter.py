#!/usr/bin/env python3
"""presentation_scripter.py — generate the slide-by-slide script + deck.

Outputs (English):
  * presentation/outline.md  — per-slide title, bullets, and speaker notes/script.
  * presentation/slides.pptx — editable PowerPoint with Slide 1 pre-filled (optional).

Enforces the graded constraints from the course brief:
  * Exactly 10-15 NON-appendix slides.
  * Slide 1 carries every mandatory field (paper name/venue/date, member names+IDs,
    code link, and a YouTube Unlisted link placeholder) to avoid the grade penalty.

Usage:
  python scripts/presentation_scripter.py --format both
  python scripts/presentation_scripter.py --format md --min-slides 10 --max-slides 15
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Allow running as a plain script (python scripts/presentation_scripter.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config_loader import ProjectConfig, load_config  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "presentation"

# Maps to the four required sections from the brief:
SECTION_MOTIVATION = "Motivation"
SECTION_SOLUTION = "Solution"
SECTION_ORIGINAL_RESULTS = "Original Results"
SECTION_OUR_RESULTS = "Our Experimental Results"
SECTION_TITLE = "Title"
SECTION_EXTRA = "Limitations & Challenges"
SECTION_APPENDIX = "Appendix"


@dataclass
class SlideSpec:
    title: str
    bullets: list[str] = field(default_factory=list)
    speaker_notes: str = ""
    section: str = ""
    is_appendix: bool = False


# --------------------------------------------------------------------------- #
# Slide-1 (mandatory, graded fields)
# --------------------------------------------------------------------------- #
def build_title_slide(cfg: ProjectConfig) -> SlideSpec:
    paper_line = f"{cfg.paper_title} — {cfg.paper_venue}, {cfg.paper_published}"
    youtube = cfg.youtube_link or "TODO-UNLISTED-LINK"
    bullets = [
        f"Paper: {paper_line}",
        f"Group: {cfg.members_line()}",
        f"Code: {cfg.code_link}",
        f"Video (YouTube, Unlisted): {youtube}",
    ]
    notes = (
        "MANDATORY SLIDE (graded). Confirm all fields are present before submitting: "
        "paper name/venue/date, every member's name AND ID, the code link, and the "
        "Unlisted YouTube link. Per the brief, also paste the video link into the slide's "
        "comment/notes section. Replace TODO-UNLISTED-LINK once the video is uploaded."
    )
    return SlideSpec(title=f"{cfg.course_name} ({cfg.course_code}) — Final Project",
                     bullets=bullets, speaker_notes=notes, section=SECTION_TITLE)


# --------------------------------------------------------------------------- #
# Slide plan — tailored to REPA, mapped to the four required sections.
# --------------------------------------------------------------------------- #
def build_slide_plan(cfg: ProjectConfig) -> list[SlideSpec]:
    """Return the full ordered slide plan (title + 10-15 body + appendix).

    Edit bullets/notes freely — write the final deck in your own words. The structure
    is what is enforced; the content here is a starting script.
    """
    slides: list[SlideSpec] = [build_title_slide(cfg)]

    # 2 — Agenda
    slides.append(SlideSpec(
        title="Agenda",
        bullets=["Motivation & problem", "REPA's solution", "Original results (brief)",
                 "Our experiments & results", "Limitations, challenges, conclusion"],
        speaker_notes="One-line roadmap. Keep ~15 seconds.",
        section=SECTION_MOTIVATION))

    # 3-4 — Motivation
    slides.append(SlideSpec(
        title="Motivation: Diffusion Transformers Are Slow to Train",
        bullets=["Diffusion/flow transformers (DiT, SiT) give great generation quality",
                 "But they need very long, expensive training to converge",
                 "Why? The denoiser must learn good internal representations from scratch"],
        speaker_notes="Set up the pain point: training cost of diffusion transformers. "
                      "Connect to course material on diffusion models and representation learning.",
        section=SECTION_MOTIVATION))
    slides.append(SlideSpec(
        title="Problem Background: Representations Inside the Denoiser",
        bullets=["Self-supervised encoders (e.g. DINOv2) already learn strong semantic features",
                 "Diffusion models implicitly learn representations, but slowly",
                 "Key question: can we hand the denoiser good representations to speed it up?"],
        speaker_notes="Bridge from generative training to representation learning — this is the "
                      "conceptual hinge of the paper.",
        section=SECTION_MOTIVATION))

    # 5-6 — Solution
    slides.append(SlideSpec(
        title="Solution: REPA (Representation Alignment)",
        bullets=["Add a regularizer that ALIGNS the denoiser's hidden features to a frozen "
                 "pretrained visual encoder (DINOv2)",
                 "Project noisy-input hidden states and match them to clean-image encoder features",
                 "Plug-in loss term; no change to the sampler or model architecture"],
        speaker_notes="Explain the alignment loss at a high level. Emphasize it is a simple, "
                      "add-on objective — that is the appeal.",
        section=SECTION_SOLUTION))
    slides.append(SlideSpec(
        title="How It Works (Method Detail)",
        bullets=["Encoder features are frozen; only the projection + denoiser train",
                 "Alignment applied at an intermediate denoiser layer",
                 "Result: faster emergence of semantic structure → faster convergence"],
        speaker_notes="Walk through the diagram (add the figure from the paper to assets/). "
                      "Keep the math light; focus on intuition.",
        section=SECTION_SOLUTION))

    # 7 — Original results (brief, per brief recommendation)
    slides.append(SlideSpec(
        title="Original Results Reported in the Paper",
        bullets=["SiT-XL/2 + REPA: large training speedup (reported ~17.5x faster)",
                 "State-of-the-art FID (reported 1.42) on ImageNet generation",
                 "Keep brief — leave time for our own experiments"],
        speaker_notes="Per the brief, keep paper-results review short. State the headline numbers "
                      "and move on to our work.",
        section=SECTION_ORIGINAL_RESULTS))

    # 8-11 — Our experimental results (the core, CPU/MPS-feasible)
    slides.append(SlideSpec(
        title="Our Setup: Reproducing REPA on Apple Silicon (CPU/MPS)",
        bullets=["No NVIDIA GPU — inference/analysis-centric reproduction",
                 "Load the released SiT-XL checkpoint; generate via PyTorch MPS",
                 "Environment captured with data_pipeline_manager (see Appendix)"],
        speaker_notes="Be honest about the compute constraint and how it shaped the experiments. "
                      "Pull exact versions from reports/environment/.",
        section=SECTION_OUR_RESULTS))
    slides.append(SlideSpec(
        title="Experiment 1: Sampling Steps (NFE) vs. Quality & Latency",
        bullets=["Swept number of function evaluations during sampling",
                 "Measured sample quality vs. wall-clock on MPS",
                 "[Insert our plot — experiments/runs/...]"],
        speaker_notes="Describe the trade-off curve you observed. Reference the run log.",
        section=SECTION_OUR_RESULTS))
    slides.append(SlideSpec(
        title="Experiment 2: Classifier-Free Guidance Scale",
        bullets=["Swept guidance scale; observed fidelity/diversity trade-off",
                 "Qualitative sample grids at each scale",
                 "[Insert our sample grids]"],
        speaker_notes="Show grids from presentation/assets/. Comment on over-saturation at high "
                      "guidance.",
        section=SECTION_OUR_RESULTS))
    slides.append(SlideSpec(
        title="Experiment 3: Probing the REPA Alignment Claim",
        bullets=["Extracted denoiser features; measured alignment to DINOv2",
                 "Linear-probe / qualitative comparison vs. baseline",
                 "Does alignment correlate with sample quality? — our finding"],
        speaker_notes="This directly tests the paper's central mechanism. State whether our "
                      "evidence supports it.",
        section=SECTION_OUR_RESULTS))

    # 12 — Comparison
    slides.append(SlideSpec(
        title="Paper vs. Our Replication",
        bullets=["Side-by-side: paper-reported vs. our (subset) numbers",
                 "Note approximate FID on a stated, smaller sample count",
                 "[Insert comparison table — reports/comparison/]"],
        speaker_notes="Use the table from data_pipeline_manager compare. Be explicit about sample "
                      "counts so the comparison is fair.",
        section=SECTION_OUR_RESULTS))

    # 13-14 — Limitations & Challenges (optional but recommended)
    slides.append(SlideSpec(
        title="Limitations & Modifications We Examined",
        bullets=["Full training infeasible on CPU/MPS — inference-centric scope",
                 "FID approximated on a subset, not 50k samples",
                 "Modifications we tried / would try next"],
        speaker_notes="Honest scoping. Tie limitations to compute, not to the method.",
        section=SECTION_EXTRA))
    slides.append(SlideSpec(
        title="Challenges & Conclusion",
        bullets=["Challenges: MPS compatibility, checkpoint loading, runtime on CPU",
                 "Takeaway: representation alignment is a simple, effective training accelerator",
                 "What we learned about diffusion transformers"],
        speaker_notes="Close strong. Restate the one-sentence insight of REPA.",
        section=SECTION_EXTRA))

    # Appendix (excluded from the 10-15 count)
    slides.append(SlideSpec(
        title="Appendix: Environment & Reproducibility",
        bullets=["Full environment capture (device, torch, versions)",
                 "Exact commands and run logs",
                 "Links: code, paper, our reports"],
        speaker_notes="Reference reports/environment/ and experiments/runs/.",
        section=SECTION_APPENDIX, is_appendix=True))

    return slides


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate_slide_count(slides: list[SlideSpec], min_slides: int, max_slides: int) -> int:
    """Return the non-appendix slide count; raise if outside [min, max]."""
    body = [s for s in slides if not s.is_appendix]
    n = len(body)
    if n < min_slides or n > max_slides:
        raise ValueError(
            f"Non-appendix slide count is {n}, must be in [{min_slides}, {max_slides}]. "
            f"Adjust build_slide_plan()."
        )
    return n


def check_slide1(cfg: ProjectConfig, strict: bool) -> None:
    """Guard the mandatory Slide-1 fields. strict=True (pptx) fails; else warns."""
    missing = cfg.missing_slide1_fields()
    if missing:
        msg = ("Slide 1 is missing mandatory graded field(s): "
               + ", ".join(missing) + ". Fix config/project_config.yaml.")
        if strict:
            raise ValueError(msg)
        print(f"WARNING: {msg}", file=sys.stderr)
    if cfg.youtube_is_placeholder():
        print("WARNING: YouTube link is still a placeholder — fill it before final submission.",
              file=sys.stderr)


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #
def render_markdown(slides: list[SlideSpec], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "outline.md"
    lines = ["# Presentation Outline & Script", "",
             "_Generated by presentation_scripter.py — edit in your own words._", ""]
    body_idx = 0
    for slide in slides:
        if slide.is_appendix:
            label = f"Appendix — {slide.title}"
        else:
            body_idx += 1
            label = f"Slide {body_idx} — {slide.title}"
        lines.append(f"## {label}")
        lines.append(f"*Section: {slide.section}*")
        lines.append("")
        for b in slide.bullets:
            lines.append(f"- {b}")
        lines.append("")
        lines.append(f"> **Speaker script:** {slide.speaker_notes}")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def render_pptx(slides: list[SlideSpec], out_dir: Path) -> Path:
    try:
        from pptx import Presentation
        from pptx.util import Pt
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "python-pptx is required for --format pptx/both. Install: pip install python-pptx"
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "slides.pptx"
    prs = Presentation()
    title_layout = prs.slide_layouts[0]      # Title Slide
    content_layout = prs.slide_layouts[1]    # Title and Content

    for i, slide in enumerate(slides):
        layout = title_layout if i == 0 else content_layout
        s = prs.slides.add_slide(layout)
        s.shapes.title.text = slide.title

        body_ph = s.placeholders[1] if len(s.placeholders) > 1 else None
        if body_ph is not None:
            tf = body_ph.text_frame
            tf.clear()
            for j, bullet in enumerate(slide.bullets):
                para = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
                para.text = bullet
                para.font.size = Pt(18)

        if slide.speaker_notes:
            s.notes_slide.notes_text_frame.text = slide.speaker_notes

    prs.save(str(out_path))
    return out_path


# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the slide outline + deck.")
    parser.add_argument("--config", default=None, help="Path to project_config.yaml")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--format", choices=["md", "pptx", "both"], default="both")
    parser.add_argument("--min-slides", type=int, default=10)
    parser.add_argument("--max-slides", type=int, default=15)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    out_dir = Path(args.out_dir)

    # Slide-1 guard: strict (fail) when emitting a pptx deck, else warn.
    check_slide1(cfg, strict=args.format in ("pptx", "both"))

    slides = build_slide_plan(cfg)
    n_body = validate_slide_count(slides, args.min_slides, args.max_slides)

    written: list[Path] = []
    if args.format in ("md", "both"):
        written.append(render_markdown(slides, out_dir))
    if args.format in ("pptx", "both"):
        written.append(render_pptx(slides, out_dir))

    print(f"OK: {n_body} body slides (+{sum(s.is_appendix for s in slides)} appendix).")
    for p in written:
        print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

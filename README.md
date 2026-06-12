# Deep Learning (83882) — Final Project

Team: **Liran Marciano** (207448606), **Ron Wagner** (209399765)

Paper: **REPA — Representation Alignment for Generation: Training Diffusion Transformers
Is Easier Than You Think** (ICLR 2025, Oral) · code: https://github.com/sihyun-yu/REPA

> Fallback paper (CPU-safe): Flow Matching — https://github.com/facebookresearch/flow_matching

## Deadlines
- **2026-06-30** — paper + group registered in the groups' table.
- **2026-08-31** — full project submitted (10–15 slide deck + code link + video).

## Layout
```
config/      project_config.yaml — single source of truth (members, paper, links)
docs/        requirements PDF, paper shortlist, registration text
scripts/     presentation_scripter.py, data_pipeline_manager.py, common/
paper_code/  cloned upstream REPA repo (gitignored)
experiments/ our experiment configs + per-run outputs
reports/     environment / dataset / comparison reports (JSON + Markdown)
presentation/ generated outline.md + slides.pptx
```

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage
```bash
# Generate the slide outline + a .pptx with Slide 1 pre-filled
python scripts/presentation_scripter.py --format both

# Capture the environment (detects CPU vs Apple-Silicon MPS)
python scripts/data_pipeline_manager.py env

# Wrap a paper run and log it
python scripts/data_pipeline_manager.py run --name "repa-sample" -- python paper_code/REPA/generate.py ...

# Build the paper-vs-ours comparison report
python scripts/data_pipeline_manager.py compare --input experiments/runs/<run>/metrics.json
```

See `../../.claude/plans/initialize-a-planning-phase-cached-raccoon.md` for the full plan
(compute strategy, experiment design, and checklists).

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Coursework for **Deep Learning (83882)** final project: reproduce/analyze the paper
**REPA** ("Representation Alignment for Generation", ICLR 2025 Oral). This repo is *not*
the paper's model code — it is the **tooling and deliverables harness** around the
reproduction effort: it generates the graded slide deck, captures the runtime
environment, wraps paper runs, and builds paper-vs-ours comparison reports.

The upstream model code (`paper_code/REPA/`) is cloned separately and **gitignored**;
so are experiment outputs (`experiments/runs/*`), checkpoints (`*.pt`, `*.ckpt`, …),
datasets (`data/`), and the generated `slides.pptx`.

Compute reality: the team has no NVIDIA GPU. Work targets **CPU / Apple-Silicon MPS**,
so the reproduction is inference/analysis-centric, not full training. Flow Matching is
the documented fallback paper if REPA proves intractable.

## Setup & commands

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # PyYAML + python-pptx only; torch is optional/separate
```

```bash
# Slide outline (presentation/outline.md) + deck (presentation/slides.pptx)
python scripts/presentation_scripter.py --format both

# Capture environment (auto-detects cpu/mps/cuda) -> reports/environment/
python scripts/data_pipeline_manager.py env

# Wrap & log a paper command (logs + timing -> experiments/runs/<name>/)
python scripts/data_pipeline_manager.py run --name repa-sample --metric FID=8.7 -- python paper_code/REPA/generate.py ...

# Register a dataset -> reports/data/
python scripts/data_pipeline_manager.py dataset --name imagenet-256 --source <url> --split val

# Paper vs. ours comparison table -> reports/comparison/
python scripts/data_pipeline_manager.py compare --paper FID=1.42 --ours FID=8.7 --note "1k samples"
```

There is no test suite, linter config, or CI in this repo. The scripts are the product.

## Architecture

Two CLI entry points in `scripts/`, both backed by `scripts/common/`:

- **`config/project_config.yaml` is the single source of truth.** Member names/IDs,
  paper metadata, code/YouTube links, and deadlines live here — never hard-code them.
  `scripts/common/config_loader.py` parses it into a frozen `ProjectConfig`. Both CLIs
  call `load_config()` (data_pipeline_manager calls it even for unrelated subcommands so
  a malformed config fails fast and consistently).

- **`scripts/presentation_scripter.py`** builds the slide plan in code
  (`build_slide_plan`) and renders Markdown + PPTX. It **enforces graded constraints**,
  so changes here have a grade impact:
  - Exactly **10–15 non-appendix slides** (`validate_slide_count` raises otherwise;
    appendix slides set `is_appendix=True` and are excluded from the count).
  - **Slide 1 is mandatory and graded** — must carry paper name/venue/date, every
    member's name AND id, the code link, and the Unlisted YouTube link.
    `check_slide1` is *strict* (raises) when emitting PPTX, *warns* for Markdown-only.
    The YouTube link uses a `TODO-UNLISTED-LINK` sentinel and is filled last; the
    `TODO` prefix is what `config_loader` treats as "still a placeholder".

- **`scripts/data_pipeline_manager.py`** has four subcommands (`env`, `dataset`, `run`,
  `compare`), each modeled as a `@dataclass` report and written via
  `scripts/common/report_utils.py`. Every report is emitted as **both JSON and Markdown**
  by default (`--format json|md|both`) so results are machine- and human-readable.
  - `env` detects the device by importing `torch` if present (absent → `cpu`), and
    records the paper repo's git commit + a pip-freeze hash for reproducibility.
  - `run` uses `argparse.REMAINDER`; the wrapped command goes after `--`. `main()`
    strips the leading `--` before executing.
  - Metrics are passed as `KEY=value` strings (e.g. `FID=1.42`) and parsed by
    `_parse_metrics`; `compare` computes `ours - paper` deltas for shared keys.

- **`scripts/common/report_utils.py`** centralizes all JSON/Markdown writing
  (`write_report`, `markdown_table`, `utc_timestamp`). Add new report types by defining
  a dataclass and calling `write_report` — don't hand-roll output formatting.

## Conventions

- Both scripts run as plain files (`python scripts/foo.py`) and self-insert their dir on
  `sys.path` to import `common` — there is no package install step.
- Reports/decks are regenerated artifacts; edit the *generators* (`build_slide_plan`,
  the dataclasses) or `project_config.yaml`, not the generated `.md`/`.json`/`.pptx`.
- Slide bullets/notes in `build_slide_plan` are a starting script meant to be rewritten
  in the team's own words; the enforced part is the structure and Slide-1 fields.

## Key dates

- **2026-06-30** — paper + group registered.
- **2026-08-31** — full submission (10–15 slide deck + code link + video).

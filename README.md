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
scripts/repa/ our REPA reproduction code (sampler, dataset, training, probes, figures)
paper_code/  cloned upstream REPA repo, read-only (gitignored)
data/        Imagenette-256 + cached VAE/DINOv2 features (gitignored)
experiments/ per-run outputs, checkpoints, loss logs (gitignored)
reports/     environment / verification / sweeps / alignment / comparison (JSON + Markdown)
presentation/ generated outline.md + slides.pptx + figures
```

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # tooling only (PyYAML, python-pptx)
pip install -r requirements-paper.txt    # torch stack for the reproduction
git clone https://github.com/sihyun-yu/REPA.git paper_code/REPA
```

## Running the reproduction

Upstream's `generate.py` cannot run without CUDA + NCCL, and its samplers integrate in float64
which Metal does not support. `scripts/repa/` re-hosts the paper's own model, loss and sampler
code on a single MPS device without modifying the clone.

```bash
# Phase 1 — assets, verification, first samples
python scripts/repa/fetch_assets.py                 # checkpoint + VAE + DINOv2 (~3.4 GB)
python scripts/repa/verify_sampler_port.py          # proves our port == upstream at float64
python scripts/repa/bench_throughput.py             # measure s/image; sizes every later run
python scripts/repa/sample_mps.py --num-samples 4 --class-ids imagenette --dtype fp16 --fused-attn

# Phase 2 — data, metric, experiments
python scripts/repa/prepare_imagenette.py           # crop + VAE latents + cached DINOv2 features
python scripts/repa/eval_fid.py --sanity            # prove the metric discriminates
python scripts/repa/run_sweep.py --sweep nfe --values 10,20,50,100
python scripts/repa/run_sweep.py --sweep cfg --values 1.0,1.35,1.8,2.5,4.0
python scripts/repa/alignment_probe.py              # CKNNA/CKA vs denoiser depth
python scripts/repa/train_small.py --bench          # pick a trainable config
python scripts/repa/train_small.py --exp-name repa-on  --proj-coeff 0.5
python scripts/repa/train_small.py --exp-name repa-off --proj-coeff 0.0
python scripts/repa/finetune_xl.py                  # partial fine-tune of SiT-XL/2
python scripts/repa/eval_checkpoints.py --runs train-repa-on,train-repa-off --name trackA_fid

# Phase 3 — deliverables
python scripts/repa/make_figures.py                 # figures from the JSON reports
python scripts/presentation_scripter.py --format both
```

## Tooling
```bash
python scripts/data_pipeline_manager.py env         # capture the environment
python scripts/data_pipeline_manager.py run --name "x" -- <command>   # wrap and log a run
python scripts/data_pipeline_manager.py compare --paper FID=1.42 --ours FID=8.7
```

Every experiment writes JSON + Markdown under `reports/`, and every figure and slide number is
generated from those files rather than typed in by hand.

## Results summary

All numbers below are generated into `reports/` and pulled into the deck automatically; nothing
in `presentation/outline.md` is hand-typed.

| Experiment | Status | Headline |
|---|---|---|
| E3 — alignment probe | complete | Alignment to DINOv2 peaks **exactly at layer 8**, where REPA applies its loss (CKA 0.85, mutual k-NN 0.72 vs ~0 chance) |
| Track A — REPA on/off | complete | REPA ahead at **all 4 checkpoints**; control needs **1.5x the steps** for equal quality |
| Track A — alignment control | complete | Control reaches CKA 0.33 unprompted (paper's diagnosis confirmed); REPA **doubles** it to 0.67 and localises it |
| Track B — fine-tune | complete | **Null result**: 16 GB pipeline works, but 0.34 epochs cannot move a 4M-iteration model |
| E1 — NFE sweep | partial | Latency exact (3.7 / 7.7 / 26.5 s/img); **FID could not rank** — all points at/below the real-data floor |
| E2 — CFG sweep | **incomplete** | 2 of 5 values; guidance helps (105 -> 77 FID) but the **U-shape is not demonstrated** |

### Finishing the guidance sweep

E2 stopped because sampling throughput on this machine fell from 7.7 s/image to over 200 s/image
after ~6 days of continuous load (see `reports/verification/throughput_degradation.md`). After a
reboot / cool-down:

```bash
bash scripts/repa/complete_cfg_sweep.sh   # benchmarks first, asks before committing
```

It measures the three missing values, merges them, and rebuilds the figure and deck — including
dropping the INCOMPLETE marker automatically.

### Verification artifacts

Claims in this repo are checked mechanically rather than asserted:

- `reports/verification/sampler_port.*` — our MPS sampler reproduces upstream **exactly** at float64
- `reports/verification/ab_control.*` — the two training arms differ in **exactly one** setting
- `reports/verification/fid_sanity.*` — the FID metric discriminates (real < blur < noise)
- `reports/verification/fid_floor_matched.*` — what **real** images score under the same protocol
- `reports/verification/throughput_degradation.*` — the 112x fused-attention regression

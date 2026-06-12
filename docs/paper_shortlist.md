# Paper shortlist — Deep Learning (83882) final project

All repos below were verified as **official and public**. Selection constraint: the paper must
**not** be directly related to Ron's undergrad project (128-lane SIMD MAC unit / AI inference
**hardware** accelerator), and code must be reproducible. Local compute is **CPU / Apple Silicon
only**.

| # | Paper | Venue / Year | Core DL concept | GitHub code | CPU / Apple-Silicon feasibility |
|---|-------|--------------|-----------------|-------------|---------------------------------|
| 1 ⭐ | **REPA — Representation Alignment for Generation: Training Diffusion Transformers Is Easier Than You Think** | ICLR 2025 (Oral) | Diffusion transformers (SiT) + aligning denoiser features to a pretrained visual encoder (DINOv2) | https://github.com/sihyun-yu/REPA | Inference only locally: sample from released SiT-XL checkpoint via MPS; full train needs 8× GPU |
| 2 | **Flow Matching (Guide & Code)** | Lipman et al., 2024 (Meta); builds on Flow Matching, ICLR 2023 | Continuous normalizing flows / simulation-free generative modeling | https://github.com/facebookresearch/flow_matching | **Fully reproducible on CPU**: 2D-toy + CIFAR examples, `pip install`, trains from scratch. **Fallback paper.** |
| 3 | **Consistency Models** | ICML 2023 (OpenAI) | Diffusion distillation / one-step generation | https://github.com/openai/consistency_models (+ `consistency_models_cifar10`) | CIFAR repo (JAX) runs on CPU (slow); checkpoints provided |
| 4 | **Vision Mamba (Vim)** | ICML 2024 | State-space models (SSM) as a transformer alternative for vision | https://github.com/hustvl/Vim | ⚠️ Needs `mamba-ssm` CUDA kernels — will not run on Apple Silicon; listed for completeness |
| 5 | **DoRA — Weight-Decomposed Low-Rank Adaptation** | ICML 2024 (Oral) | Parameter-efficient fine-tuning (PEFT) | https://github.com/NVlabs/DoRA (also in HF `peft`) | Light fine-tuning runnable on CPU/MPS for small models; strong "own-experiment" story |

Bonus (self-supervised, non-generative): **I-JEPA**, CVPR 2023 —
https://github.com/facebookresearch/ijepa (checkpoints provided; pretraining is heavy).

## Decision
**Selected: #1 REPA** (diffusion transformers, ICLR 2025 Oral — current and high-affiliation to
course material). Because local compute is CPU/MPS only, the work is **inference- and
analysis-centric**: sample from the released SiT-XL checkpoint and run training-free experiments
(sampling-steps sweep, guidance-scale sweep, DINOv2 representation-alignment probe). **#2 Flow
Matching** is the fallback — it trains end-to-end on CPU if REPA proves intractable.

## Constraint note
None of these are hardware-accelerator papers, so all are clear of Ron's undergrad topic. #4/#5
use the word "efficient" but at the algorithm level (not hardware datapath design). When
registering, send Tom/Yael a one-line confirmation that REPA is acceptable.

# PushT World-Model Pretraining & Rollout Distillation Ablations

Code, evaluation scripts, CSV metrics, and figures for PushT world-model pretraining and 1-step autoregressive rollout distillation (`Wan2.1` `16×28×28` latents, `12`-layer `512`-d DiT).

- **ModelScope Checkpoints (`15` weights across all stages):** [https://modelscope.cn/models/fistre/pusht-world-model](https://modelscope.cn/models/fistre/pusht-world-model)
- **ModelScope Training & Evaluation Dataset:** [https://modelscope.cn/datasets/fistre/dreamer4-pusht-data](https://modelscope.cn/datasets/fistre/dreamer4-pusht-data)
- **Companion Closed-Loop Imagination RL Repo:** [https://github.com/Fistre/dreamer4-pusht](https://github.com/Fistre/dreamer4-pusht)

## 64-Step (`2×` Horizon) Blind Autoregressive World-Model Rollouts

![64-step blind autoregressive world-model rollout comparing Simulator GT, TF-DMD2 (1-NFE), FM Teacher (8-NFE), A0 SF-DMD (1-NFE), A3 Unanchored SGF+ (1-NFE), and B2 GT-FM Anchored SGF+ (1-NFE)](docs/world_rollout_64step.gif)

All models start from the same clean `Wan2.1` latent $z_0$ (`t = 0`) and roll out **64 blind autoregressive steps** (`2×` the 32-step training horizon) conditioned solely on the recorded continuous action sequence (orange contour = ground-truth simulator T-block). Single-frame Teacher-Forcing `TF-DMD2 (1-NFE)` fractures after `~20` steps (`14/64` intact at step 64, `0.164` Mask IoU), and even the `8-NFE` Flow-Matching teacher drifts in `2×` extrapolation (`36/64` intact, `0.333` IoU), whereas **Self-Forcing `SF-DMD` (`A0`)** and **Clean-Frame Encoder-Anchored `SGF+` (`B2: GT-FM Anchor`)** sustain sharp `1-NFE` T-block geometry and accurate pose all the way to step 64 (`62/64` intact, **`0.490` Mask IoU**).

## Architecture: Role-Separated `SGF+` & Clean-Frame Encoder Anchoring

![Autoregressive Wan2.1 latent rollout with role-separated context writer, 1-NFE denoiser, and clean-frame encoder anchoring](docs/architecture.png)

<sub><i>Schematic visual grammar adapted from <a href="https://dino-wm.github.io/">DINO-WM</a> (<a href="https://arxiv.org/abs/2411.04983">Zhou et al., 2024</a>); standalone LaTeX/TikZ source: <a href="docs/architecture.tex">docs/architecture.tex</a>.</i></sub>

---

## Repository Layout

- `data/` — PushT episode preparation, `Wan2.1` VAE encoding/decoding (`data/codec.py`), and packed `ResidentReplay` views.
- `world/` — Pretraining, distillation, rollout ablations, and open-loop evaluation:
  - `world/model.py` — Causal `ImageDynamics` DiT (`context(z)` at $t=0$, `velocity(kv, x_t, t, a)`).
  - `world/train.py` — Stage 1: Single-frame Causal Flow-Matching pretraining (`t in [0.02, 0.98]`, `IDM` + `Coverage` auxiliary heads).
  - `world/bi_model.py` — Stage 1b: 2-Frame Bidirectional Pair Flow-Matching teacher (`BidirectionalPairDynamics`, warm-started from `selected_fm.pt`).
  - `world/distill.py` — Stage 2a: Teacher-Forcing `5:1` two-timescale `DMD2` (`TF-DMD2`).
  - `world/cd.py` — Stage 2b: Teacher-Forcing discrete Consistency Distillation (`TF-dCM`, `N=16`, Pseudo-Huber, dual target/eval EMA).
  - `world/sfdmd.py` — Stage 3: Windowed Self-Forcing `DMD` and `SGF+` reproduction (`arXiv:2610.10429`) across 4 gradient-routing modes (`sf_frozen_ctx`, `sf_shared_detach`, `sgf_shared_grad`, `sgf_plus`).
  - `world/causal_sfdmd.py` — Stage 3 ablation: Self-Forcing `DMD` with single-frame causal teacher (`Skip-Bi` ablation).
  - `world/anchored_sfdmd.py` — Stage 4: Clean-Frame Encoder-Anchored `SGF+` (`--anchor-mode {kv_norm,gt_fm,func_fm}` with gradient norm ratio cap on `context` parameters).
  - `world/eval_rollouts.py` — Unified evaluator for Clean-Frame Encoder Drift, Held-out `H8` (`95` windows), `32`-step blind rollout (`32` windows), and `64`-step (`2x` training horizon) extrapolation (`64` windows).
  - `world/test_training.py`, `world/test_sfdmd.py` — Unit tests for boundary alignment, gradient isolation, `SGF+` routing, `TF-dCM`, and encoder anchoring.
- `agent/` — Frozen visual probe (`AgentTeacher`) and RGB T-block / Pusher geometry evaluator (`agent/rgb_metrics.py`).
- `results/` — Complete CSV tables across all 56 evaluated checkpoints (`all_32step_history.csv`, `world_distill_ablations.csv`, `anchored_sgf_plus_clean_drift.csv`, `world_gradient_conflict.csv`, `world_model_trajectories.csv`) and plotting script (`plot_world_ablations.py`).
- `docs/` — Diagnostic plots and decoded RGB rollout galleries.

---

## Weights & Dataset Download (ModelScope)

All `15` checkpoints (`selected_fm.pt`, `bi_teacher.pt`, `selected_agent.pt`, `tf_dmd2_s0500.pt`, `tf_cd_s4000.pt`, `A0_sf_frozen_ctx_s{0750,1000}.pt`, `A3_sgf_plus_s{0500,1000}.pt`, `B1_sgf_plus_kv_anchor_s{0750,1000}.pt`, `B2_sgf_plus_gt_fm_anchor_s{0750,1000}.pt`, and `B3_sgf_plus_func_fm_anchor_s{0750,1000}.pt`) are published with SHA-256 checksums:

```bash
# 1. Download world-model checkpoints (~3.4 GB)
ms download fistre/pusht-world-model --repo-type model --local-dir downloads/pusht-world-model
(cd downloads/pusht-world-model && sha256sum -c RELEASE_SHA256SUMS)

# 2. Download archived PushT latents, labels & multi-view training inputs
ms download fistre/dreamer4-pusht-data pusht-training-inputs.tar.zst train_views.tar.zst RELEASE_SHA256SUMS --repo-type dataset --local-dir downloads/data
(cd downloads/data && sha256sum -c RELEASE_SHA256SUMS)
```

---

## Reproduced Stages & Commands

### 1. Flow-Matching Pretraining

```bash
# Single-frame causal Flow-Matching teacher (t in [0.02, 0.98])
torchrun --nproc_per_node=8 -m world.train \
  --data-dir /path/to/data_view \
  --out-dir /path/to/fm_teacher

# 2-frame bidirectional pair Flow-Matching teacher (warm-started from causal FM)
torchrun --nproc_per_node=8 -m world.bi_model \
  --data-dir /path/to/data_view \
  --causal-ckpt /path/to/fm_teacher/selected_fm.pt \
  --out-dir /path/to/bi_teacher
```

### 2. Teacher-Forcing 1-Step Distillation (`TF-DMD2` & `TF-dCM`)

```bash
# 5:1 two-timescale Teacher-Forcing DMD2
torchrun --nproc_per_node=8 -m world.distill \
  --data-dir /path/to/data_view \
  --teacher-ckpt /path/to/fm_teacher/selected_fm.pt \
  --out-dir /path/to/tf_dmd2

# Teacher-Forcing discrete Consistency Distillation (TF-dCM)
torchrun --nproc_per_node=8 -m world.cd \
  --data-dir /path/to/data_view \
  --teacher-ckpt /path/to/fm_teacher/selected_fm.pt \
  --out-dir /path/to/tf_cd
```

### 3. Self-Forcing `SF-DMD` & `SGF+` Reproduction

```bash
# Mode choices: sf_frozen_ctx (A0) | sf_shared_detach | sgf_shared_grad | sgf_plus (A3)
torchrun --nproc_per_node=4 -m world.sfdmd \
  --mode sgf_plus \
  --data-dir /path/to/data_view \
  --causal-fm-ckpt /path/to/fm_teacher/selected_fm.pt \
  --bi-fm-ckpt /path/to/bi_teacher/bi_fm_final.pt \
  --student-init-ckpt /path/to/tf_dmd2/step_0000500.pt \
  --out-dir /path/to/A3_sgf_plus
```

### 4. Clean-Frame Encoder-Anchored `SGF+`

```bash
# Anchor modes: kv_norm (B1) | gt_fm (B2) | func_fm (B3)
torchrun --nproc_per_node=2 -m world.anchored_sfdmd \
  --anchor-mode gt_fm \
  --anchor-lambda 0.015 \
  --anchor-max-ratio 0.5 \
  --data-dir /path/to/data_view \
  --causal-fm-ckpt /path/to/fm_teacher/selected_fm.pt \
  --bi-fm-ckpt /path/to/bi_teacher/bi_fm_final.pt \
  --student-init-ckpt /path/to/tf_dmd2/step_0000500.pt \
  --out-dir /path/to/B2_sgf_plus_gt_fm_anchor
```

### 5. Evaluation

```bash
python -m world.eval_rollouts \
  --spec clean_dmd2_s500=legacy_student:/path/to/step_0000500.pt \
  --spec fm_teacher_8nfe=teacher8:/path/to/selected_fm.pt \
  --spec A0_sf_frozen_ctx_s750=sgf_suite:/path/to/A0_sf_frozen_ctx/student_s0750.pt \
  --spec A3_sgf_plus_s500=sgf_suite:/path/to/A3_sgf_plus/student_s0500.pt \
  --raw-data /path/to/raw_data \
  --data-view /path/to/data_view \
  --agent-ckpt /path/to/selected_agent.pt \
  --vae /path/to/Wan2.1_VAE.pth \
  --physics /path/to/heldout_physics.npz \
  --panel /path/to/student_validation_windows.json \
  --horizons 32 64 \
  --out-json results/eval_summary.json
```

---

## Summary of Ablation Results

Full 56-checkpoint metrics are archived in `results/all_32step_history.csv`, `results/world_distill_ablations.csv`, and `results/anchored_sgf_plus_clean_drift.csv`.

### 32-Step Open-Loop Rollout (`n = 32` held-out test episodes)

| Model | NFE / Step | Context Writer | H8 VisT (`/95`) | H8 Cov MAE (`pp`) | R32 VisT (`/32`) | R32 Mult | R32 Mask IoU | R32 T Center (`px`) | R32 Pusher (`px`) | R32 Angle (`deg`) | R32 Latent MSE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `TF-DMD2 (s500)` | 1 | Frozen FM | 91 | 5.56 | 15 | 17 | 0.314 | 15.64 | 7.83 | 26.4 | 0.0196 |
| `TF-dCM (s4000)` | 1 | Frozen FM | 92 | 6.03 | 15 | 17 | 0.274 | 17.44 | 10.23 | 55.6 | 0.0192 |
| `SF-DMD AdaLN-only (s1000)` | 1 | Frozen FM | 92 | 5.33 | 20 | 12 | 0.346 | 13.49 | 10.33 | 37.4 | 0.0184 |
| `SF-DMD AdaLN-only Sharp (s1250)` | 1 | Frozen FM | 94 | 6.67 | 24 | 8 | 0.347 | 15.74 | 11.20 | 23.4 | 0.0183 |
| `SF-DMD Skip-CD (s1000)` | 1 | Frozen FM | 92 | 4.15 | 15 | 17 | 0.390 | 5.03 | 6.74 | 22.6 | 0.0151 |
| `SF-DMD Skip-Bi (s1000)` | 1 | Frozen FM | 92 | 6.16 | 17 | 15 | 0.273 | 15.30 | 10.10 | 65.0 | 0.0189 |
| `FM Teacher (8-NFE)` | 8 | Frozen FM | 95 | 5.30 | 29 | 3 | 0.466 | 12.80 | 8.07 | 37.8 | 0.0141 |
| `A0: Full-Param SF-DMD (s750)` | 1 | Frozen FM | 95 | 5.32 | 30 | 2 | 0.472 | 11.35 | 7.88 | 12.8 | 0.0141 |
| `A0: Full-Param SF-DMD (s1000)` | 1 | Frozen FM | 95 | 4.90 | 30 | 2 | 0.461 | 10.61 | 8.56 | 18.0 | 0.0147 |
| `A3: Unanchored SGF+ (s500)` | 1 | Trainable Decoupled | 95 | 4.19 | **32** | **0** | 0.480 | 11.94 | 6.82 | 22.0 | 0.0138 |
| `A3: Unanchored SGF+ (s750)` | 1 | Trainable Decoupled | 95 | 4.46 | 31 | 1 | 0.488 | 11.50 | 7.84 | 13.5 | 0.0139 |
| `A3: Unanchored SGF+ (s1000)` | 1 | Trainable Decoupled | 95 | 4.79 | 31 | 1 | 0.463 | 13.09 | 9.13 | 16.1 | 0.0151 |
| `B1: SGF+ + KV Anchor (s500)` | 1 | KV-Anchored | 95 | 4.50 | 30 | 2 | 0.482 | 10.83 | 7.06 | 18.4 | **0.0134** |
| `B1: SGF+ + KV Anchor (s1000)` | 1 | KV-Anchored | 95 | 4.36 | **32** | **0** | 0.460 | 11.89 | 9.17 | 15.0 | 0.0150 |
| `B2: SGF+ + GT-FM Anchor (s750)` | 1 | GT-FM-Anchored | 95 | **3.87** | 30 | 2 | **0.498** | **9.69** | 8.20 | 13.8 | 0.0136 |
| `B2: SGF+ + GT-FM Anchor (s1000)` | 1 | GT-FM-Anchored | 95 | 3.94 | 31 | 1 | **0.498** | 11.58 | 7.56 | 9.2 | **0.0135** |
| `B3: SGF+ + Func-FM Anchor (s750)` | 1 | Func-FM-Anchored | 95 | 4.04 | **32** | **0** | 0.491 | 10.94 | 8.03 | 18.8 | 0.0139 |
| `B3: SGF+ + Func-FM Anchor (s1000)` | 1 | Func-FM-Anchored | 95 | 4.16 | **32** | **0** | 0.492 | 11.30 | 8.46 | **6.8** | 0.0138 |

### 64-Step Out-of-Horizon Extrapolation (`n = 64` test episodes, `2x` the 32-step training horizon)

| Model | NFE / Step | VisT `@8` | VisT `@16` | VisT `@32` | VisT `@48` | VisT `@64` (`/64`) | Mult `@64` | Mask IoU `@64` | T Center `@64` (`px`) | Angle `@64` (`deg`) | Latent MSE `@64` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `TF-DMD2 (s500)` | 1 | 56 | 45 | 30 | 16 | 14 | 50 | 0.164 | 29.66 | 66.2 | 0.0322 |
| `FM Teacher (8-NFE)` | 8 | 62 | 57 | 47 | 44 | 36 | 27 | 0.333 | 21.45 | 48.3 | 0.0189 |
| `A0: SF-DMD (s750)` | 1 | 63 | 62 | 61 | 63 | 61 | 3 | 0.453 | 14.73 | 26.7 | 0.0160 |
| `A0: SF-DMD (s1000)` | 1 | 62 | 62 | 62 | 64 | 62 | 2 | 0.442 | 15.49 | 23.3 | 0.0166 |
| `A3: Unanchored SGF+ (s750)` | 1 | 64 | 64 | 64 | 64 | 63 | 1 | 0.440 | 16.19 | 25.0 | 0.0169 |
| `A3: Unanchored SGF+ (s1000)` | 1 | **64** | **64** | **64** | **64** | **64** | **0** | 0.443 | 17.01 | 26.8 | 0.0169 |
| `B1: SGF+ + KV Anchor (s750)` | 1 | 62 | 63 | 61 | 63 | 63 | 1 | 0.481 | 15.12 | **20.5** | 0.0157 |
| `B1: SGF+ + KV Anchor (s1000)` | 1 | 64 | 64 | 63 | 61 | 60 | 4 | 0.468 | 17.02 | 24.2 | 0.0163 |
| `B2: SGF+ + GT-FM Anchor (s750)` | 1 | 63 | 63 | 63 | 63 | 60 | 4 | **0.500** | 15.84 | 22.8 | 0.0156 |
| `B2: SGF+ + GT-FM Anchor (s1000)` | 1 | 63 | 64 | 63 | 63 | 62 | 1 | 0.490 | 15.82 | 25.8 | **0.0156** |
| `B3: SGF+ + Func-FM Anchor (s750)` | 1 | 63 | 63 | 63 | 61 | 61 | 3 | 0.476 | **14.22** | 22.5 | 0.0158 |
| `B3: SGF+ + Func-FM Anchor (s1000)` | 1 | 64 | 64 | **64** | 63 | 63 | 1 | 0.475 | 15.69 | 25.7 | 0.0160 |

---

## Diagnostic & Gallery Figures

- Clean-frame encoder anchoring (`kv_norm`, `gt_fm`, `func_fm`) mechanism, quantitative dashboard & RGB gallery: `docs/gt_fm_vs_func_fm_mechanism.png`, `docs/anchored_sgf_plus_ablation_dashboard.png`, `docs/anchored_sgf_plus_step32_step64_gallery.png`
- Role-gradient conflict (`105.1 deg` attention / `96.2 deg` FFN at step 0) & 32-step / 64-step curves: `docs/world_sgf_plus.png`, `docs/a0_vs_a3_dashboard.png`, `docs/rollout64_extrapolation_dashboard.png`
- Decoded RGB galleries at step 32 and step 64: `docs/a0_vs_a3_step32_rgb_gallery.png`, `docs/rollout64_step64_rgb_gallery.png`
- Implementation bugs caught & fixed (`[0.02, 0.98]` teacher boundary clamp, `5:1` critic updates, `torch.autocast` `cache_enabled` + `no_grad` weight caching, and `bf16` / `K-V` variance / gradient-ratio pre-flight audit for anchored `SGF+`): `docs/teacher_ode_clamp_check.png`, `docs/dmd_root_cause_bugs.png`, `docs/autocast_bug_forensic_and_live_h4.png`, `docs/anchored_sgf_plus_preflight_audit.png`

![Clean-Frame Encoder-Anchored SGF+ Dashboard](docs/anchored_sgf_plus_ablation_dashboard.png)

![Anchored SGF+ Step-32 & Step-64 RGB Gallery](docs/anchored_sgf_plus_step32_step64_gallery.png)

---

## License

Apache-2.0 (`LICENSE`). Third-party component attributions are listed in `THIRD_PARTY_NOTICES.md`.

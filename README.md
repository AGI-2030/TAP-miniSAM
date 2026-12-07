# TAP-Native Mini-SAM

**Causal online small-UAV point tracking and instance segmentation built on a frozen BootsTAPIR backbone (< 0.85M trainable parameters).**

Given a `512x512` RGB stream (plus optional synchronized `128x128` ON/OFF DVS events) and `Q in [1, 9]` initial clicks on frame 0 per UAV, **TAP-Native Mini-SAM** tracks every query point, point visibility, a `128x128` instance silhouette mask, and an instance-level visibility score strictly causally frame by frame.

<p align="center">
  <img src="docs/architecture.png" alt="TAP-Native Mini-SAM Architecture" width="96%" />
</p>

## Key Design

1. **Single Shared Frozen Backbone (~54.7M) + Lightweight Adapters (0.62M–0.83M)**:
   Frozen causal BootsTAPIR extracts multi-scale `hires` (`128x128x128`) and `lowres` (`256x64x64`) feature grids **once per frame**, shared across all UAV instances and between segmentation and point tracking.
2. **Coordinate-Free Multi-Timescale Memory + High-Resolution Boundary Refiner**:
   `MiniSAMHead` fuses `lowres` features, a 7D Kalman spatial prior (`M_kf`), optional `DualScaleEventStem` features (`ev_64`, `ev_128`), and a coordinate-free memory bank (locked `t=0` Anchor + 4 Short + 4 Mid 4-quadrant appearance slots, prompt embeddings, competitor repulsion tokens `e_other`, and normalized kinematics) via 2-layer 4-head cross-attention, followed by a `128x128` `HiResBoundaryRefiner` (`Sobel(hires)` + uncertainty band `4p(1-p)` + dilated residual convs).
3. **3-Pillar Causal Online Multi-Instance Scheduling & Occlusion Recovery**:
   - **Pillar 1 — Point-First KF Lead**: Step frozen BootsTAPIR first (guided by previous-frame mask `m_{t-1}` outside crossing zones) -> filter spatial median inliers -> update/restart `KalmanTracker2D` via frame-0 click-offset voting before running `MiniSAMHead` -> refine coordinates and visibility via `PointPostHead`.
   - **Pillar 2 — Multi-Instance Mutual Exclusion**: Combines soft `e_other` repulsion + pixel-wise competitive Softmax (`[0_bg, logit_1, ..., logit_N]`) with occupied-territory suppression (`1.25x` active competitor box) and `0.08` box-IoU collision resolution.
   - **Pillar 3 — Safe 3-Condition Memory Write Gate**: Writes short/mid-term slots only when non-overlapping (8 px padded clearance and center distance `>= 48 px`), unoccluded (`vis >= 0.55`, `fg >= 4 px`, top-2 point `vis >= 0.45`, area ratio in `[0.4, 2.5]`), and away from image borders (`>= 10 px`).
   - **Occlusion Re-Acquisition**: On heavy single-UAV occlusion (`eval_sim --protocol single_relock`, or opt-in `--state-gated-relock` in the multi-instance tracker), releases stale KF priors (`M_kf = 0`) so `MiniSAMHead` scans globally via memory and events before falling back to `MiniSAMHead`-verified TAPIR constellation clustering.

<p align="center">
  <img src="docs/online_pipeline.png" alt="Causal Online 3-Pillar Pipeline" width="96%" />
</p>

---

## Trainable Parameter Breakdown

All model variants share the **54.7M** 100% frozen BootsTAPIR backbone:

| Module | Full (RGB + Events) | RGB-Only (`--no-events`) | w/o Boundary Refiner (`--no-edge-refiner`) |
|---|---:|---:|---:|
| `MiniSAMHead` (excl. branches below) | 432,770 | 432,770 | 432,770 |
| `DualScaleEventStem` | 213,312 | — | 213,312 |
| `HiResBoundaryRefiner` | 126,673 | 126,673 | — |
| `MaskFeatureFiLM` | 35,552 | 35,552 | 35,552 |
| `PointPostHead` | 22,851 | 22,851 | 22,851 |
| `MoEQueryFusion` | 196 | 196 | 196 |
| **Total Trainable Parameters** | **831,354** | **618,042** | **704,681** |

> **Implementation note**: `MoEQueryFusion.lam` (`2.0`) multiplies `log(m_32 + eps)` inside BootsTAPIR's frozen (`is_training=False`) cost-volume step; therefore it acts as a fixed spatial search-bias coefficient (`2.0`) rather than receiving gradients, while `decay_rate`, `anchor_bias`, and the MoE linear gating layers update normally.

---

## Installation & Environment

1. Install Python dependencies and the upstream Google DeepMind `tapnet` package (for the PyTorch `TAPIR` backbone definition):

```bash
pip install -r requirements.txt
pip install git+https://github.com/google-deepmind/tapnet.git
pip install -e .
```

2. Download the official PyTorch BootsTAPIR checkpoint (`bootstapir_checkpoint_v2.pt`) from DeepMind TAPNet (`https://storage.googleapis.com/dm-tapnet/bootstap/bootstapir_checkpoint_v2.pt`) and set your environment variables (resolved dynamically at runtime, or pass CLI flags directly):

```bash
export TAP_MINI_SAM_DATA_ROOT=/path/to/dataset_root
export TAP_MINI_SAM_TAPIR_CKPT=/path/to/bootstapir_checkpoint_v2.pt
```

3. Run the self-contained unit test suite (requires zero external checkpoints or datasets):

```bash
python3 -m unittest discover -s tests -v
```

Expected directory layout under `$TAP_MINI_SAM_DATA_ROOT`:
- `sim_single/{prod,pilot,test_clips,final_split.json}` and `sim_single_events/`
- `sim_dual/` and `sim_dual_events/`
- `sim_std_event/{...,split_48.json}` and `sim_std_event_events/` (supplementary simulation pool)
- `real_labels/{frames,out/labels,point_tracks,events,real_init_states.json,{train,dev,test_single,test_dual}_windows.txt}`

---

## Dataset Splits & Annotation Protocol

- **Real-Shot Benchmark (64 clips, 10,575 frames, `512x512`)**:
  - **Strict Sortie Disjointness**: `train` (40 clips, 6,000 frames) is drawn from **6 flight sorties** (`single`, `trees`, `house`, `trio1`, `trio2`, `dualsame`), strictly disjoint from the **5 unseen evaluation sorties** (`street`, `clutter`, `glare`, `dualdiff`, `dualclutter`), which are partitioned into non-overlapping temporal windows for `dev` (11 clips, 1,959 frames), `test_single` (6 clips, 900 frames), and `test_dual` (7 clips, 1,716 frames).
  - **Cross-Airframe Generalization**: `street_*` evaluation clips capture an unseen DJI airframe against residential buildings (`256x256` ROI upsampled to `512x512`, including monochrome rotated clips), whereas all training clips capture Autel EVO Max 4T airframes.
  - **Ground-Truth Masks & Synthetic Events**: Real-shot silhouette masks were initialized with SAM 2.1 and manually verified clip-by-clip (which mildly favors SAM-family baselines). Because no hardware event camera was deployed outdoors, real-shot events were synthesized from consecutive raw RGB frames via `v2e`-style log-luminance differencing.
- **Simulated Benchmark (Mitsuba 3.9.1, 240 frames/clip, 30 fps, `512x512`)**:
  - **35-Clip Single-UAV Sealed Test (`sim_single/test_clips`)** & **12-Clip Dual-UAV Sealed Test (`sim_dual`, modulo-4 split)**: Physically rendered 480 Hz events (`60 fps x 8` substeps) with exact ray-traced pixel coverage masks and 8 on-body semantic keypoints (`center`, `nose`, `motor_1`, `motor_2`, `motor_3`, `camera`, `gear_left`, `gear_right`). Supplementary training clips (`sim_std_event`, 42 train + 6 `val_sim_sky`) use 240 Hz physically rendered events.

---

## Training & Evaluation Commands

### Curriculum Training (Table 1 Variants)

`scripts/train_ablations.sh` runs the exact 4-stage curriculum used for all Table 1 checkpoints (`Stage 1A` mask decoder pretraining -> `Stage 1B` joint point/FiLM unlocking -> `Stage 2A` 1,600-step OneCycle joint Sim+Real multi-instance adaptation -> `Stage 2B` 1,000-step Cosine self-rollout refinement):

```bash
# Full model (RGB + Events, 831,354 params)
DATA_ROOT=/path/to/data TAPIR_CKPT=/path/to/bootstapir_checkpoint_v2.pt bash scripts/train_ablations.sh full

# Fair RGB-only baseline (--no-events, 618,042 params)
DATA_ROOT=/path/to/data TAPIR_CKPT=/path/to/bootstapir_checkpoint_v2.pt bash scripts/train_ablations.sh no_events

# Without HiResBoundaryRefiner (--no-edge-refiner, 704,681 params)
DATA_ROOT=/path/to/data TAPIR_CKPT=/path/to/bootstapir_checkpoint_v2.pt bash scripts/train_ablations.sh no_edge_refiner
```

### Benchmark Evaluation & Ablation Suites

```bash
# Real-shot strict evaluation (Table 2 pillar ablations + Independent Mask-First + Bare BootsTAPIR)
python3 -m tap_mini_sam.eval_real \
  --ckpt /path/to/phase2_last.pt --tag full_model \
  --settings full no_point_first no_exclusion no_mem_gate mask_first_indep bare_tapir \
  --out-dir outputs/eval_real

# Table 1: Simulation single-UAV 35-clip benchmark (default --protocol single_relock)
python3 -m tap_mini_sam.eval_sim \
  --benchmark single --protocol single_relock \
  --ckpt /path/to/phase2_last.pt --tag full_model \
  --out-dir outputs/eval_sim_single

# Simulation dual-UAV 12-clip crossing/occlusion benchmark (depth-ordered GT masks)
python3 -m tap_mini_sam.eval_sim \
  --benchmark dual --ckpt /path/to/phase2_last.pt --tag full_model \
  --settings mask_first_indep full \
  --out-dir outputs/eval_sim_dual

# Enable lossless torch.compile + CUDA Graph real-time acceleration during evaluation
python3 -m tap_mini_sam.eval_real \
  --ckpt /path/to/phase2_last.pt --tag full_model_fast \
  --settings full --accel compile_cudagraph \
  --out-dir outputs/eval_real_fast

# Reproduce 5-tier single-GPU streaming & disk E2E latency benchmark + equivalence check
python3 -m tap_mini_sam.benchmark_speed \
  --ckpt /path/to/phase2_last.pt \
  --out outputs/speed_benchmark.json
```

---

## Verified Benchmark Results

### Table 1: Model & Modality Ablations (Controlled Recipe & Seed)

| Variant | Trainable Params | Real `test_all13` StrictIDF1@50 | Real `test_single` / `test_dual` | Sim 35-Clip OnBody / Centre / Relock | Sim 35-Clip Hit@4 / AJ / OccAcc |
|---|---:|---:|---:|---:|---:|
| **Full Model (RGB + Events)** | 831,354 | 85.3 `[75.8, 94.1]` | 93.9 / 77.9 | **91.6** / **96.3** / **63.7** | **51.7** / **34.5** / **91.1** |
| **w/o Event Branch (RGB-Only)** | 618,042 | 85.8 `[74.8, 94.5]` | 88.4 / 83.5 | 82.6 / 78.8 / 48.6 | 47.8 / 31.3 / 81.3 |
| **w/o HiResBoundaryRefiner (& boundary aux losses)** | 704,681 | 77.7 `[66.5, 89.7]` | 85.1 / 71.4 | 78.0 / 79.9 / 43.8 | 45.0 / 31.4 / 83.8 |
| **w/o Mask Guidance & PostHead** (Bare TAPIR) | 0 | — | — | 52.3 / 58.1 / 28.1 | 27.7 / 17.9 / 74.5 |

> **Modality & Reference Baseline Findings**:
> - **Physical vs. Synthetic Events**: Physically rendered 480 Hz events deliver large gains on occluded simulation (`+9.0` OnBody, `+17.5` Centre, `+15.1` Relock over RGB-only), whereas frame-differenced synthetic events on real-shot RGB clips carry no extra sub-frame temporal information and perform within bootstrap variance of RGB-only (`85.3` vs. `85.8`, paired difference `+0.5 [-5.8, +6.4]`).
> - **High-Resolution Boundary Refinement**: Removing `HiResBoundaryRefiner` (and its boundary auxiliary losses) causes a statistically significant drop on both real clips (`-7.5`, paired 95% CI `[-15.0, -1.5]`) and simulation (`-13.6` OnBody, `-19.9` Relock).
> - **Causal Online SAM 2.1 Reference**: Under the identical frame-0 click prompts and causal forward-only propagation, `sam2.1_hiera_base_plus` (~80.8M params, mask-only without point tracking) reaches `86.5%` overall StrictIDF1@50 (`99.8` `test_single` / `75.1` `test_dual`) but incurs **307 ID-swap frames** and **221 out-of-view false-positive frames** across the 13 test clips, compared to **117 ID-swap frames** and **7 out-of-view FP frames** for our 0.83M head + 3-pillar tracker (`77.9` on `test_dual`).

### Table 2: Online Scheduling & Multi-Instance Pillar Ablations

| Online Tracker Setting | Real `test_all13` StrictIDF1@50 | Real `test_single` | Real `test_dual` | Real `dev` | Paired Δ vs. Full (All 13) | Real `test_dual` Swap↓ / OOV FP↓ |
|---|---:|---:|---:|---:|---:|---:|
| **Full 3-Pillar Tracker (`full`)** | **85.3** `[75.8, 94.1]` | **93.9** | **77.9** | **74.5** | — | **7.6%** / **0.8%** |
| **w/o Pillar 1: Point-First KF (`no_point_first`)** | 65.6 `[47.5, 83.3]` | 92.8 | 42.3 | 59.5 | −19.7 `[-31.8, -7.9]` | 9.1% / 0.2% |
| **w/o Pillar 2: Mutual Exclusion (`no_exclusion`)** | 71.3 `[55.9, 86.3]` | 93.9 | 51.9 | 65.1 | −14.0 `[-22.6, -5.8]` | 34.1% / 36.5% |
| **w/o Pillar 3: Safe Memory Gate (`no_mem_gate`)** | 83.0 `[70.8, 93.6]` | 93.9 | 73.6 | 74.0 | −2.3 `[-8.0, +0.9]` | 9.7% / 5.3% |
| **Independent Mask-First (`mask_first_indep`)** | 65.1 `[47.8, 82.5]` | 92.8 | 41.4 | 65.2 | −20.1 `[-30.9, -10.2]` | 40.0% / 46.4% |

- **Simulated Multi-Instance Trade-Off**: On the **12-clip simulated dual-UAV benchmark** (`eval_sim --benchmark dual`), the 3-pillar tracker (`full`) improves StrictIDF1@50 from **`59.4%` (`mask_first_indep`) to `65.7%`** while cutting cross-target ID swaps from **`29%` to `11%`** (RGB-only: `55.0% -> 62.1%`). Conversely, applying the multi-instance Point-First tracker directly to the **35-clip heavily occluded single-UAV simulation** (`--protocol multi_tracker`) reduces OnBody/Relock from `91.3% / 61.2%` (`mask_first_indep`) to `77.8% / 34.1%`, because pure-RGB TAPIR points can latch onto foreground bushes/pillars during full occlusion and lock `M_kf` onto background clutter instead of releasing `M_kf = 0` for global event+memory re-acquisition.
- **Opt-In Extensions**: To explore mitigations without altering any default benchmark numbers above, `eval_real` and `eval_sim` expose opt-in flags `--state-gated-relock` (skips pre-mask TAPIR when `OCCLUDED` in favor of `M_kf = 0` global search + constellation verification), `--adaptive-neg-radius` (scales click-only negative ring ceiling beyond 96 px for close-up targets), `--adaptive-zoom-gate`, and `--settings no_hard_guard`.

### Single-GPU Runtime, Lossless Acceleration & Module Latency (NVIDIA A100-SXM4-40GB, `batch=1`)

In unoptimized eager mode (`--accel none`), per-frame latency is dominated by Python/host-sync overhead inside frozen `BootsTAPIR`'s point-refinement step (`22–44 ms`) and per-frame disk JPEG/`.npy` decoding (`18–22 ms`), while our trainable `MiniSAMHead + PointPostHead` takes `< 5.5 ms` per instance. Enabling our lossless runtime acceleration (`--accel compile_cudagraph` in `tap_mini_sam/accel.py`: zero-sync TAPIR patches + batched `[1, 64, 96]` static memory slot encoding + `torch.compile` Triton fusion + explicit static `torch.cuda.CUDAGraph` replay) achieves **57.9–60.7 FPS single-UAV** and **38.1–39.0 FPS dual-UAV** real-time streaming inference on an idle single A100 (`torch 2.5.1+cu124`, `triton 3.1.0`, 3-run mean, Full 0.83M model):

| Scenario & Tracker Mode | Unoptimized Eager (`none`)<br/>Streaming Core / Disk E2E | **`torch.compile` + CUDA Graph (`compile_cudagraph`)**<br/>**Streaming Core (Speedup)** | **`compile_cudagraph`**<br/>Disk I/O E2E | Numerical Equivalence vs. Eager `none` |
|---|---:|---:|---:|---|
| **Single UAV** (`Q = 4`, `full` 3-Pillar) | `49.0 ms` (20.4 FPS) / `73.2 ms` (13.7 FPS) | **`17.28 ms/frame` (57.9 FPS, 2.84×)** | `38.38 ms` (26.1 FPS) | `100%` active & vis agree, `0.9995` mask IoU, `0.005 px` pt diff |
| **Single UAV** (`Q = 4`, `mask_first_indep`) | `49.0 ms` (20.4 FPS) / `71.2 ms` (14.1 FPS) | **`16.46 ms/frame` (60.7 FPS, 2.98×)** | `37.45 ms` (26.7 FPS) | `100%` active & vis agree, `0.9997` mask IoU, `0.005 px` pt diff |
| **Dual UAV** (`Q = 3, 1`, `full` 3-Pillar) | `87.5 ms` (11.4 FPS) / `109.8 ms` (9.1 FPS) | **`26.25 ms/frame` (38.1 FPS, 3.33×)** | `45.88 ms` (21.8 FPS) | `100%` active & vis agree, `0.9997` mask IoU, `0.008 px` pt diff |
| **Dual UAV** (`Q = 3, 1`, `mask_first_indep`) | `86.9 ms` (11.5 FPS) / `109.5 ms` (9.1 FPS) | **`25.62 ms/frame` (39.0 FPS, 3.39×)** | `46.33 ms` (21.6 FPS) | `100%` active & vis agree, `0.9999` mask IoU, `0.010 px` pt diff |

#### Per-Stage Streaming Latency Breakdown Before vs. After Acceleration (`full` 3-Pillar Tracker)

| Pipeline Stage (CUDA-Synchronized Streaming RAM) | Single UAV Eager | **Single UAV Accelerated** | Dual UAV Eager | **Dual UAV Accelerated** |
|---|---:|---:|---:|---:|
| Frozen BootsTAPIR Backbone (Shared 1×/frame) | 11.7 ms | **7.1 ms** | 11.7 ms | **7.1 ms** |
| Frozen BootsTAPIR Point Step | 22.0 ms | **2.0 ms (>10×)** | 44.2 ms | **4.2 ms (>10×)** |
| **`MiniSAMHead` Mask & Visibility Decoder (Ours)** | 4.4 ms | **1.4 ms** | 8.9 ms | **2.8 ms** |
| **`PointPostHead` Refinement + Box NMS (Ours)** | 0.7 ms | **0.3 ms** | 1.3 ms | **0.5 ms** |
| Query MoE + Search Bias + `MaskFeatureFiLM` | 3.1 ms | **2.0 ms** | 6.2 ms | **3.9 ms** |
| Memory Assembly + Bank Write + KF/3-Pillar Rules | 7.1 ms | **5.5 ms** | 15.2 ms | **8.7 ms** |

*(In Disk E2E mode, sequential JPEG + `.npy` event disk reads add `17.8–21.6 ms/frame`, accounting for `39%–52%` of total wall time once GPU execution is compressed to `16.5–26.3 ms`.)*

---

## Repository Structure

```text
TAP-Native-Mini-SAM/
├── tap_mini_sam/
│   ├── __init__.py        # Public API exports
│   ├── model.py           # Core stateless modules, 0-param containers, SharedTAPIRRunner, strict checkpoint loader
│   ├── accel.py           # Lossless runtime patcher, batched static memory, torch.compile + CUDA Graph backend
│   ├── utils.py           # Frozen BootsTAPIR loader, causal context & memory token assembly
│   ├── data.py            # Real & simulation loaders, lazy env-var resolution, deterministic worker seeding
│   ├── metrics.py         # Strict IDF1@50, Joint Strict Acc, ID-swap/speckle audit, built-in 6-metric sim scorer
│   ├── tracker.py         # Causal online 3-pillar tracker + ablation presets + bare TAPIR baseline
│   ├── train.py           # Curriculum trainer (Stage 1A -> 1B -> 2A/2B)
│   ├── eval_real.py       # Real-shot evaluation CLI (supports --accel compile_cudagraph)
│   ├── eval_sim.py        # Simulation evaluation CLI (35-clip single_relock & multi_tracker / 12-clip dual / valsky)
│   └── benchmark_speed.py # 5-tier streaming & disk E2E latency profiler + numerical equivalence verifier
├── scripts/
│   ├── train_ablations.sh
│   └── eval_ablations.sh
├── docs/
│   ├── architecture.png
│   └── online_pipeline.png
├── tests/
│   └── test_tap_mini_sam.py
├── LICENSE
├── THIRD_PARTY_ASSETS.md
├── pyproject.toml
└── requirements.txt
```

## License & Attribution

This repository's code is released under the **MIT License** ([LICENSE](LICENSE)). See [THIRD_PARTY_ASSETS.md](THIRD_PARTY_ASSETS.md) for BootsTAPIR (Apache-2.0) and formal CC BY 4.0 / CC0 1.0 attributions for the five Objaverse/Sketchfab 3D UAV meshes used in the synthetic benchmark.

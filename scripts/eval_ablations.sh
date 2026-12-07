#!/usr/bin/env bash
# Reproduce Table 1 & Table 2 evaluations on Real-Shot and Simulation benchmarks.
# Usage: DATA_ROOT=/path/to/data CKPT=/path/to/phase2_last.pt bash scripts/eval_ablations.sh
set -euo pipefail

DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to your dataset root}"
CKPT="${CKPT:?Set CKPT to the trained Phase 2 checkpoint}"
OUT_ROOT="${OUT_ROOT:-outputs/eval}"
PY="${PYTHON:-python3}"

export TAP_MINI_SAM_DATA_ROOT="$DATA_ROOT"
export TAP_MINI_SAM_TAPIR_CKPT="${TAPIR_CKPT:-}"

mkdir -p "$OUT_ROOT"

# Table 2: Real-shot online scheduling & multi-instance pillar ablations + Bare BootsTAPIR
"$PY" -u -m tap_mini_sam.eval_real \
  --ckpt "$CKPT" --tag full_model \
  --settings full no_point_first no_exclusion no_mem_gate mask_first_indep bare_tapir \
  --out-dir "$OUT_ROOT/real"

# Table 1: Simulation single-UAV 35-clip occlusion/scale benchmark (single_relock protocol)
"$PY" -u -m tap_mini_sam.eval_sim \
  --benchmark single --protocol single_relock \
  --ckpt "$CKPT" --tag full_model \
  --out-dir "$OUT_ROOT/sim_single"

# Simulation dual-UAV 12-clip crossing/occlusion benchmark (Independent Mask-First vs. Full 3-Pillar)
"$PY" -u -m tap_mini_sam.eval_sim \
  --benchmark dual --ckpt "$CKPT" --tag full_model \
  --settings mask_first_indep full \
  --out-dir "$OUT_ROOT/sim_dual"

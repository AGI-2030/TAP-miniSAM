#!/usr/bin/env bash
# Reproduce Table 1 curriculum training (Full model, RGB-only w/o Events, w/o Boundary Refiner).
# Usage: DATA_ROOT=/path/to/data TAPIR_CKPT=/path/to/bootstapir.pt bash scripts/train_ablations.sh [full|no_events|no_edge_refiner]
set -euo pipefail

VARIANT="${1:-full}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to your dataset root}"
OUT_ROOT="${OUT_ROOT:-outputs/ablations}"
PY="${PYTHON:-python3}"

export TAP_MINI_SAM_DATA_ROOT="$DATA_ROOT"
export TAP_MINI_SAM_TAPIR_CKPT="${TAPIR_CKPT:-}"

EXTRA_ARGS=()
case "$VARIANT" in
  full)            ;;
  no_events)       EXTRA_ARGS+=(--no-events) ;;
  no_edge_refiner) EXTRA_ARGS+=(--no-edge-refiner) ;;
  *) echo "Unknown variant: $VARIANT (expected full, no_events, or no_edge_refiner)" >&2; exit 2 ;;
esac

EXP_DIR="$OUT_ROOT/$VARIANT"
mkdir -p "$EXP_DIR"

# Stage 1A: Mask decoder + event stem + high-res boundary refiner on simulated single-UAV windows
"$PY" -u -m tap_mini_sam.train --phase 1a "${EXTRA_ARGS[@]}" \
  --steps 1800 --batch-size 8 --window-len 10 --lr 1.5e-3 --oov-prob 0.25 --seed 44 \
  --out-dir "$EXP_DIR/phase1a"

# Stage 1B: Unlock MoEQueryFusion, PointPostHead, and MaskFeatureFiLM with point supervision
"$PY" -u -m tap_mini_sam.train --phase 1b "${EXTRA_ARGS[@]}" \
  --init-ckpt "$EXP_DIR/phase1a/phase1a_last.pt" \
  --steps 750 --batch-size 4 --window-len 12 --lr 5.0e-4 --mkf-drop-prob 0.20 --oov-prob 0.25 --seed 44 \
  --out-dir "$EXP_DIR/phase1b"

# Stage 2A: Joint Sim+Real multi-instance adaptation (OneCycle, max_lr=3.0e-4, 1600 steps)
"$PY" -u -m tap_mini_sam.train --phase 2 "${EXTRA_ARGS[@]}" \
  --init-ckpt "$EXP_DIR/phase1b/phase1b_last.pt" \
  --steps 1600 --batch-size 4 --window-len 16 --lr 3.0e-4 --lr-schedule onecycle \
  --pred-state-prob 0.50 --oov-prob 0.30 --oov-loss-weight 0.75 --seed 44 \
  --out-dir "$EXP_DIR/phase2a"

# Stage 2B: Higher self-rollout cosine fine-tuning (1.0e-4 -> 1.0e-5, 1000 steps)
"$PY" -u -m tap_mini_sam.train --phase 2 "${EXTRA_ARGS[@]}" \
  --init-ckpt "$EXP_DIR/phase2a/phase2_last.pt" \
  --steps 1000 --batch-size 4 --window-len 16 --lr 1.0e-4 --lr-min 1.0e-5 --lr-schedule cosine \
  --pred-state-prob 0.65 --oov-prob 0.30 --oov-loss-weight 0.80 --seed 103 \
  --out-dir "$EXP_DIR/phase2"

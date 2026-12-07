"""Real-shot strict evaluation CLI for TAP-Native Mini-SAM.

Evaluates Table 1 & Table 2 configurations on the real-shot splits (``dev``, ``test_single``,
``test_dual``, and aggregated ``test_all13``), supporting:
- ``full``: Canonical model + 3-pillar online multi-instance tracker.
- ``no_point_first``: Removes Pillar 1 (KF follows mask only, without TAPIR point lead).
- ``no_exclusion``: Removes Pillar 2 (independent per-instance logits & memory, no territory exclusion).
- ``no_mem_gate``: Removes Pillar 3 (naive visible-frame memory push without 3-condition gate).
- ``mask_first_indep``: Independent per-instance Mask-First rollout (all 3 multi-instance pillars off).
- ``no_hard_guard``: Keeps soft repulsion & competitive softmax while disabling hard territory guards.
- ``bare_tapir``: Frozen BootsTAPIR without Mini-SAM mask guidance or PostHead.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from tap_mini_sam.accel import ACCEL_MODES, AccelerationSession
from tap_mini_sam.data import (
    discover_real_windows,
    get_default_data_path,
    gt_box_512,
    list_real_frame_paths,
    load_init_states,
    load_real_gt,
    load_real_mask,
    parse_clip_instances,
)
from tap_mini_sam.metrics import StrictClipAccumulator, aggregate_strict_report, box_iou_xyxy
from tap_mini_sam.model import SharedTAPIRRunner, load_checkpoint
from tap_mini_sam.tracker import TRACKER_PRESETS, TrackerConfig, run_bare_tapir_clip, run_tracker_clip
from tap_mini_sam.utils import load_frozen_tapir


SPLITS = ("dev", "test_single", "test_dual")
VALID_SETTINGS = TRACKER_PRESETS + ("bare_tapir",)

PATHOLOGY_KEYS = (
    "eval_frames",
    "inst_eval_frames",
    "vis_gt_inst_frames",
    "strict_tp_inst_frames",
    "tree_bg_fp_inst_frames",
    "oov_fp_inst_frames",
    "ab_swap_inst_frames",
    "ab_overlap_frames",
    "speckle_inst_frames",
)


def _extract_sortie_id(win: str) -> str:
    parts = win.split("_")
    return f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else win


def assert_real_splits_disjoint(real_root: str) -> None:
    """Enforce zero window overlap across all splits and zero sortie overlap between train and evaluation."""
    sp_names = ("train", "dev", "test_single", "test_dual")
    sp_wins = {sp: set(discover_real_windows(real_root, split=sp)) for sp in sp_names}
    for i, a in enumerate(sp_names):
        for b in sp_names[i + 1 :]:
            inter = sp_wins[a] & sp_wins[b]
            assert not inter, f"Window leakage between {a} and {b}: {sorted(inter)}"

    train_sorties = {_extract_sortie_id(w) for w in sp_wins["train"]}
    eval_sorties = {_extract_sortie_id(w) for w in (sp_wins["dev"] | sp_wins["test_single"] | sp_wins["test_dual"])}
    sortie_inter = train_sorties & eval_sorties
    assert not sortie_inter, f"Sortie leakage between train and evaluation splits: {sorted(sortie_inter)}"
    print(
        f"[audit] Zero-leakage verified: train={len(sp_wins['train'])} ({len(train_sorties)} sorties), "
        f"dev={len(sp_wins['dev'])}, test_single={len(sp_wins['test_single'])}, "
        f"test_dual={len(sp_wins['test_dual'])} ({len(eval_sorties)} unseen evaluation sorties).",
        flush=True,
    )


def score_and_scan_real_trace(
    win: str,
    total_frames: int,
    inst_meta: Dict[str, Dict[str, Any]],
    gt: List[Dict[str, Any]],
    packed: Any,
    img_hw: Tuple[int, int],
    trace: Dict[int, Dict[Any, Dict[str, Any]]],
    has_mask: bool = True,
    has_pts: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    acc = StrictClipAccumulator(win=win, total_frames=total_frames, inst_meta=inst_meta)
    start_f = min(inst_meta[iid]["init_frame"] for iid in inst_meta)

    eval_frames = inst_eval_frames = tree_bg_fp_frames = oov_fp_frames = 0
    ab_swap_frames = ab_overlap_frames = speckle_frames = strict_tp_inst_frames = vis_gt_inst_frames = 0
    iids = sorted(inst_meta.keys())

    for fi in range(start_f + 1, total_frames):
        eval_frames += 1
        gt_dict: Dict[str, Dict[str, Any]] = {}
        for iid in iids:
            gm = load_real_mask(packed, fi, iid, out_size=128, img_hw=img_hw)
            gt_dict[iid] = {"gt_mask_128": gm, "gt_box_512": gt_box_512(gt[fi], iid, gm, img_hw)}

        pred_dict: Dict[str, Dict[str, Any]] = {}
        f_tr = trace.get(fi, {})
        for iid in iids:
            if fi <= inst_meta[iid]["init_frame"]:
                continue
            inst_eval_frames += 1
            pr = f_tr.get(iid)
            if pr is None:
                pred_dict[iid] = {
                    "is_active": False,
                    "pred_mask_128": np.zeros((128, 128), dtype=np.float32) if has_mask else None,
                    "pred_box_512": np.zeros((4,), dtype=np.float32),
                    "pred_pts_512": np.zeros_like(inst_meta[iid]["init_points"]) if has_pts else None,
                    "pred_pts_vis": np.zeros((len(inst_meta[iid]["init_points"]),), dtype=bool) if has_pts else None,
                }
            else:
                pred_dict[iid] = {
                    "is_active": bool(pr.get("is_active", False)),
                    "pred_mask_128": pr.get("mask_128") if has_mask else None,
                    "pred_box_512": pr.get("box_512"),
                    "pred_pts_512": pr.get("pts_512") if has_pts else None,
                    "pred_pts_vis": pr.get("pts_vis") if has_pts else None,
                }

        outcomes = acc.step_clip_frame(fi, gt_dict, pred_dict)
        active_boxes = [
            pred_dict[iid]["pred_box_512"]
            for iid in pred_dict
            if pred_dict[iid]["is_active"] and pred_dict[iid]["pred_box_512"] is not None
        ]
        if any(
            box_iou_xyxy(active_boxes[i], active_boxes[j]) > 0.08
            for i in range(len(active_boxes))
            for j in range(i + 1, len(active_boxes))
        ):
            ab_overlap_frames += 1

        for iid, out in outcomes.items():
            if out.gt_vis:
                vis_gt_inst_frames += 1
            if out.strict_hit50:
                strict_tp_inst_frames += 1
            if out.speckle_bloated:
                speckle_frames += 1
            if out.frame_ab_swap:
                ab_swap_frames += 1
            if out.oov_fp:
                oov_fp_frames += 1
            if out.gt_vis and out.any_active and (not out.frame_ab_swap):
                if box_iou_xyxy(pred_dict[iid]["pred_box_512"], gt_dict[iid]["gt_box_512"]) < 0.05:
                    tree_bg_fp_frames += 1

    pathology = {
        "eval_frames": eval_frames,
        "inst_eval_frames": inst_eval_frames,
        "vis_gt_inst_frames": vis_gt_inst_frames,
        "strict_tp_inst_frames": strict_tp_inst_frames,
        "tree_bg_fp_inst_frames": tree_bg_fp_frames,
        "oov_fp_inst_frames": oov_fp_frames,
        "ab_swap_inst_frames": ab_swap_frames,
        "ab_overlap_frames": ab_overlap_frames,
        "speckle_inst_frames": speckle_frames,
    }
    return acc.summarize(), pathology


def _sum_pathologies(clip_map: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    tot = {k: 0 for k in PATHOLOGY_KEYS}
    for p in clip_map.values():
        for k in PATHOLOGY_KEYS:
            tot[k] += int(p.get(k, 0))
    return tot


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Real-shot strict evaluation for TAP-Native Mini-SAM")
    p.add_argument("--ckpt", type=str, default=None, help="Checkpoint .pt (optional when only running bare_tapir)")
    p.add_argument("--tag", type=str, default="model", help="Output tag prefix")
    p.add_argument("--settings", nargs="+", default=["full"], choices=list(VALID_SETTINGS))
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--real-root", type=str, default=None)
    p.add_argument("--events-root", type=str, default=None, help="Override events root containing events/<win>.npy")
    p.add_argument("--tapir-ckpt", type=str, default=None)
    p.add_argument("--only-windows", nargs="*", default=None)
    p.add_argument("--overwrite", action="store_true", default=False)
    # Opt-in tracker extensions (default False for exact paper benchmark parity)
    p.add_argument("--state-gated-relock", action="store_true", default=False)
    p.add_argument("--adaptive-zoom-gate", action="store_true", default=False)
    p.add_argument("--adaptive-neg-radius", action="store_true", default=False)
    p.add_argument(
        "--accel",
        type=str,
        default="none",
        choices=list(ACCEL_MODES),
        help="Optional lossless inference acceleration tier (default: none)",
    )
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    real_root = args.real_root if args.real_root is not None else get_default_data_path("real_labels")
    if not real_root or not os.path.isdir(real_root):
        raise FileNotFoundError(f"Real-shot dataset directory not found: {real_root!r}")

    need_ckpt = any(s != "bare_tapir" for s in args.settings)
    if need_ckpt and not args.ckpt:
        raise ValueError("--ckpt is required unless evaluating only bare_tapir")

    os.makedirs(args.out_dir, exist_ok=True)
    assert_real_splits_disjoint(real_root)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_checkpoint(args.ckpt, device) if need_ckpt else None
    if model is not None:
        print(
            f"[eval_real] {args.tag}: events={model.use_events} edge_refiner={model.use_edge_refiner} "
            f"params={model.param_summary()}",
            flush=True,
        )
    runner = SharedTAPIRRunner(load_frozen_tapir(device, tapir_ckpt=args.tapir_ckpt), img_size=(512, 512))

    init_clips = load_init_states(real_root)
    split_windows = {sp: discover_real_windows(real_root, split=sp) for sp in SPLITS}
    if args.only_windows:
        allow = set(args.only_windows)
        split_windows = {sp: [w for w in ws if w in allow] for sp, ws in split_windows.items()}

    summary_rows: List[Tuple[str, Dict[str, float], Dict[str, int]]] = []
    t0 = time.time()

    with AccelerationSession(model, runner, device, mode=args.accel) as accel_backend:
        for setting in args.settings:
            out_json = os.path.join(args.out_dir, f"real_{args.tag}__{setting}.json")
            if os.path.isfile(out_json) and not args.overwrite:
                print(f"[eval_real] exists, skip: {out_json}", flush=True)
                continue

            recs: Dict[str, List[Dict[str, Any]]] = {sp: [] for sp in SPLITS}
            paths: Dict[str, Dict[str, Dict[str, Any]]] = {sp: {} for sp in SPLITS}
            cfg = (
                None
                if setting == "bare_tapir"
                else TrackerConfig.from_preset(
                    setting,
                    state_gated_relock=args.state_gated_relock,
                    adaptive_zoom_gate=args.adaptive_zoom_gate,
                    adaptive_neg_radius=args.adaptive_neg_radius,
                )
            )

            for sp in SPLITS:
                for win in split_windows[sp]:
                    frame_paths = list_real_frame_paths(real_root, win)
                    gt = load_real_gt(os.path.join(real_root, "out", "labels", f"{win}.jsonl"))
                    masks_p = os.path.join(real_root, "out", "labels", f"{win}_masks.npz")
                    total_frames = min(len(frame_paths), len(gt))
                    inst_meta = parse_clip_instances(init_clips.get(win, {}), total_frames)
                    if not inst_meta or total_frames == 0:
                        continue

                    first = cv2.imread(frame_paths[0], cv2.IMREAD_COLOR)
                    img_hw = (first.shape[0], first.shape[1]) if first is not None else (512, 512)
                    if setting == "bare_tapir":
                        tr = run_bare_tapir_clip(frame_paths, total_frames, inst_meta, runner, device)
                    else:
                        assert model is not None
                        tr = run_tracker_clip(
                            frame_paths,
                            total_frames,
                            inst_meta,
                            model,
                            runner,
                            device,
                            config=cfg,
                            real_root=real_root,
                            win=win,
                            events_root=args.events_root,
                            accel=accel_backend,
                        )

                    packed = np.load(masks_p) if os.path.isfile(masks_p) else None
                    try:
                        sr, pa = score_and_scan_real_trace(
                            win,
                            total_frames,
                            inst_meta,
                            gt,
                            packed,
                            img_hw,
                            tr,
                            has_mask=(setting != "bare_tapir"),
                            has_pts=True,
                        )
                    finally:
                        if packed is not None:
                            packed.close()
                    recs[sp].append(sr)
                    paths[sp][win] = pa
                    print(
                        f"[{args.tag} | {setting} | {sp}] {win:26s} strict={sr['clip_macro']['strict_idf1_50'] * 100:5.1f}%",
                        flush=True,
                    )

            reps = {sp: aggregate_strict_report(sp, recs[sp]) for sp in SPLITS if recs[sp]}
            if recs["test_single"] or recs["test_dual"]:
                reps["test_all13"] = aggregate_strict_report("test_all13", recs["test_single"] + recs["test_dual"])

            ptot = {sp: _sum_pathologies(paths[sp]) for sp in SPLITS}
            ptot["test_all13"] = _sum_pathologies({**paths["test_single"], **paths["test_dual"]})

            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "tag": args.tag,
                        "setting": setting,
                        "ckpt": args.ckpt,
                        "accel": args.accel,
                        "splits": reps,
                        "clips": recs,
                        "pathology_clips": paths,
                        "pathology_totals": ptot,
                    },
                    f,
                    indent=2,
                )

            row_scores = {
                k: float(reps[k]["overall"]["metrics"]["strict_idf1_50"]["mean"] * 100.0)
                for k in ("dev", "test_single", "test_dual", "test_all13")
                if k in reps and reps[k]["overall"]["metrics"].get("strict_idf1_50")
            }
            summary_rows.append((setting, row_scores, ptot["test_all13"]))
            print(f"[eval_real] {args.tag} | {setting} -> {row_scores} ({time.time() - t0:.0f}s)", flush=True)

    if summary_rows:
        print("\n| Setting | test_all13 | test_single | test_dual | dev | Swaps | OOV FP | Speckles |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|")
        for setting, rs, pt in summary_rows:
            print(
                f"| {setting} | {rs.get('test_all13', 0.0):.1f} | {rs.get('test_single', 0.0):.1f} | "
                f"{rs.get('test_dual', 0.0):.1f} | {rs.get('dev', 0.0):.1f} | "
                f"{pt['ab_swap_inst_frames']} | {pt['oov_fp_inst_frames']} | {pt['speckle_inst_frames']} |"
            )


if __name__ == "__main__":
    main()

"""Simulation evaluation CLI for TAP-Native Mini-SAM.

Supports three simulation benchmarks via ``--benchmark``:
- ``single``: 35-clip simulated single-UAV occlusion/scale test set.
  - ``--protocol single_relock`` (default, Table 1 protocol): single-instance Mask-First
    evaluation with frame-0 GT prompt initialization, active-frame memory updates, and
    global ``M_kf=0`` + TAPIR constellation re-acquisition on occlusion. Exports the full
    17-key ``.npz`` prediction schema and computes all 6 metrics (``Hit@4px``, ``OnBody``,
    ``AJ``, ``OccAcc``, ``Centre``, ``Relock``) built-in.
  - ``--protocol multi_tracker``: click-only multi-instance ``run_tracker_clip`` evaluation
    across ``--settings`` (e.g., ``mask_first_indep`` vs. ``full``).
- ``dual``: 12-clip simulated dual-UAV crossing/occlusion test set with depth-ordered GT masks.
- ``valsky``: 6-clip simulated held-out validation set (sky, clutter, and dual scenarios).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from tap_mini_sam.accel import ACCEL_MODES, AccelerationSession
from tap_mini_sam.data import (
    NUM_SEMANTIC_KPS,
    OFFICIAL_KEYPOINT_INDICES,
    all_valid_sim_segs,
    box_from_mask,
    discover_sim_dual_clips,
    find_sim_rgb_path,
    get_default_data_path,
    load_events_frame,
    load_sim_gt,
    load_sim_mask,
    load_sim_rgb,
    purify_mask_128,
    resolve_sim_events_path,
    sample_safe_negative_points,
    seg_prefix_name,
    synth_kps_from_mask_or_box,
)
from tap_mini_sam.metrics import (
    StrictClipAccumulator,
    aggregate_sim_single_scores,
    aggregate_strict_report,
    score_sim_single_npz,
)
from tap_mini_sam.model import (
    InstanceState,
    KalmanTracker2D,
    MultiScaleMemoryBank,
    SharedTAPIRRunner,
    TAPNativeMiniSAM,
    load_checkpoint,
)
from tap_mini_sam.tracker import (
    TRACKER_PRESETS,
    TrackerConfig,
    _gaussian_prior_map,
    find_tapir_constellation_candidate,
    run_bare_tapir_clip,
    run_tracker_clip,
)
from tap_mini_sam.utils import (
    assemble_memory_tokens,
    box_center_wh,
    build_slot_meta,
    init_base_q_features,
    init_causal_ctx,
    load_frozen_tapir,
    mask_log_scale,
    sample_grid_features,
)


VALID_SETTINGS = TRACKER_PRESETS + ("bare_tapir",)
DEFAULT_KP_NAMES = ["center", "nose", "motor_1", "motor_2", "motor_3", "camera", "gear_left", "gear_right"]


def _normalize_truth_hidden(truth: np.ndarray, hidden: np.ndarray, T: int, Q: int) -> Tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(truth, dtype=np.float32)
    hidden = np.asarray(hidden, dtype=bool)
    if truth.ndim == 3 and truth.shape[0] == T and truth.shape[1] == Q and T != Q:
        truth = np.transpose(truth, (1, 0, 2))
    if hidden.ndim == 2 and hidden.shape[0] == T and hidden.shape[1] == Q and T != Q:
        hidden = np.transpose(hidden, (1, 0))
    return truth, hidden


def _first_visible_frame(hidden_qt: np.ndarray, vis_frac: np.ndarray) -> int:
    vis_any = (~hidden_qt).any(axis=0)
    idxs = np.nonzero(vis_any)[0]
    if len(idxs) > 0:
        return int(idxs[0])
    vf_idxs = np.nonzero(vis_frac > 0.15)[0]
    return int(vf_idxs[0]) if len(vf_idxs) > 0 else 0


def _get_keypoint_queries(
    gt_records: List[Dict[str, Any]], seg_dir: str
) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    T = len(gt_records)
    try:
        import final_run  # type: ignore

        if hasattr(final_run, "keypoint_queries"):
            res = final_run.keypoint_queries(seg_dir)
            if isinstance(res, tuple) and len(res) >= 4:
                _, names, truth_raw, hidden_raw = res[0], res[1], res[2], res[3]
                Q = len(names)
                truth, hidden = _normalize_truth_hidden(truth_raw, hidden_raw, T, Q)
                gt_box = np.zeros((T, 4), dtype=np.float32)
                vis_frac = np.zeros((T,), dtype=np.float32)
                for i, rec in enumerate(gt_records):
                    tlist = rec.get("targets", [])
                    if tlist:
                        if tlist[0].get("bbox_amodal_xyxy"):
                            gt_box[i] = np.asarray(tlist[0]["bbox_amodal_xyxy"], dtype=np.float32)
                        vis_frac[i] = float(tlist[0].get("visible_fraction", 0.0))
                init_idx = _first_visible_frame(hidden, vis_frac)
                return init_idx, truth[:, init_idx, :].copy(), truth, hidden, gt_box, vis_frac, [str(n) for n in names]
    except Exception:
        pass

    Q = NUM_SEMANTIC_KPS
    truth = np.zeros((Q, T, 2), dtype=np.float32)
    hidden = np.ones((Q, T), dtype=bool)
    gt_box = np.zeros((T, 4), dtype=np.float32)
    vis_frac = np.zeros((T,), dtype=np.float32)
    for i, rec in enumerate(gt_records):
        tlist = rec.get("targets", [])
        if not tlist:
            continue
        t0 = tlist[0]
        if t0.get("bbox_amodal_xyxy") and len(t0["bbox_amodal_xyxy"]) == 4:
            gt_box[i] = np.asarray(t0["bbox_amodal_xyxy"], dtype=np.float32)
        vf = float(t0.get("visible_fraction", 0.0))
        vis_frac[i] = vf
        kp_px, kp_v = t0.get("keypoints_px"), t0.get("keypoints_visible")
        if kp_px is not None and len(kp_px) >= 10:
            truth[:, i, :] = np.asarray(kp_px, dtype=np.float32)[list(OFFICIAL_KEYPOINT_INDICES)]
            hidden[:, i] = (
                ~np.asarray(kp_v, dtype=bool)[list(OFFICIAL_KEYPOINT_INDICES)]
                if kp_v is not None and len(kp_v) >= 10
                else ~(vf > 0.05)
            )
        elif kp_px is not None and len(kp_px) >= Q:
            truth[:, i, :] = np.asarray(kp_px[:Q], dtype=np.float32)
            hidden[:, i] = ~np.asarray(kp_v[:Q], dtype=bool) if kp_v is not None and len(kp_v) >= Q else ~(vf > 0.05)

    init_idx = _first_visible_frame(hidden, vis_frac)
    return init_idx, truth[:, init_idx, :].copy(), truth, hidden, gt_box, vis_frac, list(DEFAULT_KP_NAMES)


def _kf_box(kf: KalmanTracker2D) -> np.ndarray:
    st = kf._state_dict()
    cx, cy = float(st["cx"]), float(st["cy"])
    w, h = max(4.0, float(st["w"])), max(4.0, float(st["h"]))
    return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32)


def _sim_mask_iou(pred_prob: np.ndarray, gt_mask: np.ndarray, thr: float = 0.5) -> float:
    p = pred_prob >= thr
    g = gt_mask >= 0.25
    inter = float(np.logical_and(p, g).sum())
    union = float(np.logical_or(p, g).sum())
    if union <= 0.0:
        return 1.0 if inter == 0.0 else 0.0
    return inter / union


@torch.no_grad()
def evaluate_single_relock_clip(
    seg_dir: str,
    clip_name: str,
    model: Optional[TAPNativeMiniSAM],
    runner: SharedTAPIRRunner,
    device: torch.device,
    events_dir: Optional[str] = None,
    use_post_head: bool = True,
    k_short: int = 4,
    k_mid: int = 4,
    tau_vis: float = 0.40,
    tau_low: float = 0.20,
    n_oov: int = 5,
    n_max_occ: int = 45,
    tight_gate: bool = False,
    tapir_relock: bool = True,
    relock_tau_vis: float = 0.35,
    relock_min_pts: int = 3,
) -> Tuple[Dict[str, Any], Dict[str, Any], List[np.ndarray]]:
    """Run the Table 1 single-UAV evaluation protocol on one simulated clip."""
    gt_records = load_sim_gt(seg_dir)
    T = len(gt_records)
    init_idx, query, truth, hidden, gt_box, vis_frac, names = _get_keypoint_queries(gt_records, seg_dir)
    Q = query.shape[0]
    use_events = bool(model is not None and model.use_events)

    events_mmap = None
    if use_events and events_dir:
        ev_p = resolve_sim_events_path(events_dir, seg_dir)
        if ev_p is not None and os.path.isfile(ev_p):
            try:
                events_mmap = np.load(ev_p, mmap_mode="r")
            except Exception:
                events_mmap = None

    rows = np.arange(T, dtype=np.int64)
    plain_xy = np.zeros((Q, T, 2), dtype=np.float32)
    plain_vis = np.zeros((Q, T), dtype=bool)
    ours_xy = np.zeros((Q, T, 2), dtype=np.float32)
    ours_vis = np.zeros((Q, T), dtype=bool)
    tapir_xy = np.zeros((Q, T, 2), dtype=np.float32)
    tapir_vis = np.zeros((Q, T), dtype=bool)
    pred_box = np.zeros((T, 4), dtype=np.float32)
    held = np.zeros((T,), dtype=bool)
    cent_box = np.zeros((T, 4), dtype=np.float32)
    cent_lost = np.zeros((T,), dtype=bool)

    gt_masks_128 = [load_sim_mask(seg_dir, fi, target_id=1, out_size=128) for fi in range(T)]

    rgb_0_np = load_sim_rgb(seg_dir, init_idx, side=512)
    rgb_0 = torch.from_numpy(rgb_0_np).permute(2, 0, 1).unsqueeze(0).float().to(device) / 127.5 - 1.0
    gt_mask_0_np = gt_masks_128[init_idx]
    gt_mask_0 = torch.from_numpy(gt_mask_0_np).unsqueeze(0).unsqueeze(0).to(device)

    grids_0, hires_0, lowres_0 = runner.extract_grids(rgb_0)
    q0_t = torch.from_numpy(query).unsqueeze(0).to(device)
    base_q_features, num_levels = init_base_q_features(runner, rgb_0, q0_t, grids_0)

    q_hi_0 = sample_grid_features(hires_0, q0_t)
    q_lo_0 = sample_grid_features(lowres_0, q0_t)
    plain_ctx = init_causal_ctx(runner, Q, 1, num_levels, device)

    plain_xy[:, init_idx] = query
    plain_vis[:, init_idx] = ~hidden[:, init_idx]
    ours_xy[:, init_idx] = query
    ours_vis[:, init_idx] = ~hidden[:, init_idx]
    tapir_xy[:, init_idx] = query
    tapir_vis[:, init_idx] = ~hidden[:, init_idx]
    pred_box[init_idx] = gt_box[init_idx]
    held[init_idx] = True
    cent_box[init_idx] = gt_box[init_idx]

    inst: Optional[InstanceState] = None
    pos_prompt: Optional[torch.Tensor] = None
    neg_prompt: Optional[torch.Tensor] = None
    init_scale = 12.0

    if model is not None:
        neg_pts_np = sample_safe_negative_points(
            gt_mask_0_np, k_neg=4, halo_px_512=8, side=512, rng=np.random.default_rng(0)
        )
        neg_pts_t = torch.from_numpy(neg_pts_np).unsqueeze(0).to(device)
        q_hi_neg = sample_grid_features(hires_0, neg_pts_t)
        q_lo_neg = sample_grid_features(lowres_0, neg_pts_t)
        pos_prompt = model.mini_sam.encode_prompt_tokens(q_lo_0, q_hi_0, is_pos=True, is_self=True).squeeze(0)
        neg_prompt = model.mini_sam.encode_prompt_tokens(q_lo_neg, q_hi_neg, is_pos=False, is_self=True).squeeze(0)
        m0_64 = F.interpolate(gt_mask_0, size=(64, 64), mode="area")
        quad_0 = model.mini_sam.extract_quadrant_tokens(lowres_0, m0_64, raw=True).squeeze(0)

        bank = MultiScaleMemoryBank(k_short=k_short, s_short=1, k_mid=k_mid, s_mid=8)
        bank.set_anchor(
            frame_idx=init_idx,
            app_tokens=quad_0,
            q_hi=q_hi_0.squeeze(0),
            q_lo=q_lo_0.squeeze(0),
            log_s=mask_log_scale(gt_mask_0),
            conf=1.0,
        )
        kf = KalmanTracker2D()
        cx0, cy0, w0, h0 = box_center_wh(torch.from_numpy(gt_box[init_idx]))
        kf.start(cx0, cy0, w0, h0)
        init_scale = max(float(w0), float(h0), 12.0)

        ctx_0 = init_causal_ctx(runner, Q, 1, num_levels, device)
        inst = InstanceState(inst_id=1, state="ACTIVE", bank=bank, kf=kf, tapir_ctx=ctx_0, q0=query)

    vis_ious: List[float] = []
    occ_total = 0
    occ_fp = 0
    model_time_s = 0.0
    n_timed_frames = 0
    tapir_relock_hits = 0
    global_msam_hits = 0

    for fi in range(init_idx + 1, T):
        rgb_np = load_sim_rgb(seg_dir, fi, side=512)
        rgb_t = torch.from_numpy(rgb_np).permute(2, 0, 1).unsqueeze(0).float().to(device) / 127.5 - 1.0
        ev_t = None
        if use_events:
            ev_np = load_events_frame(events_mmap, fi, out_size=128)
            ev_t = torch.from_numpy(ev_np).unsqueeze(0).to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        grids_t, hires_t, lowres_t = runner.extract_grids(rgb_t)
        p_plain, occ_plain, _, plain_ctx = runner.step_tapir(
            grids_t, q_hi_0, q_lo_0, plain_ctx, base_query_features=base_q_features
        )
        plain_xy[:, fi] = p_plain.squeeze(0).cpu().numpy()
        plain_vis[:, fi] = torch.sigmoid(occ_plain).squeeze(0).cpu().numpy() < 0.5

        if model is None or inst is None:
            ours_xy[:, fi] = plain_xy[:, fi]
            ours_vis[:, fi] = plain_vis[:, fi]
            tapir_xy[:, fi] = plain_xy[:, fi]
            tapir_vis[:, fi] = plain_vis[:, fi]
            held[fi] = bool(plain_vis[:, fi].any())
            cent_lost[fi] = not held[fi]
            if device.type == "cuda":
                torch.cuda.synchronize()
            model_time_s += time.perf_counter() - t0
            n_timed_frames += 1
            continue

        if inst.state == "TERMINATED":
            held[fi] = False
            cent_lost[fi] = True
            ours_xy[:, fi] = ours_xy[:, fi - 1]
            ours_vis[:, fi] = False
            tapir_xy[:, fi] = tapir_xy[:, fi - 1]
            tapir_vis[:, fi] = False
            pred_box[fi] = np.zeros(4, dtype=np.float32)
            cent_box[fi] = _kf_box(inst.kf)
            if device.type == "cuda":
                torch.cuda.synchronize()
            model_time_s += time.perf_counter() - t0
            n_timed_frames += 1
            gt_m = gt_masks_128[fi]
            if float(gt_m.sum()) > 0.5:
                vis_ious.append(0.0)
            else:
                occ_total += 1
            continue

        prev_state = inst.state
        inst.kf.predict()
        if tapir_relock and prev_state == "OCCLUDED":
            m_kf = torch.zeros((1, 1, 64, 64), dtype=torch.float32, device=device)
        else:
            m_kf = inst.kf.motion_prior_map(grid_hw=(64, 64), side=512.0, device=device)

        assert pos_prompt is not None and neg_prompt is not None
        mem_tokens, pad_mask = assemble_memory_tokens(
            model, [pos_prompt], [neg_prompt], [inst.bank], [inst.kf], fi, device
        )
        mask_logit, vis_logit = model.mini_sam(
            hires_t, lowres_t, mem_tokens, m_kf=m_kf, events=ev_t, mem_key_padding_mask=pad_mask
        )
        mask_prob = torch.sigmoid(mask_logit)
        vis_prob = torch.sigmoid(vis_logit)
        vis_score = float(vis_prob.item())

        tau_vis_eff = tau_vis
        if tapir_relock and prev_state == "OCCLUDED":
            if vis_score >= tau_vis:
                m_g_np = mask_prob.squeeze().cpu().numpy()
                gbox = box_from_mask(m_g_np, side=512, thr=0.35)
                if gbox[2] > gbox[0] and gbox[3] > gbox[1]:
                    inst.kf.start(
                        0.5 * (gbox[0] + gbox[2]),
                        0.5 * (gbox[1] + gbox[3]),
                        max(gbox[2] - gbox[0], 6.0),
                        max(gbox[3] - gbox[1], 6.0),
                    )
                global_msam_hits += 1
            else:
                fresh_ctx = init_causal_ctx(runner, Q, 1, num_levels, device)
                p_g, occ_g, _, _ = runner.step_tapir(
                    grids_t, q_hi_0, q_lo_0, fresh_ctx, soft_bias_32=None, search_clamp=None, base_query_features=base_q_features
                )
                p_g_np = p_g.squeeze(0).cpu().numpy()
                vis_g_np = torch.sigmoid(occ_g).squeeze(0).cpu().numpy() < 0.5
                cand = find_tapir_constellation_candidate(
                    p_g_np, vis_g_np, init_scale=init_scale, min_pts=min(relock_min_pts, Q), side=512.0
                )
                if cand is not None:
                    cx_c, cy_c, _ = cand
                    sigma_c = min(max(0.9 * init_scale, 14.0), 48.0)
                    m_kf_cand = _gaussian_prior_map(cx_c, cy_c, sigma_c, grid_hw=(64, 64), side=512.0, device=device)
                    ml_c, vl_c = model.mini_sam(
                        hires_t, lowres_t, mem_tokens, m_kf=m_kf_cand, events=ev_t, mem_key_padding_mask=pad_mask
                    )
                    mp_c = torch.sigmoid(ml_c)
                    vp_c = torch.sigmoid(vl_c)
                    vs_c = float(vp_c.item())
                    if vs_c >= relock_tau_vis:
                        cbox = box_from_mask(mp_c.squeeze().cpu().numpy(), side=512, thr=0.35)
                        if cbox[2] > cbox[0] and cbox[3] > cbox[1]:
                            mcx = 0.5 * (cbox[0] + cbox[2])
                            mcy = 0.5 * (cbox[1] + cbox[3])
                            mw = max(cbox[2] - cbox[0], 6.0)
                            mh = max(cbox[3] - cbox[1], 6.0)
                            if math.hypot(mcx - cx_c, mcy - cy_c) <= max(2.5 * init_scale, 40.0):
                                mask_prob = mp_c
                                vis_prob = vp_c
                                vis_score = vs_c
                                inst.kf.start(mcx, mcy, mw, mh)
                                tau_vis_eff = relock_tau_vis
                                tapir_relock_hits += 1

        new_state = inst.update_lifecycle(
            vis_score=vis_score,
            mask_prob=mask_prob,
            frame_idx=fi,
            tau_vis=tau_vis_eff,
            tau_low=tau_low,
            n_oov=(999999 if tapir_relock else n_oov),
            n_max_occ=(999999 if tapir_relock else n_max_occ),
        )
        if getattr(inst, "just_reacquired", False):
            inst.tapir_ctx = init_causal_ctx(runner, Q, 1, num_levels, device)
            inst.just_reacquired = False

        mask_np = purify_mask_128(
            mask_prob.squeeze().cpu().numpy(),
            side=512,
            thr=0.35,
            ref_xy=(float(inst.kf.x[0]), float(inst.kf.x[1])) if new_state == "ACTIVE" else None,
        )
        if new_state == "ACTIVE" and float((mask_np >= 0.35).sum()) > 0:
            mask_prob = torch.from_numpy(mask_np).unsqueeze(0).unsqueeze(0).to(device=device, dtype=mask_prob.dtype)
            pbox = box_from_mask(mask_np, side=512, thr=0.35, ref_xy=(float(inst.kf.x[0]), float(inst.kf.x[1])))
        else:
            pbox = np.zeros(4, dtype=np.float32)

        slots = inst.bank.get_slots()
        if len(slots) > 0:
            sq_hi = torch.stack([sl.q_hi.to(device) for sl in slots], dim=0)
            sq_lo = torch.stack([sl.q_lo.to(device) for sl in slots], dim=0)
            s_meta = build_slot_meta(slots, fi, mask_log_scale(mask_prob), device)
            q_hi_f, q_lo_f, _ = model.query_fusion(sq_hi, sq_lo, s_meta)
            q_hi_in = q_hi_f.unsqueeze(0)
            q_lo_in = q_lo_f.unsqueeze(0)
        else:
            q_hi_in = q_hi_0
            q_lo_in = q_lo_0

        eps_gate = 1e-4 if tight_gate else 0.02
        soft_bias_32 = (
            TAPNativeMiniSAM.mask_to_search_bias(mask_prob, model.query_fusion.get_lam(), eps=eps_gate)
            if new_state == "ACTIVE"
            else None
        )
        clamp_box = (
            TAPNativeMiniSAM.mask_to_clamp_box(
                mask_prob, tapir_init_res=tuple(getattr(runner.tapir, "initial_resolution", (256, 256)))
            )
            if (tight_gate and new_state == "ACTIVE")
            else None
        )
        step_grids = (
            model.film.modulate_grids(grids_t, mask_prob)
            if (model.film is not None and new_state == "ACTIVE")
            else grids_t
        )
        p_xy, occ_logit, exp_dist, inst.tapir_ctx = runner.step_tapir(
            step_grids,
            q_hi_in,
            q_lo_in,
            inst.tapir_ctx,
            soft_bias_32=soft_bias_32,
            search_clamp=clamp_box,
            base_query_features=base_q_features,
        )

        tapir_xy_np = p_xy.squeeze(0).cpu().numpy()
        tapir_vis_np = (torch.sigmoid(occ_logit).squeeze(0).cpu().numpy() < 0.5) & (new_state == "ACTIVE")

        if use_post_head:
            p_ref, vis_cal_logit = model.post_head(hires_t, mask_prob, p_xy, occ_logit, exp_dist, vis_prob)
            ours_xy_np = p_ref.squeeze(0).cpu().numpy()
            cal_p_np = torch.sigmoid(vis_cal_logit.float()).squeeze(0).cpu().numpy()
            ours_vis_np = (cal_p_np >= 0.5) & (new_state == "ACTIVE")
        else:
            ours_xy_np = tapir_xy_np
            ours_vis_np = tapir_vis_np

        if new_state == "ACTIVE" and pbox[2] > pbox[0] and pbox[3] > pbox[1]:
            m_64 = F.interpolate(mask_prob, size=(64, 64), mode="area")
            quad_t = model.mini_sam.extract_quadrant_tokens(lowres_t, m_64, raw=True).squeeze(0)
            pts_cur = torch.from_numpy(ours_xy_np).unsqueeze(0).to(device)
            inst.bank.push(
                frame_idx=fi,
                app_tokens=quad_t,
                q_hi=sample_grid_features(hires_t, pts_cur).squeeze(0),
                q_lo=sample_grid_features(lowres_t, pts_cur).squeeze(0),
                log_s=mask_log_scale(mask_prob),
                conf=vis_score,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        model_time_s += time.perf_counter() - t0
        n_timed_frames += 1

        tapir_xy[:, fi] = tapir_xy_np
        tapir_vis[:, fi] = tapir_vis_np
        ours_xy[:, fi] = ours_xy_np
        ours_vis[:, fi] = ours_vis_np
        pred_box[fi] = pbox
        held[fi] = new_state == "ACTIVE"
        cent_box[fi] = _kf_box(inst.kf)
        cent_lost[fi] = (new_state == "TERMINATED") or (vis_score < tau_low)

        gt_m = gt_masks_128[fi]
        if float(gt_m.sum()) > 0.5:
            vis_ious.append(_sim_mask_iou(mask_np if new_state == "ACTIVE" else np.zeros_like(mask_np), gt_m))
        else:
            occ_total += 1
            if new_state == "ACTIVE" and (vis_score >= tau_vis or float((mask_np >= 0.5).sum()) > 0.5):
                occ_fp += 1

    npz_payload = {
        "rows": rows,
        "names": np.asarray([str(x) for x in names], dtype=str),
        "query": query,
        "truth": truth,
        "hidden": hidden,
        "gt_box": gt_box,
        "visible_fraction": vis_frac,
        "plain_xy": plain_xy.transpose(1, 0, 2),
        "plain_vis": plain_vis.T,
        "ours_xy": ours_xy.transpose(1, 0, 2),
        "ours_vis": ours_vis.T,
        "tapir_xy": tapir_xy.transpose(1, 0, 2),
        "tapir_vis": tapir_vis.T,
        "box": pred_box,
        "held": held,
        "cent_box": cent_box,
        "cent_lost": cent_lost,
    }
    clip_metrics = {
        "clip": clip_name,
        "frames": T,
        "mean_mask_iou": float(np.mean(vis_ious)) if vis_ious else 0.0,
        "vis_frames": len(vis_ious),
        "occ_frames": occ_total,
        "occ_fp": occ_fp,
        "occ_fp_rate": float(occ_fp) / float(occ_total) if occ_total > 0 else 0.0,
        "model_time_s": model_time_s,
        "timed_frames": n_timed_frames,
        "tapir_relock_hits": tapir_relock_hits,
        "global_msam_hits": global_msam_hits,
    }
    return npz_payload, clip_metrics, gt_masks_128


def _format_6metrics(agg: Dict[str, Any]) -> str:
    return " ".join(
        f"{k}={agg[k] * 100.0:.1f}" if agg.get(k) is not None else f"{k}=n/a"
        for k in ("hit4", "on_body", "aj", "occ_acc", "centre_success", "relock")
    )


def run_single_benchmark(args: argparse.Namespace, model, runner: SharedTAPIRRunner, device: torch.device) -> None:
    test_dir = args.test_dir if args.test_dir is not None else get_default_data_path("sim_test_clips")
    events_dir = args.events_dir if args.events_dir is not None else get_default_data_path("sim_events")
    prod_dir = args.prod_dir if args.prod_dir is not None else get_default_data_path("sim_single")

    if not test_dir or not os.path.isdir(test_dir):
        raise FileNotFoundError(f"Single-UAV test directory not found: {test_dir!r}")
    clips = sorted(e for e in os.listdir(test_dir) if os.path.isdir(os.path.join(test_dir, e)))
    if args.max_clips > 0:
        clips = clips[: args.max_clips]

    if args.protocol == "single_relock":
        out_root = os.path.join(args.out_dir, f"sim_single_{args.tag}__single_relock")
        preds = os.path.join(out_root, "preds")
        os.makedirs(preds, exist_ok=True)

        clip_stats: List[Dict[str, Any]] = []
        ours_scores: List[Dict[str, Any]] = []
        plain_scores: List[Dict[str, Any]] = []
        tot_t, tot_f = 0.0, 0
        for idx, cname in enumerate(clips, 1):
            seg = os.path.join(test_dir, cname)
            short = cname.split("__")[0]
            payload, cm, gt_masks_128 = evaluate_single_relock_clip(
                seg_dir=seg,
                clip_name=cname,
                model=model,
                runner=runner,
                device=device,
                events_dir=events_dir,
                use_post_head=(not args.no_post_head),
                tau_vis=args.tau_vis,
                tau_low=args.tau_low,
                n_oov=args.n_oov,
                n_max_occ=args.n_max_occ,
                tight_gate=args.tight_gate,
                tapir_relock=(not args.no_tapir_relock),
                relock_tau_vis=args.relock_tau_vis,
                relock_min_pts=args.relock_min_pts,
            )
            np.savez_compressed(os.path.join(preds, f"{short}.npz"), **payload)
            sc_ours = score_sim_single_npz(payload, gt_masks_128=gt_masks_128, prefix="ours")
            sc_plain = score_sim_single_npz(payload, gt_masks_128=gt_masks_128, prefix="plain")
            cm["metrics_ours"] = sc_ours
            cm["metrics_plain"] = sc_plain
            clip_stats.append(cm)
            ours_scores.append(sc_ours)
            plain_scores.append(sc_plain)
            tot_t += float(cm["model_time_s"])
            tot_f += int(cm["timed_frames"])
            h4_str = f"{sc_ours['hit4'] * 100.0:.1f}%" if sc_ours["hit4"] is not None else "n/a"
            ob_str = f"{sc_ours['on_body'] * 100.0:.1f}%" if sc_ours["on_body"] is not None else "n/a"
            print(
                f"[eval_sim single_relock] {idx:02d}/{len(clips)} {short} hit4={h4_str} on_body={ob_str} miou={cm['mean_mask_iou'] * 100.0:.1f}%",
                flush=True,
            )

        agg_ours = aggregate_sim_single_scores(ours_scores)
        agg_plain = aggregate_sim_single_scores(plain_scores)
        summary = {
            "tag": args.tag,
            "protocol": "single_relock",
            "tapir_relock": not args.no_tapir_relock,
            "num_clips": len(clip_stats),
            "fps": float(tot_f / max(tot_t, 1e-6)),
            "ours": agg_ours,
            "plain_tapir": agg_plain,
            "mean_mask_iou": float(np.mean([c["mean_mask_iou"] for c in clip_stats])) if clip_stats else 0.0,
            "mean_occ_fp_rate": float(np.mean([c["occ_fp_rate"] for c in clip_stats])) if clip_stats else 0.0,
            "clips": clip_stats,
        }
        with open(os.path.join(out_root, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(f"[eval_sim single_relock] ours:  {_format_6metrics(agg_ours)}", flush=True)
        print(f"[eval_sim single_relock] plain: {_format_6metrics(agg_plain)}", flush=True)

        if args.scorer_py and os.path.isfile(args.scorer_py) and prod_dir:
            score_json = os.path.join(out_root, "score.json")
            subprocess.run([sys.executable, "-u", args.scorer_py, preds, prod_dir, score_json], check=True)
        return

    # Protocol 2: Click-only multi-instance tracker (`multi_tracker`) across `--settings`
    with AccelerationSession(model, runner, device, mode=args.accel) as accel_backend:
        for setting in args.settings:
            out_root = os.path.join(args.out_dir, f"sim_single_{args.tag}__{setting}")
            preds = os.path.join(out_root, "preds")
            os.makedirs(preds, exist_ok=True)
            cfg = (
                None
                if setting == "bare_tapir"
                else TrackerConfig.from_preset(
                    setting,
                    state_gated_relock=args.state_gated_relock,
                    adaptive_zoom_gate=args.adaptive_zoom_gate,
                    adaptive_neg_radius=args.adaptive_neg_radius,
                    tau_vis=args.tau_vis,
                    tau_low=args.tau_low,
                    n_oov=args.n_oov,
                    n_max_occ=args.n_max_occ,
                )
            )

            clip_stats = []
            ours_scores = []
            tot_t, tot_f = 0.0, 0
            for idx, cname in enumerate(clips, 1):
                seg = os.path.join(test_dir, cname)
                short = cname.split("__")[0]
                gt_records = load_sim_gt(seg)
                T = len(gt_records)
                if T == 0:
                    continue
                init_idx, query, truth, hidden, gt_box, vis_frac, names = _get_keypoint_queries(gt_records, seg)
                frame_paths = [find_sim_rgb_path(seg, fi) or "" for fi in range(T)]
                evp = resolve_sim_events_path(events_dir, seg) if (model is not None and model.use_events) else None
                inst_meta = {"A": {"init_frame": int(init_idx), "init_points": np.asarray(query, np.float32), "neg_points": None}}

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                plain_tr = run_bare_tapir_clip(frame_paths, T, inst_meta, runner, device)
                if setting == "bare_tapir":
                    tr = plain_tr
                else:
                    assert model is not None
                    tr = run_tracker_clip(
                        frame_paths, T, inst_meta, model, runner, device, config=cfg, events_path=evp, accel=accel_backend
                    )
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            tot_t += dt
            tot_f += max(1, T - init_idx - 1)

            Q = query.shape[0]
            ours_xy = np.zeros((T, Q, 2), np.float32)
            ours_vis = np.zeros((T, Q), bool)
            plain_xy = np.zeros((T, Q, 2), np.float32)
            plain_vis = np.zeros((T, Q), bool)
            box = np.zeros((T, 4), np.float32)
            held = np.zeros((T,), bool)
            ours_xy[init_idx] = plain_xy[init_idx] = query
            ours_vis[init_idx] = plain_vis[init_idx] = ~hidden[:, init_idx]
            box[init_idx] = gt_box[init_idx]
            held[init_idx] = True

            gt_masks_128 = [load_sim_mask(seg, fi, target_id=1, out_size=128) for fi in range(T)]
            vis_ious, occ_tot, occ_fp = [], 0, 0
            for fi in range(init_idx + 1, T):
                rp = plain_tr.get(fi, {}).get("A")
                if rp is not None:
                    plain_xy[fi] = np.asarray(rp["pts_512"], np.float32)
                    plain_vis[fi] = np.asarray(rp["pts_vis"], bool)
                else:
                    plain_xy[fi] = plain_xy[fi - 1]

                r = tr.get(fi, {}).get("A")
                if r is None:
                    ours_xy[fi] = ours_xy[fi - 1]
                else:
                    ours_xy[fi] = np.asarray(r["pts_512"], np.float32)
                    ours_vis[fi] = np.asarray(r["pts_vis"], bool) & bool(r["is_active"])
                    box[fi] = np.asarray(r["box_512"], np.float32)
                    held[fi] = bool(r["is_active"])

                gm = gt_masks_128[fi]
                if float(gm.sum()) > 0.5:
                    pm = r.get("mask_128") if (r is not None and r.get("is_active")) else None
                    if pm is not None:
                        p_b, g_b = pm >= 0.35, gm >= 0.25
                        inter = float(np.logical_and(p_b, g_b).sum())
                        union = float(np.logical_or(p_b, g_b).sum())
                        vis_ious.append(inter / union if union > 0 else 0.0)
                else:
                    occ_tot += 1
                    if held[fi]:
                        occ_fp += 1

            payload = {
                "rows": np.arange(T, dtype=np.int64),
                "names": np.asarray(names, dtype=str),
                "query": query,
                "truth": truth,
                "hidden": hidden,
                "gt_box": gt_box,
                "visible_fraction": vis_frac,
                "plain_xy": plain_xy,
                "plain_vis": plain_vis,
                "ours_xy": ours_xy,
                "ours_vis": ours_vis,
                "tapir_xy": ours_xy,
                "tapir_vis": ours_vis,
                "box": box,
                "held": held,
                "cent_box": box,
                "cent_lost": ~held,
            }
            np.savez_compressed(os.path.join(preds, f"{short}.npz"), **payload)
            sc_ours = score_sim_single_npz(payload, gt_masks_128=gt_masks_128, prefix="ours")
            ours_scores.append(sc_ours)
            clip_stats.append(
                {
                    "clip": cname,
                    "mean_mask_iou": float(np.mean(vis_ious)) if vis_ious else None,
                    "occ_fp_rate": (occ_fp / float(occ_tot)) if occ_tot > 0 else None,
                    "metrics_ours": sc_ours,
                }
            )
            print(f"[eval_sim multi_tracker {setting}] {idx:02d}/{len(clips)} {short} held={held.mean():.2f}", flush=True)

            agg_ours = aggregate_sim_single_scores(ours_scores)
            summary = {
                "tag": args.tag,
                "protocol": "multi_tracker",
                "setting": setting,
                "accel": args.accel,
                "num_clips": len(clip_stats),
                "fps": float(tot_f / max(tot_t, 1e-6)),
                "ours": agg_ours,
                "mean_mask_iou": (
                    float(np.mean([c["mean_mask_iou"] for c in clip_stats if c["mean_mask_iou"] is not None]))
                    if any(c["mean_mask_iou"] is not None for c in clip_stats)
                    else None
                ),
                "mean_occ_fp_rate": (
                    float(np.mean([c["occ_fp_rate"] for c in clip_stats if c["occ_fp_rate"] is not None]))
                    if any(c["occ_fp_rate"] is not None for c in clip_stats)
                    else 0.0
                ),
                "clips": clip_stats,
            }
            with open(os.path.join(out_root, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"[eval_sim multi_tracker {setting}] {_format_6metrics(agg_ours)}", flush=True)

            if args.scorer_py and os.path.isfile(args.scorer_py) and prod_dir:
                score_json = os.path.join(out_root, "score.json")
                subprocess.run([sys.executable, "-u", args.scorer_py, preds, prod_dir, score_json], check=True)


def _dual_items(dual_root: Optional[str], events_dir: Optional[str]) -> List[Dict[str, Any]]:
    eff_dual = dual_root if dual_root is not None else get_default_data_path("sim_dual")
    eff_ev = events_dir if events_dir is not None else get_default_data_path("sim_dual_events")
    items = []
    for seg in discover_sim_dual_clips(dual_root=eff_dual, split="test"):
        pref = seg_prefix_name(seg)
        evp = resolve_sim_events_path(eff_ev, seg)
        gt = load_sim_gt(seg)
        T = len(gt)
        tids = sorted({int(t.get("target_id", 1)) for rec in gt for t in rec.get("targets", [])})
        inst_meta: Dict[str, Dict[str, Any]] = {}
        for idx_t, tid in enumerate(tids[:4]):
            iid = "ABCD"[idx_t]
            for fi, rec in enumerate(gt):
                hit = None
                for t in rec.get("targets", []):
                    if int(t.get("target_id", 1)) != tid:
                        continue
                    if (
                        bool(t.get("in_fov", True))
                        and float(t.get("visible_fraction", 0.0)) > 0.15
                        and float(t.get("truncation_ratio", 0.0)) < 0.50
                        and float(t.get("area_px_visible", 999.0)) >= 24.0
                    ):
                        gm = load_sim_mask(seg, fi, target_id=tid, out_size=128)
                        if float(gm.sum()) <= 1.5:
                            continue
                        pts = None
                        kp, kv = t.get("keypoints_px"), t.get("keypoints_visible")
                        if kp is not None and len(kp) >= 10 and kv is not None and len(kv) >= 10:
                            v8 = np.asarray(kp, np.float32)[list(OFFICIAL_KEYPOINT_INDICES)][
                                np.asarray(kv, bool)[list(OFFICIAL_KEYPOINT_INDICES)]
                            ]
                            if len(v8) >= 3:
                                pts = v8[:4]
                        if pts is None:
                            pts, _ = synth_kps_from_mask_or_box(gm, box_from_mask(gm, side=512, thr=0.25), num_kps=4, side=512)
                        hit = (fi, pts)
                        break
                if hit:
                    inst_meta[iid] = {
                        "init_frame": int(hit[0]),
                        "init_points": np.asarray(hit[1], np.float32).reshape(-1, 2),
                        "neg_points": None,
                        "sim_tid": tid,
                    }
                    break
        items.append(
            {
                "pref": pref,
                "seg": seg,
                "evp": evp,
                "T": T,
                "gt": gt,
                "inst_meta": inst_meta,
                "frame_paths": [find_sim_rgb_path(seg, fi) or "" for fi in range(T)],
            }
        )
    return items


def _valsky_items(sim_dir: Optional[str], events_dir: Optional[str], split_json: Optional[str]) -> List[Dict[str, Any]]:
    eff_sim = sim_dir if sim_dir is not None else get_default_data_path("sim_extra")
    eff_ev = events_dir if events_dir is not None else get_default_data_path("sim_extra_events")
    eff_sp = split_json if split_json is not None else get_default_data_path("sim_extra_split_json")
    with open(eff_sp, "r", encoding="utf-8") as f:
        val_prefs = [str(x) for x in json.load(f).get("val_sim_sky", [])]
    by_pref = {seg_prefix_name(s): s for s in all_valid_sim_segs(eff_sim)}
    items = []
    for pref in val_prefs:
        seg = by_pref[pref]
        evp = resolve_sim_events_path(eff_ev, seg)
        gt = load_sim_gt(seg)
        T = len(gt)
        tids = sorted({int(t.get("target_id", 1)) for rec in gt for t in rec.get("targets", [])})
        inst_meta: Dict[str, Dict[str, Any]] = {}
        for idx_t, tid in enumerate(tids[:4]):
            iid = "ABCD"[idx_t]
            for fi, rec in enumerate(gt):
                hit = None
                for t in rec.get("targets", []):
                    if int(t.get("target_id", 1)) != tid:
                        continue
                    if (
                        bool(t.get("in_fov", True))
                        and float(t.get("visible_fraction", 0.0)) > 0.15
                        and float(t.get("truncation_ratio", 0.0)) < 0.50
                        and float(t.get("area_px_visible", 999.0)) >= 24.0
                    ):
                        gm = load_sim_mask(seg, fi, target_id=tid, out_size=128)
                        if float(gm.sum()) <= 1.5:
                            continue
                        pts = None
                        kp, kv = t.get("keypoints_px"), t.get("keypoints_visible")
                        if kp is not None and len(kp) >= 10 and kv is not None and len(kv) >= 10:
                            v8 = np.asarray(kp, np.float32)[list(OFFICIAL_KEYPOINT_INDICES)][
                                np.asarray(kv, bool)[list(OFFICIAL_KEYPOINT_INDICES)]
                            ]
                            if len(v8) >= 3:
                                pts = v8[:4]
                        if pts is None:
                            pts, _ = synth_kps_from_mask_or_box(gm, box_from_mask(gm, side=512, thr=0.25), num_kps=4, side=512)
                        hit = (fi, pts)
                        break
                if hit:
                    inst_meta[iid] = {
                        "init_frame": int(hit[0]),
                        "init_points": np.asarray(hit[1], np.float32).reshape(-1, 2),
                        "neg_points": None,
                        "sim_tid": tid,
                    }
                    break
        items.append(
            {
                "pref": pref,
                "seg": seg,
                "evp": evp,
                "T": T,
                "gt": gt,
                "inst_meta": inst_meta,
                "frame_paths": [find_sim_rgb_path(seg, fi) or "" for fi in range(T)],
            }
        )
    return items


def _depth_ordered_gt(item: Dict[str, Any], fi: int) -> Dict[str, Dict[str, Any]]:
    seg, meta = item["seg"], item["inst_meta"]
    ents = {int(t.get("target_id", 1)): t for t in item["gt"][fi].get("targets", [])}

    def z(tid: int) -> float:
        e = ents.get(tid)
        if e is None:
            return 1e6
        ps = e.get("position_sensor")
        return float(ps[2]) if isinstance(ps, (list, tuple)) and len(ps) >= 3 else float(e.get("range_m", 1e6))

    masks = {iid: load_sim_mask(seg, fi, target_id=int(m["sim_tid"]), out_size=128) for iid, m in meta.items()}
    order = sorted(meta, key=lambda iid: z(int(meta[iid]["sim_tid"])))
    cover = np.zeros((128, 128), np.float32)
    out = {}
    for iid in order:
        m = np.clip(masks[iid] * (1.0 - np.clip(cover, 0, 1)), 0, 1)
        cover = np.maximum(cover, masks[iid])
        out[iid] = {
            "gt_mask_128": m,
            "gt_box_512": box_from_mask(m, side=512, thr=0.25) if float(m.sum()) > 1.0 else np.zeros((4,), np.float32),
        }
    return out


def run_strict_sim_benchmark(
    benchmark_name: str,
    items: List[Dict[str, Any]],
    args: argparse.Namespace,
    model,
    runner: SharedTAPIRRunner,
    device: torch.device,
) -> None:
    out_json = os.path.join(args.out_dir, f"{benchmark_name}_{args.tag}.json")
    doc: Dict[str, Any] = {"tag": args.tag, "accel": args.accel, "clips_used": [it["pref"] for it in items]}
    with AccelerationSession(model, runner, device, mode=args.accel) as accel_backend:
        for setting in args.settings:
            recs = []
            t0, nf = time.time(), 0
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
            for it in items:
                meta = it["inst_meta"]
                if not meta:
                    continue
                if setting == "bare_tapir":
                    tr = run_bare_tapir_clip(it["frame_paths"], it["T"], meta, runner, device)
                else:
                    tr = run_tracker_clip(
                        it["frame_paths"], it["T"], meta, model, runner, device,
                        config=cfg, events_path=it["evp"], accel=accel_backend,
                    )
                label = f"dualclutter_{it['pref']}" if len(meta) >= 2 else f"single_{it['pref']}"
                acc = StrictClipAccumulator(win=label, total_frames=it["T"], inst_meta=meta)
                s0 = min(m["init_frame"] for m in meta.values())
                for fi in range(s0 + 1, it["T"]):
                    gtd = _depth_ordered_gt(it, fi)
                    pd = {}
                    for iid, m in meta.items():
                        if fi <= m["init_frame"]:
                            continue
                        r = tr.get(fi, {}).get(iid)
                        pd[iid] = (
                            {
                                "is_active": False,
                                "pred_mask_128": np.zeros((128, 128), np.float32) if setting != "bare_tapir" else None,
                                "pred_box_512": np.zeros((4,), np.float32),
                                "pred_pts_512": np.zeros_like(m["init_points"]),
                                "pred_pts_vis": np.zeros((len(m["init_points"]),), bool),
                            }
                            if r is None
                            else {
                                "is_active": bool(r.get("is_active", False)),
                                "pred_mask_128": r.get("mask_128"),
                                "pred_box_512": r.get("box_512"),
                                "pred_pts_512": r.get("pts_512"),
                                "pred_pts_vis": r.get("pts_vis"),
                            }
                        )
                    acc.step_clip_frame(fi, gtd, pd)
                res = acc.summarize()
                res["orig_pref"] = it["pref"]
                recs.append(res)
                nf += it["T"] - s0
                print(f"[eval_sim {benchmark_name} {setting}] {it['pref']} strict={res['clip_macro']['strict_idf1_50'] * 100:5.1f}%", flush=True)
            doc[setting] = aggregate_strict_report(benchmark_name, recs)
            doc[setting + "_clips"] = recs
            m = doc[setting]["overall"]["metrics"]["strict_idf1_50"]["mean"]
            print(f"[eval_sim {benchmark_name} {setting}] overall strict={m * 100:.1f}% ({nf / max(time.time() - t0, 1e-6):.1f} f/s)", flush=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Simulation evaluation CLI for TAP-Native Mini-SAM")
    p.add_argument("--benchmark", type=str, required=True, choices=["single", "dual", "valsky"])
    p.add_argument(
        "--protocol",
        type=str,
        default="single_relock",
        choices=["single_relock", "multi_tracker"],
        help="Single-UAV protocol: 'single_relock' (Table 1 default) or 'multi_tracker' (click-only multi-instance tracker)",
    )
    p.add_argument("--ckpt", type=str, default=None)
    p.add_argument("--tag", type=str, default="model")
    p.add_argument("--settings", nargs="+", default=["full"], choices=list(VALID_SETTINGS))
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--tapir-ckpt", type=str, default=None)
    p.add_argument("--max-clips", type=int, default=0)
    # Dataset paths (resolved lazily from TAP_MINI_SAM_* env vars when None)
    p.add_argument("--test-dir", type=str, default=None)
    p.add_argument("--prod-dir", type=str, default=None)
    p.add_argument("--events-dir", type=str, default=None)
    p.add_argument("--dual-root", type=str, default=None)
    p.add_argument("--dual-events-dir", type=str, default=None)
    p.add_argument("--extra-sim-dir", type=str, default=None)
    p.add_argument("--extra-events-dir", type=str, default=None)
    p.add_argument("--extra-split-json", type=str, default=None)
    p.add_argument("--scorer-py", type=str, default=None, help="Optional external scorer script for 35-clip single benchmark")
    # Single-relock protocol options
    p.add_argument("--no-tapir-relock", action="store_true", default=False)
    p.add_argument("--no-post-head", action="store_true", default=False)
    p.add_argument("--tight-gate", action="store_true", default=False)
    p.add_argument("--tau-vis", type=float, default=0.40)
    p.add_argument("--tau-low", type=float, default=0.20)
    p.add_argument("--relock-tau-vis", type=float, default=0.35)
    p.add_argument("--relock-min-pts", type=int, default=3)
    p.add_argument("--n-oov", type=int, default=999999)
    p.add_argument("--n-max-occ", type=int, default=999999)
    # Opt-in multi-instance tracker extensions (default False)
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
    if args.benchmark == "single" and args.protocol == "single_relock":
        need_ckpt = args.ckpt is not None
    else:
        need_ckpt = any(s != "bare_tapir" for s in args.settings)
        if need_ckpt and not args.ckpt:
            raise ValueError("--ckpt is required unless evaluating only bare_tapir")

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(args.ckpt, device) if (need_ckpt and args.ckpt) else None
    runner = SharedTAPIRRunner(load_frozen_tapir(device, tapir_ckpt=args.tapir_ckpt), img_size=(512, 512))

    if args.benchmark == "single":
        run_single_benchmark(args, model, runner, device)
    elif args.benchmark == "dual":
        items = _dual_items(args.dual_root, args.dual_events_dir)
        if args.max_clips > 0:
            items = items[: args.max_clips]
        run_strict_sim_benchmark("sim_dual", items, args, model, runner, device)
    else:
        items = _valsky_items(args.extra_sim_dir, args.extra_events_dir, args.extra_split_json)
        if args.max_clips > 0:
            items = items[: args.max_clips]
        run_strict_sim_benchmark("val_sim_sky", items, args, model, runner, device)


if __name__ == "__main__":
    main()

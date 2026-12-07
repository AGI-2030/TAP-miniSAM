"""Single-track 3-phase curriculum trainer for TAP-Native Mini-SAM.

Curriculum stages (``--phase``):
- ``1a``: Train ``MiniSAMHead`` (+ ``DualScaleEventStem`` + ``HiResBoundaryRefiner``) on
  simulated single-UAV clips with 100% frozen ``BootsTAPIR``.
- ``1b``: Load ``phase1a`` checkpoint; unlock ``MoEQueryFusion``, ``PointPostHead``, and
  ``MaskFeatureFiLM`` end-to-end with point supervision.
- ``2``: Load ``phase1b`` checkpoint; joint training across simulated single, simulated dual,
  and real-world clips with ``e_other`` repulsion, ``competitive_mask_loss``, scheduled
  sampling, click-only init parity, and optional ``--point-first-kf`` rollout alignment.

Model ablation flags:
- ``--no-events``: disables ``DualScaleEventStem`` (RGB-only fair baseline).
- ``--no-edge-refiner``: disables ``HiResBoundaryRefiner`` and boundary auxiliary losses.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tap_mini_sam.data import (
    CausalWindowDataset,
    box_from_mask,
    discover_real_windows,
    discover_sim_dual_clips,
    get_default_data_path,
    seed_dataloader_worker,
    seg_prefix_name,
    seg_short_name,
)
from tap_mini_sam.model import (
    KalmanTracker2D,
    MultiScaleMemoryBank,
    SharedTAPIRRunner,
    TAPNativeMiniSAM,
    competitive_mask_softmax,
    instances_in_crossing_zone,
)
from tap_mini_sam.utils import (
    assemble_memory_tokens,
    box_center_wh,
    build_slot_meta,
    fp32_ctx,
    init_base_q_features,
    init_causal_ctx,
    load_frozen_tapir,
    mask_log_scale,
    sample_grid_features,
)


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------


def focal_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    pt = targets * prob + (1.0 - targets) * (1.0 - prob)
    alpha_t = targets * alpha + (1.0 - targets) * (1.0 - alpha)
    return (alpha_t * ((1.0 - pt).clamp(min=1e-6) ** gamma) * bce).mean()


def dice_loss_with_logits(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    dims = tuple(range(1, prob.ndim))
    inter = (prob * targets).sum(dim=dims)
    denom = prob.sum(dim=dims) + targets.sum(dim=dims)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def competitive_mask_loss(logits_list: List[torch.Tensor], targets_list: List[torch.Tensor]) -> torch.Tensor:
    """Competitive multi-instance cross-entropy + Dice loss with explicit zero-background channel."""
    bg = torch.zeros_like(logits_list[0].float())
    stacked = torch.cat([bg, *[lg.float() for lg in logits_list]], dim=1)
    log_probs = F.log_softmax(stacked, dim=1)
    probs = log_probs.exp()

    bg_target = (1.0 - torch.stack(targets_list, dim=0).sum(dim=0)).clamp(min=0.0, max=1.0)
    ce = -(bg_target * log_probs[:, 0:1])
    dice_acc = torch.tensor(0.0, device=stacked.device, dtype=stacked.dtype)
    for i, tgt in enumerate(targets_list):
        ce = ce - tgt.float() * log_probs[:, i + 1 : i + 2]
        p = probs[:, i + 1 : i + 2]
        inter = (p * tgt.float()).sum()
        denom = p.sum() + tgt.float().sum()
        dice_acc = dice_acc + (1.0 - (2.0 * inter + 1.0) / (denom + 1.0))

    return ce.mean() + dice_acc / max(1, len(logits_list))


def oov_suppression_loss(mask_logit: torch.Tensor, vis_target_1d: torch.Tensor, margin: float = 1.5, topk: int = 16) -> torch.Tensor:
    """Suppress peak & top-k logits when target is occluded or out of view."""
    oov_mask = vis_target_1d.reshape(-1) < 0.5
    if not bool(oov_mask.any().item()):
        return torch.tensor(0.0, device=mask_logit.device, dtype=torch.float32)
    flat = mask_logit.float()[oov_mask].flatten(1)
    k = min(int(topk), flat.shape[1])
    tk = flat.topk(k=k, dim=1).values
    return 0.5 * F.softplus(tk[:, 0] + margin).mean() + 0.5 * F.softplus(tk + margin).mean()


def boundary_contour_loss(
    mask_logit: torch.Tensor,
    tgt_mask: torch.Tensor,
    coarse_logit: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """High-resolution 128x128 silhouette contour BCE + coarse auxiliary supervision."""
    tgt = tgt_mask.float()
    lg = mask_logit.float()
    dil = F.max_pool2d(tgt, kernel_size=5, stride=1, padding=2)
    ero = -F.max_pool2d(-tgt, kernel_size=5, stride=1, padding=2)
    band = (dil - ero).clamp(0.0, 1.0)
    weight = 1.0 + 6.0 * band
    bce_map = F.binary_cross_entropy_with_logits(lg, tgt, reduction="none")
    l_bnd = (bce_map * weight).sum() / weight.sum().clamp(min=1.0)
    if coarse_logit is not None:
        cl = coarse_logit.float()
        l_bnd = l_bnd + 0.35 * (focal_loss_with_logits(cl, tgt) + dice_loss_with_logits(cl, tgt))
    return l_bnd


def point_interior_consistency_loss(
    mask_logit: torch.Tensor,
    tgt_mask: torch.Tensor,
    pos_pts_512: Optional[torch.Tensor] = None,
    pos_vis: Optional[torch.Tensor] = None,
    neg_pts_512: Optional[torch.Tensor] = None,
    side: float = 512.0,
) -> torch.Tensor:
    """Point-interior pull + exterior boundary halo push for sharp drone silhouettes."""
    lg = mask_logit.float()
    tgt = tgt_mask.float()
    loss_acc = torch.tensor(0.0, device=lg.device, dtype=torch.float32)

    if pos_pts_512 is not None and pos_pts_512.shape[1] > 0:
        sampled_pos = sample_grid_features(lg, pos_pts_512, side=side).squeeze(-1)
        v = (pos_vis.float() > 0.5).float() if pos_vis is not None else torch.ones_like(sampled_pos)
        if float(v.sum().item()) > 0.5:
            loss_acc = loss_acc + (F.softplus(-sampled_pos + 1.0) * v).sum() / v.sum().clamp(min=1.0)

    if neg_pts_512 is not None and neg_pts_512.shape[1] > 0:
        sampled_neg = sample_grid_features(lg, neg_pts_512, side=side).squeeze(-1)
        loss_acc = loss_acc + 0.5 * F.softplus(sampled_neg + 1.5).mean()

    dil_outer = F.max_pool2d(tgt, kernel_size=9, stride=1, padding=4)
    dil_inner = F.max_pool2d(tgt, kernel_size=3, stride=1, padding=1)
    ext_ring = ((dil_outer > 0.20) & (dil_inner < 0.05)).float()
    if float(ext_ring.sum().item()) > 1.0:
        loss_acc = loss_acc + 0.5 * (F.softplus(lg + 1.5) * ext_ring).sum() / ext_ring.sum().clamp(min=1.0)

    return loss_acc


# ---------------------------------------------------------------------------
# Feature Extraction & Rollout Helpers
# ---------------------------------------------------------------------------


def _extract_all_window_grids(
    runner: SharedTAPIRRunner,
    rgb_bt: torch.Tensor,
    need_grids: bool = False,
    chunk_size: int = 128,
) -> Tuple[Optional[List[Any]], torch.Tensor, torch.Tensor]:
    B, T, C, H, W = rgb_bt.shape
    flat = rgb_bt.reshape(B * T, C, H, W) * 2.0 - 1.0
    hi_chunks: List[torch.Tensor] = []
    lo_chunks: List[torch.Tensor] = []
    raw_grids: List[Any] = []
    with torch.no_grad(), fp32_ctx(rgb_bt.device):
        for s in range(0, B * T, chunk_size):
            g_c, hi_c, lo_c = runner.extract_grids(flat[s : s + chunk_size])
            hi_chunks.append(hi_c)
            lo_chunks.append(lo_c)
            if need_grids:
                raw_grids.append(g_c)
    hires_all = torch.cat(hi_chunks, dim=0).view(B, T, 128, 128, 128)
    lowres_all = torch.cat(lo_chunks, dim=0).view(B, T, 256, 64, 64)
    if not need_grids:
        return None, hires_all, lowres_all

    g0 = raw_grids[0]
    n_lo, n_hi = len(g0.lowres), len(g0.hires)
    lo_cat = [torch.cat([g.lowres[l] for g in raw_grids], dim=0).view(B, T, *g0.lowres[l].shape[1:]) for l in range(n_lo)]
    hi_cat = [torch.cat([g.hires[l] for g in raw_grids], dim=0).view(B, T, *g0.hires[l].shape[1:]) for l in range(n_hi)]
    g_cls = type(g0)
    grids_per_t = [
        g_cls(
            lowres=[lo_cat[l][:, t].contiguous() for l in range(n_lo)],
            hires=[hi_cat[l][:, t].contiguous() for l in range(n_hi)],
            resolutions=g0.resolutions,
        )
        for t in range(T)
    ]
    return grids_per_t, hires_all, lowres_all


def _box_from_points_torch(pts_512: torch.Tensor, pad: float = 14.0) -> torch.Tensor:
    x0 = max(0.0, min(511.0, float(pts_512[:, 0].min().item() - pad)))
    y0 = max(0.0, min(511.0, float(pts_512[:, 1].min().item() - pad)))
    x1 = max(x0 + 6.0, min(512.0, float(pts_512[:, 0].max().item() + pad)))
    y1 = max(y0 + 6.0, min(512.0, float(pts_512[:, 1].max().item() + pad)))
    return torch.tensor([x0, y0, x1, y1], dtype=torch.float32, device=pts_512.device)


def _disk_mask_from_points_torch(pts_512: torch.Tensor, radius_128: int = 2) -> torch.Tensor:
    m = np.zeros((128, 128), dtype=np.float32)
    for pxy in pts_512.detach().cpu().numpy():
        cx128 = int(np.clip(round(float(pxy[0]) * 128.0 / 512.0), 0, 127))
        cy128 = int(np.clip(round(float(pxy[1]) * 128.0 / 512.0), 0, 127))
        cv2.circle(m, (cx128, cy128), radius_128, 1.0, -1)
    return torch.from_numpy(m).unsqueeze(0).unsqueeze(0).to(pts_512.device)


def _fuse_batch_queries(
    model: TAPNativeMiniSAM,
    banks: List[MultiScaleMemoryBank],
    cur_fis: List[int],
    ref_masks: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    qh_list, ql_list = [], []
    for b, bank in enumerate(banks):
        slots = bank.get_slots()
        sq_hi = torch.stack([sl.q_hi.to(device) for sl in slots], dim=0)
        sq_lo = torch.stack([sl.q_lo.to(device) for sl in slots], dim=0)
        s_meta = build_slot_meta(slots, cur_fis[b], mask_log_scale(ref_masks[b].detach()), device)
        qh_f, ql_f, _ = model.query_fusion(sq_hi, sq_lo, s_meta)
        qh_list.append(qh_f)
        ql_list.append(ql_f)
    return torch.stack(qh_list, dim=0), torch.stack(ql_list, dim=0)


# ---------------------------------------------------------------------------
# Phase 1A, Phase 1B, Phase 2 Training Steps
# ---------------------------------------------------------------------------


def train_step_phase1a(
    model: TAPNativeMiniSAM,
    runner: SharedTAPIRRunner,
    batch: Dict[str, Any],
    device: torch.device,
    use_events: bool,
    k_short: int,
    k_mid: int,
    amp_dtype: Optional[torch.dtype],
    **_unused: Any,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    rgb = batch["rgb"].to(device, non_blocking=True)
    events = batch["events"].to(device, non_blocking=True)
    mask_gt = batch["mask_gt"].to(device, non_blocking=True)
    vis_gt = batch["vis_gt"].to(device, non_blocking=True)
    box_gt = batch["box_gt"].to(device, non_blocking=True)
    kps_gt = batch["kps_gt"].to(device, non_blocking=True)
    neg_pts = batch["neg_pts"].to(device, non_blocking=True)
    is_hard_neg = batch["is_hard_neg"].to(device)
    strides = batch["stride"].tolist()

    B, T = rgb.shape[:2]
    _, hires_all, lowres_all = _extract_all_window_grids(runner, rgb, need_grids=False, chunk_size=48)
    hires_0, lowres_0 = hires_all[:, 0], lowres_all[:, 0]

    q_hi_pos_0 = sample_grid_features(hires_0, kps_gt[:, 0])
    q_lo_pos_0 = sample_grid_features(lowres_0, kps_gt[:, 0])
    q_hi_neg_0 = sample_grid_features(hires_0, neg_pts)
    q_lo_neg_0 = sample_grid_features(lowres_0, neg_pts)

    ctx_mgr = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None and device.type == "cuda" else contextlib.nullcontext()
    with ctx_mgr:
        pos_enc_0 = model.mini_sam.encode_prompt_tokens(q_lo_pos_0, q_hi_pos_0, is_pos=True, is_self=True)
        neg_enc_0 = model.mini_sam.encode_prompt_tokens(q_lo_neg_0, q_hi_neg_0, is_pos=False, is_self=True)
        quad_0 = model.mini_sam.extract_quadrant_tokens(lowres_0, F.interpolate(mask_gt[:, 0], size=(64, 64), mode="area"), raw=True)

        pos_prompts, neg_prompts, banks, kfs = [], [], [], []
        for b in range(B):
            src_b = (b + 1) % B if (B > 1 and bool(is_hard_neg[b].item())) else b
            pos_prompts.append(pos_enc_0[src_b])
            neg_prompts.append(neg_enc_0[src_b])
            bank = MultiScaleMemoryBank(k_short=k_short, s_short=1, k_mid=k_mid, s_mid=8)
            bank.set_anchor(0, quad_0[src_b].detach(), q_hi_pos_0[src_b].detach(), q_lo_pos_0[src_b].detach(), mask_log_scale(mask_gt[src_b, 0]), 1.0)
            banks.append(bank)
            kf = KalmanTracker2D()
            kf.start(*box_center_wh(box_gt[src_b, 0]))
            kfs.append(kf)

        eff_mask_gt, eff_vis_gt = mask_gt.clone(), vis_gt.clone()
        eff_kps_vis = (
            batch["kps_vis"].to(device, non_blocking=True).clone()
            if "kps_vis" in batch
            else torch.ones((B, T, kps_gt.shape[2]), dtype=torch.float32, device=device)
        )
        if B > 1:
            for b in range(B):
                if bool(is_hard_neg[b].item()):
                    eff_mask_gt[b, 1:] = 0.0
                    eff_vis_gt[b, 1:] = 0.0
                    eff_kps_vis[b, 1:] = 0.0

        total_focal = total_dice = total_vis = total_oov = total_edge = torch.tensor(0.0, device=device)
        for t in range(1, T):
            hires_t, lowres_t = hires_all[:, t], lowres_all[:, t]
            m_kf_list = []
            for b in range(B):
                kfs[b].predict()
                if random.random() < 0.15:
                    m_kf_list.append(torch.zeros((1, 1, 64, 64), device=device))
                else:
                    m_kf_list.append(kfs[b].motion_prior_map((64, 64), side=512.0, device=device))
            m_kf = torch.cat(m_kf_list, dim=0)
            mem_tokens, pad_mask = assemble_memory_tokens(model, pos_prompts, neg_prompts, banks, kfs, [t * int(strides[b]) for b in range(B)], device)
            ev_in = events[:, t] if use_events else None

            mask_logit, vis_logit = model.mini_sam(hires_t, lowres_t, mem_tokens, m_kf=m_kf, events=ev_in, mem_key_padding_mask=pad_mask)
            tgt_mask = eff_mask_gt[:, t]
            tgt_vis = eff_vis_gt[:, t].unsqueeze(-1)

            total_focal = total_focal + focal_loss_with_logits(mask_logit.float(), tgt_mask.float())
            total_dice = total_dice + dice_loss_with_logits(mask_logit.float(), tgt_mask.float())
            total_vis = total_vis + F.binary_cross_entropy_with_logits(vis_logit.float(), tgt_vis.float())
            total_oov = total_oov + oov_suppression_loss(mask_logit, eff_vis_gt[:, t])

            if model.mini_sam.edge_refiner is not None:
                l_edge = boundary_contour_loss(mask_logit, tgt_mask, coarse_logit=model.mini_sam.last_coarse_logit) + 0.5 * point_interior_consistency_loss(
                    mask_logit, tgt_mask, pos_pts_512=kps_gt[:, t], pos_vis=eff_kps_vis[:, t], neg_pts_512=neg_pts
                )
                total_edge = total_edge + l_edge

            with torch.no_grad():
                pred_prob = torch.sigmoid(mask_logit.float())
                quad_t = model.mini_sam.extract_quadrant_tokens(lowres_t, F.interpolate(pred_prob, size=(64, 64), mode="area"), raw=True)
                q_hi_t, q_lo_t = sample_grid_features(hires_t, kps_gt[:, t]), sample_grid_features(lowres_t, kps_gt[:, t])
                vis_prob = torch.sigmoid(vis_logit.float())
                for b in range(B):
                    if float(eff_vis_gt[b, t].item()) > 0.5:
                        cx, cy, w, _ = box_center_wh(box_gt[b, t])
                        kfs[b].update(cx + random.gauss(0.0, 4.0), cy + random.gauss(0.0, 4.0), max(8.0, w + random.gauss(0.0, 3.0)), conf=0.85)
                        banks[b].push(t * int(strides[b]), quad_t[b].detach(), q_hi_t[b].detach(), q_lo_t[b].detach(), mask_log_scale(pred_prob[b]), float(vis_prob[b].item()))

        denom = float(max(1, T - 1))
        total_focal, total_dice, total_vis, total_oov, total_edge = total_focal / denom, total_dice / denom, total_vis / denom, total_oov / denom, total_edge / denom
        loss = total_focal + total_dice + 2.0 * total_vis + 0.75 * total_oov + 0.5 * total_edge

    metrics = {"loss": float(loss.item()), "focal": float(total_focal.item()), "dice": float(total_dice.item()), "vis": float(total_vis.item()), "oov": float(total_oov.item())}
    if model.mini_sam.edge_refiner is not None:
        metrics["edge"] = float(total_edge.item())
    return loss, metrics


def train_step_phase1b(
    model: TAPNativeMiniSAM,
    runner: SharedTAPIRRunner,
    batch: Dict[str, Any],
    device: torch.device,
    use_events: bool,
    k_short: int,
    k_mid: int,
    amp_dtype: Optional[torch.dtype],
    mkf_drop_prob: float = 0.20,
    **_unused: Any,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    rgb = batch["rgb"].to(device, non_blocking=True)
    events = batch["events"].to(device, non_blocking=True)
    mask_gt = batch["mask_gt"].to(device, non_blocking=True)
    vis_gt = batch["vis_gt"].to(device, non_blocking=True)
    box_gt = batch["box_gt"].to(device, non_blocking=True)
    kps_gt = batch["kps_gt"].to(device, non_blocking=True)
    kps_vis = batch["kps_vis"].to(device, non_blocking=True)
    neg_pts = batch["neg_pts"].to(device, non_blocking=True)
    is_hard_neg = batch["is_hard_neg"].to(device)
    strides = batch["stride"].tolist()

    B, T = rgb.shape[:2]
    Q = kps_gt.shape[2]
    prompt_valid_mask = batch["prompt_valid_mask"].to(device) if "prompt_valid_mask" in batch else torch.ones((B, Q), dtype=torch.bool, device=device)
    src_indices = [(b + 1) % B if (B > 1 and bool(is_hard_neg[b].item())) else b for b in range(B)]
    src_idx_t = torch.tensor(src_indices, dtype=torch.long, device=device)

    grids_all, hires_all, lowres_all = _extract_all_window_grids(runner, rgb, need_grids=True, chunk_size=128)
    grids_0, hires_0, lowres_0 = grids_all[0], hires_all[:, 0], lowres_all[:, 0]
    with torch.no_grad(), fp32_ctx(device):
        base_q_features, num_levels = init_base_q_features(runner, rgb[:, 0] * 2.0 - 1.0, kps_gt[:, 0], grids_0)
        if base_q_features is not None and hasattr(base_q_features, "_replace"):
            base_q_features = base_q_features._replace(
                lowres=tuple(t[src_idx_t] for t in base_q_features.lowres),
                hires=tuple(t[src_idx_t] for t in base_q_features.hires),
            )
        causal_ctx = init_causal_ctx(runner, Q, B, num_levels, device)

    q_hi_pos_0, q_lo_pos_0 = sample_grid_features(hires_0, kps_gt[:, 0]), sample_grid_features(lowres_0, kps_gt[:, 0])
    q_hi_neg_0, q_lo_neg_0 = sample_grid_features(hires_0, neg_pts), sample_grid_features(lowres_0, neg_pts)
    eff_mask_gt, eff_vis_gt, eff_kps_vis = mask_gt.clone(), vis_gt.clone(), kps_vis.clone()
    if B > 1:
        for b in range(B):
            if src_indices[b] != b:
                eff_mask_gt[b, 1:] = 0.0
                eff_vis_gt[b, 1:] = 0.0
                eff_kps_vis[b, 1:] = 0.0

    ctx_mgr = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None and device.type == "cuda" else contextlib.nullcontext()
    with ctx_mgr:
        pos_enc_0 = model.mini_sam.encode_prompt_tokens(q_lo_pos_0, q_hi_pos_0, is_pos=True, is_self=True)
        neg_enc_0 = model.mini_sam.encode_prompt_tokens(q_lo_neg_0, q_hi_neg_0, is_pos=False, is_self=True)
        quad_0 = model.mini_sam.extract_quadrant_tokens(lowres_0, F.interpolate(mask_gt[:, 0], size=(64, 64), mode="area"), raw=True)

        pos_prompts = [
            pos_enc_0[src_indices[b]][prompt_valid_mask[src_indices[b]]]
            if bool(prompt_valid_mask[src_indices[b]].any().item())
            else pos_enc_0[src_indices[b], :1]
            for b in range(B)
        ]
        neg_prompts = [neg_enc_0[src_indices[b]] for b in range(B)]
        banks, kfs = [], []
        for b in range(B):
            sb = src_indices[b]
            bank = MultiScaleMemoryBank(k_short=k_short, s_short=1, k_mid=k_mid, s_mid=8)
            bank.set_anchor(0, quad_0[sb].detach(), q_hi_pos_0[sb].detach(), q_lo_pos_0[sb].detach(), mask_log_scale(mask_gt[sb, 0]), 1.0)
            banks.append(bank)
            kf = KalmanTracker2D()
            kf.start(*box_center_wh(box_gt[sb, 0]))
            kfs.append(kf)

        total_pt = total_kp_vis = total_mask = torch.tensor(0.0, device=device)
        for t in range(1, T):
            grids_t, hires_t, lowres_t = grids_all[t], hires_all[:, t], lowres_all[:, t]
            m_kf_list = []
            for b in range(B):
                kfs[b].predict()
                if mkf_drop_prob > 0.0 and t >= 2 and random.random() < mkf_drop_prob:
                    m_kf_list.append(torch.zeros((1, 1, 64, 64), dtype=torch.float32, device=device))
                else:
                    m_kf_list.append(kfs[b].motion_prior_map((64, 64), side=512.0, device=device))
            m_kf = torch.cat(m_kf_list, dim=0)
            cur_fis = [t * int(strides[b]) for b in range(B)]
            mem_tokens, pad_mask = assemble_memory_tokens(model, pos_prompts, neg_prompts, banks, kfs, cur_fis, device)
            ev_in = events[:, t] if use_events else None

            mask_logit, vis_logit = model.mini_sam(hires_t, lowres_t, mem_tokens, m_kf=m_kf, events=ev_in, mem_key_padding_mask=pad_mask)
            mask_prob, vis_prob = torch.sigmoid(mask_logit), torch.sigmoid(vis_logit)

            l_mask = (
                focal_loss_with_logits(mask_logit.float(), eff_mask_gt[:, t].float())
                + dice_loss_with_logits(mask_logit.float(), eff_mask_gt[:, t].float())
                + 2.0 * F.binary_cross_entropy_with_logits(vis_logit.float(), eff_vis_gt[:, t].unsqueeze(-1).float())
                + 0.75 * oov_suppression_loss(mask_logit, eff_vis_gt[:, t])
            )
            if model.mini_sam.edge_refiner is not None:
                l_mask = l_mask + 0.5 * (
                    boundary_contour_loss(mask_logit, eff_mask_gt[:, t], coarse_logit=model.mini_sam.last_coarse_logit)
                    + 0.5 * point_interior_consistency_loss(mask_logit, eff_mask_gt[:, t], pos_pts_512=kps_gt[:, t], pos_vis=eff_kps_vis[:, t], neg_pts_512=neg_pts)
                )
            total_mask = total_mask + l_mask

            q_hi_fused, q_lo_fused = _fuse_batch_queries(model, banks, cur_fis, mask_prob, device)
            soft_bias_32 = TAPNativeMiniSAM.mask_to_search_bias(mask_prob, model.query_fusion.get_lam(), eps=0.02)
            with fp32_ctx(device):
                step_grids = model.film.modulate_grids(grids_t, mask_prob) if model.film is not None else grids_t
                p_xy, occ_logit, exp_dist, causal_ctx = runner.step_tapir(
                    step_grids, q_hi_fused.float(), q_lo_fused.float(), causal_ctx, soft_bias_32=soft_bias_32.float(), base_query_features=base_q_features
                )

            p_refined, vis_logit_cal = model.post_head(hires_t, mask_prob, p_xy, occ_logit, exp_dist, vis_prob)
            kp_v = eff_kps_vis[:, t]
            if float(kp_v.sum().item()) > 0.5:
                pt_err = F.huber_loss(p_refined.float(), kps_gt[:, t].float(), reduction="none", delta=4.0).mean(dim=-1)
                l_pt = (pt_err * kp_v).sum() / kp_v.sum().clamp(min=1.0)
            else:
                l_pt = torch.tensor(0.0, device=device)
            l_kp_vis = F.binary_cross_entropy_with_logits(vis_logit_cal.float(), kp_v.float())

            total_pt = total_pt + l_pt
            total_kp_vis = total_kp_vis + l_kp_vis

            with torch.no_grad():
                quad_t = model.mini_sam.extract_quadrant_tokens(lowres_t, F.interpolate(mask_prob.float(), size=(64, 64), mode="area"), raw=True)
                q_hi_t, q_lo_t = sample_grid_features(hires_t, p_refined.detach()), sample_grid_features(lowres_t, p_refined.detach())
                for b in range(B):
                    if float(eff_vis_gt[b, t].item()) > 0.5:
                        cx, cy, w, _ = box_center_wh(box_gt[b, t])
                        kfs[b].update(cx, cy, w, conf=float(vis_prob[b].item()))
                        banks[b].push(t * int(strides[b]), quad_t[b].detach(), q_hi_t[b].detach(), q_lo_t[b].detach(), mask_log_scale(mask_prob[b].detach()), float(vis_prob[b].item()))

        denom = float(max(1, T - 1))
        total_pt, total_kp_vis, total_mask = total_pt / denom, total_kp_vis / denom, total_mask / denom
        loss = total_pt + total_kp_vis + 0.5 * total_mask

    return loss, {
        "loss": float(loss.item()),
        "pt_huber": float(total_pt.item()),
        "kp_vis": float(total_kp_vis.item()),
        "mask": float(total_mask.item()),
        "lam": float(model.query_fusion.get_lam().detach().item()),
    }


def train_step_phase2(
    model: TAPNativeMiniSAM,
    runner: SharedTAPIRRunner,
    batch: Dict[str, Any],
    device: torch.device,
    use_events: bool,
    k_short: int,
    k_mid: int,
    amp_dtype: Optional[torch.dtype],
    mkf_drop_prob: float = 0.25,
    pt_weight: float = 0.10,
    pred_state_prob: float = 0.60,
    kf_obs_noise: float = 4.0,
    click_init_prob: float = 0.85,
    oov_loss_weight: float = 0.75,
    point_first_kf: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    rgb = batch["rgb"].to(device, non_blocking=True)
    events = batch["events"].to(device, non_blocking=True)
    mask_gt = batch["mask_gt"].to(device, non_blocking=True)
    other_mask_gt = batch["other_mask_gt"].to(device, non_blocking=True)
    vis_gt = batch["vis_gt"].to(device, non_blocking=True)
    other_vis_gt = batch["other_vis_gt"].to(device, non_blocking=True)
    box_gt = batch["box_gt"].to(device, non_blocking=True)
    other_box_gt = batch["other_box_gt"].to(device, non_blocking=True)
    kps_gt = batch["kps_gt"].to(device, non_blocking=True)
    kps_vis = batch["kps_vis"].to(device, non_blocking=True)
    neg_pts = batch["neg_pts"].to(device, non_blocking=True)
    other_neg_pts = batch["other_neg_pts"].to(device, non_blocking=True) if "other_neg_pts" in batch else neg_pts
    other_pos_pts = batch["other_pos_pts"].to(device, non_blocking=True) if "other_pos_pts" in batch else None
    is_hard_neg = batch["is_hard_neg"].to(device)
    has_kps = batch["has_kps"].to(device)
    has_other = batch["has_other"].to(device)
    strides = batch["stride"].tolist()

    B, T = rgb.shape[:2]
    Q = kps_gt.shape[2]
    kp_slot_valid = batch["kp_slot_valid"].to(device) if "kp_slot_valid" in batch else torch.ones((B, Q), dtype=torch.bool, device=device)
    prompt_valid_mask = batch["prompt_valid_mask"].to(device) if "prompt_valid_mask" in batch else torch.ones((B, Q), dtype=torch.bool, device=device)

    src_indices = [(b + 1) % B if (B > 1 and (not bool(has_other[b].item())) and bool(is_hard_neg[b].item())) else b for b in range(B)]
    src_idx_t = torch.tensor(src_indices, dtype=torch.long, device=device)

    grids_all, hires_all, lowres_all = _extract_all_window_grids(runner, rgb, need_grids=True, chunk_size=128)
    grids_0, hires_0, lowres_0 = grids_all[0], hires_all[:, 0], lowres_all[:, 0]

    q_hi_pos_0, q_lo_pos_0 = sample_grid_features(hires_0, kps_gt[:, 0]), sample_grid_features(lowres_0, kps_gt[:, 0])
    q_hi_neg_0, q_lo_neg_0 = sample_grid_features(hires_0, neg_pts), sample_grid_features(lowres_0, neg_pts)
    q_hi_oneg_0, q_lo_oneg_0 = sample_grid_features(hires_0, other_neg_pts), sample_grid_features(lowres_0, other_neg_pts)

    with torch.no_grad(), fp32_ctx(device):
        base_q_features, num_levels = init_base_q_features(runner, rgb[:, 0] * 2.0 - 1.0, kps_gt[:, 0], grids_0)
        if base_q_features is not None and hasattr(base_q_features, "_replace"):
            base_q_features = base_q_features._replace(
                lowres=tuple(t[src_idx_t] for t in base_q_features.lowres),
                hires=tuple(t[src_idx_t] for t in base_q_features.hires),
            )
        causal_ctx = init_causal_ctx(runner, Q, B, num_levels, device)
        _, _, _, causal_ctx = runner.step_tapir(
            grids_0, q_hi_pos_0[src_idx_t].float(), q_lo_pos_0[src_idx_t].float(), causal_ctx, base_query_features=base_q_features
        )

    eff_mask_gt, eff_vis_gt, eff_kps_vis = mask_gt.clone(), vis_gt.clone(), kps_vis.clone()
    if B > 1:
        for b in range(B):
            if src_indices[b] != b:
                eff_mask_gt[b, 1:] = 0.0
                eff_vis_gt[b, 1:] = 0.0
                eff_kps_vis[b, 1:] = 0.0

    ctx_mgr = torch.amp.autocast("cuda", dtype=amp_dtype) if amp_dtype is not None and device.type == "cuda" else contextlib.nullcontext()
    with ctx_mgr:
        pos_enc_0 = model.mini_sam.encode_prompt_tokens(q_lo_pos_0, q_hi_pos_0, is_pos=True, is_self=True)
        neg_enc_0 = model.mini_sam.encode_prompt_tokens(q_lo_neg_0, q_hi_neg_0, is_pos=False, is_self=True)
        oneg_enc_0 = model.mini_sam.encode_prompt_tokens(q_lo_oneg_0, q_hi_oneg_0, is_pos=False, is_self=True)

        pos_prompts = [
            pos_enc_0[src_indices[b]][prompt_valid_mask[src_indices[b]]]
            if bool(prompt_valid_mask[src_indices[b]].any().item())
            else pos_enc_0[src_indices[b], :1]
            for b in range(B)
        ]
        neg_prompts = [neg_enc_0[src_indices[b]] for b in range(B)]
        other_neg_prompts = [oneg_enc_0[b] for b in range(B)]

        banks, kfs = [], []
        other_banks: List[Optional[MultiScaleMemoryBank]] = []
        other_kfs: List[Optional[KalmanTracker2D]] = []
        other_pos_prompts: List[Optional[torch.Tensor]] = []
        prev_masks_list: List[torch.Tensor] = []
        click_rel_offsets: List[np.ndarray] = []

        init_mask_loss = torch.tensor(0.0, device=device)
        init_loss_count = 0

        for b in range(B):
            sb = src_indices[b]
            pts_click_sb = kps_gt[sb, 0][prompt_valid_mask[sb]] if bool(prompt_valid_mask[sb].any().item()) else kps_gt[sb, 0, :1]
            init_box_sb = _box_from_points_torch(pts_click_sb, pad=14.0)
            kf0 = KalmanTracker2D()
            cx0, cy0, w0, h0 = box_center_wh(init_box_sb)
            kf0.start(cx0, cy0, w0, h0)
            mvec0 = torch.from_numpy(kf0.motion_vector(side=512.0)).float().to(device)
            init_mem_sb = torch.cat([pos_prompts[b], neg_prompts[b], model.mini_sam.motion_proj(mvec0.unsqueeze(0))], dim=0).unsqueeze(0)
            m0_logit_sb, _ = model.mini_sam(
                hires_0[sb : sb + 1],
                lowres_0[sb : sb + 1],
                init_mem_sb,
                m_kf=kf0.motion_prior_map((64, 64), side=512.0, device=device),
                events=events[sb : sb + 1, 0] if use_events else None,
                mem_key_padding_mask=torch.zeros((1, init_mem_sb.shape[1]), dtype=torch.bool, device=device),
            )

            if random.random() < click_init_prob:
                m0_prob_det = torch.sigmoid(m0_logit_sb.detach().float())
                m0_np = m0_prob_det.squeeze().cpu().numpy()
                if float((m0_np >= 0.35).sum()) >= 2.0:
                    init_m_sb = m0_prob_det
                    pbox0 = box_from_mask(m0_np, side=512, thr=0.35, ref_xy=(cx0, cy0))
                    if pbox0[2] > pbox0[0] and pbox0[3] > pbox0[1]:
                        kf0.start(*box_center_wh(torch.from_numpy(pbox0)))
                else:
                    init_m_sb = _disk_mask_from_points_torch(pts_click_sb, radius_128=2)
            else:
                init_m_sb = mask_gt[sb : sb + 1, 0].float()
                kf0.start(*box_center_wh(box_gt[sb, 0]))

            prev_masks_list.append(init_m_sb.squeeze(0).detach())
            click_np0 = kps_gt[sb, 0].detach().cpu().numpy()
            click_rel_offsets.append(
                np.stack(
                    [
                        (click_np0[:, 0] - float(kf0.x[0])) / max(float(kf0._state_dict()["w"]), 6.0),
                        (click_np0[:, 1] - float(kf0.x[1])) / max(float(kf0._state_dict()["h"]), 5.0),
                    ],
                    axis=-1,
                ).astype(np.float32)
            )

            quad_sb = model.mini_sam.extract_quadrant_tokens(lowres_0[sb : sb + 1], F.interpolate(init_m_sb, size=(64, 64), mode="area"), raw=True).squeeze(0)
            bank = MultiScaleMemoryBank(k_short=k_short, s_short=1, k_mid=k_mid, s_mid=8)
            bank.set_anchor(0, quad_sb.detach(), q_hi_pos_0[sb].detach(), q_lo_pos_0[sb].detach(), mask_log_scale(init_m_sb.squeeze(0)), 1.0)
            banks.append(bank)
            kfs.append(kf0)

            if bool(has_other[b].item()):
                o_pts_b = other_pos_pts[b : b + 1] if other_pos_pts is not None else torch.tensor([[[*box_center_wh(other_box_gt[b, 0])[:2]]]], dtype=torch.float32, device=device)
                o_qhi, o_qlo = sample_grid_features(hires_0[b : b + 1], o_pts_b), sample_grid_features(lowres_0[b : b + 1], o_pts_b)
                o_pos = model.mini_sam.encode_prompt_tokens(o_qlo, o_qhi, is_pos=True, is_self=True).squeeze(0)
                okf = KalmanTracker2D()
                okf.start(*box_center_wh(_box_from_points_torch(o_pts_b.squeeze(0), pad=14.0)))
                omtok0 = model.mini_sam.motion_proj(torch.from_numpy(okf.motion_vector(side=512.0)).float().to(device).unsqueeze(0))
                o_init_mem = torch.cat([o_pos, other_neg_prompts[b], omtok0], dim=0).unsqueeze(0)
                om0_logit_b, _ = model.mini_sam(
                    hires_0[b : b + 1],
                    lowres_0[b : b + 1],
                    o_init_mem,
                    m_kf=okf.motion_prior_map((64, 64), side=512.0, device=device),
                    events=events[b : b + 1, 0] if use_events else None,
                    mem_key_padding_mask=torch.zeros((1, o_init_mem.shape[1]), dtype=torch.bool, device=device),
                )
                init_mask_loss = init_mask_loss + competitive_mask_loss([m0_logit_sb.float(), om0_logit_b.float()], [mask_gt[b : b + 1, 0].float(), other_mask_gt[b : b + 1, 0].float()])
                init_loss_count += 1

                if random.random() < click_init_prob:
                    om0_prob_det = torch.sigmoid(om0_logit_b.detach().float())
                    om0_np = om0_prob_det.squeeze().cpu().numpy()
                    if float((om0_np >= 0.35).sum()) >= 2.0:
                        init_om_b = om0_prob_det
                        opbox0 = box_from_mask(om0_np, side=512, thr=0.35, ref_xy=(float(okf.x[0]), float(okf.x[1])))
                        if opbox0[2] > opbox0[0] and opbox0[3] > opbox0[1]:
                            okf.start(*box_center_wh(torch.from_numpy(opbox0)))
                    else:
                        init_om_b = _disk_mask_from_points_torch(o_pts_b.squeeze(0), radius_128=2)
                else:
                    init_om_b = other_mask_gt[b : b + 1, 0].float()
                    okf.start(*box_center_wh(other_box_gt[b, 0]))

                o_quad_b = model.mini_sam.extract_quadrant_tokens(lowres_0[b : b + 1], F.interpolate(init_om_b, size=(64, 64), mode="area"), raw=True).squeeze(0)
                ob = MultiScaleMemoryBank(k_short=k_short, s_short=1, k_mid=k_mid, s_mid=8)
                ob.set_anchor(0, o_quad_b.detach(), o_qhi.squeeze(0).detach(), o_qlo.squeeze(0).detach(), mask_log_scale(init_om_b.squeeze(0)), 1.0)
                other_banks.append(ob)
                other_kfs.append(okf)
                other_pos_prompts.append(o_pos)
            else:
                if sb == b:
                    init_mask_loss = (
                        init_mask_loss
                        + focal_loss_with_logits(m0_logit_sb.float(), mask_gt[sb : sb + 1, 0].float())
                        + dice_loss_with_logits(m0_logit_sb.float(), mask_gt[sb : sb + 1, 0].float())
                    )
                    init_loss_count += 1
                other_banks.append(None)
                other_kfs.append(None)
                other_pos_prompts.append(None)

        if init_loss_count > 0:
            init_mask_loss = init_mask_loss / float(init_loss_count)

        prev_masks = torch.stack(prev_masks_list, dim=0)  # [B, 1, 128, 128]
        total_mask = total_pt = total_kp_vis = total_oov = torch.tensor(0.0, device=device)

        for t in range(1, T):
            grids_t, hires_t, lowres_t = grids_all[t], hires_all[:, t], lowres_all[:, t]
            cur_fis = [t * int(strides[b]) for b in range(B)]

            kf_pred_st = [kfs[b].predict() for b in range(B)]
            p_xy = occ_logit = exp_dist = None
            if point_first_kf:
                q_hi_fused, q_lo_fused = _fuse_batch_queries(model, banks, cur_fis, prev_masks, device)
                soft_bias_32 = TAPNativeMiniSAM.mask_to_search_bias(prev_masks, model.query_fusion.get_lam(), eps=0.05)
                with fp32_ctx(device):
                    step_grids = model.film.modulate_grids(grids_t, prev_masks) if model.film is not None else grids_t
                    p_xy, occ_logit, exp_dist, causal_ctx = runner.step_tapir(
                        step_grids, q_hi_fused.float(), q_lo_fused.float(), causal_ctx, soft_bias_32=soft_bias_32.float(), base_query_features=base_q_features
                    )
                with torch.no_grad():
                    px_np = p_xy.detach().cpu().numpy()
                    tc_np = ((1.0 - torch.sigmoid(occ_logit.float())) * (1.0 - torch.sigmoid(exp_dist.float()))).detach().cpu().numpy()
                    for b in range(B):
                        if random.random() < pred_state_prob:
                            keep_b = (tc_np[b] >= 0.45) & kp_slot_valid[b].cpu().numpy()
                            if int(keep_b.sum()) >= 2 or (int(keep_b.sum()) == 1 and float(tc_np[b, keep_b].max()) >= 0.65):
                                wu, hu = max(float(kf_pred_st[b]["w"]), 6.0), max(float(kf_pred_st[b]["h"]), 5.0)
                                c_est = px_np[b, keep_b] - click_rel_offsets[b][keep_b] * np.array([[wu, hu]], dtype=np.float32)
                                w_in = tc_np[b, keep_b]
                                cx_p = float(np.clip((c_est[:, 0] * w_in).sum() / float(w_in.sum()), 0.0, 512.0))
                                cy_p = float(np.clip((c_est[:, 1] * w_in).sum() / float(w_in.sum()), 0.0, 512.0))
                                kfs[b].update(cx_p, cy_p, wu, conf=float(w_in.mean()))

            m_kf_list = []
            for b in range(B):
                if mkf_drop_prob > 0.0 and t >= 2 and random.random() < mkf_drop_prob:
                    m_kf_list.append(torch.zeros((1, 1, 64, 64), dtype=torch.float32, device=device))
                else:
                    m_kf_list.append(kfs[b].motion_prior_map((64, 64), side=512.0, device=device))
            m_kf = torch.cat(m_kf_list, dim=0)

            mem_tokens, pad_mask = assemble_memory_tokens(model, pos_prompts, neg_prompts, banks, kfs, cur_fis, device, other_banks=other_banks)
            ev_in = events[:, t] if use_events else None

            mask_logit, vis_logit = model.mini_sam(hires_t, lowres_t, mem_tokens, m_kf=m_kf, events=ev_in, mem_key_padding_mask=pad_mask)
            primary_coarse_logit = model.mini_sam.last_coarse_logit
            mask_prob, vis_prob = torch.sigmoid(mask_logit), torch.sigmoid(vis_logit)

            step_mask_loss = torch.tensor(0.0, device=device)
            step_oov_loss = torch.tensor(0.0, device=device)
            other_pending_pushes: Dict[int, Dict[str, Any]] = {}
            other_cur_centers: Dict[int, Tuple[float, float]] = {}

            for b in range(B):
                if bool(has_other[b].item()) and other_banks[b] is not None and other_kfs[b] is not None:
                    other_kfs[b].predict()
                    if mkf_drop_prob > 0.0 and t >= 2 and random.random() < mkf_drop_prob:
                        o_mkf = torch.zeros((1, 1, 64, 64), dtype=torch.float32, device=device)
                    else:
                        o_mkf = other_kfs[b].motion_prior_map((64, 64), side=512.0, device=device)
                    o_mem, o_pad = assemble_memory_tokens(
                        model, [other_pos_prompts[b]], [other_neg_prompts[b]], [other_banks[b]], [other_kfs[b]], cur_fis[b], device, other_banks=[banks[b]]  # type: ignore[list-item]
                    )
                    o_logit, o_vis_logit = model.mini_sam(
                        hires_t[b : b + 1], lowres_t[b : b + 1], o_mem, m_kf=o_mkf, events=events[b : b + 1, t] if use_events else None, mem_key_padding_mask=o_pad
                    )
                    o_coarse_logit = model.mini_sam.last_coarse_logit
                    l_comp = competitive_mask_loss([mask_logit[b : b + 1].float(), o_logit.float()], [mask_gt[b : b + 1, t].float(), other_mask_gt[b : b + 1, t].float()])
                    l_v = 0.5 * (
                        F.binary_cross_entropy_with_logits(vis_logit[b : b + 1].float(), vis_gt[b : b + 1, t].unsqueeze(-1).float())
                        + F.binary_cross_entropy_with_logits(o_vis_logit.float(), other_vis_gt[b : b + 1, t].unsqueeze(-1).float())
                    )
                    l_oov_b = 0.5 * (oov_suppression_loss(mask_logit[b : b + 1], vis_gt[b : b + 1, t]) + oov_suppression_loss(o_logit, other_vis_gt[b : b + 1, t]))
                    step_oov_loss = step_oov_loss + l_oov_b
                    l_dual_b = l_comp + 2.0 * l_v + float(oov_loss_weight) * l_oov_b

                    if model.mini_sam.edge_refiner is not None:
                        p_cl = primary_coarse_logit[b : b + 1] if primary_coarse_logit is not None else None
                        l_dual_b = l_dual_b + 0.4 * (
                            boundary_contour_loss(mask_logit[b : b + 1], mask_gt[b : b + 1, t], coarse_logit=p_cl)
                            + boundary_contour_loss(o_logit, other_mask_gt[b : b + 1, t], coarse_logit=o_coarse_logit)
                            + 0.5 * point_interior_consistency_loss(
                                mask_logit[b : b + 1], mask_gt[b : b + 1, t], pos_pts_512=kps_gt[b : b + 1, t] if bool(has_kps[b].item()) else None, pos_vis=eff_kps_vis[b : b + 1, t] if bool(has_kps[b].item()) else None, neg_pts_512=neg_pts[b : b + 1]
                            )
                        )
                    step_mask_loss = step_mask_loss + l_dual_b

                    with torch.no_grad():
                        o_prob = torch.sigmoid(o_logit.float())
                        o_vscore = float(torch.sigmoid(o_vis_logit).item())
                        other_cur_centers[b] = (float(other_kfs[b].x[0]), float(other_kfs[b].x[1]))
                        if pred_state_prob > 0.0 and random.random() < pred_state_prob:
                            if o_vscore >= 0.40:
                                opbox = box_from_mask(o_prob.squeeze().cpu().numpy(), side=512, thr=0.35, ref_xy=(float(other_kfs[b].x[0]), float(other_kfs[b].x[1])))
                                if opbox[2] > opbox[0] and opbox[3] > opbox[1]:
                                    ocx, ocy, ow, _ = box_center_wh(torch.from_numpy(opbox))
                                    if kf_obs_noise > 0.0:
                                        ocx += random.gauss(0.0, 0.5 * kf_obs_noise)
                                        ocy += random.gauss(0.0, 0.5 * kf_obs_noise)
                                    other_kfs[b].update(ocx, ocy, ow, conf=o_vscore)
                                    other_cur_centers[b] = (ocx, ocy)
                                    o_cur_ls = mask_log_scale(o_prob.squeeze(0))
                                    o_anc_ls = float(other_banks[b].anchor.log_s) if other_banks[b].anchor is not None else o_cur_ls
                                    if o_vscore >= 0.70 and abs(o_cur_ls - o_anc_ls) <= 1.2:
                                        o_pt = torch.tensor([[[ocx, ocy]]], dtype=torch.float32, device=device)
                                        o_quad_t = model.mini_sam.extract_quadrant_tokens(lowres_t[b : b + 1], F.interpolate(o_prob, size=(64, 64), mode="area"), raw=True)
                                        other_pending_pushes[b] = {
                                            "frame_idx": cur_fis[b],
                                            "app_tokens": o_quad_t.squeeze(0).detach(),
                                            "q_hi": sample_grid_features(hires_t[b : b + 1], o_pt).squeeze(0).detach(),
                                            "q_lo": sample_grid_features(lowres_t[b : b + 1], o_pt).squeeze(0).detach(),
                                            "log_s": o_cur_ls,
                                            "conf": o_vscore,
                                        }
                        elif float(other_vis_gt[b, t].item()) > 0.5:
                            o_quad_t = model.mini_sam.extract_quadrant_tokens(lowres_t[b : b + 1], F.interpolate(o_prob, size=(64, 64), mode="area"), raw=True)
                            ocx, ocy, ow, _ = box_center_wh(other_box_gt[b, t])
                            if kf_obs_noise > 0.0:
                                ocx += random.gauss(0.0, kf_obs_noise)
                                ocy += random.gauss(0.0, kf_obs_noise)
                                ow = max(8.0, ow + random.gauss(0.0, 0.75 * kf_obs_noise))
                            other_kfs[b].update(ocx, ocy, ow, conf=o_vscore)
                            other_cur_centers[b] = (ocx, ocy)
                            o_pt = torch.tensor([[[ocx, ocy]]], dtype=torch.float32, device=device)
                            other_pending_pushes[b] = {
                                "frame_idx": cur_fis[b],
                                "app_tokens": o_quad_t.squeeze(0).detach(),
                                "q_hi": sample_grid_features(hires_t[b : b + 1], o_pt).squeeze(0).detach(),
                                "q_lo": sample_grid_features(lowres_t[b : b + 1], o_pt).squeeze(0).detach(),
                                "log_s": mask_log_scale(o_prob.squeeze(0)),
                                "conf": o_vscore,
                            }
                else:
                    l_f = focal_loss_with_logits(mask_logit[b : b + 1].float(), eff_mask_gt[b : b + 1, t].float())
                    l_d = dice_loss_with_logits(mask_logit[b : b + 1].float(), eff_mask_gt[b : b + 1, t].float())
                    l_v = F.binary_cross_entropy_with_logits(vis_logit[b : b + 1].float(), eff_vis_gt[b : b + 1, t].unsqueeze(-1).float())
                    l_oov_s = oov_suppression_loss(mask_logit[b : b + 1], eff_vis_gt[b : b + 1, t])
                    step_oov_loss = step_oov_loss + l_oov_s
                    l_single_b = l_f + l_d + 2.0 * l_v + float(oov_loss_weight) * l_oov_s
                    if model.mini_sam.edge_refiner is not None:
                        p_cl = primary_coarse_logit[b : b + 1] if primary_coarse_logit is not None else None
                        l_single_b = l_single_b + 0.5 * (
                            boundary_contour_loss(mask_logit[b : b + 1], eff_mask_gt[b : b + 1, t], coarse_logit=p_cl)
                            + 0.5 * point_interior_consistency_loss(
                                mask_logit[b : b + 1], eff_mask_gt[b : b + 1, t], pos_pts_512=kps_gt[b : b + 1, t] if bool(has_kps[b].item()) else None, pos_vis=eff_kps_vis[b : b + 1, t] if bool(has_kps[b].item()) else None, neg_pts_512=neg_pts[b : b + 1]
                            )
                        )
                    step_mask_loss = step_mask_loss + l_single_b

            total_mask = total_mask + step_mask_loss / float(B)
            total_oov = total_oov + step_oov_loss / float(B)

            if not point_first_kf:
                q_hi_fused, q_lo_fused = _fuse_batch_queries(model, banks, cur_fis, mask_prob, device)
                soft_bias_32 = TAPNativeMiniSAM.mask_to_search_bias(mask_prob, model.query_fusion.get_lam(), eps=0.02)
                with fp32_ctx(device):
                    step_grids = model.film.modulate_grids(grids_t, mask_prob) if model.film is not None else grids_t
                    p_xy, occ_logit, exp_dist, causal_ctx = runner.step_tapir(
                        step_grids, q_hi_fused.float(), q_lo_fused.float(), causal_ctx, soft_bias_32=soft_bias_32.float(), base_query_features=base_q_features
                    )

            p_refined, vis_logit_cal = model.post_head(hires_t, mask_prob, p_xy, occ_logit, exp_dist, vis_prob)
            kp_mask = has_kps.float().unsqueeze(-1) * eff_kps_vis[:, t] * kp_slot_valid.float()
            if float(kp_mask.sum().item()) > 0.5:
                pt_err = F.huber_loss(p_refined.float(), kps_gt[:, t].float(), reduction="none", delta=4.0).mean(dim=-1)
                total_pt = total_pt + (pt_err * kp_mask).sum() / kp_mask.sum().clamp(min=1.0)
            vis_slot_mask = has_kps.bool().unsqueeze(-1) & kp_slot_valid
            if bool(vis_slot_mask.any().item()):
                total_kp_vis = total_kp_vis + F.binary_cross_entropy_with_logits(vis_logit_cal[vis_slot_mask].float(), eff_kps_vis[:, t][vis_slot_mask].float())

            with torch.no_grad():
                prev_masks = mask_prob.detach()
                quad_t = model.mini_sam.extract_quadrant_tokens(lowres_t, F.interpolate(mask_prob.float(), size=(64, 64), mode="area"), raw=True)
                q_hi_t, q_lo_t = sample_grid_features(hires_t, p_refined.detach()), sample_grid_features(lowres_t, p_refined.detach())
                for b in range(B):
                    if src_indices[b] != b:
                        continue
                    v_sc = float(vis_prob[b].item())
                    self_cx_b, self_cy_b = float(kfs[b].x[0]), float(kfs[b].x[1])
                    want_push_self, push_ls = False, 0.0

                    if pred_state_prob > 0.0 and random.random() < pred_state_prob:
                        if v_sc >= 0.40:
                            pbox = box_from_mask(mask_prob[b].detach().float().squeeze().cpu().numpy(), side=512, thr=0.35, ref_xy=(self_cx_b, self_cy_b))
                            if pbox[2] > pbox[0] and pbox[3] > pbox[1]:
                                cx, cy, w, _ = box_center_wh(torch.from_numpy(pbox))
                                if not point_first_kf:
                                    if kf_obs_noise > 0.0:
                                        cx += random.gauss(0.0, 0.5 * kf_obs_noise)
                                        cy += random.gauss(0.0, 0.5 * kf_obs_noise)
                                    kfs[b].update(cx, cy, w, conf=v_sc)
                                self_cx_b, self_cy_b = float(kfs[b].x[0]), float(kfs[b].x[1])
                                cur_ls = mask_log_scale(mask_prob[b].detach())
                                anc_ls = float(banks[b].anchor.log_s) if banks[b].anchor is not None else cur_ls
                                if v_sc >= 0.70 and abs(cur_ls - anc_ls) <= 1.2:
                                    want_push_self, push_ls = True, cur_ls
                    elif float(eff_vis_gt[b, t].item()) > 0.5:
                        cx, cy, w, _ = box_center_wh(box_gt[b, t])
                        if kf_obs_noise > 0.0:
                            cx += random.gauss(0.0, kf_obs_noise)
                            cy += random.gauss(0.0, kf_obs_noise)
                            w = max(8.0, w + random.gauss(0.0, 0.75 * kf_obs_noise))
                        kfs[b].update(cx, cy, w, conf=v_sc)
                        self_cx_b, self_cy_b = cx, cy
                        want_push_self, push_ls = True, mask_log_scale(mask_prob[b].detach())

                    if point_first_kf and (not want_push_self) and len(banks[b].get_slots()) == 1 and float(eff_vis_gt[b, t].item()) > 0.5:
                        want_push_self, push_ls = True, mask_log_scale(mask_prob[b].detach())

                    in_crossing = b in other_cur_centers and instances_in_crossing_zone(self_cx_b, self_cy_b, other_cur_centers[b][0], other_cur_centers[b][1], min_dist_px=48.0)
                    if want_push_self and not in_crossing:
                        banks[b].push(cur_fis[b], quad_t[b].detach(), q_hi_t[b].detach(), q_lo_t[b].detach(), push_ls, v_sc)
                    if b in other_pending_pushes and other_banks[b] is not None and not in_crossing:
                        other_banks[b].push(**other_pending_pushes[b])

        denom = float(max(1, T - 1))
        total_mask = total_mask / denom + 0.5 * init_mask_loss
        total_pt, total_kp_vis, total_oov = total_pt / denom, total_kp_vis / denom, total_oov / denom
        loss = total_mask + float(pt_weight) * total_pt + 0.5 * total_kp_vis

    return loss, {
        "loss": float(loss.item()),
        "mask": float(total_mask.item()),
        "init_m": float(init_mask_loss.item()),
        "oov": float(total_oov.item()),
        "pt_huber": float(total_pt.item()),
        "kp_vis": float(total_kp_vis.item()),
        "lam": float(model.query_fusion.get_lam().detach().item()),
    }


# ---------------------------------------------------------------------------
# Split Verification, Checkpointing & CLI
# ---------------------------------------------------------------------------


def _real_sortie_key(win: str) -> str:
    parts = win.split("_")
    return f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else win


def assert_splits_disjoint_and_log(dataset: CausalWindowDataset, args: argparse.Namespace) -> None:
    sim_test_prefs: set[str] = set()
    if args.split_json and os.path.isfile(args.split_json):
        with open(args.split_json, "r", encoding="utf-8") as f:
            sp = json.load(f)
        for item in sp.get("test", []):
            sim_test_prefs.add(seg_prefix_name(str(item)))
            sim_test_prefs.add(seg_short_name(str(item)))
    if args.test_clips_dir and os.path.isdir(args.test_clips_dir):
        for entry in os.listdir(args.test_clips_dir):
            sim_test_prefs.add(seg_prefix_name(entry))
            sim_test_prefs.add(entry)

    dual_eval_prefs: set[str] = set()
    for dsplit in ("dev", "test"):
        for seg in discover_sim_dual_clips(dual_root=args.dual_root, split=dsplit):
            dual_eval_prefs.add(seg_prefix_name(seg))
            dual_eval_prefs.add(seg_short_name(seg))

    all_sim_train = {rec.prefix_name for rec in (dataset.sim_single + dataset.sim_dual)}
    assert not all_sim_train.intersection(sim_test_prefs), "LEAKAGE: sim_train intersects sim_test!"
    assert not all_sim_train.intersection(dual_eval_prefs), "LEAKAGE: sim_train intersects dual dev/test!"
    assert not all_sim_train.intersection(getattr(dataset, "extra_excluded_prefs", set())), "LEAKAGE: sim_train intersects held-out split!"

    real_train_wins = {rec.window for rec in dataset.real_clips}
    real_eval_wins: set[str] = set()
    for sp_name in ("dev", "test_single", "test_dual"):
        if args.real_root and os.path.isdir(args.real_root):
            real_eval_wins.update(discover_real_windows(args.real_root, split=sp_name))
    assert not real_train_wins.intersection(real_eval_wins), "LEAKAGE: real_train intersects real dev/test!"
    assert not {_real_sortie_key(w) for w in real_train_wins}.intersection({_real_sortie_key(w) for w in real_eval_wins}), (
        "LEAKAGE: real_train sortie intersects real dev/test sortie!"
    )
    print(f"[split-audit] PASSED: 0 overlap across single={len(dataset.sim_single)}, dual={len(dataset.sim_dual)}, real={len(dataset.real_clips)}.", flush=True)


def save_checkpoint(path: str, model: TAPNativeMiniSAM, optimizer: torch.optim.Optimizer, step: int, args: argparse.Namespace) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(
        {
            "step": int(step),
            "phase": str(args.phase),
            "use_events": bool(model.use_events),
            "use_edge_refiner": bool(model.use_edge_refiner),
            "use_film": bool(model.use_film),
            "ev_drop_prob": float(model.mini_sam.ev_drop_prob),
            "k_short": int(args.k_short),
            "k_mid": int(args.k_mid),
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "param_summary": model.param_summary(),
            "args": vars(args),
        },
        path,
    )


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train TAP-Native Mini-SAM (3-phase curriculum)")
    p.add_argument("--phase", type=str, required=True, choices=["1a", "1b", "2"])
    p.add_argument("--no-events", action="store_true", default=False, help="Disable DualScaleEventStem (RGB-only ablation)")
    p.add_argument("--no-edge-refiner", action="store_true", default=False, help="Disable HiResBoundaryRefiner")
    p.add_argument("--no-film", action="store_true", default=False, help="Disable MaskFeatureFiLM")
    p.add_argument("--ev-drop-prob", type=float, default=0.20)
    p.add_argument("--mkf-drop-prob", type=float, default=None)
    p.add_argument("--pt-weight", type=float, default=None)
    p.add_argument("--real-weight", type=float, default=0.40)
    p.add_argument("--pred-state-prob", type=float, default=0.60)
    p.add_argument("--kf-obs-noise", type=float, default=4.0)
    p.add_argument("--oov-prob", type=float, default=0.25)
    p.add_argument("--oov-loss-weight", type=float, default=0.75)
    p.add_argument("--click-init-prob", type=float, default=0.85)
    p.add_argument("--point-first-kf", action="store_true", default=False, help="Opt-in Point-First KF updates during Phase 2 rollout")
    p.add_argument("--adaptive-neg-radius", action="store_true", default=False, help="Opt-in adaptive negative prompt ring ceiling")
    p.add_argument("--check-splits-only", action="store_true", default=False)
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--init-ckpt", type=str, default=None)
    p.add_argument("--tapir-ckpt", type=str, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--lr-min", type=float, default=1.0e-5)
    p.add_argument("--lr-schedule", type=str, default="onecycle", choices=["onecycle", "cosine"])
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--window-len", type=int, default=None)
    p.add_argument("--k-short", type=int, default=4)
    p.add_argument("--k-mid", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=500)
    # Dataset paths (resolved lazily from TAP_MINI_SAM_* env vars when None)
    p.add_argument("--prod-dir", type=str, default=None)
    p.add_argument("--pilot-dir", type=str, default=None)
    p.add_argument("--split-json", type=str, default=None)
    p.add_argument("--test-clips-dir", type=str, default=None)
    p.add_argument("--v4-events-dir", type=str, default=None)
    p.add_argument("--dual-root", type=str, default=None)
    p.add_argument("--dual-events-dir", type=str, default=None)
    p.add_argument("--real-root", type=str, default=None)
    p.add_argument("--extra-sim-dir", type=str, default=None)
    p.add_argument("--extra-events-dir", type=str, default=None)
    p.add_argument("--extra-split-json", type=str, default=None)
    p.add_argument("--extra-single-weight", type=float, default=0.45)
    p.add_argument("--extra-dual-weight", type=float, default=0.50)
    p.add_argument("--surface-kp-prob", type=float, default=0.50)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    use_events = not args.no_events
    use_edge_refiner = not args.no_edge_refiner
    use_film = not args.no_film

    default_steps = {"1a": 1800, "1b": 750, "2": 1600}
    default_bs = {"1a": 8, "1b": 4, "2": 4}
    default_lr = {"1a": 1.5e-3, "1b": 5.0e-4, "2": 3.0e-4}
    default_win = {"1a": 10, "1b": 12, "2": 16}
    if args.steps is None:
        args.steps = default_steps[args.phase]
    if args.batch_size is None:
        args.batch_size = default_bs[args.phase]
    if args.lr is None:
        args.lr = default_lr[args.phase]
    if args.window_len is None:
        args.window_len = default_win[args.phase]
    if args.mkf_drop_prob is None:
        args.mkf_drop_prob = 0.20 if args.phase == "1b" else (0.25 if args.phase == "2" else 0.0)
    if args.pt_weight is None:
        args.pt_weight = 0.10 if args.phase == "2" else 1.0

    # Resolve dataset paths lazily from current environment variables when omitted on CLI
    if args.prod_dir is None:
        args.prod_dir = get_default_data_path("sim_single")
    if args.pilot_dir is None:
        args.pilot_dir = get_default_data_path("sim_pilot")
    if args.split_json is None:
        args.split_json = get_default_data_path("sim_split_json")
    if args.test_clips_dir is None:
        args.test_clips_dir = get_default_data_path("sim_test_clips")
    if args.v4_events_dir is None:
        args.v4_events_dir = get_default_data_path("sim_events")
    if args.dual_root is None:
        args.dual_root = get_default_data_path("sim_dual") or None
    if args.dual_events_dir is None:
        args.dual_events_dir = get_default_data_path("sim_dual_events")
    if args.real_root is None:
        args.real_root = get_default_data_path("real_labels")
    if args.extra_sim_dir is None:
        args.extra_sim_dir = get_default_data_path("sim_extra") or None
    if args.extra_events_dir is None:
        args.extra_events_dir = get_default_data_path("sim_extra_events") or None
    if args.extra_split_json is None:
        args.extra_split_json = get_default_data_path("sim_extra_split_json") or None

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None

    dataset = CausalWindowDataset(
        phase=args.phase,
        window_len=args.window_len,
        use_events=use_events,
        epoch_len=max(args.steps * args.batch_size + 64, 4096),
        seed=args.seed,
        prod_dir=args.prod_dir,
        pilot_dir=args.pilot_dir,
        split_json=args.split_json,
        test_clips_dir=args.test_clips_dir,
        v4_events_dir=args.v4_events_dir,
        dual_root=args.dual_root,
        dual_events_dir=args.dual_events_dir,
        real_root=args.real_root,
        extra_sim_dir=args.extra_sim_dir,
        extra_events_dir=args.extra_events_dir,
        extra_split_json=args.extra_split_json,
        extra_single_weight=args.extra_single_weight,
        extra_dual_weight=args.extra_dual_weight,
        surface_kp_prob=args.surface_kp_prob,
        real_weight=args.real_weight,
        use_real_points=(args.phase == "2"),
        var_q_prompt=(args.phase == "2"),
        domain_aug=(args.phase == "2"),
        oov_prob=args.oov_prob,
        adaptive_neg_radius=args.adaptive_neg_radius,
    )
    assert_splits_disjoint_and_log(dataset, args)
    if args.check_splits_only:
        print("[train] --check-splits-only finished cleanly.", flush=True)
        return

    os.makedirs(args.out_dir, exist_ok=True)
    tapir = load_frozen_tapir(device, tapir_ckpt=args.tapir_ckpt)
    runner = SharedTAPIRRunner(tapir, img_size=(512, 512))
    assert sum(p.numel() for p in tapir.parameters() if p.requires_grad) == 0, "BootsTAPIR must remain 100% frozen!"

    model = TAPNativeMiniSAM(
        dim=96,
        num_heads=4,
        num_xattn_layers=2,
        use_events=use_events,
        use_edge_refiner=use_edge_refiner,
        use_film=use_film,
        ev_drop_prob=args.ev_drop_prob,
        max_slots=12,
        init_lam=2.0,
    ).to(device)

    missing_keys: set[str] = set()
    if args.init_ckpt is not None:
        ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state", ckpt)
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing_keys = set(missing)
        print(f"[train] Loaded init_ckpt={args.init_ckpt} (missing={len(missing)}, unexpected={len(unexpected)})")

    print(
        f"[train] Phase {args.phase} | device={device} | amp={amp_dtype} | use_events={use_events} | "
        f"use_edge_refiner={use_edge_refiner} | use_film={use_film} | params={model.param_summary()}",
        flush=True,
    )

    film_params = list(model.film.parameters()) if model.film is not None else []
    if args.phase == "1a":
        for p in model.query_fusion.parameters():
            p.requires_grad_(False)
        for p in model.post_head.parameters():
            p.requires_grad_(False)
        for p in film_params:
            p.requires_grad_(False)
        param_groups = [{"params": [p for p in model.mini_sam.parameters() if p.requires_grad], "lr": args.lr}]
        max_lrs = [args.lr]
    elif args.phase == "1b":
        head_params = list(model.query_fusion.parameters()) + list(model.post_head.parameters()) + film_params
        special_prefixes = ("mini_sam.dual_ev_stem.", "mini_sam.edge_refiner.")
        fresh_arch, pre_arch, core_msam = [], [], []
        for pname, p in model.named_parameters():
            if not pname.startswith("mini_sam."):
                continue
            if pname in missing_keys:
                fresh_arch.append(p)
            elif pname.startswith(special_prefixes):
                pre_arch.append(p)
            else:
                core_msam.append(p)
        param_groups, max_lrs = [], []
        if core_msam:
            param_groups.append({"params": core_msam, "lr": args.lr * 0.15})
            max_lrs.append(args.lr * 0.15)
        if pre_arch:
            param_groups.append({"params": pre_arch, "lr": args.lr * 0.30})
            max_lrs.append(args.lr * 0.30)
        param_groups.append({"params": head_params + fresh_arch, "lr": args.lr})
        max_lrs.append(args.lr)
    else:
        param_groups = [{"params": list(model.parameters()), "lr": args.lr}]
        max_lrs = [args.lr]

    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)
    if args.lr_schedule == "cosine":
        def _cos_lambda(cur_step: int) -> float:
            if cur_step < args.warmup_steps:
                return 0.2 + 0.8 * (float(cur_step + 1) / float(max(1, args.warmup_steps)))
            prog = min(max(float(cur_step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps)), 0.0), 1.0)
            cos_v = 0.5 * (1.0 + math.cos(math.pi * prog))
            min_r = float(args.lr_min) / float(max(args.lr, 1e-8))
            return min_r + (1.0 - min_r) * cos_v

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_cos_lambda)
    else:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lrs, total_steps=max(1, args.steps), pct_start=0.1, anneal_strategy="cos")

    dl_gen = torch.Generator()
    dl_gen.manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
        worker_init_fn=seed_dataloader_worker,
        generator=dl_gen,
    )
    step_fn = {"1a": train_step_phase1a, "1b": train_step_phase1b, "2": train_step_phase2}[args.phase]

    history: List[Dict[str, Any]] = []
    model.train()
    t_start = time.time()
    step = 0
    epoch_pass = 0
    data_iter = iter(loader)

    while step < args.steps:
        try:
            batch = next(data_iter)
        except StopIteration:
            epoch_pass += 1
            dataset.set_epoch(epoch_pass)
            data_iter = iter(loader)
            batch = next(data_iter)

        step += 1
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = step_fn(
            model=model,
            runner=runner,
            batch=batch,
            device=device,
            use_events=use_events,
            k_short=args.k_short,
            k_mid=args.k_mid,
            amp_dtype=amp_dtype,
            mkf_drop_prob=args.mkf_drop_prob,
            pt_weight=args.pt_weight,
            pred_state_prob=args.pred_state_prob,
            kf_obs_noise=args.kf_obs_noise,
            click_init_prob=args.click_init_prob,
            oov_loss_weight=args.oov_loss_weight,
            point_first_kf=args.point_first_kf,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=args.grad_clip)
        optimizer.step()
        scheduler.step()

        if step % args.log_every == 0 or step == 1 or step == args.steps:
            rec = {"step": step, "lr": float(scheduler.get_last_lr()[-1]), "elapsed_s": round(time.time() - t_start, 1), **metrics}
            history.append(rec)
            print(f"[phase{args.phase}] " + " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            save_checkpoint(os.path.join(args.out_dir, f"phase{args.phase}_step{step}.pt"), model, optimizer, step, args)

    last_ckpt = os.path.join(args.out_dir, f"phase{args.phase}_last.pt")
    save_checkpoint(last_ckpt, model, optimizer, step, args)
    hist_path = os.path.join(args.out_dir, f"phase{args.phase}_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"[train] Saved {last_ckpt} and {hist_path}", flush=True)


if __name__ == "__main__":
    main()

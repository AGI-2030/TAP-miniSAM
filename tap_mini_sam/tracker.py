"""Unified causal online multi-instance tracker for TAP-Native Mini-SAM.

Supports the canonical 3-pillar online multi-instance scheduling as well as all
controlled inference ablations reported in the paper:
1. Point-First KF Lead (``use_point_first=True``): step frozen ``BootsTAPIR`` first ->
   median-inlier filtering -> update 7D ``KalmanTracker2D`` via initial click-offset
   voting -> render ``M_kf`` spatial prior -> ``MiniSAMHead``.
2. Inter-Instance Mutual Exclusion (``use_soft_exclusion``, ``use_hard_guard``):
   other-target repulsion tokens ``e_other`` + pixel-wise ``competitive_mask_softmax``
   + occupied-region suppression and ``0.08`` box-IoU collision guard.
3. Safe 3-Condition Memory Write Gate (``use_mem_gate=True``): write short/mid-term
   slots only when non-overlapping, unoccluded, and away from image borders.

Also provides:
- ``mask_first_indep`` preset: independent per-instance Mask-First rollout (zero
  cross-instance coupling).
- Opt-in extensions (default OFF for exact benchmark reproduction):
  ``state_gated_relock``, ``adaptive_zoom_gate``, and ``adaptive_neg_radius``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from tap_mini_sam.accel import AcceleratedBackend
from tap_mini_sam.data import box_from_mask, load_events_frame, purify_mask_128, resolve_real_events_path
from tap_mini_sam.metrics import box_iou_xyxy, deterministic_click_only_negatives
from tap_mini_sam.model import (
    InstanceState,
    KalmanTracker2D,
    MultiScaleMemoryBank,
    SharedTAPIRRunner,
    TAPNativeMiniSAM,
    competitive_mask_softmax,
    instances_in_crossing_zone,
)
from tap_mini_sam.utils import (
    box_center_wh,
    build_slot_meta,
    init_base_q_features,
    init_causal_ctx,
    mask_log_scale,
    sample_grid_features,
)


TRACKER_PRESETS: Tuple[str, ...] = (
    "full",
    "no_point_first",
    "no_exclusion",
    "no_mem_gate",
    "mask_first_indep",
    "no_hard_guard",
)


@dataclass
class TrackerConfig:
    """Configuration switches for causal online multi-instance tracking and ablations."""

    use_point_first: bool = True
    use_soft_exclusion: bool = True
    use_hard_guard: bool = True
    use_mem_gate: bool = True
    mask_first_mode: bool = False
    # Opt-in extensions (default False to match reported paper benchmarks exactly)
    state_gated_relock: bool = False
    adaptive_zoom_gate: bool = False
    adaptive_neg_radius: bool = False
    # Lifecycle & relock thresholds
    tau_vis: float = 0.40
    tau_low: float = 0.20
    relock_tau_vis: float = 0.35
    relock_min_pts: int = 3
    n_oov: int = 999999
    n_max_occ: int = 999999

    @classmethod
    def from_preset(cls, name: str, **overrides: Any) -> "TrackerConfig":
        presets = {
            "full": dict(
                use_point_first=True,
                use_soft_exclusion=True,
                use_hard_guard=True,
                use_mem_gate=True,
                mask_first_mode=False,
            ),
            "no_point_first": dict(
                use_point_first=False,
                use_soft_exclusion=True,
                use_hard_guard=True,
                use_mem_gate=True,
                mask_first_mode=False,
            ),
            "no_exclusion": dict(
                use_point_first=True,
                use_soft_exclusion=False,
                use_hard_guard=False,
                use_mem_gate=True,
                mask_first_mode=False,
            ),
            "no_mem_gate": dict(
                use_point_first=True,
                use_soft_exclusion=True,
                use_hard_guard=True,
                use_mem_gate=False,
                mask_first_mode=False,
            ),
            "mask_first_indep": dict(
                use_point_first=False,
                use_soft_exclusion=False,
                use_hard_guard=False,
                use_mem_gate=False,
                mask_first_mode=True,
            ),
            "no_hard_guard": dict(
                use_point_first=True,
                use_soft_exclusion=True,
                use_hard_guard=False,
                use_mem_gate=True,
                mask_first_mode=False,
            ),
        }
        if name not in presets:
            raise ValueError(f"Unknown tracker preset {name!r}; expected one of {tuple(presets.keys())}")
        kw = dict(presets[name])
        kw.update(overrides)
        return cls(**kw)


def _box_from_clicks(kps_512: np.ndarray, pad: float = 14.0) -> np.ndarray:
    x0, y0 = float(kps_512[:, 0].min()) - pad, float(kps_512[:, 1].min()) - pad
    x1, y1 = float(kps_512[:, 0].max()) + pad, float(kps_512[:, 1].max()) + pad
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hw, hh = max(0.5 * (x1 - x0), 8.0), max(0.5 * (y1 - y0), 6.0)
    return np.array(
        [max(0.0, cx - hw), max(0.0, cy - hh), min(512.0, cx + hw), min(512.0, cy + hh)],
        dtype=np.float32,
    )


def _disk_mask_128(kps_512: np.ndarray, radius_128: int = 2) -> np.ndarray:
    m = np.zeros((128, 128), dtype=np.float32)
    for x, y in kps_512:
        cv2.circle(
            m,
            (int(np.clip(round(float(x) * 0.25), 0, 127)), int(np.clip(round(float(y) * 0.25), 0, 127))),
            radius_128,
            1.0,
            -1,
        )
    return m


def _filter_tapir_inliers(pts_512: np.ndarray, conf: np.ndarray) -> np.ndarray:
    keep = (
        (conf >= 0.45)
        & (pts_512[:, 0] >= 0.0)
        & (pts_512[:, 0] <= 512.0)
        & (pts_512[:, 1] >= 0.0)
        & (pts_512[:, 1] <= 512.0)
    )
    idx = np.nonzero(keep)[0]
    if len(idx) >= 3:
        med = np.median(pts_512[idx], axis=0)
        dists = np.hypot(pts_512[idx, 0] - med[0], pts_512[idx, 1] - med[1])
        out = np.zeros_like(keep)
        out[idx[dists <= (2.5 * float(np.median(dists)) + 18.0)]] = True
        return out
    return keep


def _gaussian_prior_map(
    cx: float,
    cy: float,
    sigma: float,
    grid_hw: Tuple[int, int] = (64, 64),
    side: float = 512.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    gh, gw = int(grid_hw[0]), int(grid_hw[1])
    ys = (torch.arange(gh, dtype=torch.float32, device=device) + 0.5) * (side / gh)
    xs = (torch.arange(gw, dtype=torch.float32, device=device) + 0.5) * (side / gw)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    dist2 = (xx - float(cx)) ** 2 + (yy - float(cy)) ** 2
    prior = torch.exp(-0.5 * dist2 / (float(sigma) * float(sigma)))
    return prior.unsqueeze(0).unsqueeze(0)


def find_tapir_constellation_candidate(
    pts_xy: np.ndarray,
    vis_mask: np.ndarray,
    init_scale: float,
    min_pts: int = 3,
    side: float = 512.0,
) -> Optional[Tuple[float, float, int]]:
    """Find densest spatial cluster of visible TAPIR points consistent with ``init_scale``."""
    eff_min = max(1, int(min_pts))
    vis_pts = pts_xy[vis_mask]
    if vis_pts.shape[0] < eff_min:
        return None
    in_fov = (
        (vis_pts[:, 0] >= 0.0)
        & (vis_pts[:, 0] <= side)
        & (vis_pts[:, 1] >= 0.0)
        & (vis_pts[:, 1] <= side)
    )
    vis_pts = vis_pts[in_fov]
    if vis_pts.shape[0] < eff_min:
        return None

    if eff_min == 1 and vis_pts.shape[0] == 1:
        return float(vis_pts[0, 0]), float(vis_pts[0, 1]), 1

    radius = max(2.2 * float(init_scale), 28.0)
    best_inliers = None
    best_count = 0
    best_spread = 1e9
    for i in range(vis_pts.shape[0]):
        dists = np.linalg.norm(vis_pts - vis_pts[i], axis=1)
        inliers = vis_pts[dists <= radius]
        cnt = int(inliers.shape[0])
        if cnt < eff_min:
            continue
        spread = float(np.mean(np.linalg.norm(inliers - np.median(inliers, axis=0), axis=1)))
        if (cnt > best_count) or (cnt == best_count and spread < best_spread):
            best_count = cnt
            best_spread = spread
            best_inliers = inliers

    if best_inliers is None or best_count < eff_min:
        return None
    med = np.median(best_inliers, axis=0)
    return float(med[0]), float(med[1]), best_count


def _fuse_queries(
    model: TAPNativeMiniSAM,
    inst: InstanceState,
    qh0: torch.Tensor,
    ql0: torch.Tensor,
    fi: int,
    log_s: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    slots = inst.bank.get_slots()
    if not slots:
        return qh0, ql0
    sq_hi = torch.stack([s.q_hi.to(device) for s in slots], dim=0)
    sq_lo = torch.stack([s.q_lo.to(device) for s in slots], dim=0)
    qh_f, ql_f, _ = model.query_fusion(sq_hi, sq_lo, build_slot_meta(slots, fi, log_s, device))
    return qh_f.unsqueeze(0), ql_f.unsqueeze(0)


def _apply_suppress_boxes(mlogit: torch.Tensor, boxes: Sequence[np.ndarray]) -> torch.Tensor:
    if not boxes:
        return mlogit
    out = mlogit.clone()
    for sb in boxes:
        mx0 = max(0, int(np.floor(float(sb[0]) * 0.25)))
        mx1 = min(128, int(np.ceil(float(sb[2]) * 0.25)) + 1)
        my0 = max(0, int(np.floor(float(sb[1]) * 0.25)))
        my1 = min(128, int(np.ceil(float(sb[3]) * 0.25)) + 1)
        out[:, :, my0:my1, mx0:mx1] = out[:, :, my0:my1, mx0:mx1] - 12.0
    return out


def _read_rgb_512(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((512, 512, 3), dtype=np.uint8)
    if rgb.shape[:2] != (512, 512):
        rgb = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
    return rgb


def _assemble_multi_other_memory(
    model: TAPNativeMiniSAM,
    idx: int,
    insts: Sequence[InstanceState],
    pos_prompts: Sequence[torch.Tensor],
    neg_prompts: Sequence[torch.Tensor],
    fi: int,
    device: torch.device,
    include_others: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    inst = insts[idx]
    parts: List[torch.Tensor] = [pos_prompts[idx], neg_prompts[idx]]
    for sl in inst.bank.get_slots():
        dt = torch.tensor([float(max(0, fi - int(sl.frame_idx)))], dtype=torch.float32, device=device)
        app = sl.app_tokens.to(device).unsqueeze(0) if sl.app_tokens.ndim == 2 else sl.app_tokens.to(device)
        ls = torch.tensor([float(sl.log_s)], dtype=torch.float32, device=device)
        cf = torch.tensor([float(sl.conf)], dtype=torch.float32, device=device)
        parts.append(model.mini_sam.encode_memory_tokens(app, dt, ls, cf, is_self=True).squeeze(0))
    if include_others:
        for j, other in enumerate(insts):
            if j != idx and other.state != "TERMINATED":
                for sl in other.bank.get_slots()[:2]:
                    dt = torch.tensor([float(max(0, fi - int(sl.frame_idx)))], dtype=torch.float32, device=device)
                    app = sl.app_tokens.to(device).unsqueeze(0) if sl.app_tokens.ndim == 2 else sl.app_tokens.to(device)
                    ls = torch.tensor([float(sl.log_s)], dtype=torch.float32, device=device)
                    cf = torch.tensor([float(sl.conf)], dtype=torch.float32, device=device)
                    parts.append(model.mini_sam.encode_memory_tokens(app, dt, ls, cf, is_self=False).squeeze(0))
    mvec = torch.from_numpy(inst.kf.motion_vector(side=512.0)).float().to(device)
    parts.append(model.mini_sam.motion_proj(mvec.unsqueeze(0)))
    mem = torch.cat(parts, dim=0).unsqueeze(0)
    return mem, torch.zeros((1, mem.shape[1]), dtype=torch.bool, device=device)


@torch.no_grad()
def run_tracker_clip(
    frame_paths: Sequence[str],
    total_frames: int,
    inst_meta: Dict[Any, Dict[str, Any]],
    model: TAPNativeMiniSAM,
    runner: SharedTAPIRRunner,
    device: torch.device,
    config: Optional[TrackerConfig] = None,
    real_root: Optional[str] = None,
    win: Optional[str] = None,
    events_root: Optional[str] = None,
    events_path: Optional[str] = None,
    accel: Optional[AcceleratedBackend] = None,
    preloaded_frames: Optional[Sequence[Tuple[torch.Tensor, Optional[torch.Tensor]]]] = None,
) -> Dict[int, Dict[Any, Dict[str, Any]]]:
    """Run causal online multi-instance point tracking and segmentation on a clip."""
    cfg = config or TrackerConfig()
    active_ids = sorted(inst_meta.keys())
    if not active_ids or total_frames == 0:
        return {}
    N = len(active_ids)

    ev_mmap = None
    if preloaded_frames is None and model.mini_sam.use_events:
        ev_p = events_path
        if ev_p is None and frame_paths:
            fdir = os.path.dirname(os.path.abspath(frame_paths[0]))
            ev_p = resolve_real_events_path(
                events_root or real_root or os.path.dirname(os.path.dirname(fdir)),
                win or os.path.basename(fdir),
            )
        if ev_p is not None and os.path.isfile(ev_p):
            try:
                ev_mmap = np.load(ev_p, mmap_mode="r")
            except Exception:
                ev_mmap = None

    def _call_extract(rgb_in: torch.Tensor):
        return accel.extract_grids(rgb_in) if accel is not None else runner.extract_grids(rgb_in)

    def _call_assemble(loc_idx: int, v_insts: Sequence[InstanceState], v_pos: Sequence[torch.Tensor], v_neg: Sequence[torch.Tensor], f_idx: int, inc_others: bool):
        if accel is not None:
            return accel.assemble_memory(loc_idx, v_insts, v_pos, v_neg, f_idx, include_others=inc_others)
        return _assemble_multi_other_memory(model, loc_idx, v_insts, v_pos, v_neg, f_idx, device, include_others=inc_others)

    def _call_minisam(h_in: torch.Tensor, l_in: torch.Tensor, m_in: torch.Tensor, mk_in: torch.Tensor, ev_in: Optional[torch.Tensor], pm_in: torch.Tensor):
        if accel is not None:
            return accel.mini_sam(h_in, l_in, m_in, mk_in, ev_in, pm_in)
        return model.mini_sam(h_in, l_in, m_in, m_kf=mk_in, events=ev_in, mem_key_padding_mask=pm_in)

    def _call_modulate(g_in: Any, m_tap_in: torch.Tensor):
        if model.film is None:
            return g_in
        return accel.modulate_grids(g_in, m_tap_in) if accel is not None else model.film.modulate_grids(g_in, m_tap_in)

    def _call_tapir(g_in: Any, qh_in: torch.Tensor, ql_in: torch.Tensor, ctx_in: Any, sb32_in: Optional[torch.Tensor], bqf_in: Any):
        if accel is not None:
            return accel.step_tapir(g_in, qh_in, ql_in, ctx_in, soft_bias_32=sb32_in, base_query_features=bqf_in)
        return runner.step_tapir(g_in, qh_in, ql_in, ctx_in, soft_bias_32=sb32_in, base_query_features=bqf_in)

    def _call_post(h_in: torch.Tensor, m_in: torch.Tensor, p_in: torch.Tensor, o_in: torch.Tensor, e_in: torch.Tensor, v_in: torch.Tensor):
        if accel is not None:
            return accel.post_head(h_in, m_in, p_in, o_in, e_in, v_in)
        return model.post_head(h_in, m_in, p_in, o_in, e_in, v_in)

    instances: List[Optional[InstanceState]] = [None] * N
    pos_prompts: List[Optional[torch.Tensor]] = [None] * N
    neg_prompts: List[Optional[torch.Tensor]] = [None] * N
    base_qf_list: List[Any] = [None] * N
    n_lvls_list: List[int] = [2] * N
    q_hi0_list: List[Optional[torch.Tensor]] = [None] * N
    q_lo0_list: List[Optional[torch.Tensor]] = [None] * N
    click_rel_list: List[Optional[np.ndarray]] = [None] * N
    ref_wh_area: List[Tuple[float, float, float]] = [(24.0, 18.0, 8.0)] * N

    start_f = min(inst_meta[iid]["init_frame"] for iid in active_ids)
    trace: Dict[int, Dict[Any, Dict[str, Any]]] = {}

    for fi in range(start_f, total_frames):
        if preloaded_frames is not None:
            rgb_cpu, ev_cpu = preloaded_frames[fi]
            rgb_t = rgb_cpu.to(device, non_blocking=True)
            ev_t = ev_cpu.to(device, non_blocking=True) if (ev_cpu is not None and model.mini_sam.use_events) else None
        else:
            rgb = _read_rgb_512(frame_paths[fi])
            rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 127.5 - 1.0
            ev_t = (
                torch.from_numpy(load_events_frame(ev_mmap, fi, out_size=128)).unsqueeze(0).to(device)
                if model.mini_sam.use_events
                else None
            )
        grids_t, hires_t, lowres_t = _call_extract(rgb_t)
        trace[fi] = {}

        live_idx = [i for i, inst in enumerate(instances) if inst is not None and inst.state != "TERMINATED"]
        if live_idx:
            valid_insts = [instances[i] for i in live_idx]  # type: ignore[misc]
            valid_pos = [pos_prompts[i] for i in live_idx]  # type: ignore[misc]
            valid_neg = [neg_prompts[i] for i in live_idx]  # type: ignore[misc]

            if cfg.mask_first_mode:
                # ---------------------------------------------------------------
                # Independent Mask-First Rollout (`mask_first_indep` baseline)
                # ---------------------------------------------------------------
                for loc_i, g_i in enumerate(live_idx):
                    inst = instances[g_i]
                    assert inst is not None
                    iid, Q, prev_st = active_ids[g_i], int(inst.q0.shape[0]), inst.state  # type: ignore[union-attr]
                    inst.kf.predict()
                    m_kf = (
                        torch.zeros((1, 1, 64, 64), dtype=torch.float32, device=device)
                        if prev_st == "OCCLUDED"
                        else inst.kf.motion_prior_map((64, 64), side=512.0, device=device)
                    )
                    mem_tok, pad_m = _call_assemble(loc_i, valid_insts, valid_pos, valid_neg, fi, inc_others=False)
                    mlogit, vlogit = _call_minisam(hires_t, lowres_t, mem_tok, m_kf, ev_t, pad_m)
                    m_prob, v_prob = torch.sigmoid(mlogit), torch.sigmoid(vlogit)
                    v_score = float(v_prob.item())
                    ref_c = None if prev_st == "OCCLUDED" else (float(inst.kf.x[0]), float(inst.kf.x[1]))
                    clean_np = purify_mask_128(m_prob.squeeze().cpu().numpy(), side=512, thr=0.35, ref_xy=ref_c)
                    has_fg = float((clean_np >= 0.35).sum()) > 0
                    m_clean_t = torch.from_numpy(clean_np).unsqueeze(0).unsqueeze(0).to(device=device, dtype=m_prob.dtype)

                    if prev_st == "OCCLUDED" and v_score >= cfg.tau_vis and has_fg:
                        gb = box_from_mask(clean_np, side=512, thr=0.35)
                        if gb[2] > gb[0] and gb[3] > gb[1]:
                            inst.kf.start(
                                0.5 * (gb[0] + gb[2]),
                                0.5 * (gb[1] + gb[3]),
                                max(gb[2] - gb[0], 6.0),
                                max(gb[3] - gb[1], 6.0),
                            )

                    new_st = inst.update_lifecycle(
                        vis_score=v_score,
                        mask_prob=m_clean_t if has_fg else m_prob,
                        frame_idx=fi,
                        tau_vis=cfg.tau_vis,
                        tau_low=cfg.tau_low,
                        n_oov=cfg.n_oov,
                        n_max_occ=cfg.n_max_occ,
                    )
                    if inst.just_reacquired:
                        inst.tapir_ctx = init_causal_ctx(runner, Q, 1, n_lvls_list[g_i], device)
                        inst.just_reacquired = False

                    is_act = (new_st == "ACTIVE") and has_fg
                    m_tap = m_clean_t if is_act else m_prob
                    qh_in, ql_in = _fuse_queries(
                        model, inst, q_hi0_list[g_i], q_lo0_list[g_i], fi, mask_log_scale(m_tap), device  # type: ignore[arg-type]
                    )
                    sb32 = TAPNativeMiniSAM.mask_to_search_bias(m_tap, model.query_fusion.get_lam()) if is_act else None
                    s_grids = _call_modulate(grids_t, m_tap) if is_act else grids_t
                    p_xy, occ_l, exp_d, inst.tapir_ctx = _call_tapir(
                        s_grids, qh_in, ql_in, inst.tapir_ctx, sb32, base_qf_list[g_i]
                    )
                    p_ref, vis_cal_l = _call_post(hires_t, m_tap, p_xy, occ_l, exp_d, v_prob)
                    pts_np, cal_np = p_ref.squeeze(0).cpu().numpy(), torch.sigmoid(vis_cal_l).squeeze(0).cpu().numpy()

                    if is_act and v_score >= 0.55 and int((clean_np >= 0.35).sum()) >= 3:
                        quad = model.mini_sam.extract_quadrant_tokens(
                            lowres_t, F.interpolate(m_clean_t, size=(64, 64), mode="area"), raw=True
                        ).squeeze(0)
                        inst.bank.push(
                            fi,
                            quad,
                            sample_grid_features(hires_t, p_ref).squeeze(0),
                            sample_grid_features(lowres_t, p_ref).squeeze(0),
                            mask_log_scale(m_clean_t),
                            v_score,
                        )
                    pbox = (
                        box_from_mask(clean_np, side=512, thr=0.35, ref_xy=(float(inst.kf.x[0]), float(inst.kf.x[1])))
                        if is_act
                        else np.zeros((4,), dtype=np.float32)
                    )
                    trace[fi][iid] = {
                        "init": False,
                        "is_active": is_act,
                        "mask_128": clean_np if is_act else np.zeros((128, 128), dtype=np.float32),
                        "box_512": pbox,
                        "pts_512": pts_np,
                        "pts_vis": (cal_np >= 0.5) if is_act else np.zeros((Q,), dtype=bool),
                        "v_score": v_score,
                    }
            else:
                # ---------------------------------------------------------------
                # Canonical 3-Pillar Multi-Instance Pipeline (+ Pillar Ablations)
                # ---------------------------------------------------------------
                prev_st_m = {g_i: instances[g_i].state for g_i in live_idx}  # type: ignore[union-attr]
                prev_c_m = {g_i: (float(instances[g_i].kf.x[0]), float(instances[g_i].kf.x[1])) for g_i in live_idx}  # type: ignore[union-attr]
                prev_v_m = {g_i: (float(instances[g_i].kf.x[2]), float(instances[g_i].kf.x[3])) for g_i in live_idx}  # type: ignore[union-attr]
                kf_pred_m = {g_i: instances[g_i].kf.predict() for g_i in live_idx}  # type: ignore[union-attr]

                was_crossing = set()
                if cfg.use_soft_exclusion:
                    act_prev = [g_i for g_i in live_idx if prev_st_m[g_i] == "ACTIVE"]
                    for ia in range(len(act_prev)):
                        for ib in range(ia + 1, len(act_prev)):
                            ga, gb = act_prev[ia], act_prev[ib]
                            if instances_in_crossing_zone(
                                prev_c_m[ga][0], prev_c_m[ga][1], prev_c_m[gb][0], prev_c_m[gb][1], min_dist_px=48.0
                            ):
                                was_crossing.update([ga, gb])

                # Step 1a: Pre-mask BootsTAPIR point step
                tap_step: Dict[int, Dict[str, Any]] = {}
                for g_i in live_idx:
                    inst = instances[g_i]
                    assert inst is not None
                    if cfg.state_gated_relock and prev_st_m[g_i] == "OCCLUDED":
                        continue

                    Q = int(inst.q0.shape[0])  # type: ignore[union-attr]
                    qh_in, ql_in = _fuse_queries(
                        model,
                        inst,
                        q_hi0_list[g_i],  # type: ignore[arg-type]
                        q_lo0_list[g_i],  # type: ignore[arg-type]
                        fi,
                        float(np.log(max(kf_pred_m[g_i]["w"], 4.0))),
                        device,
                    )
                    use_prev = prev_st_m[g_i] == "ACTIVE" and inst.last_mask is not None and (g_i not in was_crossing)
                    sb32 = (
                        TAPNativeMiniSAM.mask_to_search_bias(inst.last_mask, model.query_fusion.get_lam(), eps=0.05)
                        if use_prev
                        else None
                    )
                    s_grids = _call_modulate(grids_t, inst.last_mask) if use_prev else grids_t
                    ctx_in = (
                        init_causal_ctx(runner, Q, 1, n_lvls_list[g_i], device)
                        if ((not use_prev) and prev_st_m[g_i] == "OCCLUDED" and inst.occ_streak >= 3)
                        else inst.tapir_ctx
                    )
                    p_xy_t, occ_l, exp_d, inst.tapir_ctx = _call_tapir(
                        s_grids, qh_in, ql_in, ctx_in, sb32, base_qf_list[g_i]
                    )
                    p_xy_np = p_xy_t.squeeze(0).cpu().numpy()
                    tap_c = ((1.0 - torch.sigmoid(occ_l.squeeze(0))) * (1.0 - torch.sigmoid(exp_d.squeeze(0)))).cpu().numpy()
                    in_m = _filter_tapir_inliers(p_xy_np, tap_c)
                    n_in = int(in_m.sum())
                    tap_step[g_i] = {
                        "p_xy_t": p_xy_t,
                        "p_xy_np": p_xy_np,
                        "occ_l": occ_l,
                        "exp_d": exp_d,
                        "tap_c": tap_c.copy(),
                        "in_mask": in_m,
                        "has_inliers": (n_in >= 2) or (n_in == 1 and float(tap_c[in_m].max()) >= 0.65),
                    }

                # Step 2a: Occupied-region exclusion from stably active competitors
                occ_terr: Dict[int, np.ndarray] = {}
                occ_core: Dict[int, np.ndarray] = {}
                if cfg.use_hard_guard:
                    for g_j in live_idx:
                        if g_j not in tap_step:
                            continue
                        ts_j = tap_step[g_j]
                        if prev_st_m[g_j] == "ACTIVE" and ts_j["has_inliers"]:
                            in_j = ts_j["in_mask"]
                            w_j = max(float(kf_pred_m[g_j]["w"]), 6.0)
                            h_j = max(float(kf_pred_m[g_j]["h"]), 5.0)
                            wj_in = ts_j["tap_c"][in_j]
                            c_pts_j = ts_j["p_xy_np"][in_j] - click_rel_list[g_j][in_j] * np.array([[w_j, h_j]], dtype=np.float32)  # type: ignore[index]
                            cx_j = float((c_pts_j[:, 0] * wj_in).sum() / float(wj_in.sum()))
                            cy_j = float((c_pts_j[:, 1] * wj_in).sum() / float(wj_in.sum()))
                            hx, hy = max(0.625 * w_j, 16.0), max(0.625 * h_j, 16.0)
                            occ_terr[g_j] = np.array([cx_j - hx, cy_j - hy, cx_j + hx, cy_j + hy], dtype=np.float32)
                            occ_core[g_j] = np.array(
                                [cx_j - 0.5 * w_j, cy_j - 0.5 * h_j, cx_j + 0.5 * w_j, cy_j + 0.5 * h_j],
                                dtype=np.float32,
                            )

                suppress_boxes: Dict[int, List[np.ndarray]] = {g_i: [] for g_i in live_idx}
                if cfg.use_hard_guard:
                    for g_i in live_idx:
                        if g_i not in tap_step:
                            for g_j, cbox_j in occ_core.items():
                                if g_j != g_i:
                                    suppress_boxes[g_i].append(cbox_j)
                            continue
                        ts_i = tap_step[g_i]
                        for g_j, obox_j in occ_terr.items():
                            if g_i == g_j:
                                continue
                            if prev_st_m[g_i] == "ACTIVE" and (g_i in was_crossing and g_j in was_crossing):
                                va, vb, pa, pb = prev_v_m[g_i], prev_v_m[g_j], prev_c_m[g_i], prev_c_m[g_j]
                                if (pb[0] - pa[0]) * (va[0] - vb[0]) + (pb[1] - pa[1]) * (va[1] - vb[1]) > 0.0 or (
                                    va[0] * vb[0] + va[1] * vb[1]
                                ) < 0.0:
                                    continue
                            pts_i = ts_i["p_xy_np"]
                            cbox = obox_j if prev_st_m[g_i] == "OCCLUDED" else occ_core[g_j]
                            inside_j = (
                                (pts_i[:, 0] >= cbox[0])
                                & (pts_i[:, 0] <= cbox[2])
                                & (pts_i[:, 1] >= cbox[1])
                                & (pts_i[:, 1] <= cbox[3])
                            )
                            out_in = ts_i["in_mask"] & (~inside_j)
                            n_out = int(out_in.sum())
                            if not ((n_out >= 2) or (n_out == 1 and float(ts_i["tap_c"][out_in].max()) >= 0.65)):
                                in_terr = (
                                    (pts_i[:, 0] >= obox_j[0])
                                    & (pts_i[:, 0] <= obox_j[2])
                                    & (pts_i[:, 1] >= obox_j[1])
                                    & (pts_i[:, 1] <= obox_j[3])
                                )
                                ts_i["tap_c"][in_terr if prev_st_m[g_i] == "OCCLUDED" else inside_j] = 0.0
                                suppress_boxes[g_i].append(obox_j)
                        in_i = _filter_tapir_inliers(ts_i["p_xy_np"], ts_i["tap_c"])
                        n_i = int(in_i.sum())
                        ts_i["in_mask"] = in_i
                        ts_i["has_inliers"] = (n_i >= 2) or (n_i == 1 and float(ts_i["tap_c"][in_i].max()) >= 0.65)

                # Step 1b + 2b: KF update -> MiniSAMHead (+ optional state-gated constellation relock) -> competitive softmax
                logits_list, vis_probs_list, vis_scores = [], [], []
                relock_tau_m: Dict[int, float] = {}
                for loc_i, g_i in enumerate(live_idx):
                    inst = instances[g_i]
                    assert inst is not None
                    Q = int(inst.q0.shape[0])  # type: ignore[union-attr]
                    ts_i = tap_step.get(g_i)
                    w_ref, h_ref, _ = ref_wh_area[g_i]
                    if cfg.use_point_first and ts_i is not None and ts_i["has_inliers"]:
                        in_b = ts_i["in_mask"]
                        w_in = ts_i["tap_c"][in_b]
                        wu = w_ref if prev_st_m[g_i] == "OCCLUDED" else max(float(kf_pred_m[g_i]["w"]), 6.0)
                        hu = h_ref if prev_st_m[g_i] == "OCCLUDED" else max(float(kf_pred_m[g_i]["h"]), 5.0)
                        c_est = ts_i["p_xy_np"][in_b] - click_rel_list[g_i][in_b] * np.array([[wu, hu]], dtype=np.float32)  # type: ignore[index]
                        cx_pt = float(np.clip((c_est[:, 0] * w_in).sum() / float(w_in.sum()), 0.0, 512.0))
                        cy_pt = float(np.clip((c_est[:, 1] * w_in).sum() / float(w_in.sum()), 0.0, 512.0))
                        if prev_st_m[g_i] == "OCCLUDED":
                            inst.kf.start(cx_pt, cy_pt, w_ref, h_ref)
                        else:
                            inst.kf.update(cx_pt, cy_pt, wu, conf=float(w_in.mean()))
                        m_kf = inst.kf.motion_prior_map((64, 64), side=512.0, device=device)
                    elif prev_st_m[g_i] == "ACTIVE":
                        m_kf = inst.kf.motion_prior_map((64, 64), side=512.0, device=device)
                    else:
                        m_kf = torch.zeros((1, 1, 64, 64), dtype=torch.float32, device=device)

                    mem_tok, pad_m = _call_assemble(
                        loc_i, valid_insts, valid_pos, valid_neg, fi, inc_others=cfg.use_soft_exclusion
                    )
                    mlogit, vlogit = _call_minisam(hires_t, lowres_t, mem_tok, m_kf, ev_t, pad_m)
                    mlogit = _apply_suppress_boxes(mlogit, suppress_boxes[g_i])
                    v_p = torch.sigmoid(vlogit)
                    v_sc = float(v_p.item())

                    if cfg.state_gated_relock and prev_st_m[g_i] == "OCCLUDED":
                        mp_raw = torch.sigmoid(mlogit)
                        eff_raw = min(v_sc, float(mp_raw.amax().item())) if suppress_boxes[g_i] else v_sc
                        clean_raw = purify_mask_128(mp_raw.squeeze().cpu().numpy(), side=512, thr=0.35, ref_xy=None)
                        if not (eff_raw >= cfg.tau_vis and int((clean_raw >= 0.35).sum()) >= 2):
                            fresh_ctx = init_causal_ctx(runner, Q, 1, n_lvls_list[g_i], device)
                            p_g, occ_g, exp_g, fresh_next_ctx = _call_tapir(
                                grids_t,
                                q_hi0_list[g_i],  # type: ignore[arg-type]
                                q_lo0_list[g_i],  # type: ignore[arg-type]
                                fresh_ctx,
                                None,
                                base_qf_list[g_i],
                            )
                            p_g_np = p_g.squeeze(0).cpu().numpy()
                            tap_cg = ((1.0 - torch.sigmoid(occ_g.squeeze(0))) * (1.0 - torch.sigmoid(exp_g.squeeze(0)))).cpu().numpy()
                            eff_min_pts = min(int(cfg.relock_min_pts), Q)
                            vis_g_mask = torch.sigmoid(occ_g).squeeze(0).cpu().numpy() < 0.5
                            if Q == 1:
                                vis_g_mask = vis_g_mask & (tap_cg >= 0.75)
                            cand_scale = max(w_ref, h_ref, 12.0)
                            cand = find_tapir_constellation_candidate(
                                p_g_np, vis_g_mask, init_scale=cand_scale, min_pts=eff_min_pts, side=512.0
                            )
                            relock_ok = False
                            if cand is not None:
                                cx_c, cy_c, _ = cand
                                sigma_c = min(max(0.9 * cand_scale, 14.0), 48.0)
                                m_kf_cand = _gaussian_prior_map(cx_c, cy_c, sigma_c, (64, 64), 512.0, device)
                                ml_c, vl_c = _call_minisam(
                                    hires_t, lowres_t, mem_tok, m_kf_cand, ev_t, pad_m
                                )
                                ml_c = _apply_suppress_boxes(ml_c, suppress_boxes[g_i])
                                mp_c = torch.sigmoid(ml_c)
                                vp_c = torch.sigmoid(vl_c)
                                vs_c = float(vp_c.item())
                                if suppress_boxes[g_i]:
                                    vs_c = min(vs_c, float(mp_c.amax().item()))
                                clean_c = purify_mask_128(mp_c.squeeze().cpu().numpy(), side=512, thr=0.35, ref_xy=(cx_c, cy_c))
                                fg_c = int((clean_c >= 0.35).sum())
                                if vs_c >= cfg.relock_tau_vis and fg_c >= 2:
                                    cbox = box_from_mask(clean_c, side=512, thr=0.35, ref_xy=(cx_c, cy_c))
                                    if cbox[2] > cbox[0] and cbox[3] > cbox[1]:
                                        mcx, mcy = 0.5 * (cbox[0] + cbox[2]), 0.5 * (cbox[1] + cbox[3])
                                        if math.hypot(mcx - cx_c, mcy - cy_c) <= max(2.5 * cand_scale, 40.0):
                                            inst.kf.start(mcx, mcy, max(cbox[2] - cbox[0], 6.0), max(cbox[3] - cbox[1], 5.0))
                                            mlogit, v_p, v_sc = ml_c, vp_c, vs_c
                                            relock_tau_m[g_i] = cfg.relock_tau_vis
                                            inst.tapir_ctx = fresh_next_ctx
                                            tap_step[g_i] = {
                                                "p_xy_t": p_g,
                                                "p_xy_np": p_g_np,
                                                "occ_l": occ_g,
                                                "exp_d": exp_g,
                                                "tap_c": tap_cg,
                                                "in_mask": _filter_tapir_inliers(p_g_np, tap_cg),
                                                "has_inliers": True,
                                            }
                                            relock_ok = True
                            if not relock_ok:
                                if inst.occ_streak >= 3:
                                    inst.tapir_ctx = fresh_next_ctx
                                tap_step[g_i] = {
                                    "p_xy_t": p_g,
                                    "p_xy_np": p_g_np,
                                    "occ_l": occ_g,
                                    "exp_d": exp_g,
                                    "tap_c": tap_cg,
                                    "in_mask": np.zeros((Q,), dtype=bool),
                                    "has_inliers": False,
                                }

                    logits_list.append(mlogit)
                    vis_probs_list.append(v_p)
                    vis_scores.append(v_sc)

                comp_probs = (
                    competitive_mask_softmax(logits_list)
                    if cfg.use_soft_exclusion
                    else [torch.sigmoid(lg) for lg in logits_list]
                )
                step_res: Dict[int, Dict[str, Any]] = {}
                for loc_i, g_i in enumerate(live_idx):
                    inst = instances[g_i]
                    assert inst is not None
                    Q = int(inst.q0.shape[0])  # type: ignore[union-attr]
                    m_prob, v_prob, v_score = comp_probs[loc_i], vis_probs_list[loc_i], vis_scores[loc_i]
                    if suppress_boxes[g_i]:
                        v_score = min(v_score, float(m_prob.amax().item()))

                    ts_i = tap_step.get(g_i)
                    pts_drive_kf = (cfg.use_point_first or (g_i in relock_tau_m)) and (ts_i is not None and ts_i["has_inliers"])
                    ref_c = (float(inst.kf.x[0]), float(inst.kf.x[1])) if (prev_st_m[g_i] == "ACTIVE" or pts_drive_kf) else None
                    clean_np = purify_mask_128(m_prob.squeeze().cpu().numpy(), side=512, thr=0.35, ref_xy=ref_c)
                    fg_px = int((clean_np >= 0.35).sum())
                    eff_vis = v_score if fg_px >= 2 else min(v_score, 0.15)
                    m_clean_t = torch.from_numpy(clean_np).unsqueeze(0).unsqueeze(0).to(device=device, dtype=m_prob.dtype)
                    tau_eff = relock_tau_m.get(g_i, cfg.tau_vis)

                    if prev_st_m[g_i] == "OCCLUDED" and (not pts_drive_kf) and eff_vis >= tau_eff and fg_px >= 2:
                        rb = box_from_mask(clean_np, side=512, thr=0.35)
                        if rb[2] > rb[0] and rb[3] > rb[1]:
                            inst.kf.start(
                                0.5 * (rb[0] + rb[2]),
                                0.5 * (rb[1] + rb[3]),
                                max(rb[2] - rb[0], 6.0),
                                max(rb[3] - rb[1], 5.0),
                            )

                    kf_x_bak, kf_P_bak = inst.kf.x.copy(), inst.kf.P.copy()
                    new_st = inst.update_lifecycle(
                        vis_score=eff_vis,
                        mask_prob=m_clean_t if fg_px >= 2 else torch.zeros_like(m_prob),
                        frame_idx=fi,
                        tau_vis=tau_eff,
                        tau_low=cfg.tau_low,
                        n_oov=cfg.n_oov,
                        n_max_occ=cfg.n_max_occ,
                    )
                    if inst.just_reacquired and (not pts_drive_kf):
                        inst.tapir_ctx = init_causal_ctx(runner, Q, 1, n_lvls_list[g_i], device)
                        inst.just_reacquired = False
                    elif g_i in relock_tau_m:
                        inst.just_reacquired = False

                    is_act = (new_st == "ACTIVE") and (fg_px >= 2)
                    pbox = (
                        box_from_mask(clean_np, side=512, thr=0.35, ref_xy=(float(inst.kf.x[0]), float(inst.kf.x[1])))
                        if is_act
                        else np.zeros((4,), dtype=np.float32)
                    )
                    if is_act and not (pbox[0] >= 6.0 and pbox[1] >= 6.0 and pbox[2] <= 506.0 and pbox[3] <= 506.0):
                        inst.kf.x, inst.kf.P = kf_x_bak, kf_P_bak

                    if ts_i is None:
                        m_tap = m_clean_t if is_act else m_prob
                        qh_in, ql_in = _fuse_queries(
                            model, inst, q_hi0_list[g_i], q_lo0_list[g_i], fi, mask_log_scale(m_tap), device  # type: ignore[arg-type]
                        )
                        sb32 = TAPNativeMiniSAM.mask_to_search_bias(m_clean_t, model.query_fusion.get_lam()) if is_act else None
                        s_grids = _call_modulate(grids_t, m_clean_t) if is_act else grids_t
                        p_xy_t, occ_l, exp_d, inst.tapir_ctx = _call_tapir(
                            s_grids,
                            qh_in,
                            ql_in,
                            init_causal_ctx(runner, Q, 1, n_lvls_list[g_i], device),
                            sb32,
                            base_qf_list[g_i],
                        )
                        tap_c = ((1.0 - torch.sigmoid(occ_l.squeeze(0))) * (1.0 - torch.sigmoid(exp_d.squeeze(0)))).cpu().numpy()
                        ts_i = {"p_xy_t": p_xy_t, "occ_l": occ_l, "exp_d": exp_d, "tap_c": tap_c}

                    p_ref, vis_cal_l = _call_post(
                        hires_t, m_clean_t if is_act else m_prob, ts_i["p_xy_t"], ts_i["occ_l"], ts_i["exp_d"], v_prob
                    )
                    pts_np, cal_np = p_ref.squeeze(0).cpu().numpy(), torch.sigmoid(vis_cal_l).squeeze(0).cpu().numpy()
                    pt_vis_f = 0.5 * ts_i["tap_c"] + 0.5 * cal_np
                    step_res[g_i] = {
                        "is_act": is_act,
                        "clean_np": clean_np,
                        "m_clean_t": m_clean_t,
                        "pbox": pbox,
                        "fg_px": fg_px,
                        "v_score": v_score,
                        "p_ref": p_ref,
                        "pts_np": pts_np,
                        "cal_np": cal_np,
                        "pt_vis_final": pt_vis_f,
                    }

                # Step 2c: Cross-instance box IoU collision suppression
                if cfg.use_hard_guard:
                    act_ranked = sorted(
                        [g_i for g_i in live_idx if step_res[g_i]["is_act"]],
                        key=lambda g_i: step_res[g_i]["v_score"] * float(step_res[g_i]["clean_np"].max()),
                        reverse=True,
                    )
                    kept_boxes: List[np.ndarray] = []
                    for g_i in act_ranked:
                        pb = step_res[g_i]["pbox"]
                        if any(box_iou_xyxy(pb, kb) > 0.08 for kb in kept_boxes):
                            step_res[g_i].update(
                                {
                                    "is_act": False,
                                    "clean_np": np.zeros((128, 128), dtype=np.float32),
                                    "pbox": np.zeros((4,), dtype=np.float32),
                                }
                            )
                            instances[g_i].state = "OCCLUDED"  # type: ignore[union-attr]
                            instances[g_i].last_mask = None  # type: ignore[union-attr]
                            instances[g_i].occ_streak += 1  # type: ignore[union-attr]
                        else:
                            kept_boxes.append(pb)

                # Step 3: Safe 3-condition memory write gate
                for g_i in live_idx:
                    inst, iid, sr = instances[g_i], active_ids[g_i], step_res[g_i]
                    assert inst is not None
                    Q, is_act = int(inst.q0.shape[0]), sr["is_act"]  # type: ignore[union-attr]
                    if is_act:
                        pb = sr["pbox"]
                        cx_i, cy_i = 0.5 * float(pb[0] + pb[2]), 0.5 * float(pb[1] + pb[3])
                        pad_i = np.array([pb[0] - 8.0, pb[1] - 8.0, pb[2] + 8.0, pb[3] + 8.0], dtype=np.float32)
                        no_overlap = True
                        for g_j in live_idx:
                            if g_j == g_i:
                                continue
                            if step_res[g_j]["is_act"]:
                                ob = step_res[g_j]["pbox"]
                                cx_j, cy_j = 0.5 * float(ob[0] + ob[2]), 0.5 * float(ob[1] + ob[3])
                                if (
                                    box_iou_xyxy(
                                        pad_i, np.array([ob[0] - 8.0, ob[1] - 8.0, ob[2] + 8.0, ob[3] + 8.0], dtype=np.float32)
                                    )
                                    > 0.0
                                ):
                                    no_overlap = False
                                    break
                            else:
                                cx_j, cy_j = float(instances[g_j].kf.x[0]), float(instances[g_j].kf.x[1])  # type: ignore[union-attr]
                            if instances_in_crossing_zone(cx_i, cy_i, cx_j, cy_j, min_dist_px=48.0):
                                no_overlap = False
                                break
                        top2_vis = float(np.sort(sr["pt_vis_final"])[-min(2, Q) :].mean())
                        scale_ratio = float(sr["fg_px"]) / max(ref_wh_area[g_i][2], 1.0)
                        no_border = (pb[0] >= 10.0) and (pb[1] >= 10.0) and (pb[2] <= 502.0) and (pb[3] <= 502.0)
                        scale_ok = 0.4 <= scale_ratio <= 2.5
                        high_conf_zoom = (
                            cfg.adaptive_zoom_gate
                            and (sr["v_score"] >= 0.70)
                            and (sr["fg_px"] >= 4)
                            and (top2_vis >= 0.65)
                            and no_overlap
                            and no_border
                        )
                        no_occ = (sr["v_score"] >= 0.55) and (sr["fg_px"] >= 4) and (top2_vis >= 0.45) and (scale_ok or high_conf_zoom)
                        write_ok = (no_overlap and no_occ and no_border) if cfg.use_mem_gate else (sr["v_score"] >= 0.55 and sr["fg_px"] >= 3)
                        if write_ok:
                            quad = model.mini_sam.extract_quadrant_tokens(
                                lowres_t, F.interpolate(sr["m_clean_t"], size=(64, 64), mode="area"), raw=True
                            ).squeeze(0)
                            inst.bank.push(
                                fi,
                                quad,
                                sample_grid_features(hires_t, sr["p_ref"]).squeeze(0),
                                sample_grid_features(lowres_t, sr["p_ref"]).squeeze(0),
                                mask_log_scale(sr["m_clean_t"]),
                                sr["v_score"],
                            )
                            wp, hp, ap = ref_wh_area[g_i]
                            ref_wh_area[g_i] = (
                                0.85 * wp + 0.15 * max(float(pb[2] - pb[0]), 6.0),
                                0.85 * hp + 0.15 * max(float(pb[3] - pb[1]), 5.0),
                                0.85 * ap + 0.15 * float(sr["fg_px"]),
                            )

                    trace[fi][iid] = {
                        "init": False,
                        "is_active": is_act,
                        "mask_128": sr["clean_np"] if is_act else np.zeros((128, 128), dtype=np.float32),
                        "box_512": sr["pbox"],
                        "pts_512": sr["pts_np"],
                        "pts_vis": (sr["cal_np"] >= 0.5) if is_act else np.zeros((Q,), dtype=bool),
                        "v_score": sr["v_score"],
                    }

        # Initialize new instances whose `init_frame == fi`
        new_idx = [i for i, iid in enumerate(active_ids) if instances[i] is None and inst_meta[iid]["init_frame"] == fi]
        if new_idx:
            init_logits, init_cache = [], []
            for g_i in new_idx:
                iid = active_ids[g_i]
                kps_np = np.asarray(inst_meta[iid]["init_points"], dtype=np.float32).reshape(-1, 2)
                Q, kps_t = int(kps_np.shape[0]), torch.from_numpy(kps_np).unsqueeze(0).to(device)
                base_qf, n_lvls = init_base_q_features(runner, rgb_t, kps_t, grids_t)
                q_hi, q_lo = sample_grid_features(hires_t, kps_t), sample_grid_features(lowres_t, kps_t)
                pos_tok = model.mini_sam.encode_prompt_tokens(q_lo, q_hi, is_pos=True, is_self=True).squeeze(0)
                neg_man = inst_meta[iid].get("neg_points")
                if neg_man is not None and len(neg_man) > 0:
                    neg_np = np.asarray(neg_man, dtype=np.float32).reshape(-1, 2)
                else:
                    other_c = []
                    if (not cfg.mask_first_mode) and cfg.use_soft_exclusion:
                        for o_i, oid in enumerate(active_ids):
                            if o_i != g_i and inst_meta[oid]["init_frame"] == fi:
                                other_c.append(np.asarray(inst_meta[oid]["init_points"], dtype=np.float32))
                            elif o_i != g_i and instances[o_i] is not None and instances[o_i].state == "ACTIVE":  # type: ignore[union-attr]
                                other_c.append(
                                    np.array([[float(instances[o_i].kf.x[0]), float(instances[o_i].kf.x[1])]], dtype=np.float32)  # type: ignore[union-attr]
                                )
                    neg_np = deterministic_click_only_negatives(
                        kps_np,
                        other_click_pts_list=other_c,
                        k_neg=4,
                        side=512.0,
                        adaptive_radius=cfg.adaptive_neg_radius,
                    )
                neg_t = torch.from_numpy(neg_np).unsqueeze(0).to(device)
                neg_tok = model.mini_sam.encode_prompt_tokens(
                    sample_grid_features(lowres_t, neg_t), sample_grid_features(hires_t, neg_t), is_pos=False, is_self=True
                ).squeeze(0)
                ibox = _box_from_clicks(kps_np, pad=14.0)
                cx0, cy0, w0, h0 = box_center_wh(torch.from_numpy(ibox))
                kf0 = KalmanTracker2D()
                kf0.start(cx0, cy0, w0, h0)
                mtok0 = model.mini_sam.motion_proj(torch.from_numpy(kf0.motion_vector(512.0)).float().to(device).unsqueeze(0))
                imem = torch.cat([pos_tok, neg_tok, mtok0], dim=0).unsqueeze(0)
                m0_l, v0_l = model.mini_sam(
                    hires_t,
                    lowres_t,
                    imem,
                    m_kf=kf0.motion_prior_map((64, 64), side=512.0, device=device),
                    events=ev_t,
                    mem_key_padding_mask=torch.zeros((1, imem.shape[1]), dtype=torch.bool, device=device),
                )
                init_logits.append(m0_l)
                init_cache.append(
                    {
                        "g_i": g_i,
                        "iid": iid,
                        "kps_np": kps_np,
                        "Q": Q,
                        "base_qf": base_qf,
                        "n_lvls": n_lvls,
                        "q_hi": q_hi,
                        "q_lo": q_lo,
                        "pos_tok": pos_tok,
                        "neg_tok": neg_tok,
                        "ibox": ibox,
                        "cx0": cx0,
                        "cy0": cy0,
                        "v0": float(torch.sigmoid(v0_l).item()),
                    }
                )

            init_probs = (
                competitive_mask_softmax(init_logits)
                if ((not cfg.mask_first_mode) and cfg.use_soft_exclusion and len(init_logits) > 1)
                else [torch.sigmoid(ml) for ml in init_logits]
            )
            for k_idx, ic in enumerate(init_cache):
                g_i, iid, kps_np, Q = ic["g_i"], ic["iid"], ic["kps_np"], ic["Q"]
                m0_np = purify_mask_128(init_probs[k_idx].squeeze().cpu().numpy(), side=512, thr=0.35, ref_xy=(ic["cx0"], ic["cy0"]))
                init_m_np = m0_np if float((m0_np >= 0.35).sum()) >= 2.0 else _disk_mask_128(kps_np, radius_128=2)
                pbox0 = (
                    box_from_mask(m0_np, side=512, thr=0.35, ref_xy=(ic["cx0"], ic["cy0"]))
                    if float((m0_np >= 0.35).sum()) >= 2.0
                    else ic["ibox"]
                )
                pcx, pcy, pw, ph = box_center_wh(torch.from_numpy(pbox0))
                pw, ph = max(float(pw), 6.0), max(float(ph), 5.0)
                kf = KalmanTracker2D()
                kf.start(pcx, pcy, pw, ph)
                init_m_t = torch.from_numpy(init_m_np).unsqueeze(0).unsqueeze(0).to(device)
                quad0 = model.mini_sam.extract_quadrant_tokens(lowres_t, F.interpolate(init_m_t, size=(64, 64), mode="area"), raw=True).squeeze(0)
                bank = MultiScaleMemoryBank(k_short=4, s_short=1, k_mid=4, s_mid=8)
                bank.set_anchor(fi, quad0, ic["q_hi"].squeeze(0), ic["q_lo"].squeeze(0), mask_log_scale(init_m_t), 1.0)
                ctx0 = init_causal_ctx(runner, Q, 1, ic["n_lvls"], device)
                _, _, _, ctx0 = runner.step_tapir(grids_t, ic["q_hi"], ic["q_lo"], ctx0, base_query_features=ic["base_qf"])
                inst_obj = InstanceState(inst_id=iid, state="ACTIVE", bank=bank, kf=kf, tapir_ctx=ctx0, q0=kps_np)
                inst_obj.last_mask = init_m_t.detach()
                instances[g_i], pos_prompts[g_i], neg_prompts[g_i] = inst_obj, ic["pos_tok"], ic["neg_tok"]
                base_qf_list[g_i], n_lvls_list[g_i], q_hi0_list[g_i], q_lo0_list[g_i] = ic["base_qf"], ic["n_lvls"], ic["q_hi"], ic["q_lo"]
                click_rel_list[g_i] = np.stack([(kps_np[:, 0] - pcx) / pw, (kps_np[:, 1] - pcy) / ph], axis=-1).astype(np.float32)
                ref_wh_area[g_i] = (pw, ph, float(max((init_m_np >= 0.35).sum(), 4)))
                trace[fi][iid] = {
                    "init": True,
                    "is_active": True,
                    "mask_128": init_m_np,
                    "box_512": pbox0,
                    "pts_512": kps_np.copy(),
                    "pts_vis": np.ones((Q,), dtype=bool),
                    "v_score": ic["v0"],
                }

    return trace


def _box_around_visible_points(pts_512: np.ndarray, vis: np.ndarray, half_wh: Tuple[float, float]) -> np.ndarray:
    ok = pts_512[vis]
    if len(ok) == 0:
        return np.zeros((4,), dtype=np.float32)
    cx, cy = float(ok[:, 0].mean()), float(ok[:, 1].mean())
    hw, hh = float(half_wh[0]), float(half_wh[1])
    x0 = float(np.clip(min(ok[:, 0].min() - 6.0, cx - hw), 0.0, 511.0))
    y0 = float(np.clip(min(ok[:, 1].min() - 6.0, cy - hh), 0.0, 511.0))
    x1 = float(np.clip(max(ok[:, 0].max() + 6.0, cx + hw), x0 + 4.0, 512.0))
    y1 = float(np.clip(max(ok[:, 1].max() + 6.0, cy + hh), y0 + 4.0, 512.0))
    return np.array([x0, y0, x1, y1], dtype=np.float32)


@torch.no_grad()
def run_bare_tapir_clip(
    frame_paths: Sequence[str],
    total_frames: int,
    inst_meta: Dict[Any, Dict[str, Any]],
    runner: SharedTAPIRRunner,
    device: torch.device,
) -> Dict[int, Dict[Any, Dict[str, Any]]]:
    """Frozen causal BootsTAPIR baseline without Mini-SAM mask guidance or PostHead."""
    active_ids = sorted(inst_meta.keys())
    if not active_ids or total_frames == 0:
        return {}

    states: Dict[Any, Dict[str, Any]] = {}
    start_f = min(inst_meta[iid]["init_frame"] for iid in active_ids)
    trace: Dict[int, Dict[Any, Dict[str, Any]]] = {}

    for fi in range(start_f, total_frames):
        rgb = _read_rgb_512(frame_paths[fi])
        rgb_t = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 127.5 - 1.0
        grids_t, hires_t, lowres_t = runner.extract_grids(rgb_t)
        trace[fi] = {}

        for iid in list(states.keys()):
            st = states[iid]
            p_xy, occ_l, exp_d, st["ctx"] = runner.step_tapir(
                grids_t,
                st["q_hi"],
                st["q_lo"],
                st["ctx"],
                base_query_features=st["base_qf"],
            )
            pts_np = p_xy.squeeze(0).cpu().numpy()
            v_prob = (
                (1.0 - torch.sigmoid(occ_l.squeeze(0))) * (1.0 - torch.sigmoid(exp_d.squeeze(0)))
            ).cpu().numpy()
            vis_np = v_prob > 0.5
            is_act = bool(vis_np.any())
            pbox = _box_around_visible_points(pts_np, vis_np, st["half_wh"]) if is_act else np.zeros((4,), dtype=np.float32)
            trace[fi][iid] = {
                "init": False,
                "is_active": is_act,
                "mask_128": None,
                "box_512": pbox,
                "pts_512": pts_np,
                "pts_vis": vis_np,
                "v_score": 1.0 if is_act else 0.0,
            }

        for iid in active_ids:
            if iid not in states and inst_meta[iid]["init_frame"] == fi:
                kps_np = np.asarray(inst_meta[iid]["init_points"], dtype=np.float32).reshape(-1, 2)
                Q = int(kps_np.shape[0])
                kps_t = torch.from_numpy(kps_np).unsqueeze(0).to(device)
                base_qf, n_lvls = init_base_q_features(runner, rgb_t, kps_t, grids_t)
                q_hi = sample_grid_features(hires_t, kps_t)
                q_lo = sample_grid_features(lowres_t, kps_t)
                ctx = init_causal_ctx(runner, Q, 1, n_lvls, device)
                _, _, _, ctx = runner.step_tapir(grids_t, q_hi, q_lo, ctx, base_query_features=base_qf)
                span_x = max(float(np.ptp(kps_np[:, 0])) * 0.75, 12.0)
                span_y = max(float(np.ptp(kps_np[:, 1])) * 0.75, 8.0)
                half_wh = (span_x, span_y)
                ibox = _box_around_visible_points(kps_np, np.ones((Q,), dtype=bool), half_wh)
                states[iid] = {
                    "base_qf": base_qf,
                    "q_hi": q_hi,
                    "q_lo": q_lo,
                    "ctx": ctx,
                    "half_wh": half_wh,
                }
                trace[fi][iid] = {
                    "init": True,
                    "is_active": True,
                    "mask_128": None,
                    "box_512": ibox,
                    "pts_512": kps_np.copy(),
                    "pts_vis": np.ones((Q,), dtype=bool),
                    "v_score": 1.0,
                }

    return trace

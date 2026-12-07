"""Strict evaluation protocol and click-only negative prompt sampling.

Pure Python stdlib + NumPy implementation (zero ``cv2`` / ``torch`` dependency):
1. Out-of-view / occluded frame accountability (``gt_vis == False``): active
   predictions on occluded/OOV frames count as ``IDFP`` in ``strict_idf1_50``,
   ``box_idf1_50``, and ``pt_idf1``, and as ``J_FP`` in ``joint_clip_strict_acc``.
2. Anti-trivial empty predictor guarantee via Ristani et al. (ECCV 2016) ``IDF1``
   and sequence-level Joint Jaccard ``J_TP / (|F_vis| + J_FP)``.
3. Strict ``IoU >= 0.50`` on both mask and tight full-foreground bounding box,
   with 8-connected-component speckle bloat checking (``cc_box_bloat <= 1.5``).
4. Zero-dilation point evaluation (``tol_128 = 0``) with Voronoi other-target
   priority to catch point-level ID swaps.
5. Click-only negative prompt ring sampling (default ``[42, 96]`` px paper protocol,
   with optional ``adaptive_radius=True`` scaling for close-up targets).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Basic Geometry & Mask Utilities
# ---------------------------------------------------------------------------


def clip_group_row(win: str) -> str:
    """Map sequence name to one of three scene groups: ``single``, ``dualdiff``, ``dualclutter``."""
    if win.startswith("dualdiff_"):
        return "dualdiff"
    if win.startswith("dualclutter_"):
        return "dualclutter"
    return "single"


def is_valid_box_xyxy(box: Optional[np.ndarray]) -> bool:
    """Return True iff ``box`` is a finite 4-element ``[x0, y0, x1, y1]`` with positive area."""
    if box is None:
        return False
    arr = np.asarray(box, dtype=np.float64).reshape(-1)
    if arr.size < 4 or not np.all(np.isfinite(arr[:4])):
        return False
    return bool(arr[2] > arr[0] and arr[3] > arr[1])


def box_area_xyxy(box: Optional[np.ndarray]) -> float:
    if not is_valid_box_xyxy(box):
        return 0.0
    x0, y0, x1, y1 = [float(v) for v in np.asarray(box).reshape(-1)[:4]]
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def box_intersection_xyxy(box_a: Optional[np.ndarray], box_b: Optional[np.ndarray]) -> float:
    if not (is_valid_box_xyxy(box_a) and is_valid_box_xyxy(box_b)):
        return 0.0
    ax0, ay0, ax1, ay1 = [float(v) for v in np.asarray(box_a).reshape(-1)[:4]]
    bx0, by0, bx1, by1 = [float(v) for v in np.asarray(box_b).reshape(-1)[:4]]
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    return max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)


def box_iou_xyxy(box_a: Optional[np.ndarray], box_b: Optional[np.ndarray]) -> float:
    """Compute axis-aligned IoU between two ``[x0, y0, x1, y1]`` boxes."""
    if not (is_valid_box_xyxy(box_a) and is_valid_box_xyxy(box_b)):
        return 0.0
    area_a = box_area_xyxy(box_a)
    area_b = box_area_xyxy(box_b)
    if area_a <= 0.0 or area_b <= 0.0:
        return 0.0
    inter = box_intersection_xyxy(box_a, box_b)
    union = area_a + area_b - inter
    return float(inter / union) if union > 1e-6 else 0.0


def point_to_box_dist(px: float, py: float, box: Optional[np.ndarray]) -> float:
    """Euclidean distance from ``(px, py)`` to rectangle ``[x0, y0, x1, y1]`` (``0.0`` if inside)."""
    if not is_valid_box_xyxy(box):
        return float("inf")
    x0, y0, x1, y1 = [float(v) for v in np.asarray(box).reshape(-1)[:4]]
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return float(np.hypot(dx, dy))


def box_max_side(box: Optional[np.ndarray]) -> float:
    if not is_valid_box_xyxy(box):
        return 0.0
    x0, y0, x1, y1 = [float(v) for v in np.asarray(box).reshape(-1)[:4]]
    return float(max(x1 - x0, y1 - y0))


def tight_box_from_mask_128(
    mask_128: Optional[np.ndarray],
    side: float = 512.0,
    thr: float = 0.35,
) -> np.ndarray:
    """Compute tight full-foreground ``[x0, y0, x1, y1]`` in ``side`` coords over pixels ``>= thr``."""
    if mask_128 is None:
        return np.zeros(4, dtype=np.float32)
    ys, xs = np.nonzero(np.asarray(mask_128) >= thr)
    if len(ys) == 0:
        return np.zeros(4, dtype=np.float32)
    h, w = mask_128.shape[:2]
    sx = float(side) / float(w)
    sy = float(side) / float(h)
    return np.array(
        [
            float(xs.min()) * sx,
            float(ys.min()) * sy,
            float(xs.max() + 1) * sx,
            float(ys.max() + 1) * sy,
        ],
        dtype=np.float32,
    )


def mask_iou_128(
    pred_prob_128: Optional[np.ndarray],
    gt_mask_128: Optional[np.ndarray],
    pred_thr: float = 0.35,
    gt_thr: float = 0.25,
) -> float:
    """Pixel IoU on ``128x128`` grid (``pred >= pred_thr`` vs ``gt >= gt_thr``)."""
    if pred_prob_128 is None or gt_mask_128 is None:
        return 0.0
    p = np.asarray(pred_prob_128) >= pred_thr
    g = np.asarray(gt_mask_128) >= gt_thr
    inter = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())
    return float(inter / union) if union > 0 else 0.0


def target_centroid_512(
    gt_mask_128: Optional[np.ndarray],
    gt_box_512: Optional[np.ndarray],
    side: float = 512.0,
    gt_thr: float = 0.25,
) -> Optional[Tuple[float, float]]:
    """Compute target GT centroid ``(cx, cy)`` in ``512x512`` coordinates."""
    if is_valid_box_xyxy(gt_box_512):
        if gt_mask_128 is not None:
            m = np.asarray(gt_mask_128, dtype=np.float32)
            fg = m >= gt_thr
            if int(fg.sum()) >= 4:
                ys, xs = np.nonzero(fg)
                w = m[ys, xs].astype(np.float64)
                w_sum = float(w.sum())
                sx = float(side) / float(m.shape[1])
                sy = float(side) / float(m.shape[0])
                if w_sum > 1e-6:
                    cx = float(((xs + 0.5) * w).sum() / w_sum) * sx
                    cy = float(((ys + 0.5) * w).sum() / w_sum) * sy
                    return (cx, cy)
        b = np.asarray(gt_box_512).reshape(-1)
        return (0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3])))

    if gt_mask_128 is not None:
        m = np.asarray(gt_mask_128, dtype=np.float32)
        ys, xs = np.nonzero(m >= gt_thr)
        if len(ys) > 0:
            sx = float(side) / float(m.shape[1])
            sy = float(side) / float(m.shape[0])
            return (float((xs + 0.5).mean()) * sx, float((ys + 0.5).mean()) * sy)
    return None


def connected_components_8_128(
    fg_128: np.ndarray,
) -> Tuple[int, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
    """Pure stdlib + NumPy 8-connected components on a 2D boolean mask."""
    fg = np.asarray(fg_128, dtype=bool)
    h, w = fg.shape[:2]
    labels = np.zeros((h, w), dtype=np.int32)
    ys_all, xs_all = np.nonzero(fg)
    if len(ys_all) == 0:
        return 0, labels, []
    if len(ys_all) == 1:
        y0, x0 = int(ys_all[0]), int(xs_all[0])
        labels[y0, x0] = 1
        return 1, labels, [(ys_all.astype(np.int32), xs_all.astype(np.int32))]

    fg_list = fg.tolist()
    visited = [[False] * w for _ in range(h)]
    comps: List[Tuple[np.ndarray, np.ndarray]] = []
    cid = 0

    for sy, sx in zip(ys_all.tolist(), xs_all.tolist()):
        if visited[sy][sx]:
            continue
        cid += 1
        visited[sy][sx] = True
        q = deque([(sy, sx)])
        cy_list = [sy]
        cx_list = [sx]
        while q:
            y, x = q.popleft()
            y_min = y - 1 if y > 0 else 0
            y_max = y + 1 if y + 1 < h else h - 1
            x_min = x - 1 if x > 0 else 0
            x_max = x + 1 if x + 1 < w else w - 1
            for ny in range(y_min, y_max + 1):
                row_fg = fg_list[ny]
                row_vis = visited[ny]
                for nx in range(x_min, x_max + 1):
                    if row_fg[nx] and not row_vis[nx]:
                        row_vis[nx] = True
                        q.append((ny, nx))
                        cy_list.append(ny)
                        cx_list.append(nx)
        cy_arr = np.asarray(cy_list, dtype=np.int32)
        cx_arr = np.asarray(cx_list, dtype=np.int32)
        labels[cy_arr, cx_arr] = cid
        comps.append((cy_arr, cx_arr))

    return cid, labels, comps


@dataclass
class MaskPurityStats:
    """Foreground purity, connected-component structure, and energy loci of a ``128x128`` mask."""

    fg_pixels: int
    num_cc: int
    full_box_512: np.ndarray
    main_cc_box_512: np.ndarray
    main_cc_mask_128: np.ndarray
    cc_box_bloat_ratio: float
    main_cc_pixel_share: float
    main_cc_centroid_512: Optional[Tuple[float, float]]
    peak_centroid_512: Optional[Tuple[float, float]]


def analyze_mask_purity_128(
    pred_prob_128: np.ndarray,
    pred_thr: float = 0.35,
    side: float = 512.0,
) -> MaskPurityStats:
    """Compute full-foreground box, 8-CC bloat ratio, dominant CC, and peak-energy centroid."""
    prob = np.asarray(pred_prob_128, dtype=np.float32)
    fg = prob >= pred_thr
    fg_pixels = int(fg.sum())
    if fg_pixels == 0:
        zbox = np.zeros(4, dtype=np.float32)
        zmask = np.zeros_like(prob, dtype=np.float32)
        return MaskPurityStats(
            fg_pixels=0,
            num_cc=0,
            full_box_512=zbox,
            main_cc_box_512=zbox,
            main_cc_mask_128=zmask,
            cc_box_bloat_ratio=1.0,
            main_cc_pixel_share=1.0,
            main_cc_centroid_512=None,
            peak_centroid_512=None,
        )

    h, w = prob.shape[:2]
    sx = float(side) / float(w)
    sy = float(side) / float(h)
    full_box = tight_box_from_mask_128(prob, side=side, thr=pred_thr)
    num_cc, _, comps = connected_components_8_128(fg)

    best_idx = 0
    best_mass = -1.0
    for idx, (cys, cxs) in enumerate(comps):
        mass = float(prob[cys, cxs].sum())
        if mass > best_mass:
            best_mass = mass
            best_idx = idx

    mc_ys, mc_xs = comps[best_idx]
    mc_mask = np.zeros_like(prob, dtype=np.float32)
    mc_mask[mc_ys, mc_xs] = prob[mc_ys, mc_xs]
    mc_box = np.array(
        [
            float(mc_xs.min()) * sx,
            float(mc_ys.min()) * sy,
            float(mc_xs.max() + 1) * sx,
            float(mc_ys.max() + 1) * sy,
        ],
        dtype=np.float32,
    )
    mc_w = prob[mc_ys, mc_xs].astype(np.float64)
    mc_wsum = max(float(mc_w.sum()), 1e-6)
    mc_cx = float(((mc_xs + 0.5) * mc_w).sum() / mc_wsum) * sx
    mc_cy = float(((mc_ys + 0.5) * mc_w).sum() / mc_wsum) * sy

    full_area = box_area_xyxy(full_box)
    mc_area = max(box_area_xyxy(mc_box), 1.0)
    bloat_ratio = float(full_area / mc_area) if num_cc >= 2 else 1.0
    pixel_share = float(len(mc_ys) / float(fg_pixels))

    f_ys, f_xs = np.nonzero(fg)
    f_vals = prob[f_ys, f_xs].astype(np.float64)
    k_top = max(1, int(np.ceil(0.25 * len(f_vals))))
    top_idx = np.argsort(f_vals)[-k_top:]
    top_w = f_vals[top_idx]
    top_wsum = max(float(top_w.sum()), 1e-6)
    pk_cx = float(((f_xs[top_idx] + 0.5) * top_w).sum() / top_wsum) * sx
    pk_cy = float(((f_ys[top_idx] + 0.5) * top_w).sum() / top_wsum) * sy

    return MaskPurityStats(
        fg_pixels=fg_pixels,
        num_cc=num_cc,
        full_box_512=full_box,
        main_cc_box_512=mc_box,
        main_cc_mask_128=mc_mask,
        cc_box_bloat_ratio=bloat_ratio,
        main_cc_pixel_share=pixel_share,
        main_cc_centroid_512=(mc_cx, mc_cy),
        peak_centroid_512=(pk_cx, pk_cy),
    )


def strict_point_in_target(
    px_512: float,
    py_512: float,
    gt_mask_128: Optional[np.ndarray],
    gt_box_512: Optional[np.ndarray] = None,
    side: float = 512.0,
    gt_thr: float = 0.25,
) -> bool:
    """Zero-dilation (``tol_128 == 0``) point containment test."""
    if not (np.isfinite(px_512) and np.isfinite(py_512)):
        return False
    if px_512 < 0.0 or px_512 >= side or py_512 < 0.0 or py_512 >= side:
        return False

    in_mask_cell = False
    fg_cells = 0
    if gt_mask_128 is not None:
        m = np.asarray(gt_mask_128)
        h, w = m.shape[:2]
        gx = min(max(int(px_512 * (float(w) / float(side))), 0), w - 1)
        gy = min(max(int(py_512 * (float(h) / float(side))), 0), h - 1)
        fg_cells = int((m >= gt_thr).sum())
        in_mask_cell = bool(m[gy, gx] >= gt_thr)
        if in_mask_cell and is_valid_box_xyxy(gt_box_512):
            x0, y0, x1, y1 = [float(v) for v in np.asarray(gt_box_512).reshape(-1)[:4]]
            if max(x1 - x0, y1 - y0) <= 16.0:
                if not (x0 <= px_512 <= x1 and y0 <= py_512 <= y1):
                    in_mask_cell = False

    if in_mask_cell:
        return True

    if fg_cells < 4 and is_valid_box_xyxy(gt_box_512):
        x0, y0, x1, y1 = [float(v) for v in np.asarray(gt_box_512).reshape(-1)[:4]]
        return bool(x0 <= px_512 <= x1 and y0 <= py_512 <= y1)

    return False


def classify_point_against_instances(
    px_512: float,
    py_512: float,
    gt_mask_self: Optional[np.ndarray],
    gt_box_self: Optional[np.ndarray],
    other_gt_masks: Sequence[np.ndarray],
    other_gt_boxes: Sequence[np.ndarray],
    side: float = 512.0,
    gt_thr: float = 0.25,
) -> Tuple[bool, bool]:
    """Classify a visible predicted point as ``(strict_on_self, wrong_id_other)``."""
    if not (np.isfinite(px_512) and np.isfinite(py_512)):
        return False, False
    if px_512 < 0.0 or px_512 >= side or py_512 < 0.0 or py_512 >= side:
        return False, False

    c_self = target_centroid_512(gt_mask_self, gt_box_self, side=side, gt_thr=gt_thr)
    d_self = float(np.hypot(px_512 - c_self[0], py_512 - c_self[1])) if c_self is not None else float("inf")

    n_other = max(len(other_gt_masks), len(other_gt_boxes))
    closer_to_any_other = False
    for i in range(n_other):
        om = other_gt_masks[i] if i < len(other_gt_masks) else None
        ob = other_gt_boxes[i] if i < len(other_gt_boxes) else None
        if ob is None and om is not None:
            ob = tight_box_from_mask_128(om, side=side, thr=gt_thr)

        if strict_point_in_target(px_512, py_512, om, ob, side=side, gt_thr=gt_thr):
            return False, True

        c_o = target_centroid_512(om, ob, side=side, gt_thr=gt_thr)
        if c_o is not None:
            d_o = float(np.hypot(px_512 - c_o[0], py_512 - c_o[1]))
            if d_o < d_self:
                closer_to_any_other = True
                prox_r = max(6.0, 0.75 * box_max_side(ob))
                if point_to_box_dist(px_512, py_512, ob) <= prox_r:
                    return False, True

    if closer_to_any_other:
        return False, False

    on_self = strict_point_in_target(px_512, py_512, gt_mask_self, gt_box_self, side=side, gt_thr=gt_thr)
    return on_self, False


def _locus_swapped_to_other(
    locus_xy: Optional[Tuple[float, float]],
    c_self: Optional[Tuple[float, float]],
    other_gt_masks: Sequence[np.ndarray],
    other_gt_boxes: Sequence[np.ndarray],
    side: float = 512.0,
    gt_thr: float = 0.25,
) -> bool:
    if locus_xy is None:
        return False
    lx, ly = float(locus_xy[0]), float(locus_xy[1])
    d_self = float(np.hypot(lx - c_self[0], ly - c_self[1])) if c_self is not None else float("inf")
    n_other = max(len(other_gt_masks), len(other_gt_boxes))
    for i in range(n_other):
        om = other_gt_masks[i] if i < len(other_gt_masks) else None
        ob = other_gt_boxes[i] if i < len(other_gt_boxes) else None
        if ob is None and om is not None:
            ob = tight_box_from_mask_128(om, side=side, thr=gt_thr)
        if strict_point_in_target(lx, ly, om, ob, side=side, gt_thr=gt_thr):
            return True
        c_o = target_centroid_512(om, ob, side=side, gt_thr=gt_thr)
        if c_o is not None:
            d_o = float(np.hypot(lx - c_o[0], ly - c_o[1]))
            prox_r = max(8.0, 0.75 * box_max_side(ob))
            if d_o < d_self and point_to_box_dist(lx, ly, ob) <= prox_r:
                return True
    return False


def detect_mask_ab_swap(
    pred_mask_128: np.ndarray,
    purity: MaskPurityStats,
    gt_mask_self: Optional[np.ndarray],
    gt_box_self: Optional[np.ndarray],
    other_gt_masks: Sequence[np.ndarray],
    other_gt_boxes: Sequence[np.ndarray],
    pred_thr: float = 0.35,
    gt_thr: float = 0.25,
    side: float = 512.0,
) -> bool:
    """Speckle-proof mask ID swap detector."""
    n_other = max(len(other_gt_masks), len(other_gt_boxes))
    if purity.fg_pixels == 0 or n_other == 0:
        return False

    p_bin = np.asarray(pred_mask_128) >= pred_thr
    g_self = np.asarray(gt_mask_self) >= gt_thr if gt_mask_self is not None else np.zeros_like(p_bin, dtype=bool)
    self_cells = int(g_self.sum())
    inter_self = int(np.logical_and(p_bin, g_self).sum())
    cov_self = float(inter_self / max(1, self_cells)) if self_cells > 0 else 0.0
    mc_miou_self = (
        mask_iou_128(purity.main_cc_mask_128, gt_mask_self, pred_thr=pred_thr, gt_thr=gt_thr)
        if self_cells > 0
        else 0.0
    )

    for i in range(n_other):
        om = other_gt_masks[i] if i < len(other_gt_masks) else None
        if om is not None:
            g_o = np.asarray(om) >= gt_thr
            o_cells = int(g_o.sum())
            if o_cells > 0:
                inter_o = int(np.logical_and(p_bin, g_o).sum())
                cov_o = float(inter_o / float(o_cells))
                if inter_o > inter_self and (cov_o >= 0.25 or (cov_o >= 0.15 and cov_self < 0.15)):
                    return True
                mc_miou_o = mask_iou_128(purity.main_cc_mask_128, om, pred_thr=pred_thr, gt_thr=gt_thr)
                if mc_miou_o >= 0.15 and mc_miou_o > mc_miou_self:
                    return True

    c_self = target_centroid_512(gt_mask_self, gt_box_self, side=side, gt_thr=gt_thr)
    if _locus_swapped_to_other(
        purity.main_cc_centroid_512, c_self, other_gt_masks, other_gt_boxes, side=side, gt_thr=gt_thr
    ):
        return True
    if _locus_swapped_to_other(
        purity.peak_centroid_512, c_self, other_gt_masks, other_gt_boxes, side=side, gt_thr=gt_thr
    ):
        return True
    return False


def detect_box_ab_swap(
    pred_box_512: Optional[np.ndarray],
    gt_mask_self: Optional[np.ndarray],
    gt_box_self: Optional[np.ndarray],
    other_gt_masks: Sequence[np.ndarray],
    other_gt_boxes: Sequence[np.ndarray],
    side: float = 512.0,
    gt_thr: float = 0.25,
) -> bool:
    """Strict bounding-box ID swap detector."""
    n_other = max(len(other_gt_masks), len(other_gt_boxes))
    if not is_valid_box_xyxy(pred_box_512) or n_other == 0:
        return False

    biou_self = box_iou_xyxy(pred_box_512, gt_box_self) if is_valid_box_xyxy(gt_box_self) else 0.0
    cov_self = (
        box_intersection_xyxy(pred_box_512, gt_box_self) / max(1.0, box_area_xyxy(gt_box_self))
        if is_valid_box_xyxy(gt_box_self)
        else 0.0
    )

    for i in range(n_other):
        om = other_gt_masks[i] if i < len(other_gt_masks) else None
        ob = other_gt_boxes[i] if i < len(other_gt_boxes) else None
        if ob is None and om is not None:
            ob = tight_box_from_mask_128(om, side=side, thr=gt_thr)
        if not is_valid_box_xyxy(ob):
            continue
        biou_o = box_iou_xyxy(pred_box_512, ob)
        if biou_o >= 0.15 and biou_o > biou_self:
            return True
        cov_o = box_intersection_xyxy(pred_box_512, ob) / max(1.0, box_area_xyxy(ob))
        if cov_o >= 0.50 and cov_self < 0.25:
            return True

    b = np.asarray(pred_box_512).reshape(-1)
    c_box = (0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3])))
    c_self = target_centroid_512(gt_mask_self, gt_box_self, side=side, gt_thr=gt_thr)
    return _locus_swapped_to_other(c_box, c_self, other_gt_masks, other_gt_boxes, side=side, gt_thr=gt_thr)


def deterministic_click_only_negatives(
    pos_pts_512: np.ndarray,
    other_click_pts_list: Sequence[np.ndarray] = (),
    k_neg: int = 4,
    side: float = 512.0,
    adaptive_radius: bool = False,
) -> np.ndarray:
    """Sample negative prompt points using ONLY click coordinates (zero GT mask access).

    Args:
        pos_pts_512: ``[Q, 2]`` initial positive clicks in ``512x512`` coordinates.
        other_click_pts_list: Optional list of other instances' positive clicks.
        k_neg: Number of negative prompt points to return.
        side: Frame resolution (default 512.0).
        adaptive_radius: If False (default), uses the paper's fixed ``[42, 96]`` px ring
            ceiling and ``28`` px clearance for exact benchmark reproduction. If True,
            scales the ring ceiling up to ``0.45 * side`` and clearance with ``0.35 * rad``
            for large close-up targets.
    """
    pts = np.asarray(pos_pts_512, dtype=np.float32).reshape(-1, 2)
    cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    rad = float(dists.max()) if len(dists) > 0 else 0.0
    max_r = 0.45 * float(side) if adaptive_radius else 96.0
    ring_r = float(np.clip(max(rad * 1.8 + 20.0, 42.0), 42.0, max_r))
    min_clear = max(28.0, 0.35 * rad) if adaptive_radius else 28.0

    out: List[List[float]] = []
    for o_pts in other_click_pts_list:
        o_arr = np.asarray(o_pts, dtype=np.float32).reshape(-1, 2)
        if len(o_arr) > 0:
            ocx, ocy = float(o_arr[:, 0].mean()), float(o_arr[:, 1].mean())
            if np.hypot(ocx - cx, ocy - cy) > max(rad + 20.0, 28.0):
                out.append([ocx, ocy])
                break

    angles = np.linspace(0.0, 2.0 * np.pi, num=16, endpoint=False) + 0.3927
    for mult in (1.0, 1.5, 2.2):
        r = ring_r * mult
        for ang in angles:
            if len(out) >= k_neg:
                break
            nx = float(cx + r * np.cos(ang))
            ny = float(cy + r * np.sin(ang))
            if not (8.0 <= nx <= side - 9.0 and 8.0 <= ny <= side - 9.0):
                continue
            if np.hypot(pts[:, 0] - nx, pts[:, 1] - ny).min() < min_clear:
                continue
            out.append([nx, ny])
        if len(out) >= k_neg:
            break

    corners = [[16.0, 16.0], [side - 17.0, 16.0], [16.0, side - 17.0], [side - 17.0, side - 17.0]]
    for cxy in corners:
        if len(out) >= k_neg:
            break
        if np.hypot(pts[:, 0] - cxy[0], pts[:, 1] - cxy[1]).min() >= min_clear:
            out.append(cxy)
    for cxy in corners:
        if len(out) >= k_neg:
            break
        out.append(cxy)
    return np.asarray(out[:k_neg], dtype=np.float32)


def _compute_idf1(idtp: int, idfp: int, idfn: int) -> float:
    """Ristani et al. (ECCV 2016) IDF1: ``2*TP / max(1, 2*TP + FP + FN)``."""
    denom = 2 * int(idtp) + int(idfp) + int(idfn)
    if denom <= 0:
        return 0.0
    return float(2 * int(idtp)) / float(denom)


def gt_mask_128_nonempty(gt_mask_128: Optional[np.ndarray], gt_thr: float = 0.25) -> bool:
    if gt_mask_128 is None:
        return False
    return bool((np.asarray(gt_mask_128) >= gt_thr).any())


# ---------------------------------------------------------------------------
# Strict Frame / Instance / Clip Accumulators
# ---------------------------------------------------------------------------


@dataclass
class FrameStepOutcome:
    """Per-frame strict evaluation record for a single instance on frame ``fi > init_frame``."""

    fi: int
    gt_vis: bool
    any_active: bool
    strict_hit50: bool
    mask_strict_ok: bool
    box_strict_ok: bool
    pt_strict_ok: bool
    frame_ab_swap: bool
    oov_fp: bool
    oov_hijack_other: bool
    speckle_bloated: bool
    mask_iou: Optional[float] = None
    box_iou: Optional[float] = None

    @property
    def speckle_bloat(self) -> bool:
        return self.speckle_bloated

    def effective_strict_hit50(self, has_mask: bool, has_box: bool) -> bool:
        if not self.gt_vis:
            return False
        if has_mask:
            return self.mask_strict_ok
        if has_box:
            return self.box_strict_ok
        return self.pt_strict_ok


class StrictInstanceAccumulator:
    """Strict frame-level accumulator for a single target instance (``fi > init_frame``)."""

    def __init__(
        self,
        iid: str,
        init_frame: int = 0,
        source: str = "manual",
        num_points: int = 0,
        mask_thr: float = 0.35,
        gt_mask_thr: float = 0.25,
        max_cc_bloat: float = 1.5,
    ) -> None:
        self.iid = str(iid)
        self.init_frame = int(init_frame)
        self.source = str(source)
        self.num_points = int(num_points)
        self.mask_thr = float(mask_thr)
        self.gt_mask_thr = float(gt_mask_thr)
        self.max_cc_bloat = float(max_cc_bloat)

        self._auto_fi = self.init_frame
        self.frame_outcomes: Dict[int, FrameStepOutcome] = {}

        self.gt_vis_frames = 0
        self.gt_occ_frames = 0
        self.oov_fp_frames = 0
        self.oov_hijack_frames = 0
        self.vis_ab_swap_frames = 0

        self.has_mask = False
        self.has_box = False
        self.has_points = False

        self.mask_idtp50 = 0
        self.mask_idfp50 = 0
        self.mask_idfn50 = 0
        self.vis_mask_strict_hit50 = 0
        self.raw_mask_iou_sum = 0.0
        self.speckle_bloat_frames = 0

        self.box_idtp50 = 0
        self.box_idfp50 = 0
        self.box_idfn50 = 0
        self.vis_box_strict_hit50 = 0
        self.raw_box_iou_sum = 0.0

        self.pt_idtp = 0
        self.pt_idfp = 0
        self.pt_idfn = 0
        self.vis_pt_total = 0
        self.vis_pt_strict_on_body = 0
        self.vis_pt_wrong_body = 0

    def step_frame(
        self,
        gt_vis: bool,
        gt_mask_self: Optional[np.ndarray],
        gt_box_self: Optional[np.ndarray],
        other_gt_masks: Sequence[np.ndarray] = (),
        other_gt_boxes: Sequence[np.ndarray] = (),
        is_active: Optional[bool] = True,
        pred_mask_128: Optional[np.ndarray] = None,
        pred_box_512: Optional[np.ndarray] = None,
        pred_pts_512: Optional[np.ndarray] = None,
        pred_pts_vis: Optional[np.ndarray] = None,
        fi: Optional[int] = None,
    ) -> FrameStepOutcome:
        if fi is None:
            self._auto_fi += 1
            cur_fi = self._auto_fi
        else:
            cur_fi = int(fi)
            self._auto_fi = max(self._auto_fi, cur_fi)

        act_flag = True if is_active is None else bool(is_active)

        if pred_mask_128 is not None:
            self.has_mask = True
            self.has_box = True
        if pred_box_512 is not None:
            self.has_box = True
        if pred_pts_512 is not None:
            self.has_points = True
            if self.num_points <= 0:
                self.num_points = int(np.asarray(pred_pts_512).reshape(-1, 2).shape[0])

        eff_gt_box_self = gt_box_self
        if not is_valid_box_xyxy(eff_gt_box_self) and gt_mask_128_nonempty(gt_mask_self, self.gt_mask_thr):
            eff_gt_box_self = tight_box_from_mask_128(gt_mask_self, side=512.0, thr=self.gt_mask_thr)

        purity: Optional[MaskPurityStats] = None
        mask_active = False
        if pred_mask_128 is not None and act_flag:
            purity = analyze_mask_purity_128(pred_mask_128, pred_thr=self.mask_thr, side=512.0)
            mask_active = purity.fg_pixels > 0

        caller_box_valid = act_flag and is_valid_box_xyxy(pred_box_512)
        if pred_mask_128 is not None:
            mask_full_box = (
                purity.full_box_512 if (purity is not None and mask_active) else np.zeros(4, dtype=np.float32)
            )
            eff_pred_box = (
                mask_full_box
                if mask_active
                else (np.asarray(pred_box_512, dtype=np.float32) if caller_box_valid else np.zeros(4, dtype=np.float32))
            )
            box_active = bool(mask_active or caller_box_valid)
        else:
            mask_full_box = np.zeros(4, dtype=np.float32)
            eff_pred_box = (
                np.asarray(pred_box_512, dtype=np.float32) if caller_box_valid else np.zeros(4, dtype=np.float32)
            )
            box_active = bool(caller_box_valid)

        pts_arr: Optional[np.ndarray] = None
        vis_pts_indices: List[int] = []
        if pred_pts_512 is not None:
            pts_arr = np.asarray(pred_pts_512, dtype=np.float32).reshape(-1, 2)
            q_len = int(pts_arr.shape[0])
            if act_flag and q_len > 0:
                if pred_pts_vis is None:
                    vis_pts_indices = list(range(q_len))
                else:
                    v_arr = np.asarray(pred_pts_vis, dtype=bool).reshape(-1)
                    vis_pts_indices = [q for q in range(min(q_len, len(v_arr))) if bool(v_arr[q])]
        pts_active = len(vis_pts_indices) > 0
        any_active = bool(mask_active or box_active or pts_active)

        if not bool(gt_vis):
            self.gt_occ_frames += 1
            oov_fp = any_active
            if oov_fp:
                self.oov_fp_frames += 1

            oov_hijack = False
            if any_active and max(len(other_gt_masks), len(other_gt_boxes)) > 0:
                if mask_active and purity is not None and pred_mask_128 is not None:
                    oov_hijack = oov_hijack or detect_mask_ab_swap(
                        pred_mask_128,
                        purity,
                        None,
                        None,
                        other_gt_masks,
                        other_gt_boxes,
                        pred_thr=self.mask_thr,
                        gt_thr=self.gt_mask_thr,
                    )
                if box_active:
                    oov_hijack = oov_hijack or detect_box_ab_swap(
                        eff_pred_box,
                        None,
                        None,
                        other_gt_masks,
                        other_gt_boxes,
                        gt_thr=self.gt_mask_thr,
                    )
                if pts_active and pts_arr is not None:
                    vis_xy = pts_arr[vis_pts_indices]
                    c_pts = (float(vis_xy[:, 0].mean()), float(vis_xy[:, 1].mean()))
                    oov_hijack = oov_hijack or _locus_swapped_to_other(
                        c_pts, None, other_gt_masks, other_gt_boxes, gt_thr=self.gt_mask_thr
                    )
            if oov_hijack:
                self.oov_hijack_frames += 1

            if self.has_mask and (mask_active or box_active):
                self.mask_idfp50 += 1
            if self.has_box and box_active:
                self.box_idfp50 += 1
            if self.has_points and pts_active:
                self.pt_idfp += len(vis_pts_indices)

            outcome = FrameStepOutcome(
                fi=cur_fi,
                gt_vis=False,
                any_active=any_active,
                strict_hit50=False,
                mask_strict_ok=False,
                box_strict_ok=False,
                pt_strict_ok=False,
                frame_ab_swap=oov_hijack,
                oov_fp=oov_fp,
                oov_hijack_other=oov_hijack,
                speckle_bloated=False,
            )
            self.frame_outcomes[cur_fi] = outcome
            return outcome

        self.gt_vis_frames += 1

        mask_swap = False
        if mask_active and purity is not None and pred_mask_128 is not None:
            mask_swap = detect_mask_ab_swap(
                pred_mask_128,
                purity,
                gt_mask_self,
                eff_gt_box_self,
                other_gt_masks,
                other_gt_boxes,
                pred_thr=self.mask_thr,
                gt_thr=self.gt_mask_thr,
            )

        box_swap = False
        if box_active:
            box_swap = detect_box_ab_swap(
                eff_pred_box,
                gt_mask_self,
                eff_gt_box_self,
                other_gt_masks,
                other_gt_boxes,
                gt_thr=self.gt_mask_thr,
            )
            if caller_box_valid and pred_mask_128 is not None:
                box_swap = box_swap or detect_box_ab_swap(
                    pred_box_512,
                    gt_mask_self,
                    eff_gt_box_self,
                    other_gt_masks,
                    other_gt_boxes,
                    gt_thr=self.gt_mask_thr,
                )

        pt_swap = False
        pt_self_hits_raw = 0
        pt_wrong_hits_raw = 0
        if self.has_points:
            q_expect = max(self.num_points, int(pts_arr.shape[0]) if pts_arr is not None else 0, 1)
            if pts_active and pts_arr is not None:
                for q in vis_pts_indices:
                    px, py = float(pts_arr[q, 0]), float(pts_arr[q, 1])
                    on_s, on_o = classify_point_against_instances(
                        px,
                        py,
                        gt_mask_self,
                        eff_gt_box_self,
                        other_gt_masks,
                        other_gt_boxes,
                        gt_thr=self.gt_mask_thr,
                    )
                    if on_s:
                        pt_self_hits_raw += 1
                    elif on_o:
                        pt_wrong_hits_raw += 1

                vis_xy = pts_arr[vis_pts_indices]
                c_pts = (float(vis_xy[:, 0].mean()), float(vis_xy[:, 1].mean()))
                c_self = target_centroid_512(gt_mask_self, eff_gt_box_self, side=512.0, gt_thr=self.gt_mask_thr)
                cluster_swap = _locus_swapped_to_other(
                    c_pts, c_self, other_gt_masks, other_gt_boxes, gt_thr=self.gt_mask_thr
                )
                if (
                    pt_wrong_hits_raw > pt_self_hits_raw
                    or (pt_wrong_hits_raw > 0 and pt_self_hits_raw == 0)
                    or cluster_swap
                ):
                    pt_swap = True
        else:
            q_expect = 0

        frame_ab_swap = bool(mask_swap or box_swap or pt_swap)
        if frame_ab_swap:
            self.vis_ab_swap_frames += 1

        mask_strict_ok = False
        speckle_bloated = False
        miou_val: Optional[float] = None
        if self.has_mask:
            miou = (
                mask_iou_128(pred_mask_128, gt_mask_self, pred_thr=self.mask_thr, gt_thr=self.gt_mask_thr)
                if mask_active
                else 0.0
            )
            miou_val = miou
            self.raw_mask_iou_sum += miou
            full_biou = box_iou_xyxy(mask_full_box, eff_gt_box_self) if mask_active else 0.0
            caller_biou = box_iou_xyxy(pred_box_512, eff_gt_box_self) if caller_box_valid else full_biou
            cc_bloated = bool(
                purity is not None and purity.num_cc >= 2 and purity.cc_box_bloat_ratio > self.max_cc_bloat
            )

            if mask_active and miou >= 0.25 and (full_biou < 0.50 or cc_bloated):
                speckle_bloated = True
                self.speckle_bloat_frames += 1

            mask_strict_ok = bool(
                mask_active
                and miou >= 0.50
                and full_biou >= 0.50
                and caller_biou >= 0.50
                and not cc_bloated
                and not frame_ab_swap
            )
            if mask_strict_ok:
                self.vis_mask_strict_hit50 += 1
                self.mask_idtp50 += 1
            else:
                self.mask_idfn50 += 1
                if mask_active or box_active:
                    self.mask_idfp50 += 1

        box_strict_ok = False
        biou_val: Optional[float] = None
        if self.has_box:
            eff_biou = box_iou_xyxy(eff_pred_box, eff_gt_box_self) if box_active else 0.0
            if caller_box_valid and pred_mask_128 is not None and mask_active:
                eff_biou = min(eff_biou, box_iou_xyxy(pred_box_512, eff_gt_box_self))
            biou_val = eff_biou
            self.raw_box_iou_sum += eff_biou

            box_strict_ok = bool(box_active and eff_biou >= 0.50 and not frame_ab_swap)
            if box_strict_ok:
                self.vis_box_strict_hit50 += 1
                self.box_idtp50 += 1
            else:
                self.box_idfn50 += 1
                if box_active:
                    self.box_idfp50 += 1

        pt_frame_strict_ok = False
        if self.has_points and q_expect > 0:
            self.vis_pt_total += q_expect
            self.vis_pt_wrong_body += pt_wrong_hits_raw
            valid_pt_tp = pt_self_hits_raw if not frame_ab_swap else 0
            self.vis_pt_strict_on_body += valid_pt_tp

            n_pred_vis = len(vis_pts_indices)
            self.pt_idtp += valid_pt_tp
            self.pt_idfp += max(0, n_pred_vis - valid_pt_tp)
            self.pt_idfn += max(0, q_expect - valid_pt_tp)
            pt_frame_strict_ok = bool(
                pts_active
                and valid_pt_tp >= int(np.ceil(0.5 * q_expect))
                and pt_wrong_hits_raw == 0
                and not frame_ab_swap
            )

        if self.has_mask:
            primary_strict_hit50 = mask_strict_ok
        elif self.has_box:
            primary_strict_hit50 = box_strict_ok
        else:
            primary_strict_hit50 = pt_frame_strict_ok

        outcome = FrameStepOutcome(
            fi=cur_fi,
            gt_vis=True,
            any_active=any_active,
            strict_hit50=primary_strict_hit50,
            mask_strict_ok=mask_strict_ok,
            box_strict_ok=box_strict_ok,
            pt_strict_ok=pt_frame_strict_ok,
            frame_ab_swap=frame_ab_swap,
            oov_fp=False,
            oov_hijack_other=False,
            speckle_bloated=speckle_bloated,
            mask_iou=miou_val,
            box_iou=biou_val,
        )
        self.frame_outcomes[cur_fi] = outcome
        return outcome

    def to_dict(self) -> Dict[str, Any]:
        gv = self.gt_vis_frames
        go = self.gt_occ_frames

        eff_mask_fn = max(self.mask_idfn50, gv - self.mask_idtp50)
        eff_box_fn = max(self.box_idfn50, gv - self.box_idtp50)
        eff_gt_pts = max(self.vis_pt_total, gv * max(1, self.num_points)) if self.has_points else 0
        eff_pt_fn = max(self.pt_idfn, eff_gt_pts - self.pt_idtp)

        mask_idf1 = (
            _compute_idf1(self.mask_idtp50, self.mask_idfp50, eff_mask_fn)
            if self.has_mask and (gv + go) > 0
            else None
        )
        box_idf1 = (
            _compute_idf1(self.box_idtp50, self.box_idfp50, eff_box_fn)
            if self.has_box and (gv + go) > 0
            else None
        )
        pt_idf1 = (
            _compute_idf1(self.pt_idtp, self.pt_idfp, eff_pt_fn)
            if self.has_points and (gv + go) > 0
            else None
        )

        if self.has_mask:
            strict_idf1_50 = mask_idf1
            vis_strict_hit50 = (self.vis_mask_strict_hit50 / float(gv)) if gv > 0 else None
        elif self.has_box:
            strict_idf1_50 = box_idf1
            vis_strict_hit50 = (self.vis_box_strict_hit50 / float(gv)) if gv > 0 else None
        elif self.has_points:
            strict_idf1_50 = pt_idf1
            vis_strict_hit50 = (
                (self.vis_pt_strict_on_body / float(self.vis_pt_total)) if self.vis_pt_total > 0 else None
            )
        else:
            strict_idf1_50 = 0.0 if gv > 0 else None
            vis_strict_hit50 = 0.0 if gv > 0 else None

        return {
            "id": self.iid,
            "init_frame": self.init_frame,
            "source": self.source,
            "num_points": self.num_points,
            "gt_vis_frames": gv,
            "gt_occ_frames": go,
            "short_vis_lt20": gv < 20,
            "strict_idf1_50": strict_idf1_50,
            "box_idf1_50": box_idf1,
            "pt_idf1": pt_idf1,
            "vis_strict_hit50": vis_strict_hit50,
            "oov_fp_rate": (self.oov_fp_frames / float(go)) if go > 0 else None,
            "ab_swap_rate": (self.vis_ab_swap_frames / float(gv)) if gv > 0 else None,
            "speckle_bloat_rate": (self.speckle_bloat_frames / float(gv)) if (self.has_mask and gv > 0) else None,
            "mask_idf1_50": mask_idf1,
            "vis_mask_hit50": (self.vis_mask_strict_hit50 / float(gv)) if (self.has_mask and gv > 0) else None,
            "raw_mask_iou": (self.raw_mask_iou_sum / float(gv)) if (self.has_mask and gv > 0) else None,
            "vis_box_hit50": (self.vis_box_strict_hit50 / float(gv)) if (self.has_box and gv > 0) else None,
            "raw_box_iou": (self.raw_box_iou_sum / float(gv)) if (self.has_box and gv > 0) else None,
            "pt_on_body": (self.vis_pt_strict_on_body / float(self.vis_pt_total))
            if (self.has_points and self.vis_pt_total > 0)
            else None,
            "pt_wrong_body": (self.vis_pt_wrong_body / float(self.vis_pt_total))
            if (self.has_points and self.vis_pt_total > 0)
            else None,
            "oov_hijack_rate": (self.oov_hijack_frames / float(go)) if go > 0 else None,
        }


def compute_joint_clip_strict_acc(
    inst_accs: Sequence[StrictInstanceAccumulator],
) -> Tuple[Optional[float], Dict[str, int]]:
    """Sequence-level Joint Jaccard over ``F_vis U F_oov_fp``."""
    all_fis = sorted({fi for acc in inst_accs for fi in acc.frame_outcomes.keys()})
    j_tp = 0
    j_fn = 0
    j_fp = 0
    j_tn = 0

    for fi in all_fis:
        pairs = [(acc, acc.frame_outcomes[fi]) for acc in inst_accs if fi in acc.frame_outcomes]
        if not pairs:
            continue
        any_gt_vis = any(o.gt_vis for _, o in pairs)
        if any_gt_vis:
            all_vis_ok = all(
                o.effective_strict_hit50(acc.has_mask, acc.has_box) for acc, o in pairs if o.gt_vis
            )
            all_oov_silent = all((not o.any_active) for _, o in pairs if not o.gt_vis)
            zero_swap = all((not o.frame_ab_swap) for _, o in pairs)
            if all_vis_ok and all_oov_silent and zero_swap:
                j_tp += 1
            else:
                j_fn += 1
        else:
            if any(o.any_active for _, o in pairs):
                j_fp += 1
            else:
                j_tn += 1

    f_vis_count = j_tp + j_fn
    counts = {
        "evaluated_frames": len(all_fis),
        "joint_vis_frames": f_vis_count,
        "joint_tp_frames": j_tp,
        "joint_fn_frames": j_fn,
        "joint_oov_fp_frames": j_fp,
        "joint_oov_tn_frames": j_tn,
    }
    if f_vis_count == 0:
        return None, counts
    return float(j_tp) / float(f_vis_count + j_fp), counts


def summarize_strict_clip(
    win: str,
    total_frames: int,
    inst_accs: Sequence[StrictInstanceAccumulator],
) -> Dict[str, Any]:
    """Summarize all instance accumulators of a clip into instance, macro, and joint strict metrics."""
    inst_dicts = [a.to_dict() for a in inst_accs]
    sources = sorted({d["source"] for d in inst_dicts})
    min_vis = min((int(d["gt_vis_frames"]) for d in inst_dicts), default=0)

    def _inst_mean(key: str) -> Optional[float]:
        vals = [float(d[key]) for d in inst_dicts if d.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    def _inst_min(key: str) -> Optional[float]:
        vals = [float(d[key]) for d in inst_dicts if d.get(key) is not None]
        return float(np.min(vals)) if vals else None

    joint_acc, joint_counts = compute_joint_clip_strict_acc(inst_accs)
    clip_macro = {
        "strict_idf1_50": _inst_mean("strict_idf1_50"),
        "min_inst_strict_idf1_50": _inst_min("strict_idf1_50"),
        "box_idf1_50": _inst_mean("box_idf1_50"),
        "pt_idf1": _inst_mean("pt_idf1"),
        "vis_strict_hit50": _inst_mean("vis_strict_hit50"),
        "oov_fp_rate": _inst_mean("oov_fp_rate"),
        "ab_swap_rate": _inst_mean("ab_swap_rate"),
        "speckle_bloat_rate": _inst_mean("speckle_bloat_rate"),
        "joint_clip_strict_acc": joint_acc,
        "joint_strict_rate": joint_acc,
        "mask_idf1_50": _inst_mean("mask_idf1_50"),
        "vis_mask_hit50": _inst_mean("vis_mask_hit50"),
        "raw_mask_iou": _inst_mean("raw_mask_iou"),
        "vis_box_hit50": _inst_mean("vis_box_hit50"),
        "raw_box_iou": _inst_mean("raw_box_iou"),
        "pt_on_body": _inst_mean("pt_on_body"),
        "pt_wrong_body": _inst_mean("pt_wrong_body"),
        "oov_hijack_rate": _inst_mean("oov_hijack_rate"),
    }

    return {
        "seq": win,
        "group_row": clip_group_row(win),
        "frames": int(total_frames),
        "sources": sources,
        "min_gt_vis_frames": int(min_vis),
        "short_vis_lt20": bool(min_vis < 20),
        "joint_clip_strict_acc": joint_acc,
        "joint_strict_rate": joint_acc,
        "joint_frame_counts": joint_counts,
        "instances": inst_dicts,
        "clip_macro": clip_macro,
    }


class StrictClipAccumulator:
    """Frame-synchronous multi-instance clip evaluator."""

    def __init__(
        self,
        win: str,
        total_frames: int = 0,
        inst_meta: Optional[Mapping[str, Mapping[str, Any]]] = None,
        mask_thr: float = 0.35,
        gt_mask_thr: float = 0.25,
        max_cc_bloat: float = 1.5,
    ) -> None:
        self.win = str(win)
        self.total_frames = int(total_frames)
        self.mask_thr = float(mask_thr)
        self.gt_mask_thr = float(gt_mask_thr)
        self.max_cc_bloat = float(max_cc_bloat)

        self.accs: Dict[str, StrictInstanceAccumulator] = {}
        if inst_meta is not None:
            for iid, info in sorted(inst_meta.items()):
                init_pts = info.get("init_points")
                n_pts = int(info.get("num_points", len(init_pts) if init_pts is not None else 0))
                self.accs[str(iid)] = StrictInstanceAccumulator(
                    iid=str(iid),
                    init_frame=int(info.get("init_frame", 0)),
                    source=str(info.get("source", "manual")),
                    num_points=n_pts,
                    mask_thr=self.mask_thr,
                    gt_mask_thr=self.gt_mask_thr,
                    max_cc_bloat=self.max_cc_bloat,
                )

    def register_instance(
        self,
        iid: str,
        init_frame: int = 0,
        source: str = "manual",
        num_points: int = 0,
    ) -> StrictInstanceAccumulator:
        acc = StrictInstanceAccumulator(
            iid=str(iid),
            init_frame=int(init_frame),
            source=str(source),
            num_points=int(num_points),
            mask_thr=self.mask_thr,
            gt_mask_thr=self.gt_mask_thr,
            max_cc_bloat=self.max_cc_bloat,
        )
        self.accs[str(iid)] = acc
        return acc

    def step_clip_frame(
        self,
        fi: int,
        gt_dict: Mapping[str, Mapping[str, Any]],
        pred_dict: Mapping[str, Mapping[str, Any]],
    ) -> Dict[str, FrameStepOutcome]:
        cur_fi = int(fi)
        self.total_frames = max(self.total_frames, cur_fi + 1)

        for iid in sorted(set(gt_dict.keys()) | set(pred_dict.keys())):
            s_iid = str(iid)
            if s_iid not in self.accs:
                self.register_instance(s_iid, init_frame=-1, source="manual", num_points=0)

        parsed_gt: Dict[str, Tuple[bool, Optional[np.ndarray], np.ndarray]] = {}
        for iid, ginfo in gt_dict.items():
            s_iid = str(iid)
            gm = ginfo.get("gt_mask_128", ginfo.get("gt_mask"))
            gb = ginfo.get("gt_box_512", ginfo.get("gt_box"))
            if "gt_vis" in ginfo and ginfo["gt_vis"] is not None:
                gvis = bool(ginfo["gt_vis"])
            elif gm is not None:
                gvis = float(np.asarray(gm).sum()) > 1.0 or int((np.asarray(gm) >= self.gt_mask_thr).sum()) > 0
            else:
                gvis = is_valid_box_xyxy(gb)

            if is_valid_box_xyxy(gb):
                eff_gb = np.asarray(gb, dtype=np.float32).reshape(4)
            elif gm is not None and gvis:
                eff_gb = tight_box_from_mask_128(gm, side=512.0, thr=self.gt_mask_thr)
            else:
                eff_gb = np.zeros(4, dtype=np.float32)
            parsed_gt[s_iid] = (gvis, gm, eff_gb)

        outcomes: Dict[str, FrameStepOutcome] = {}
        for iid in sorted(self.accs.keys()):
            acc = self.accs[iid]
            if cur_fi <= acc.init_frame:
                continue

            gvis, gm_self, gb_self = parsed_gt.get(iid, (False, None, np.zeros(4, dtype=np.float32)))
            other_gms: List[np.ndarray] = []
            other_gbs: List[np.ndarray] = []
            for oid, (ovis, ogm, ogb) in sorted(parsed_gt.items()):
                if oid == iid or not ovis:
                    continue
                other_gms.append(ogm if ogm is not None else np.zeros((128, 128), dtype=np.float32))
                other_gbs.append(ogb)

            pinfo = pred_dict.get(iid, {})
            pm = pinfo.get("pred_mask_128", pinfo.get("pred_mask"))
            pb = pinfo.get("pred_box_512", pinfo.get("pred_box"))
            ppts = pinfo.get("pred_pts_512", pinfo.get("pred_pts"))
            pvis = pinfo.get("pred_pts_vis")
            is_act = pinfo.get("is_active", False if not pinfo else True)

            outcomes[iid] = acc.step_frame(
                gt_vis=gvis,
                gt_mask_self=gm_self,
                gt_box_self=gb_self,
                other_gt_masks=other_gms,
                other_gt_boxes=other_gbs,
                is_active=is_act,
                pred_mask_128=pm,
                pred_box_512=pb,
                pred_pts_512=ppts,
                pred_pts_vis=pvis,
                fi=cur_fi,
            )
        return outcomes

    def summarize(self) -> Dict[str, Any]:
        ordered = [self.accs[k] for k in sorted(self.accs.keys())]
        return summarize_strict_clip(self.win, self.total_frames, ordered)


# ---------------------------------------------------------------------------
# Bootstrap 95% CI & Split-Level Strict Protocol Aggregation
# ---------------------------------------------------------------------------

STRICT_METRIC_KEYS: Tuple[str, ...] = (
    "strict_idf1_50",
    "min_inst_strict_idf1_50",
    "box_idf1_50",
    "pt_idf1",
    "vis_strict_hit50",
    "oov_fp_rate",
    "ab_swap_rate",
    "speckle_bloat_rate",
    "joint_clip_strict_acc",
    "joint_strict_rate",
    "mask_idf1_50",
    "vis_mask_hit50",
    "raw_mask_iou",
    "vis_box_hit50",
    "raw_box_iou",
    "pt_on_body",
    "pt_wrong_body",
    "oov_hijack_rate",
)


def bootstrap_macro_ci(
    values: Sequence[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Nonparametric per-clip macro average + 95% percentile bootstrap CI."""
    arr = np.asarray([float(v) for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    n = len(arr)
    if n == 0:
        return None
    mean_val = float(arr.mean())
    if n == 1:
        return {"mean": mean_val, "ci95_low": mean_val, "ci95_high": mean_val, "n_clips": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": mean_val,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_clips": int(n),
    }


def aggregate_strict_report(
    split_name: str,
    clip_records: Sequence[Dict[str, Any]],
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Aggregate clip records into ``overall``, 3 scene groups, and ``per_clip`` with 95% CIs."""

    def _agg_subset(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        metrics_out: Dict[str, Any] = {}
        for k in STRICT_METRIC_KEYS:
            vals = [
                float(c["clip_macro"][k])
                for c in sub
                if c.get("clip_macro", {}).get(k) is not None
            ]
            metrics_out[k] = bootstrap_macro_ci(vals, n_boot=n_boot, seed=seed) if vals else None
        return {
            "num_clips": len(sub),
            "clips": [c["seq"] for c in sub],
            "metrics": metrics_out,
        }

    short_lt20 = [
        {
            "seq": c["seq"],
            "min_gt_vis_frames": c["min_gt_vis_frames"],
            "per_instance_vis": {d["id"]: d["gt_vis_frames"] for d in c["instances"]},
        }
        for c in clip_records
        if c["short_vis_lt20"]
    ]

    rows_3group: Dict[str, Any] = {}
    for rname in ("single", "dualdiff", "dualclutter"):
        sub = [c for c in clip_records if c["group_row"] == rname]
        rows_3group[rname] = _agg_subset(sub)

    return {
        "split": split_name,
        "total_clips": len(clip_records),
        "short_vis_lt20_clips": short_lt20,
        "overall": _agg_subset(clip_records),
        "rows_3group": rows_3group,
        "per_clip": list(clip_records),
    }


# ---------------------------------------------------------------------------
# Single-UAV Simulation 6-Metric Scorer (Table 1 Protocol)
# ---------------------------------------------------------------------------


def _first_sim_visible_frame(hidden_qt: np.ndarray, vis_frac: np.ndarray) -> int:
    vis_any = (~hidden_qt).any(axis=0)
    idxs = np.nonzero(vis_any)[0]
    if len(idxs) > 0:
        return int(idxs[0])
    vf_idxs = np.nonzero(vis_frac > 0.15)[0]
    return int(vf_idxs[0]) if len(vf_idxs) > 0 else 0


def score_sim_single_npz(
    payload: Mapping[str, Any],
    gt_masks_128: Optional[Sequence[np.ndarray]] = None,
    prefix: str = "ours",
    side: float = 512.0,
) -> Dict[str, Any]:
    """Compute the 6 single-UAV simulation metrics on one ``eval_sim`` ``.npz`` payload.

    Metrics (all in ``[0, 1]``; multiply by 100 for percentages):
    - ``hit4``: TAP-Vid ``< delta^x`` at 4 px on GT-visible query-frames (``t > init_idx``).
    - ``on_body``: Fraction of predicted-visible points falling inside the unoccluded UAV mask.
    - ``aj``: TAP-Vid Average Jaccard across ``delta in {1, 2, 4, 8, 16}`` px.
    - ``occ_acc``: Binary point visibility accuracy on ``t > init_idx``.
    - ``centre_success``: Frame-0 offset-voted body center error ``<= max(gt_w / 2, 3 px)``
      on frames with ``visible_fraction >= 0.10``.
    - ``relock``: Pooled ``(relock_hits, relock_episodes)`` across occluded segments of ``>= 3``
      consecutive hidden frames (at least 1 in-FOV externally occluded) re-locking within 15
      frames for 3 consecutive visible frames within ``max(4 px, gt_h / 4)``.
    """
    truth = np.asarray(payload["truth"], dtype=np.float32)  # [Q, T, 2]
    hidden = np.asarray(payload["hidden"], dtype=bool)  # [Q, T]
    query = np.asarray(payload["query"], dtype=np.float32)  # [Q, 2]
    gt_box = np.asarray(payload["gt_box"], dtype=np.float32)  # [T, 4]
    vis_frac = np.asarray(payload["visible_fraction"], dtype=np.float32)  # [T]

    pred_xy_tq = np.asarray(payload[f"{prefix}_xy"], dtype=np.float32)  # [T, Q, 2]
    pred_vis_tq = np.asarray(payload[f"{prefix}_vis"], dtype=bool)  # [T, Q]
    Q, T = hidden.shape
    if pred_xy_tq.shape[0] == Q and pred_xy_tq.shape[1] == T and T != Q:
        pred_xy_tq = np.transpose(pred_xy_tq, (1, 0, 2))
    if pred_vis_tq.shape[0] == Q and pred_vis_tq.shape[1] == T and T != Q:
        pred_vis_tq = pred_vis_tq.T

    init_idx = _first_sim_visible_frame(hidden, vis_frac)
    if init_idx + 1 >= T:
        return {
            "hit4": None,
            "on_body": None,
            "aj": None,
            "occ_acc": None,
            "centre_success": None,
            "relock_hits": 0,
            "relock_total": 0,
            "relock": None,
        }

    truth_eval = np.transpose(truth[:, init_idx + 1 :, :], (1, 0, 2))  # [Te, Q, 2]
    gt_vis_eval = (~hidden[:, init_idx + 1 :]).T  # [Te, Q]
    pred_xy_eval = pred_xy_tq[init_idx + 1 :]  # [Te, Q, 2]
    pred_vis_eval = pred_vis_tq[init_idx + 1 :]  # [Te, Q]
    dists = np.linalg.norm(pred_xy_eval - truth_eval, axis=-1)  # [Te, Q]

    # 1. Hit@4px (TAP-Vid < delta^x at 4 px on GT-visible points)
    vis_count = int(gt_vis_eval.sum())
    hit4 = float((dists[gt_vis_eval] <= 4.0).mean()) if vis_count > 0 else None

    # 2. OccAcc
    occ_acc = float((pred_vis_eval == gt_vis_eval).mean()) if gt_vis_eval.size > 0 else None

    # 3. TAP-Vid Average Jaccard across {1, 2, 4, 8, 16} px
    aj_per_q: List[float] = []
    for q in range(Q):
        gv = gt_vis_eval[:, q]
        pv = pred_vis_eval[:, q]
        dq = dists[:, q]
        if not bool(gv.any()) and not bool(pv.any()):
            continue
        j_list = []
        for thr in (1.0, 2.0, 4.0, 8.0, 16.0):
            tp = int(np.logical_and(np.logical_and(gv, pv), dq <= thr).sum())
            fp = int(np.logical_and(pv, np.logical_or(~gv, dq > thr)).sum())
            fn = int(np.logical_and(gv, np.logical_or(~pv, dq > thr)).sum())
            denom = tp + fp + fn
            j_list.append(float(tp / denom) if denom > 0 else 1.0)
        aj_per_q.append(float(np.mean(j_list)))
    aj = float(np.mean(aj_per_q)) if aj_per_q else None

    # 4. OnBody (predicted-visible points on visible frames landing inside GT silhouette)
    on_body_hits = 0
    on_body_tot = 0
    for fi in range(init_idx + 1, T):
        gm = gt_masks_128[fi] if (gt_masks_128 is not None and fi < len(gt_masks_128)) else None
        gb = gt_box[fi]
        frame_vis = (float(np.asarray(gm).sum()) > 0.5) if gm is not None else (vis_frac[fi] > 0.05 and is_valid_box_xyxy(gb))
        if not frame_vis:
            continue
        pv_f = pred_vis_tq[fi]
        if not bool(pv_f.any()):
            continue
        for q in np.flatnonzero(pv_f):
            on_body_tot += 1
            px, py = float(pred_xy_tq[fi, q, 0]), float(pred_xy_tq[fi, q, 1])
            if strict_point_in_target(px, py, gm, gb, side=side, gt_thr=0.25):
                on_body_hits += 1
    on_body = float(on_body_hits / on_body_tot) if on_body_tot > 0 else None

    # 5. Centre success (frame-0 offset voting on frames with visible_fraction >= 0.10)
    b0 = gt_box[init_idx]
    c0 = np.array([0.5 * (b0[0] + b0[2]), 0.5 * (b0[1] + b0[3])], dtype=np.float32)
    offsets_0 = query - c0[None, :]  # [Q, 2]
    centre_hits = 0
    centre_tot = 0
    for fi in range(init_idx + 1, T):
        gb = gt_box[fi]
        if float(vis_frac[fi]) < 0.10 or not is_valid_box_xyxy(gb):
            continue
        centre_tot += 1
        pv_f = pred_vis_tq[fi]
        if not bool(pv_f.any()):
            continue
        votes = pred_xy_tq[fi, pv_f] - offsets_0[pv_f]
        c_pred = np.median(votes, axis=0)
        c_gt = np.array([0.5 * (gb[0] + gb[2]), 0.5 * (gb[1] + gb[3])], dtype=np.float32)
        gt_w = float(gb[2] - gb[0])
        if float(np.linalg.norm(c_pred - c_gt)) <= max(0.5 * gt_w, 3.0):
            centre_hits += 1
    centre_success = float(centre_hits / centre_tot) if centre_tot > 0 else None

    # 6. Relock (pooled episodes across queries)
    relock_hits = 0
    relock_total = 0
    for q in range(Q):
        t = init_idx + 1
        while t < T:
            if not hidden[q, t]:
                t += 1
                continue
            t_start = t
            while t < T and hidden[q, t]:
                t += 1
            t_end = t  # first frame where ~hidden[q, t_end], or T
            occ_len = t_end - t_start
            if occ_len >= 3 and t_end < T:
                has_ext_occ = any(
                    is_valid_box_xyxy(gt_box[tau])
                    and 0.0 <= 0.5 * (gt_box[tau, 0] + gt_box[tau, 2]) <= side
                    and 0.0 <= 0.5 * (gt_box[tau, 1] + gt_box[tau, 3]) <= side
                    for tau in range(t_start, t_end)
                )
                vis_after = int((~hidden[q, t_end : min(T, t_end + 15)]).sum())
                if has_ext_occ and vis_after >= 3:
                    relock_total += 1
                    streak = 0
                    ok = False
                    for w in range(t_end, min(T, t_end + 15)):
                        if hidden[q, w]:
                            continue
                        gb_w = gt_box[w]
                        gt_h = float(gb_w[3] - gb_w[1]) if is_valid_box_xyxy(gb_w) else 0.0
                        tol = max(4.0, 0.25 * gt_h)
                        err_w = float(np.linalg.norm(pred_xy_tq[w, q] - truth[q, w]))
                        if bool(pred_vis_tq[w, q]) and err_w < tol:
                            streak += 1
                            if streak >= 3:
                                ok = True
                                break
                        else:
                            streak = 0
                    if ok:
                        relock_hits += 1

    return {
        "hit4": hit4,
        "on_body": on_body,
        "aj": aj,
        "occ_acc": occ_acc,
        "centre_success": centre_success,
        "relock_hits": int(relock_hits),
        "relock_total": int(relock_total),
        "relock": float(relock_hits / relock_total) if relock_total > 0 else None,
    }


def aggregate_sim_single_scores(clip_scores: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Macro-average per-clip simulation metrics and pool ``relock`` across all occluded segments."""
    out: Dict[str, Any] = {}
    for k in ("hit4", "on_body", "aj", "occ_acc", "centre_success"):
        vals = [float(c[k]) for c in clip_scores if c.get(k) is not None and np.isfinite(c[k])]
        out[k] = float(np.mean(vals)) if vals else None
    r_hits = sum(int(c.get("relock_hits", 0)) for c in clip_scores)
    r_tot = sum(int(c.get("relock_total", 0)) for c in clip_scores)
    out["relock_hits"] = int(r_hits)
    out["relock_total"] = int(r_tot)
    out["relock"] = float(r_hits / r_tot) if r_tot > 0 else None
    out["num_clips"] = len(clip_scores)
    return out

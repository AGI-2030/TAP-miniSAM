"""Data loading, synchronized augmentations, and causal training dataset.

Provides:
- Mask, RGB, and event loaders for simulated single/dual UAV clips (``.npz`` ROI coverage)
  and real-world labeled clips (packed bitmasks).
- Synchronized temporal augmentations (horizontal flip, progressive zoom,
  progressive out-of-view pan, photometric/grayscale/resolution jitter).
- Safe GT negative sampling outside an 8 px target halo and causal sliding-window sampling.
"""

from __future__ import annotations

import glob
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from tap_mini_sam.metrics import deterministic_click_only_negatives


# ---------------------------------------------------------------------------
# Environment-Configured Dataset Paths (Override via CLI or Env Vars)
# ---------------------------------------------------------------------------


_PATH_ENV_SPECS: Dict[str, Tuple[str, str]] = {
    "sim_single": ("TAP_MINI_SAM_SIM_SINGLE_DIR", "sim_single/prod"),
    "sim_pilot": ("TAP_MINI_SAM_SIM_PILOT_DIR", "sim_single/pilot"),
    "sim_split_json": ("TAP_MINI_SAM_SIM_SPLIT_JSON", "sim_single/final_split.json"),
    "sim_test_clips": ("TAP_MINI_SAM_SIM_TEST_DIR", "sim_single/test_clips"),
    "sim_events": ("TAP_MINI_SAM_SIM_EVENTS_DIR", "sim_single_events"),
    "sim_dual": ("TAP_MINI_SAM_SIM_DUAL_DIR", "sim_dual"),
    "sim_dual_events": ("TAP_MINI_SAM_SIM_DUAL_EVENTS_DIR", "sim_dual_events"),
    "sim_extra": ("TAP_MINI_SAM_SIM_EXTRA_DIR", "sim_std_event"),
    "sim_extra_events": ("TAP_MINI_SAM_SIM_EXTRA_EVENTS_DIR", "sim_std_event_events"),
    "sim_extra_split_json": ("TAP_MINI_SAM_SIM_EXTRA_SPLIT_JSON", "sim_std_event/split_48.json"),
    "real_labels": ("TAP_MINI_SAM_REAL_DIR", "real_labels"),
}


def _default_path(env_key: str, data_root_subpath: str = "") -> str:
    val = os.environ.get(env_key, "").strip()
    if val:
        return val
    root = os.environ.get("TAP_MINI_SAM_DATA_ROOT", "").strip()
    if root and data_root_subpath:
        return os.path.join(root, data_root_subpath)
    return ""


def get_default_data_path(kind: str) -> str:
    """Resolve dataset directory or split file lazily from current environment variables."""
    if kind not in _PATH_ENV_SPECS:
        raise KeyError(f"Unknown dataset path kind: {kind!r}")
    env_key, subpath = _PATH_ENV_SPECS[kind]
    return _default_path(env_key, subpath)


def seed_dataloader_worker(worker_id: int) -> None:
    """Deterministic worker initializer for PyTorch ``DataLoader``."""
    worker_seed = int(torch.initial_seed()) % (2**32)
    random.seed(worker_seed + worker_id)
    np.random.seed((worker_seed + worker_id) % (2**32))


SIM_SINGLE_DIR = _default_path("TAP_MINI_SAM_SIM_SINGLE_DIR", "sim_single/prod")
SIM_PILOT_DIR = _default_path("TAP_MINI_SAM_SIM_PILOT_DIR", "sim_single/pilot")
SIM_SPLIT_JSON = _default_path("TAP_MINI_SAM_SIM_SPLIT_JSON", "sim_single/final_split.json")
SIM_TEST_CLIPS_DIR = _default_path("TAP_MINI_SAM_SIM_TEST_DIR", "sim_single/test_clips")
SIM_EVENTS_DIR = _default_path("TAP_MINI_SAM_SIM_EVENTS_DIR", "sim_single_events")
SIM_DUAL_DIR = _default_path("TAP_MINI_SAM_SIM_DUAL_DIR", "sim_dual")
SIM_DUAL_EVENTS_DIR = _default_path("TAP_MINI_SAM_SIM_DUAL_EVENTS_DIR", "sim_dual_events")
SIM_EXTRA_DIR = _default_path("TAP_MINI_SAM_SIM_EXTRA_DIR", "sim_std_event")
SIM_EXTRA_EVENTS_DIR = _default_path("TAP_MINI_SAM_SIM_EXTRA_EVENTS_DIR", "sim_std_event_events")
SIM_EXTRA_SPLIT_JSON = _default_path("TAP_MINI_SAM_SIM_EXTRA_SPLIT_JSON", "sim_std_event/split_48.json")
REAL_LABELS_DIR = _default_path("TAP_MINI_SAM_REAL_DIR", "real_labels")

# 8 body-silhouette semantic keypoints:
# ("center", "nose", "motor_1", "motor_2", "motor_3", "camera", "gear_left", "gear_right")
# Excludes off-body indices 2 ("tail") and 3 ("motor_0") out of the 10 exported keypoints.
NUM_SEMANTIC_KPS = 8
OFFICIAL_KEYPOINT_INDICES = (0, 1, 4, 5, 6, 7, 8, 9)

# Rigid 3D mesh surface zones from targets.json `surface_samples.zone`:
# 0=fuselage, 1=gimbal, 2=motor arms, 6=landing gear struts (excludes 5=spinning rotor disks)
RIGID_SURFACE_ZONES = (0, 1, 2, 6)
EVENT_LOG_SCALE = math.log1p(32.0)


# ---------------------------------------------------------------------------
# Mask, Frame & Event Readers
# ---------------------------------------------------------------------------


def load_sim_mask(
    seg: str | Path,
    frame_idx: int,
    target_id: int = 1,
    out_size: int = 128,
    full_size: int = 512,
) -> np.ndarray:
    """Load a simulation target coverage mask from ``aux/{frame:06d}.npz``."""
    aux_path = os.path.join(str(seg), "sensors", "vis_jy720_35", "aux", f"{frame_idx:06d}.npz")
    if not os.path.isfile(aux_path):
        return np.zeros((out_size, out_size), dtype=np.float32)

    cov_key = f"t{target_id}_coverage"
    roi_key = f"t{target_id}_roi"
    try:
        with np.load(aux_path) as data:
            if cov_key not in data or roi_key not in data:
                return np.zeros((out_size, out_size), dtype=np.float32)
            cov = data[cov_key].astype(np.float32)
            roi = data[roi_key].astype(np.int32).reshape(-1)
    except Exception:
        return np.zeros((out_size, out_size), dtype=np.float32)

    if cov.size == 0 or roi.size < 4:
        return np.zeros((out_size, out_size), dtype=np.float32)

    x0, y0, x1, y1 = int(roi[0]), int(roi[1]), int(roi[2]), int(roi[3])
    full = np.zeros((full_size, full_size), dtype=np.float32)

    cx0 = max(0, x0)
    cy0 = max(0, y0)
    cx1 = min(full_size, x1)
    cy1 = min(full_size, y1)
    if cx1 > cx0 and cy1 > cy0:
        sx0 = cx0 - x0
        sy0 = cy0 - y0
        sx1 = sx0 + (cx1 - cx0)
        sy1 = sy0 + (cy1 - cy0)
        if sy1 <= cov.shape[0] and sx1 <= cov.shape[1]:
            full[cy0:cy1, cx0:cx1] = np.clip(cov[sy0:sy1, sx0:sx1], 0.0, 1.0)
        else:
            h = min(cy1 - cy0, cov.shape[0] - sy0)
            w = min(cx1 - cx0, cov.shape[1] - sx0)
            if h > 0 and w > 0:
                full[cy0 : cy0 + h, cx0 : cx0 + w] = np.clip(cov[sy0 : sy0 + h, sx0 : sx0 + w], 0.0, 1.0)

    if out_size != full_size:
        full = cv2.resize(full, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return np.clip(full, 0.0, 1.0).astype(np.float32)


def load_real_mask(
    packed: Any,
    frame_idx: int,
    inst_key: str,
    out_size: int = 128,
    img_hw: Tuple[int, int] = (512, 512),
) -> np.ndarray:
    """Unpack a real-shot bitmask from ``{window}_masks.npz``."""
    if packed is None:
        return np.zeros((out_size, out_size), dtype=np.float32)

    key = f"{frame_idx}_{inst_key}"
    shape_key = f"{frame_idx}_{inst_key}_shape"
    if key not in packed or shape_key not in packed:
        return np.zeros((out_size, out_size), dtype=np.float32)

    arr = packed[key]
    shape = packed[shape_key]
    y0, x0, h, w = int(shape[0]), int(shape[1]), int(shape[2]), int(shape[3])
    if h <= 0 or w <= 0:
        return np.zeros((out_size, out_size), dtype=np.float32)

    bits = np.unpackbits(arr)[: h * w].reshape(h, w).astype(np.float32)
    H, W = int(img_hw[0]), int(img_hw[1])
    full = np.zeros((H, W), dtype=np.float32)

    cy0 = max(0, y0)
    cx0 = max(0, x0)
    cy1 = min(H, y0 + h)
    cx1 = min(W, x0 + w)
    if cy1 > cy0 and cx1 > cx0:
        full[cy0:cy1, cx0:cx1] = bits[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]

    if (H, W) != (out_size, out_size):
        full = cv2.resize(full, (out_size, out_size), interpolation=cv2.INTER_AREA)
    return np.clip(full, 0.0, 1.0).astype(np.float32)


def find_sim_rgb_path(seg: str | Path, frame_idx: int) -> Optional[str]:
    base = os.path.join(str(seg), "sensors", "vis_jy720_35")
    for sub in ("images", "rgb", "frames", "img", ""):
        for ext in (".png", ".jpg", ".jpeg"):
            p = (
                os.path.join(base, sub, f"{frame_idx:06d}{ext}")
                if sub
                else os.path.join(base, f"{frame_idx:06d}{ext}")
            )
            if os.path.isfile(p):
                return p
    return None


def load_sim_rgb(seg: str | Path, frame_idx: int, side: int = 512) -> np.ndarray:
    """Load RGB uint8 ``[side, side, 3]`` for a simulation frame."""
    p = find_sim_rgb_path(seg, frame_idx)
    if p is None:
        raise FileNotFoundError(
            f"Simulation RGB frame {frame_idx:06d} not found under {seg}/sensors/vis_jy720_35/"
        )
    bgr = cv2.imread(p, cv2.IMREAD_COLOR)
    if bgr is None:
        return np.zeros((side, side, 3), dtype=np.uint8)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if rgb.shape[0] != side or rgb.shape[1] != side:
        rgb = cv2.resize(rgb, (side, side), interpolation=cv2.INTER_LINEAR)
    return rgb


def resolve_real_events_path(real_root: str | Path, window: str) -> Optional[str]:
    """Resolve real DVS event ``.npy`` path across ``events/{win}.npy`` and ``events/{win}/events.npy``."""
    if not real_root or not window:
        return None
    root_s = str(real_root)
    win_s = str(window)
    for cand in (
        os.path.join(root_s, "events", f"{win_s}.npy"),
        os.path.join(root_s, "events", win_s, "events.npy"),
    ):
        if os.path.isfile(cand):
            return cand
    return None


def resolve_sim_events_path(events_dir: Optional[str | Path], seg_dir: str | Path) -> Optional[str]:
    """Resolve simulation DVS event ``.npy`` path across prefix and full segment names."""
    seg_s = str(seg_dir)
    short_n = os.path.basename(os.path.normpath(seg_s))
    pref_n = short_n.split("__", 1)[0] if "__" in short_n else short_n
    real_short = os.path.basename(os.path.realpath(seg_s))
    real_pref = real_short.split("__", 1)[0] if "__" in real_short else real_short

    if events_dir:
        edir = str(events_dir)
        seen = set()
        for nm in (pref_n, short_n, real_pref, real_short):
            if not nm or nm in seen:
                continue
            seen.add(nm)
            for cand in (os.path.join(edir, nm, "events.npy"), os.path.join(edir, f"{nm}.npy")):
                if os.path.isfile(cand):
                    return cand

    inline_cand = os.path.join(seg_s, "sensors", "event_dvs", "events.npy")
    if os.path.isfile(inline_cand):
        return inline_cand
    return None


def normalize_event_frame_2hw(raw_frame: np.ndarray) -> np.ndarray:
    """Canonicalize a single event frame into ``[2, H, W]`` non-negative float32 ``[ON, OFF]``."""
    arr = np.asarray(raw_frame)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D single-frame event array, got shape={arr.shape}")
    if arr.shape[0] == 2 and arr.shape[1] == arr.shape[2]:
        c2hw = arr
    elif arr.shape[-1] == 2 and arr.shape[0] == arr.shape[1]:
        c2hw = np.transpose(arr, (2, 0, 1))
    elif arr.shape[0] >= 2 and arr.shape[1] > 4 and arr.shape[2] > 4:
        c2hw = arr[:2]
    elif arr.shape[-1] >= 2 and arr.shape[0] > 4 and arr.shape[1] > 4:
        c2hw = np.transpose(arr[..., :2], (2, 0, 1))
    else:
        raise ValueError(f"Ambiguous event frame layout shape={arr.shape}; expected [2,H,W] or [H,W,2]")
    out = np.maximum(np.asarray(c2hw[:2], dtype=np.float32), 0.0)
    if not np.isfinite(out).all():
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def load_events_frame(
    events_mmap: Optional[np.ndarray],
    frame_idx: int,
    out_size: int = 128,
) -> np.ndarray:
    """Load and log-compress a single event frame ``[2, out_size, out_size]`` float32."""
    if events_mmap is None or frame_idx < 0 or frame_idx >= events_mmap.shape[0]:
        return np.zeros((2, out_size, out_size), dtype=np.float32)
    c2hw = normalize_event_frame_2hw(events_mmap[frame_idx])
    comp = np.log1p(c2hw) / EVENT_LOG_SCALE
    h, w = int(comp.shape[1]), int(comp.shape[2])
    if h == out_size and w == out_size:
        return comp.astype(np.float32)
    if h % out_size == 0 and w % out_size == 0:
        fy = h // out_size
        fx = w // out_size
        blk = comp.reshape(2, out_size, fy, out_size, fx)
        pooled = 0.5 * blk.mean(axis=(2, 4)) + 0.5 * blk.max(axis=(2, 4))
        return pooled.astype(np.float32)
    c0_mean = cv2.resize(comp[0], (out_size, out_size), interpolation=cv2.INTER_AREA)
    c1_mean = cv2.resize(comp[1], (out_size, out_size), interpolation=cv2.INTER_AREA)
    k = max(2, int(round(float(h) / float(out_size))))
    kern = np.ones((k, k), dtype=np.uint8)
    c0_max = cv2.resize(cv2.dilate(comp[0], kern), (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    c1_max = cv2.resize(cv2.dilate(comp[1], kern), (out_size, out_size), interpolation=cv2.INTER_NEAREST)
    return (0.5 * np.stack([c0_mean, c1_mean], axis=0) + 0.5 * np.stack([c0_max, c1_max], axis=0)).astype(
        np.float32
    )


def load_sim_gt(seg: str | Path) -> List[Dict[str, Any]]:
    """Read ``{seg}/gt/vis_jy720_35.jsonl`` into a list of frame dicts."""
    gt_path = os.path.join(str(seg), "gt", "vis_jy720_35.jsonl")
    records: List[Dict[str, Any]] = []
    if not os.path.isfile(gt_path):
        return records
    with open(gt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_real_gt(jsonl_path: str | Path) -> List[Dict[str, Any]]:
    """Read a real-shot ``{window}.jsonl`` into a list of frame dicts."""
    records: List[Dict[str, Any]] = []
    if not os.path.isfile(str(jsonl_path)):
        return records
    with open(str(jsonl_path), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def list_real_frame_paths(real_root: str | Path, window: str) -> List[str]:
    """List sorted RGB frame paths for a real-shot window."""
    fdir = os.path.join(str(real_root), "frames", window)
    if not os.path.isdir(fdir):
        return []
    return sorted(
        p
        for p in glob.glob(os.path.join(fdir, "*"))
        if os.path.splitext(p)[1].lower() in (".jpg", ".jpeg", ".png")
    )


def load_init_states(real_root: str, init_json_path: Optional[str] = None) -> Dict[str, Any]:
    p = init_json_path or os.path.join(real_root, "real_init_states.json")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"real_init_states.json not found at {p}")
    with open(p, "r", encoding="utf-8") as f:
        doc = json.load(f)
    return doc.get("clips", doc)


def parse_clip_instances(clip_init: Dict[str, Any], total_frames: int) -> Dict[str, Dict[str, Any]]:
    inst_meta: Dict[str, Dict[str, Any]] = {}
    for iid, info in sorted((clip_init.get("instances") or {}).items()):
        init_f = info.get("init_frame")
        pts = info.get("init_points") or []
        if init_f is None or len(pts) == 0:
            continue
        init_f_int = int(init_f)
        if 0 <= init_f_int < total_frames:
            inst_meta[str(iid)] = {
                "init_frame": init_f_int,
                "source": str(info.get("source", "manual")),
                "init_points": np.asarray(pts, dtype=np.float32).reshape(-1, 2),
                "neg_points": np.asarray(info.get("neg_points") or [], dtype=np.float32).reshape(-1, 2)
                if (info.get("neg_points") or [])
                else None,
            }
    return inst_meta


def gt_box_512(gt_frame_rec: Dict[str, Any], iid: str, gt_mask_128: np.ndarray, img_hw: Tuple[int, int]) -> np.ndarray:
    inst_info = gt_frame_rec.get("instances", {}).get(iid)
    if inst_info is not None and inst_info.get("box"):
        b = inst_info["box"]
        sx = 512.0 / float(img_hw[1])
        sy = 512.0 / float(img_hw[0])
        return np.array([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], dtype=np.float32)
    return box_from_mask(gt_mask_128, side=512, thr=0.25)


# ---------------------------------------------------------------------------
# Clip Discovery & Zero-Leakage Splits
# ---------------------------------------------------------------------------


def seg_short_name(seg: str | Path) -> str:
    return os.path.basename(os.path.normpath(str(seg)))


def seg_prefix_name(seg: str | Path) -> str:
    sn = seg_short_name(seg)
    return sn.split("__", 1)[0] if "__" in sn else sn


def _resolve_seg_in_dir(root: str, name: str) -> Optional[str]:
    direct = os.path.join(root, name)
    if os.path.isdir(direct) and os.path.isfile(os.path.join(direct, "gt", "vis_jy720_35.jsonl")):
        return direct
    for sub in sorted(glob.glob(os.path.join(root, f"{name}__*"))):
        if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "gt", "vis_jy720_35.jsonl")):
            return sub
    for sub in sorted(glob.glob(os.path.join(root, "*", name))) + sorted(glob.glob(os.path.join(root, "*", f"{name}__*"))):
        if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "gt", "vis_jy720_35.jsonl")):
            return sub
    for sub in sorted(glob.glob(os.path.join(root, f"*{name}"))):
        if os.path.isdir(sub) and os.path.isfile(os.path.join(sub, "gt", "vis_jy720_35.jsonl")):
            return sub
    return None


def all_valid_sim_segs(root: str) -> List[str]:
    if not root or not os.path.isdir(root):
        return []
    found: List[str] = []
    for pat in (
        os.path.join(root, "*", "gt", "vis_jy720_35.jsonl"),
        os.path.join(root, "*", "*", "gt", "vis_jy720_35.jsonl"),
    ):
        for gt_p in sorted(glob.glob(pat)):
            found.append(os.path.dirname(os.path.dirname(gt_p)))
    seen = set()
    uniq = []
    for s in found:
        rp = os.path.realpath(s)
        if rp not in seen:
            seen.add(rp)
            uniq.append(s)
    return uniq


def discover_sim_train_clips(
    prod_dir: Optional[str] = None,
    pilot_dir: Optional[str] = None,
    split_json: Optional[str] = None,
    test_clips_dir: Optional[str] = None,
) -> List[str]:
    """Return simulated single-UAV training clips, strictly excluding official test clips."""
    prod_dir = get_default_data_path("sim_single") if prod_dir is None else prod_dir
    pilot_dir = get_default_data_path("sim_pilot") if pilot_dir is None else pilot_dir
    split_json = get_default_data_path("sim_split_json") if split_json is None else split_json
    test_clips_dir = get_default_data_path("sim_test_clips") if test_clips_dir is None else test_clips_dir
    if not prod_dir and not pilot_dir:
        return []
    test_names = set()
    train_val_names: List[str] = []

    if split_json and os.path.isfile(split_json):
        with open(split_json, "r", encoding="utf-8") as f:
            sp = json.load(f)
        for k in ("train", "val"):
            for item in sp.get(k, []):
                train_val_names.append(str(item))
        for item in sp.get("test", []):
            s = str(item)
            test_names.add(s)
            test_names.add(seg_short_name(s))
            test_names.add(seg_prefix_name(s))
            if "__" in s:
                test_names.add(s.split("__", 1)[1])
    elif prod_dir and os.path.isdir(prod_dir):
        raise FileNotFoundError(
            f"Official split JSON not found at {split_json!r}; refusing to load "
            f"prod_dir={prod_dir!r} without guaranteed test-set exclusion."
        )

    if test_clips_dir and os.path.isdir(test_clips_dir):
        for entry in os.listdir(test_clips_dir):
            test_names.add(entry)
            test_names.add(seg_prefix_name(entry))
            if "__" in entry:
                test_names.add(entry.split("__", 1)[1])
            rp = os.path.realpath(os.path.join(test_clips_dir, entry))
            test_names.add(rp)
            test_names.add(seg_short_name(rp))
            test_names.add(seg_prefix_name(rp))

    clips: List[str] = []
    seen_real = set()

    def _add_if_safe(seg_path: str) -> None:
        rp = os.path.realpath(seg_path)
        sn = seg_short_name(seg_path)
        r_sn = seg_short_name(rp)
        p_sn = seg_prefix_name(seg_path)
        rp_sn = seg_prefix_name(rp)
        if rp in test_names or sn in test_names or r_sn in test_names or p_sn in test_names or rp_sn in test_names:
            return
        if rp not in seen_real:
            seen_real.add(rp)
            clips.append(seg_path)

    if train_val_names and prod_dir and os.path.isdir(prod_dir):
        all_prod = all_valid_sim_segs(prod_dir)
        by_name: Dict[str, str] = {}
        for p in all_prod:
            by_name[seg_short_name(p)] = p
            by_name[seg_prefix_name(p)] = p
        for name in train_val_names:
            cand = _resolve_seg_in_dir(prod_dir, name)
            if cand is None:
                cand = by_name.get(seg_short_name(name)) or by_name.get(seg_prefix_name(name))
            if cand is None and "__" in name:
                cand = by_name.get(name.split("__", 1)[1])
            if cand is not None:
                _add_if_safe(cand)
    elif prod_dir and os.path.isdir(prod_dir):
        for p in all_valid_sim_segs(prod_dir):
            _add_if_safe(p)

    if pilot_dir and os.path.isdir(pilot_dir):
        for p in all_valid_sim_segs(pilot_dir):
            _add_if_safe(p)

    return clips


def discover_sim_dual_clips(
    dual_root: Optional[str] = None,
    split: str = "train",
) -> List[str]:
    """Discover dual-UAV simulation clips using the deterministic modulo-4 seed split rule."""
    root = get_default_data_path("sim_dual") if dual_root is None else dual_root
    if not root or not os.path.isdir(root):
        return []

    all_segs = sorted(all_valid_sim_segs(root))
    if not all_segs:
        return []

    mod_buckets: Dict[str, List[str]] = {"train": [], "dev": [], "test": []}
    for seg in all_segs:
        tail = seg_prefix_name(seg).split("_")[-1]
        if tail.isdigit() and int(tail) >= 20000:
            rem = (int(tail) - 20000) % 4
            if rem == 3:
                mod_buckets["test"].append(seg)
            elif rem == 1:
                mod_buckets["dev"].append(seg)
            else:
                mod_buckets["train"].append(seg)
        else:
            raise RuntimeError(f"Segments in {root} lack modulo-4 IDs >= 20000: {seg}")

    if split in ("test", "test_sim"):
        return mod_buckets["test"]
    if split in ("val", "dev", "dev_sim"):
        return mod_buckets["dev"]
    if split == "train":
        return mod_buckets["train"]
    raise ValueError(f"Unknown dual split={split!r}")


def discover_extra_sim_clips(
    extra_sim_dir: Optional[str] = None,
    extra_split_json: Optional[str] = None,
    official_split_json: Optional[str] = None,
    test_clips_dir: Optional[str] = None,
) -> Tuple[List[str], List[str], set[str]]:
    """Discover optional supplementary simulation clips while strictly excluding held-out splits."""
    if extra_sim_dir is None:
        extra_sim_dir = get_default_data_path("sim_extra")
    if extra_split_json is None:
        extra_split_json = get_default_data_path("sim_extra_split_json")
    if official_split_json is None:
        official_split_json = get_default_data_path("sim_split_json")
    if test_clips_dir is None:
        test_clips_dir = get_default_data_path("sim_test_clips")
    excluded_prefs: set[str] = set()
    split_p = extra_split_json
    if not split_p and extra_sim_dir:
        for cand_name in ("split_48.json", "split.json"):
            cand_sp = os.path.join(str(extra_sim_dir), cand_name)
            if os.path.isfile(cand_sp):
                split_p = cand_sp
                break

    allowed_train_prefs: Optional[set[str]] = None
    if split_p and os.path.isfile(split_p):
        with open(split_p, "r", encoding="utf-8") as f:
            esp = json.load(f)
        allowed_train_prefs = set()
        for k, vals in esp.items():
            if not isinstance(vals, list):
                continue
            if k == "train":
                for item in vals:
                    allowed_train_prefs.add(seg_prefix_name(str(item)))
                    allowed_train_prefs.add(seg_short_name(str(item)))
            else:
                for item in vals:
                    excluded_prefs.add(seg_prefix_name(str(item)))
                    excluded_prefs.add(seg_short_name(str(item)))

    if not extra_sim_dir or not os.path.isdir(extra_sim_dir):
        return [], [], excluded_prefs

    if official_split_json and os.path.isfile(official_split_json):
        with open(official_split_json, "r", encoding="utf-8") as f:
            osp = json.load(f)
        for item in osp.get("test", []):
            excluded_prefs.add(seg_prefix_name(str(item)))
            excluded_prefs.add(seg_short_name(str(item)))
    if test_clips_dir and os.path.isdir(test_clips_dir):
        for entry in os.listdir(test_clips_dir):
            if not entry.startswith("."):
                excluded_prefs.add(seg_prefix_name(entry))
                excluded_prefs.add(seg_short_name(entry))

    extra_single: List[str] = []
    extra_dual: List[str] = []
    seen_rp: set[str] = set()

    for seg in all_valid_sim_segs(str(extra_sim_dir)):
        rp = os.path.realpath(seg)
        if rp in seen_rp:
            continue
        pref = seg_prefix_name(seg)
        short = seg_short_name(seg)
        if pref in excluded_prefs or short in excluded_prefs:
            continue
        if allowed_train_prefs is not None and (pref not in allowed_train_prefs and short not in allowed_train_prefs):
            continue

        tail = pref.split("_")[-1]
        if pref.startswith("V4D_") and tail.isdigit() and int(tail) >= 20000:
            if (int(tail) - 20000) % 4 in (1, 3):
                excluded_prefs.add(pref)
                continue

        seen_rp.add(rp)
        is_dual = pref.startswith(("V4EV_dual_", "V4D_", "SIM_dual_"))
        if not is_dual:
            tj_p = os.path.join(seg, "gt", "targets.json")
            if os.path.isfile(tj_p):
                try:
                    with open(tj_p, "r", encoding="utf-8") as f:
                        tdoc = json.load(f)
                    tlist = tdoc.get("targets", tdoc) if isinstance(tdoc, dict) else tdoc
                    if isinstance(tlist, list) and len(tlist) >= 2:
                        is_dual = True
                except Exception:
                    pass
        if is_dual:
            extra_dual.append(seg)
        else:
            extra_single.append(seg)

    return extra_single, extra_dual, excluded_prefs


def discover_real_windows(
    real_root: Optional[str] = None,
    split: str = "train",
) -> List[str]:
    """Read window names from real-shot split txt files."""
    if real_root is None:
        real_root = get_default_data_path("real_labels")
    if not real_root:
        return []
    fname_map = {
        "train": "train_windows.txt",
        "dev": "dev_windows.txt",
        "val": "dev_windows.txt",
        "test_single": "test_single_windows.txt",
        "test_dual": "test_dual_windows.txt",
    }
    fname = fname_map.get(split, f"{split}_windows.txt")
    txt_path = os.path.join(str(real_root), fname)
    if not os.path.isfile(txt_path):
        return []
    windows: List[str] = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w and not w.startswith("#"):
                windows.append(w)
    return windows


# ---------------------------------------------------------------------------
# Synchronized Temporal Augmentations & Safe Negative Sampling
# ---------------------------------------------------------------------------


def build_affine_matrix(cx: float, cy: float, scale: float, side: int = 512, hflip: bool = False) -> np.ndarray:
    half = (side - 1) * 0.5
    inv_s = 1.0 / max(float(scale), 1e-4)
    ax = -inv_s if hflip else inv_s
    bx = (side - 1) - (half - cx * inv_s) if hflip else (half - cx * inv_s)
    ay = inv_s
    by = half - cy * inv_s
    return np.array([[ax, 0.0, bx], [0.0, ay, by]], dtype=np.float32)


def _scale_affine_for_resolution(M_full: np.ndarray, full_size: int, out_size: int) -> np.ndarray:
    if full_size == out_size:
        return M_full.copy()
    r = float(out_size) / float(full_size)
    ax = float(M_full[0, 0])
    ay = float(M_full[1, 1])
    bx_full = float(M_full[0, 2])
    by_full = float(M_full[1, 2])
    bx_out = r * (bx_full + ax * (0.5 / r - 0.5) + 0.5) - 0.5
    by_out = r * (by_full + ay * (0.5 / r - 0.5) + 0.5) - 0.5
    return np.array([[ax, 0.0, bx_out], [0.0, ay, by_out]], dtype=np.float32)


def transform_points_affine(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    out = np.empty_like(pts)
    out[..., 0] = pts[..., 0] * M[0, 0] + pts[..., 1] * M[0, 1] + M[0, 2]
    out[..., 1] = pts[..., 0] * M[1, 0] + pts[..., 1] * M[1, 1] + M[1, 2]
    return out


def transform_box_affine(box: np.ndarray, M: np.ndarray, side: int = 512) -> np.ndarray:
    x0, y0, x1, y1 = [float(v) for v in box]
    if x1 <= x0 or y1 <= y0:
        return np.zeros(4, dtype=np.float32)
    corners = np.array([[x0, y0], [x1, y1]], dtype=np.float32)
    tc = transform_points_affine(corners, M)
    nx0 = float(np.clip(min(tc[0, 0], tc[1, 0]), 0.0, float(side)))
    nx1 = float(np.clip(max(tc[0, 0], tc[1, 0]), 0.0, float(side)))
    ny0 = float(np.clip(min(tc[0, 1], tc[1, 1]), 0.0, float(side)))
    ny1 = float(np.clip(max(tc[0, 1], tc[1, 1]), 0.0, float(side)))
    if nx1 <= nx0 or ny1 <= ny0:
        return np.zeros(4, dtype=np.float32)
    return np.array([nx0, ny0, nx1, ny1], dtype=np.float32)


def apply_affine_warp_sequence(
    rgbs: np.ndarray,
    evcs: np.ndarray,
    masks: np.ndarray,
    other_masks: np.ndarray,
    kps: np.ndarray,
    kps_vis: np.ndarray,
    boxes: np.ndarray,
    other_boxes: np.ndarray,
    scales: Sequence[float],
    centers: Sequence[Tuple[float, float]],
    hflip: bool = False,
    side: int = 512,
    mask_size: int = 128,
    rgb_border_mode: int = cv2.BORDER_REPLICATE,
) -> Dict[str, np.ndarray]:
    """Synchronously warp a T-frame sequence of RGB, events, masks, boxes, and keypoints."""
    T = rgbs.shape[0]
    out_rgbs = np.empty_like(rgbs)
    out_evcs = np.empty_like(evcs)
    out_masks = np.empty_like(masks)
    out_other_masks = np.empty_like(other_masks)
    out_kps = np.empty_like(kps)
    out_kps_vis = np.empty_like(kps_vis)
    out_boxes = np.empty_like(boxes)
    out_other_boxes = np.empty_like(other_boxes)

    for t in range(T):
        cx, cy = centers[t]
        sc = float(scales[t])
        M_full = build_affine_matrix(cx, cy, sc, side=side, hflip=hflip)
        M_low = _scale_affine_for_resolution(M_full, full_size=side, out_size=mask_size)

        out_rgbs[t] = cv2.warpAffine(rgbs[t], M_full, (side, side), flags=cv2.INTER_LINEAR, borderMode=rgb_border_mode)
        out_masks[t] = np.clip(
            cv2.warpAffine(masks[t], M_low, (mask_size, mask_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0),
            0.0,
            1.0,
        )
        out_other_masks[t] = np.clip(
            cv2.warpAffine(other_masks[t], M_low, (mask_size, mask_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0),
            0.0,
            1.0,
        )
        for c in range(evcs.shape[1]):
            out_evcs[t, c] = cv2.warpAffine(
                evcs[t, c], M_low, (mask_size, mask_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
            )

        tkp = transform_points_affine(kps[t], M_full)
        in_bounds = (
            (tkp[:, 0] >= 0.0) & (tkp[:, 0] <= float(side - 1)) & (tkp[:, 1] >= 0.0) & (tkp[:, 1] <= float(side - 1))
        ).astype(np.float32)
        out_kps[t] = tkp
        out_kps_vis[t] = kps_vis[t] * in_bounds
        out_boxes[t] = transform_box_affine(boxes[t], M_full, side=side)
        out_other_boxes[t] = transform_box_affine(other_boxes[t], M_full, side=side)

    return {
        "rgbs": out_rgbs,
        "evcs": out_evcs,
        "masks": out_masks,
        "other_masks": out_other_masks,
        "kps": out_kps,
        "kps_vis": out_kps_vis,
        "boxes": out_boxes,
        "other_boxes": out_other_boxes,
    }


def sample_progressive_zoom_params(
    T: int,
    boxes: np.ndarray,
    side: int = 512,
    rng: Optional[random.Random] = None,
) -> Tuple[List[float], List[Tuple[float, float]]]:
    rng = rng or random.Random()
    zoom_in = rng.random() < 0.6
    if zoom_in:
        s_start, s_end = rng.uniform(0.92, 1.0), rng.uniform(0.50, 0.72)
    else:
        s_start, s_end = rng.uniform(0.52, 0.74), rng.uniform(0.92, 1.0)

    jitter_x = rng.uniform(-32.0, 32.0)
    jitter_y = rng.uniform(-32.0, 32.0)
    half = (side - 1) * 0.5
    scales: List[float] = []
    centers: List[Tuple[float, float]] = []
    last_cx, last_cy = half, half
    for t in range(T):
        alpha = float(t) / max(1, T - 1)
        sc = s_start + (s_end - s_start) * alpha
        b = boxes[t]
        if b[2] > b[0] and b[3] > b[1]:
            tcx, tcy = 0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3]))
            last_cx, last_cy = tcx, tcy
        else:
            tcx, tcy = last_cx, last_cy
        w_tgt = 1.0 - sc
        cx = half * (1.0 - w_tgt) + (tcx + jitter_x) * w_tgt
        cy = half * (1.0 - w_tgt) + (tcy + jitter_y) * w_tgt
        margin = 0.5 * sc * side
        scales.append(sc)
        centers.append((float(np.clip(cx, margin, side - margin)), float(np.clip(cy, margin, side - margin))))
    return scales, centers


def sample_progressive_oov_params(
    T: int,
    boxes: np.ndarray,
    side: int = 512,
    rng: Optional[random.Random] = None,
) -> Tuple[List[float], List[Tuple[float, float]]]:
    rng = rng or random.Random()
    oov_frames = rng.choice([2, 3]) if T >= 5 else 1
    pan_start = max(1, T - oov_frames - 1)
    half = (side - 1) * 0.5
    tcx, tcy = half, half
    for t in range(pan_start, -1, -1):
        b = boxes[t]
        if b[2] > b[0] and b[3] > b[1]:
            tcx, tcy = 0.5 * (float(b[0]) + float(b[2])), 0.5 * (float(b[1]) + float(b[3]))
            break

    angle = rng.uniform(0.0, 2.0 * math.pi)
    dx, dy = math.cos(angle), math.sin(angle)
    sc = rng.uniform(0.70, 0.85)
    max_shift = sc * side * 0.85 + 48.0

    scales: List[float] = []
    centers: List[Tuple[float, float]] = []
    for t in range(T):
        frac = 0.0 if t <= pan_start else float(t - pan_start) / max(1, T - 1 - pan_start)
        scales.append(sc)
        centers.append((tcx + dx * max_shift * frac, tcy + dy * max_shift * frac))
    return scales, centers


def apply_photometric_jitter(
    rgbs: np.ndarray,
    rng: Optional[random.Random] = None,
    domain_aug: bool = False,
) -> np.ndarray:
    rng = rng or random.Random()
    if domain_aug:
        alpha, beta = rng.uniform(0.78, 1.22), rng.uniform(-24.0, 24.0)
    else:
        alpha, beta = rng.uniform(0.88, 1.12), rng.uniform(-14.0, 14.0)
    out = rgbs.astype(np.float32) * alpha + beta
    if domain_aug and rng.random() < 0.25:
        gamma = rng.uniform(0.75, 1.35)
        out = 255.0 * np.power(np.clip(out / 255.0, 0.0, 1.0), gamma)
    out_u8 = np.clip(out, 0.0, 255.0).astype(np.uint8)
    if domain_aug and rng.random() < 0.20:
        gray = np.round(0.299 * out_u8[..., 0] + 0.587 * out_u8[..., 1] + 0.114 * out_u8[..., 2]).astype(np.uint8)
        out_u8 = np.stack([gray, gray, gray], axis=-1)
    if domain_aug and rng.random() < 0.20:
        H, W = out_u8.shape[1], out_u8.shape[2]
        small_w, small_h = max(64, W // 2), max(64, H // 2)
        blurred = np.empty_like(out_u8)
        for t in range(out_u8.shape[0]):
            tmp = cv2.resize(out_u8[t], (small_w, small_h), interpolation=cv2.INTER_AREA)
            blurred[t] = cv2.resize(tmp, (W, H), interpolation=cv2.INTER_LINEAR)
        out_u8 = blurred
    return out_u8


def sample_safe_negative_points(
    mask_128: np.ndarray,
    other_mask_128: Optional[np.ndarray] = None,
    k_neg: int = 4,
    halo_px_512: int = 8,
    side: int = 512,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Sample ``k_neg`` safe background/distractor points strictly outside an 8 px target halo."""
    rng = rng or np.random.default_rng()
    ms = mask_128.shape[0]
    scale = float(side) / float(ms)
    halo_low = max(1, int(math.ceil(halo_px_512 / scale)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * halo_low + 1, 2 * halo_low + 1))
    fg = (mask_128 > 0.05).astype(np.uint8)
    valid_bg = ~(cv2.dilate(fg, kernel, iterations=1) > 0)

    pts: List[Tuple[float, float]] = []
    if other_mask_128 is not None:
        oys, oxs = np.nonzero((other_mask_128 > 0.3) & valid_bg)
        if len(oys) > 0:
            n_other = min(max(1, k_neg // 2), len(oys))
            idx = rng.choice(len(oys), size=n_other, replace=False)
            for i in idx:
                pts.append(((float(oxs[i]) + 0.5) * scale, (float(oys[i]) + 0.5) * scale))

    rem = k_neg - len(pts)
    if rem > 0:
        ys, xs = np.nonzero(valid_bg)
        if len(ys) > 0:
            idx = rng.choice(len(ys), size=rem, replace=len(ys) < rem)
            for i in idx:
                pts.append(((float(xs[i]) + 0.5) * scale, (float(ys[i]) + 0.5) * scale))
        else:
            for _ in range(rem):
                pts.append((float(rng.uniform(4.0, side - 4.0)), float(rng.uniform(4.0, side - 4.0))))

    return np.asarray(pts[:k_neg], dtype=np.float32)


def purify_mask_128(
    mask_128: np.ndarray,
    side: int = 512,
    thr: float = 0.25,
    ref_xy: Optional[Sequence[float] | np.ndarray] = None,
    min_speckle_px: int = 3,
    max_blob_dist_512: float = 90.0,
) -> np.ndarray:
    """Filter isolated speckles and distant disconnected blobs from a ``128x128`` mask."""
    arr = np.asarray(mask_128, dtype=np.float32)
    fg = (arr > thr).astype(np.uint8)
    if int(fg.sum()) == 0:
        return np.zeros_like(arr, dtype=np.float32)

    h, w = arr.shape[:2]
    sx = float(side) / float(w)
    sy = float(side) / float(h)
    num_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num_cc <= 1:
        return np.zeros_like(arr, dtype=np.float32)

    rx_ry: Optional[Tuple[float, float]] = None
    if ref_xy is not None:
        r_arr = np.asarray(ref_xy, dtype=np.float64).reshape(-1)
        if r_arr.size >= 2 and np.all(np.isfinite(r_arr[:2])):
            rx_ry = (float(r_arr[0]), float(r_arr[1]))

    comp_info: Dict[int, Dict[str, Any]] = {}
    for cid in range(1, num_cc):
        vals = arr[labels == cid]
        comp_info[cid] = {
            "area": int(stats[cid, cv2.CC_STAT_AREA]),
            "box": (
                float(stats[cid, cv2.CC_STAT_LEFT]) * sx,
                float(stats[cid, cv2.CC_STAT_TOP]) * sy,
                float(stats[cid, cv2.CC_STAT_LEFT] + stats[cid, cv2.CC_STAT_WIDTH]) * sx,
                float(stats[cid, cv2.CC_STAT_TOP] + stats[cid, cv2.CC_STAT_HEIGHT]) * sy,
            ),
            "center": ((float(centroids[cid, 0]) + 0.5) * sx, (float(centroids[cid, 1]) + 0.5) * sy),
            "mass": float(vals.sum()),
            "peak": float(vals.max()),
        }

    if rx_ry is not None:
        rx, ry = rx_ry
        in_range = [
            cid
            for cid, inf in comp_info.items()
            if math.hypot(inf["center"][0] - rx, inf["center"][1] - ry) <= max_blob_dist_512
        ]
        if in_range:
            c_main = max(
                in_range,
                key=lambda cid: (
                    comp_info[cid]["mass"]
                    * comp_info[cid]["peak"]
                    / (1.0 + 0.02 * math.hypot(comp_info[cid]["center"][0] - rx, comp_info[cid]["center"][1] - ry))
                ),
            )
        else:
            substantial = [cid for cid, inf in comp_info.items() if inf["area"] >= max(min_speckle_px, 3)]
            if not substantial:
                return np.zeros_like(arr, dtype=np.float32)
            c_main = max(substantial, key=lambda cid: (comp_info[cid]["mass"], comp_info[cid]["peak"]))
            if math.hypot(comp_info[c_main]["center"][0] - rx, comp_info[c_main]["center"][1] - ry) > max_blob_dist_512:
                return np.zeros_like(arr, dtype=np.float32)
    else:
        c_main = max(comp_info.keys(), key=lambda cid: (comp_info[cid]["mass"], comp_info[cid]["peak"]))

    main_cx, main_cy = comp_info[c_main]["center"]
    mx0, my0, mx1, my1 = comp_info[c_main]["box"]
    keep_cids = [c_main]

    for cid, inf in comp_info.items():
        if cid == c_main:
            continue
        ccx, ccy = inf["center"]
        if math.hypot(ccx - main_cx, ccy - main_cy) > max_blob_dist_512:
            continue
        bx0, by0, bx1, by1 = inf["box"]
        edge_gap = math.hypot(max(0.0, bx0 - mx1, mx0 - bx1), max(0.0, by0 - my1, my0 - by1))
        if inf["area"] < min_speckle_px and edge_gap > 12.0:
            continue
        if edge_gap > 28.0:
            continue
        keep_cids.append(cid)

    return np.where(np.isin(labels, keep_cids), arr, 0.0).astype(np.float32)


def box_from_mask(
    mask_128: np.ndarray,
    side: int = 512,
    thr: float = 0.25,
    ref_xy: Optional[Sequence[float] | np.ndarray] = None,
    min_speckle_px: int = 3,
    max_blob_dist_512: float = 90.0,
) -> np.ndarray:
    """Compute speckle-filtered ``[x0, y0, x1, y1]`` in ``side`` coords from a ``128x128`` mask."""
    clean = purify_mask_128(
        mask_128,
        side=side,
        thr=thr,
        ref_xy=ref_xy,
        min_speckle_px=min_speckle_px,
        max_blob_dist_512=max_blob_dist_512,
    )
    ys, xs = np.nonzero(clean > thr)
    if len(ys) == 0:
        return np.zeros(4, dtype=np.float32)
    sx = float(side) / float(clean.shape[1])
    sy = float(side) / float(clean.shape[0])
    return np.array(
        [
            float(xs.min()) * sx,
            float(ys.min()) * sy,
            float(xs.max() + 1) * sx,
            float(ys.max() + 1) * sy,
        ],
        dtype=np.float32,
    )


def synth_kps_from_mask_or_box(
    mask_128: np.ndarray,
    box: np.ndarray,
    num_kps: int = NUM_SEMANTIC_KPS,
    side: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize ``num_kps`` anchor points inside a target mask (or box fallback)."""
    ys, xs = np.nonzero(mask_128 > 0.3)
    scale = float(side) / float(mask_128.shape[0])
    kps = np.zeros((num_kps, 2), dtype=np.float32)
    vis = np.zeros((num_kps,), dtype=np.float32)
    if len(ys) > 0:
        cy = float(ys.mean() + 0.5) * scale
        cx = float(xs.mean() + 0.5) * scale
        kps[0] = [cx, cy]
        vis[0] = 1.0
        order = np.argsort(xs + ys * 1000)
        sel = np.linspace(0, len(order) - 1, num=num_kps, dtype=np.int64)
        for i in range(1, num_kps):
            j = order[sel[i]]
            kps[i] = [(float(xs[j]) + 0.5) * scale, (float(ys[j]) + 0.5) * scale]
            vis[i] = 1.0
    elif box[2] > box[0] and box[3] > box[1]:
        x0, y0, x1, y1 = [float(v) for v in box]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        dx, dy = 0.25 * (x1 - x0), 0.25 * (y1 - y0)
        offsets = [(0, 0), (-1, -1), (1, -1), (-1, 1), (1, 1), (0, -1), (0, 1), (-1, 0)]
        for i in range(num_kps):
            ox, oy = offsets[i % len(offsets)]
            kps[i] = [cx + ox * dx, cy + oy * dy]
            vis[i] = 1.0
    return kps, vis


# ---------------------------------------------------------------------------
# Clip Records & CausalWindowDataset
# ---------------------------------------------------------------------------


class _SimClipRecord:
    def __init__(self, seg_dir: str, source: str, events_dir: Optional[str] = None):
        self.seg_dir = seg_dir
        self.source = source
        self.short_name = seg_short_name(seg_dir)
        self.prefix_name = seg_prefix_name(seg_dir)
        self.gt = load_sim_gt(seg_dir)
        self.num_frames = len(self.gt)
        self.events_path: Optional[str] = resolve_sim_events_path(events_dir, seg_dir)

        self.rigid_surface_indices: Dict[int, set[int]] = {}
        tjson_p = os.path.join(seg_dir, "gt", "targets.json")
        if os.path.isfile(tjson_p):
            try:
                with open(tjson_p, "r", encoding="utf-8") as f:
                    tdoc = json.load(f)
                tlist = tdoc.get("targets", tdoc) if isinstance(tdoc, dict) else tdoc
                if isinstance(tlist, list):
                    for idx_t, titem in enumerate(tlist):
                        tid_val = int(titem.get("id", titem.get("target_id", idx_t + 1)))
                        ss = titem.get("surface_samples") or {}
                        zones = ss.get("zone") if isinstance(ss, dict) else None
                        if isinstance(zones, list):
                            self.rigid_surface_indices[tid_val] = {
                                s_i for s_i, z in enumerate(zones) if int(z) in RIGID_SURFACE_ZONES
                            }
            except Exception:
                self.rigid_surface_indices = {}

        tap_p = os.path.join(seg_dir, "exports", "tapvid", "vis_jy720_35.npz")
        self.tapvid_npz_path: Optional[str] = tap_p if os.path.isfile(tap_p) else None
        self._rigid_tracks_cache: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None

        self.target_ids: List[int] = []
        self.vis_frames: Dict[int, List[int]] = {}
        for fi, rec in enumerate(self.gt):
            for t in rec.get("targets", []):
                tid = int(t.get("target_id", 1))
                if tid not in self.vis_frames:
                    self.vis_frames[tid] = []
                    self.target_ids.append(tid)
                vf = float(t.get("visible_fraction", 0.0))
                in_fov = bool(t.get("in_fov", True))
                trunc = float(t.get("truncation_ratio", 0.0))
                area_vis = float(t.get("area_px_visible", 999.0))
                cpx = t.get("centroid_px")
                bx = t.get("bbox_amodal_xyxy")
                if cpx and len(cpx) >= 2:
                    cx_a, cy_a = float(cpx[0]), float(cpx[1])
                elif bx and len(bx) >= 4:
                    cx_a, cy_a = 0.5 * (float(bx[0]) + float(bx[2])), 0.5 * (float(bx[1]) + float(bx[3]))
                else:
                    cx_a, cy_a = 256.0, 256.0
                if (
                    in_fov
                    and vf > 0.15
                    and trunc < 0.50
                    and area_vis >= 24.0
                    and (8.0 <= cx_a <= 504.0)
                    and (8.0 <= cy_a <= 504.0)
                ):
                    self.vis_frames[tid].append(fi)

    def get_rigid_surface_tracks(self, tid: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self.tapvid_npz_path is None:
            return None
        if self._rigid_tracks_cache is None:
            cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            try:
                with np.load(self.tapvid_npz_path, allow_pickle=False) as z:
                    t_kind = z["track_kind"]
                    t_tid = z["track_target_id"]
                    t_sidx = z["track_surface_idx"]
                    xy_all = z["tracks_xy_px"].astype(np.float32)
                    vis_all = ~z["occluded"].astype(bool)
                    for cand_tid in self.target_ids:
                        allowed = self.rigid_surface_indices.get(cand_tid)
                        rows = np.flatnonzero((t_tid == cand_tid) & (t_kind == "surface") & (t_sidx >= 0))
                        if allowed is not None:
                            rows = np.asarray([r for r in rows if int(t_sidx[r]) in allowed], dtype=np.int64)
                        if len(rows) > 0:
                            cache[cand_tid] = (xy_all[rows], vis_all[rows])
            except Exception:
                cache = {}
            self._rigid_tracks_cache = cache
        return self._rigid_tracks_cache.get(tid)

    def get_target_entry(self, frame_idx: int, tid: int) -> Optional[Dict[str, Any]]:
        if frame_idx < 0 or frame_idx >= self.num_frames:
            return None
        for t in self.gt[frame_idx].get("targets", []):
            if int(t.get("target_id", 1)) == tid:
                return t
        return None


class _RealWindowRecord:
    def __init__(self, real_root: str, window: str):
        self.real_root = real_root
        self.window = window
        self.source = "real"
        self.frame_paths = list_real_frame_paths(real_root, window)
        self.jsonl_path = os.path.join(real_root, "out", "labels", f"{window}.jsonl")
        self.masks_path = os.path.join(real_root, "out", "labels", f"{window}_masks.npz")
        self.events_path = resolve_real_events_path(real_root, window)
        pt_cand = os.path.join(real_root, "point_tracks", f"{window}_points.json")
        self.points_path = pt_cand if os.path.isfile(pt_cand) else None

        self.gt = load_real_gt(self.jsonl_path)
        self.num_frames = min(len(self.frame_paths), len(self.gt))

        self.pt_instances: Dict[str, Dict[str, Any]] = {}
        self.pt_frames: Dict[str, Dict[str, Any]] = {}
        if self.points_path is not None:
            try:
                with open(self.points_path, "r", encoding="utf-8") as f:
                    pt_doc = json.load(f)
                self.pt_instances = pt_doc.get("instances") or {}
                self.pt_frames = pt_doc.get("frames") or {}
            except Exception:
                self.pt_instances = {}
                self.pt_frames = {}

        self.inst_keys: List[str] = []
        self.vis_frames: Dict[str, List[int]] = {}
        self.pt_vis_frames: Dict[str, List[int]] = {}
        for fi in range(self.num_frames):
            insts = self.gt[fi].get("instances", {})
            pfr = self.pt_frames.get(str(fi), {})
            for k, v in insts.items():
                if k not in self.vis_frames:
                    self.vis_frames[k] = []
                    self.pt_vis_frames[k] = []
                    self.inst_keys.append(k)
                if v.get("state", "visible") == "visible" and float(v.get("area", 1.0)) > 4.0:
                    self.vis_frames[k].append(fi)
                    pinfo = pfr.get(k)
                    if pinfo is not None:
                        pvis = pinfo.get("vis") or []
                        if len(pvis) > 0 and any(bool(x) for x in pvis):
                            self.pt_vis_frames[k].append(fi)


class CausalWindowDataset(Dataset):
    """T-frame causal sliding-window dataset supporting 3-phase curriculum training."""

    def __init__(
        self,
        phase: str = "1a",
        window_len: int = 8,
        use_events: bool = True,
        k_neg: int = 4,
        hard_neg_prob: float = 0.15,
        epoch_len: int = 16000,
        seed: int = 42,
        prod_dir: Optional[str] = None,
        pilot_dir: Optional[str] = None,
        split_json: Optional[str] = None,
        test_clips_dir: Optional[str] = None,
        v4_events_dir: Optional[str] = None,
        dual_root: Optional[str] = None,
        dual_events_dir: Optional[str] = None,
        real_root: Optional[str] = None,
        extra_sim_dir: Optional[str] = None,
        extra_events_dir: Optional[str] = None,
        extra_split_json: Optional[str] = None,
        extra_single_weight: float = 0.45,
        extra_dual_weight: float = 0.50,
        surface_kp_prob: float = 0.50,
        augment: bool = True,
        real_weight: float = 0.40,
        use_real_points: bool = True,
        var_q_prompt: bool = True,
        domain_aug: bool = True,
        oov_prob: float = 0.25,
        adaptive_neg_radius: bool = False,
    ):
        super().__init__()
        prod_dir = get_default_data_path("sim_single") if prod_dir is None else prod_dir
        pilot_dir = get_default_data_path("sim_pilot") if pilot_dir is None else pilot_dir
        split_json = get_default_data_path("sim_split_json") if split_json is None else split_json
        test_clips_dir = get_default_data_path("sim_test_clips") if test_clips_dir is None else test_clips_dir
        v4_events_dir = get_default_data_path("sim_events") if v4_events_dir is None else v4_events_dir
        dual_root = get_default_data_path("sim_dual") if dual_root is None else dual_root
        dual_events_dir = get_default_data_path("sim_dual_events") if dual_events_dir is None else dual_events_dir
        real_root = get_default_data_path("real_labels") if real_root is None else real_root
        extra_sim_dir = get_default_data_path("sim_extra") if extra_sim_dir is None else extra_sim_dir
        extra_events_dir = get_default_data_path("sim_extra_events") if extra_events_dir is None else extra_events_dir
        extra_split_json = get_default_data_path("sim_extra_split_json") if extra_split_json is None else extra_split_json

        self.phase = str(phase)
        self.window_len = int(window_len)
        self.use_events = bool(use_events)
        self.k_neg = int(k_neg)
        self.hard_neg_prob = float(hard_neg_prob)
        self.epoch_len = int(epoch_len)
        self.seed = int(seed)
        self._epoch = 0
        self.augment = bool(augment)
        self.adaptive_neg_radius = bool(adaptive_neg_radius)
        self.real_weight = float(real_weight)
        self.extra_single_weight = float(np.clip(extra_single_weight, 0.0, 0.90))
        self.extra_dual_weight = float(np.clip(extra_dual_weight, 0.0, 0.90))
        self.surface_kp_prob = float(np.clip(surface_kp_prob, 0.0, 1.0))
        self.use_real_points = bool(use_real_points)
        self.var_q_prompt = bool(var_q_prompt)
        self.domain_aug = bool(domain_aug)
        self.oov_prob = float(np.clip(oov_prob, 0.0, 0.70))
        self.side = 512
        self.mask_size = 128

        sim_segs = discover_sim_train_clips(
            prod_dir=prod_dir, pilot_dir=pilot_dir, split_json=split_json, test_clips_dir=test_clips_dir
        )
        self.sim_single_base: List[_SimClipRecord] = [
            rec
            for rec in (_SimClipRecord(s, "sim_single", v4_events_dir) for s in sim_segs)
            if rec.num_frames >= self.window_len and any(len(v) > 0 for v in rec.vis_frames.values())
        ]

        extra_s_segs, extra_d_segs, self.extra_excluded_prefs = discover_extra_sim_clips(
            extra_sim_dir=extra_sim_dir,
            extra_split_json=extra_split_json,
            official_split_json=split_json,
            test_clips_dir=test_clips_dir,
        )
        eff_extra_ev_dir = extra_events_dir or v4_events_dir
        self.sim_single_extra: List[_SimClipRecord] = [
            rec
            for rec in (_SimClipRecord(s, "sim_single_extra", eff_extra_ev_dir) for s in extra_s_segs)
            if rec.num_frames >= self.window_len and any(len(v) > 0 for v in rec.vis_frames.values())
        ]
        self.sim_single: List[_SimClipRecord] = list(self.sim_single_base) + list(self.sim_single_extra)

        self.sim_dual_base: List[_SimClipRecord] = []
        self.sim_dual_extra: List[_SimClipRecord] = []
        self.sim_dual: List[_SimClipRecord] = []
        self.real_clips: List[_RealWindowRecord] = []
        if self.phase == "2":
            dual_segs = discover_sim_dual_clips(dual_root=dual_root, split="train")
            self.sim_dual_base = [
                rec
                for rec in (_SimClipRecord(s, "sim_dual", dual_events_dir) for s in dual_segs)
                if rec.num_frames >= self.window_len and any(len(v) > 0 for v in rec.vis_frames.values())
            ]
            self.sim_dual_extra = [
                rec
                for rec in (_SimClipRecord(s, "sim_dual_extra", extra_events_dir or dual_events_dir) for s in extra_d_segs)
                if rec.num_frames >= self.window_len and any(len(v) > 0 for v in rec.vis_frames.values())
            ]
            self.sim_dual = list(self.sim_dual_base) + list(self.sim_dual_extra)
            real_wins = discover_real_windows(real_root=real_root, split="train")
            self.real_clips = [
                rec
                for rec in (_RealWindowRecord(real_root, w) for w in real_wins)
                if rec.num_frames >= self.window_len and any(len(v) > 0 for v in rec.vis_frames.values())
            ]

        self._buckets: List[Tuple[str, float, list]] = []
        if self.phase == "2":
            rw = float(np.clip(self.real_weight, 0.05, 0.80))
            sim_rem = 1.0 - rw
            sim_s_tot = sim_rem * (5.0 / 8.0)
            sim_d_tot = sim_rem * (3.0 / 8.0)
            raw: List[Tuple[str, float, list]] = []
            if self.sim_single_base and self.sim_single_extra:
                raw.append(("sim_single", sim_s_tot * (1.0 - self.extra_single_weight), self.sim_single_base))
                raw.append(("sim_single_extra", sim_s_tot * self.extra_single_weight, self.sim_single_extra))
            else:
                raw.append(("sim_single", sim_s_tot, self.sim_single))

            if self.sim_dual_base and self.sim_dual_extra:
                raw.append(("sim_dual", sim_d_tot * (1.0 - self.extra_dual_weight), self.sim_dual_base))
                raw.append(("sim_dual_extra", sim_d_tot * self.extra_dual_weight, self.sim_dual_extra))
            else:
                raw.append(("sim_dual", sim_d_tot, self.sim_dual))

            raw.append(("real", rw, self.real_clips))
            total_w = sum(w for _, w, lst in raw if len(lst) > 0)
            for name, w, lst in raw:
                if len(lst) > 0 and total_w > 0:
                    self._buckets.append((name, w / total_w, lst))
        else:
            if self.sim_single_base and self.sim_single_extra:
                w_ext = self.extra_single_weight
                self._buckets.append(("sim_single", 1.0 - w_ext, self.sim_single_base))
                self._buckets.append(("sim_single_extra", w_ext, self.sim_single_extra))
            elif self.sim_single:
                self._buckets.append(("sim_single", 1.0, self.sim_single))

        if not self._buckets:
            raise RuntimeError(
                f"No valid training clips found for phase={self.phase}. "
                f"Checked prod_dir={prod_dir!r}, pilot_dir={pilot_dir!r}, "
                f"dual_root={dual_root!r}, real_root={real_root!r}."
            )

    def __len__(self) -> int:
        return self.epoch_len

    def _pick_bucket(self, rng: random.Random) -> Tuple[str, Any]:
        u = rng.random()
        acc = 0.0
        for name, w, lst in self._buckets:
            acc += w
            if u <= acc:
                return name, rng.choice(lst)
        name, _, lst = self._buckets[-1]
        return name, rng.choice(lst)

    def _sample_window_indices(self, num_frames: int, vis_frames: List[int], rng: random.Random) -> Tuple[List[int], int]:
        T = self.window_len
        max_stride = max(1, min(3, (num_frames - 1) // max(1, T - 1)))
        stride = rng.randint(1, max_stride)
        span = (T - 1) * stride
        valid_starts = [f for f in vis_frames if f + span < num_frames]
        if valid_starts:
            t0 = rng.choice(valid_starts)
        else:
            stride = 1
            valid_starts = [f for f in vis_frames if f + (T - 1) < num_frames]
            t0 = rng.choice(valid_starts) if valid_starts else max(0, min(vis_frames[0] if vis_frames else 0, num_frames - T))
        return [t0 + i * stride for i in range(T)], stride

    def _load_sim_window(self, rec: _SimClipRecord, rng: random.Random) -> Dict[str, Any]:
        valid_tids = [tid for tid, fs in rec.vis_frames.items() if len(fs) > 0]
        tid = rng.choice(valid_tids)
        other_tids = [t for t in rec.target_ids if t != tid]
        other_tid = other_tids[0] if other_tids else None
        frame_indices, stride = self._sample_window_indices(rec.num_frames, rec.vis_frames[tid], rng)
        T = self.window_len

        def _sensor_z(ent: Optional[Dict[str, Any]]) -> float:
            if ent is None:
                return 1e6
            ps = ent.get("position_sensor")
            if isinstance(ps, (list, tuple)) and len(ps) >= 3:
                return float(ps[2])
            return float(ent.get("range_m", 1e6))

        if other_tid is not None:
            f0 = frame_indices[0]
            m0_a = load_sim_mask(rec.seg_dir, f0, target_id=tid, out_size=self.mask_size)
            m0_b = load_sim_mask(rec.seg_dir, f0, target_id=other_tid, out_size=self.mask_size)
            if _sensor_z(rec.get_target_entry(f0, other_tid)) < _sensor_z(rec.get_target_entry(f0, tid)):
                m0_a_occ = m0_a * (1.0 - np.clip(m0_b, 0.0, 1.0))
                if float(m0_a_occ.sum()) <= 1.0 and float(m0_b.sum()) > 1.0:
                    tid, other_tid = other_tid, tid

        events_mmap = None
        if self.use_events and rec.events_path is not None:
            try:
                events_mmap = np.load(rec.events_path, mmap_mode="r")
            except Exception:
                events_mmap = None

        rgbs = np.zeros((T, self.side, self.side, 3), dtype=np.uint8)
        evcs = np.zeros((T, 2, self.mask_size, self.mask_size), dtype=np.float32)
        masks = np.zeros((T, self.mask_size, self.mask_size), dtype=np.float32)
        other_masks = np.zeros((T, self.mask_size, self.mask_size), dtype=np.float32)
        kps = np.zeros((T, NUM_SEMANTIC_KPS, 2), dtype=np.float32)
        kps_vis = np.zeros((T, NUM_SEMANTIC_KPS), dtype=np.float32)
        boxes = np.zeros((T, 4), dtype=np.float32)
        other_boxes = np.zeros((T, 4), dtype=np.float32)

        rigid_sel: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if rng.random() < self.surface_kp_prob:
            r_data = rec.get_rigid_surface_tracks(tid)
            if r_data is not None:
                r_xy, r_vis = r_data
                f0 = frame_indices[0]
                if f0 < r_xy.shape[1] and max(frame_indices) < r_xy.shape[1]:
                    vis0_idxs = np.flatnonzero(
                        r_vis[:, f0]
                        & (r_xy[:, f0, 0] >= 0.0)
                        & (r_xy[:, f0, 0] <= float(self.side - 1))
                        & (r_xy[:, f0, 1] >= 0.0)
                        & (r_xy[:, f0, 1] <= float(self.side - 1))
                    ).tolist()
                    if len(vis0_idxs) >= NUM_SEMANTIC_KPS:
                        chosen_r = [rng.choice(vis0_idxs)]
                        pts_f0 = r_xy[:, f0, :]
                        min_d2 = np.sum((pts_f0[vis0_idxs] - pts_f0[chosen_r[0]]) ** 2, axis=1)
                        while len(chosen_r) < NUM_SEMANTIC_KPS:
                            best_local = int(np.argmax(min_d2))
                            nxt = vis0_idxs[best_local]
                            if nxt in chosen_r:
                                nxt = rng.choice([u for u in vis0_idxs if u not in chosen_r])
                            chosen_r.append(nxt)
                            min_d2 = np.minimum(min_d2, np.sum((pts_f0[vis0_idxs] - pts_f0[nxt]) ** 2, axis=1))
                        rigid_sel = (r_xy[chosen_r], r_vis[chosen_r].astype(np.float32))

        for i, fi in enumerate(frame_indices):
            rgbs[i] = load_sim_rgb(rec.seg_dir, fi, side=self.side)
            evcs[i] = load_events_frame(events_mmap, fi, out_size=self.mask_size)
            m_self = load_sim_mask(rec.seg_dir, fi, target_id=tid, out_size=self.mask_size)
            entry = rec.get_target_entry(fi, tid)

            m_other, o_entry = None, None
            if other_tid is not None:
                m_other = load_sim_mask(rec.seg_dir, fi, target_id=other_tid, out_size=self.mask_size)
                o_entry = rec.get_target_entry(fi, other_tid)
                if _sensor_z(entry) <= _sensor_z(o_entry):
                    m_other = np.clip(m_other * (1.0 - np.clip(m_self, 0.0, 1.0)), 0.0, 1.0)
                else:
                    m_self = np.clip(m_self * (1.0 - np.clip(m_other, 0.0, 1.0)), 0.0, 1.0)

            masks[i] = m_self
            if float(m_self.sum()) > 1.0:
                boxes[i] = box_from_mask(m_self, side=self.side, thr=0.25)
            elif entry is not None and entry.get("bbox_amodal_xyxy") and len(entry["bbox_amodal_xyxy"]) == 4:
                boxes[i] = np.asarray(entry["bbox_amodal_xyxy"], dtype=np.float32)

            if rigid_sel is not None:
                kps[i] = rigid_sel[0][:, fi, :]
                kps_vis[i] = rigid_sel[1][:, fi]
            elif entry is not None:
                kp_px = entry.get("keypoints_px")
                kp_v = entry.get("keypoints_visible")
                if kp_px is not None and len(kp_px) >= 10:
                    kps[i] = np.asarray(kp_px, dtype=np.float32)[list(OFFICIAL_KEYPOINT_INDICES)]
                    kps_vis[i] = (
                        np.asarray(kp_v, dtype=np.float32)[list(OFFICIAL_KEYPOINT_INDICES)]
                        if kp_v is not None and len(kp_v) >= 10
                        else 1.0
                    )
                elif kp_px is not None and len(kp_px) >= NUM_SEMANTIC_KPS:
                    kps[i] = np.asarray(kp_px[:NUM_SEMANTIC_KPS], dtype=np.float32)
                    kps_vis[i] = (
                        np.asarray(kp_v[:NUM_SEMANTIC_KPS], dtype=np.float32)
                        if kp_v is not None and len(kp_v) >= NUM_SEMANTIC_KPS
                        else 1.0
                    )
                else:
                    kps[i], kps_vis[i] = synth_kps_from_mask_or_box(masks[i], boxes[i], NUM_SEMANTIC_KPS, self.side)

            if m_other is not None and _sensor_z(o_entry) < _sensor_z(entry):
                for q in range(NUM_SEMANTIC_KPS):
                    gx = int(np.clip(round(float(kps[i, q, 0]) * self.mask_size / self.side), 0, self.mask_size - 1))
                    gy = int(np.clip(round(float(kps[i, q, 1]) * self.mask_size / self.side), 0, self.mask_size - 1))
                    if m_other[gy, gx] > 0.25:
                        kps_vis[i, q] = 0.0

            if m_other is not None:
                other_masks[i] = m_other
                if float(m_other.sum()) > 1.0:
                    other_boxes[i] = box_from_mask(m_other, side=self.side, thr=0.25)

        return {
            "rgbs": rgbs,
            "evcs": evcs,
            "masks": masks,
            "other_masks": other_masks,
            "kps": kps,
            "kps_vis": kps_vis,
            "kp_slot_valid": np.ones((NUM_SEMANTIC_KPS,), dtype=bool),
            "boxes": boxes,
            "other_boxes": other_boxes,
            "has_kps": True,
            "has_other": other_tid is not None and float(other_masks[0].sum()) > 1.0,
            "stride": stride,
            "source": rec.source,
        }

    def _load_real_window(self, rec: _RealWindowRecord, rng: random.Random) -> Dict[str, Any]:
        valid_keys = [k for k, fs in rec.vis_frames.items() if len(fs) > 0]
        inst_key = rng.choice(valid_keys)
        other_keys = [k for k in rec.inst_keys if k != inst_key]
        other_key = rng.choice(other_keys) if other_keys else None

        use_pt_supervision = (
            self.use_real_points and inst_key in rec.pt_vis_frames and len(rec.pt_vis_frames[inst_key]) > 0
        )
        cand_vis = rec.pt_vis_frames[inst_key] if use_pt_supervision else rec.vis_frames[inst_key]
        frame_indices, stride = self._sample_window_indices(rec.num_frames, cand_vis, rng)
        T = self.window_len

        events_mmap = None
        if self.use_events and rec.events_path is not None:
            try:
                events_mmap = np.load(rec.events_path, mmap_mode="r")
            except Exception:
                events_mmap = None
        packed = np.load(rec.masks_path) if os.path.isfile(rec.masks_path) else None

        rgbs = np.zeros((T, self.side, self.side, 3), dtype=np.uint8)
        evcs = np.zeros((T, 2, self.mask_size, self.mask_size), dtype=np.float32)
        masks = np.zeros((T, self.mask_size, self.mask_size), dtype=np.float32)
        other_masks = np.zeros((T, self.mask_size, self.mask_size), dtype=np.float32)
        kps = np.zeros((T, NUM_SEMANTIC_KPS, 2), dtype=np.float32)
        kps_vis = np.zeros((T, NUM_SEMANTIC_KPS), dtype=np.float32)
        boxes = np.zeros((T, 4), dtype=np.float32)
        other_boxes = np.zeros((T, 4), dtype=np.float32)

        q_real = 0
        if use_pt_supervision:
            pinfo0 = rec.pt_frames.get(str(frame_indices[0]), {}).get(inst_key)
            if pinfo0 is not None and len(pinfo0.get("points") or []) > 0:
                q_real = min(NUM_SEMANTIC_KPS, len(pinfo0["points"]))
            else:
                use_pt_supervision = False

        kp_slot_valid = np.ones((NUM_SEMANTIC_KPS,), dtype=bool)
        if use_pt_supervision and q_real > 0:
            kp_slot_valid[:] = False
            kp_slot_valid[:q_real] = True

        try:
            for i, fi in enumerate(frame_indices):
                bgr = cv2.imread(rec.frame_paths[fi], cv2.IMREAD_COLOR)
                if bgr is not None:
                    H_orig, W_orig = bgr.shape[:2]
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    if (H_orig, W_orig) != (self.side, self.side):
                        rgb = cv2.resize(rgb, (self.side, self.side), interpolation=cv2.INTER_LINEAR)
                    rgbs[i] = rgb
                else:
                    H_orig, W_orig = self.side, self.side

                sx, sy = float(self.side) / float(W_orig), float(self.side) / float(H_orig)
                evcs[i] = load_events_frame(events_mmap, fi, out_size=self.mask_size)
                masks[i] = load_real_mask(packed, fi, inst_key, out_size=self.mask_size, img_hw=(H_orig, W_orig))
                inst_info = rec.gt[fi].get("instances", {}).get(inst_key)
                if inst_info is not None and inst_info.get("box"):
                    b = inst_info["box"]
                    boxes[i] = np.array([b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy], dtype=np.float32)
                else:
                    boxes[i] = box_from_mask(masks[i], side=self.side)

                if use_pt_supervision and q_real > 0:
                    pinfo = rec.pt_frames.get(str(fi), {}).get(inst_key)
                    if pinfo is not None and len(pinfo.get("points") or []) >= q_real:
                        rpts = np.asarray(pinfo["points"][:q_real], dtype=np.float32)
                        rvis = np.asarray(pinfo["vis"][:q_real], dtype=np.float32)
                        kps[i, :q_real] = rpts
                        kps_vis[i, :q_real] = rvis
                        if q_real < NUM_SEMANTIC_KPS:
                            kps[i, q_real:] = rpts[0:1]
                            kps_vis[i, q_real:] = 0.0
                    else:
                        kps[i] = kps[max(0, i - 1)]
                        kps_vis[i] = 0.0
                else:
                    kps[i], kps_vis[i] = synth_kps_from_mask_or_box(masks[i], boxes[i], NUM_SEMANTIC_KPS, self.side)

                if other_key is not None:
                    other_masks[i] = load_real_mask(packed, fi, other_key, out_size=self.mask_size, img_hw=(H_orig, W_orig))
                    o_info = rec.gt[fi].get("instances", {}).get(other_key)
                    if o_info is not None and o_info.get("box"):
                        ob = o_info["box"]
                        other_boxes[i] = np.array([ob[0] * sx, ob[1] * sy, ob[2] * sx, ob[3] * sy], dtype=np.float32)
                    else:
                        other_boxes[i] = box_from_mask(other_masks[i], side=self.side)
        finally:
            if packed is not None:
                packed.close()

        return {
            "rgbs": rgbs,
            "evcs": evcs,
            "masks": masks,
            "other_masks": other_masks,
            "kps": kps,
            "kps_vis": kps_vis,
            "kp_slot_valid": kp_slot_valid,
            "boxes": boxes,
            "other_boxes": other_boxes,
            "has_kps": bool(use_pt_supervision and q_real > 0),
            "has_other": other_key is not None and float(other_masks[0].sum()) > 1.0,
            "stride": stride,
            "source": "real",
        }

    def set_epoch(self, epoch: int) -> None:
        """Advance deterministic RNG epoch counter for multi-pass DataLoader iteration."""
        self._epoch = int(epoch)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        worker_info = torch.utils.data.get_worker_info()
        wid = worker_info.id if worker_info is not None else 0
        seed_val = (self.seed * 1000003 + self._epoch * 65537 + idx * 9176 + wid * 7919) & 0xFFFFFFFF
        rng = random.Random(seed_val)
        np_rng = np.random.default_rng(seed_val)

        bucket_name, rec = self._pick_bucket(rng)
        sample = self._load_real_window(rec, rng) if bucket_name == "real" else self._load_sim_window(rec, rng)

        T = self.window_len
        if self.augment:
            hflip = rng.random() < 0.5
            u_geom = rng.random()
            zoom_end = min(0.85, self.oov_prob + 0.45)
            if u_geom < self.oov_prob:
                scales, centers = sample_progressive_oov_params(T, sample["boxes"], side=self.side, rng=rng)
            elif u_geom < zoom_end:
                scales, centers = sample_progressive_zoom_params(T, sample["boxes"], side=self.side, rng=rng)
            else:
                half = (self.side - 1) * 0.5
                scales, centers = [1.0] * T, [(half, half)] * T

            if hflip or u_geom < zoom_end:
                rgb_border = cv2.BORDER_REPLICATE if u_geom < self.oov_prob else cv2.BORDER_REFLECT_101
                sample.update(
                    apply_affine_warp_sequence(
                        rgbs=sample["rgbs"],
                        evcs=sample["evcs"],
                        masks=sample["masks"],
                        other_masks=sample["other_masks"],
                        kps=sample["kps"],
                        kps_vis=sample["kps_vis"],
                        boxes=sample["boxes"],
                        other_boxes=sample["other_boxes"],
                        scales=scales,
                        centers=centers,
                        hflip=hflip,
                        side=self.side,
                        mask_size=self.mask_size,
                        rgb_border_mode=rgb_border,
                    )
                )

            if rng.random() < (0.75 if self.domain_aug else 0.7):
                sample["rgbs"] = apply_photometric_jitter(sample["rgbs"], rng=rng, domain_aug=self.domain_aug)

        vis_gt = (sample["masks"].reshape(T, -1).sum(axis=1) > 1.0).astype(np.float32)
        other_vis_gt = (sample["other_masks"].reshape(T, -1).sum(axis=1) > 1.0).astype(np.float32)
        sample["has_other"] = bool(sample.get("has_other", False) and float(other_vis_gt[0]) > 0.5)
        for t in range(T):
            sample["boxes"][t] = (
                box_from_mask(sample["masks"][t], side=self.side, thr=0.25)
                if vis_gt[t] > 0.5
                else np.zeros((4,), dtype=np.float32)
            )
            sample["other_boxes"][t] = (
                box_from_mask(sample["other_masks"][t], side=self.side, thr=0.25)
                if other_vis_gt[t] > 0.5
                else np.zeros((4,), dtype=np.float32)
            )

        kp_slot_valid = sample.get("kp_slot_valid", np.ones((NUM_SEMANTIC_KPS,), dtype=bool)).copy()
        for t in range(T):
            if vis_gt[t] < 0.5:
                sample["kps_vis"][t] = 0.0
            sample["kps_vis"][t, ~kp_slot_valid] = 0.0

        avail_q = [q for q in range(NUM_SEMANTIC_KPS) if bool(kp_slot_valid[q]) and sample["kps_vis"][0, q] > 0.5]
        if not avail_q:
            avail_q = [q for q in range(NUM_SEMANTIC_KPS) if bool(kp_slot_valid[q])] or [0]
        prompt_valid_mask = np.zeros((NUM_SEMANTIC_KPS,), dtype=bool)
        if (self.var_q_prompt or self.phase == "2") and len(avail_q) > 1 and rng.random() < 0.75:
            q_keep = min(len(avail_q), rng.choice([1, 2, 3, 4]))
            prompt_valid_mask[rng.sample(avail_q, q_keep)] = True
        else:
            prompt_valid_mask[avail_q] = True

        if sample["has_other"]:
            other_pos_pts, _ = synth_kps_from_mask_or_box(sample["other_masks"][0], sample["other_boxes"][0], 3, self.side)
        else:
            other_pos_pts = np.zeros((3, 2), dtype=np.float32)

        self_clicked_pts = sample["kps"][0, prompt_valid_mask]
        if len(self_clicked_pts) == 0:
            self_clicked_pts = sample["kps"][0, :1]

        if self.phase == "2" and rng.random() < 0.80:
            neg_pts = deterministic_click_only_negatives(
                self_clicked_pts,
                other_click_pts_list=[other_pos_pts] if sample["has_other"] else (),
                k_neg=self.k_neg,
                side=float(self.side),
                adaptive_radius=self.adaptive_neg_radius,
            )
            if sample["has_other"]:
                other_neg_pts = deterministic_click_only_negatives(
                    other_pos_pts,
                    other_click_pts_list=[self_clicked_pts],
                    k_neg=self.k_neg,
                    side=float(self.side),
                    adaptive_radius=self.adaptive_neg_radius,
                )
            else:
                other_neg_pts = neg_pts.copy()
        else:
            neg_pts = sample_safe_negative_points(
                sample["masks"][0],
                other_mask_128=sample["other_masks"][0] if sample["has_other"] else None,
                k_neg=self.k_neg,
                halo_px_512=8,
                side=self.side,
                rng=np_rng,
            )
            if sample["has_other"]:
                other_neg_pts = sample_safe_negative_points(
                    sample["other_masks"][0],
                    other_mask_128=sample["masks"][0],
                    k_neg=self.k_neg,
                    halo_px_512=8,
                    side=self.side,
                    rng=np_rng,
                )
            else:
                other_neg_pts = neg_pts.copy()

        is_hard_neg = rng.random() < self.hard_neg_prob

        return {
            "rgb": torch.from_numpy(sample["rgbs"]).permute(0, 3, 1, 2).float() / 255.0,
            "events": torch.from_numpy(sample["evcs"]).float(),
            "mask_gt": torch.from_numpy(sample["masks"]).unsqueeze(1).float(),
            "other_mask_gt": torch.from_numpy(sample["other_masks"]).unsqueeze(1).float(),
            "vis_gt": torch.from_numpy(vis_gt),
            "other_vis_gt": torch.from_numpy(other_vis_gt),
            "box_gt": torch.from_numpy(sample["boxes"]).float(),
            "other_box_gt": torch.from_numpy(sample["other_boxes"]).float(),
            "kps_gt": torch.from_numpy(sample["kps"]).float(),
            "kps_vis": torch.from_numpy(sample["kps_vis"]).float(),
            "kp_slot_valid": torch.from_numpy(kp_slot_valid),
            "prompt_valid_mask": torch.from_numpy(prompt_valid_mask),
            "other_pos_pts": torch.from_numpy(other_pos_pts).float(),
            "neg_pts": torch.from_numpy(neg_pts).float(),
            "other_neg_pts": torch.from_numpy(other_neg_pts).float(),
            "has_kps": torch.tensor(bool(sample["has_kps"]), dtype=torch.bool),
            "has_other": torch.tensor(bool(sample["has_other"]), dtype=torch.bool),
            "is_hard_neg": torch.tensor(bool(is_hard_neg), dtype=torch.bool),
            "stride": torch.tensor(int(sample["stride"]), dtype=torch.long),
            "source": sample["source"],
        }

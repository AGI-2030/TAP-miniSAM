"""Single-GPU latency & FPS benchmark CLI for TAP-Native Mini-SAM.

Measures both:
1. **Streaming Core Latency / FPS**: Preloaded pinned-RAM frames (reflecting real-time
   camera/event streaming without disk JPEG/NPY decode overhead).
2. **End-to-End Disk Latency / FPS**: Full clip execution including per-frame JPEG &
   ``.npy`` event disk reads.
3. **Numerical Equivalence vs. Eager Baseline (``none``)**: Verifies active-state match,
   ``128x128`` mask IoU, point coordinate deviation (px), and point visibility agreement
   across ``none``, ``eager_fast``, ``cudagraph``, ``compile``, and ``compile_cudagraph``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from tap_mini_sam.accel import ACCEL_MODES, AccelerationSession
from tap_mini_sam.data import (
    get_default_data_path,
    list_real_frame_paths,
    load_events_frame,
    load_init_states,
    load_real_gt,
    parse_clip_instances,
    resolve_real_events_path,
)
from tap_mini_sam.metrics import mask_iou_128
from tap_mini_sam.model import SharedTAPIRRunner, TAPNativeMiniSAM, load_checkpoint
from tap_mini_sam.tracker import TrackerConfig, run_tracker_clip
from tap_mini_sam.utils import load_frozen_tapir


DEFAULT_BENCH_CLIPS = ("glare_124246_8338", "dualdiff_114953_X02")


def _preload_clip_ram(
    frame_paths: Sequence[str],
    total_frames: int,
    use_events: bool,
    device: torch.device,
    real_root: Optional[str] = None,
    win: Optional[str] = None,
) -> List[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    ev_mmap = None
    if use_events and frame_paths:
        fdir = os.path.dirname(os.path.abspath(frame_paths[0]))
        ev_p = resolve_real_events_path(real_root or os.path.dirname(os.path.dirname(fdir)), win or os.path.basename(fdir))
        if ev_p is not None and os.path.isfile(ev_p):
            ev_mmap = np.load(ev_p, mmap_mode="r")

    pin = device.type == "cuda"
    preloaded: List[Tuple[torch.Tensor, Optional[torch.Tensor]]] = []
    for fi in range(total_frames):
        bgr = cv2.imread(frame_paths[fi], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.zeros((512, 512, 3), dtype=np.uint8)
        if rgb.shape[:2] != (512, 512):
            rgb = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
        rgb_cpu = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
        if pin:
            rgb_cpu = rgb_cpu.pin_memory()
        ev_cpu = None
        if use_events:
            ev_cpu = torch.from_numpy(load_events_frame(ev_mmap, fi, out_size=128)).unsqueeze(0)
            if pin:
                ev_cpu = ev_cpu.pin_memory()
        preloaded.append((rgb_cpu, ev_cpu))
    return preloaded


def compare_tracker_traces(
    ref_trace: Dict[int, Dict[Any, Dict[str, Any]]],
    cand_trace: Dict[int, Dict[Any, Dict[str, Any]]],
) -> Dict[str, float]:
    """Compute frame-by-frame numerical equivalence between an accelerated run and eager ``none``."""
    act_matches: List[float] = []
    ious: List[float] = []
    pt_diffs: List[float] = []
    vis_matches: List[float] = []

    for fi, ref_f in sorted(ref_trace.items()):
        cand_f = cand_trace.get(fi, {})
        for iid, r in sorted(ref_f.items()):
            if r.get("init", False):
                continue
            c = cand_f.get(iid)
            if c is None:
                continue
            r_act = bool(r["is_active"])
            c_act = bool(c["is_active"])
            act_matches.append(1.0 if r_act == c_act else 0.0)
            if r_act and c_act and r.get("mask_128") is not None and c.get("mask_128") is not None:
                ious.append(mask_iou_128(c["mask_128"], r["mask_128"], pred_thr=0.35, gt_thr=0.35))
            r_pts = np.asarray(r["pts_512"], dtype=np.float32)
            c_pts = np.asarray(c["pts_512"], dtype=np.float32)
            if r_pts.shape == c_pts.shape and r_pts.size > 0:
                d = np.linalg.norm(r_pts - c_pts, axis=-1)
                pt_diffs.extend(d.tolist())
            r_vis = np.asarray(r["pts_vis"], dtype=bool)
            c_vis = np.asarray(c["pts_vis"], dtype=bool)
            if r_vis.shape == c_vis.shape and r_vis.size > 0:
                vis_matches.extend((r_vis == c_vis).astype(np.float32).tolist())

    return {
        "active_agree": float(np.mean(act_matches)) if act_matches else 1.0,
        "mean_mask_iou": float(np.mean(ious)) if ious else 1.0,
        "min_mask_iou": float(np.min(ious)) if ious else 1.0,
        "mean_pt_diff_px": float(np.mean(pt_diffs)) if pt_diffs else 0.0,
        "max_pt_diff_px": float(np.max(pt_diffs)) if pt_diffs else 0.0,
        "pt_vis_agree": float(np.mean(vis_matches)) if vis_matches else 1.0,
    }


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark inference latency & lossless acceleration tiers")
    p.add_argument("--ckpt", type=str, required=True, help="Trained TAPNativeMiniSAM checkpoint .pt")
    p.add_argument("--out", type=str, required=True, help="Output JSON report path")
    p.add_argument("--real-root", type=str, default=None)
    p.add_argument("--tapir-ckpt", type=str, default=None)
    p.add_argument("--clips", nargs="+", default=list(DEFAULT_BENCH_CLIPS))
    p.add_argument("--settings", nargs="+", default=["mask_first_indep", "full"], choices=["mask_first_indep", "full"])
    p.add_argument("--modes", nargs="+", default=list(ACCEL_MODES), choices=list(ACCEL_MODES))
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-frames", type=int, default=0)
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_argparser().parse_args(argv)
    real_root = args.real_root if args.real_root is not None else get_default_data_path("real_labels")
    if not real_root or not os.path.isdir(real_root):
        raise FileNotFoundError(f"Real-shot dataset root not found: {real_root!r}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(args.ckpt, device)
    runner = SharedTAPIRRunner(load_frozen_tapir(device, tapir_ckpt=args.tapir_ckpt), img_size=(512, 512))
    init_states = load_init_states(real_root)

    clip_bundle: Dict[str, Dict[str, Any]] = {}
    for win in args.clips:
        fps = list_real_frame_paths(real_root, win)
        gt_len = len(load_real_gt(os.path.join(real_root, "out", "labels", f"{win}.jsonl")))
        T = min(len(fps), gt_len)
        if args.max_frames > 0:
            T = min(T, args.max_frames)
        meta = parse_clip_instances(init_states.get(win, {}), T)
        start_f = min(m["init_frame"] for m in meta.values())
        pre_ram = _preload_clip_ram(fps, T, model.use_events, device, real_root=real_root, win=win)
        clip_bundle[win] = {"fps": fps, "T": T, "meta": meta, "nfr": max(1, T - start_f), "pre_ram": pre_ram}

    report: Dict[str, Any] = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "ckpt": args.ckpt,
        "repeats": args.repeats,
        "results": {},
    }

    ref_traces: Dict[str, Dict[int, Dict[Any, Dict[str, Any]]]] = {}
    for accel_mode in args.modes:
        report["results"][accel_mode] = {}
        with AccelerationSession(model, runner, device, mode=accel_mode) as backend:
            for win, cb in clip_bundle.items():
                for setting in args.settings:
                    cfg = TrackerConfig.from_preset(setting)
                    key = f"{win}__{setting}"
                    print(f"[benchmark_speed] mode={accel_mode} | {key} (frames={cb['nfr']}) warmup...", flush=True)

                    # Warmup passes (captures CUDAGraphs / compiles kernels before timing)
                    run_tracker_clip(
                        cb["fps"], cb["T"], cb["meta"], model, runner, device,
                        config=cfg, real_root=real_root, win=win, accel=backend,
                    )
                    run_tracker_clip(
                        cb["fps"], cb["T"], cb["meta"], model, runner, device,
                        config=cfg, real_root=real_root, win=win, accel=backend, preloaded_frames=cb["pre_ram"],
                    )

                    e2e_ms: List[float] = []
                    last_trace: Dict[int, Dict[Any, Dict[str, Any]]] = {}
                    for _ in range(args.repeats):
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        t0 = time.perf_counter()
                        last_trace = run_tracker_clip(
                            cb["fps"], cb["T"], cb["meta"], model, runner, device,
                            config=cfg, real_root=real_root, win=win, accel=backend,
                        )
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        e2e_ms.append(1000.0 * (time.perf_counter() - t0) / cb["nfr"])

                    core_ms: List[float] = []
                    for _ in range(args.repeats):
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        t0 = time.perf_counter()
                        run_tracker_clip(
                            cb["fps"], cb["T"], cb["meta"], model, runner, device,
                            config=cfg, real_root=real_root, win=win, accel=backend, preloaded_frames=cb["pre_ram"],
                        )
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        core_ms.append(1000.0 * (time.perf_counter() - t0) / cb["nfr"])

                    if accel_mode == "none" or key not in ref_traces:
                        ref_traces.setdefault(key, last_trace)
                    equiv = compare_tracker_traces(ref_traces[key], last_trace)

                    e2e_mean, e2e_std = float(np.mean(e2e_ms)), float(np.std(e2e_ms))
                    core_mean, core_std = float(np.mean(core_ms)), float(np.std(core_ms))
                    report["results"][accel_mode][key] = {
                        "instances": len(cb["meta"]),
                        "frames": cb["nfr"],
                        "e2e_ms_mean": e2e_mean,
                        "e2e_ms_std": e2e_std,
                        "e2e_fps": 1000.0 / max(e2e_mean, 1e-6),
                        "core_ms_mean": core_mean,
                        "core_ms_std": core_std,
                        "core_fps": 1000.0 / max(core_mean, 1e-6),
                        "equiv_vs_none": equiv,
                    }
                    print(
                        f"  -> Core={core_mean:.2f}±{core_std:.2f} ms ({1000.0 / core_mean:.1f} FPS) | "
                        f"Disk E2E={e2e_mean:.2f}±{e2e_std:.2f} ms ({1000.0 / e2e_mean:.1f} FPS) | "
                        f"IoU={equiv['mean_mask_iou']:.4f} pt_diff={equiv['mean_pt_diff_px']:.4f} px",
                        flush=True,
                    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[benchmark_speed] Saved report to {args.out}", flush=True)


if __name__ == "__main__":
    main()

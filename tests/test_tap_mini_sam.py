"""CPU-only unit tests and end-to-end smoke tests for TAP-Native Mini-SAM."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from typing import Any, NamedTuple, Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn

from tap_mini_sam import (
    ACCEL_MODES,
    AccelerationSession,
    M_MAX_SLOTS,
    MaskFeatureFiLM,
    MiniSAMHead,
    MoEQueryFusion,
    PointPostHead,
    SharedTAPIRRunner,
    TAPNativeMiniSAM,
    batched_assemble_memory,
    competitive_mask_softmax,
    load_checkpoint,
)
from tap_mini_sam.benchmark_speed import compare_tracker_traces
from tap_mini_sam.data import discover_real_windows, get_default_data_path
from tap_mini_sam.eval_sim import evaluate_single_relock_clip
from tap_mini_sam.metrics import (
    StrictClipAccumulator,
    aggregate_sim_single_scores,
    aggregate_strict_report,
    deterministic_click_only_negatives,
    score_sim_single_npz,
)
from tap_mini_sam.tracker import (
    TRACKER_PRESETS,
    TrackerConfig,
    run_bare_tapir_clip,
    run_tracker_clip,
)
from tap_mini_sam.train import train_step_phase1a, train_step_phase1b, train_step_phase2


class _MockGrids(NamedTuple):
    lowres: Sequence[torch.Tensor]
    hires: Sequence[torch.Tensor]
    resolutions: Sequence[tuple[int, int]]


class _MockTAPIR(nn.Module):
    """Lightweight synthetic BootsTAPIR stub implementing the SharedTAPIRRunner contract."""

    initial_resolution = (256, 256)

    def __init__(self) -> None:
        super().__init__()
        self.search_bias = None
        self.search_mask = None
        self.search_clamp = None
        self.force_miss = False
        self.force_high_exp_dist = False
        self.next_track_xy = torch.tensor([250.5, 250.5], dtype=torch.float32)

    def get_feature_grids(self, video: torch.Tensor, is_training: bool = False, refinement_resolutions=None):
        del is_training, refinement_resolutions
        b = video.shape[0]
        # Spatially & RGB-varying mock features so distinct frames/positions yield distinct query descriptors
        v_mean = float(video.float().mean().item())
        lo = torch.linspace(-0.5, 0.5, 64 * 64 * 256, dtype=torch.float32, device=video.device).view(1, 1, 64, 64, 256).expand(b, -1, -1, -1, -1) + v_mean
        hi = torch.linspace(-0.5, 0.5, 128 * 128 * 128, dtype=torch.float32, device=video.device).view(1, 1, 128, 128, 128).expand(b, -1, -1, -1, -1) + v_mean
        return _MockGrids(
            lowres=(lo, lo, lo),
            hires=(hi, hi, hi),
            resolutions=((256, 256), (256, 256), (512, 512)),
        )

    def construct_initial_causal_state(self, num_queries: int, num_levels: int):
        return [{"step": torch.zeros((1, num_queries, num_levels), dtype=torch.float32)}]

    def estimate_trajectories(
        self,
        img_size,
        is_training: bool,
        feature_grids,
        query_features,
        query_points_in_video=None,
        query_chunk_size: int = 8,
        causal_context=None,
        get_causal_context: bool = True,
    ):
        del img_size, is_training, query_points_in_video, query_chunk_size, get_causal_context
        qh = query_features.hires[-1]
        ql = query_features.lowres[-1]
        gh = feature_grids.hires[-1]
        b, q, _ = qh.shape
        # Preserve exact forward coordinate/logit values while mirroring real TAPIR's differentiable
        # correlation path wrt query_features (MoEQueryFusion) and feature_grids (MaskFeatureFiLM).
        diff_zero = (
            (qh - qh.detach()).sum(dim=-1, keepdim=True)
            + (ql - ql.detach()).sum(dim=-1, keepdim=True)
            + (gh - gh.detach()).mean()
        ) * 1e-3
        base_tracks = self.next_track_xy.view(1, 1, 1, 2).expand(b, q, 1, 2).clone()
        tracks = base_tracks + diff_zero.unsqueeze(-1)
        occ_val = 4.0 if self.force_miss else -4.0
        exp_val = 4.0 if (self.force_miss or self.force_high_exp_dist) else -4.0
        occ = torch.full((b, q, 1), occ_val, dtype=torch.float32) + diff_zero
        exp_d = torch.full((b, q, 1), exp_val, dtype=torch.float32) + diff_zero
        next_ctx = causal_context
        if isinstance(causal_context, list) and len(causal_context) > 0 and "step" in causal_context[0]:
            next_ctx = [{"step": causal_context[0]["step"] + 1.0}]
        return {"tracks": tracks, "occlusion": occ, "expected_dist": exp_d, "causal_context": next_ctx}


class TestTAPMiniSAM(unittest.TestCase):
    def test_exact_parameter_counts(self) -> None:
        m_full = TAPNativeMiniSAM(use_events=True, use_edge_refiner=True)
        m_noev = TAPNativeMiniSAM(use_events=False, use_edge_refiner=True)
        m_noedge = TAPNativeMiniSAM(use_events=True, use_edge_refiner=False)

        self.assertEqual(m_full.param_summary()["total"], 831354)
        self.assertEqual(m_full.param_summary()["ev_branch"], 213312)
        self.assertEqual(m_full.param_summary()["edge_refiner"], 126673)
        self.assertEqual(m_full.param_summary()["film"], 35552)
        self.assertEqual(m_full.param_summary()["post_head"], 22851)
        self.assertEqual(m_full.param_summary()["query_fusion"], 196)

        self.assertEqual(m_noev.param_summary()["total"], 618042)
        self.assertEqual(m_noev.param_summary()["ev_branch"], 0)
        self.assertEqual(m_noedge.param_summary()["total"], 704681)
        self.assertEqual(m_noedge.param_summary()["edge_refiner"], 0)

    def test_module_forward_and_competitive_softmax(self) -> None:
        head = MiniSAMHead(use_events=True, use_edge_refiner=True)
        hires = torch.randn(2, 128, 128, 128)
        lowres = torch.randn(2, 256, 64, 64)
        mem = torch.randn(2, 12, 96)
        mkf = torch.rand(2, 1, 64, 64)
        ev = torch.rand(2, 2, 128, 128)
        mlogit, vlogit = head(hires, lowres, mem, m_kf=mkf, events=ev)
        self.assertEqual(tuple(mlogit.shape), (2, 1, 128, 128))
        self.assertEqual(tuple(vlogit.shape), (2, 1))
        self.assertTrue(torch.isfinite(mlogit).all())
        self.assertTrue(torch.isfinite(vlogit).all())

        single_lg = torch.randn(1, 1, 32, 32)
        probs = competitive_mask_softmax([single_lg])
        self.assertTrue(torch.allclose(probs[0], torch.sigmoid(single_lg), atol=1e-6))

        lg_a, lg_b = torch.randn(1, 1, 32, 32), torch.randn(1, 1, 32, 32)
        p_a, p_b = competitive_mask_softmax([lg_a, lg_b])
        self.assertTrue(((p_a + p_b) <= 1.0 + 1e-6).all())

        qf = MoEQueryFusion()
        qhi, qlo, w = qf(torch.randn(5, 3, 128), torch.randn(5, 3, 256), torch.rand(5, 4))
        self.assertEqual(tuple(qhi.shape), (3, 128))
        self.assertEqual(tuple(qlo.shape), (3, 256))
        self.assertAlmostEqual(float(w.sum().item()), 1.0, places=5)

        post = PointPostHead()
        pref, vcal = post(
            hires, torch.sigmoid(mlogit), torch.rand(2, 3, 2) * 512.0, torch.zeros(2, 3), torch.zeros(2, 3), torch.sigmoid(vlogit)
        )
        self.assertEqual(tuple(pref.shape), (2, 3, 2))
        self.assertEqual(tuple(vcal.shape), (2, 3))

        film = MaskFeatureFiLM()
        g_in = _MockGrids(lowres=(torch.randn(1, 1, 64, 64, 256),), hires=(torch.randn(1, 1, 128, 128, 128),), resolutions=((512, 512),))
        g_out = film.modulate_grids(g_in, torch.sigmoid(mlogit[:1]))
        self.assertEqual(tuple(g_out.hires[0].shape), (1, 1, 128, 128, 128))

    def test_checkpoint_roundtrip_and_incompatible_key_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name, kw in [
                ("full", dict(use_events=True, use_edge_refiner=True)),
                ("no_events", dict(use_events=False, use_edge_refiner=True)),
                ("no_edge", dict(use_events=True, use_edge_refiner=False)),
            ]:
                model = TAPNativeMiniSAM(**kw)
                keys = set(model.state_dict().keys())
                self.assertTrue(any(k.startswith("query_fusion.") for k in keys))
                self.assertTrue(any(k.startswith("post_head.") for k in keys))
                self.assertTrue(any(k.startswith("film.") for k in keys))
                self.assertEqual(any(k.startswith("mini_sam.dual_ev_stem.") for k in keys), kw["use_events"])
                self.assertEqual(any(k.startswith("mini_sam.edge_refiner.") for k in keys), kw["use_edge_refiner"])

                ckpt_p = os.path.join(tmp, f"{name}.pt")
                torch.save({"model_state": model.state_dict()}, ckpt_p)
                loaded = load_checkpoint(ckpt_p, torch.device("cpu"))
                self.assertEqual(loaded.param_summary(), model.param_summary())

            # Inject incompatible submodule key -> strict=True must raise ValueError, strict=False loads cleanly
            bad_state = dict(TAPNativeMiniSAM(use_events=True, use_edge_refiner=True).state_dict())
            bad_state["mini_sam.unsupported_gate.weight"] = torch.randn(4, 4)
            bad_p = os.path.join(tmp, "incompatible.pt")
            torch.save({"model_state": bad_state}, bad_p)
            with self.assertRaises(ValueError):
                load_checkpoint(bad_p, torch.device("cpu"), strict=True)
            partial = load_checkpoint(bad_p, torch.device("cpu"), strict=False)
            self.assertEqual(partial.param_summary()["total"], 831354)

    def test_click_only_negatives_default_parity_and_optin_adaptive(self) -> None:
        # ~200 px close-up target centered at (256, 256): clicks span radius ~100 px
        pos_clicks = np.array(
            [[256.0, 256.0], [156.0, 256.0], [356.0, 256.0], [256.0, 156.0], [256.0, 356.0]],
            dtype=np.float32,
        )
        # Default (adaptive_radius=False): exact [42, 96] px paper ring ceiling
        neg_default = deterministic_click_only_negatives(pos_clicks, k_neg=4, side=512.0)
        self.assertEqual(neg_default.shape, (4, 2))
        dists_default = np.hypot(neg_default[:, 0] - 256.0, neg_default[:, 1] - 256.0)
        self.assertTrue(np.allclose(dists_default, 96.0, atol=1e-3), f"Expected 96 px default ring, got {dists_default}")

        # Opt-in adaptive_radius=True: expands beyond 100 px radius body
        neg_adapt = deterministic_click_only_negatives(pos_clicks, k_neg=4, side=512.0, adaptive_radius=True)
        dists_adapt = np.hypot(neg_adapt[:, 0] - 256.0, neg_adapt[:, 1] - 256.0)
        self.assertTrue((dists_adapt > 120.0).all(), f"Adaptive negative prompts fell too close: {dists_adapt}")

    def test_dynamic_runtime_env_var_resolution(self) -> None:
        old_root = os.environ.get("TAP_MINI_SAM_DATA_ROOT")
        old_real = os.environ.get("TAP_MINI_SAM_REAL_DIR")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                os.environ.pop("TAP_MINI_SAM_REAL_DIR", None)
                os.environ["TAP_MINI_SAM_DATA_ROOT"] = tmp
                real_dir = os.path.join(tmp, "real_labels")
                os.makedirs(real_dir, exist_ok=True)
                with open(os.path.join(real_dir, "train_windows.txt"), "w", encoding="utf-8") as f:
                    f.write("single_001_0\n")
                self.assertEqual(get_default_data_path("real_labels"), real_dir)
                self.assertEqual(discover_real_windows(split="train"), ["single_001_0"])
        finally:
            if old_root is None:
                os.environ.pop("TAP_MINI_SAM_DATA_ROOT", None)
            else:
                os.environ["TAP_MINI_SAM_DATA_ROOT"] = old_root
            if old_real is not None:
                os.environ["TAP_MINI_SAM_REAL_DIR"] = old_real

    def test_tracker_presets_defaults_and_bare_tapir(self) -> None:
        default_cfg = TrackerConfig()
        self.assertFalse(default_cfg.state_gated_relock)
        self.assertFalse(default_cfg.adaptive_zoom_gate)
        self.assertFalse(default_cfg.adaptive_neg_radius)
        self.assertFalse(default_cfg.mask_first_mode)

        for preset in TRACKER_PRESETS:
            cfg = TrackerConfig.from_preset(preset)
            self.assertIsInstance(cfg, TrackerConfig)
        self.assertFalse(TrackerConfig.from_preset("no_point_first").use_point_first)
        self.assertFalse(TrackerConfig.from_preset("no_point_first").mask_first_mode)
        self.assertTrue(TrackerConfig.from_preset("mask_first_indep").mask_first_mode)
        self.assertFalse(TrackerConfig.from_preset("no_hard_guard").use_hard_guard)
        self.assertTrue(TrackerConfig.from_preset("no_hard_guard").use_soft_exclusion)
        self.assertFalse(TrackerConfig.from_preset("no_exclusion").use_soft_exclusion)
        self.assertFalse(TrackerConfig.from_preset("no_mem_gate").use_mem_gate)

        with tempfile.TemporaryDirectory() as tmp:
            frames = []
            for i in range(5):
                fp = os.path.join(tmp, f"{i:04d}.png")
                img = np.zeros((512, 512, 3), dtype=np.uint8)
                cv2.circle(img, (180 + i * 4, 200), 12, (255, 255, 255), -1)
                cv2.circle(img, (340 - i * 4, 260), 12, (200, 200, 255), -1)
                cv2.imwrite(fp, img)
                frames.append(fp)

            model = TAPNativeMiniSAM(use_events=False, use_edge_refiner=True)
            model.eval()
            tapir = _MockTAPIR()
            runner = SharedTAPIRRunner(tapir, img_size=(512, 512))
            inst_meta = {
                "A": {"init_frame": 0, "init_points": np.array([[180.0, 200.0], [186.0, 200.0], [174.0, 200.0]], dtype=np.float32), "neg_points": None},
                "B": {"init_frame": 0, "init_points": np.array([[340.0, 260.0], [346.0, 260.0], [334.0, 260.0]], dtype=np.float32), "neg_points": None},
            }

            for preset in TRACKER_PRESETS:
                tr = run_tracker_clip(
                    frames, 5, inst_meta, model, runner, torch.device("cpu"), config=TrackerConfig.from_preset(preset)
                )
                self.assertEqual(len(tr), 5)
                self.assertIn("A", tr[4])
                self.assertIn("B", tr[4])
                self.assertEqual(tr[4]["A"]["mask_128"].shape, (128, 128))
                self.assertEqual(tr[4]["A"]["pts_512"].shape, (3, 2))

            # Bare TAPIR baseline must gate visibility by BOTH occlusion and expected_dist
            tr_bare = run_bare_tapir_clip(frames, 5, inst_meta, runner, torch.device("cpu"))
            self.assertTrue(tr_bare[4]["A"]["is_active"])
            tapir.force_high_exp_dist = True
            tr_uncertain = run_bare_tapir_clip(frames, 5, inst_meta, runner, torch.device("cpu"))
            self.assertFalse(tr_uncertain[4]["A"]["is_active"])

    def test_optin_state_gated_relock_q1_and_dual_competition(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            frames = []
            for i in range(4):
                fp = os.path.join(tmp, f"{i:04d}.png")
                cv2.imwrite(fp, np.zeros((512, 512, 3), dtype=np.uint8))
                frames.append(fp)

            model = TAPNativeMiniSAM(use_events=False, use_edge_refiner=False)
            model.eval()
            tapir = _MockTAPIR()
            tapir.next_track_xy = torch.tensor([256.5, 256.5], dtype=torch.float32)
            runner = SharedTAPIRRunner(tapir, img_size=(512, 512))

            # Dual instances with Q=1 and Q=2 to verify Q < 3 constellation relock + competitive softmax
            inst_meta = {
                "A": {"init_frame": 0, "init_points": np.array([[256.0, 256.0]], dtype=np.float32), "neg_points": None},
                "B": {"init_frame": 0, "init_points": np.array([[260.0, 260.0], [252.0, 252.0]], dtype=np.float32), "neg_points": None},
            }

            # Make MiniSAMHead emit foreground only when m_kf is non-zero (so M_kf=0 global search misses,
            # forcing constellation relock with M_kf_cand > 0 on frame 2!)
            orig_forward = model.mini_sam.forward
            call_state = {"frame": 0}

            def _controlled_msam(hires, lowres, mem_tokens, m_kf=None, events=None, mem_key_padding_mask=None):
                del hires, lowres, mem_tokens, events, mem_key_padding_mask
                b = 1 if m_kf is None else m_kf.shape[0]
                has_prior = m_kf is not None and float(m_kf.amax().item()) > 0.2
                if call_state["frame"] == 1:
                    return torch.full((b, 1, 128, 128), -6.0), torch.full((b, 1), -5.0)
                if has_prior:
                    lg = torch.full((b, 1, 128, 128), -4.0)
                    lg[:, :, 60:68, 60:68] = 3.0
                    return lg, torch.full((b, 1), 3.0)
                return torch.full((b, 1, 128, 128), -6.0), torch.full((b, 1), -3.0)

            orig_extract = runner.extract_grids
            f_counter = {"idx": -1}

            def _counted_extract(rgb_t):
                f_counter["idx"] += 1
                call_state["frame"] = f_counter["idx"]
                return orig_extract(rgb_t)

            model.mini_sam.forward = _controlled_msam  # type: ignore[method-assign]
            runner.extract_grids = _counted_extract  # type: ignore[method-assign]

            cfg = TrackerConfig.from_preset("full", state_gated_relock=True, use_hard_guard=False)
            tr = run_tracker_clip(frames, 4, inst_meta, model, runner, torch.device("cpu"), config=cfg)
            # Frame 1 forced OCCLUDED; Frame 2 must recover via constellation relock for BOTH Q=1 and Q=2!
            self.assertFalse(tr[1]["A"]["is_active"])
            self.assertFalse(tr[1]["B"]["is_active"])
            self.assertTrue(tr[2]["A"]["is_active"])
            self.assertTrue(tr[2]["B"]["is_active"])
            # Competitive softmax must keep p_A + p_B <= 1 everywhere even after constellation relock!
            sum_prob = tr[2]["A"]["mask_128"] + tr[2]["B"]["mask_128"]
            self.assertTrue((sum_prob <= 1.0 + 1e-5).all(), f"Competitive softmax violated: max sum={sum_prob.max()}")

    def test_sim_single_relock_17key_npz_and_6metric_scorer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            seg = os.path.join(tmp, "V4_0001__test")
            f_dir = os.path.join(seg, "sensors", "vis_jy720_35", "frames")
            a_dir = os.path.join(seg, "sensors", "vis_jy720_35", "aux")
            g_dir = os.path.join(seg, "gt")
            os.makedirs(f_dir, exist_ok=True)
            os.makedirs(a_dir, exist_ok=True)
            os.makedirs(g_dir, exist_ok=True)

            T = 10
            kps10 = [[250.0 + d, 250.0] for d in range(10)]
            records = []
            for fi in range(T):
                cv2.imwrite(os.path.join(f_dir, f"{fi:06d}.png"), np.zeros((512, 512, 3), dtype=np.uint8))
                occ = 2 <= fi <= 5  # 4-frame external occlusion episode (>= 3 frames)
                if not occ:
                    cov = np.ones((24, 24), dtype=np.float32)
                    roi = np.array([238, 238, 262, 262], dtype=np.int32)
                else:
                    cov = np.zeros((1, 1), dtype=np.float32)
                    roi = np.array([0, 0, 1, 1], dtype=np.int32)
                np.savez_compressed(os.path.join(a_dir, f"{fi:06d}.npz"), t1_coverage=cov, t1_roi=roi)
                records.append(
                    {
                        "frame_idx": fi,
                        "targets": [
                            {
                                "target_id": 1,
                                "bbox_amodal_xyxy": [238.0, 238.0, 262.0, 262.0],
                                "visible_fraction": 0.0 if occ else 1.0,
                                "keypoints_px": kps10,
                                "keypoints_visible": [not occ] * 10,
                            }
                        ],
                    }
                )
            with open(os.path.join(g_dir, "vis_jy720_35.jsonl"), "w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec) + "\n")

            model = TAPNativeMiniSAM(use_events=False, use_edge_refiner=False)
            model.eval()
            with torch.no_grad():
                model.mini_sam.mask_head.bias.fill_(2.0)
                model.mini_sam.occ_head[-1].bias.fill_(2.0)
                model.post_head.vis_head.bias.fill_(2.0)

            runner = SharedTAPIRRunner(_MockTAPIR(), img_size=(512, 512))
            payload, cm, gt_masks = evaluate_single_relock_clip(
                seg_dir=seg, clip_name="V4_0001__test", model=model, runner=runner, device=torch.device("cpu")
            )
            expected_17_keys = {
                "rows",
                "names",
                "query",
                "truth",
                "hidden",
                "gt_box",
                "visible_fraction",
                "plain_xy",
                "plain_vis",
                "ours_xy",
                "ours_vis",
                "tapir_xy",
                "tapir_vis",
                "box",
                "held",
                "cent_box",
                "cent_lost",
            }
            self.assertEqual(set(payload.keys()), expected_17_keys)
            self.assertEqual(payload["ours_xy"].shape, (T, 8, 2))
            self.assertEqual(payload["truth"].shape, (8, T, 2))
            self.assertGreater(cm["frames"], 0)

            sc = score_sim_single_npz(payload, gt_masks_128=gt_masks, prefix="ours")
            agg = aggregate_sim_single_scores([sc])
            for k in ("hit4", "on_body", "aj", "occ_acc", "centre_success", "relock"):
                self.assertIsNotNone(agg[k], msg=f"Metric {k} should not be None")
                self.assertTrue(0.0 <= float(agg[k]) <= 1.0, msg=f"Metric {k}={agg[k]} out of [0,1]")
            self.assertEqual(agg["relock_total"], 8)

    def test_training_steps_gradient_flow(self) -> None:
        device = torch.device("cpu")
        B, T, Q = 2, 4, 8
        mask_gt = torch.zeros((B, T, 1, 128, 128), dtype=torch.float32)
        mask_gt[:, :, :, 56:72, 56:72] = 1.0
        other_mask_gt = torch.zeros((B, T, 1, 128, 128), dtype=torch.float32)
        other_mask_gt[0, :, :, 20:32, 20:32] = 1.0
        batch: dict[str, Any] = {
            "rgb": torch.rand((B, T, 3, 512, 512), dtype=torch.float32),
            "events": torch.rand((B, T, 2, 128, 128), dtype=torch.float32),
            "mask_gt": mask_gt,
            "other_mask_gt": other_mask_gt,
            "vis_gt": torch.ones((B, T), dtype=torch.float32),
            "other_vis_gt": torch.tensor([[1.0] * T, [0.0] * T], dtype=torch.float32),
            "box_gt": torch.tensor([[[224.0, 224.0, 288.0, 288.0]] * T] * B, dtype=torch.float32),
            "other_box_gt": torch.tensor([[[80.0, 80.0, 128.0, 128.0]] * T, [[0.0, 0.0, 0.0, 0.0]] * T], dtype=torch.float32),
            "kps_gt": torch.full((B, T, Q, 2), 253.0, dtype=torch.float32),
            "kps_vis": torch.ones((B, T, Q), dtype=torch.float32),
            "kp_slot_valid": torch.ones((B, Q), dtype=torch.bool),
            "prompt_valid_mask": torch.ones((B, Q), dtype=torch.bool),
            "other_pos_pts": torch.full((B, 3, 2), 100.0, dtype=torch.float32),
            "neg_pts": torch.full((B, 4, 2), 32.0, dtype=torch.float32),
            "other_neg_pts": torch.full((B, 4, 2), 400.0, dtype=torch.float32),
            "is_hard_neg": torch.tensor([False, False], dtype=torch.bool),
            "has_kps": torch.tensor([True, True], dtype=torch.bool),
            "has_other": torch.tensor([True, False], dtype=torch.bool),
            "stride": torch.tensor([1, 1], dtype=torch.long),
        }

        runner = SharedTAPIRRunner(_MockTAPIR(), img_size=(512, 512))
        model = TAPNativeMiniSAM(use_events=True, use_edge_refiner=True)
        model.train()

        # Phase 1A, 1B, and Phase 2 (both default mask-first and opt-in point_first_kf=True)
        for fn, kw in [
            (train_step_phase1a, {}),
            (train_step_phase1b, {"mkf_drop_prob": 0.0}),
            (train_step_phase2, {"pred_state_prob": 0.0, "point_first_kf": False}),
            (train_step_phase2, {"pred_state_prob": 1.0, "point_first_kf": True}),
        ]:
            model.zero_grad(set_to_none=True)
            loss, metrics = fn(
                model=model,
                runner=runner,
                batch=batch,
                device=device,
                use_events=True,
                k_short=4,
                k_mid=4,
                amp_dtype=None,
                **kw,
            )
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertIn("loss", metrics)

        # In Phase 2 with point_first_kf=True (T=4 >= 3), MoEQueryFusion sees S >= 2 slots and receives non-zero grad,
        # and MaskFeatureFiLM also receives non-zero grad through modulated TAPIR grids.
        qf_grads = [
            p.grad.abs().max().item()
            for n, p in model.query_fusion.named_parameters()
            if n != "lam" and p.grad is not None
        ]
        self.assertTrue(any(g > 0.0 for g in qf_grads), f"Expected non-zero MoEQueryFusion grads, got {qf_grads}")
        self.assertIsNone(model.query_fusion.lam.grad)
        assert model.film is not None
        film_grads = [p.grad.abs().max().item() for p in model.film.parameters() if p.grad is not None]
        self.assertTrue(any(g > 0.0 for g in film_grads), f"Expected non-zero MaskFeatureFiLM grads, got {film_grads}")

    def test_strict_metrics_accumulator(self) -> None:
        acc = StrictClipAccumulator(
            "dualclutter_test_01",
            total_frames=3,
            inst_meta={"A": {"init_frame": 0, "num_points": 2}, "B": {"init_frame": 0, "num_points": 2}},
        )
        gm_a = np.zeros((128, 128), dtype=np.float32)
        gm_a[20:30, 20:30] = 1.0
        gm_b = np.zeros((128, 128), dtype=np.float32)
        gm_b[80:90, 80:90] = 1.0

        acc.step_clip_frame(
            1,
            {"A": {"gt_vis": True, "gt_mask_128": gm_a}, "B": {"gt_vis": True, "gt_mask_128": gm_b}},
            {
                "A": {"is_active": True, "pred_mask_128": gm_a, "pred_pts_512": np.array([[96.0, 96.0], [100.0, 100.0]]), "pred_pts_vis": np.array([True, True])},
                "B": {"is_active": True, "pred_mask_128": gm_b, "pred_pts_512": np.array([[336.0, 336.0], [340.0, 340.0]]), "pred_pts_vis": np.array([True, True])},
            },
        )
        acc.step_clip_frame(
            2,
            {"A": {"gt_vis": False}, "B": {"gt_vis": False}},
            {
                "A": {"is_active": True, "pred_mask_128": gm_a, "pred_pts_512": np.array([[96.0, 96.0], [100.0, 100.0]]), "pred_pts_vis": np.array([True, True])},
                "B": {"is_active": False, "pred_mask_128": np.zeros((128, 128), dtype=np.float32)},
            },
        )
        clip_sum = acc.summarize()
        rep = aggregate_strict_report("test_dual", [clip_sum], n_boot=50)
        self.assertLess(clip_sum["clip_macro"]["strict_idf1_50"], 1.0)
        self.assertLess(clip_sum["joint_clip_strict_acc"], 1.0)
        self.assertIn("overall", rep)

    def test_lossless_acceleration_session_equivalence(self) -> None:
        self.assertEqual(ACCEL_MODES, ("none", "eager_fast", "cudagraph", "compile", "compile_cudagraph"))
        with tempfile.TemporaryDirectory() as tmp:
            frames = []
            preloaded = []
            for i in range(5):
                fp = os.path.join(tmp, f"{i:04d}.png")
                img = np.zeros((512, 512, 3), dtype=np.uint8)
                cv2.circle(img, (180 + i * 4, 200), 14, (255, 255, 255), -1)
                cv2.circle(img, (340 - i * 4, 260), 14, (180, 220, 255), -1)
                cv2.imwrite(fp, img)
                frames.append(fp)
                rgb_cpu = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
                preloaded.append((rgb_cpu, None))

            model = TAPNativeMiniSAM(use_events=False, use_edge_refiner=True)
            model.eval()
            runner = SharedTAPIRRunner(_MockTAPIR(), img_size=(512, 512))
            inst_meta = {
                "A": {"init_frame": 0, "init_points": np.array([[180.0, 200.0], [186.0, 200.0], [174.0, 200.0]], dtype=np.float32), "neg_points": None},
                "B": {"init_frame": 0, "init_points": np.array([[340.0, 260.0], [346.0, 260.0], [334.0, 260.0]], dtype=np.float32), "neg_points": None},
            }

            for preset in ("full", "mask_first_indep"):
                cfg = TrackerConfig.from_preset(preset)
                ref_tr = run_tracker_clip(frames, 5, inst_meta, model, runner, torch.device("cpu"), config=cfg)
                with AccelerationSession(model, runner, torch.device("cpu"), mode="eager_fast") as backend:
                    fast_tr = run_tracker_clip(
                        frames, 5, inst_meta, model, runner, torch.device("cpu"),
                        config=cfg, accel=backend, preloaded_frames=preloaded,
                    )
                eq = compare_tracker_traces(ref_tr, fast_tr)
                self.assertEqual(eq["active_agree"], 1.0)
                self.assertEqual(eq["pt_vis_agree"], 1.0)
                self.assertGreaterEqual(eq["mean_mask_iou"], 0.9999)
                self.assertLessEqual(eq["max_pt_diff_px"], 1e-3)

            # Verify static M_MAX_SLOTS memory padding produces identical MiniSAMHead logits as unpadded tokens
            from tap_mini_sam.model import InstanceState, KalmanTracker2D, MultiScaleMemoryBank
            from tap_mini_sam.tracker import _assemble_multi_other_memory

            bank = MultiScaleMemoryBank()
            bank.set_anchor(0, torch.randn(4, 256), torch.randn(3, 128), torch.randn(3, 256), 2.5, 1.0)
            bank.push(1, torch.randn(4, 256), torch.randn(3, 128), torch.randn(3, 256), 2.6, 0.9)
            kf = KalmanTracker2D()
            kf.start(200.0, 200.0, 24.0, 18.0)
            st = InstanceState(inst_id="A", state="ACTIVE", bank=bank, kf=kf, tapir_ctx=None, q0=np.zeros((3, 2), dtype=np.float32))
            pos_p, neg_p = torch.randn(3, 96), torch.randn(4, 96)
            m_unpad, p_unpad = _assemble_multi_other_memory(model, 0, [st], [pos_p], [neg_p], 2, torch.device("cpu"), include_others=False)
            m_pad, p_pad = batched_assemble_memory(model, 0, [st], [pos_p], [neg_p], 2, torch.device("cpu"), include_others=False, pad_to=M_MAX_SLOTS)
            self.assertEqual(tuple(m_pad.shape), (1, M_MAX_SLOTS, 96))
            self.assertTrue(torch.allclose(m_unpad[0], m_pad[0, : m_unpad.shape[1]], atol=1e-5))
            hi_t, lo_t, mkf_t = torch.randn(1, 128, 128, 128), torch.randn(1, 256, 64, 64), torch.rand(1, 1, 64, 64)
            lg1, vl1 = model.mini_sam(hi_t, lo_t, m_unpad, m_kf=mkf_t, mem_key_padding_mask=p_unpad)
            lg2, vl2 = model.mini_sam(hi_t, lo_t, m_pad, m_kf=mkf_t, mem_key_padding_mask=p_pad)
            self.assertTrue(torch.allclose(lg1, lg2, atol=1e-5))
            self.assertTrue(torch.allclose(vl1, vl2, atol=1e-5))

    def test_cli_help_entrypoints(self) -> None:
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for mod in ("tap_mini_sam.train", "tap_mini_sam.eval_real", "tap_mini_sam.eval_sim", "tap_mini_sam.benchmark_speed"):
            res = subprocess.run(
                [sys.executable, "-m", mod, "--help"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, msg=f"{mod} --help failed:\n{res.stderr}")


if __name__ == "__main__":
    unittest.main()

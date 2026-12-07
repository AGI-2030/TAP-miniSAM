"""Shared TAPIR loading, memory assembly, and geometry utilities."""

from __future__ import annotations

import contextlib
import math
import os
import sys
from typing import Any, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def fp32_ctx(device: torch.device):
    """Disable CUDA autocast for numerically sensitive TAPIR operations."""
    return torch.amp.autocast("cuda", enabled=False) if device.type == "cuda" else contextlib.nullcontext()


def sample_grid_features(
    feat: torch.Tensor,
    pts_512: torch.Tensor,
    side: float = 512.0,
) -> torch.Tensor:
    """Bilinearly sample ``[B, C, H, W]`` at TAPIR pixel centers ``pts_512 + 0.5`` -> ``[B, Q, C]``."""
    gx = ((pts_512[..., 0] + 0.5) / side) * 2.0 - 1.0
    gy = ((pts_512[..., 1] + 0.5) / side) * 2.0 - 1.0
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)
    sampled = F.grid_sample(
        feat.float(),
        grid.float(),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return sampled.squeeze(-1).transpose(1, 2).to(feat.dtype)


def mask_log_scale(mask_128: torch.Tensor) -> float:
    """Compute normalized log scale of a ``128x128`` mask."""
    area = float(mask_128.float().sum().item())
    frac = max(area / (128.0 * 128.0), 1e-4)
    return 0.5 * math.log(frac)


def box_center_wh(box: torch.Tensor) -> Tuple[float, float, float, float]:
    """Convert ``[x0, y0, x1, y1]`` box tensor to ``(cx, cy, w, h)`` with minimum size 8 px."""
    x0, y0, x1, y1 = [float(v) for v in box.tolist()]
    w = max(x1 - x0, 8.0)
    h = max(y1 - y0, 8.0)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    return cx, cy, w, h


def build_slot_meta(
    slots: list,
    cur_frame_idx: int,
    cur_log_s: float,
    device: torch.device,
    ref_q_lo: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build ``[S, 4]`` metadata tensor for ``MoEQueryFusion``: ``[delta_t, conf, sim, is_anchor]``."""
    ref_vec: Optional[torch.Tensor] = None
    if ref_q_lo is not None:
        ref_vec = F.normalize(ref_q_lo.detach().float().reshape(-1), dim=0)
    elif len(slots) > 0 and getattr(slots[0], "q_lo", None) is not None:
        ref_vec = F.normalize(slots[0].q_lo.detach().float().to(device).reshape(-1), dim=0)

    rows = []
    for idx, sl in enumerate(slots):
        dt = float(max(0, cur_frame_idx - int(sl.frame_idx)))
        conf = float(sl.conf)
        if ref_vec is not None and getattr(sl, "q_lo", None) is not None:
            sl_vec = F.normalize(sl.q_lo.detach().float().to(device).reshape(-1), dim=0)
            sim = float(torch.dot(sl_vec, ref_vec).clamp(-1.0, 1.0).item())
        else:
            sim = math.exp(-abs(float(sl.log_s) - float(cur_log_s)))
        is_anc = 1.0 if (getattr(sl, "is_anchor", idx == 0)) else 0.0
        rows.append([dt, conf, sim, is_anc])
    return torch.tensor(rows, dtype=torch.float32, device=device)


def assemble_memory_tokens(
    model: Any,
    pos_prompt_list: List[torch.Tensor],
    neg_prompt_list: List[torch.Tensor],
    banks: List[Any],
    kfs: List[Any],
    cur_frame_indices: int | List[int],
    device: torch.device,
    other_banks: Optional[List[Optional[Any]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Assemble padded ``[B, M_max, dim]`` memory tokens and ``[B, M_max]`` padding mask."""
    batch_size = len(banks)
    if isinstance(cur_frame_indices, int):
        fi_list = [cur_frame_indices] * batch_size
    else:
        fi_list = [int(x) for x in cur_frame_indices]
    seqs: List[torch.Tensor] = []

    for b in range(batch_size):
        cur_fi = fi_list[b]
        parts: List[torch.Tensor] = [pos_prompt_list[b], neg_prompt_list[b]]

        for sl in banks[b].get_slots():
            dt = float(max(0, cur_fi - int(sl.frame_idx)))
            app = sl.app_tokens.to(device)
            if app.ndim == 2:
                app = app.unsqueeze(0)
            dt_t = torch.tensor([dt], dtype=torch.float32, device=device)
            ls_t = torch.tensor([float(sl.log_s)], dtype=torch.float32, device=device)
            cf_t = torch.tensor([float(sl.conf)], dtype=torch.float32, device=device)
            tok = model.mini_sam.encode_memory_tokens(app, dt_t, ls_t, cf_t, is_self=True)
            parts.append(tok.squeeze(0))

        if other_banks is not None and other_banks[b] is not None:
            sel_slots = other_banks[b].get_slots()[:2]
            for sl in sel_slots:
                dt = float(max(0, cur_fi - int(sl.frame_idx)))
                app = sl.app_tokens.to(device)
                if app.ndim == 2:
                    app = app.unsqueeze(0)
                dt_t = torch.tensor([dt], dtype=torch.float32, device=device)
                ls_t = torch.tensor([float(sl.log_s)], dtype=torch.float32, device=device)
                cf_t = torch.tensor([float(sl.conf)], dtype=torch.float32, device=device)
                tok = model.mini_sam.encode_memory_tokens(app, dt_t, ls_t, cf_t, is_self=False)
                parts.append(tok.squeeze(0))

        mvec = torch.from_numpy(kfs[b].motion_vector(side=512.0)).float().to(device)
        mtok = model.mini_sam.motion_proj(mvec.unsqueeze(0))
        parts.append(mtok)
        seqs.append(torch.cat(parts, dim=0))

    max_len = max(s.shape[0] for s in seqs)
    dim = seqs[0].shape[-1]
    mem = torch.zeros((batch_size, max_len, dim), dtype=seqs[0].dtype, device=device)
    pad_mask = torch.ones((batch_size, max_len), dtype=torch.bool, device=device)
    for b, s in enumerate(seqs):
        m = s.shape[0]
        mem[b, :m] = s
        pad_mask[b, :m] = False
    return mem, pad_mask


def load_frozen_tapir(
    device: torch.device,
    tapir_ckpt: Optional[str] = None,
) -> nn.Module:
    """Load BootsTAPIR and strictly freeze 100% of its parameters.

    Resolves weights via ``tapir_ckpt``, ``TAP_MINI_SAM_TAPIR_CKPT``, or ``BOOTSTAPIR_CKPT``.
    Optionally uses external helper code if ``TAP_EVENT_JEPA_SRC`` is configured.
    """
    extra_src = os.environ.get("TAP_EVENT_JEPA_SRC", "").strip()
    if extra_src and os.path.isdir(extra_src) and extra_src not in sys.path:
        sys.path.insert(0, extra_src)

    ckpt_resolved = (
        tapir_ckpt
        or os.environ.get("TAP_MINI_SAM_TAPIR_CKPT", "").strip()
        or os.environ.get("BOOTSTAPIR_CKPT", "").strip()
        or None
    )

    tapir: Optional[nn.Module] = None
    if extra_src:
        try:
            from tap_event_jepa.coord.train import TAP_REPO, WEIGHTS  # type: ignore
            from tap_event_jepa.injection import load_tap_with_injection  # type: ignore

            tapir = load_tap_with_injection(TAP_REPO, ckpt_resolved or WEIGHTS, 0, device)
        except Exception:
            tapir = None

        if tapir is None:
            try:
                from tap_event_jepa.models.tapir_wrapper import load_bootstapir  # type: ignore

                tapir = load_bootstapir(ckpt_path=ckpt_resolved, device=device)
            except Exception:
                tapir = None

    if tapir is None:
        from tapnet.torch import tapir_model  # type: ignore

        tapir = tapir_model.TAPIR(
            pyramid_level=1,
            use_causal_conv=True,
            extra_convs=True,
        )
        if ckpt_resolved and os.path.isfile(ckpt_resolved):
            state = torch.load(ckpt_resolved, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            tapir.load_state_dict(state, strict=False)
        tapir = tapir.to(device)

    try:
        from tap_event_jepa.target.pipeline import install_box_gate, set_refinement_iters  # type: ignore

        tapir = set_refinement_iters(install_box_gate(tapir), 1)
    except Exception:
        pass

    tapir.eval()
    for p in tapir.parameters():
        p.requires_grad_(False)
    return tapir


def init_base_q_features(
    runner: Any,
    rgb0_m11: torch.Tensor,
    kps_0: torch.Tensor,
    grids_0: Any = None,
) -> Tuple[Any, int]:
    """Create a TAPIR ``QueryFeatures`` object and return ``(qf, num_levels)``."""
    device = rgb0_m11.device
    with torch.no_grad(), fp32_ctx(device):
        try:
            from tap_event_jepa.coord.backbone_batches import query_descriptors  # type: ignore

            video0 = rgb0_m11.float()
            if video0.ndim == 4:
                if video0.shape[1] == 3 and video0.shape[-1] != 3:
                    video0 = video0.permute(0, 2, 3, 1)
                video0 = video0.unsqueeze(1)
            qf = query_descriptors(runner.tapir, video0, kps_0.float())
            num_levels = max(1, len(qf.resolutions) - 1) if hasattr(qf, "resolutions") else 1
            return qf, num_levels
        except Exception:
            pass

        if hasattr(runner.tapir, "get_query_features") and grids_0 is not None:
            batch_size, n_q, _ = kps_0.shape
            zeros_t = torch.zeros((batch_size, n_q, 1), device=device, dtype=torch.float32)
            qp = torch.cat([zeros_t, kps_0[..., 1:2].float(), kps_0[..., 0:1].float()], dim=-1)
            qf = runner.tapir.get_query_features(
                runner.img_size, is_training=False, query_points=qp, feature_grids=grids_0
            )
            num_levels = max(1, len(qf.resolutions) - 1) if hasattr(qf, "resolutions") else 1
            return qf, num_levels

    num_levels = (
        max(1, len(grids_0.resolutions) - 1)
        if grids_0 is not None and hasattr(grids_0, "resolutions")
        else 1
    )
    return None, num_levels


def init_causal_ctx(
    runner: Any,
    num_q: int,
    batch_size: int,
    num_levels: int,
    device: torch.device,
) -> Any:
    """Create TAPIR causal context repeated along batch dim when ``batch_size > 1``."""
    with fp32_ctx(device):
        state = None
        try:
            from tap_event_jepa.target.pipeline import initial_causal_state  # type: ignore

            state = initial_causal_state(runner.tapir, num_q, num_levels, device)
        except Exception:
            if hasattr(runner.tapir, "construct_initial_causal_state"):
                state = runner.tapir.construct_initial_causal_state(num_q, num_levels)
                if isinstance(state, list):
                    state = [
                        {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in g.items()}
                        for g in state
                    ]

        if state is not None and batch_size > 1 and isinstance(state, list):
            state = [
                {
                    k: (v.repeat(batch_size, *([1] * (v.ndim - 1))).contiguous() if isinstance(v, torch.Tensor) else v)
                    for k, v in g.items()
                }
                for g in state
            ]
        return state

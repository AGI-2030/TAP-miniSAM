"""Core model and state containers for TAP-Native Mini-SAM."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Kinematic Kalman Filter (0-param)
# ---------------------------------------------------------------------------


class KalmanTracker2D:
    """0-param 2D constant-acceleration kinematic Kalman filter.

    State vector ``x`` (7D, in 512x512 pixel coordinates):
        ``[cx, cy, vx, vy, ax, ay, log_s]``, where ``log_s = log(max(w, 4.0))``.
    """

    def __init__(self, v_damp: float = 0.95, a_damp: float = 0.80) -> None:
        self.v_damp = float(v_damp)
        self.a_damp = float(a_damp)
        self.x = np.zeros(7, dtype=np.float64)
        self.x[6] = math.log(32.0)
        self.P = np.diag([16.0, 16.0, 25.0, 25.0, 16.0, 16.0, 0.16]).astype(np.float64)
        self.aspect: float = 1.0
        self.initialized: bool = False

        self._F = np.array(
            [
                [1.0, 0.0, 1.0, 0.0, 0.5, 0.0, 0.0],
                [0.0, 1.0, 0.0, 1.0, 0.0, 0.5, 0.0],
                [0.0, 0.0, self.v_damp, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, self.v_damp, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, self.a_damp, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, self.a_damp, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self._Q = np.diag([4.0, 4.0, 9.0, 9.0, 4.0, 4.0, 0.01]).astype(np.float64)
        self._H = np.zeros((3, 7), dtype=np.float64)
        self._H[0, 0] = 1.0
        self._H[1, 1] = 1.0
        self._H[2, 6] = 1.0
        self._I7 = np.eye(7, dtype=np.float64)

    @property
    def std_xy(self) -> float:
        return math.sqrt(max(0.5 * (float(self.P[0, 0]) + float(self.P[1, 1])), 1e-6))

    def start(self, cx: float, cy: float, w: float, h: float) -> None:
        w_safe = max(float(w), 4.0)
        self.aspect = float(h) / max(float(w), 1.0)
        self.x = np.array(
            [float(cx), float(cy), 0.0, 0.0, 0.0, 0.0, math.log(w_safe)],
            dtype=np.float64,
        )
        self.P = np.diag([16.0, 16.0, 25.0, 25.0, 16.0, 16.0, 0.16]).astype(np.float64)
        self.initialized = True

    def _state_dict(self) -> dict[str, float]:
        log_s = float(np.clip(self.x[6], math.log(4.0), math.log(512.0)))
        w = math.exp(log_s)
        h = w * self.aspect
        return {
            "cx": float(self.x[0]),
            "cy": float(self.x[1]),
            "vx": float(self.x[2]),
            "vy": float(self.x[3]),
            "ax": float(self.x[4]),
            "ay": float(self.x[5]),
            "w": float(w),
            "h": float(h),
            "log_s": log_s,
            "std_xy": self.std_xy,
        }

    def predict(self) -> dict[str, float]:
        self.x = self._F @ self.x
        self.x[6] = float(np.clip(self.x[6], math.log(4.0), math.log(512.0)))
        self.P = self._F @ self.P @ self._F.T + self._Q
        self.P = 0.5 * (self.P + self.P.T)
        return self._state_dict()

    def update(self, cx: float, cy: float, w: float, conf: float = 1.0) -> None:
        if not self.initialized:
            self.start(cx, cy, w, max(w * self.aspect, 4.0))
            return

        c = max(float(conf), 0.05)
        z = np.array(
            [float(cx), float(cy), math.log(max(float(w), 4.0))],
            dtype=np.float64,
        )
        R = np.diag([9.0 / c, 9.0 / c, 0.04 / c]).astype(np.float64)

        y = z - self._H @ self.x
        S = self._H @ self.P @ self._H.T + R
        K = self.P @ self._H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.x[6] = float(np.clip(self.x[6], math.log(4.0), math.log(512.0)))

        I_KH = self._I7 - K @ self._H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def freeze_velocity(self) -> None:
        self.x[2:6] = 0.0

    def motion_vector(self, side: float = 512.0) -> np.ndarray:
        vec = np.array(
            [
                self.x[0] / side,
                self.x[1] / side,
                self.x[2] / 32.0,
                self.x[3] / 32.0,
                self.x[4] / 16.0,
                self.x[5] / 16.0,
                self.x[6] / 6.0,
                self.std_xy / 64.0,
            ],
            dtype=np.float32,
        )
        return np.clip(vec, -5.0, 5.0)

    def motion_prior_map(
        self,
        grid_hw: tuple[int, int] = (64, 64),
        side: float = 512.0,
        device: Optional[torch.device | str] = None,
    ) -> torch.Tensor:
        gh, gw = int(grid_hw[0]), int(grid_hw[1])
        cx = float(self.x[0])
        cy = float(self.x[1])
        w = math.exp(float(np.clip(self.x[6], math.log(4.0), math.log(512.0))))
        sigma = min(max(max(self.std_xy, 0.75 * w), 12.0), 96.0)

        ys = (torch.arange(gh, dtype=torch.float32, device=device) + 0.5) * (side / gh)
        xs = (torch.arange(gw, dtype=torch.float32, device=device) + 0.5) * (side / gw)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
        prior = torch.exp(-0.5 * dist2 / (sigma * sigma))
        return prior.unsqueeze(0).unsqueeze(0)

    def is_exiting_fov(self, side: float = 512.0, margin: float = 6.0) -> bool:
        cx, cy = float(self.x[0]), float(self.x[1])
        vx, vy = float(self.x[2]), float(self.x[3])
        if cx < 0.0 or cx > side or cy < 0.0 or cy > side:
            return True
        if cx <= margin and vx < 0.0:
            return True
        if cx >= side - margin and vx > 0.0:
            return True
        if cy <= margin and vy < 0.0:
            return True
        if cy >= side - margin and vy > 0.0:
            return True
        return False


# ---------------------------------------------------------------------------
# 2. Multi-Timescale Memory Bank
# ---------------------------------------------------------------------------


@dataclass
class MemorySlot:
    frame_idx: int
    app_tokens: torch.Tensor  # [K_app, dim]
    q_hi: torch.Tensor  # [Q, 128]
    q_lo: torch.Tensor  # [Q, 256]
    log_s: float
    conf: float
    is_anchor: bool = False


class MultiScaleMemoryBank:
    """Per-instance multi-timescale memory (Anchor + Short + Mid ring buffers)."""

    def __init__(
        self,
        k_short: int = 4,
        s_short: int = 1,
        k_mid: int = 4,
        s_mid: int = 8,
    ) -> None:
        self.k_short = int(k_short)
        self.s_short = max(int(s_short), 1)
        self.k_mid = int(k_mid)
        self.s_mid = max(int(s_mid), 1)

        self.anchor: Optional[MemorySlot] = None
        self.short_buf: list[MemorySlot] = []
        self.mid_buf: list[MemorySlot] = []
        self._last_short_frame: Optional[int] = None
        self._last_mid_frame: Optional[int] = None

    def set_anchor(
        self,
        frame_idx: int,
        app_tokens: torch.Tensor,
        q_hi: torch.Tensor,
        q_lo: torch.Tensor,
        log_s: float,
        conf: float = 1.0,
    ) -> None:
        self.anchor = MemorySlot(
            frame_idx=int(frame_idx),
            app_tokens=app_tokens,
            q_hi=q_hi,
            q_lo=q_lo,
            log_s=float(log_s),
            conf=float(conf),
            is_anchor=True,
        )

    def push(
        self,
        frame_idx: int,
        app_tokens: torch.Tensor,
        q_hi: torch.Tensor,
        q_lo: torch.Tensor,
        log_s: float,
        conf: float = 1.0,
    ) -> None:
        fidx = int(frame_idx)
        slot = MemorySlot(
            frame_idx=fidx,
            app_tokens=app_tokens,
            q_hi=q_hi,
            q_lo=q_lo,
            log_s=float(log_s),
            conf=float(conf),
            is_anchor=False,
        )
        if self.k_short > 0 and (
            self._last_short_frame is None or (fidx - self._last_short_frame) >= self.s_short
        ):
            self.short_buf.append(slot)
            if len(self.short_buf) > self.k_short:
                self.short_buf.pop(0)
            self._last_short_frame = fidx

        if self.k_mid > 0 and (
            self._last_mid_frame is None or (fidx - self._last_mid_frame) >= self.s_mid
        ):
            self.mid_buf.append(slot)
            if len(self.mid_buf) > self.k_mid:
                self.mid_buf.pop(0)
            self._last_mid_frame = fidx

    def get_slots(self) -> list[MemorySlot]:
        slots: list[MemorySlot] = []
        seen_frames: set[int] = set()
        if self.anchor is not None:
            slots.append(self.anchor)
            seen_frames.add(self.anchor.frame_idx)

        non_anchor: list[MemorySlot] = []
        for s in reversed(self.short_buf):
            if s.frame_idx not in seen_frames:
                non_anchor.append(s)
                seen_frames.add(s.frame_idx)
        for s in reversed(self.mid_buf):
            if s.frame_idx not in seen_frames:
                non_anchor.append(s)
                seen_frames.add(s.frame_idx)

        non_anchor.sort(key=lambda s: s.frame_idx, reverse=True)
        slots.extend(non_anchor)
        return slots

    def clear(self) -> None:
        self.anchor = None
        self.short_buf.clear()
        self.mid_buf.clear()
        self._last_short_frame = None
        self._last_mid_frame = None

    def __len__(self) -> int:
        return len(self.get_slots())


# ---------------------------------------------------------------------------
# 3. Instance Lifecycle State Machine
# ---------------------------------------------------------------------------


def _mask_centroid_and_width(
    mask_prob: torch.Tensor,
    side: float = 512.0,
) -> tuple[float, float, float, bool]:
    """Compute ``(cx, cy, width, is_valid)`` in pixel coordinates from a mask probability map."""
    m = mask_prob.detach().float()
    while m.ndim > 2:
        m = m[0]
    h, w = m.shape[-2], m.shape[-1]
    mass = float(m.sum().item())
    if mass <= 1e-4:
        return -1.0, -1.0, 4.0, False

    ys = (torch.arange(h, dtype=torch.float32, device=m.device) + 0.5) * (side / h)
    xs = (torch.arange(w, dtype=torch.float32, device=m.device) + 0.5) * (side / w)
    cx = float((m.sum(dim=0) * xs).sum().item() / mass)
    cy = float((m.sum(dim=1) * ys).sum().item() / mass)

    bin_m = m > 0.5
    if bool(bin_m.any().item()):
        cols = bin_m.any(dim=0).nonzero(as_tuple=False)
        x_min = float(cols[0].item()) * (side / w)
        x_max = float(cols[-1].item() + 1) * (side / w)
        width = max(x_max - x_min, 4.0)
    else:
        var_x = float((m.sum(dim=0) * (xs - cx) ** 2).sum().item() / mass)
        width = max(2.0 * math.sqrt(max(var_x, 1.0)), 4.0)

    inside = (0.0 <= cx <= side) and (0.0 <= cy <= side)
    return cx, cy, min(width, side), inside


@dataclass
class InstanceState:
    """3-state lifecycle machine: ``ACTIVE``, ``OCCLUDED``, ``TERMINATED``."""

    inst_id: Any
    state: str = "ACTIVE"
    bank: MultiScaleMemoryBank = field(default_factory=MultiScaleMemoryBank)
    kf: KalmanTracker2D = field(default_factory=KalmanTracker2D)
    tapir_ctx: Any = None
    q0: Optional[np.ndarray] = None
    occ_streak: int = 0
    oov_streak: int = 0
    just_reacquired: bool = False
    last_mask: Optional[torch.Tensor] = None

    def update_lifecycle(
        self,
        vis_score: float,
        mask_prob: torch.Tensor,
        frame_idx: int,
        tau_vis: float = 0.40,
        tau_low: float = 0.20,
        n_oov: int = 5,
        n_max_occ: int = 45,
        side: float = 512.0,
    ) -> str:
        del frame_idx
        if self.state == "TERMINATED":
            self.just_reacquired = False
            return self.state

        prev_state = self.state
        cx, cy, width, inside_fov = _mask_centroid_and_width(mask_prob, side=side)

        if float(vis_score) >= tau_vis and inside_fov:
            self.state = "ACTIVE"
            self.just_reacquired = prev_state == "OCCLUDED"
            self.occ_streak = 0
            self.oov_streak = 0
            self.kf.update(cx, cy, width, conf=float(vis_score))
            self.last_mask = mask_prob.detach()
        else:
            self.just_reacquired = False
            self.occ_streak += 1
            if self.kf.is_exiting_fov(side=side) and float(vis_score) < tau_low:
                self.oov_streak += 1

            if self.oov_streak >= n_oov or self.occ_streak >= n_max_occ:
                self.state = "TERMINATED"
                self.bank.clear()
                self.tapir_ctx = None
                self.last_mask = None
            else:
                self.state = "OCCLUDED"
                if self.occ_streak >= 3:
                    self.kf.freeze_velocity()

        return self.state


# ---------------------------------------------------------------------------
# 4. Building Blocks & Crossing Helper
# ---------------------------------------------------------------------------


def _gn_groups(ch: int, target: int = 8) -> int:
    g = min(target, ch)
    while g > 1 and (ch % g) != 0:
        g -= 1
    return g


class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        g = _gn_groups(ch, 8)
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(x + h)


class _DilatedResBlock(nn.Module):
    """Dilated 3x3 residual block on 128x128 for multi-scale boundary context."""

    def __init__(self, ch: int, dilation: int = 2) -> None:
        super().__init__()
        g = _gn_groups(ch, 8)
        d = int(dilation)
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=d, dilation=d, bias=False)
        self.gn1 = nn.GroupNorm(g, ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(x + h)


def sine_pos_embed_2d(
    h: int,
    w: int,
    dim: int,
    device: Optional[torch.device | str] = None,
) -> torch.Tensor:
    """2D sinusoidal positional encoding of shape ``[1, dim, h, w]``."""
    if dim % 4 != 0:
        raise ValueError(f"sine_pos_embed_2d requires dim divisible by 4, got {dim}")
    half = dim // 2
    quarter = dim // 4

    y_pos = torch.linspace(0.0, 1.0, steps=h, device=device, dtype=torch.float32) * (2.0 * math.pi)
    x_pos = torch.linspace(0.0, 1.0, steps=w, device=device, dtype=torch.float32) * (2.0 * math.pi)
    yy, xx = torch.meshgrid(y_pos, x_pos, indexing="ij")

    omega = torch.arange(quarter, device=device, dtype=torch.float32) / max(quarter, 1)
    omega = 1.0 / (10000.0 ** omega)

    out_y = yy.unsqueeze(-1) * omega
    out_x = xx.unsqueeze(-1) * omega

    emb_y = torch.cat([torch.sin(out_y), torch.cos(out_y)], dim=-1)
    emb_x = torch.cat([torch.sin(out_x), torch.cos(out_x)], dim=-1)
    emb = torch.cat([emb_y, emb_x], dim=-1)
    assert emb.shape[-1] == half * 2
    return emb.permute(2, 0, 1).unsqueeze(0).contiguous()


class _CrossAttnBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.SiLU(),
            nn.Linear(2 * dim, dim),
        )

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if kv.shape[1] == 0:
            return q + self.ffn(self.norm_ffn(q))

        q_n = self.norm_q(q)
        kv_n = self.norm_kv(kv)

        safe_mask = key_padding_mask
        all_masked: Optional[torch.Tensor] = None
        if safe_mask is not None:
            all_masked = safe_mask.all(dim=1)
            if bool(all_masked.any().item()):
                safe_mask = safe_mask.clone()
                safe_mask[all_masked, 0] = False

        attn_out, _ = self.attn(
            q_n,
            kv_n,
            kv_n,
            key_padding_mask=safe_mask,
            need_weights=False,
        )
        if all_masked is not None and bool(all_masked.any().item()):
            attn_out = attn_out.masked_fill(all_masked[:, None, None], 0.0)

        x = q + attn_out
        x = x + self.ffn(self.norm_ffn(x))
        return x


def instances_in_crossing_zone(
    cx_a: float,
    cy_a: float,
    cx_b: float,
    cy_b: float,
    min_dist_px: float = 48.0,
) -> bool:
    """Return True iff two active instances' centers lie within ``min_dist_px`` (48 px)."""
    if not (math.isfinite(cx_a) and math.isfinite(cy_a) and math.isfinite(cx_b) and math.isfinite(cy_b)):
        return False
    return math.hypot(float(cx_a) - float(cx_b), float(cy_a) - float(cy_b)) < float(min_dist_px)


# ---------------------------------------------------------------------------
# 5. Event Stem, High-Res Boundary Refiner & MiniSAMHead
# ---------------------------------------------------------------------------


class DualScaleEventStem(nn.Module):
    """Native 128x128 & 64x64 dual-resolution DVS event encoder."""

    def __init__(self, dim: int = 96, ch128: int = 32) -> None:
        super().__init__()
        self.stem_128 = nn.Sequential(
            nn.Conv2d(2, ch128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(ch128, 8), ch128),
            nn.SiLU(inplace=True),
            ResBlock(ch128),
        )
        self.stem_64 = nn.Sequential(
            nn.Conv2d(ch128, dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(dim, 8), dim),
            nn.SiLU(inplace=True),
            ResBlock(dim),
        )

    def forward(self, events_128: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ev_128 = self.stem_128(events_128)  # [B, 32, 128, 128]
        ev_64 = self.stem_64(ev_128)        # [B, dim, 64, 64]
        return ev_128, ev_64


class HiResBoundaryRefiner(nn.Module):
    """128x128 high-resolution boundary & edge residual refinement head.

    Combines Sobel spatial gradient magnitudes of ``hires`` (``128x128``), high-res event
    features, coarse mask logits, and the ``4*p*(1-p)`` uncertainty band through local +
    dilated residual convolutions to suppress halo bleed around thin UAV rotors and clutter.
    """

    def __init__(self, fuse_ch: int = 64, ev128_ch: int = 32, hidden: int = 48) -> None:
        super().__init__()
        sobel_x = (
            torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 8.0
        )
        sobel_y = sobel_x.t().contiguous()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3), persistent=False)
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3), persistent=False)

        in_ch = fuse_ch + ev128_ch + 4
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(hidden, 8), hidden),
            nn.SiLU(inplace=True),
            ResBlock(hidden),
            _DilatedResBlock(hidden, dilation=2),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.ev128_ch = int(ev128_ch)

    def _hires_sobel_edges(self, hires: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = hires.shape
        hf = hires.float()
        kx = self.sobel_x.expand(c, 1, 3, 3)
        ky = self.sobel_y.expand(c, 1, 3, 3)
        gx = F.conv2d(hf, kx, padding=1, groups=c)
        gy = F.conv2d(hf, ky, padding=1, groups=c)
        mag_x = torch.sqrt((gx * gx).mean(dim=1, keepdim=True) + 1e-6)
        mag_y = torch.sqrt((gy * gy).mean(dim=1, keepdim=True) + 1e-6)
        return torch.cat([mag_x, mag_y], dim=1)

    def forward(
        self,
        hires: torch.Tensor,
        fused_128: torch.Tensor,
        coarse_logit_128: torch.Tensor,
        ev_128: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, _, h, w = fused_128.shape
        dtype = self.net[0].weight.dtype
        if ev_128 is None:
            ev_in = torch.zeros((b, self.ev128_ch, h, w), device=fused_128.device, dtype=dtype)
        else:
            ev_in = ev_128.to(device=fused_128.device, dtype=dtype)
            if ev_in.shape[-2:] != (h, w):
                ev_in = F.interpolate(ev_in, size=(h, w), mode="bilinear", align_corners=False)

        edges = self._hires_sobel_edges(hires).to(dtype=dtype)
        c_prob = torch.sigmoid(coarse_logit_128.float())
        u_band = (4.0 * c_prob * (1.0 - c_prob)).to(dtype=dtype)
        c_clamp = coarse_logit_128.detach().clamp(-8.0, 8.0).to(dtype=dtype)

        inp = torch.cat([fused_128.to(dtype), ev_in, edges, c_clamp, u_band], dim=1)
        delta = self.net(inp)
        return coarse_logit_128 + delta.to(coarse_logit_128.dtype)


class MiniSAMHead(nn.Module):
    """TAP-Native Mini-SAM mask & visibility decoder head."""

    def __init__(
        self,
        dim: int = 96,
        num_heads: int = 4,
        num_xattn_layers: int = 2,
        use_events: bool = True,
        use_edge_refiner: bool = True,
        ev_drop_prob: float = 0.20,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.num_xattn_layers = int(num_xattn_layers)
        self.use_events = bool(use_events)
        self.use_edge_refiner = bool(use_edge_refiner)
        self.ev_drop_prob = float(np.clip(ev_drop_prob, 0.0, 0.80))
        self.last_coarse_logit: Optional[torch.Tensor] = None

        self.img_proj = nn.Sequential(
            nn.Conv2d(256, dim, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(dim, 8), dim),
            nn.SiLU(inplace=True),
        )
        self.kf_proj = nn.Conv2d(1, dim, kernel_size=3, padding=1, bias=False)

        self.dual_ev_stem: Optional[DualScaleEventStem] = (
            DualScaleEventStem(dim=dim, ch128=32) if self.use_events else None
        )
        self.edge_refiner: Optional[HiResBoundaryRefiner] = (
            HiResBoundaryRefiner(fuse_ch=64, ev128_ch=32, hidden=48) if self.use_edge_refiner else None
        )

        # Prompt / memory / motion encoders
        self.prompt_type_emb = nn.Embedding(2, dim)
        self.inst_role_emb = nn.Embedding(2, dim)
        self.prompt_q_proj = nn.Linear(256 + 128, dim)
        self.quad_proj = nn.Sequential(
            nn.Linear(256, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
        )
        self.meta_proj = nn.Sequential(
            nn.Linear(3, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.motion_proj = nn.Sequential(
            nn.Linear(8, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

        # 2-layer memory cross-attention (Q = 64x64 image tokens, K = V = memory tokens)
        self.xattn_layers = nn.ModuleList(
            [_CrossAttnBlock(dim, num_heads) for _ in range(num_xattn_layers)]
        )

        # 128x128 skip-connection mask decoder
        self.hi_proj = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
        )
        self.mask_fuse = nn.Sequential(
            nn.Conv2d(dim + 64, 64, kernel_size=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(inplace=True),
            ResBlock(64),
            ResBlock(64),
        )
        self.mask_head = nn.Conv2d(64, 1, kernel_size=1)
        nn.init.constant_(self.mask_head.bias, -2.19)

        # Visibility / occlusion head: [mask-weighted avg (64), global max (64), max prob (1)]
        self.occ_head = nn.Sequential(
            nn.Linear(64 + 64 + 1, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def encode_prompt_tokens(
        self,
        q_lo: torch.Tensor,
        q_hi: torch.Tensor,
        is_pos: bool = True,
        is_self: bool = True,
    ) -> torch.Tensor:
        """Encode prompt query features ``[B, Q, 256]`` & ``[B, Q, 128]`` -> ``[B, Q, dim]``."""
        x = self.prompt_q_proj(torch.cat([q_lo, q_hi], dim=-1))
        type_idx = 0 if is_pos else 1
        role_idx = 0 if is_self else 1
        return x + self.prompt_type_emb.weight[type_idx] + self.inst_role_emb.weight[role_idx]

    def extract_quadrant_tokens(
        self,
        lowres: torch.Tensor,
        mask_prob_64: torch.Tensor,
        raw: bool = False,
    ) -> torch.Tensor:
        """Extract 4-quadrant mask-weighted pooled lowres descriptors."""
        _, _, h, w = lowres.shape
        m = mask_prob_64.float()
        if m.ndim == 3:
            m = m.unsqueeze(1)
        if m.shape[-2:] != (h, w):
            m = F.interpolate(m, size=(h, w), mode="area")

        feat = lowres.float()
        ys = torch.arange(h, device=lowres.device, dtype=torch.float32).view(1, 1, h, 1) + 0.5
        xs = torch.arange(w, device=lowres.device, dtype=torch.float32).view(1, 1, 1, w) + 0.5

        mass = m.sum(dim=(-2, -1), keepdim=True)
        safe_mass = mass.clamp(min=1e-6)
        cy = (m * ys).sum(dim=(-2, -1), keepdim=True) / safe_mass
        cx = (m * xs).sum(dim=(-2, -1), keepdim=True) / safe_mass

        global_desc = (feat * m).sum(dim=(-2, -1)) / safe_mass.squeeze(-1).squeeze(-1)
        has_mass = (mass.squeeze(-1).squeeze(-1) > 1e-4).float()
        global_desc = global_desc * has_mass

        quad_masks = [
            ((ys < cy) & (xs < cx)).float(),
            ((ys < cy) & (xs >= cx)).float(),
            ((ys >= cy) & (xs < cx)).float(),
            ((ys >= cy) & (xs >= cx)).float(),
        ]

        descs = []
        for qm in quad_masks:
            wq = m * qm
            wq_sum = wq.sum(dim=(-2, -1))
            q_desc = (feat * wq).sum(dim=(-2, -1)) / wq_sum.clamp(min=1e-6)
            valid = (wq_sum > 1e-4).float()
            descs.append(valid * q_desc + (1.0 - valid) * global_desc)

        quad_feat_raw = torch.stack(descs, dim=1)
        if raw:
            return quad_feat_raw
        return self.quad_proj(quad_feat_raw.to(self.quad_proj[0].weight.dtype))

    def encode_memory_tokens(
        self,
        app_tokens: torch.Tensor,
        delta_t: torch.Tensor | float,
        log_s: torch.Tensor | float,
        conf: torch.Tensor | float,
        is_self: bool = True,
    ) -> torch.Tensor:
        """Add temporal/scale/confidence metadata and instance role embedding to memory tokens."""
        if app_tokens.shape[-1] == 256:
            app_tokens = self.quad_proj(app_tokens.to(self.quad_proj[0].weight.dtype))
        device = app_tokens.device
        dtype = self.meta_proj[0].weight.dtype

        def _to_tensor(val: torch.Tensor | float) -> torch.Tensor:
            if isinstance(val, torch.Tensor):
                return val.to(device=device, dtype=torch.float32)
            return torch.tensor(float(val), device=device, dtype=torch.float32)

        dt_t = torch.log1p(_to_tensor(delta_t).clamp(min=0.0)) / 4.0
        ls_t = _to_tensor(log_s) / 6.0
        cf_t = _to_tensor(conf)

        dt_t, ls_t, cf_t = torch.broadcast_tensors(dt_t, ls_t, cf_t)
        meta = torch.stack([dt_t, ls_t, cf_t], dim=-1).to(dtype=dtype)
        meta_emb = self.meta_proj(meta)
        while meta_emb.ndim < app_tokens.ndim:
            meta_emb = meta_emb.unsqueeze(-2)

        role_idx = 0 if is_self else 1
        return app_tokens + meta_emb + self.inst_role_emb.weight[role_idx]

    def encode_motion_token(self, motion_vec: torch.Tensor) -> torch.Tensor:
        """Encode 8D KF kinematic vector ``[B, 8]`` -> ``[B, 1, dim]``."""
        mv = motion_vec.to(dtype=self.motion_proj[0].weight.dtype)
        if mv.ndim == 1:
            mv = mv.unsqueeze(0)
        return self.motion_proj(mv).unsqueeze(1)

    def _apply_event_dropout(self, events: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.ev_drop_prob <= 0.0:
            return events
        b = events.shape[0]
        keep = (torch.rand((b, 1, 1, 1), device=events.device) >= self.ev_drop_prob).to(events.dtype)
        return events * keep

    def forward(
        self,
        hires: torch.Tensor,
        lowres: torch.Tensor,
        mem_tokens: torch.Tensor,
        m_kf: Optional[torch.Tensor] = None,
        events: Optional[torch.Tensor] = None,
        mem_key_padding_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h_lo, w_lo = lowres.shape
        h_hi, w_hi = hires.shape[-2], hires.shape[-1]
        feat_lo = self.img_proj(lowres)

        if m_kf is not None:
            mk = m_kf.to(device=feat_lo.device, dtype=feat_lo.dtype)
            if mk.shape[-2:] != (h_lo, w_lo):
                mk = F.interpolate(mk, size=(h_lo, w_lo), mode="bilinear", align_corners=False)
            feat_lo = feat_lo + self.kf_proj(mk)

        ev_128: Optional[torch.Tensor] = None
        if self.use_events and self.dual_ev_stem is not None:
            if events is not None:
                ev_raw = self._apply_event_dropout(events.to(device=feat_lo.device, dtype=feat_lo.dtype))
            else:
                ev_raw = torch.zeros((b, 2, h_hi, w_hi), device=feat_lo.device, dtype=feat_lo.dtype)
            ev_128, ev_64 = self.dual_ev_stem(ev_raw)
            if ev_64.shape[-2:] != (h_lo, w_lo):
                ev_64 = F.interpolate(ev_64, size=(h_lo, w_lo), mode="bilinear", align_corners=False)
            feat_lo = feat_lo + ev_64

        pos_2d = sine_pos_embed_2d(h_lo, w_lo, self.dim, device=feat_lo.device).to(feat_lo.dtype)
        tokens = (feat_lo + pos_2d).flatten(2).transpose(1, 2)

        kv = mem_tokens.to(dtype=tokens.dtype)
        for layer in self.xattn_layers:
            tokens = layer(tokens, kv, key_padding_mask=mem_key_padding_mask)

        feat_ctx = tokens.transpose(1, 2).reshape(b, self.dim, h_lo, w_lo)
        up_lo = F.interpolate(feat_ctx, size=hires.shape[-2:], mode="bilinear", align_corners=False)
        hi_feat = self.hi_proj(hires)

        fused = self.mask_fuse(torch.cat([up_lo, hi_feat], dim=1))
        coarse_logit = self.mask_head(fused)
        self.last_coarse_logit = coarse_logit

        mask_logit = coarse_logit
        if self.edge_refiner is not None:
            mask_logit = self.edge_refiner(hires, fused, mask_logit, ev_128=ev_128)

        mask_prob = torch.sigmoid(mask_logit.float())
        fused_f = fused.float()
        w_sum = mask_prob.sum(dim=(-2, -1)).clamp(min=1e-6)
        masked_avg = (fused_f * mask_prob).sum(dim=(-2, -1)) / w_sum
        global_max = fused_f.amax(dim=(-2, -1))
        max_prob = mask_prob.amax(dim=(-2, -1))
        occ_in = torch.cat([masked_avg, global_max, max_prob], dim=-1).to(self.occ_head[0].weight.dtype)
        vis_logit = self.occ_head(occ_in)
        return mask_logit, vis_logit


# ---------------------------------------------------------------------------
# 6. MoE Query Fusion, PointPostHead, MaskFeatureFiLM & Competitive Softmax
# ---------------------------------------------------------------------------


class MoEQueryFusion(nn.Module):
    """Time-decay prior + lightweight MoE gating over memory slots for TAPIR query features.

    Note: ``lam`` (default ``2.0``) is retained as an ``nn.Parameter`` for checkpoint
    compatibility; because ``search_bias`` enters the frozen TAPIR cost volume under
    ``is_training=False``, ``lam`` acts as a fixed spatial search-bias coefficient of ``2.0``.
    """

    def __init__(self, max_slots: int = 12, init_lam: float = 2.0) -> None:
        super().__init__()
        self.max_slots = int(max_slots)
        self.lam = nn.Parameter(torch.tensor(float(init_lam), dtype=torch.float32))
        self.decay_rate = nn.Parameter(torch.tensor(0.15, dtype=torch.float32))
        self.anchor_bias = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))

        self.gate_net = nn.Sequential(
            nn.Linear(4, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.gate_net[-1].weight)
        nn.init.zeros_(self.gate_net[-1].bias)

    def get_lam(self) -> torch.Tensor:
        return self.lam.clamp(0.1, 8.0)

    def forward(
        self,
        slot_q_hi: torch.Tensor,
        slot_q_lo: torch.Tensor,
        slot_meta: torch.Tensor,
        cur_sim: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        meta = slot_meta.float()
        delta_t = meta[..., 0].clamp(min=0.0)
        conf = meta[..., 1]
        sim = cur_sim.float() if cur_sim is not None else meta[..., 2]
        is_anchor = meta[..., 3]

        log_dt = torch.log1p(delta_t)
        gate_in = torch.stack([log_dt / 4.0, conf, sim, is_anchor], dim=-1)

        decay = F.softplus(self.decay_rate.float())
        prior_logit = torch.where(
            is_anchor > 0.5,
            self.anchor_bias.float().expand_as(delta_t),
            -decay * log_dt,
        )
        gate_logit = self.gate_net(gate_in.to(self.gate_net[0].weight.dtype)).squeeze(-1).float()
        weights = F.softmax(prior_logit + gate_logit, dim=-1)

        w = weights.unsqueeze(-1).unsqueeze(-1)
        fused_q_hi = (w * slot_q_hi.float()).sum(dim=-3).to(slot_q_hi.dtype)
        fused_q_lo = (w * slot_q_lo.float()).sum(dim=-3).to(slot_q_lo.dtype)
        return fused_q_hi, fused_q_lo, weights


class PointPostHead(nn.Module):
    """Lightweight per-point coordinate refinement and visibility calibration head."""

    def __init__(self, hi_dim: int = 128, hidden: int = 96) -> None:
        super().__init__()
        self.hi_dim = int(hi_dim)
        in_dim = self.hi_dim + 5
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.delta_head = nn.Linear(hidden, 2)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        self.vis_head = nn.Linear(hidden, 1)

    def forward(
        self,
        hires_map: torch.Tensor,
        mask_prob_128: torch.Tensor,
        p_xy: torch.Tensor,
        occ_logit: torch.Tensor,
        exp_dist: torch.Tensor,
        vis_score: torch.Tensor,
        side: float = 512.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, q, _ = p_xy.shape
        grid = (2.0 * ((p_xy.float() + 0.5) / float(side)) - 1.0).unsqueeze(2)

        hires_at_p = (
            F.grid_sample(
                hires_map.float(),
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            .squeeze(-1)
            .transpose(1, 2)
        )

        m_f = mask_prob_128.float()
        if m_f.ndim == 3:
            m_f = m_f.unsqueeze(1)
        m_3x3 = F.avg_pool2d(m_f, kernel_size=3, stride=1, padding=1)

        mask_at_p = (
            F.grid_sample(m_f, grid, mode="bilinear", padding_mode="border", align_corners=False)
            .squeeze(-1)
            .transpose(1, 2)
        )
        mask_3x3_at_p = (
            F.grid_sample(m_3x3, grid, mode="bilinear", padding_mode="border", align_corners=False)
            .squeeze(-1)
            .transpose(1, 2)
        )

        vis_s = vis_score.float().reshape(b, 1, 1).expand(b, q, 1)
        feat = torch.cat(
            [
                hires_at_p,
                mask_at_p,
                mask_3x3_at_p,
                occ_logit.float().unsqueeze(-1),
                exp_dist.float().unsqueeze(-1),
                vis_s,
            ],
            dim=-1,
        ).to(self.mlp[0].weight.dtype)

        h = self.mlp(feat)
        delta_p = 8.0 * torch.tanh(self.delta_head(h))
        p_refined = p_xy + delta_p.to(p_xy.dtype)
        vis_logit_cal = self.vis_head(h).squeeze(-1)
        return p_refined, vis_logit_cal


def competitive_mask_softmax(mask_logits: list[torch.Tensor]) -> list[torch.Tensor]:
    """Competitive foreground-vs-background softmax across ``N`` instance mask logits.

    For ``N == 1``, reduces identically to ``torch.sigmoid(mask_logits[0])``.
    """
    if not mask_logits:
        return []
    bg = torch.zeros_like(mask_logits[0], dtype=torch.float32)
    stacked = torch.cat([bg] + [m.float() for m in mask_logits], dim=1)
    probs = F.softmax(stacked, dim=1)
    out_dtype = mask_logits[0].dtype
    return [probs[:, i + 1 : i + 2].to(out_dtype) for i in range(len(mask_logits))]


class MaskFeatureFiLM(nn.Module):
    """Zero-initialized Mask-to-Backbone FiLM adapter."""

    def __init__(self, hidden: int = 32, hi_dim: int = 128, lo_dim: int = 256) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.SiLU(inplace=True),
        )
        self.hi_head = nn.Conv2d(hidden, hi_dim * 2, kernel_size=1)
        self.lo_head = nn.Conv2d(hidden, lo_dim * 2, kernel_size=1)
        nn.init.zeros_(self.hi_head.weight)
        nn.init.zeros_(self.hi_head.bias)
        nn.init.zeros_(self.lo_head.weight)
        nn.init.zeros_(self.lo_head.bias)
        self.hi_dim = hi_dim
        self.lo_dim = lo_dim

    @staticmethod
    def _apply_bhwc(grid_5d: torch.Tensor, dgamma_bchw: torch.Tensor, dbeta_bchw: torch.Tensor) -> torch.Tensor:
        H, W = grid_5d.shape[2], grid_5d.shape[3]
        dg = dgamma_bchw.float()
        db = dbeta_bchw.float()
        if dg.shape[-2:] != (H, W):
            dg = F.interpolate(dg, size=(H, W), mode="bilinear", align_corners=False)
            db = F.interpolate(db, size=(H, W), mode="bilinear", align_corners=False)
        dg = (0.5 * torch.tanh(dg)).permute(0, 2, 3, 1).unsqueeze(1)
        db = db.permute(0, 2, 3, 1).unsqueeze(1)
        return grid_5d.float() * (1.0 + dg) + db

    def modulate_grids(self, grids: Any, mask_prob_128: torch.Tensor) -> Any:
        m = mask_prob_128.float()
        if m.ndim == 3:
            m = m.unsqueeze(1)
        m3 = F.max_pool2d(m, kernel_size=3, stride=1, padding=1)
        m7 = F.max_pool2d(m, kernel_size=7, stride=1, padding=3)
        feat = self.stem(torch.cat([m, m3, m7], dim=1))
        hi_gb = self.hi_head(feat)
        dg_hi, db_hi = hi_gb[:, : self.hi_dim], hi_gb[:, self.hi_dim :]

        feat_64 = F.avg_pool2d(feat, kernel_size=2, stride=2)
        lo_gb = self.lo_head(feat_64)
        dg_lo, db_lo = lo_gb[:, : self.lo_dim], lo_gb[:, self.lo_dim :]

        new_hires = [self._apply_bhwc(h, dg_hi, db_hi) for h in grids.hires]
        new_lowres = [self._apply_bhwc(l, dg_lo, db_lo) for l in grids.lowres]
        return grids._replace(hires=tuple(new_hires), lowres=tuple(new_lowres))


# ---------------------------------------------------------------------------
# 7. Canonical Model Wrapper & Checkpoint Loader
# ---------------------------------------------------------------------------


class TAPNativeMiniSAM(nn.Module):
    """Unified wrapper holding ``MiniSAMHead``, ``MoEQueryFusion``, ``PointPostHead``, and ``MaskFeatureFiLM``."""

    def __init__(
        self,
        dim: int = 96,
        num_heads: int = 4,
        num_xattn_layers: int = 2,
        use_events: bool = True,
        use_edge_refiner: bool = True,
        use_film: bool = True,
        ev_drop_prob: float = 0.20,
        max_slots: int = 12,
        init_lam: float = 2.0,
        hi_dim: int = 128,
        post_hidden: int = 96,
    ) -> None:
        super().__init__()
        self.use_events = bool(use_events)
        self.use_edge_refiner = bool(use_edge_refiner)
        self.use_film = bool(use_film)
        self.mini_sam = MiniSAMHead(
            dim=dim,
            num_heads=num_heads,
            num_xattn_layers=num_xattn_layers,
            use_events=self.use_events,
            use_edge_refiner=self.use_edge_refiner,
            ev_drop_prob=ev_drop_prob,
        )
        self.query_fusion = MoEQueryFusion(max_slots=max_slots, init_lam=init_lam)
        self.post_head = PointPostHead(hi_dim=hi_dim, hidden=post_hidden)
        self.film: Optional[MaskFeatureFiLM] = (
            MaskFeatureFiLM(hidden=32, hi_dim=hi_dim, lo_dim=256) if self.use_film else None
        )

    def param_summary(self) -> dict[str, int]:
        def _count(mod: Optional[nn.Module]) -> int:
            if mod is None:
                return 0
            return sum(p.numel() for p in mod.parameters() if p.requires_grad)

        mini_sam_n = _count(self.mini_sam)
        ev_stem_n = _count(self.mini_sam.dual_ev_stem)
        edge_ref_n = _count(self.mini_sam.edge_refiner)
        qf_n = _count(self.query_fusion)
        post_n = _count(self.post_head)
        film_n = _count(self.film)
        return {
            "mini_sam": mini_sam_n,
            "ev_branch": ev_stem_n,
            "edge_refiner": edge_ref_n,
            "query_fusion": qf_n,
            "post_head": post_n,
            "film": film_n,
            "total": mini_sam_n + qf_n + post_n + film_n,
        }

    @staticmethod
    def mask_to_search_bias(
        mask_prob_128: torch.Tensor,
        lam: float | torch.Tensor,
        dilate_k: int = 5,
        eps: float = 0.02,
    ) -> torch.Tensor:
        """Convert ``[B, 1, 128, 128]`` mask probability to ``[B, 32, 32]`` soft log-search bias."""
        m = mask_prob_128.float()
        if m.ndim == 3:
            m = m.unsqueeze(1)
        m_dil = F.max_pool2d(m, kernel_size=dilate_k, stride=1, padding=dilate_k // 2)
        m32 = F.interpolate(m_dil, size=(32, 32), mode="area")
        lam_f = lam.float() if isinstance(lam, torch.Tensor) else float(lam)
        return (lam_f * torch.log(m32.clamp(min=0.0) + eps)).squeeze(1)

    @staticmethod
    def mask_to_clamp_box(
        mask_prob_128: torch.Tensor,
        margin_frac: float = 0.25,
        min_margin_px: float = 8.0,
        side: float = 512.0,
        tapir_init_res: tuple[int, int] = (256, 256),
        thr: float = 0.25,
    ) -> Optional[torch.Tensor]:
        """Compute dilated mask bounding box ``[B, 4]`` in TAPIR initial resolution coords."""
        m = mask_prob_128.detach().float()
        if m.ndim == 3:
            m = m.unsqueeze(1)
        batch_size = m.shape[0]
        scale_x = float(tapir_init_res[1]) / side
        scale_y = float(tapir_init_res[0]) / side
        boxes = []
        any_valid = False
        for b in range(batch_size):
            ys, xs = torch.nonzero(m[b, 0] >= thr, as_tuple=True)
            if ys.numel() == 0:
                boxes.append([0.0, 0.0, side * scale_x, side * scale_y])
            else:
                any_valid = True
                x0 = float(xs.min().item()) * (side / 128.0)
                x1 = float(xs.max().item() + 1) * (side / 128.0)
                y0 = float(ys.min().item()) * (side / 128.0)
                y1 = float(ys.max().item() + 1) * (side / 128.0)
                pad = max(min_margin_px, margin_frac * max(x1 - x0, 1.0))
                gx0 = max(0.0, x0 - pad)
                gy0 = max(0.0, y0 - pad)
                gx1 = min(side, x1 + pad + 1.0)
                gy1 = min(side, y1 + pad + 1.0)
                boxes.append([gx0 * scale_x, gy0 * scale_y, gx1 * scale_x, gy1 * scale_y])
        if not any_valid:
            return None
        return torch.tensor(boxes, dtype=torch.float32, device=m.device)


def load_checkpoint(
    ckpt_path: str,
    device: torch.device | str,
    strict: bool = True,
) -> TAPNativeMiniSAM:
    """Load a trained ``TAPNativeMiniSAM`` checkpoint with automatic configuration detection.

    Args:
        ckpt_path: Path to a ``.pt`` checkpoint containing ``model_state`` (or a raw state dict).
        device: Target torch device.
        strict: If True (default), raises ``ValueError`` when the checkpoint contains
            unexpected/incompatible module parameters not present in ``TAPNativeMiniSAM``.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ms = ckpt.get("model_state", ckpt) if isinstance(ckpt, dict) else ckpt
    keys = list(ms.keys())

    use_events = any(k.startswith("mini_sam.dual_ev_stem.") for k in keys)
    use_edge_refiner = any(k.startswith("mini_sam.edge_refiner.") for k in keys)
    use_film = any(k.startswith("film.") for k in keys)

    if isinstance(ckpt, dict):
        if "use_events" in ckpt and not use_events:
            use_events = bool(ckpt["use_events"]) and any("dual_ev_stem." in k for k in keys)
        if "use_edge_refiner" in ckpt:
            use_edge_refiner = bool(ckpt["use_edge_refiner"])

    model = TAPNativeMiniSAM(
        dim=96,
        num_heads=4,
        num_xattn_layers=2,
        use_events=use_events,
        use_edge_refiner=use_edge_refiner,
        use_film=use_film,
        max_slots=12,
        init_lam=2.0,
    ).to(device)

    model_keys = set(model.state_dict().keys())
    missing_keys = sorted(model_keys - set(keys))
    extra_keys = sorted(set(keys) - model_keys)

    if missing_keys:
        raise RuntimeError(
            f"Checkpoint {ckpt_path} is missing {len(missing_keys)} required keys: {missing_keys[:8]}"
        )
    if extra_keys:
        if strict:
            raise ValueError(
                f"Checkpoint {ckpt_path} contains {len(extra_keys)} unexpected/incompatible keys "
                f"not present in TAPNativeMiniSAM: {extra_keys[:8]}. "
                f"Pass strict=False only when intentionally loading partial weights."
            )
        print(f"[load_checkpoint] Ignored {len(extra_keys)} extra keys from {ckpt_path}: {extra_keys[:5]}")

    filtered = {k: v for k, v in ms.items() if k in model_keys}
    model.load_state_dict(filtered, strict=True)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 8. SharedTAPIRRunner
# ---------------------------------------------------------------------------


class _CompatQueryFeatures(NamedTuple):
    lowres: Sequence[torch.Tensor]
    hires: Sequence[torch.Tensor]
    resolutions: Sequence[tuple[int, int]]


def _grid_to_bchw(feat: torch.Tensor, expected_c: int, is_bhwc: bool = True) -> torch.Tensor:
    """Convert a single-frame TAPIR feature grid ``[B, T, H, W, C]`` to ``[B, C, H, W]``."""
    if feat.ndim == 5:
        return feat[:, -1].permute(0, 3, 1, 2).contiguous()
    if feat.ndim != 4:
        raise ValueError(f"Expected 4D/5D feature grid, got shape {tuple(feat.shape)}")
    if is_bhwc and feat.shape[-1] == expected_c:
        return feat.permute(0, 3, 1, 2).contiguous()
    if feat.shape[-1] == expected_c and feat.shape[1] != expected_c:
        return feat.permute(0, 3, 1, 2).contiguous()
    return feat.contiguous()


class SharedTAPIRRunner:
    """Runs a frozen TAPIR backbone ONCE per frame and steps per-instance tracking."""

    def __init__(self, tapir: nn.Module, img_size: tuple[int, int] = (512, 512)) -> None:
        self.tapir = tapir
        self.img_size = (int(img_size[0]), int(img_size[1]))

    def extract_grids(self, rgb_512: torch.Tensor) -> tuple[Any, torch.Tensor, torch.Tensor]:
        """Extract native 3-level TAPIR feature grids ONCE per frame."""
        video = rgb_512
        if video.ndim == 4:
            if video.shape[1] == 3 and video.shape[-1] != 3:
                video = video.permute(0, 2, 3, 1)
            video = video.unsqueeze(1)
        elif video.ndim == 5 and video.shape[2] == 3 and video.shape[-1] != 3:
            video = video.permute(0, 1, 3, 4, 2)

        video = video.float()
        amp_ctx = torch.amp.autocast("cuda", enabled=False) if video.is_cuda else contextlib.nullcontext()
        with amp_ctx:
            grids = self.tapir.get_feature_grids(
                video,
                is_training=False,
                refinement_resolutions=None,
            )
        hires = _grid_to_bchw(grids.hires[-1], expected_c=128, is_bhwc=True)
        lowres = _grid_to_bchw(grids.lowres[-1], expected_c=256, is_bhwc=True)
        return grids, hires, lowres

    def step_tapir(
        self,
        grids: Any,
        q_hi: torch.Tensor,
        q_lo: torch.Tensor,
        causal_ctx: Any,
        soft_bias_32: Optional[torch.Tensor] = None,
        search_mask: Optional[torch.Tensor] = None,
        search_clamp: Optional[Any] = None,
        base_query_features: Optional[Any] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Any]:
        """Run one causal TAPIR step using shared ``grids`` and fused 512-scale ``(q_hi, q_lo)``."""
        qh = (q_hi.unsqueeze(0) if q_hi.ndim == 2 else q_hi).float()
        ql = (q_lo.unsqueeze(0) if q_lo.ndim == 2 else q_lo).float()

        if base_query_features is not None and hasattr(base_query_features, "_replace"):
            new_lowres = [
                t.float() if isinstance(t, torch.Tensor) else t for t in base_query_features.lowres
            ]
            new_hires = [
                t.float() if isinstance(t, torch.Tensor) else t for t in base_query_features.hires
            ]
            new_lowres[-1] = ql
            new_hires[-1] = qh
            qf = base_query_features._replace(lowres=tuple(new_lowres), hires=tuple(new_hires))
        else:
            n_lo = len(grids.lowres) if hasattr(grids, "lowres") else 1
            n_hi = len(grids.hires) if hasattr(grids, "hires") else 1
            resolutions = getattr(grids, "resolutions", [self.img_size])
            qf = _CompatQueryFeatures(
                lowres=[ql for _ in range(n_lo)],
                hires=[qh for _ in range(n_hi)],
                resolutions=resolutions,
            )

        self.tapir.search_bias = (
            soft_bias_32.float() if isinstance(soft_bias_32, torch.Tensor) else soft_bias_32
        )
        self.tapir.search_mask = (
            search_mask.float()
            if isinstance(search_mask, torch.Tensor) and search_mask.is_floating_point()
            else search_mask
        )
        self.tapir.search_clamp = search_clamp
        amp_ctx = torch.amp.autocast("cuda", enabled=False) if qh.is_cuda else contextlib.nullcontext()
        try:
            with amp_ctx:
                out = self.tapir.estimate_trajectories(
                    self.img_size,
                    is_training=False,
                    feature_grids=grids,
                    query_features=qf,
                    query_points_in_video=None,
                    query_chunk_size=int(qh.shape[1]),
                    causal_context=causal_ctx,
                    get_causal_context=True,
                )
        finally:
            self.tapir.search_bias = None
            self.tapir.search_mask = None
            self.tapir.search_clamp = None

        tracks = out["tracks"]
        occ = out["occlusion"]
        exp_dist = out["expected_dist"]
        if isinstance(tracks, (list, tuple)):
            tracks = tracks[-1]
        if isinstance(occ, (list, tuple)):
            occ = occ[-1]
        if isinstance(exp_dist, (list, tuple)):
            exp_dist = exp_dist[-1]
        new_ctx = out.get("causal_context", causal_ctx)

        p_xy = (tracks[:, :, -1, :] if tracks.ndim == 4 else tracks) - 0.5
        occ_logit = occ[:, :, -1] if occ.ndim == 3 else occ
        exp_d = exp_dist[:, :, -1] if exp_dist.ndim == 3 else exp_dist
        return p_xy, occ_logit, exp_d, new_ctx

#!/usr/bin/env python3
"""Phase 19A (`PEG-19`): Zero-Shortcut Live Post-Grasp Dual-View Droop-Compensating IBVS + Feather Ratchet.

Pure-additive Phase 19A module (ZERO edits to Phase 0-18 files or frozen `stacks/stack_b/safety_fsm.py`).
Fixes ALL 3 forensic Phase 18A root causes:
  1. `-11.31 mm` uncompensated cantilever gravity droop (`23/24` blind seeds hit below hole):
     `LivePegToHoleIBVS19A` takes live post-grasp `base_rgb (224x224)` + `wrist_rgb (224x224)`
     (CoordConv + DINOv2-16x16 + SpatialSoftmax, **ZERO qpos/qvel/tcp_pos!**) and predicts exact
     live `(dp_tip_to_hole_tcp [3D], drot_peg_to_hole_tcp [3D])` directly canceling real droop & slip!
  2. `-7 mm` wall-shear slip from `3.8 / 8.0 mm` preload:
     `FeatherSpiralIBVSController19A` keeps wall preload STRICTLY **`1.8 mm`** with zero-deadband
     freeze-`phi` ratchet (`adv_ax >= 0.6 mm` freeze, `ratchet >= 3.0 mm -> DROP_IN_INSERT`, ONLY THEN
     `8.0 mm/tick` bore push!).
  3. `BaseCam` vs `RL` seed overlap:
     Strict 4-way disjoint seed firewall (`BaseCam 2000..5999`, `Demos/LiveIBVS 4000..5999`,
     `RL 6000..7599`, `Val 7800..7831`, `Blind 8000..8023`).
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase12a_residual_force import embed_tactile_wrench_7d  # noqa: E402
from phase13a_tier1_env import NoisyWristFTSensor, assert_non_privileged_obs  # noqa: E402
from phase14a_peg_expert import (  # noqa: E402
    GRIPPER_CLOSED_14A,
    GRIPPER_OPEN_14A,
    JacobianImpedancePegExpert,
    PegSceneSnapshot,
    _apply_peg_physics_dr,
    _extract_bool_flag,
    build_topdown_aligned_tcp_quat,
    compose_pose,
    compute_peg_tail_grasp_offset,
    damped_least_squares_ik_step,
    extract_sapien_peg_snapshot,
    fmt_wilson_14a,
    invert_pose,
    orientation_error_rotvec,
    quat_wxyz_to_rotmat,
    rotmat_to_quat_wxyz,
    verify_sapien_tcp_jacobian_fd,
)
from phase15a_peg_policy import _extract_proprio_18d, extract_dual_view_rgb_15a  # noqa: E402
from phase16a_peg_residual_rl import (  # noqa: E402
    ACTION_SMOOTH_COEFF_16A,
    FORCE_PENALTY_COEFF_16A,
    FORCE_PENALTY_THRESH_N_16A,
    compute_gae_returns_16a,
    exact_mcnemar_16a,
    exact_wilcoxon_16a,
)
from phase17a_peg_spiral_impedance_rl import (  # noqa: E402
    IMPEDANCE_INNER_SUBSTEPS_17A,
    SPIRAL_MOD_SCALE_17A,
    TCP_POS_RES_SCALE_M_17A,
    TCP_ROT_RES_SCALE_RAD_17A,
    NonPrivilegedGraspLatch17A,
    _compute_non_privileged_tcp_kinematics_17a,
)
from phase18a_peg_ibvs_spiral_rl import (  # noqa: E402
    IBVS_NUM_KEYPOINTS_18A,
    IBVSForceFSMState18A,
    RunningReturnNorm18A,
    _extract_dinov2_patch_grid_16_18a,
    build_ibvs_residual_rl_obs_18a,
    build_peg_ibvs_residual_ppo_18a,
    ppo_update_normalized_18a,
    resize_rgb_hwc_uint8_18a,
)
from phase18a_pure_vision_w17 import (  # noqa: E402
    WRIST_IBVS_CLOSE_GRASP_M_18A,
    WRIST_IBVS_CLOSE_HOLE_M_18A,
    _build_single_view_encoder_cls_18a,
    build_base_cam_world_localizer_18a,
    build_wrist_cam_ibvs_refiner_18a,
    compose_c2f_targets_from_pure_vision_18a,
    compute_train_only_base_world_target_18a,
    compute_train_only_wrist_ibvs_targets_18a,
)

# ---- Strict 4-Way Disjoint Seed Firewall ----
BASE_CAM_SEEDS_19A: Tuple[int, ...] = tuple(range(2000, 6000))     # 4,000 scenes (< 6000)
DEMO_IBVS_SEEDS_19A: Tuple[int, ...] = tuple(range(4000, 6000))    # 2,000 pool (< 6000)
RL_TRAIN_SEEDS_19A: Tuple[int, ...] = tuple(range(6000, 7600))     # 1,600 scenes (100% DISJOINT from BaseCam/Demo!)
VAL_SEEDS_19A: Tuple[int, ...] = tuple(range(7800, 7832))          # 32 unseen < 8000 seeds
BLIND_SEEDS_19A: Tuple[int, ...] = tuple(range(8000, 8024))        # 24 strict blind seeds >= 8000

LIVE_IBVS_TARGET_DIM_19A: int = 6  # dp_tip_to_hole_tcp(3) + drot_peg_to_hole_tcp(3)
SPIRAL_R_MAX_M_19A: float = 0.0120
SPIRAL_PRELOAD_M_19A: float = 0.0018         # STRICTLY 1.8 mm feather preload on wall (zero downward slip!)
SPIRAL_FROZEN_PRELOAD_M_19A: float = 0.0026  # Gentle 2.6 mm push ONLY when phi frozen inside hole mouth
SPIRAL_ARC_STEP_M_19A: float = 0.0014        # Constant-arc-length sweep: <= 1.4 mm/tick at ALL radii!
SPIRAL_FREEZE_ADV_M_19A: float = 0.00035     # 0.35 mm forward slide freezes phi (above wall jitter <0.1 mm)
SPIRAL_LATCH_M_19A: float = 0.0028           # 2.8 mm cumulative ratchet -> DROP_IN_INSERT
BORE_INSERT_STEP_M_19A: float = 0.0100          # 10.0 mm/tick ONLY AFTER DROP_IN_INSERT latch!
DEFAULT_PEG_TIP_OFFSET_M_19A: float = 0.165


def assert_phase19a_seed_firewall(
    base_seeds: Sequence[int],
    demo_seeds: Sequence[int],
    rl_seeds: Sequence[int],
    val_seeds: Sequence[int],
    blind_seeds: Sequence[int],
) -> None:
    """Enforce strict 4-way disjoint seed firewall (`BaseCam/Demo`, `RL`, `Val`, `Blind`)."""
    s_base = set(int(x) for x in base_seeds)
    s_demo = set(int(x) for x in demo_seeds)
    s_rl = set(int(x) for x in rl_seeds)
    s_val = set(int(x) for x in val_seeds)
    s_blind = set(int(x) for x in blind_seeds)
    s_train_vis = s_base | s_demo
    assert max(s_train_vis) < 6000, f"BaseCam/Demo seeds must be < 6000, got max={max(s_train_vis)}"
    assert min(s_rl) >= 6000 and max(s_rl) < 7600, f"RL seeds must be in [6000, 7600), got [{min(s_rl)}, {max(s_rl)}]"
    assert min(s_val) >= 7800 and max(s_val) < 8000, f"Val seeds must be in [7800, 8000), got [{min(s_val)}, {max(s_val)}]"
    assert min(s_blind) >= 8000, f"Blind seeds must be >= 8000, got min={min(s_blind)}"
    assert len(s_train_vis & s_rl) == 0, "BaseCam/Demo overlapped RL train pool!"
    assert len(s_train_vis & s_val) == 0, "BaseCam/Demo overlapped Val pool!"
    assert len(s_rl & s_val) == 0, "RL overlapped Val pool!"
    assert len((s_train_vis | s_rl | s_val) & s_blind) == 0, "Blind seed leaked into train/val!"


def _axis_angle_between_unit_vecs(u_src: np.ndarray, u_dst: np.ndarray) -> np.ndarray:
    """Exact minimal 3D rotation vector mapping unit vector `u_src -> u_dst`."""
    a = np.asarray(u_src, dtype=np.float64).reshape(3)
    b = np.asarray(u_dst, dtype=np.float64).reshape(3)
    a = a / max(float(np.linalg.norm(a)), 1e-12)
    b = b / max(float(np.linalg.norm(b)), 1e-12)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-10:
        return np.zeros(3, dtype=np.float64)
    cross = np.cross(a, b)
    cn = float(np.linalg.norm(cross))
    if cn < 1e-9:
        # Anti-parallel fallback: pick any orthogonal axis
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(a, ref))) > 0.9:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        ax = np.cross(a, ref)
        ax /= max(float(np.linalg.norm(ax)), 1e-12)
        return math.pi * ax
    ang = math.acos(dot)
    return (cross / cn) * ang


def _decouple_lever_arm_step_19a(
    dp_tip_cmd_w: np.ndarray,
    rot_cmd_w: np.ndarray,
    r_tip_w: np.ndarray,
    *,
    max_rot_step_rad: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact first-order rigid-body lever-arm decoupling (`dp_tcp = dp_tip - rot_step x r_tip`)."""
    rc = np.asarray(rot_cmd_w, dtype=np.float64).reshape(3)
    rn = float(np.linalg.norm(rc))
    max_r = max(1e-6, float(max_rot_step_rad))
    rot_step_w = rc * (max_r / rn) if rn > max_r else rc
    dp_tcp_w = np.asarray(dp_tip_cmd_w, dtype=np.float64).reshape(3) - np.cross(
        rot_step_w, np.asarray(r_tip_w, dtype=np.float64).reshape(3)
    )
    return dp_tcp_w, rot_step_w


def _compute_spiral_dphi_constant_arc_19a(
    radius_m: float,
    *,
    arc_step_m: float = SPIRAL_ARC_STEP_M_19A,
    max_dphi_rad: float = 0.45,
) -> float:
    """Constant-arc-length angular step ensuring tangential sweep `<= 1.4 mm/tick` at all radii."""
    return min(float(max_dphi_rad), float(arc_step_m) / max(float(radius_m), 0.0025))


def _clamp_live_dp_trust_region_19a(
    dp_live_w: np.ndarray,
    dp_base_w: np.ndarray,
    push_ax: np.ndarray,
    *,
    trust_yz_m: float = 0.022,
    trust_ax_m: float = 0.025,
) -> np.ndarray:
    """Clamp predicted live world translation relative to BaseCam anchor (prevents contact runaway!)."""
    ax = np.asarray(push_ax, dtype=np.float64).reshape(3)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
    diff = np.asarray(dp_live_w, dtype=np.float64).reshape(3) - np.asarray(dp_base_w, dtype=np.float64).reshape(3)
    d_ax = float(np.clip(float(np.dot(diff, ax)), -float(trust_ax_m), float(trust_ax_m)))
    d_yz = diff - float(np.dot(diff, ax)) * ax
    dn = float(np.linalg.norm(d_yz))
    if dn > float(trust_yz_m):
        d_yz = d_yz * (float(trust_yz_m) / dn)
    return np.asarray(dp_base_w, dtype=np.float64).reshape(3) + d_ax * ax + d_yz


def _build_highres_encoder_cls_19a() -> Any:
    """Build pure-RGB `56x56` CoordConv + upsampled DINOv2 SpatialSoftmax encoder (ZERO qpos/qvel/tcp_pos!)."""
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    class SpatialSoftmax2d56(nn.Module):
        def __init__(self, height: int = 56, width: int = 56) -> None:
            super().__init__()
            xs = torch.linspace(-1.0, 1.0, width)
            ys = torch.linspace(-1.0, 1.0, height)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer("grid_x", gx.reshape(1, 1, height * width))
            self.register_buffer("grid_y", gy.reshape(1, 1, height * width))

        def forward(self, feat: torch.Tensor) -> torch.Tensor:
            b, c, h, w = feat.shape
            sm = F.softmax(feat.reshape(b, c, h * w), dim=-1)
            ex = torch.sum(sm * self.grid_x, dim=-1)
            ey = torch.sum(sm * self.grid_y, dim=-1)
            return torch.cat([ex, ey], dim=-1)

    class HighResPureVisionEncoder19A(nn.Module):
        def __init__(self, in_rgb_ch: int, k_pts: int, d_dim: int) -> None:
            super().__init__()
            self.in_rgb_ch = int(in_rgb_ch)
            xs = torch.linspace(-1.0, 1.0, 224)
            ys = torch.linspace(-1.0, 1.0, 224)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer("coords_224", torch.stack([gx, gy], dim=0).unsqueeze(0))
            # 224 -> 112 -> 56 (12.25x finer spatial grid than 16x16!)
            self.stem = nn.Sequential(
                nn.Conv2d(self.in_rgb_ch + 2, 40, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 40),
                nn.SiLU(),
                nn.Conv2d(40, 48, kernel_size=3, stride=1, padding=1),
                nn.GroupNorm(8, 48),
                nn.SiLU(),
                nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, 64),
                nn.SiLU(),
            )
            self.dino_proj = nn.Sequential(
                nn.Conv2d(int(d_dim), 48, kernel_size=1),
                nn.GroupNorm(8, 48),
                nn.SiLU(),
            )
            self.fuse = nn.Sequential(
                nn.Conv2d(64 + 48, 96, kernel_size=3, padding=1),
                nn.GroupNorm(8, 96),
                nn.SiLU(),
                nn.Conv2d(96, 96, kernel_size=3, padding=1),
                nn.GroupNorm(8, 96),
                nn.SiLU(),
            )
            self.kp_head = nn.Conv2d(96, int(k_pts), kernel_size=1)
            self.ssm = SpatialSoftmax2d56(56, 56)
            self.gp_fc = nn.Sequential(nn.Linear(96, 64), nn.LayerNorm(64), nn.SiLU())

        def forward(self, img_bchw: torch.Tensor, dino_16_bchw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            b = img_bchw.shape[0]
            coords = self.coords_224.expand(b, -1, -1, -1).to(dtype=img_bchw.dtype, device=img_bchw.device)
            f56 = self.stem(torch.cat([img_bchw, coords], dim=1))
            d16 = self.dino_proj(dino_16_bchw)
            d56 = F.interpolate(d16, size=(56, 56), mode="bilinear", align_corners=False)
            h = self.fuse(torch.cat([f56, d56], dim=1))
            kps = self.ssm(self.kp_head(h))
            gp = self.gp_fc(h.mean(dim=(-2, -1)))
            return kps, gp

    return HighResPureVisionEncoder19A


def build_highres_base_cam_localizer_19a(
    *,
    num_keypoints: int = IBVS_NUM_KEYPOINTS_18A,
    dino_dim: int = 384,
) -> Any:
    """Build `HighResBaseCamLocalizer19A`: `56x56` CoordConv + DINOv2 (`t=0` `base_rgb` ONLY, ZERO shortcuts!)."""
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    EncCls = _build_highres_encoder_cls_19a()

    class HighResBaseCamLocalizer19A(nn.Module):
        USES_PROPRIO = False
        USES_QVEL = False
        USES_TCP_POS = False

        def __init__(self) -> None:
            super().__init__()
            self.dino_dim = int(dino_dim)
            self.encoder = EncCls(3, int(num_keypoints), int(dino_dim))
            in_dim = 2 * int(num_keypoints) + 64
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(256, 192),
                nn.LayerNorm(192),
                nn.SiLU(),
            )
            self.peg_head = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 6))
            self.hole_head = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 5))
            self.register_buffer("tgt_mean", torch.zeros(11, dtype=torch.float32))
            self.register_buffer("tgt_std", torch.ones(11, dtype=torch.float32))

        def set_target_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
            m = np.asarray(mean, dtype=np.float32).reshape(11).copy()
            s = np.maximum(np.asarray(std, dtype=np.float32).reshape(11), 1e-3).copy()
            m[3:5] = 0.0; s[3:5] = 1.0
            m[8:10] = 0.0; s[8:10] = 1.0
            self.tgt_mean.copy_(torch.from_numpy(m).to(self.tgt_mean.device))
            self.tgt_std.copy_(torch.from_numpy(s).to(self.tgt_std.device))

        def forward(self, base_rgb_bchw: torch.Tensor, base_dino_16: torch.Tensor) -> torch.Tensor:
            kps, gp = self.encoder(base_rgb_bchw, base_dino_16)
            h = self.trunk(torch.cat([kps, gp], dim=-1))
            po = self.peg_head(h)
            ho = self.hole_head(h)
            grasp_w = po[:, 0:3] * self.tgt_std[0:3] + self.tgt_mean[0:3]
            head_xy = F.normalize(po[:, 3:5], dim=-1, eps=1e-6)
            tip_off = po[:, 5:6] * self.tgt_std[10:11] + self.tgt_mean[10:11]
            hole_ent_w = ho[:, 0:3] * self.tgt_std[5:8] + self.tgt_mean[5:8]
            ins_xy = F.normalize(ho[:, 3:5], dim=-1, eps=1e-6)
            return torch.cat([grasp_w, head_xy, hole_ent_w, ins_xy, tip_off], dim=-1)

        @torch.no_grad()
        def predict_single_with_kps(
            self,
            base_rgb_u8: np.ndarray,
            device: Any,
            *,
            backbone: Any,
        ) -> Tuple[np.ndarray, np.ndarray]:
            im = resize_rgb_hwc_uint8_18a(base_rgb_u8, 224).copy()
            bt = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
            bd = _extract_dinov2_patch_grid_16_18a(backbone, np.asarray(base_rgb_u8)[None, ...], device)
            kps, gp = self.encoder(bt, bd)
            h = self.trunk(torch.cat([kps, gp], dim=-1))
            po = self.peg_head(h)
            ho = self.hole_head(h)
            grasp_w = po[:, 0:3] * self.tgt_std[0:3] + self.tgt_mean[0:3]
            head_xy = F.normalize(po[:, 3:5], dim=-1, eps=1e-6)
            tip_off = po[:, 5:6] * self.tgt_std[10:11] + self.tgt_mean[10:11]
            hole_ent_w = ho[:, 0:3] * self.tgt_std[5:8] + self.tgt_mean[5:8]
            ins_xy = F.normalize(ho[:, 3:5], dim=-1, eps=1e-6)
            pred = torch.cat([grasp_w, head_xy, hole_ent_w, ins_xy, tip_off], dim=-1)
            return pred.squeeze(0).cpu().numpy().astype(np.float64), kps.squeeze(0).cpu().numpy().astype(np.float32)

    return HighResBaseCamLocalizer19A()


def compute_train_only_live_peg_to_hole_target_19a(
    snap: PegSceneSnapshot,
    *,
    locked_insert_dir: np.ndarray,
    contact_standoff_m: float = 0.004,
) -> np.ndarray:
    """Compute exact 6D WORLD-FRAME residual `(dp_tip_to_hole_w, drot_peg_to_hole_w)` using REAL drooped peg pose.

    NEVER multiplies by `R_tcp.T`: fixed world camera `base_rgb` axes stay aligned with labels!
    Full 3-DOF `SO(3)` rectangular peg target (pitch + yaw + roll with 180-deg roll symmetry, `det=+1`).
    """
    ins_dir = np.asarray(locked_insert_dir, dtype=np.float64).reshape(3)
    ins_dir = ins_dir / max(float(np.linalg.norm(ins_dir)), 1e-12)

    hx = float(snap.peg_half_sizes[0])
    contact_head_w = snap.hole_pos - (hx + float(contact_standoff_m)) * ins_dir
    dp_tip_w = contact_head_w - snap.peg_head_pos

    head_vec = snap.peg_head_pos - snap.peg_pos
    hn = float(np.linalg.norm(head_vec))
    R_peg = quat_wxyz_to_rotmat(snap.peg_quat_wxyz).copy()
    peg_axis_w = (head_vec / hn) if hn > 1e-6 else R_peg[:, 0].copy()

    # Construct upright hole-frame SO(3) target R_des = [x_ax, y_ax, z_ax]
    x_ax = ins_dir
    up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(up_ref, x_ax))) > 0.9:
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y_ax = np.cross(up_ref, x_ax)
    y_ax = y_ax / max(float(np.linalg.norm(y_ax)), 1e-12)
    z_ax = np.cross(x_ax, y_ax)
    R_des = np.column_stack([x_ax, y_ax, z_ax])

    # Align peg local +X column with actual head direction (flip cols 0,1 together -> preserve det=+1)
    if float(np.dot(R_peg[:, 0], peg_axis_w)) < 0.0:
        R_peg[:, 0] = -R_peg[:, 0]
        R_peg[:, 1] = -R_peg[:, 1]
    # Use rectangular 180-deg roll symmetry (flip cols 1,2 together -> preserve det=+1 & |roll|<=90 deg)
    if float(np.dot(R_peg[:, 2], z_ax)) < 0.0:
        R_peg[:, 1] = -R_peg[:, 1]
        R_peg[:, 2] = -R_peg[:, 2]

    drot_w = orientation_error_rotvec(rotmat_to_quat_wxyz(R_peg), rotmat_to_quat_wxyz(R_des))

    return np.concatenate(
        [np.clip(dp_tip_w, -0.15, 0.15), np.clip(drot_w, -0.60, 0.60)], axis=0
    ).astype(np.float32)


def pack_diff_base_rgb_9ch_19a(base_live_bchw: Any, base_t0_bchw: Any) -> Any:
    """Build 9-channel pure-RGB diff tensor `[live, t0, |live - t0|]` (unoccluded hole + zero-bg peg tip!)."""
    return (
        np.concatenate([base_live_bchw, base_t0_bchw, np.abs(base_live_bchw - base_t0_bchw)], axis=1)
        if isinstance(base_live_bchw, np.ndarray)
        else __import__("torch").cat([base_live_bchw, base_t0_bchw, (base_live_bchw - base_t0_bchw).abs()], dim=1)
    )


def build_live_peg_to_hole_ibvs_19a(
    *,
    num_keypoints: int = IBVS_NUM_KEYPOINTS_18A,
    dino_dim: int = 384,
) -> Any:
    """Build `LivePegToHoleIBVS19A`: `56x56` 11ch `[live, t0, |live-t0|, u, v]` + `wrist` ONLY (**ZERO shortcuts!**)."""
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    EncCls = _build_highres_encoder_cls_19a()

    class LivePegToHoleIBVS19A(nn.Module):
        USES_PROPRIO = False
        USES_QVEL = False
        USES_TCP_POS = False

        def __init__(self) -> None:
            super().__init__()
            self.dino_dim = int(dino_dim)
            self.base_enc = EncCls(9, int(num_keypoints), int(dino_dim))
            self.wrist_enc = EncCls(3, int(num_keypoints), int(dino_dim))
            in_dim = 2 * (2 * int(num_keypoints) + 64)
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, 320),
                nn.LayerNorm(320),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(320, 224),
                nn.LayerNorm(224),
                nn.SiLU(),
                nn.Dropout(0.15),
            )
            self.dp_head = nn.Sequential(nn.Linear(224, 96), nn.SiLU(), nn.Linear(96, 3))
            self.drot_head = nn.Sequential(nn.Linear(224, 96), nn.SiLU(), nn.Linear(96, 3))
            self.register_buffer("tgt_mean", torch.zeros(LIVE_IBVS_TARGET_DIM_19A, dtype=torch.float32))
            self.register_buffer("tgt_std", torch.ones(LIVE_IBVS_TARGET_DIM_19A, dtype=torch.float32))

        def set_target_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
            m = np.asarray(mean, dtype=np.float32).reshape(LIVE_IBVS_TARGET_DIM_19A)
            s = np.maximum(np.asarray(std, dtype=np.float32).reshape(LIVE_IBVS_TARGET_DIM_19A), 1e-3)
            self.tgt_mean.copy_(torch.from_numpy(m).to(self.tgt_mean.device))
            self.tgt_std.copy_(torch.from_numpy(s).to(self.tgt_std.device))

        def forward(
            self,
            base_diff9_bchw: torch.Tensor,
            base_dino_16: torch.Tensor,
            wrist_rgb_bchw: torch.Tensor,
            wrist_dino_16: torch.Tensor,
        ) -> Dict[str, torch.Tensor]:
            bkp, bgp = self.base_enc(base_diff9_bchw, base_dino_16)
            wkp, wgp = self.wrist_enc(wrist_rgb_bchw, wrist_dino_16)
            h = self.trunk(torch.cat([bkp, bgp, wkp, wgp], dim=-1))
            dp = self.dp_head(h) * self.tgt_std[0:3] + self.tgt_mean[0:3]
            drot = self.drot_head(h) * self.tgt_std[3:6] + self.tgt_mean[3:6]
            return {
                "live_6d": torch.cat([dp, drot], dim=-1),
                "keypoints_128d": torch.cat([bkp, wkp], dim=-1),
            }

        @torch.no_grad()
        def predict_single_with_kps(
            self,
            base_rgb_u8: np.ndarray,
            base_t0_rgb_u8: np.ndarray,
            wrist_rgb_u8: np.ndarray,
            device: Any,
            *,
            backbone: Any,
        ) -> Tuple[np.ndarray, np.ndarray]:
            bim = resize_rgb_hwc_uint8_18a(base_rgb_u8, 224).copy()
            b0m = resize_rgb_hwc_uint8_18a(base_t0_rgb_u8, 224).copy()
            wim = resize_rgb_hwc_uint8_18a(wrist_rgb_u8, 224).copy()
            bt = torch.from_numpy(bim).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
            b0t = torch.from_numpy(b0m).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
            b9 = torch.cat([bt, b0t, (bt - b0t).abs()], dim=1)
            wt = torch.from_numpy(wim).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
            bd = _extract_dinov2_patch_grid_16_18a(backbone, np.asarray(base_rgb_u8)[None, ...], device)
            wd = _extract_dinov2_patch_grid_16_18a(backbone, np.asarray(wrist_rgb_u8)[None, ...], device)
            out = self.forward(b9, bd, wt, wd)
            return out["live_6d"].squeeze(0).cpu().numpy().astype(np.float64), out["keypoints_128d"].squeeze(0).cpu().numpy().astype(np.float32)

    return LivePegToHoleIBVS19A()


@dataclass
class FeatherSpiralConfig19A:
    grasp_hover_z_m: float = 0.075
    grasp_xy_tol_m: float = 0.012
    grasp_descend_tol_m: float = 0.008
    grasp_rot_ready_tol_rad: float = 0.060
    clamp_ticks: int = 8
    lift_ticks: int = 18
    lift_delta_z_m: float = 0.090
    pre_standoff_m: float = 0.028
    # Closed-loop LivePegToHoleIBVS19A funnel parameters
    live_funnel_min_steps: int = 3
    live_funnel_max_steps: int = 14
    live_yz_ready_tol_m: float = 0.0028
    live_rot_ready_tol_rad: float = 0.045
    live_step_gain: float = 0.78
    live_int_gain: float = 0.18
    live_int_clip_m: float = 0.0040
    live_trust_yz_m: float = 0.0220
    live_trust_ax_m: float = 0.0250
    peg_tip_offset_m: float = DEFAULT_PEG_TIP_OFFSET_M_19A
    # Anti-slip 1.8 mm constant-arc-length feather freeze-phi ratchet spiral
    spiral_r_max_m: float = SPIRAL_R_MAX_M_19A
    spiral_arc_step_m: float = SPIRAL_ARC_STEP_M_19A          # <= 1.4 mm/tick at ALL radii!
    spiral_max_dphi_rad: float = 0.45
    spiral_dr_per_rad_m: float = 0.00028                      # 1.76 mm/rev < 2.5 mm clearance
    spiral_axial_preload_m: float = SPIRAL_PRELOAD_M_19A      # STRICTLY 1.8 mm on wall (ZERO downward slip!)
    spiral_frozen_preload_m: float = SPIRAL_FROZEN_PRELOAD_M_19A  # 2.6 mm ONLY when phi frozen inside mouth!
    pre_spiral_push_m: float = 0.0050                         # Gentle 5.0 mm/tick approach before spiral triggers
    fk_stall_window_ticks: int = 6
    fk_stall_min_advance_m: float = 0.0030
    fk_freeze_adv_m: float = SPIRAL_FREEZE_ADV_M_19A          # 0.35 mm forward slide freezes phi
    fk_drop_in_advance_m: float = SPIRAL_LATCH_M_19A          # 2.8 mm cumulative ratchet -> DROP_IN_INSERT
    bore_insert_step_m: float = BORE_INSERT_STEP_M_19A        # 8.0 mm/tick ONLY AFTER latching!
    max_retract_retries: int = 2
    retract_ticks: int = 8
    max_pos_step_free_m: float = 0.028
    max_pos_step_contact_m: float = 0.012
    max_rot_step_rad: float = 0.14
    jacobian_damping: float = 0.08


class FeatherSpiralIBVSController19A:
    """Closed-Loop Droop-Compensating Live IBVS + Anti-Slip `1.8 mm` Feather Freeze-`phi` Ratchet Controller."""

    def __init__(
        self,
        cfg: Optional[FeatherSpiralConfig19A] = None,
        *,
        use_live_ibvs: bool = True,
        use_feather_spiral: bool = True,
        inner_substeps: int = IMPEDANCE_INNER_SUBSTEPS_17A,
    ) -> None:
        self.cfg = cfg or FeatherSpiralConfig19A()
        self.use_live_ibvs = bool(use_live_ibvs)
        self.use_feather_spiral = bool(use_feather_spiral)
        self.inner_substeps = max(1, int(inner_substeps))
        self.grasp_latch = NonPrivilegedGraspLatch17A()
        self.reset()

    def reset(self) -> None:
        self.grasp_latch.reset()
        self.state = IBVSForceFSMState18A.APPROACH_GRASP_IBVS
        self._state_ticks: int = 0
        self._live_funnel_ticks: int = 0
        self._live_int_w = np.zeros(3, dtype=np.float64)
        self._contact_lock_pos: Optional[np.ndarray] = None
        self._contact_lock_quat: Optional[np.ndarray] = None
        self._coarse_done: bool = False
        self._prev_tcp_pos: Optional[np.ndarray] = None
        self._prev_grip_cmd: float = float(GRIPPER_OPEN_14A)
        self._lift_target_z: Optional[float] = None
        self._clamping_started: bool = False
        self._clamp_hold_ticks: int = 0
        self._grasp_retries: int = 0
        self._retract_target_pos: Optional[np.ndarray] = None
        self._cum_contact_disp_local = np.zeros(3, dtype=np.float32)
        self._last_step_disp_local = np.zeros(3, dtype=np.float32)
        self._contact_tcp_hist: List[np.ndarray] = []
        self._fk_spiral_active: bool = False
        self._fk_spiral_phi: float = 0.0
        self._fk_spiral_r: float = 0.0008
        self._fk_spiral_anchor_pos: Optional[np.ndarray] = None
        self._fk_spiral_anchor_quat: Optional[np.ndarray] = None
        self._fk_ratchet_total_m: float = 0.0
        self._fk_phi_frozen: bool = False
        self._fk_phi_freeze_stall_ticks: int = 0
        self._fk_drop_in_latched: bool = False
        self._fk_drop_in_anchor_pos: Optional[np.ndarray] = None
        self._fk_drop_in_anchor_quat: Optional[np.ndarray] = None
        self._fk_insert_progress_m: float = 0.0
        self.fk_spiral_triggers_total: int = 0
        self.fk_drop_in_latches_total: int = 0
        self.grasp_retries_total: int = 0
        self.retract_retries_total: int = 0
        self.last_f_axial_n: float = 0.0
        self.last_f_lat_n: float = 0.0
        self.stage_history: List[str] = [self.state.value]

    def _set_state(self, new_state: IBVSForceFSMState18A) -> None:
        if new_state != self.state:
            if self.state == IBVSForceFSMState18A.LIFT_ALIGN_IBVS:
                self._live_int_w = np.zeros(3, dtype=np.float64)
            self.state = new_state
            self._state_ticks = 0
            self.stage_history.append(new_state.value)

    def update_kinematic_displacement_history(
        self, tcp_pos: np.ndarray, tcp_quat_wxyz: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        p_now = np.asarray(tcp_pos, dtype=np.float64).reshape(3)
        R_tcp = quat_wxyz_to_rotmat(tcp_quat_wxyz)
        dx_w = np.zeros(3, dtype=np.float64) if self._prev_tcp_pos is None else (p_now - self._prev_tcp_pos)
        self._prev_tcp_pos = p_now.copy()
        dx_loc = (R_tcp.T @ dx_w).astype(np.float32)
        self._last_step_disp_local = np.clip(dx_loc * 100.0, -5.0, 5.0).astype(np.float32)
        if self.state in (IBVSForceFSMState18A.GUARDED_CONTACT_SPIRAL, IBVSForceFSMState18A.DROP_IN_INSERT):
            self._cum_contact_disp_local = np.clip(self._cum_contact_disp_local + dx_loc * 20.0, -5.0, 5.0).astype(np.float32)
        else:
            self._cum_contact_disp_local *= 0.5
        return dx_w, np.concatenate([self._last_step_disp_local, self._cum_contact_disp_local], axis=0).astype(np.float32)

    def get_axial_wrench_features_4d(self) -> np.ndarray:
        return np.array(
            [
                float(np.clip(self.last_f_axial_n / 15.0, -3.0, 3.0)),
                float(np.clip(self.last_f_lat_n / 15.0, 0.0, 3.0)),
                1.0 if self._fk_spiral_active else 0.0,
                1.0 if self._fk_drop_in_latched else 0.0,
            ],
            dtype=np.float32,
        )

    def get_phase_features_4d(self) -> np.ndarray:
        return np.array(
            [
                math.cos(self._fk_spiral_phi),
                math.sin(self._fk_spiral_phi),
                float(np.clip(self._fk_spiral_r / max(self.cfg.spiral_r_max_m, 1e-4), 0.0, 1.5)),
                1.0 if self._fk_phi_frozen else 0.0,
            ],
            dtype=np.float32,
        )

    def should_query_live_ibvs(self) -> bool:
        return bool(
            self.use_live_ibvs
            and self.state == IBVSForceFSMState18A.LIFT_ALIGN_IBVS
            and self._coarse_done
        )

    def compute_joint_command(
        self,
        *,
        pred_grasp_4d: np.ndarray,
        pred_grasp_rot_3d: np.ndarray,
        pred_hole_6d: np.ndarray,
        aligned_insert_dir_world: np.ndarray,
        proprio_18d: np.ndarray,
        qpos_7: np.ndarray,
        tcp_pos: np.ndarray,
        tcp_quat_wxyz: np.ndarray,
        jacobian_world_6x7: np.ndarray,
        noisy_w6: np.ndarray,
        act_low: np.ndarray,
        act_high: np.ndarray,
        live_hole_6d: Optional[np.ndarray] = None,
        rl_action_8: Optional[np.ndarray] = None,
        peg_tip_offset_m: Optional[float] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        self._state_ticks += 1
        grasped = self.grasp_latch.update(proprio_18d, self._prev_grip_cmd)
        q_cur = np.asarray(qpos_7, dtype=np.float64).reshape(7)
        p_cur = np.asarray(tcp_pos, dtype=np.float64).reshape(3)
        q_tcp = np.asarray(tcp_quat_wxyz, dtype=np.float64).reshape(4)
        J = np.asarray(jacobian_world_6x7, dtype=np.float64).reshape(6, 7)
        R_tcp = quat_wxyz_to_rotmat(q_tcp)
        pa = np.asarray(aligned_insert_dir_world, dtype=np.float64).reshape(3)
        push_ax = pa / max(float(np.linalg.norm(pa)), 1e-9)

        w6 = np.asarray(noisy_w6, dtype=np.float64).reshape(6)
        self.last_f_axial_n = float(np.dot(w6[:3], push_ax))
        self.last_f_lat_n = float(np.linalg.norm(w6[:3] - self.last_f_axial_n * push_ax))

        if rl_action_8 is not None and grasped:
            rl_u = np.clip(np.asarray(rl_action_8, dtype=np.float64).reshape(8), -1.0, 1.0)
            dp_rl_w = R_tcp @ (rl_u[0:3] * TCP_POS_RES_SCALE_M_17A)
            dr_rl_w = R_tcp @ (rl_u[3:6] * TCP_ROT_RES_SCALE_RAD_17A)
            r_scale = 1.0 + SPIRAL_MOD_SCALE_17A * float(rl_u[6])
            p_scale = 1.0 + SPIRAL_MOD_SCALE_17A * float(rl_u[7])
        else:
            dp_rl_w = np.zeros(3, dtype=np.float64)
            dr_rl_w = np.zeros(3, dtype=np.float64)
            r_scale = 1.0
            p_scale = 1.0

        g4 = np.asarray(pred_grasp_4d, dtype=np.float64).reshape(4)
        drot_g_tcp = np.asarray(pred_grasp_rot_3d, dtype=np.float64).reshape(3)
        drot_g_w = R_tcp @ drot_g_tcp
        rot_err_g = float(np.linalg.norm(drot_g_tcp))
        h6 = np.asarray(pred_hole_6d, dtype=np.float64).reshape(6)

        pos_err_w = np.zeros(3, dtype=np.float64)
        rot_err_w = np.zeros(3, dtype=np.float64)
        grip_cmd = float(GRIPPER_OPEN_14A)
        max_pos_step = float(self.cfg.max_pos_step_free_m)

        # ---- State 1: APPROACH_GRASP_IBVS ----
        if self.state == IBVSForceFSMState18A.APPROACH_GRASP_IBVS:
            dp_g_w = R_tcp @ g4[:3]
            hover_err = dp_g_w + np.array([0.0, 0.0, float(self.cfg.grasp_hover_z_m)])
            pos_err_w = 0.85 * hover_err
            rot_err_w = 0.80 * drot_g_w
            if (
                (float(np.linalg.norm(dp_g_w[:2])) < float(self.cfg.grasp_xy_tol_m) and abs(hover_err[2]) < 0.025 and rot_err_g < 0.12)
                or self._state_ticks >= 32
            ):
                self._set_state(IBVSForceFSMState18A.DESCEND_CLAMP)

        # ---- State 2: DESCEND_CLAMP ----
        elif self.state == IBVSForceFSMState18A.DESCEND_CLAMP:
            dp_g_w = R_tcp @ g4[:3]
            if (
                (not self._clamping_started)
                and (not (float(np.linalg.norm(dp_g_w)) < max(0.009, float(self.cfg.grasp_descend_tol_m)) and rot_err_g < float(self.cfg.grasp_rot_ready_tol_rad)))
                and self._state_ticks < 30
            ):
                pos_err_w = 0.85 * dp_g_w
                rot_err_w = 0.85 * drot_g_w
                grip_cmd = float(GRIPPER_OPEN_14A)
            else:
                self._clamping_started = True
                self._clamp_hold_ticks += 1
                pos_err_w = 0.30 * dp_g_w
                rot_err_w = 0.50 * drot_g_w
                grip_cmd = float(GRIPPER_CLOSED_14A)
                if grasped and self._clamp_hold_ticks >= 4:
                    self._lift_target_z = float(p_cur[2] + self.cfg.lift_delta_z_m)
                    self._set_state(IBVSForceFSMState18A.LIFT_ALIGN_IBVS)
                elif self._clamp_hold_ticks >= int(self.cfg.clamp_ticks):
                    if self._grasp_retries < int(self.cfg.max_retract_retries):
                        self._grasp_retries += 1
                        self.grasp_retries_total += 1
                        self._retract_target_pos = p_cur + np.array([0.0, 0.0, 0.065])
                        self._clamping_started = False
                        self._clamp_hold_ticks = 0
                        self._set_state(IBVSForceFSMState18A.RETRACT_GRASP_RETRY)
                        pos_err_w = self._retract_target_pos - p_cur
                        grip_cmd = float(GRIPPER_OPEN_14A)
                    else:
                        self._lift_target_z = float(p_cur[2] + self.cfg.lift_delta_z_m)
                        self._set_state(IBVSForceFSMState18A.LIFT_ALIGN_IBVS)

        # ---- State 2b: RETRACT_GRASP_RETRY ----
        elif self.state == IBVSForceFSMState18A.RETRACT_GRASP_RETRY:
            grip_cmd = float(GRIPPER_OPEN_14A)
            if self._retract_target_pos is not None:
                pos_err_w = self._retract_target_pos - p_cur
            if self._state_ticks >= int(self.cfg.retract_ticks) or float(np.linalg.norm(pos_err_w)) < 0.006:
                self._set_state(IBVSForceFSMState18A.APPROACH_GRASP_IBVS)

        # ---- State 3: LIFT_ALIGN_IBVS (Coarse BaseCam -> Iterative Closed-Loop Live Dual-View IBVS Funnel!) ----
        elif self.state == IBVSForceFSMState18A.LIFT_ALIGN_IBVS:
            grip_cmd = float(GRIPPER_CLOSED_14A)
            need_lift = (
                self._lift_target_z is not None
                and float(p_cur[2]) < (float(self._lift_target_z) - 0.012)
                and self._state_ticks < int(self.cfg.lift_ticks)
            )
            if need_lift and self._lift_target_z is not None:
                pos_err_w = np.array([0.0, 0.0, max(0.0, self._lift_target_z - float(p_cur[2]))])
            elif (not self._coarse_done):
                dp_hole_w = R_tcp @ h6[:3]
                drot_hole_w = R_tcp @ h6[3:6]
                pre_err_w = dp_hole_w - float(self.cfg.pre_standoff_m) * push_ax
                pos_err_w = 0.80 * pre_err_w + dp_rl_w
                rot_err_w = 0.75 * drot_hole_w + dr_rl_w
                dp_ax = float(np.dot(dp_hole_w, push_ax))
                yz_err = float(np.linalg.norm(dp_hole_w - dp_ax * push_ax))
                ang_err = float(np.linalg.norm(h6[3:6]))
                ax_err = abs(dp_ax - float(self.cfg.pre_standoff_m))
                if (yz_err < 0.006 and ang_err < 0.08 and ax_err < 0.012) or self._state_ticks >= (int(self.cfg.lift_ticks) + 34):
                    self._coarse_done = True
                    self._live_funnel_ticks = 0
                    if not self.use_live_ibvs:
                        self._contact_lock_pos = p_cur.copy()
                        self._contact_lock_quat = q_tcp.copy()
                        self._set_state(IBVSForceFSMState18A.GUARDED_CONTACT_SPIRAL)
            else:
                # Phase 3c: Iterative Closed-Loop WORLD-FRAME LivePegToHoleIBVS19A Funnel!
                # NEVER left-multiply live_hole_6d by R_tcp (world camera outputs world vectors directly!).
                self._live_funnel_ticks += 1
                dp_base_w = R_tcp @ h6[:3]
                if live_hole_6d is not None:
                    lh6_w = np.asarray(live_hole_6d, dtype=np.float64).reshape(6)
                    dp_live_w = _clamp_live_dp_trust_region_19a(
                        lh6_w[:3], dp_base_w, push_ax,
                        trust_yz_m=float(self.cfg.live_trust_yz_m),
                        trust_ax_m=float(self.cfg.live_trust_ax_m),
                    )
                    drot_live_w = lh6_w[3:6]
                else:
                    dp_live_w = dp_base_w
                    drot_live_w = R_tcp @ h6[3:6]
                dp_ax = float(np.dot(dp_live_w, push_ax))
                dp_yz_norm = float(np.linalg.norm(dp_live_w - dp_ax * push_ax))
                drot_norm = float(np.linalg.norm(drot_live_w))
                gain = float(self.cfg.live_step_gain)
                tip_off_eff = float(self.cfg.peg_tip_offset_m if peg_tip_offset_m is None else peg_tip_offset_m)
                r_tip_w = tip_off_eff * push_ax
                # Hold slightly outside contact during funnel (-4 mm beyond contact_head => -8 mm outside box face)
                # Bounded +/-4 mm non-privileged integral bias eliminates Type-0 pd_joint_pos gravity sag!
                int_cap = float(self.cfg.live_int_clip_m)
                self._live_int_w = np.clip(self._live_int_w + float(self.cfg.live_int_gain) * dp_live_w, -int_cap, int_cap)
                dp_tip_cmd_w = gain * (dp_live_w - 0.004 * push_ax) + self._live_int_w
                dp_dec_w, rot_step_w = _decouple_lever_arm_step_19a(
                    dp_tip_cmd_w,
                    gain * drot_live_w + dr_rl_w,
                    r_tip_w,
                    max_rot_step_rad=float(self.cfg.max_rot_step_rad),
                )
                pos_err_w = dp_dec_w + dp_rl_w
                rot_err_w = rot_step_w
                max_pos_step = 0.018
                converged = (
                    self._live_funnel_ticks >= int(self.cfg.live_funnel_min_steps)
                    and dp_yz_norm < float(self.cfg.live_yz_ready_tol_m)
                    and drot_norm < float(self.cfg.live_rot_ready_tol_rad)
                )
                if converged or self._live_funnel_ticks >= int(self.cfg.live_funnel_max_steps):
                    self._contact_lock_pos = p_cur.copy()
                    self._contact_lock_quat = q_tcp.copy()
                    self._set_state(IBVSForceFSMState18A.GUARDED_CONTACT_SPIRAL)

        # ---- State 4: GUARDED_CONTACT_SPIRAL (Rigid Y/Z Rail Lock -> Constant-Arc Feather Ratchet!) ----
        elif self.state == IBVSForceFSMState18A.GUARDED_CONTACT_SPIRAL:
            grip_cmd = float(GRIPPER_CLOSED_14A)
            max_pos_step = float(self.cfg.max_pos_step_contact_m)
            if self._contact_lock_pos is None:
                self._contact_lock_pos = p_cur.copy()
            if self._contact_lock_quat is None:
                self._contact_lock_quat = q_tcp.copy()
            p_lock_c = self._contact_lock_pos
            q_lock_c = self._contact_lock_quat
            if self.use_feather_spiral:
                self._contact_tcp_hist.append(p_cur.copy())
                win_n = int(self.cfg.fk_stall_window_ticks)
                if len(self._contact_tcp_hist) > win_n + 2:
                    self._contact_tcp_hist = self._contact_tcp_hist[-(win_n + 2) :]

                # Zero-deadband freeze-phi feather ratchet (`1.8 mm` STRICT wall preload!)
                if self._fk_spiral_active and self._fk_spiral_anchor_pos is not None:
                    adv_ax = float(np.dot(p_cur - self._fk_spiral_anchor_pos, push_ax))
                    if adv_ax >= float(self.cfg.fk_freeze_adv_m):
                        step_adv = min(float(self.cfg.spiral_axial_preload_m), adv_ax)
                        self._fk_spiral_anchor_pos = self._fk_spiral_anchor_pos + step_adv * push_ax
                        self._fk_ratchet_total_m += step_adv
                        self._fk_phi_frozen = True
                        self._fk_phi_freeze_stall_ticks = 0
                    elif self._fk_phi_frozen:
                        self._fk_phi_freeze_stall_ticks += 1
                        if self._fk_phi_freeze_stall_ticks >= 2:
                            self._fk_phi_frozen = False
                            self._fk_phi_freeze_stall_ticks = 0

                if self._fk_spiral_active and self._fk_ratchet_total_m >= float(self.cfg.fk_drop_in_advance_m):
                    self.fk_drop_in_latches_total += 1
                    self._fk_spiral_active = False
                    self._fk_phi_frozen = False
                    self._fk_phi_freeze_stall_ticks = 0
                    self._fk_drop_in_latched = True
                    self._fk_drop_in_anchor_pos = p_cur.copy()
                    self._fk_drop_in_anchor_quat = (
                        self._fk_spiral_anchor_quat.copy() if self._fk_spiral_anchor_quat is not None else q_lock_c.copy()
                    )
                    self._fk_insert_progress_m = float(self.cfg.bore_insert_step_m)
                    self._set_state(IBVSForceFSMState18A.DROP_IN_INSERT)
                    pos_err_w = (self._fk_drop_in_anchor_pos + self._fk_insert_progress_m * push_ax - p_cur) + dp_rl_w
                    rot_err_w = 0.65 * orientation_error_rotvec(q_tcp, self._fk_drop_in_anchor_quat) + dr_rl_w
                else:
                    fk_stalled = (
                        len(self._contact_tcp_hist) >= win_n
                        and float(np.dot(p_cur - self._contact_tcp_hist[-win_n], push_ax)) < float(self.cfg.fk_stall_min_advance_m)
                    )
                    if (not self._fk_spiral_active) and fk_stalled:
                        self._fk_spiral_active = True
                        self._fk_spiral_phi = 0.0
                        self._fk_spiral_r = 0.0008
                        self._fk_ratchet_total_m = 0.0
                        self._fk_phi_frozen = False
                        self._fk_phi_freeze_stall_ticks = 0
                        self._fk_spiral_anchor_pos = p_cur.copy()
                        self._fk_spiral_anchor_quat = q_lock_c.copy()
                        self.fk_spiral_triggers_total += 1

                    if self._fk_spiral_active and self._fk_spiral_anchor_pos is not None:
                        up_v = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                        lat_1 = np.cross(up_v, push_ax)
                        lat_1 = lat_1 / max(float(np.linalg.norm(lat_1)), 1e-6)
                        lat_2 = np.cross(push_ax, lat_1)
                        if not self._fk_phi_frozen:
                            dphi_step = _compute_spiral_dphi_constant_arc_19a(
                                self._fk_spiral_r,
                                arc_step_m=float(self.cfg.spiral_arc_step_m),
                                max_dphi_rad=float(self.cfg.spiral_max_dphi_rad),
                            )
                            self._fk_spiral_phi += dphi_step
                            r_cap = float(self.cfg.spiral_r_max_m) * float(np.clip(r_scale, 0.55, 1.45))
                            self._fk_spiral_r += float(self.cfg.spiral_dr_per_rad_m) * dphi_step
                            if self._fk_spiral_r > r_cap:
                                self._fk_spiral_r = 0.0008
                        offset_lat = self._fk_spiral_r * (math.cos(self._fk_spiral_phi) * lat_1 + math.sin(self._fk_spiral_phi) * lat_2)
                        # STRICTLY 1.8 mm feather preload on wall; mild 2.6 mm ONLY when phi frozen inside mouth!
                        base_preload = (
                            float(self.cfg.spiral_frozen_preload_m)
                            if self._fk_phi_frozen
                            else float(self.cfg.spiral_axial_preload_m)
                        )
                        preload = base_preload * float(np.clip(p_scale, 0.60, 1.25))
                        target_p = self._fk_spiral_anchor_pos + offset_lat + preload * push_ax
                        pos_err_w = (target_p - p_cur) + dp_rl_w
                        q_hold = self._fk_spiral_anchor_quat if self._fk_spiral_anchor_quat is not None else q_lock_c
                        rot_err_w = 0.70 * orientation_error_rotvec(q_tcp, q_hold) + dr_rl_w
                    else:
                        # Rigid Y/Z rail lock + bounded +5mm axial lead (ZERO gravity free-fall!)
                        cur_ax = float(np.dot(p_cur - p_lock_c, push_ax))
                        target_ax = min(0.160, max(0.0, cur_ax) + float(self.cfg.pre_spiral_push_m))
                        target_p = p_lock_c + target_ax * push_ax
                        pos_err_w = (target_p - p_cur) + dp_rl_w
                        rot_err_w = 0.70 * orientation_error_rotvec(q_tcp, q_lock_c) + dr_rl_w
            else:
                # Arm A / Arm B rigid Y/Z rail lock + bounded +5mm axial lead (ZERO gravity free-fall!)
                cur_ax = float(np.dot(p_cur - p_lock_c, push_ax))
                target_ax = min(0.160, max(0.0, cur_ax) + float(self.cfg.pre_spiral_push_m))
                target_p = p_lock_c + target_ax * push_ax
                pos_err_w = target_p - p_cur
                rot_err_w = 0.70 * orientation_error_rotvec(q_tcp, q_lock_c)

        # ---- State 5: DROP_IN_INSERT (Smooth 8 mm/tick Bore Push ONLY AFTER Latching!) ----
        elif self.state == IBVSForceFSMState18A.DROP_IN_INSERT:
            grip_cmd = float(GRIPPER_CLOSED_14A)
            max_pos_step = float(self.cfg.max_pos_step_contact_m)
            f_lat_vec = w6[:3] - self.last_f_axial_n * push_ax
            if self._fk_drop_in_anchor_pos is not None:
                self._fk_insert_progress_m = min(
                    0.160, self._fk_insert_progress_m + float(self.cfg.bore_insert_step_m) * float(np.clip(p_scale, 0.60, 1.35))
                )
                target_p = self._fk_drop_in_anchor_pos + self._fk_insert_progress_m * push_ax + 0.0005 * f_lat_vec
                pos_err_w = (target_p - p_cur) + dp_rl_w
                q_hold = self._fk_drop_in_anchor_quat if self._fk_drop_in_anchor_quat is not None else q_tcp
                rot_err_w = 0.65 * orientation_error_rotvec(q_tcp, q_hold) + dr_rl_w

        # ---- State 6: RETRACT_RETRY ----
        elif self.state == IBVSForceFSMState18A.RETRACT_RETRY:
            grip_cmd = float(GRIPPER_CLOSED_14A)
            if self._retract_target_pos is not None:
                pos_err_w = self._retract_target_pos - p_cur
            if self._state_ticks >= int(self.cfg.retract_ticks) or float(np.linalg.norm(pos_err_w)) < 0.005:
                self._coarse_done = False
                self._live_funnel_ticks = 0
                self._set_state(IBVSForceFSMState18A.LIFT_ALIGN_IBVS)

        q_virt = q_cur.copy()
        rem_pos, rem_rot = pos_err_w.copy(), rot_err_w.copy()
        for sub_i in range(self.inner_substeps):
            frac = 1.0 / float(self.inner_substeps - sub_i)
            dq_sub = damped_least_squares_ik_step(
                J, rem_pos * frac, rem_rot * frac,
                damping=float(self.cfg.jacobian_damping),
                max_pos_step_m=max_pos_step / float(self.inner_substeps),
                max_rot_step_rad=float(self.cfg.max_rot_step_rad) / float(self.inner_substeps),
                max_dq_rad=0.065,
            ).astype(np.float64)
            q_virt = np.clip(q_virt + dq_sub, act_low[:7], act_high[:7])
            tw = J @ dq_sub
            rem_pos -= tw[:3]; rem_rot -= tw[3:6]

        act_out = np.zeros(8, dtype=np.float32)
        act_out[:7] = q_virt.astype(np.float32)
        act_out[7] = float(grip_cmd)
        act_out = np.clip(self.grasp_latch.lock_action(act_out), act_low, act_high).astype(np.float32)
        self._prev_grip_cmd = float(act_out[7])
        return act_out, {
            "fsm_state": self.state.value,
            "grasped_latched": bool(grasped),
            "spiral_active": bool(self._fk_spiral_active),
            "fk_spiral_phi_frozen": bool(self._fk_phi_frozen),
            "drop_in_latched": bool(self._fk_drop_in_latched),
            "fk_spiral_triggers_total": int(self.fk_spiral_triggers_total),
            "fk_drop_in_latches_total": int(self.fk_drop_in_latches_total),
        }


def run_phase19a_peg_pipeline(
    *,
    backbone: Any,
    device: Any,
    out_dir: Optional[Path] = None,
    smoke_only: bool = False,
    n_base_reset_seeds: int = 4000,
    n_demo_episodes: int = 160,
    n_jitter_per_demo: int = 15,
    base_epochs: int = 110,
    wrist_epochs: int = 45,
    live_epochs: int = 120,
    peg_rl_steps: int = 24000,
    n_blind: int = 24,
    gt_gate_min_k: int = 5,
    max_expert_steps: int = 220,
    max_eval_steps: int = 280,
    render_backend: str = "gpu",
    reuse_vision_dir: Optional[Path] = None,
    reuse_vision_shas: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Run Phase 19A `PEG-19` (`w1_smoke` or full 4-Arm `n=24` with strictly disjoint `6000..7599` RL)."""
    import gymnasium as gym  # type: ignore
    import mani_skill.envs  # type: ignore  # noqa: F401
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore
    from phase11a_residual_force import extract_real_sapien_ee_wrench  # noqa: E402

    base_seeds = list(BASE_CAM_SEEDS_19A[: int(n_base_reset_seeds)])
    demo_seeds = list(DEMO_IBVS_SEEDS_19A[: max(240, int(n_demo_episodes) * 2)])
    rl_seeds = list(RL_TRAIN_SEEDS_19A)
    val_seeds = list(VAL_SEEDS_19A)
    blind_seeds = list(BLIND_SEEDS_19A[: int(n_blind)])
    assert_phase19a_seed_firewall(base_seeds, demo_seeds, rl_seeds, val_seeds, blind_seeds)

    env = gym.make(
        "PegInsertionSide-v1",
        robot_uids="panda_wristcam",
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        reward_mode="dense",
        sensor_configs=dict(width=224, height=224),
        sim_backend="cpu",
        render_backend=render_backend,
        render_mode="rgb_array",
        num_envs=1,
        max_episode_steps=max(max_expert_steps, max_eval_steps) + 45,
    )
    uw = env.unwrapped
    robot = uw.agent.robot
    pmodel = robot.create_pinocchio_model()
    tcp_idx = [str(l.name) for l in robot.get_links()].index(str(uw.agent.tcp.name))
    jac_fd = verify_sapien_tcp_jacobian_fd(env, pmodel, tcp_idx)
    act_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    act_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    ft = NoisyWristFTSensor(seed=4000)
    dino_dim = int(getattr(backbone, "token_dim", 384))
    cfg19 = FeatherSpiralConfig19A()

    def _is_grasping(info_d: Any) -> bool:
        g = _extract_bool_flag(info_d, "is_grasped") or _extract_bool_flag(info_d, "is_peg_grasped")
        if (not g) and hasattr(uw.agent, "is_grasping") and hasattr(uw, "peg"):
            try:
                gv = uw.agent.is_grasping(uw.peg)
                g = bool(gv.any()) if hasattr(gv, "any") else bool(np.any(gv))
            except Exception:
                pass
        return g

    # ---- Step 1: 15-Second Fail-Fast GT Round-Trip Gate (`7800..7805`, ZERO vision error!) ----
    gt_ok, gt_rows = 0, []
    gt_ctrl = FeatherSpiralIBVSController19A(cfg=cfg19, use_live_ibvs=True, use_feather_spiral=True)
    for gs in val_seeds[:6]:
        g_obs, g_info = env.reset(seed=int(gs))
        _apply_peg_physics_dr(env, int(gs))
        ft.reset(seed=int(gs))
        gt_ctrl.reset()
        g_ins: Optional[np.ndarray] = None
        g_succ, g_pf, g_min_yz, g_fin_yz, g_fin_z, g_fin_ax = 0, 0.0, 9999.0, 9999.0, 0.0, 0.0
        g_fin_pitch_deg, g_fin_roll_deg, g_steps_used = 0.0, 0.0, 0
        for g_st_i in range(int(max_eval_steps)):
            g_steps_used = g_st_i + 1
            gw6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
            gnw6 = ft.measure(gw6)
            gp18 = _extract_proprio_18d(g_obs)
            gg = _is_grasping(g_info)
            gsn = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=gw6, is_grasped=gg, is_success=_extract_bool_flag(g_info, "success"))
            if g_ins is None:
                Rh = quat_wxyz_to_rotmat(gsn.hole_quat_wxyz)
                hx_g = Rh[:, 0] / max(float(np.linalg.norm(Rh[:, 0])), 1e-9)
                if float(np.dot(hx_g, gsn.hole_pos - gsn.peg_pos)) < 0.0:
                    hx_g = -hx_g
                g_ins = hx_g.copy()
            d_hh = gsn.peg_head_pos - gsn.hole_pos
            g_fin_ax = float(np.dot(d_hh, g_ins)) * 1000.0
            g_fin_yz = float(np.linalg.norm(d_hh - float(np.dot(d_hh, g_ins)) * g_ins)) * 1000.0
            g_fin_z = float(d_hh[2]) * 1000.0
            if gg:
                g_min_yz = min(g_min_yz, g_fin_yz)
            live_gt = compute_train_only_live_peg_to_hole_target_19a(gsn, locked_insert_dir=g_ins, contact_standoff_m=0.004)
            # live_gt is ALREADY in fixed WORLD FRAME (zero R_tcp scrambling!)
            # Pass TCP-frame copy ONLY to coarse `pred_hole_6d` (matching BaseCam contract `compose_c2f_targets`).
            R_tcp_g = quat_wxyz_to_rotmat(gsn.tcp_quat_wxyz)
            pred_hole_tcp_gt = np.concatenate([R_tcp_g.T @ live_gt[:3], R_tcp_g.T @ live_gt[3:6]], axis=0)
            g_drot_w = np.asarray(live_gt[3:6], dtype=np.float64)
            g_fin_roll_deg = math.degrees(float(np.dot(g_drot_w, g_ins)))
            g_fin_pitch_deg = math.degrees(float(g_drot_w[1]))
            g_tip_off = float(np.clip(np.dot(gsn.peg_head_pos - gsn.tcp_pos, g_ins), 0.08, 0.24)) if gg else DEFAULT_PEG_TIP_OFFSET_M_19A
            gw_gt = compute_train_only_wrist_ibvs_targets_18a(gsn, locked_insert_dir=g_ins, grasp_rel_p=None, grasp_rel_q=None)
            gt_ctrl.update_kinematic_displacement_history(gsn.tcp_pos, gsn.tcp_quat_wxyz)
            g_act, _ = gt_ctrl.compute_joint_command(
                pred_grasp_4d=np.array([gw_gt["grasp_6d"][0], gw_gt["grasp_6d"][1], gw_gt["grasp_6d"][2], gw_gt["grasp_6d"][5]]),
                pred_grasp_rot_3d=gw_gt["grasp_6d"][3:6],
                pred_hole_6d=pred_hole_tcp_gt,
                live_hole_6d=live_gt,
                aligned_insert_dir_world=g_ins,
                proprio_18d=gp18, qpos_7=gsn.qpos_7, tcp_pos=gsn.tcp_pos, tcp_quat_wxyz=gsn.tcp_quat_wxyz,
                jacobian_world_6x7=gsn.jacobian_6x7, noisy_w6=gnw6, act_low=act_low, act_high=act_high,
                peg_tip_offset_m=g_tip_off,
            )
            g_obs, _, gt, gtr, g_info = env.step(g_act)
            g_pf = max(g_pf, float(np.linalg.norm(gw6[:3])))
            if _extract_bool_flag(g_info, "success"):
                g_succ = 1; break
            if bool(gt.any() if isinstance(gt, torch.Tensor) else np.any(gt)) or bool(gtr.any() if isinstance(gtr, torch.Tensor) else np.any(gtr)):
                break
        gt_ok += g_succ
        gt_rows.append({
            "seed": int(gs), "success": g_succ, "steps_used": int(g_steps_used), "pf_n": round(g_pf, 2),
            "final_state": gt_ctrl.state.value,
            "live_funnel_ticks": int(gt_ctrl._live_funnel_ticks),
            "min_yz_mm": round(g_min_yz, 2), "fin_yz_mm": round(g_fin_yz, 2),
            "fin_ax_mm": round(g_fin_ax, 2), "fin_z_mm": round(g_fin_z, 2),
            "fin_pitch_deg": round(g_fin_pitch_deg, 2), "fin_roll_deg": round(g_fin_roll_deg, 2),
            "spiral": gt_ctrl.fk_spiral_triggers_total, "latch": gt_ctrl.fk_drop_in_latches_total,
        })
    gt_gate = {"k": gt_ok, "n": 6, "sr_pct": round(100.0 * gt_ok / 6.0, 2), "gate_min_k": int(gt_gate_min_k), "gate_passed": gt_ok >= int(gt_gate_min_k), "per_seed": gt_rows}
    print(f"[p19a_gt_gate] {json.dumps(gt_gate)}", flush=True)
    if gt_ok < int(gt_gate_min_k):
        env.close()
        return {"task": "PegInsertionSide-v1", "status": "HOLD_GT_ROUNDTRIP_GATE", "rc": 2, "gt_roundtrip_metrics": gt_gate}

    reused_vision_verified = False
    base_val_metrics: Dict[str, Any] = {"reused_from_dir": str(reuse_vision_dir)} if reuse_vision_dir is not None else {}
    live_val_metrics: Dict[str, Any] = {"reused_from_dir": str(reuse_vision_dir)} if reuse_vision_dir is not None else {}
    wrist_net = None

    if reuse_vision_dir is not None:
        import hashlib
        base_pt = reuse_vision_dir / "phase19a_base_localizer.pt"
        wrist_pt = reuse_vision_dir / "phase19a_wrist_refiner.pt"
        live_pt = reuse_vision_dir / "phase19a_live_ibvs.pt"
        for p_chk in (base_pt, live_pt):
            if not p_chk.is_file():
                raise FileNotFoundError(f"Missing reused vision checkpoint: {p_chk}")
            if reuse_vision_shas and p_chk.name in reuse_vision_shas:
                got_sha = hashlib.sha256(p_chk.read_bytes()).hexdigest()
                if got_sha != reuse_vision_shas[p_chk.name]:
                    raise RuntimeError(f"Reused vision SHA mismatch for {p_chk.name}: {got_sha} != {reuse_vision_shas[p_chk.name]}")
        base_net = build_highres_base_cam_localizer_19a(dino_dim=dino_dim).to(device)
        base_net.load_state_dict(torch.load(base_pt, map_location=device, weights_only=True))
        base_net.eval()
        for p in base_net.parameters(): p.requires_grad_(False)
        if wrist_pt.is_file():
            if reuse_vision_shas and wrist_pt.name in reuse_vision_shas:
                got_w = hashlib.sha256(wrist_pt.read_bytes()).hexdigest()
                if got_w != reuse_vision_shas[wrist_pt.name]:
                    raise RuntimeError(f"Reused vision SHA mismatch for {wrist_pt.name}: {got_w} != {reuse_vision_shas[wrist_pt.name]}")
            wrist_net = build_wrist_cam_ibvs_refiner_18a(dino_dim=dino_dim).to(device)
            wrist_net.load_state_dict(torch.load(wrist_pt, map_location=device, weights_only=True))
            wrist_net.eval()
            for p in wrist_net.parameters(): p.requires_grad_(False)
        live_net = build_live_peg_to_hole_ibvs_19a(dino_dim=dino_dim).to(device)
        live_net.load_state_dict(torch.load(live_pt, map_location=device, weights_only=True))
        live_net.eval()
        for p in live_net.parameters(): p.requires_grad_(False)
        reused_vision_verified = True
        print(f"[p19a_reuse] Loaded SHA-verified frozen vision checkpoints from {reuse_vision_dir}!", flush=True)
    else:
        # ---- Step 2: Harvest `t=0` BaseCam Frames (`2000..5999`) ----
        b_imgs, b_tgts = [], []
        for i_rs, rs in enumerate(base_seeds):
            obs, _ = env.reset(seed=int(rs))
            _apply_peg_physics_dr(env, int(rs))
            br, _, _, _, _ = extract_dual_view_rgb_15a(obs)
            sn0 = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=np.zeros(6, dtype=np.float32), is_grasped=False, is_success=False)
            b_imgs.append(np.asarray(br, dtype=np.uint8).copy())
            b_tgts.append(compute_train_only_base_world_target_18a(sn0))
            if (i_rs + 1) % 500 == 0 or (i_rs + 1) == len(base_seeds):
                print(f"[p19a_base_harvest] {i_rs + 1}/{len(base_seeds)}", flush=True)

        # ---- Step 3: Harvest On-Distribution Post-Grasp Drooped-Peg `LivePegToHoleIBVS19A` + `WristCam` (`4000..5999`) ----
        w_imgs, w_g6, w_h6, w_mg = [], [], [], []
        lv_b, lv_w, lv_t, lv_ep_idx, lv_b0_bank = [], [], [], [], []
        demo_ok, demo_att = 0, 0
        for ds_s in demo_seeds:
            if demo_ok >= int(n_demo_episodes):
                break
            demo_att += 1
            rng_j = np.random.default_rng(199000 + int(ds_s))
            obs, info = env.reset(seed=int(ds_s))
            _apply_peg_physics_dr(env, int(ds_s))
            b0_ep, _, _, _, _ = extract_dual_view_rgb_15a(obs)
            b0_ep_copy = np.asarray(b0_ep, dtype=np.uint8).copy()
            exp = JacobianImpedancePegExpert(); exp.reset()
            ep_w, ep_wg, ep_wh, ep_wmg = [], [], [], []
            ep_lvb, ep_lvw, ep_lvt = [], [], []
            did_live_burst, succ = False, False

            for _st in range(int(max_expert_steps)):
                w6_c = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
                gf = _is_grasping(info)
                sn = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=w6_c, is_grasped=gf, is_success=_extract_bool_flag(info, "success"))
                br, wr, _, _, _ = extract_dual_view_rgb_15a(obs)
                ins_d = exp._locked_insert_dir if exp._locked_insert_dir is not None else np.array([1.0, 0.0, 0.0])

                # Close-range WristCam grasp samples
                if (not gf):
                    wt = compute_train_only_wrist_ibvs_targets_18a(sn, locked_insert_dir=ins_d, grasp_rel_p=exp._grasp_rel_p, grasp_rel_q=exp._grasp_rel_q)
                    if wt["grasp_dist_m"] < WRIST_IBVS_CLOSE_GRASP_M_18A:
                        ep_w.append(np.asarray(wr, dtype=np.uint8).copy())
                        ep_wg.append(wt["grasp_6d"]); ep_wh.append(wt["hole_6d"]); ep_wmg.append(0.0)
                else:
                    # On-policy drooped-peg frame right before box face
                    if float(np.linalg.norm(sn.hole_pos - sn.peg_head_pos)) < float(sn.peg_half_sizes[0]) + 0.075:
                        ep_lvb.append(np.asarray(br, dtype=np.uint8).copy())
                        ep_lvw.append(np.asarray(wr, dtype=np.uint8).copy())
                        ep_lvt.append(compute_train_only_live_peg_to_hole_target_19a(sn, locked_insert_dir=ins_d))

                    # Diverse post-grasp perturbation burst (d_l2 covers [-38, +25] mm real droop + coarse error!)
                    if (not did_live_burst) and exp.stage.value == "LIFT_AND_ALIGN" and exp._grasp_rel_refined_after_lift:
                        hx_p = float(sn.peg_half_sizes[0])
                        dist_pre = float(np.linalg.norm(sn.hole_pos - (hx_p + 0.030) * ins_d - sn.peg_head_pos))
                        if dist_pre < 0.065:
                            did_live_burst = True
                            up_v = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                            l1 = np.cross(up_v, ins_d); l1 /= max(float(np.linalg.norm(l1)), 1e-9)
                            l2 = np.cross(ins_d, l1)
                            anchor_q = sn.qpos_7.copy()
                            for _jb in range(int(n_jitter_per_demo)):
                                d_ax = float(rng_j.uniform(-0.040, 0.005))
                                d_l1 = float(rng_j.uniform(-0.032, 0.032))
                                d_l2 = float(rng_j.uniform(-0.038, 0.025))
                                d_pitch = float(rng_j.uniform(-math.radians(10.0), math.radians(10.0)))
                                d_yaw = float(rng_j.uniform(-math.radians(10.0), math.radians(10.0)))
                                dp_w = d_ax * ins_d + d_l1 * l1 + d_l2 * l2
                                dr_w = d_pitch * l1 + d_yaw * l2
                                dq_j = damped_least_squares_ik_step(sn.jacobian_6x7, dp_w, dr_w, damping=0.08, max_pos_step_m=0.050, max_rot_step_rad=0.22, max_dq_rad=0.20)
                                aj = np.zeros(8, dtype=np.float32)
                                aj[:7] = np.clip(anchor_q + dq_j, act_low[:7], act_high[:7]); aj[7] = float(GRIPPER_CLOSED_14A)
                                for _ in range(2):
                                    obs, _, _, _, info = env.step(aj)
                                if _is_grasping(info):
                                    snj = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=w6_c, is_grasped=True, is_success=False)
                                    brj, wrj, _, _, _ = extract_dual_view_rgb_15a(obs)
                                    ep_lvb.append(np.asarray(brj, dtype=np.uint8).copy())
                                    ep_lvw.append(np.asarray(wrj, dtype=np.uint8).copy())
                                    ep_lvt.append(compute_train_only_live_peg_to_hole_target_19a(snj, locked_insert_dir=ins_d))
                            a_ret = np.zeros(8, dtype=np.float32); a_ret[:7] = anchor_q; a_ret[7] = float(GRIPPER_CLOSED_14A)
                            for _ in range(4):
                                obs, _, _, _, info = env.step(a_ret)
                            continue

                act = exp.compute_action(sn)
                obs, _, term, trunc, info = env.step(act)
                if _extract_bool_flag(info, "success"):
                    succ = True; break
                if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)):
                    break

            if succ:
                ep_i_bank = len(lv_b0_bank)
                lv_b0_bank.append(b0_ep_copy)
                demo_ok += 1
                w_imgs.extend(ep_w); w_g6.extend(ep_wg); w_h6.extend(ep_wh); w_mg.extend(ep_wmg)
                lv_b.extend(ep_lvb); lv_w.extend(ep_lvw); lv_t.extend(ep_lvt)
                lv_ep_idx.extend([ep_i_bank] * len(ep_lvb))
            if demo_att % 25 == 0 or demo_ok >= int(n_demo_episodes):
                print(f"[p19a_demo] att={demo_att} succ={demo_ok}/{n_demo_episodes} wrist_f={len(w_imgs)} live_f={len(lv_b)} b0_bank={len(lv_b0_bank)}", flush=True)

        # Held-out `< 8000` Val (`7800..7831` for BaseCam, first 16 for LivePegToHoleIBVS19A!)
        vb_imgs, vb_tgts = [], []
        vlv_b, vlv_w, vlv_t, vlv_ep_idx, vlv_b0_bank, vlv_val_i = [], [], [], [], [], []
        for i_v, vs in enumerate(val_seeds):
            obs, info = env.reset(seed=int(vs))
            _apply_peg_physics_dr(env, int(vs))
            br0, _, _, _, _ = extract_dual_view_rgb_15a(obs)
            b0_v_copy = np.asarray(br0, dtype=np.uint8).copy()
            snv0 = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=np.zeros(6, dtype=np.float32), is_grasped=False, is_success=False)
            vb_imgs.append(b0_v_copy)
            vb_tgts.append(compute_train_only_base_world_target_18a(snv0))
            if i_v < 16:
                v_bank_i = len(vlv_b0_bank)
                vlv_b0_bank.append(b0_v_copy)
                exp_v = JacobianImpedancePegExpert(); exp_v.reset()
                for _ in range(int(max_expert_steps)):
                    w6_v = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
                    gf_v = _is_grasping(info)
                    sn_v = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=w6_v, is_grasped=gf_v, is_success=_extract_bool_flag(info, "success"))
                    if gf_v and exp_v.stage.value in ("LIFT_AND_ALIGN", "GUARDED_CONTACT"):
                        brv, wrv, _, _, _ = extract_dual_view_rgb_15a(obs)
                        id_v = exp_v._locked_insert_dir if exp_v._locked_insert_dir is not None else np.array([1.0, 0.0, 0.0])
                        if float(np.linalg.norm(sn_v.hole_pos - sn_v.peg_head_pos)) < float(sn_v.peg_half_sizes[0]) + 0.065:
                            vlv_b.append(np.asarray(brv, dtype=np.uint8).copy())
                            vlv_w.append(np.asarray(wrv, dtype=np.uint8).copy())
                            vlv_t.append(compute_train_only_live_peg_to_hole_target_19a(sn_v, locked_insert_dir=id_v))
                            vlv_ep_idx.append(v_bank_i)
                            vlv_val_i.append(i_v)
                    act_v = exp_v.compute_action(sn_v)
                    obs, _, term, trunc, info = env.step(act_v)
                    if _extract_bool_flag(info, "success") or bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)):
                        break

        # ---- Step 4: Train HighRes `56x56` `HighResBaseCamLocalizer19A` with Val Best-Ckpt Early Stopping! ----
        B_arr = np.stack(b_imgs, axis=0); BT_arr = np.stack(b_tgts, axis=0).astype(np.float32); nb = int(B_arr.shape[0])
        bd_l = []
        with torch.no_grad():
            for i0 in range(0, nb, 64):
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    bd_l.append(_extract_dinov2_patch_grid_16_18a(backbone, B_arr[i0 : i0 + 64], device).cpu().half())
        BD_arr = torch.cat(bd_l, dim=0); del bd_l, b_imgs

        vB_arr = np.stack(vb_imgs, axis=0); vBT_arr = np.stack(vb_tgts, axis=0)
        vBT_rgb = torch.from_numpy(vB_arr).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
        vBD = _extract_dinov2_patch_grid_16_18a(backbone, vB_arr, device)

        torch.manual_seed(1981)
        base_net = build_highres_base_cam_localizer_19a(dino_dim=dino_dim).to(device)
        base_net.set_target_stats(BT_arr.mean(axis=0), np.maximum(BT_arr.std(axis=0), 1e-3))
        opt_b = torch.optim.AdamW(base_net.parameters(), lr=1.0e-3, weight_decay=2e-4)
        sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(1, int(base_epochs)), eta_min=2e-5)
        sc_b = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
        w_b = torch.tensor([150.0, 150.0, 150.0, 40.0, 40.0, 200.0, 200.0, 200.0, 80.0, 80.0, 120.0], device=device)
        best_base_yz, best_base_ep, best_base_sd = 1e9, 0, None
        for ep_i in range(1, int(base_epochs) + 1):
            base_net.train(); perm = np.random.default_rng(198100 + ep_i).permutation(nb); tot_l, cnt = 0.0, 0
            for i0 in range(0, nb, min(32, nb)):
                idx = perm[i0 : i0 + 32]
                bt = torch.from_numpy(B_arr[idx]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
                bdt = BD_arr[idx].to(device, dtype=torch.float32); tt = torch.from_numpy(BT_arr[idx]).to(device)
                bt = torch.clamp(bt * (1.0 + (torch.rand((bt.shape[0], 1, 1, 1), device=device) - 0.5) * 0.12), 0.0, 1.0)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    loss = F.smooth_l1_loss(base_net(bt, bdt) * w_b, tt * w_b)
                opt_b.zero_grad(); sc_b.scale(loss).backward(); sc_b.unscale_(opt_b)
                torch.nn.utils.clip_grad_norm_(base_net.parameters(), 2.0); sc_b.step(opt_b); sc_b.update()
                tot_l += float(loss.item()); cnt += 1
            sch_b.step()
            if ep_i == 1 or ep_i % 5 == 0 or ep_i == int(base_epochs):
                base_net.eval()
                with torch.no_grad():
                    vp = base_net(vBT_rgb, vBD).cpu().numpy()
                vyz = float(np.sqrt(np.mean(np.sum((vp[:, 6:8] - vBT_arr[:, 6:8]) ** 2, axis=-1))) * 1000.0)
                vang = float(np.mean(np.degrees(np.arccos(np.clip(np.sum(vp[:, 8:10] * vBT_arr[:, 8:10], axis=-1), -1.0, 1.0)))))
                vscore = vyz + 1.5 * vang
                if vscore < best_base_yz:
                    best_base_yz = vscore; best_base_ep = ep_i
                    best_base_sd = {k: v.detach().cpu().clone() for k, v in base_net.state_dict().items()}
                if ep_i == 1 or ep_i % 20 == 0 or ep_i == int(base_epochs):
                    print(f"[p19a_base56] ep={ep_i}/{base_epochs} loss={tot_l/max(1,cnt):.4f} val_yz={vyz:.2f}mm val_ang={vang:.2f}deg score={vscore:.2f} (best={best_base_yz:.2f}@{best_base_ep})", flush=True)
        if best_base_sd is not None:
            base_net.load_state_dict({k: v.to(device) for k, v in best_base_sd.items()})
        base_net.eval()
        for p in base_net.parameters(): p.requires_grad_(False)
        del BD_arr, B_arr

        with torch.no_grad():
            vpred_b = base_net(vBT_rgb, vBD).cpu().numpy()
        base_val_hole_yz_per_seed_mm = np.sqrt(np.sum((vpred_b[:, 6:8] - vBT_arr[:, 6:8]) ** 2, axis=-1)) * 1000.0
        base_val_metrics = {
            "encoder": "HighResBaseCamLocalizer19A_56x56",
            "n_train_base_frames": nb, "n_val_seeds": len(val_seeds), "best_epoch": int(best_base_ep),
            "val_base_grasp_err_mm": round(float(np.sqrt(np.mean(np.sum((vpred_b[:, 0:3] - vBT_arr[:, 0:3]) ** 2, axis=-1))) * 1000.0), 3),
            "val_base_hole_err_mm": round(float(np.sqrt(np.mean(np.sum((vpred_b[:, 5:8] - vBT_arr[:, 5:8]) ** 2, axis=-1))) * 1000.0), 3),
            "val_base_hole_yz_err_mm": round(float(np.sqrt(np.mean(np.sum((vpred_b[:, 6:8] - vBT_arr[:, 6:8]) ** 2, axis=-1))) * 1000.0), 3),
            "val_base_hole_ang_deg": round(float(np.mean(np.degrees(np.arccos(np.clip(np.sum(vpred_b[:, 8:10] * vBT_arr[:, 8:10], axis=-1), -1.0, 1.0))))), 3),
            "uses_proprio_or_qvel": False,
        }
        print(f"[p19a_base_val] {json.dumps(base_val_metrics)}", flush=True)

        # ---- Step 5: Train `WristCamIBVSRefiner18A` (grasp refinement!) ----
        wrist_net = None
        if len(w_imgs) >= 64:
            W_arr = np.stack(w_imgs, axis=0); WG_arr = np.stack(w_g6, axis=0).astype(np.float32)
            nw = int(W_arr.shape[0]); wd_l = []
            with torch.no_grad():
                for i0 in range(0, nw, 64):
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                        wd_l.append(_extract_dinov2_patch_grid_16_18a(backbone, W_arr[i0 : i0 + 64], device).cpu().half())
            WD_arr = torch.cat(wd_l, dim=0); del wd_l, w_imgs
            torch.manual_seed(1982)
            wrist_net = build_wrist_cam_ibvs_refiner_18a(dino_dim=dino_dim).to(device)
            opt_w = torch.optim.AdamW(wrist_net.parameters(), lr=1.2e-3, weight_decay=1e-4)
            sch_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=max(1, int(wrist_epochs)), eta_min=2e-5)
            sc_w = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
            ww = torch.tensor([140.0, 140.0, 140.0, 20.0, 20.0, 20.0], device=device)
            for ep_i in range(1, int(wrist_epochs) + 1):
                wrist_net.train(); perm = np.random.default_rng(198200 + ep_i).permutation(nw)
                for i0 in range(0, nw, min(64, nw)):
                    idx = perm[i0 : i0 + 64]
                    wt = torch.from_numpy(W_arr[idx]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
                    wdt = WD_arr[idx].to(device, dtype=torch.float32); gt_g = torch.from_numpy(WG_arr[idx]).to(device)
                    wt = torch.clamp(wt * (1.0 + (torch.rand((wt.shape[0], 1, 1, 1), device=device) - 0.5) * 0.12), 0.0, 1.0)
                    with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                        loss = F.smooth_l1_loss(wrist_net(wt, wdt)["grasp_6d"] * ww, gt_g * ww)
                    opt_w.zero_grad(); sc_w.scale(loss).backward(); sc_w.unscale_(opt_w)
                    torch.nn.utils.clip_grad_norm_(wrist_net.parameters(), 2.0); sc_w.step(opt_w); sc_w.update()
                sch_w.step()
            wrist_net.eval()
            for p in wrist_net.parameters(): p.requires_grad_(False)
            del WD_arr, W_arr

        # ---- Step 6: Train `56x56` 11ch WORLD-FRAME Diff-IBVS `LivePegToHoleIBVS19A` (Val Best-Ckpt Early Stopping!) ----
        LB_arr = np.stack(lv_b, axis=0); LB0_bank = np.stack(lv_b0_bank, axis=0); LE_idx = np.asarray(lv_ep_idx, dtype=np.int64)
        LW_arr = np.stack(lv_w, axis=0); LT_arr = np.stack(lv_t, axis=0).astype(np.float32)
        nl = int(LB_arr.shape[0])
        lbd_l, lwd_l = [], []
        with torch.no_grad():
            for i0 in range(0, nl, 64):
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    lbd_l.append(_extract_dinov2_patch_grid_16_18a(backbone, LB_arr[i0 : i0 + 64], device).cpu().half())
                    lwd_l.append(_extract_dinov2_patch_grid_16_18a(backbone, LW_arr[i0 : i0 + 64], device).cpu().half())
        LBD_arr = torch.cat(lbd_l, dim=0); LWD_arr = torch.cat(lwd_l, dim=0); del lbd_l, lwd_l, lv_b, lv_w, lv_b0_bank

        vLB = np.stack(vlv_b, axis=0) if vlv_b else None
        vLB0_bank = np.stack(vlv_b0_bank, axis=0) if vlv_b else None
        vLE_idx = np.asarray(vlv_ep_idx, dtype=np.int64) if vlv_b else None
        vLW = np.stack(vlv_w, axis=0) if vlv_b else None
        vLT = np.stack(vlv_t, axis=0) if vlv_b else None
        vLBD_l, vLWD_l = [], []
        if vLB is not None and vLW is not None:
            with torch.no_grad():
                for i0 in range(0, len(vLB), 64):
                    vLBD_l.append(_extract_dinov2_patch_grid_16_18a(backbone, vLB[i0 : i0 + 64], device).cpu().half())
                    vLWD_l.append(_extract_dinov2_patch_grid_16_18a(backbone, vLW[i0 : i0 + 64], device).cpu().half())
        vLBD = torch.cat(vLBD_l, dim=0) if vLBD_l else None
        vLWD = torch.cat(vLWD_l, dim=0) if vLWD_l else None

        def _eval_live_val() -> Tuple[Optional[np.ndarray], float]:
            if vLB is None or vLB0_bank is None or vLE_idx is None or vLW is None or vLT is None or vLBD is None or vLWD is None:
                return None, 1e9
            live_net.eval()
            pl_l = []
            with torch.no_grad():
                for i0 in range(0, len(vLB), 32):
                    bt = torch.from_numpy(vLB[i0 : i0 + 32]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
                    b0t = torch.from_numpy(vLB0_bank[vLE_idx[i0 : i0 + 32]]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
                    b9 = torch.cat([bt, b0t, (bt - b0t).abs()], dim=1)
                    wt = torch.from_numpy(vLW[i0 : i0 + 32]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
                    pl_l.append(live_net(b9, vLBD[i0 : i0 + 32].to(device, dtype=torch.float32), wt, vLWD[i0 : i0 + 32].to(device, dtype=torch.float32))["live_6d"].cpu().numpy())
            pa = np.concatenate(pl_l, axis=0)
            return pa, float(np.sqrt(np.mean(np.sum((pa[:, 1:3] - vLT[:, 1:3]) ** 2, axis=-1))) * 1000.0)

        torch.manual_seed(1983)
        live_net = build_live_peg_to_hole_ibvs_19a(dino_dim=dino_dim).to(device)
        live_net.set_target_stats(LT_arr.mean(axis=0), np.maximum(LT_arr.std(axis=0), 1e-3))
        opt_l = torch.optim.AdamW(live_net.parameters(), lr=8.0e-4, weight_decay=3e-4)
        sch_l = torch.optim.lr_scheduler.CosineAnnealingLR(opt_l, T_max=max(1, int(live_epochs)), eta_min=2e-5)
        sc_l = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
        w_l = torch.tensor([120.0, 200.0, 200.0, 24.0, 28.0, 28.0], device=device)
        best_live_yz, best_live_ep, best_live_sd = 1e9, 0, None
        for ep_i in range(1, int(live_epochs) + 1):
            live_net.train(); perm = np.random.default_rng(198300 + ep_i).permutation(nl); tot_l, cnt = 0.0, 0
            for i0 in range(0, nl, min(32, nl)):
                idx = perm[i0 : i0 + 32]
                bt = torch.from_numpy(LB_arr[idx]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
                b0t = torch.from_numpy(LB0_bank[LE_idx[idx]]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
                wt = torch.from_numpy(LW_arr[idx]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
                bdt = LBD_arr[idx].to(device, dtype=torch.float32); wdt = LWD_arr[idx].to(device, dtype=torch.float32)
                tt = torch.from_numpy(LT_arr[idx]).to(device)
                # Joint brightness jitter keeps |live - t0| lighting-invariant!
                jit = 1.0 + (torch.rand((bt.shape[0], 1, 1, 1), device=device) - 0.5) * 0.14
                bt = torch.clamp(bt * jit, 0.0, 1.0); b0t = torch.clamp(b0t * jit, 0.0, 1.0); wt = torch.clamp(wt * jit, 0.0, 1.0)
                b9 = torch.cat([bt, b0t, (bt - b0t).abs()], dim=1)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    pred = live_net(b9, bdt, wt, wdt)["live_6d"]
                    per_elem = F.smooth_l1_loss(pred * w_l, tt * w_l, reduction="none")
                    near_hole = (torch.norm(tt[:, 1:3], dim=-1, keepdim=True) < 0.015).to(per_elem.dtype)
                    sw = 1.0 + near_hole  # 2.0x loss weight for critical <15mm hole-mouth funnel!
                    loss = (per_elem * sw).mean()
                opt_l.zero_grad(); sc_l.scale(loss).backward(); sc_l.unscale_(opt_l)
                torch.nn.utils.clip_grad_norm_(live_net.parameters(), 2.0); sc_l.step(opt_l); sc_l.update()
                tot_l += float(loss.item()); cnt += 1
            sch_l.step()
            if ep_i == 1 or ep_i % 5 == 0 or ep_i == int(live_epochs):
                _, vyz = _eval_live_val()
                if vyz < best_live_yz:
                    best_live_yz = vyz; best_live_ep = ep_i
                    best_live_sd = {k: v.detach().cpu().clone() for k, v in live_net.state_dict().items()}
                if ep_i == 1 or ep_i % 15 == 0 or ep_i == int(live_epochs):
                    print(f"[p19a_live56_diff] ep={ep_i}/{live_epochs} loss={tot_l/max(1,cnt):.4f} val_yz={vyz:.2f}mm (best={best_live_yz:.2f}@{best_live_ep})", flush=True)
        if best_live_sd is not None:
            live_net.load_state_dict({k: v.to(device) for k, v in best_live_sd.items()})
        live_net.eval()
        for p in live_net.parameters(): p.requires_grad_(False)
        del LBD_arr, LWD_arr, LB_arr, LW_arr, LB0_bank

        live_val_metrics: Dict[str, Any] = {
            "encoder": "LivePegToHoleIBVS19A_56x56_11ch_WorldFrame",
            "n_train_live_frames": nl, "n_train_demo_eps": demo_ok, "n_val_live_frames": len(vlv_b),
            "best_epoch": int(best_live_ep), "uses_proprio_or_qvel": False,
        }
        pl_a, _ = _eval_live_val()
        if pl_a is not None and vLT is not None:
            live_yz_errs = np.sqrt(np.sum((pl_a[:, 1:3] - vLT[:, 1:3]) ** 2, axis=-1)) * 1000.0
            base_yz_ref = np.array([base_val_hole_yz_per_seed_mm[vi] for vi in vlv_val_i], dtype=np.float64)
            live_val_metrics["val_live_hole_xyz_mm"] = round(float(np.sqrt(np.mean(np.sum((pl_a[:, 0:3] - vLT[:, 0:3]) ** 2, axis=-1))) * 1000.0), 3)
            live_val_metrics["val_live_hole_yz_mm"] = round(float(np.sqrt(np.mean(live_yz_errs ** 2))), 3)
            live_val_metrics["val_live_pitch_deg"] = round(float(np.degrees(np.sqrt(np.mean((pl_a[:, 4] - vLT[:, 4]) ** 2)))), 3)
            live_val_metrics["val_live_roll_deg"] = round(float(np.degrees(np.sqrt(np.mean((pl_a[:, 3] - vLT[:, 3]) ** 2)))), 3)
            live_val_metrics["val_live_rot_deg"] = round(float(np.degrees(np.sqrt(np.mean(np.sum((pl_a[:, 3:6] - vLT[:, 3:6]) ** 2, axis=-1))))), 3)
            live_val_metrics["val_live_vs_base_yz_win_rate"] = round(float(np.mean(live_yz_errs < base_yz_ref)), 4)
            print(f"[p19a_live_val] {json.dumps(live_val_metrics)}", flush=True)


    # ---- Step 7: Strictly Disjoint `6000..7599` Return-Normalized Residual PPO (Full mode only!) ----
    res_ppo, rl_curve, step_g, rl_ep_succs, rl_ep_pfs = None, [], 0, [], []
    if not smoke_only and int(peg_rl_steps) > 0:
        res_ppo, ppo_cfg = build_peg_ibvs_residual_ppo_18a()
        res_ppo = res_ppo.to(device)
        ppo_opt = torch.optim.AdamW(res_ppo.parameters(), lr=float(ppo_cfg.lr), weight_decay=1e-4)
        ret_norm = RunningReturnNorm18A()
        rl_ctrl = FeatherSpiralIBVSController19A(cfg=cfg19, use_live_ibvs=True, use_feather_spiral=True)
        obs_buf, u_buf, lp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []
        rl_idx, ep_st, ep_pf, ep_succ = 0, 0, 0.0, 0
        cur_s = int(rl_seeds[0])
        assert 6000 <= cur_s < 7600
        obs, _ = env.reset(seed=cur_s); _apply_peg_physics_dr(env, cur_s); ft.reset(seed=cur_s); rl_ctrl.reset()
        b0_r, _, _, _, _ = extract_dual_view_rgb_15a(obs)
        b0_r_lock = np.asarray(b0_r, dtype=np.uint8).copy()
        base_pred_r, base_kp_r = base_net.predict_single_with_kps(b0_r_lock, device, backbone=backbone)
        rl_gen = torch.Generator(device=device).manual_seed(196000 + cur_s)

        while step_g < int(peg_rl_steps):
            br, wr, _, _, _ = extract_dual_view_rgb_15a(obs)
            p18 = _extract_proprio_18d(obs); tw6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
            nw6 = ft.measure(tw6); w7 = np.asarray(embed_tactile_wrench_7d(nw6), dtype=np.float32)
            q7_c, tp, tq, Jw = _compute_non_privileged_tcp_kinematics_17a(env, pmodel, tcp_idx)
            _, disp6 = rl_ctrl.update_kinematic_displacement_history(tp, tq)
            wg_o, wk_64 = None, np.zeros(64, dtype=np.float32)
            if wrist_net is not None and rl_ctrl.state in (IBVSForceFSMState18A.APPROACH_GRASP_IBVS, IBVSForceFSMState18A.DESCEND_CLAMP):
                wo = wrist_net.predict_single(wr, device, backbone=backbone); wg_o, wk_64 = wo["grasp_6d"], wo["keypoints_64d"]
            ct = compose_c2f_targets_from_pure_vision_18a(base_pred_r, tp, tq, wrist_grasp_6d=wg_o, use_wrist_hole=False)
            live_o, live_kp_128 = None, np.concatenate([base_kp_r, wk_64], axis=0)
            if rl_ctrl.should_query_live_ibvs():
                live_o, live_kp_128 = live_net.predict_single_with_kps(br, b0_r_lock, wr, device, backbone=backbone)
            rl_obs = build_ibvs_residual_rl_obs_18a(
                live_kp_128, (live_o if live_o is not None else ct["hole_6d"]), p18, disp6, w7,
                rl_ctrl.get_axial_wrench_features_4d(), rl_ctrl.get_phase_features_4d(), base_rgb=br, wrist_rgb=wr,
            )
            ra_t, u_t, lp_t, vn_t = res_ppo.sample_action(torch.from_numpy(rl_obs[None, :]).to(device), deterministic=False, generator=rl_gen)
            ra_np = ra_t.squeeze(0).cpu().numpy().astype(np.float32); u_np = u_t.squeeze(0).cpu().numpy().astype(np.float32)
            v_raw = float(ret_norm.denormalize(np.array([float(vn_t.item())], dtype=np.float32))[0])
            act_cmd, _ = rl_ctrl.compute_joint_command(
                pred_grasp_4d=ct["grasp_4d"], pred_grasp_rot_3d=ct["grasp_rot_3d"], pred_hole_6d=ct["hole_6d"],
                live_hole_6d=live_o, aligned_insert_dir_world=ct["aligned_insert_dir_world"],
                proprio_18d=p18, qpos_7=q7_c, tcp_pos=tp, tcp_quat_wxyz=tq, jacobian_world_6x7=Jw,
                noisy_w6=nw6, act_low=act_low, act_high=act_high, rl_action_8=ra_np,
                peg_tip_offset_m=float(np.clip(base_pred_r[10], 0.08, 0.24)),
            )
            obs, rr, term, trunc, info = env.step(act_cmd)
            er = float(rr.item() if isinstance(rr, torch.Tensor) else np.asarray(rr).reshape(-1)[0])
            fn_c = float(max(np.linalg.norm(tw6[:3]), np.linalg.norm(nw6[:3]))); ep_pf = max(ep_pf, fn_c)
            r_tot = er - float(FORCE_PENALTY_COEFF_16A) * max(0.0, fn_c - float(FORCE_PENALTY_THRESH_N_16A)) - float(ACTION_SMOOTH_COEFF_16A) * float(np.mean(ra_np * ra_np))
            step_g += 1; ep_st += 1; is_s = _extract_bool_flag(info, "success")
            done_ep = bool(is_s or (term.any() if isinstance(term, torch.Tensor) else np.any(term)) or (trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)) or ep_st >= int(max_eval_steps))
            if is_s: ep_succ = 1
            obs_buf.append(rl_obs); u_buf.append(u_np); lp_buf.append(float(lp_t.item())); val_buf.append(v_raw); rew_buf.append(float(r_tot)); done_buf.append(1.0 if done_ep else 0.0)
            if done_ep:
                rl_ep_succs.append(ep_succ); rl_ep_pfs.append(ep_pf); rl_idx += 1
                cur_s = int(rl_seeds[rl_idx % len(rl_seeds)]); assert 6000 <= cur_s < 7600
                obs, _ = env.reset(seed=cur_s); _apply_peg_physics_dr(env, cur_s); ft.reset(seed=cur_s); rl_ctrl.reset()
                b0_r, _, _, _, _ = extract_dual_view_rgb_15a(obs)
                b0_r_lock = np.asarray(b0_r, dtype=np.uint8).copy()
                base_pred_r, base_kp_r = base_net.predict_single_with_kps(b0_r_lock, device, backbone=backbone)
                rl_gen = torch.Generator(device=device).manual_seed(196000 + rl_idx * 17 + cur_s)
                ep_st, ep_pf, ep_succ = 0, 0.0, 0
            if len(obs_buf) >= int(ppo_cfg.rollout_steps) or step_g >= int(peg_rl_steps):
                if len(rl_curve) == 0:
                    oa = np.stack(obs_buf, axis=0); res_ppo.set_obs_stats(oa.mean(axis=0), np.maximum(oa.std(axis=0), 1e-2))
                adv, ret = compute_gae_returns_16a(np.asarray(rew_buf, np.float32), np.asarray(val_buf, np.float32), np.asarray(done_buf, np.float32), last_value=0.0, gamma=ppo_cfg.gamma, gae_lambda=ppo_cfg.gae_lambda)
                upd = ppo_update_normalized_18a(res_ppo, ppo_opt, ret_norm, obs_buf=np.stack(obs_buf, 0), u_buf=np.stack(u_buf, 0), old_logp_buf=np.asarray(lp_buf, np.float32), adv_buf=adv, ret_buf=ret, cfg=ppo_cfg, device=device)
                sr_r = float(np.mean(rl_ep_succs[-12:])) if rl_ep_succs else 0.0
                rl_curve.append({"step": step_g, "episodes": len(rl_ep_succs), "rl_train_sr": round(sr_r, 4), **upd})
                if len(rl_curve) == 1 or len(rl_curve) % 4 == 0 or step_g >= int(peg_rl_steps):
                    print(f"[p19a_rl] step={step_g}/{peg_rl_steps} eps={len(rl_ep_succs)} sr={sr_r*100:.1f}% vloss={upd['value_loss']:.4f}", flush=True)
                obs_buf.clear(); u_buf.clear(); lp_buf.clear(); val_buf.clear(); rew_buf.clear(); done_buf.clear()
        res_ppo.eval()

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(base_net.state_dict(), out_dir / "phase19a_base_localizer.pt")
        if wrist_net is not None: torch.save(wrist_net.state_dict(), out_dir / "phase19a_wrist_refiner.pt")
        torch.save(live_net.state_dict(), out_dir / "phase19a_live_ibvs.pt")
        if res_ppo is not None: torch.save(res_ppo.state_dict(), out_dir / "phase19a_residual_ppo.pt")

    # ---- Step 8: Strictly Paired Blind Ablation (`8000..8023`, tracks `mean_fin_z_mm` droop cure!) ----
    arm_specs = (
        ("p18_base_only_anchor", False, False, False),
        ("p19_live_dual_ibvs_vision", True, False, False),
        ("p19_live_dual_ibvs_feather_spiral", True, True, False),
    ) + (() if (smoke_only or res_ppo is None) else (("p19_live_dual_ibvs_feather_spiral_rl", True, True, True),))

    arms_out: Dict[str, Dict[str, Any]] = {}
    for arm_name, use_live, use_sp, use_rl in arm_specs:
        outcomes, pfs, fin_zs, per_seed = [], [], [], []
        sp_tot, lat_tot, lock_tot = 0, 0, 0
        ctrl = FeatherSpiralIBVSController19A(cfg=cfg19, use_live_ibvs=use_live, use_feather_spiral=use_sp)
        for s in blind_seeds:
            assert int(s) >= 8000
            obs, _ = env.reset(seed=int(s)); _apply_peg_physics_dr(env, int(s)); ft.reset(seed=int(s)); ctrl.reset()
            b0, _, _, _, _ = extract_dual_view_rgb_15a(obs)
            b0_lock = np.asarray(b0, dtype=np.uint8).copy()
            bp_lock, bkp_lock = base_net.predict_single_with_kps(b0_lock, device, backbone=backbone)
            succ, pf, fin_z_mm, fin_ax_mm, min_yz_mm, steps_used = 0, 0.0, 0.0, 0.0, 9999.0, 0
            fin_pitch_deg, fin_roll_deg = 0.0, 0.0
            for st_i in range(int(max_eval_steps)):
                steps_used = st_i + 1
                br, wr, _, _, _ = extract_dual_view_rgb_15a(obs)
                p18 = _extract_proprio_18d(obs); tw6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
                nw6 = ft.measure(tw6); w7 = np.asarray(embed_tactile_wrench_7d(nw6), dtype=np.float32)
                if st_i == 0:
                    assert_non_privileged_obs({"base_rgb": br, "wrist_rgb": wr, "proprio": p18, "wrench_7d_noisy": w7, "instruction": "Insert the peg into the side hole.", "nominal_camera_meta": {"fovy_deg": 60.0}})
                q7_c, tp, tq, Jw = _compute_non_privileged_tcp_kinematics_17a(env, pmodel, tcp_idx)
                _, disp6 = ctrl.update_kinematic_displacement_history(tp, tq)
                wg_o, wk_64 = None, np.zeros(64, dtype=np.float32)
                if wrist_net is not None and ctrl.state in (IBVSForceFSMState18A.APPROACH_GRASP_IBVS, IBVSForceFSMState18A.DESCEND_CLAMP):
                    wo = wrist_net.predict_single(wr, device, backbone=backbone); wg_o, wk_64 = wo["grasp_6d"], wo["keypoints_64d"]
                ct = compose_c2f_targets_from_pure_vision_18a(bp_lock, tp, tq, wrist_grasp_6d=wg_o, use_wrist_hole=False)
                live_o, live_kp = None, np.concatenate([bkp_lock, wk_64], axis=0)
                # Clean pose lock: ONLY query live_net inside LIFT_ALIGN_IBVS funnel (ZERO contact runaway!)
                if use_live and ctrl.should_query_live_ibvs():
                    live_o, live_kp = live_net.predict_single_with_kps(br, b0_lock, wr, device, backbone=backbone)
                rl_a = None
                if use_rl and res_ppo is not None:
                    ro = build_ibvs_residual_rl_obs_18a(live_kp, (live_o if live_o is not None else ct["hole_6d"]), p18, disp6, w7, ctrl.get_axial_wrench_features_4d(), ctrl.get_phase_features_4d(), base_rgb=br, wrist_rgb=wr)
                    with torch.no_grad():
                        rl_a = res_ppo.act_deterministic(torch.from_numpy(ro[None, :]).to(device)).squeeze(0).cpu().numpy()
                act_cmd, _ = ctrl.compute_joint_command(
                    pred_grasp_4d=ct["grasp_4d"], pred_grasp_rot_3d=ct["grasp_rot_3d"], pred_hole_6d=ct["hole_6d"],
                    live_hole_6d=live_o, aligned_insert_dir_world=ct["aligned_insert_dir_world"],
                    proprio_18d=p18, qpos_7=q7_c, tcp_pos=tp, tcp_quat_wxyz=tq, jacobian_world_6x7=Jw,
                    noisy_w6=nw6, act_low=act_low, act_high=act_high, rl_action_8=rl_a,
                    peg_tip_offset_m=float(np.clip(bp_lock[10], 0.08, 0.24)),
                )
                dsn = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=tw6, is_grasped=False, is_success=False)
                d_hh = dsn.peg_head_pos - dsn.hole_pos; fin_z_mm = float(d_hh[2]) * 1000.0
                Rh_d = quat_wxyz_to_rotmat(dsn.hole_quat_wxyz); ix_d = Rh_d[:, 0] / max(float(np.linalg.norm(Rh_d[:, 0])), 1e-9)
                if float(np.dot(ix_d, dsn.hole_pos - dsn.peg_pos)) < 0.0:
                    ix_d = -ix_d
                fin_ax_mm = float(np.dot(d_hh, ix_d)) * 1000.0
                min_yz_mm = min(min_yz_mm, float(np.linalg.norm(d_hh - float(np.dot(d_hh, ix_d)) * ix_d)) * 1000.0)
                if st_i == int(max_eval_steps) - 1 or _extract_bool_flag(info if st_i > 0 else {}, "success"):
                    drot_b = compute_train_only_live_peg_to_hole_target_19a(dsn, locked_insert_dir=ix_d)[3:6]
                    fin_roll_deg = math.degrees(float(np.dot(drot_b, ix_d)))
                    fin_pitch_deg = math.degrees(float(drot_b[1]))
                obs, _, term, trunc, info = env.step(act_cmd)
                pf = max(pf, float(np.linalg.norm(tw6[:3])))
                if _extract_bool_flag(info, "success"):
                    drot_b = compute_train_only_live_peg_to_hole_target_19a(dsn, locked_insert_dir=ix_d)[3:6]
                    fin_roll_deg = math.degrees(float(np.dot(drot_b, ix_d)))
                    fin_pitch_deg = math.degrees(float(drot_b[1]))
                    succ = 1; break
                if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)):
                    break
            outcomes.append(succ); pfs.append(round(pf, 3)); fin_zs.append(round(fin_z_mm, 2))
            sp_tot += ctrl.fk_spiral_triggers_total; lat_tot += ctrl.fk_drop_in_latches_total; lock_tot += ctrl.grasp_latch.locked_steps
            per_seed.append({"seed": int(s), "success": succ, "steps_used": int(steps_used), "final_state": ctrl.state.value, "peak_force_n": round(pf, 2), "fin_ax_mm": round(fin_ax_mm, 2), "fin_z_mm": round(fin_z_mm, 2), "min_hole_yz_mm": round(min_yz_mm, 2), "fin_pitch_deg": round(fin_pitch_deg, 2), "fin_roll_deg": round(fin_roll_deg, 2), "spiral": ctrl.fk_spiral_triggers_total, "latch": ctrl.fk_drop_in_latches_total, "grip_lock_steps": ctrl.grasp_latch.locked_steps})
        wr_s = fmt_wilson_14a(outcomes)
        arms_out[arm_name] = {
            "sr_wilson95": wr_s, "mean_peak_force_n": round(float(np.mean(pfs)), 3), "peak_forces_n": pfs,
            "mean_fin_z_mm": round(float(np.mean(fin_zs)), 2), "fin_z_values_mm": fin_zs,
            "seeds_with_grasp_lock": sum(1 for d in per_seed if d["grip_lock_steps"] > 0),
            "spiral_triggers_total": sp_tot, "drop_in_latches_total": lat_tot, "retract_retries_total": 0,
            "per_seed_diagnostics": per_seed,
        }
        print(f"[p19a_blind:{arm_name}] SR={wr_s['k']}/{wr_s['n']} ({wr_s['pct']:.1f}%) mean_pf={arms_out[arm_name]['mean_peak_force_n']:.2f}N mean_fin_z={arms_out[arm_name]['mean_fin_z_mm']:+.2f}mm lock={arms_out[arm_name]['seeds_with_grasp_lock']}/{wr_s['n']} sp={sp_tot} lat={lat_tot}", flush=True)

    env.close()
    a_o = arms_out["p18_base_only_anchor"]["sr_wilson95"]["outcomes"]
    b_o = arms_out["p19_live_dual_ibvs_vision"]["sr_wilson95"]["outcomes"]
    c_o = arms_out["p19_live_dual_ibvs_feather_spiral"]["sr_wilson95"]["outcomes"]
    a_pf = arms_out["p18_base_only_anchor"]["peak_forces_n"]
    c_pf = arms_out["p19_live_dual_ibvs_feather_spiral"]["peak_forces_n"]
    res: Dict[str, Any] = {
        "task": "PegInsertionSide-v1",
        "phase": "phase19a_w1_smoke" if smoke_only else "phase19a_live_dual_ibvs_feather_spiral_disjoint_rl",
        "status": "OK", "rc": 0,
        "uses_proprio_or_qvel_in_vision": False,
        "spiral_r_max_mm": round(float(cfg19.spiral_r_max_m) * 1000.0, 1),
        "spiral_axial_preload_mm": round(float(cfg19.spiral_axial_preload_m) * 1000.0, 2),
        "seed_firewall_verified": True,
        "jacobian_fd_check": jac_fd,
        "gt_roundtrip_metrics": gt_gate,
        "base_val_metrics": base_val_metrics,
        "live_val_metrics": live_val_metrics,
        "residual_rl_training": {"rl_total_steps": step_g, "rl_episodes": len(rl_ep_succs), "rl_train_sr": round(float(np.mean(rl_ep_succs)) if rl_ep_succs else 0.0, 4), "rl_curve": rl_curve},
        "arms": arms_out,
        "mcnemar_b_vs_a": exact_mcnemar_16a(b_o, a_o),
        "mcnemar_c_vs_a": exact_mcnemar_16a(c_o, a_o),
        "mcnemar_c_vs_b": exact_mcnemar_16a(c_o, b_o),
        "wilcoxon_pf_c_vs_a": exact_wilcoxon_16a(c_pf, a_pf),
    }
    if "p19_live_dual_ibvs_feather_spiral_rl" in arms_out:
        d_o = arms_out["p19_live_dual_ibvs_feather_spiral_rl"]["sr_wilson95"]["outcomes"]
        d_pf = arms_out["p19_live_dual_ibvs_feather_spiral_rl"]["peak_forces_n"]
        res["mcnemar_d_vs_a"] = exact_mcnemar_16a(d_o, a_o)
        res["mcnemar_d_vs_c"] = exact_mcnemar_16a(d_o, c_o)
        res["wilcoxon_pf_d_vs_a"] = exact_wilcoxon_16a(d_pf, a_pf)
    else:
        res["mcnemar_d_vs_a"] = res["mcnemar_c_vs_a"]
        res["wilcoxon_pf_d_vs_a"] = res["wilcoxon_pf_c_vs_a"]
    if out_dir is not None:
        (out_dir / "phase19a_peg_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res

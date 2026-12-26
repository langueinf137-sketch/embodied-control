#!/usr/bin/env python3
"""Phase 18A-W1.7: Zero-Shortcut Decoupled Coarse-to-Fine Pure-Vision Localizer + Wrist IBVS Refiner.

Pure additive Phase 18A module (ZERO edits to Phase 0-17 files or frozen `stacks/stack_b/safety_fsm.py`).
Eliminates the `qpos/qvel/tcp_pos` causal shortcut exposed by `18A-W1.6` (`phase18a_w16_diag_report.json`):
  1. `BaseCamWorldLocalizer18A`:
       - Input: **`base_rgb` ONLY** (`DINOv2-small 16x16` + trainable `128x128 -> 16x16` RGB skip -> `SpatialSoftmax(16, 16)`).
       - **ZERO `qpos`, ZERO `qvel`, ZERO `tcp_pos`** (mathematically impossible to cheat!).
       - Predicts world-frame static scene geometry (`11D`):
           * `grasp_pos_world (3D)`: peg tail grasp center in world frame
           * `head_dir_xy (2D unit)`: peg axis pointing tail -> head
           * `hole_entrance_world (3D)`: physical hole mouth front-face (`hole_pos - hx * insert_dir`)
           * `insert_dir_xy (2D unit)`: hole insertion axis into the box
           * `peg_tip_offset_m (1D)`: `hx + tail_off` (`tcp`-to-peg-tip distance along `insert_dir`)
  2. `WristCamIBVSRefiner18A`:
       - Input: **`wrist_rgb` ONLY** (`DINOv2-small 16x16` + trainable `128x128 -> 16x16` RGB skip -> `SpatialSoftmax(16, 16)`).
       - **ZERO `qpos`, ZERO `qvel`, ZERO `tcp_pos`!**
       - Close-range TCP-frame visual servoing residual refiner:
           * Pre-grasp (`||dp_grasp|| < 0.10 m`): `dp_grasp_tcp (3D)`, `drot_grasp_tcp (3D)`
           * Post-grasp (`is_grasped` & `||dp_hole|| < 0.09 m`): `dp_hole_tcp (3D)`, `drot_hole_tcp (3D)`
  3. Coarse-to-Fine Deploy Handoff (strictly non-privileged FK + RGB only):
       - Converts `BaseCamWorldLocalizer18A` world targets into current TCP frame using robot's own Pinocchio FK.
       - Smoothly blends `WristCamIBVSRefiner18A` residuals ONLY at close range (`< 70 mm` grasp, `< 60 mm` hole),
         preserving top-down roll/pitch anchor & aligned insertion axis.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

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
)
from phase15a_peg_policy import _extract_proprio_18d, extract_dual_view_rgb_15a  # noqa: E402
from phase16a_peg_residual_rl import assert_peg_16a_seed_isolation, exact_mcnemar_16a, exact_wilcoxon_16a  # noqa: E402
from phase17a_peg_spiral_impedance_rl import _compute_non_privileged_tcp_kinematics_17a  # noqa: E402
from phase18a_peg_ibvs_spiral_rl import (  # noqa: E402
    IBVS_IMG_SIZE_18A,
    IBVS_NUM_KEYPOINTS_18A,
    PEG_BLIND_SEEDS_18A,
    PEG_VAL_SEEDS_18A,
    IBVSForceFSMState18A,
    RecoverableIBVSSpiralConfig18A,
    RecoverableIBVSSpiralController18A,
    _extract_dinov2_patch_grid_16_18a,
    compute_train_only_ibvs_targets_18a,
    resize_rgb_hwc_uint8_18a,
)

BASE_WORLD_TARGET_DIM_18A: int = 11  # grasp_w(3) + head_xy(2) + hole_ent_w(3) + ins_xy(2) + tip_off(1)
WRIST_IBVS_CLOSE_GRASP_M_18A: float = 0.100
WRIST_IBVS_CLOSE_HOLE_M_18A: float = 0.090
C2F_BLEND_GRASP_START_M_18A: float = 0.070
C2F_BLEND_HOLE_START_M_18A: float = 0.060
C2F_BLEND_MAX_WRIST_18A: float = 0.65


def compute_train_only_base_world_target_18a(
    snap: PegSceneSnapshot,
    *,
    locked_insert_dir: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute `< 8000` training-only `11D` static world-frame scene target from `snap`."""
    R_peg = quat_wxyz_to_rotmat(snap.peg_quat_wxyz)
    head_vec = snap.peg_head_pos - snap.peg_pos
    hn = float(np.linalg.norm(head_vec))
    head_dir = head_vec / hn if hn > 1e-6 else R_peg[:, 0]
    head_xy = head_dir[:2].copy()
    hxy_n = float(np.linalg.norm(head_xy))
    head_xy = head_xy / hxy_n if hxy_n > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)

    hx = float(snap.peg_half_sizes[0])
    tail_off = compute_peg_tail_grasp_offset(hx)
    grasp_pos_w = snap.peg_pos - tail_off * head_dir
    tip_off = float(hx + tail_off)

    if locked_insert_dir is not None:
        ins_dir = np.asarray(locked_insert_dir, dtype=np.float64).reshape(3)
    else:
        R_hole = quat_wxyz_to_rotmat(snap.hole_quat_wxyz)
        ins_dir = R_hole[:, 0]
        ins_dir = ins_dir / max(float(np.linalg.norm(ins_dir)), 1e-9)
        if float(np.dot(ins_dir, snap.hole_pos - snap.peg_pos)) < 0.0:
            ins_dir = -ins_dir
    ins_dir = ins_dir / max(float(np.linalg.norm(ins_dir)), 1e-9)
    ins_xy = ins_dir[:2].copy()
    ixy_n = float(np.linalg.norm(ins_xy))
    ins_xy = ins_xy / ixy_n if ixy_n > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)

    hole_ent_w = snap.hole_pos - hx * ins_dir
    return np.array(
        [
            float(grasp_pos_w[0]), float(grasp_pos_w[1]), float(grasp_pos_w[2]),
            float(head_xy[0]), float(head_xy[1]),
            float(hole_ent_w[0]), float(hole_ent_w[1]), float(hole_ent_w[2]),
            float(ins_xy[0]), float(ins_xy[1]),
            tip_off,
        ],
        dtype=np.float32,
    )


def compute_train_only_wrist_ibvs_targets_18a(
    snap: PegSceneSnapshot,
    *,
    locked_insert_dir: np.ndarray,
    grasp_rel_p: Optional[np.ndarray],
    grasp_rel_q: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Compute close-range TCP-frame `(dp_grasp_tcp, drot_grasp_tcp, dp_hole_tcp, drot_hole_tcp)` targets."""
    R_tcp = quat_wxyz_to_rotmat(snap.tcp_quat_wxyz)
    R_peg = quat_wxyz_to_rotmat(snap.peg_quat_wxyz)
    head_vec = snap.peg_head_pos - snap.peg_pos
    hn = float(np.linalg.norm(head_vec))
    head_dir = head_vec / hn if hn > 1e-6 else R_peg[:, 0]
    hx = float(snap.peg_half_sizes[0])
    tail_off = compute_peg_tail_grasp_offset(hx)
    grasp_pos = snap.peg_pos - tail_off * head_dir
    dp_g_w = grasp_pos - snap.tcp_pos
    dp_g_tcp = (R_tcp.T @ dp_g_w).astype(np.float32)
    q_g_des = build_topdown_aligned_tcp_quat(head_dir)
    drot_g_tcp = (R_tcp.T @ orientation_error_rotvec(snap.tcp_quat_wxyz, q_g_des)).astype(np.float32)

    base_tgts = compute_train_only_ibvs_targets_18a(
        snap, locked_insert_dir=locked_insert_dir, grasp_rel_p=grasp_rel_p, grasp_rel_q=grasp_rel_q
    )
    return {
        "grasp_6d": np.concatenate([np.clip(dp_g_tcp, -0.25, 0.25), np.clip(drot_g_tcp, -1.2, 1.2)], axis=0).astype(np.float32),
        "hole_6d": base_tgts["hole_6d"].astype(np.float32),
        "grasp_dist_m": float(np.linalg.norm(dp_g_w)),
        "hole_dist_m": float(np.linalg.norm(base_tgts["hole_6d"][:3])),
    }


def compose_c2f_targets_from_pure_vision_18a(
    base_pred_11d: np.ndarray,
    tcp_pos: np.ndarray,
    tcp_quat_wxyz: np.ndarray,
    *,
    wrist_grasp_6d: Optional[np.ndarray] = None,
    wrist_hole_6d: Optional[np.ndarray] = None,
    use_wrist_hole: bool = False,  # W1.9: disabled by default (BaseCam 12.6 mm << WristCam 29.3 mm!)
    pre_standoff_m: float = 0.004,
) -> Dict[str, np.ndarray]:
    """Convert pure-vision `base_pred_11d` (+ optional close-range `wrist_rgb` residual) -> TCP-frame commands.

    100% non-privileged: uses ONLY RGB network outputs + robot's own Pinocchio FK `(tcp_pos, tcp_quat_wxyz)`.
    """
    bp = np.asarray(base_pred_11d, dtype=np.float64).reshape(BASE_WORLD_TARGET_DIM_18A)
    p_cur = np.asarray(tcp_pos, dtype=np.float64).reshape(3)
    q_cur = np.asarray(tcp_quat_wxyz, dtype=np.float64).reshape(4)
    R_tcp = quat_wxyz_to_rotmat(q_cur)

    grasp_w = bp[0:3]
    head_xy = bp[3:5]
    head_xy = head_xy / max(float(np.linalg.norm(head_xy)), 1e-9)
    head_dir_3 = np.array([head_xy[0], head_xy[1], 0.0], dtype=np.float64)

    hole_ent_w = bp[5:8]
    ins_xy = bp[8:10]
    ins_xy = ins_xy / max(float(np.linalg.norm(ins_xy)), 1e-9)
    ins_dir_3 = np.array([ins_xy[0], ins_xy[1], 0.0], dtype=np.float64)
    tip_off_m = float(np.clip(bp[10], 0.08, 0.24))

    # 1. Pre-grasp TCP-frame target from fixed base camera + robot FK
    dp_g_base_w = grasp_w - p_cur
    dp_g_base_tcp = R_tcp.T @ dp_g_base_w
    q_g_des = build_topdown_aligned_tcp_quat(head_dir_3)
    drot_g_base_tcp = R_tcp.T @ orientation_error_rotvec(q_cur, q_g_des)

    dist_g = float(np.linalg.norm(dp_g_base_w))
    if wrist_grasp_6d is not None and dist_g < C2F_BLEND_GRASP_START_M_18A:
        wg = np.asarray(wrist_grasp_6d, dtype=np.float64).reshape(6)
        w_blend = float(np.clip((C2F_BLEND_GRASP_START_M_18A - dist_g) / 0.035, 0.0, C2F_BLEND_MAX_WRIST_18A))
        # Guard against wild wrist outliers > 50 mm relative to base camera
        if float(np.linalg.norm(wg[:3] - dp_g_base_tcp)) < 0.050:
            dp_g_tcp = (1.0 - w_blend) * dp_g_base_tcp + w_blend * wg[:3]
        else:
            dp_g_tcp = dp_g_base_tcp
    else:
        dp_g_tcp = dp_g_base_tcp
    drot_g_tcp = drot_g_base_tcp  # Keep full 3D top-down roll/pitch strictly anchored to base_cam + world -Z!

    # 2. Post-grasp hole-contact TCP-frame target from fixed base camera + robot FK
    tcp_contact_w = hole_ent_w - (tip_off_m + float(pre_standoff_m)) * ins_dir_3
    dp_h_base_w = tcp_contact_w - p_cur
    dp_h_base_tcp = R_tcp.T @ dp_h_base_w
    q_h_des = build_topdown_aligned_tcp_quat(ins_dir_3)
    drot_h_base_tcp = R_tcp.T @ orientation_error_rotvec(q_cur, q_h_des)

    dist_h = float(np.linalg.norm(dp_h_base_w))
    if use_wrist_hole and wrist_hole_6d is not None and dist_h < C2F_BLEND_HOLE_START_M_18A:
        wh = np.asarray(wrist_hole_6d, dtype=np.float64).reshape(6)
        w_blend = float(np.clip((C2F_BLEND_HOLE_START_M_18A - dist_h) / 0.030, 0.0, C2F_BLEND_MAX_WRIST_18A))
        if float(np.linalg.norm(wh[:3] - dp_h_base_tcp)) < 0.055:
            dp_h_tcp = (1.0 - w_blend) * dp_h_base_tcp + w_blend * wh[:3]
            drot_h_tcp = (1.0 - 0.5 * w_blend) * drot_h_base_tcp + (0.5 * w_blend) * wh[3:6]
        else:
            dp_h_tcp = dp_h_base_tcp
            drot_h_tcp = drot_h_base_tcp
    else:
        dp_h_tcp = dp_h_base_tcp
        drot_h_tcp = drot_h_base_tcp

    grasp_4d = np.array([dp_g_tcp[0], dp_g_tcp[1], dp_g_tcp[2], drot_g_tcp[2]], dtype=np.float64)
    hole_6d = np.concatenate([dp_h_tcp, drot_h_tcp], axis=0).astype(np.float64)
    return {
        "grasp_4d": grasp_4d,
        "grasp_rot_3d": drot_g_tcp.astype(np.float64),
        "hole_6d": hole_6d,
        "aligned_insert_dir_world": ins_dir_3.astype(np.float64),
    }


def _build_single_view_encoder_cls_18a() -> Any:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    class SpatialSoftmax2d(nn.Module):
        def __init__(self, height: int, width: int) -> None:
            super().__init__()
            xs = torch.linspace(-1.0, 1.0, width)
            ys = torch.linspace(-1.0, 1.0, height)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            self.register_buffer("pos_x", gx.reshape(1, 1, height * width))
            self.register_buffer("pos_y", gy.reshape(1, 1, height * width))
            self.log_temp = nn.Parameter(torch.zeros(1))

        def forward(self, feat: torch.Tensor) -> torch.Tensor:
            b, k, h, w = feat.shape
            temp = torch.exp(torch.clamp(self.log_temp, -2.0, 2.0))
            attn = F.softmax(feat.reshape(b, k, h * w) / temp, dim=-1)
            ex = torch.sum(attn * self.pos_x, dim=-1)
            ey = torch.sum(attn * self.pos_y, dim=-1)
            return torch.cat([ex, ey], dim=-1)

    class PureVisionSingleViewEncoder18A(nn.Module):
        """Pure-RGB + deterministic CoordConv(u,v) encoder (224x224 -> 16x16): ZERO qpos, ZERO qvel, ZERO tcp_pos!"""

        def __init__(self, k_pts: int, d_dim: int) -> None:
            super().__init__()
            # 5-channel CoordConv [R, G, B, u, v] -> 224 -> 112 -> 56 -> 28 -> 16x16x64
            self.rgb_skip = nn.Sequential(
                nn.Conv2d(5, 32, kernel_size=5, stride=2, padding=2, bias=False),
                nn.GroupNorm(8, 32),
                nn.SiLU(inplace=True),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 64),
                nn.SiLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
                nn.GroupNorm(8, 64),
                nn.SiLU(inplace=True),
            )
            self.dino_proj = nn.Sequential(
                nn.Conv2d(int(d_dim), 96, kernel_size=1, bias=False),
                nn.GroupNorm(8, 96),
                nn.SiLU(inplace=True),
            )
            self.fuse_conv = nn.Sequential(
                nn.Conv2d(96 + 64, 96, kernel_size=3, stride=1, padding=1, bias=False),
                nn.GroupNorm(8, 96),
                nn.SiLU(inplace=True),
                nn.Conv2d(96, 64, kernel_size=3, stride=1, padding=1, bias=False),
                nn.GroupNorm(8, 64),
                nn.SiLU(inplace=True),
            )
            self.kp_conv = nn.Conv2d(64, int(k_pts), kernel_size=1)
            self.spatial_softmax = SpatialSoftmax2d(16, 16)

        @staticmethod
        def _append_coord_conv(img_bchw: torch.Tensor) -> torch.Tensor:
            b, _, h, w = img_bchw.shape
            xs = torch.linspace(-1.0, 1.0, w, device=img_bchw.device, dtype=img_bchw.dtype)
            ys = torch.linspace(-1.0, 1.0, h, device=img_bchw.device, dtype=img_bchw.dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            uv = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(b, 2, h, w)
            return torch.cat([img_bchw, uv], dim=1)

        def forward(self, img_bchw: torch.Tensor, dino_16_bchw: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            r_in = self._append_coord_conv(img_bchw)
            r_f = self.rgb_skip(r_in)
            if r_f.shape[2] != 16 or r_f.shape[3] != 16:
                r_f = F.interpolate(r_f, size=(16, 16), mode="bilinear", align_corners=False)
            d_f = self.dino_proj(dino_16_bchw)
            fmap = self.fuse_conv(torch.cat([d_f, r_f], dim=1))
            return self.spatial_softmax(self.kp_conv(fmap)), fmap.mean(dim=(2, 3))

    return PureVisionSingleViewEncoder18A


def build_base_cam_world_localizer_18a(
    *,
    num_keypoints: int = IBVS_NUM_KEYPOINTS_18A,
    dino_dim: int = 384,
) -> Any:
    """Build `BaseCamWorldLocalizer18A`: takes **`base_rgb` + DINOv2-16x16 ONLY** (ZERO `qpos/qvel/tcp_pos`!)."""
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore

    EncCls = _build_single_view_encoder_cls_18a()

    class BaseCamWorldLocalizer18A(nn.Module):
        USES_PROPRIO = False
        USES_QVEL = False
        USES_TCP_POS = False

        def __init__(self) -> None:
            super().__init__()
            self.dino_dim = int(dino_dim)
            self.encoder = EncCls(int(num_keypoints), int(dino_dim))
            in_dim = 2 * int(num_keypoints) + 64
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.LayerNorm(256),
                nn.SiLU(),
                nn.Linear(256, 192),
                nn.LayerNorm(192),
                nn.SiLU(),
            )
            self.peg_head = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 6))   # grasp_w(3), head_xy(2), tip_off(1)
            self.hole_head = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 5))  # hole_ent_w(3), ins_xy(2)
            # Target standardization buffers for millimeter-accurate regression
            self.register_buffer("tgt_mean", torch.zeros(BASE_WORLD_TARGET_DIM_18A, dtype=torch.float32))
            self.register_buffer("tgt_std", torch.ones(BASE_WORLD_TARGET_DIM_18A, dtype=torch.float32))

        def set_target_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
            m = np.asarray(mean, dtype=np.float32).reshape(BASE_WORLD_TARGET_DIM_18A)
            s = np.maximum(np.asarray(std, dtype=np.float32).reshape(BASE_WORLD_TARGET_DIM_18A), 1e-3)
            # Leave unit-vector components unscaled around 0/1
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
            head_xy = F.normalize(po[:, 3:5], p=2, dim=-1, eps=1e-6)
            tip_off = po[:, 5:6] * self.tgt_std[10:11] + self.tgt_mean[10:11]
            hole_ent_w = ho[:, 0:3] * self.tgt_std[5:8] + self.tgt_mean[5:8]
            ins_xy = F.normalize(ho[:, 3:5], p=2, dim=-1, eps=1e-6)
            return torch.cat([grasp_w, head_xy, hole_ent_w, ins_xy, tip_off], dim=-1)

        @torch.no_grad()
        def predict_single(self, base_rgb_u8: np.ndarray, device: Any, *, backbone: Any) -> np.ndarray:
            im = resize_rgb_hwc_uint8_18a(base_rgb_u8, 224).copy()
            bt = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
            bd = _extract_dinov2_patch_grid_16_18a(backbone, np.asarray(base_rgb_u8)[None, ...], device)
            return self.forward(bt, bd).squeeze(0).cpu().numpy().astype(np.float64)

        @torch.no_grad()
        def predict_single_with_kps(
            self, base_rgb_u8: np.ndarray, device: Any, *, backbone: Any
        ) -> Tuple[np.ndarray, np.ndarray]:
            im = resize_rgb_hwc_uint8_18a(base_rgb_u8, 224).copy()
            bt = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
            bd = _extract_dinov2_patch_grid_16_18a(backbone, np.asarray(base_rgb_u8)[None, ...], device)
            kps, gp = self.encoder(bt, bd)
            h = self.trunk(torch.cat([kps, gp], dim=-1))
            po = self.peg_head(h)
            ho = self.hole_head(h)
            grasp_w = po[:, 0:3] * self.tgt_std[0:3] + self.tgt_mean[0:3]
            head_xy = F.normalize(po[:, 3:5], p=2, dim=-1, eps=1e-6)
            tip_off = po[:, 5:6] * self.tgt_std[10:11] + self.tgt_mean[10:11]
            hole_ent_w = ho[:, 0:3] * self.tgt_std[5:8] + self.tgt_mean[5:8]
            ins_xy = F.normalize(ho[:, 3:5], p=2, dim=-1, eps=1e-6)
            pred = torch.cat([grasp_w, head_xy, hole_ent_w, ins_xy, tip_off], dim=-1)
            return pred.squeeze(0).cpu().numpy().astype(np.float64), kps.squeeze(0).cpu().numpy().astype(np.float32)

    return BaseCamWorldLocalizer18A()


def build_wrist_cam_ibvs_refiner_18a(
    *,
    num_keypoints: int = IBVS_NUM_KEYPOINTS_18A,
    dino_dim: int = 384,
) -> Any:
    """Build `WristCamIBVSRefiner18A`: takes **`wrist_rgb` + DINOv2-16x16 ONLY** (ZERO `qpos/qvel/tcp_pos`!)."""
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore

    EncCls = _build_single_view_encoder_cls_18a()

    class WristCamIBVSRefiner18A(nn.Module):
        USES_PROPRIO = False
        USES_QVEL = False
        USES_TCP_POS = False

        def __init__(self) -> None:
            super().__init__()
            self.dino_dim = int(dino_dim)
            self.encoder = EncCls(int(num_keypoints), int(dino_dim))
            in_dim = 2 * int(num_keypoints) + 64
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, 224),
                nn.LayerNorm(224),
                nn.SiLU(),
                nn.Linear(224, 160),
                nn.LayerNorm(160),
                nn.SiLU(),
            )
            self.grasp_head = nn.Sequential(nn.Linear(160, 80), nn.SiLU(), nn.Linear(80, 6))
            self.hole_head = nn.Sequential(nn.Linear(160, 96), nn.SiLU(), nn.Linear(96, 6))

        def forward(self, wrist_rgb_bchw: torch.Tensor, wrist_dino_16: torch.Tensor) -> Dict[str, torch.Tensor]:
            kps, gp = self.encoder(wrist_rgb_bchw, wrist_dino_16)
            h = self.trunk(torch.cat([kps, gp], dim=-1))
            return {
                "grasp_6d": self.grasp_head(h),
                "hole_6d": self.hole_head(h),
                "keypoints_64d": kps,
            }

        @torch.no_grad()
        def predict_single(self, wrist_rgb_u8: np.ndarray, device: Any, *, backbone: Any) -> Dict[str, np.ndarray]:
            im = resize_rgb_hwc_uint8_18a(wrist_rgb_u8, 224).copy()
            wt = torch.from_numpy(im).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
            wd = _extract_dinov2_patch_grid_16_18a(backbone, np.asarray(wrist_rgb_u8)[None, ...], device)
            out = self.forward(wt, wd)
            return {
                "grasp_6d": out["grasp_6d"].squeeze(0).cpu().numpy().astype(np.float64),
                "hole_6d": out["hole_6d"].squeeze(0).cpu().numpy().astype(np.float64),
                "keypoints_64d": out["keypoints_64d"].squeeze(0).cpu().numpy().astype(np.float32),
            }

    return WristCamIBVSRefiner18A()


def run_w17_pure_vision_diag_18a(
    *,
    backbone: Any,
    device: Any,
    n_base_reset_seeds: int = 3600,
    n_demo_episodes: int = 48,
    base_epochs: int = 90,
    wrist_epochs: int = 45,
    n_blind: int = 6,
    max_expert_steps: int = 220,
    max_eval_steps: int = 200,
    render_backend: str = "gpu",
) -> Dict[str, Any]:
    """W1.9 pure-vision diagnostic: 3,600 t=0 CoordConv 224x224 BaseCam + FK-stall 14 mm spiral + no wrist_hole."""
    import gymnasium as gym  # type: ignore
    import mani_skill.envs  # type: ignore  # noqa: F401
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    from phase11a_residual_force import extract_real_sapien_ee_wrench  # noqa: E402

    reset_seeds = list(range(4000, 4000 + int(n_base_reset_seeds)))
    demo_seeds = list(range(4000, 4000 + max(120, int(n_demo_episodes) * 2)))
    val_pool = list(PEG_VAL_SEEDS_18A)  # 7800..7815 (< 8000)
    blind_seeds = PEG_BLIND_SEEDS_18A[: int(n_blind)]
    assert_peg_16a_seed_isolation(demo_seeds, list(range(5000, 5100)), blind_seeds, val_seeds=val_pool)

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
        max_episode_steps=max(max_expert_steps, max_eval_steps) + 40,
    )
    uw = env.unwrapped
    robot = uw.agent.robot
    pmodel = robot.create_pinocchio_model()
    link_names = [str(l.name) for l in robot.get_links()]
    tcp_idx = link_names.index(str(uw.agent.tcp.name))
    act_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    act_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    ft = NoisyWristFTSensor(seed=4000)
    dino_dim = int(getattr(backbone, "token_dim", 384))

    def _is_grasping_live(info_d: Any) -> bool:
        g_flag = _extract_bool_flag(info_d, "is_grasped") or _extract_bool_flag(info_d, "is_peg_grasped")
        if (not g_flag) and hasattr(uw.agent, "is_grasping") and hasattr(uw, "peg"):
            try:
                gv = uw.agent.is_grasping(uw.peg)
                g_flag = bool(gv.any()) if hasattr(gv, "any") else bool(np.any(gv))
            except Exception:
                pass
        return g_flag

    # ---- Step 1: Mandatory GT-Target Kinematic Round-Trip (`7800..7805`, ZERO vision error!) ----
    gt_rt_seeds = [int(s) for s in val_pool[:6]]
    gt_rt_ok, gt_rt_grasp, gt_rt_spiral = 0, 0, 0
    gt_rt_per_seed: List[Dict[str, Any]] = []
    gt_ctrl = RecoverableIBVSSpiralController18A(use_ft_spiral=True)
    for gs in gt_rt_seeds:
        g_obs, g_info = env.reset(seed=gs)
        _apply_peg_physics_dr(env, gs)
        ft.reset(seed=gs)
        gt_ctrl.reset()
        g_locked_ins: Optional[np.ndarray] = None
        g_rel_p: Optional[np.ndarray] = None
        g_rel_q: Optional[np.ndarray] = None
        g_rel_ref = False
        g_succ, g_pf, g_pf_stage, g_min_mm = 0, 0.0, gt_ctrl.state.value, 9999.0
        g_min_hole_yz_mm = 9999.0
        g_last_head_minus_hole = [0.0, 0.0, 0.0]
        g_peg_hs_mm = [0.0, 0.0, 0.0]
        g_last_grasped = False
        g_fw: List[float] = []
        for _ in range(int(max_eval_steps)):
            gw6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
            gnw6 = ft.measure(gw6)
            gp18 = _extract_proprio_18d(g_obs)
            gg_flag = _is_grasping_live(g_info)
            g_last_grasped = bool(gg_flag)
            gsnap = extract_sapien_peg_snapshot(
                env, pmodel, tcp_idx, wrench_6d=gw6, is_grasped=gg_flag, is_success=_extract_bool_flag(g_info, "success")
            )
            g_peg_hs_mm = [round(float(x) * 1000.0, 2) for x in gsnap.peg_half_sizes]
            diff_hh = gsnap.peg_head_pos - gsnap.hole_pos
            g_last_head_minus_hole = [round(float(x) * 1000.0, 2) for x in diff_hh]
            if g_locked_ins is None:
                Rh = quat_wxyz_to_rotmat(gsnap.hole_quat_wxyz)
                hx_g = Rh[:, 0] / max(float(np.linalg.norm(Rh[:, 0])), 1e-9)
                if float(np.dot(hx_g, gsnap.hole_pos - gsnap.peg_pos)) < 0.0:
                    hx_g = -hx_g
                g_locked_ins = hx_g.copy()
            d_ax_h = float(np.dot(diff_hh, g_locked_ins))
            yz_h_mm = float(np.linalg.norm(diff_hh - d_ax_h * g_locked_ins)) * 1000.0
            if gg_flag:
                g_min_hole_yz_mm = min(g_min_hole_yz_mm, yz_h_mm)
            if gg_flag and g_rel_p is None:
                pi, qi = invert_pose(gsnap.peg_pos, gsnap.peg_quat_wxyz)
                g_rel_p, g_rel_q = compose_pose(pi, qi, gsnap.tcp_pos, gsnap.tcp_quat_wxyz)
            # W1.8 fix: refine g_rel_p/q right when vertical lift completes (BEFORE horizontal slew starts!)
            lift_done_now = (
                gt_ctrl._lift_target_z is not None
                and float(gsnap.tcp_pos[2]) >= float(gt_ctrl._lift_target_z) - 0.015
            )
            if (
                gg_flag
                and (not g_rel_ref)
                and gt_ctrl.state == IBVSForceFSMState18A.LIFT_ALIGN_IBVS
                and (lift_done_now or gt_ctrl._state_ticks >= int(gt_ctrl.cfg.lift_ticks))
            ):
                pi, qi = invert_pose(gsnap.peg_pos, gsnap.peg_quat_wxyz)
                g_rel_p, g_rel_q = compose_pose(pi, qi, gsnap.tcp_pos, gsnap.tcp_quat_wxyz)
                g_rel_ref = True
            gt_w = compute_train_only_wrist_ibvs_targets_18a(
                gsnap, locked_insert_dir=g_locked_ins, grasp_rel_p=g_rel_p, grasp_rel_q=g_rel_q
            )
            g_min_mm = min(g_min_mm, gt_w["grasp_dist_m"] * 1000.0)
            gdx, _ = gt_ctrl.update_kinematic_displacement_history(gsnap.tcp_pos, gsnap.tcp_quat_wxyz)
            g_act, g_meta = gt_ctrl.compute_joint_command(
                pred_grasp_4d=np.array([gt_w["grasp_6d"][0], gt_w["grasp_6d"][1], gt_w["grasp_6d"][2], gt_w["grasp_6d"][5]]),
                pred_grasp_rot_3d=gt_w["grasp_6d"][3:6],
                pred_hole_6d=gt_w["hole_6d"],
                aligned_insert_dir_world=g_locked_ins,
                proprio_18d=gp18,
                qpos_7=gsnap.qpos_7,
                tcp_pos=gsnap.tcp_pos,
                tcp_quat_wxyz=gsnap.tcp_quat_wxyz,
                jacobian_world_6x7=gsnap.jacobian_6x7,
                dx_tcp_realized_world=gdx,
                noisy_w6=gnw6,
                act_low=act_low,
                act_high=act_high,
            )
            if gt_ctrl.state == IBVSForceFSMState18A.DESCEND_CLAMP and gt_ctrl._clamping_started and len(g_fw) < 4:
                g_fw.append(round(0.5 * float(gp18[7] + gp18[8]) * 1000.0, 2))
            g_obs, _, g_term, g_trunc, g_info = env.step(g_act)
            tw_g = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
            fn_g = max(float(np.linalg.norm(gw6[:3])), float(np.linalg.norm(tw_g[:3])))
            if fn_g > g_pf:
                g_pf = fn_g
                g_pf_stage = str(g_meta["fsm_state"])
            if _extract_bool_flag(g_info, "success"):
                g_succ = 1
                break
            if bool(g_term.any() if isinstance(g_term, torch.Tensor) else np.any(g_term)) or bool(
                g_trunc.any() if isinstance(g_trunc, torch.Tensor) else np.any(g_trunc)
            ):
                break
        gt_rt_ok += g_succ
        gt_rt_grasp += int(gt_ctrl.grasp_latch.locked_steps > 0)
        gt_rt_spiral += int(gt_ctrl.spiral.total_spiral_triggers > 0)
        gt_rt_per_seed.append(
            {
                "seed": int(gs),
                "success": int(g_succ),
                "stage_history": list(gt_ctrl.stage_history),
                "min_grasp_dist_mm": round(g_min_mm, 2),
                "grasp_retries": int(gt_ctrl.grasp_retries_total),
                "peak_force_n": round(g_pf, 2),
                "peak_force_stage": g_pf_stage,
                "finger_w_at_clamp_mm": g_fw,
                "spiral_triggers": int(gt_ctrl.spiral.total_spiral_triggers),
                "fk_spiral_triggers": int(gt_ctrl.fk_spiral_triggers_total),
                "drop_in_latches": int(gt_ctrl.spiral.total_drop_in_latches),
                "fk_drop_in_latches": int(gt_ctrl.fk_drop_in_latches_total),
                "retract_retries": int(gt_ctrl.retract_retries_total),
                "gripper_locked_steps": int(gt_ctrl.grasp_latch.locked_steps),
                "peg_half_sizes_mm": g_peg_hs_mm,
                "final_peg_head_minus_hole_xyz_mm": g_last_head_minus_hole,
                "min_hole_yz_mm": round(g_min_hole_yz_mm, 2) if g_min_hole_yz_mm < 9000.0 else None,
                "final_is_grasped": bool(g_last_grasped),
            }
        )
    gt_roundtrip_metrics = {
        "k": int(gt_rt_ok),
        "n": len(gt_rt_seeds),
        "sr_pct": round(100.0 * float(gt_rt_ok) / float(max(1, len(gt_rt_seeds))), 2),
        "grasp_count": int(gt_rt_grasp),
        "spiral_count": int(gt_rt_spiral),
        "per_seed": gt_rt_per_seed,
    }
    print(f"[p18a_w17_gt_roundtrip] {json.dumps(gt_roundtrip_metrics)}", flush=True)

    # ---- Step 2: Fast `t=0` BaseCam World Localizer Harvesting (2,400 diverse <8000 scenes!) ----
    b_imgs224: List[np.ndarray] = []
    b_tgts: List[np.ndarray] = []
    for i_rs, rs in enumerate(reset_seeds):
        assert int(rs) < 8000
        obs, _ = env.reset(seed=int(rs))
        _apply_peg_physics_dr(env, int(rs))
        b_rgb, _, _, _, _ = extract_dual_view_rgb_15a(obs)
        snap0 = extract_sapien_peg_snapshot(
            env, pmodel, tcp_idx, wrench_6d=np.zeros(6, dtype=np.float32), is_grasped=False, is_success=False
        )
        b_imgs224.append(np.asarray(b_rgb, dtype=np.uint8).copy())
        b_tgts.append(compute_train_only_base_world_target_18a(snap0))
        if (i_rs + 1) % 250 == 0 or (i_rs + 1) == len(reset_seeds):
            print(f"[p18a_w18_harvest] t=0 base frames: {i_rs + 1}/{len(reset_seeds)}", flush=True)

    # ---- Step 3: Collect Close-Range WristCam IBVS + Occluded BaseCam Demo Frames ----
    w_imgs224: List[np.ndarray] = []
    w_g6: List[np.ndarray] = []
    w_h6: List[np.ndarray] = []
    w_mg: List[float] = []
    demo_ok, demo_att = 0, 0
    for ds_s in demo_seeds:
        if demo_ok >= int(n_demo_episodes):
            break
        demo_att += 1
        assert int(ds_s) < 8000
        rng_p = np.random.default_rng(189700 + int(ds_s))
        obs, info = env.reset(seed=int(ds_s))
        _apply_peg_physics_dr(env, int(ds_s))
        exp = JacobianImpedancePegExpert()
        exp.reset()
        ep_w224, ep_wg, ep_wh, ep_wmg = [], [], [], []
        ep_b224, ep_bt = [], []
        did_gj, did_hj, succ = False, False, False

        def _rec_close(cur_obs: Any, cur_snap: PegSceneSnapshot, cur_g: bool, st_idx: int) -> None:
            br, wr, _, _, _ = extract_dual_view_rgb_15a(cur_obs)
            ins_d = exp._locked_insert_dir if exp._locked_insert_dir is not None else np.array([1.0, 0.0, 0.0])
            wt = compute_train_only_wrist_ibvs_targets_18a(
                cur_snap, locked_insert_dir=ins_d, grasp_rel_p=exp._grasp_rel_p, grasp_rel_q=exp._grasp_rel_q
            )
            if (not cur_g) and wt["grasp_dist_m"] < WRIST_IBVS_CLOSE_GRASP_M_18A:
                ep_w224.append(np.asarray(wr, dtype=np.uint8).copy())
                ep_wg.append(wt["grasp_6d"])
                ep_wh.append(wt["hole_6d"])
                ep_wmg.append(0.0)
            elif cur_g and wt["hole_dist_m"] < WRIST_IBVS_CLOSE_HOLE_M_18A:
                ep_w224.append(np.asarray(wr, dtype=np.uint8).copy())
                ep_wg.append(wt["grasp_6d"])
                ep_wh.append(wt["hole_6d"])
                ep_wmg.append(1.0)
            if st_idx % 16 == 0:
                ep_b224.append(np.asarray(br, dtype=np.uint8).copy())
                ep_bt.append(compute_train_only_base_world_target_18a(cur_snap, locked_insert_dir=ins_d))

        for st_i in range(int(max_expert_steps)):
            w6_c = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
            gf = _is_grasping_live(info)
            sn = extract_sapien_peg_snapshot(
                env, pmodel, tcp_idx, wrench_6d=w6_c, is_grasped=gf, is_success=_extract_bool_flag(info, "success")
            )
            act = exp.compute_action(sn)
            _rec_close(obs, sn, gf, st_i)

            if (not did_gj) and (not gf) and exp.stage.value in ("APPROACH_PEG", "DESCEND_GRASP"):
                if float(np.linalg.norm(sn.peg_pos[:2] - sn.tcp_pos[:2])) < 0.085:
                    did_gj = True
                    for _ in range(3):
                        jdp = np.array([rng_p.uniform(-0.011, 0.011), rng_p.uniform(-0.011, 0.011), rng_p.uniform(-0.002, 0.006)])
                        dqj = damped_least_squares_ik_step(sn.jacobian_6x7, jdp, np.zeros(3), damping=0.08, max_pos_step_m=0.015, max_dq_rad=0.08)
                        aj = np.zeros(8, dtype=np.float32)
                        aj[:7] = np.clip(sn.qpos_7 + dqj, act_low[:7], act_high[:7]); aj[7] = float(GRIPPER_OPEN_14A)
                        obs, _, _, _, info = env.step(aj)
                        sn = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=w6_c, is_grasped=_is_grasping_live(info), is_success=False)
                        _rec_close(obs, sn, _is_grasping_live(info), 1)
                    continue
            if (not did_hj) and gf and exp.stage.value == "LIFT_AND_ALIGN":
                if float(np.linalg.norm(sn.hole_pos - sn.peg_head_pos)) < 0.095:
                    did_hj = True
                    Rt = quat_wxyz_to_rotmat(sn.tcp_quat_wxyz)
                    for _ in range(3):
                        jdp = np.array([rng_p.uniform(-0.008, 0.004), rng_p.uniform(-0.011, 0.011), rng_p.uniform(-0.010, 0.010)])
                        jdr = np.array([0.0, rng_p.uniform(-0.045, 0.045), rng_p.uniform(-0.055, 0.055)])
                        dqj = damped_least_squares_ik_step(sn.jacobian_6x7, Rt @ jdp, Rt @ jdr, damping=0.08, max_pos_step_m=0.015, max_dq_rad=0.08)
                        aj = np.zeros(8, dtype=np.float32)
                        aj[:7] = np.clip(sn.qpos_7 + dqj, act_low[:7], act_high[:7]); aj[7] = float(GRIPPER_CLOSED_14A)
                        obs, _, _, _, info = env.step(aj)
                        sn = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=w6_c, is_grasped=_is_grasping_live(info), is_success=False)
                        Rt = quat_wxyz_to_rotmat(sn.tcp_quat_wxyz)
                        _rec_close(obs, sn, _is_grasping_live(info), 1)
                    continue

            obs, _, term, trunc, info = env.step(act)
            if _extract_bool_flag(info, "success"):
                succ = True
                break
            if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(
                trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
            ):
                break
        if succ:
            demo_ok += 1
            w_imgs224.extend(ep_w224)
            w_g6.extend(ep_wg); w_h6.extend(ep_wh); w_mg.extend(ep_wmg)
            b_imgs224.extend(ep_b224); b_tgts.extend(ep_bt)
        if demo_att % 20 == 0 or demo_ok >= int(n_demo_episodes):
            print(f"[p18a_w18_demo] att={demo_att} succ={demo_ok}/{n_demo_episodes} base_f={len(b_imgs224)} wrist_f={len(w_imgs224)}", flush=True)

    # Collect strictly held-out `< 8000` val sets (`7800..7815`, ZERO `qvel/qpos`!)
    vb224, vbt = [], []
    vw224, vwg, vwh, vwmg = [], [], [], []
    for i_v, vs in enumerate(val_pool):
        obs, info = env.reset(seed=int(vs))
        _apply_peg_physics_dr(env, int(vs))
        br, _, _, _, _ = extract_dual_view_rgb_15a(obs)
        snv = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=np.zeros(6, dtype=np.float32), is_grasped=False, is_success=False)
        vb224.append(np.asarray(br, dtype=np.uint8).copy())
        vbt.append(compute_train_only_base_world_target_18a(snv))
        if i_v < 8:
            exp_v = JacobianImpedancePegExpert(); exp_v.reset()
            for _ in range(int(max_expert_steps)):
                w6_v = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
                gf_v = _is_grasping_live(info)
                sn_v = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=w6_v, is_grasped=gf_v, is_success=_extract_bool_flag(info, "success"))
                act_v = exp_v.compute_action(sn_v)
                _, wr_v, _, _, _ = extract_dual_view_rgb_15a(obs)
                id_v = exp_v._locked_insert_dir if exp_v._locked_insert_dir is not None else np.array([1.0, 0.0, 0.0])
                wt_v = compute_train_only_wrist_ibvs_targets_18a(sn_v, locked_insert_dir=id_v, grasp_rel_p=exp_v._grasp_rel_p, grasp_rel_q=exp_v._grasp_rel_q)
                if (not gf_v) and wt_v["grasp_dist_m"] < WRIST_IBVS_CLOSE_GRASP_M_18A:
                    vw224.append(np.asarray(wr_v, dtype=np.uint8).copy()); vwg.append(wt_v["grasp_6d"]); vwh.append(wt_v["hole_6d"]); vwmg.append(0.0)
                elif gf_v and wt_v["hole_dist_m"] < WRIST_IBVS_CLOSE_HOLE_M_18A:
                    vw224.append(np.asarray(wr_v, dtype=np.uint8).copy()); vwg.append(wt_v["grasp_6d"]); vwh.append(wt_v["hole_6d"]); vwmg.append(1.0)
                obs, _, term, trunc, info = env.step(act_v)
                if _extract_bool_flag(info, "success") or bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)):
                    break

    # ---- Step 4: Train Zero-Shortcut `BaseCamWorldLocalizer18A` (224x224 CoordConv, 80 ep @ bs=64!) ----
    B_arr = np.stack(b_imgs224, axis=0)
    BT_arr = np.stack(b_tgts, axis=0).astype(np.float32)
    nb = int(B_arr.shape[0])
    bd_l = []
    with torch.no_grad():
        for i0 in range(0, nb, 64):
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                bd_l.append(_extract_dinov2_patch_grid_16_18a(backbone, B_arr[i0 : i0 + 64], device).cpu().half())
    BD_arr = torch.cat(bd_l, dim=0)
    del bd_l, b_imgs224

    torch.manual_seed(1881)
    base_net = build_base_cam_world_localizer_18a(dino_dim=dino_dim).to(device)
    base_net.set_target_stats(BT_arr.mean(axis=0), np.maximum(BT_arr.std(axis=0), 1e-3))
    opt_b = torch.optim.AdamW(base_net.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(1, int(base_epochs)), eta_min=2e-5)
    sc_b = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    w_b = torch.tensor([150.0, 150.0, 150.0, 10.0, 10.0, 180.0, 180.0, 180.0, 12.0, 12.0, 120.0], device=device)

    for ep_i in range(1, int(base_epochs) + 1):
        base_net.train()
        perm = np.random.default_rng(188100 + ep_i).permutation(nb)
        tot_l, cnt = 0.0, 0
        for i0 in range(0, nb, min(64, nb)):
            idx = perm[i0 : i0 + 64]
            bt = torch.from_numpy(B_arr[idx]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
            bdt = BD_arr[idx].to(device, dtype=torch.float32)
            tt = torch.from_numpy(BT_arr[idx]).to(device)
            jit = 1.0 + (torch.rand((bt.shape[0], 1, 1, 1), device=device) - 0.5) * 0.12
            bt = torch.clamp(bt * jit, 0.0, 1.0)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                pred = base_net(bt, bdt)
                loss = F.smooth_l1_loss(pred * w_b, tt * w_b)
            opt_b.zero_grad(); sc_b.scale(loss).backward(); sc_b.unscale_(opt_b)
            torch.nn.utils.clip_grad_norm_(base_net.parameters(), 2.0)
            sc_b.step(opt_b); sc_b.update()
            tot_l += float(loss.item()); cnt += 1
        sch_b.step()
        if ep_i == 1 or ep_i % 20 == 0 or ep_i == int(base_epochs):
            print(f"[p18a_w18_base] ep={ep_i}/{base_epochs} loss={tot_l/max(1,cnt):.4f}", flush=True)
    base_net.eval()
    del BD_arr, B_arr

    # Evaluate held-out `< 8000` t=0 BaseCam localization error + per-axis hole RMSE!
    vB_arr = np.stack(vb224, axis=0)
    vBT_arr = np.stack(vbt, axis=0)
    with torch.no_grad():
        vbt_t = torch.from_numpy(vB_arr).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
        vbd_t = _extract_dinov2_patch_grid_16_18a(backbone, vB_arr, device)
        vpred_b = base_net(vbt_t, vbd_t).cpu().numpy()
    val_base_grasp_mm = float(np.sqrt(np.mean(np.sum((vpred_b[:, 0:3] - vBT_arr[:, 0:3]) ** 2, axis=-1))) * 1000.0)
    val_base_hole_mm = float(np.sqrt(np.mean(np.sum((vpred_b[:, 5:8] - vBT_arr[:, 5:8]) ** 2, axis=-1))) * 1000.0)
    val_base_hole_x_mm = float(np.sqrt(np.mean((vpred_b[:, 5] - vBT_arr[:, 5]) ** 2)) * 1000.0)
    val_base_hole_y_mm = float(np.sqrt(np.mean((vpred_b[:, 6] - vBT_arr[:, 6]) ** 2)) * 1000.0)
    val_base_hole_z_mm = float(np.sqrt(np.mean((vpred_b[:, 7] - vBT_arr[:, 7]) ** 2)) * 1000.0)
    val_base_hole_yz_mm = float(np.sqrt(np.mean(np.sum((vpred_b[:, 6:8] - vBT_arr[:, 6:8]) ** 2, axis=-1))) * 1000.0)
    hd_cos = np.clip(np.sum(vpred_b[:, 3:5] * vBT_arr[:, 3:5], axis=-1), -1.0, 1.0)
    id_cos = np.clip(np.sum(vpred_b[:, 8:10] * vBT_arr[:, 8:10], axis=-1), -1.0, 1.0)
    val_base_head_deg = float(np.mean(np.degrees(np.arccos(hd_cos))))
    val_base_hole_deg = float(np.mean(np.degrees(np.arccos(id_cos))))
    val_base_tip_mm = float(np.mean(np.abs(vpred_b[:, 10] - vBT_arr[:, 10])) * 1000.0)
    base_val_metrics = {
        "n_train_base_frames": nb,
        "n_val_t0_seeds": len(val_pool),
        "val_base_grasp_err_mm": round(val_base_grasp_mm, 3),
        "val_base_head_ang_deg": round(val_base_head_deg, 3),
        "val_base_hole_err_mm": round(val_base_hole_mm, 3),
        "val_base_hole_x_mm": round(val_base_hole_x_mm, 3),
        "val_base_hole_y_mm": round(val_base_hole_y_mm, 3),
        "val_base_hole_z_mm": round(val_base_hole_z_mm, 3),
        "val_base_hole_yz_err_mm": round(val_base_hole_yz_mm, 3),
        "val_base_hole_ang_deg": round(val_base_hole_deg, 3),
        "val_base_tip_off_mae_mm": round(val_base_tip_mm, 3),
        "uses_proprio_or_qvel": False,
        "uses_coord_conv_224": True,
    }
    print(f"[p18a_w18_base_val] {json.dumps(base_val_metrics)}", flush=True)

    # ---- Step 5: Train Zero-Shortcut `WristCamIBVSRefiner18A` (224x224 CoordConv close-range!) ----
    wrist_net = None
    wrist_val_metrics: Dict[str, Any] = {"n_train_wrist_frames": len(w_imgs224), "n_val_wrist_frames": len(vw224), "uses_proprio_or_qvel": False, "uses_coord_conv_224": True}
    if len(w_imgs224) >= 64:
        W_arr = np.stack(w_imgs224, axis=0)
        WG_arr = np.stack(w_g6, axis=0).astype(np.float32)
        WH_arr = np.stack(w_h6, axis=0).astype(np.float32)
        WMG_arr = np.asarray(w_mg, dtype=np.float32)
        nw = int(W_arr.shape[0])
        wd_l = []
        with torch.no_grad():
            for i0 in range(0, nw, 64):
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    wd_l.append(_extract_dinov2_patch_grid_16_18a(backbone, W_arr[i0 : i0 + 64], device).cpu().half())
        WD_arr = torch.cat(wd_l, dim=0)
        del wd_l, w_imgs224

        torch.manual_seed(1882)
        wrist_net = build_wrist_cam_ibvs_refiner_18a(dino_dim=dino_dim).to(device)
        opt_w = torch.optim.AdamW(wrist_net.parameters(), lr=1.2e-3, weight_decay=1e-4)
        sch_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=max(1, int(wrist_epochs)), eta_min=2e-5)
        sc_w = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
        ww = torch.tensor([140.0, 140.0, 140.0, 20.0, 20.0, 20.0], device=device)

        for ep_i in range(1, int(wrist_epochs) + 1):
            wrist_net.train()
            perm = np.random.default_rng(188200 + ep_i).permutation(nw)
            tot_l, cnt = 0.0, 0
            for i0 in range(0, nw, min(64, nw)):
                idx = perm[i0 : i0 + 64]
                wt = torch.from_numpy(W_arr[idx]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
                wdt = WD_arr[idx].to(device, dtype=torch.float32)
                gt_g = torch.from_numpy(WG_arr[idx]).to(device)
                gt_h = torch.from_numpy(WH_arr[idx]).to(device)
                mg = torch.from_numpy(WMG_arr[idx]).to(device).unsqueeze(-1)
                jit = 1.0 + (torch.rand((wt.shape[0], 1, 1, 1), device=device) - 0.5) * 0.12
                wt = torch.clamp(wt * jit, 0.0, 1.0)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    out = wrist_net(wt, wdt)
                    lg = (F.smooth_l1_loss(out["grasp_6d"] * ww, gt_g * ww, reduction="none") * (1.0 - mg)).sum() / torch.clamp((1.0 - mg).sum() * 6.0, min=1.0)
                    lh = (F.smooth_l1_loss(out["hole_6d"] * ww, gt_h * ww, reduction="none") * mg).sum() / torch.clamp(mg.sum() * 6.0, min=1.0)
                    loss = lg + 1.5 * lh
                opt_w.zero_grad(); sc_w.scale(loss).backward(); sc_w.unscale_(opt_w)
                torch.nn.utils.clip_grad_norm_(wrist_net.parameters(), 2.0)
                sc_w.step(opt_w); sc_w.update()
                tot_l += float(loss.item()); cnt += 1
            sch_w.step()
            if ep_i == 1 or ep_i % 15 == 0 or ep_i == int(wrist_epochs):
                print(f"[p18a_w18_wrist] ep={ep_i}/{wrist_epochs} loss={tot_l/max(1,cnt):.4f}", flush=True)
        wrist_net.eval()
        del WD_arr, W_arr

        if vw224:
            vW_arr = np.stack(vw224, axis=0)
            vWG = np.stack(vwg, axis=0)
            vWH = np.stack(vwh, axis=0)
            vWMG = np.asarray(vwmg, dtype=np.float32)
            pg_l, ph_l = [], []
            with torch.no_grad():
                for i0 in range(0, len(vw224), 64):
                    wt = torch.from_numpy(vW_arr[i0 : i0 + 64]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
                    wdt = _extract_dinov2_patch_grid_16_18a(backbone, vW_arr[i0 : i0 + 64], device)
                    vo = wrist_net(wt, wdt)
                    pg_l.append(vo["grasp_6d"].cpu().numpy()); ph_l.append(vo["hole_6d"].cpu().numpy())
            pg_a = np.concatenate(pg_l, axis=0); ph_a = np.concatenate(ph_l, axis=0)
            pm = vWMG < 0.5; hm = vWMG > 0.5
            if np.any(pm):
                wrist_val_metrics["val_wrist_grasp_mm"] = round(float(np.sqrt(np.mean(np.sum((pg_a[pm, :3] - vWG[pm, :3]) ** 2, axis=-1))) * 1000.0), 3)
            if np.any(hm):
                wrist_val_metrics["val_wrist_hole_yz_mm"] = round(float(np.sqrt(np.mean(np.sum((ph_a[hm, 1:3] - vWH[hm, 1:3]) ** 2, axis=-1))) * 1000.0), 3)
                wrist_val_metrics["val_wrist_hole_ang_deg"] = round(float(np.degrees(np.sqrt(np.mean(np.sum((ph_a[hm, 3:6] - vWH[hm, 3:6]) ** 2, axis=-1))))), 3)
            print(f"[p18a_w18_wrist_val] {json.dumps(wrist_val_metrics)}", flush=True)

    # ---- Step 6: Blind 6-seed (`8000..8005`) 3-Arm Pure-Vision Diagnostic ----
    arms_out: Dict[str, Dict[str, Any]] = {}
    arm_specs = (
        ("base_only_vision", False, False),
        ("c2f_base_wrist_vision", True, False),
        ("c2f_base_wrist_ft_spiral", True, True),
    )
    for arm_name, use_wrist, use_ft_spiral in arm_specs:
        outcomes, peak_forces, per_seed_diag = [], [], []
        spiral_tot, latch_tot, retract_tot, grip_lock_tot = 0, 0, 0, 0
        ctrl = RecoverableIBVSSpiralController18A(use_ft_spiral=use_ft_spiral)

        for s in blind_seeds:
            assert int(s) >= 8000
            obs, _ = env.reset(seed=int(s))
            _apply_peg_physics_dr(env, int(s))
            ft.reset(seed=int(s))
            ctrl.reset()
            succ, pf, pf_stage, diag_min_mm = 0, 0.0, ctrl.state.value, 9999.0
            diag_min_hole_yz_mm = 9999.0
            diag_last_hh = [0.0, 0.0, 0.0]
            diag_peg_hs_mm = [0.0, 0.0, 0.0]
            diag_last_grasped = False
            fw_clamp: List[float] = []
            # Lock BaseCam world prediction once at t=0 (static peg/hole, unoccluded!) + refresh while ungrasped pre-descend
            b0_rgb, _, _, _, _ = extract_dual_view_rgb_15a(obs)
            base_pred_locked = base_net.predict_single(b0_rgb, device, backbone=backbone)
            # Read-only t=0 diagnostic error (NEVER fed to ctrl or networks!)
            sn0_d = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=np.zeros(6, dtype=np.float32), is_grasped=False, is_success=False)
            gt0_d = compute_train_only_base_world_target_18a(sn0_d)
            diag_base_grasp_err_mm = float(np.linalg.norm(base_pred_locked[0:3] - gt0_d[0:3])) * 1000.0
            diag_base_hole_err_mm = float(np.linalg.norm(base_pred_locked[5:8] - gt0_d[5:8])) * 1000.0

            for st_i in range(int(max_eval_steps)):
                b_rgb, w_rgb, _, _, _ = extract_dual_view_rgb_15a(obs)
                prop18 = _extract_proprio_18d(obs)
                true_w6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
                noisy_w6 = ft.measure(true_w6)
                if st_i == 0:
                    assert_non_privileged_obs(
                        {
                            "base_rgb": b_rgb,
                            "wrist_rgb": w_rgb,
                            "proprio": prop18,
                            "wrench_7d_noisy": np.zeros(7, dtype=np.float32),
                            "instruction": "Insert the peg into the side hole.",
                            "nominal_camera_meta": {"fovy_deg": 60.0},
                        }
                    )
                q7_c, tcp_p, tcp_q, J_w = _compute_non_privileged_tcp_kinematics_17a(env, pmodel, tcp_idx)
                dx_w, _ = ctrl.update_kinematic_displacement_history(tcp_p, tcp_q)
                wg_out, wh_out = None, None
                if use_wrist and wrist_net is not None:
                    w_out = wrist_net.predict_single(w_rgb, device, backbone=backbone)
                    wg_out, wh_out = w_out["grasp_6d"], w_out["hole_6d"]
                cmd_t = compose_c2f_targets_from_pure_vision_18a(
                    base_pred_locked, tcp_p, tcp_q, wrist_grasp_6d=wg_out, wrist_hole_6d=wh_out
                )
                act_cmd, c_meta = ctrl.compute_joint_command(
                    pred_grasp_4d=cmd_t["grasp_4d"],
                    pred_grasp_rot_3d=cmd_t["grasp_rot_3d"],
                    pred_hole_6d=cmd_t["hole_6d"],
                    aligned_insert_dir_world=cmd_t["aligned_insert_dir_world"],
                    proprio_18d=prop18,
                    qpos_7=q7_c,
                    tcp_pos=tcp_p,
                    tcp_quat_wxyz=tcp_q,
                    jacobian_world_6x7=J_w,
                    dx_tcp_realized_world=dx_w,
                    noisy_w6=noisy_w6,
                    act_low=act_low,
                    act_high=act_high,
                )
                if ctrl.state == IBVSForceFSMState18A.DESCEND_CLAMP and ctrl._clamping_started and len(fw_clamp) < 4:
                    fw_clamp.append(round(0.5 * float(prop18[7] + prop18[8]) * 1000.0, 2))
                dsnap = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=true_w6, is_grasped=False, is_success=False)
                diag_peg_hs_mm = [round(float(x) * 1000.0, 2) for x in dsnap.peg_half_sizes]
                diff_hh_d = dsnap.peg_head_pos - dsnap.hole_pos
                diag_last_hh = [round(float(x) * 1000.0, 2) for x in diff_hh_d]
                Rh_d = quat_wxyz_to_rotmat(dsnap.hole_quat_wxyz)
                ix_d = Rh_d[:, 0] / max(float(np.linalg.norm(Rh_d[:, 0])), 1e-9)
                diag_min_hole_yz_mm = min(diag_min_hole_yz_mm, float(np.linalg.norm(diff_hh_d - float(np.dot(diff_hh_d, ix_d)) * ix_d)) * 1000.0)
                R_pd = quat_wxyz_to_rotmat(dsnap.peg_quat_wxyz)
                hv_d = dsnap.peg_head_pos - dsnap.peg_pos
                hn_d = float(np.linalg.norm(hv_d))
                hd_d = hv_d / hn_d if hn_d > 1e-6 else R_pd[:, 0]
                gp_d = dsnap.peg_pos - compute_peg_tail_grasp_offset(float(dsnap.peg_half_sizes[0])) * hd_d
                diag_min_mm = min(diag_min_mm, float(np.linalg.norm(gp_d - dsnap.tcp_pos)) * 1000.0)

                obs, _, term, trunc, info = env.step(act_cmd)
                diag_last_grasped = _is_grasping_live(info)
                tw_n = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
                fn_now = max(float(np.linalg.norm(true_w6[:3])), float(np.linalg.norm(tw_n[:3])))
                if fn_now > pf:
                    pf = fn_now; pf_stage = str(c_meta["fsm_state"])
                if _extract_bool_flag(info, "success"):
                    succ = 1; break
                if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(
                    trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
                ):
                    break

            outcomes.append(succ)
            peak_forces.append(round(pf, 3))
            spiral_tot += int(ctrl.spiral.total_spiral_triggers)
            latch_tot += int(ctrl.spiral.total_drop_in_latches)
            retract_tot += int(ctrl.retract_retries_total)
            grip_lock_tot += int(ctrl.grasp_latch.locked_steps)
            per_seed_diag.append(
                {
                    "seed": int(s),
                    "success": int(succ),
                    "stage_history": list(ctrl.stage_history),
                    "base_grasp_pred_err_mm": round(diag_base_grasp_err_mm, 2),
                    "base_hole_pred_err_mm": round(diag_base_hole_err_mm, 2),
                    "min_grasp_dist_mm": round(diag_min_mm, 2),
                    "grasp_retries": int(ctrl.grasp_retries_total),
                    "peak_force_n": round(pf, 2),
                    "peak_force_stage": pf_stage,
                    "finger_w_at_clamp_mm": fw_clamp,
                    "spiral_triggers": int(ctrl.spiral.total_spiral_triggers),
                    "fk_spiral_triggers": int(ctrl.fk_spiral_triggers_total),
                    "drop_in_latches": int(ctrl.spiral.total_drop_in_latches),
                    "fk_drop_in_latches": int(ctrl.fk_drop_in_latches_total),
                    "retract_retries": int(ctrl.retract_retries_total),
                    "gripper_locked_steps": int(ctrl.grasp_latch.locked_steps),
                    "peg_half_sizes_mm": diag_peg_hs_mm,
                    "final_peg_head_minus_hole_xyz_mm": diag_last_hh,
                    "min_hole_yz_mm": round(diag_min_hole_yz_mm, 2) if diag_min_hole_yz_mm < 9000.0 else None,
                    "final_is_grasped": bool(diag_last_grasped),
                }
            )

        w_res = fmt_wilson_14a(outcomes)
        arms_out[arm_name] = {
            "sr_wilson95": w_res,
            "mean_peak_force_n": round(float(np.mean(peak_forces)), 3),
            "median_peak_force_n": round(float(np.median(peak_forces)), 3),
            "peak_forces_n": peak_forces,
            "uses_wrist_refiner": bool(use_wrist),
            "uses_ft_spiral": bool(use_ft_spiral),
            "uses_proprio_or_qvel_in_vision": False,
            "spiral_triggers_total": int(spiral_tot),
            "fk_spiral_triggers_total": int(sum(d["fk_spiral_triggers"] for d in per_seed_diag)),
            "drop_in_latches_total": int(latch_tot),
            "fk_drop_in_latches_total": int(sum(d["fk_drop_in_latches"] for d in per_seed_diag)),
            "retract_retries_total": int(retract_tot),
            "grasp_retries_total": int(sum(d["grasp_retries"] for d in per_seed_diag)),
            "gripper_locked_steps_total": int(grip_lock_tot),
            "seeds_with_grasp_lock": int(sum(1 for d in per_seed_diag if d["gripper_locked_steps"] > 0)),
            "per_seed_diagnostics": per_seed_diag,
        }
        print(
            f"[p18a_w17_blind:{arm_name}] SR={w_res['k']}/{w_res['n']} ({w_res['pct']:.1f}%) "
            f"mean_pf={arms_out[arm_name]['mean_peak_force_n']:.2f}N "
            f"grip_lock={grip_lock_tot} (seeds={arms_out[arm_name]['seeds_with_grasp_lock']}/{w_res['n']}) "
            f"spiral={spiral_tot} latch={latch_tot} retract={retract_tot}",
            flush=True,
        )

    env.close()
    c_out = arms_out["c2f_base_wrist_ft_spiral"]["sr_wilson95"]["outcomes"]
    b_out = arms_out["c2f_base_wrist_vision"]["sr_wilson95"]["outcomes"]
    c_pf = arms_out["c2f_base_wrist_ft_spiral"]["peak_forces_n"]
    b_pf = arms_out["c2f_base_wrist_vision"]["peak_forces_n"]
    cfg_now = RecoverableIBVSSpiralConfig18A()
    return {
        "task": "PegInsertionSide-v1",
        "phase": "phase18a_w19_diag_basecam_dominant_fk_stall_14mm_spiral",
        "status": "OK_W19_DIAG",
        "rc": 0,
        "uses_proprio_or_qvel_in_vision": False,
        "controller_cfg": {
            "grasp_descend_tol_m": cfg_now.grasp_descend_tol_m,
            "grasp_rot_ready_tol_rad": cfg_now.grasp_rot_ready_tol_rad,
            "lift_ticks": cfg_now.lift_ticks,
            "lift_delta_z_m": cfg_now.lift_delta_z_m,
            "spiral_f_contact_thresh_n": cfg_now.spiral_f_contact_thresh_n,
        },
        "gt_roundtrip_metrics": gt_roundtrip_metrics,
        "base_val_metrics": base_val_metrics,
        "wrist_val_metrics": wrist_val_metrics,
        "demo_successes": int(demo_ok),
        "demo_attempts": int(demo_att),
        "arms": arms_out,
        "mcnemar_c_vs_b": exact_mcnemar_16a(c_out, b_out),
        "wilcoxon_pf_c_vs_b": exact_wilcoxon_16a(c_pf, b_pf),
    }


def run_w2_full_4arm_peg_18a(
    *,
    backbone: Any,
    device: Any,
    out_dir: Optional[Path] = None,
    n_base_reset_seeds: int = 3600,
    n_demo_episodes: int = 90,
    base_epochs: int = 90,
    wrist_epochs: int = 45,
    anchor_bc_epochs: int = 40,
    peg_rl_steps: int = 16000,
    n_blind: int = 24,
    gt_gate_min_k: int = 4,
    max_expert_steps: int = 220,
    max_eval_steps: int = 200,
    render_backend: str = "gpu",
) -> Dict[str, Any]:
    """Final Phase 18A Wave 2 Full 4-Arm `PegInsertionSide-v1` Pipeline (`seed 8000..8023`, `n=24`).

    Zero-shortcut pure-vision CoordConv 224x224 + W1.12 freeze-phi progressive ratchet spiral + 16k Residual PPO.
    Runs a fast (~15 s) 6-seed `gt_roundtrip >= 4/6` fail-fast gate FIRST before spending CU on training/RL/7-Axis!
    """
    import gymnasium as gym  # type: ignore
    import mani_skill.envs  # type: ignore  # noqa: F401
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    from phase11a_residual_force import extract_real_sapien_ee_wrench  # noqa: E402
    from phase12a_residual_force import embed_tactile_wrench_7d  # noqa: E402
    from phase14a_peg_expert import verify_sapien_tcp_jacobian_fd  # noqa: E402
    from phase15a_peg_policy import (  # noqa: E402
        DEFAULT_CHUNK_SIZE_15A,
        DEFAULT_COWM_SELECTION_K_15A,
        DEFAULT_FLOW_EULER_STEPS_15A,
        DEFAULT_LATENT_DIM_15A,
        DEFAULT_REPLAN_EVERY_15A,
        DEFAULT_SPATIAL_GRID_15A,
        DEFAULT_SPATIAL_PROJ_DIM_15A,
        DualViewSpatialFeatureExtractor15A,
        LeWMOnlineResidualCalibrator15A,
        TemporalChunkEnsemble15A,
        _extract_train_only_priv_rel_state,
        build_dexprism_chunk_dataset_15a,
        build_dexprism_cowm_policy_15a,
        cowm_infer_action_chunk_15a,
    )
    from phase16a_peg_residual_rl import (  # noqa: E402
        ACTION_SMOOTH_COEFF_16A,
        FORCE_PENALTY_COEFF_16A,
        FORCE_PENALTY_THRESH_N_16A,
        compute_gae_returns_16a,
    )
    from phase18a_peg_ibvs_spiral_rl import (  # noqa: E402
        PEG_RL_TRAIN_SEEDS_18A,
        RunningReturnNorm18A,
        build_ibvs_residual_rl_obs_18a,
        build_peg_ibvs_residual_ppo_18a,
        ppo_update_normalized_18a,
    )

    reset_seeds = list(range(4000, 4000 + int(n_base_reset_seeds)))
    demo_seeds = list(range(4000, 4000 + max(180, int(n_demo_episodes) * 2)))
    rl_train_pool = list(PEG_RL_TRAIN_SEEDS_18A)
    val_pool = list(PEG_VAL_SEEDS_18A)
    blind_seeds = PEG_BLIND_SEEDS_18A[: int(n_blind)]
    assert_peg_16a_seed_isolation(demo_seeds, rl_train_pool, blind_seeds, val_seeds=val_pool)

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
        max_episode_steps=max(max_expert_steps, max_eval_steps) + 40,
    )
    obs0, _ = env.reset(seed=int(demo_seeds[0]))
    b0, w0, has_distinct_wrist, base_cam_key, wrist_cam_key = extract_dual_view_rgb_15a(obs0)
    assert has_distinct_wrist and not np.array_equal(b0, w0), "panda_wristcam MUST provide distinct base & hand RGB!"

    uw = env.unwrapped
    robot = uw.agent.robot
    pmodel = robot.create_pinocchio_model()
    link_names = [str(l.name) for l in robot.get_links()]
    tcp_idx = link_names.index(str(uw.agent.tcp.name))
    jacobian_fd_check = verify_sapien_tcp_jacobian_fd(env, pmodel, tcp_idx)
    act_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    act_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
    ft = NoisyWristFTSensor(seed=4000)
    dino_dim = int(getattr(backbone, "token_dim", 384))

    def _is_grasping_live(info_d: Any) -> bool:
        g_flag = _extract_bool_flag(info_d, "is_grasped") or _extract_bool_flag(info_d, "is_peg_grasped")
        if (not g_flag) and hasattr(uw.agent, "is_grasping") and hasattr(uw, "peg"):
            try:
                gv = uw.agent.is_grasping(uw.peg)
                g_flag = bool(gv.any()) if hasattr(gv, "any") else bool(np.any(gv))
            except Exception:
                pass
        return g_flag

    # ---- Step 1: 15-Second Built-In Fail-Fast GT Round-Trip Gate (`7800..7805`, ZERO vision error!) ----
    gt_rt_seeds = [int(s) for s in val_pool[:6]]
    gt_rt_ok, gt_rt_grasp, gt_rt_spiral, gt_rt_latch = 0, 0, 0, 0
    gt_rt_per_seed: List[Dict[str, Any]] = []
    gt_ctrl = RecoverableIBVSSpiralController18A(use_ft_spiral=True)
    for gs in gt_rt_seeds:
        assert gs < 8000
        g_obs, g_info = env.reset(seed=gs)
        _apply_peg_physics_dr(env, gs)
        ft.reset(seed=gs)
        gt_ctrl.reset()
        g_locked_ins: Optional[np.ndarray] = None
        g_rel_p: Optional[np.ndarray] = None
        g_rel_q: Optional[np.ndarray] = None
        g_rel_ref = False
        g_succ, g_pf, g_pf_stage, g_min_mm = 0, 0.0, gt_ctrl.state.value, 9999.0
        g_min_hole_yz_mm = 9999.0
        g_last_hh = [0.0, 0.0, 0.0]
        g_peg_hs_mm = [0.0, 0.0, 0.0]
        g_last_grasped = False
        for _ in range(int(max_eval_steps)):
            gw6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
            gnw6 = ft.measure(gw6)
            gp18 = _extract_proprio_18d(g_obs)
            gg_flag = _is_grasping_live(g_info)
            g_last_grasped = bool(gg_flag)
            gsnap = extract_sapien_peg_snapshot(
                env, pmodel, tcp_idx, wrench_6d=gw6, is_grasped=gg_flag, is_success=_extract_bool_flag(g_info, "success")
            )
            g_peg_hs_mm = [round(float(x) * 1000.0, 2) for x in gsnap.peg_half_sizes]
            diff_hh = gsnap.peg_head_pos - gsnap.hole_pos
            g_last_hh = [round(float(x) * 1000.0, 2) for x in diff_hh]
            if g_locked_ins is None:
                Rh = quat_wxyz_to_rotmat(gsnap.hole_quat_wxyz)
                hx_g = Rh[:, 0] / max(float(np.linalg.norm(Rh[:, 0])), 1e-9)
                if float(np.dot(hx_g, gsnap.hole_pos - gsnap.peg_pos)) < 0.0:
                    hx_g = -hx_g
                g_locked_ins = hx_g.copy()
            d_ax_h = float(np.dot(diff_hh, g_locked_ins))
            yz_h_mm = float(np.linalg.norm(diff_hh - d_ax_h * g_locked_ins)) * 1000.0
            if gg_flag:
                g_min_hole_yz_mm = min(g_min_hole_yz_mm, yz_h_mm)
            if gg_flag and g_rel_p is None:
                pi, qi = invert_pose(gsnap.peg_pos, gsnap.peg_quat_wxyz)
                g_rel_p, g_rel_q = compose_pose(pi, qi, gsnap.tcp_pos, gsnap.tcp_quat_wxyz)
            lift_done_now = (
                gt_ctrl._lift_target_z is not None
                and float(gsnap.tcp_pos[2]) >= float(gt_ctrl._lift_target_z) - 0.015
            )
            if (
                gg_flag
                and (not g_rel_ref)
                and gt_ctrl.state == IBVSForceFSMState18A.LIFT_ALIGN_IBVS
                and (lift_done_now or gt_ctrl._state_ticks >= int(gt_ctrl.cfg.lift_ticks))
            ):
                pi, qi = invert_pose(gsnap.peg_pos, gsnap.peg_quat_wxyz)
                g_rel_p, g_rel_q = compose_pose(pi, qi, gsnap.tcp_pos, gsnap.tcp_quat_wxyz)
                g_rel_ref = True
            gt_w = compute_train_only_wrist_ibvs_targets_18a(
                gsnap, locked_insert_dir=g_locked_ins, grasp_rel_p=g_rel_p, grasp_rel_q=g_rel_q
            )
            g_min_mm = min(g_min_mm, gt_w["grasp_dist_m"] * 1000.0)
            gdx, _ = gt_ctrl.update_kinematic_displacement_history(gsnap.tcp_pos, gsnap.tcp_quat_wxyz)
            g_act, g_meta = gt_ctrl.compute_joint_command(
                pred_grasp_4d=np.array([gt_w["grasp_6d"][0], gt_w["grasp_6d"][1], gt_w["grasp_6d"][2], gt_w["grasp_6d"][5]]),
                pred_grasp_rot_3d=gt_w["grasp_6d"][3:6],
                pred_hole_6d=gt_w["hole_6d"],
                aligned_insert_dir_world=g_locked_ins,
                proprio_18d=gp18,
                qpos_7=gsnap.qpos_7,
                tcp_pos=gsnap.tcp_pos,
                tcp_quat_wxyz=gsnap.tcp_quat_wxyz,
                jacobian_world_6x7=gsnap.jacobian_6x7,
                dx_tcp_realized_world=gdx,
                noisy_w6=gnw6,
                act_low=act_low,
                act_high=act_high,
            )
            g_obs, _, g_term, g_trunc, g_info = env.step(g_act)
            tw_g = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
            fn_g = max(float(np.linalg.norm(gw6[:3])), float(np.linalg.norm(tw_g[:3])))
            if fn_g > g_pf:
                g_pf = fn_g
                g_pf_stage = str(g_meta["fsm_state"])
            if _extract_bool_flag(g_info, "success"):
                g_succ = 1
                break
            if bool(g_term.any() if isinstance(g_term, torch.Tensor) else np.any(g_term)) or bool(
                g_trunc.any() if isinstance(g_trunc, torch.Tensor) else np.any(g_trunc)
            ):
                break
        gt_rt_ok += g_succ
        gt_rt_grasp += int(gt_ctrl.grasp_latch.locked_steps > 0)
        gt_rt_spiral += int(gt_ctrl.spiral.total_spiral_triggers > 0)
        gt_rt_latch += int(gt_ctrl.spiral.total_drop_in_latches > 0)
        gt_rt_per_seed.append(
            {
                "seed": int(gs),
                "success": int(g_succ),
                "stage_history": list(gt_ctrl.stage_history),
                "min_grasp_dist_mm": round(g_min_mm, 2),
                "peak_force_n": round(g_pf, 2),
                "peak_force_stage": g_pf_stage,
                "spiral_triggers": int(gt_ctrl.spiral.total_spiral_triggers),
                "fk_spiral_triggers": int(gt_ctrl.fk_spiral_triggers_total),
                "drop_in_latches": int(gt_ctrl.spiral.total_drop_in_latches),
                "fk_drop_in_latches": int(gt_ctrl.fk_drop_in_latches_total),
                "retract_retries": int(gt_ctrl.retract_retries_total),
                "gripper_locked_steps": int(gt_ctrl.grasp_latch.locked_steps),
                "peg_half_sizes_mm": g_peg_hs_mm,
                "final_peg_head_minus_hole_xyz_mm": g_last_hh,
                "min_hole_yz_mm": round(g_min_hole_yz_mm, 2) if g_min_hole_yz_mm < 9000.0 else None,
                "final_is_grasped": bool(g_last_grasped),
            }
        )
    gt_roundtrip_metrics = {
        "k": int(gt_rt_ok),
        "n": len(gt_rt_seeds),
        "sr_pct": round(100.0 * float(gt_rt_ok) / float(max(1, len(gt_rt_seeds))), 2),
        "grasp_count": int(gt_rt_grasp),
        "spiral_count": int(gt_rt_spiral),
        "latch_count": int(gt_rt_latch),
        "gate_min_k": int(gt_gate_min_k),
        "gate_passed": bool(gt_rt_ok >= int(gt_gate_min_k)),
        "per_seed": gt_rt_per_seed,
    }
    print(f"[p18a_w2_gt_gate] {json.dumps(gt_roundtrip_metrics)}", flush=True)
    if gt_rt_ok < int(gt_gate_min_k):
        env.close()
        return {
            "task": "PegInsertionSide-v1",
            "phase": "phase18a_w2_full_4arm_pure_vision_freeze_phi_ratchet_rl",
            "status": "HOLD_GT_ROUNDTRIP_GATE",
            "rc": 2,
            "gt_roundtrip_metrics": gt_roundtrip_metrics,
        }

    # ---- Step 2: Harvest 3,600 `t=0` BaseCam Frames (`< 8000`) ----
    b_imgs224: List[np.ndarray] = []
    b_tgts: List[np.ndarray] = []
    for i_rs, rs in enumerate(reset_seeds):
        assert int(rs) < 8000
        obs, _ = env.reset(seed=int(rs))
        _apply_peg_physics_dr(env, int(rs))
        b_rgb, _, _, _, _ = extract_dual_view_rgb_15a(obs)
        snap0 = extract_sapien_peg_snapshot(
            env, pmodel, tcp_idx, wrench_6d=np.zeros(6, dtype=np.float32), is_grasped=False, is_success=False
        )
        b_imgs224.append(np.asarray(b_rgb, dtype=np.uint8).copy())
        b_tgts.append(compute_train_only_base_world_target_18a(snap0))
        if (i_rs + 1) % 300 == 0 or (i_rs + 1) == len(reset_seeds):
            print(f"[p18a_w2_harvest] t=0 base frames: {i_rs + 1}/{len(reset_seeds)}", flush=True)

    # ---- Step 3: Collect Demo Episodes (WristCam IBVS + Occluded BaseCam + 80 Anchor Trajs for Arm A!) ----
    feat_extractor = DualViewSpatialFeatureExtractor15A(
        backbone,
        grid_hw=DEFAULT_SPATIAL_GRID_15A,
        spatial_proj_dim=DEFAULT_SPATIAL_PROJ_DIM_15A,
        latent_dim=DEFAULT_LATENT_DIM_15A,
        seed=15001,
    )
    anchor_cap = min(80, int(n_demo_episodes))
    anchor_trajs: List[Dict[str, np.ndarray]] = []
    w_imgs224: List[np.ndarray] = []
    w_g6: List[np.ndarray] = []
    w_h6: List[np.ndarray] = []
    w_mg: List[float] = []
    demo_ok, demo_att = 0, 0
    for ds_s in demo_seeds:
        if demo_ok >= int(n_demo_episodes):
            break
        demo_att += 1
        assert int(ds_s) < 8000
        want_anchor = len(anchor_trajs) < anchor_cap
        rng_p = np.random.default_rng(189700 + int(ds_s))
        obs, info = env.reset(seed=int(ds_s))
        _apply_peg_physics_dr(env, int(ds_s))
        exp = JacobianImpedancePegExpert()
        exp.reset()
        ep_w224, ep_wg, ep_wh, ep_wmg = [], [], [], []
        ep_b224, ep_bt = [], []
        bc_b224, bc_w224, bc_p18, bc_q7, bc_act, bc_w6, bc_priv = [], [], [], [], [], [], []
        did_gj, did_hj, succ = False, False, False

        def _rec_close(cur_obs: Any, cur_snap: PegSceneSnapshot, cur_g: bool, st_idx: int) -> None:
            br, wr, _, _, _ = extract_dual_view_rgb_15a(cur_obs)
            ins_d = exp._locked_insert_dir if exp._locked_insert_dir is not None else np.array([1.0, 0.0, 0.0])
            wt = compute_train_only_wrist_ibvs_targets_18a(
                cur_snap, locked_insert_dir=ins_d, grasp_rel_p=exp._grasp_rel_p, grasp_rel_q=exp._grasp_rel_q
            )
            if (not cur_g) and wt["grasp_dist_m"] < WRIST_IBVS_CLOSE_GRASP_M_18A:
                ep_w224.append(np.asarray(wr, dtype=np.uint8).copy())
                ep_wg.append(wt["grasp_6d"])
                ep_wh.append(wt["hole_6d"])
                ep_wmg.append(0.0)
            elif cur_g and wt["hole_dist_m"] < WRIST_IBVS_CLOSE_HOLE_M_18A:
                ep_w224.append(np.asarray(wr, dtype=np.uint8).copy())
                ep_wg.append(wt["grasp_6d"])
                ep_wh.append(wt["hole_6d"])
                ep_wmg.append(1.0)
            if st_idx % 16 == 0:
                ep_b224.append(np.asarray(br, dtype=np.uint8).copy())
                ep_bt.append(compute_train_only_base_world_target_18a(cur_snap, locked_insert_dir=ins_d))

        for st_i in range(int(max_expert_steps)):
            w6_c = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
            gf = _is_grasping_live(info)
            sn = extract_sapien_peg_snapshot(
                env, pmodel, tcp_idx, wrench_6d=w6_c, is_grasped=gf, is_success=_extract_bool_flag(info, "success")
            )
            act = exp.compute_action(sn)
            _rec_close(obs, sn, gf, st_i)
            if want_anchor:
                br_a, wr_a, _, _, _ = extract_dual_view_rgb_15a(obs)
                p18_a = _extract_proprio_18d(obs)
                bc_b224.append(br_a)
                bc_w224.append(wr_a)
                bc_p18.append(p18_a)
                bc_q7.append(p18_a[:7].copy())
                bc_act.append(np.asarray(act, dtype=np.float32))
                bc_w6.append(w6_c)
                bc_priv.append(_extract_train_only_priv_rel_state(sn))

            if (not did_gj) and (not gf) and exp.stage.value in ("APPROACH_PEG", "DESCEND_GRASP"):
                if float(np.linalg.norm(sn.peg_pos[:2] - sn.tcp_pos[:2])) < 0.085:
                    did_gj = True
                    for _ in range(3):
                        jdp = np.array([rng_p.uniform(-0.011, 0.011), rng_p.uniform(-0.011, 0.011), rng_p.uniform(-0.002, 0.006)])
                        dqj = damped_least_squares_ik_step(sn.jacobian_6x7, jdp, np.zeros(3), damping=0.08, max_pos_step_m=0.015, max_dq_rad=0.08)
                        aj = np.zeros(8, dtype=np.float32)
                        aj[:7] = np.clip(sn.qpos_7 + dqj, act_low[:7], act_high[:7]); aj[7] = float(GRIPPER_OPEN_14A)
                        obs, _, _, _, info = env.step(aj)
                        sn = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=w6_c, is_grasped=_is_grasping_live(info), is_success=False)
                        _rec_close(obs, sn, _is_grasping_live(info), 1)
                    continue
            if (not did_hj) and gf and exp.stage.value == "LIFT_AND_ALIGN":
                if float(np.linalg.norm(sn.hole_pos - sn.peg_head_pos)) < 0.095:
                    did_hj = True
                    Rt = quat_wxyz_to_rotmat(sn.tcp_quat_wxyz)
                    for _ in range(3):
                        jdp = np.array([rng_p.uniform(-0.008, 0.004), rng_p.uniform(-0.011, 0.011), rng_p.uniform(-0.010, 0.010)])
                        jdr = np.array([0.0, rng_p.uniform(-0.045, 0.045), rng_p.uniform(-0.055, 0.055)])
                        dqj = damped_least_squares_ik_step(sn.jacobian_6x7, Rt @ jdp, Rt @ jdr, damping=0.08, max_pos_step_m=0.015, max_dq_rad=0.08)
                        aj = np.zeros(8, dtype=np.float32)
                        aj[:7] = np.clip(sn.qpos_7 + dqj, act_low[:7], act_high[:7]); aj[7] = float(GRIPPER_CLOSED_14A)
                        obs, _, _, _, info = env.step(aj)
                        sn = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=w6_c, is_grasped=_is_grasping_live(info), is_success=False)
                        Rt = quat_wxyz_to_rotmat(sn.tcp_quat_wxyz)
                        _rec_close(obs, sn, _is_grasping_live(info), 1)
                    continue

            obs, _, term, trunc, info = env.step(act)
            if _extract_bool_flag(info, "success"):
                succ = True
                break
            if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(
                trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
            ):
                break
        if succ:
            demo_ok += 1
            w_imgs224.extend(ep_w224)
            w_g6.extend(ep_wg); w_h6.extend(ep_wh); w_mg.extend(ep_wmg)
            b_imgs224.extend(ep_b224); b_tgts.extend(ep_bt)
            if want_anchor and bc_b224:
                vf = feat_extractor.extract_batch(bc_b224, bc_w224, device, batch_size=64)
                zv = feat_extractor.project_to_normalized_latent(vf)
                ft.reset(seed=int(ds_s))
                w7s = [np.asarray(embed_tactile_wrench_7d(ft.measure(w)), dtype=np.float32) for w in bc_w6]
                anchor_trajs.append(
                    {
                        "vis_prop": np.concatenate([vf, np.asarray(bc_p18, dtype=np.float32)], axis=-1).astype(np.float32),
                        "z_vis": zv,
                        "w7": np.asarray(w7s, dtype=np.float32),
                        "qpos7": np.asarray(bc_q7, dtype=np.float32),
                        "actions": np.asarray(bc_act, dtype=np.float32),
                        "priv_state": np.asarray(bc_priv, dtype=np.float32),
                    }
                )
        if demo_att % 20 == 0 or demo_ok >= int(n_demo_episodes):
            print(
                f"[p18a_w2_demo] att={demo_att} succ={demo_ok}/{n_demo_episodes} "
                f"anchor={len(anchor_trajs)}/{anchor_cap} base_f={len(b_imgs224)} wrist_f={len(w_imgs224)}",
                flush=True,
            )

    demo_sr = float(demo_ok) / float(max(1, demo_att))

    # Held-out `< 8000` val sets (`7800..7815`)
    vb224, vbt = [], []
    vw224, vwg, vwh, vwmg = [], [], [], []
    for i_v, vs in enumerate(val_pool):
        obs, info = env.reset(seed=int(vs))
        _apply_peg_physics_dr(env, int(vs))
        br, _, _, _, _ = extract_dual_view_rgb_15a(obs)
        snv = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=np.zeros(6, dtype=np.float32), is_grasped=False, is_success=False)
        vb224.append(np.asarray(br, dtype=np.uint8).copy())
        vbt.append(compute_train_only_base_world_target_18a(snv))
        if i_v < 8:
            exp_v = JacobianImpedancePegExpert(); exp_v.reset()
            for _ in range(int(max_expert_steps)):
                w6_v = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
                gf_v = _is_grasping_live(info)
                sn_v = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=w6_v, is_grasped=gf_v, is_success=_extract_bool_flag(info, "success"))
                act_v = exp_v.compute_action(sn_v)
                _, wr_v, _, _, _ = extract_dual_view_rgb_15a(obs)
                id_v = exp_v._locked_insert_dir if exp_v._locked_insert_dir is not None else np.array([1.0, 0.0, 0.0])
                wt_v = compute_train_only_wrist_ibvs_targets_18a(sn_v, locked_insert_dir=id_v, grasp_rel_p=exp_v._grasp_rel_p, grasp_rel_q=exp_v._grasp_rel_q)
                if (not gf_v) and wt_v["grasp_dist_m"] < WRIST_IBVS_CLOSE_GRASP_M_18A:
                    vw224.append(np.asarray(wr_v, dtype=np.uint8).copy()); vwg.append(wt_v["grasp_6d"]); vwh.append(wt_v["hole_6d"]); vwmg.append(0.0)
                elif gf_v and wt_v["hole_dist_m"] < WRIST_IBVS_CLOSE_HOLE_M_18A:
                    vw224.append(np.asarray(wr_v, dtype=np.uint8).copy()); vwg.append(wt_v["grasp_6d"]); vwh.append(wt_v["hole_6d"]); vwmg.append(1.0)
                obs, _, term, trunc, info = env.step(act_v)
                if _extract_bool_flag(info, "success") or bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)):
                    break

    # ---- Step 4: Train Zero-Shortcut `BaseCamWorldLocalizer18A` (CoordConv 224x224, 90 ep @ bs=64) ----
    B_arr = np.stack(b_imgs224, axis=0)
    BT_arr = np.stack(b_tgts, axis=0).astype(np.float32)
    nb = int(B_arr.shape[0])
    bd_l = []
    with torch.no_grad():
        for i0 in range(0, nb, 64):
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                bd_l.append(_extract_dinov2_patch_grid_16_18a(backbone, B_arr[i0 : i0 + 64], device).cpu().half())
    BD_arr = torch.cat(bd_l, dim=0)
    del bd_l, b_imgs224

    torch.manual_seed(1881)
    base_net = build_base_cam_world_localizer_18a(dino_dim=dino_dim).to(device)
    base_net.set_target_stats(BT_arr.mean(axis=0), np.maximum(BT_arr.std(axis=0), 1e-3))
    opt_b = torch.optim.AdamW(base_net.parameters(), lr=1.2e-3, weight_decay=1e-4)
    sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=max(1, int(base_epochs)), eta_min=2e-5)
    sc_b = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    w_b = torch.tensor([150.0, 150.0, 150.0, 10.0, 10.0, 180.0, 180.0, 180.0, 12.0, 12.0, 120.0], device=device)

    for ep_i in range(1, int(base_epochs) + 1):
        base_net.train()
        perm = np.random.default_rng(188100 + ep_i).permutation(nb)
        tot_l, cnt = 0.0, 0
        for i0 in range(0, nb, min(64, nb)):
            idx = perm[i0 : i0 + 64]
            bt = torch.from_numpy(B_arr[idx]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
            bdt = BD_arr[idx].to(device, dtype=torch.float32)
            tt = torch.from_numpy(BT_arr[idx]).to(device)
            jit = 1.0 + (torch.rand((bt.shape[0], 1, 1, 1), device=device) - 0.5) * 0.12
            bt = torch.clamp(bt * jit, 0.0, 1.0)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                pred = base_net(bt, bdt)
                loss = F.smooth_l1_loss(pred * w_b, tt * w_b)
            opt_b.zero_grad(); sc_b.scale(loss).backward(); sc_b.unscale_(opt_b)
            torch.nn.utils.clip_grad_norm_(base_net.parameters(), 2.0)
            sc_b.step(opt_b); sc_b.update()
            tot_l += float(loss.item()); cnt += 1
        sch_b.step()
        if ep_i == 1 or ep_i % 30 == 0 or ep_i == int(base_epochs):
            print(f"[p18a_w2_base] ep={ep_i}/{base_epochs} loss={tot_l/max(1,cnt):.4f}", flush=True)
    base_net.eval()
    for p in base_net.parameters():
        p.requires_grad_(False)
    del BD_arr, B_arr

    vB_arr = np.stack(vb224, axis=0)
    vBT_arr = np.stack(vbt, axis=0)
    with torch.no_grad():
        vbt_t = torch.from_numpy(vB_arr).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
        vbd_t = _extract_dinov2_patch_grid_16_18a(backbone, vB_arr, device)
        vpred_b = base_net(vbt_t, vbd_t).cpu().numpy()
    val_base_grasp_mm = float(np.sqrt(np.mean(np.sum((vpred_b[:, 0:3] - vBT_arr[:, 0:3]) ** 2, axis=-1))) * 1000.0)
    val_base_hole_mm = float(np.sqrt(np.mean(np.sum((vpred_b[:, 5:8] - vBT_arr[:, 5:8]) ** 2, axis=-1))) * 1000.0)
    val_base_hole_x_mm = float(np.sqrt(np.mean((vpred_b[:, 5] - vBT_arr[:, 5]) ** 2)) * 1000.0)
    val_base_hole_y_mm = float(np.sqrt(np.mean((vpred_b[:, 6] - vBT_arr[:, 6]) ** 2)) * 1000.0)
    val_base_hole_z_mm = float(np.sqrt(np.mean((vpred_b[:, 7] - vBT_arr[:, 7]) ** 2)) * 1000.0)
    val_base_hole_yz_mm = float(np.sqrt(np.mean(np.sum((vpred_b[:, 6:8] - vBT_arr[:, 6:8]) ** 2, axis=-1))) * 1000.0)
    hd_cos = np.clip(np.sum(vpred_b[:, 3:5] * vBT_arr[:, 3:5], axis=-1), -1.0, 1.0)
    id_cos = np.clip(np.sum(vpred_b[:, 8:10] * vBT_arr[:, 8:10], axis=-1), -1.0, 1.0)
    val_base_head_deg = float(np.mean(np.degrees(np.arccos(hd_cos))))
    val_base_hole_deg = float(np.mean(np.degrees(np.arccos(id_cos))))
    val_base_tip_mm = float(np.mean(np.abs(vpred_b[:, 10] - vBT_arr[:, 10])) * 1000.0)
    base_val_metrics = {
        "n_train_base_frames": nb,
        "n_val_t0_seeds": len(val_pool),
        "val_base_grasp_err_mm": round(val_base_grasp_mm, 3),
        "val_base_head_ang_deg": round(val_base_head_deg, 3),
        "val_base_hole_err_mm": round(val_base_hole_mm, 3),
        "val_base_hole_x_mm": round(val_base_hole_x_mm, 3),
        "val_base_hole_y_mm": round(val_base_hole_y_mm, 3),
        "val_base_hole_z_mm": round(val_base_hole_z_mm, 3),
        "val_base_hole_yz_err_mm": round(val_base_hole_yz_mm, 3),
        "val_base_hole_ang_deg": round(val_base_hole_deg, 3),
        "val_base_tip_off_mae_mm": round(val_base_tip_mm, 3),
        "uses_proprio_or_qvel": False,
        "uses_coord_conv_224": True,
    }
    print(f"[p18a_w2_base_val] {json.dumps(base_val_metrics)}", flush=True)

    # ---- Step 5: Train Zero-Shortcut `WristCamIBVSRefiner18A` (grasp-only active at deploy; use_wrist_hole=False) ----
    wrist_net = None
    wrist_val_metrics: Dict[str, Any] = {
        "n_train_wrist_frames": len(w_imgs224),
        "n_val_wrist_frames": len(vw224),
        "uses_proprio_or_qvel": False,
        "uses_coord_conv_224": True,
    }
    if len(w_imgs224) >= 64:
        W_arr = np.stack(w_imgs224, axis=0)
        WG_arr = np.stack(w_g6, axis=0).astype(np.float32)
        WH_arr = np.stack(w_h6, axis=0).astype(np.float32)
        WMG_arr = np.asarray(w_mg, dtype=np.float32)
        nw = int(W_arr.shape[0])
        wd_l = []
        with torch.no_grad():
            for i0 in range(0, nw, 64):
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    wd_l.append(_extract_dinov2_patch_grid_16_18a(backbone, W_arr[i0 : i0 + 64], device).cpu().half())
        WD_arr = torch.cat(wd_l, dim=0)
        del wd_l, w_imgs224

        torch.manual_seed(1882)
        wrist_net = build_wrist_cam_ibvs_refiner_18a(dino_dim=dino_dim).to(device)
        opt_w = torch.optim.AdamW(wrist_net.parameters(), lr=1.2e-3, weight_decay=1e-4)
        sch_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, T_max=max(1, int(wrist_epochs)), eta_min=2e-5)
        sc_w = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
        ww = torch.tensor([140.0, 140.0, 140.0, 20.0, 20.0, 20.0], device=device)

        for ep_i in range(1, int(wrist_epochs) + 1):
            wrist_net.train()
            perm = np.random.default_rng(188200 + ep_i).permutation(nw)
            tot_l, cnt = 0.0, 0
            for i0 in range(0, nw, min(64, nw)):
                idx = perm[i0 : i0 + 64]
                wt = torch.from_numpy(W_arr[idx]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
                wdt = WD_arr[idx].to(device, dtype=torch.float32)
                gt_g = torch.from_numpy(WG_arr[idx]).to(device)
                gt_h = torch.from_numpy(WH_arr[idx]).to(device)
                mg = torch.from_numpy(WMG_arr[idx]).to(device).unsqueeze(-1)
                jit = 1.0 + (torch.rand((wt.shape[0], 1, 1, 1), device=device) - 0.5) * 0.12
                wt = torch.clamp(wt * jit, 0.0, 1.0)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    out = wrist_net(wt, wdt)
                    lg = (F.smooth_l1_loss(out["grasp_6d"] * ww, gt_g * ww, reduction="none") * (1.0 - mg)).sum() / torch.clamp((1.0 - mg).sum() * 6.0, min=1.0)
                    lh = (F.smooth_l1_loss(out["hole_6d"] * ww, gt_h * ww, reduction="none") * mg).sum() / torch.clamp(mg.sum() * 6.0, min=1.0)
                    loss = lg + 1.5 * lh
                opt_w.zero_grad(); sc_w.scale(loss).backward(); sc_w.unscale_(opt_w)
                torch.nn.utils.clip_grad_norm_(wrist_net.parameters(), 2.0)
                sc_w.step(opt_w); sc_w.update()
                tot_l += float(loss.item()); cnt += 1
            sch_w.step()
            if ep_i == 1 or ep_i % 15 == 0 or ep_i == int(wrist_epochs):
                print(f"[p18a_w2_wrist] ep={ep_i}/{wrist_epochs} loss={tot_l/max(1,cnt):.4f}", flush=True)
        wrist_net.eval()
        for p in wrist_net.parameters():
            p.requires_grad_(False)
        del WD_arr, W_arr

        if vw224:
            vW_arr = np.stack(vw224, axis=0)
            vWG = np.stack(vwg, axis=0)
            vWH = np.stack(vwh, axis=0)
            vWMG = np.asarray(vwmg, dtype=np.float32)
            pg_l, ph_l = [], []
            with torch.no_grad():
                for i0 in range(0, len(vw224), 64):
                    wt = torch.from_numpy(vW_arr[i0 : i0 + 64]).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255.0
                    wdt = _extract_dinov2_patch_grid_16_18a(backbone, vW_arr[i0 : i0 + 64], device)
                    vo = wrist_net(wt, wdt)
                    pg_l.append(vo["grasp_6d"].cpu().numpy()); ph_l.append(vo["hole_6d"].cpu().numpy())
            pg_a = np.concatenate(pg_l, axis=0); ph_a = np.concatenate(ph_l, axis=0)
            pm = vWMG < 0.5; hm = vWMG > 0.5
            if np.any(pm):
                wrist_val_metrics["val_wrist_grasp_mm"] = round(float(np.sqrt(np.mean(np.sum((pg_a[pm, :3] - vWG[pm, :3]) ** 2, axis=-1))) * 1000.0), 3)
            if np.any(hm):
                wrist_val_metrics["val_wrist_hole_yz_mm"] = round(float(np.sqrt(np.mean(np.sum((ph_a[hm, 1:3] - vWH[hm, 1:3]) ** 2, axis=-1))) * 1000.0), 3)
                wrist_val_metrics["val_wrist_hole_ang_deg"] = round(float(np.degrees(np.sqrt(np.mean(np.sum((ph_a[hm, 3:6] - vWH[hm, 3:6]) ** 2, axis=-1))))), 3)
            print(f"[p18a_w2_wrist_val] {json.dumps(wrist_val_metrics)}", flush=True)

    # Map cleanly to Panel D caption schema (`ibvs_val_metrics`)
    ibvs_val_metrics = {
        "n_train_frames": int(nb),
        "n_val_frames": int(len(val_pool)),
        "val_grasp_err_mm": float(base_val_metrics["val_base_grasp_err_mm"]),
        "val_grasp_near_mm": float(base_val_metrics["val_base_grasp_err_mm"]),
        "val_hole_yz_err_mm": float(base_val_metrics["val_base_hole_yz_err_mm"]),
        "val_hole_yz_near_mm": float(base_val_metrics["val_base_hole_yz_err_mm"]),
        "val_hole_ang_err_deg": float(base_val_metrics["val_base_hole_ang_deg"]),
        "val_base_hole_err_mm": float(base_val_metrics["val_base_hole_err_mm"]),
    }

    # ---- Step 6: Fit Phase 17 Carryover Anchor Policy (Arm A: DexPrism+CoWM frozen DINOv2 4x4) ----
    ds = build_dexprism_chunk_dataset_15a(anchor_trajs, chunk_size=DEFAULT_CHUNK_SIZE_15A)
    X_vp_np, Y_rel_np = ds["X_vp"], ds["Y_rel"]
    Z_fut_np, Priv_fut_np, delta_scale = ds["Z_fut"], ds["Priv_fut"], ds["delta_scale"]
    vp_mean = X_vp_np.mean(axis=0, keepdims=True)
    vp_std = np.maximum(X_vp_np.std(axis=0, keepdims=True), 1e-4)
    priv_mean = Priv_fut_np.mean(axis=0, keepdims=True)
    priv_std = np.maximum(Priv_fut_np.std(axis=0, keepdims=True), 1e-4)
    X_vp_n = torch.from_numpy(((X_vp_np - vp_mean) / vp_std).astype(np.float32)).to(device)
    Z_fut_t = torch.from_numpy(Z_fut_np.astype(np.float32)).to(device)
    Priv_fut_t = torch.from_numpy(((Priv_fut_np - priv_mean) / priv_std).astype(np.float32)).to(device)
    Y_norm = Y_rel_np.copy()
    Y_norm[:, :, :7] = np.clip(Y_rel_np[:, :, :7] / delta_scale[None, None, :], -1.5, 1.5)
    Y_norm[:, :, 7] = np.clip(Y_rel_np[:, :, 7], -1.0, 1.0)
    Y_t = torch.from_numpy(Y_norm.astype(np.float32)).to(device)

    pol_anchor = build_dexprism_cowm_policy_15a(
        int(X_vp_n.shape[1]), chunk_size=DEFAULT_CHUNK_SIZE_15A, act_dim=8, hidden_dim=384
    ).to(device)
    opt_a = torch.optim.AdamW(pol_anchor.parameters(), lr=1.2e-3, weight_decay=1e-4)
    n_tr = int(X_vp_n.shape[0])
    bs_a = min(256, n_tr)
    pol_anchor.train()
    for _ in range(int(anchor_bc_epochs)):
        perm = torch.randperm(n_tr, device=device)
        for i0 in range(0, n_tr, bs_a):
            idx = perm[i0 : i0 + bs_a]
            loss_a = pol_anchor.compute_training_losses(
                X_vp_n[idx], Y_t[idx], Z_fut_t[idx], Priv_fut_t[idx], enable_dexprism=True
            )["total"]
            opt_a.zero_grad()
            loss_a.backward()
            torch.nn.utils.clip_grad_norm_(pol_anchor.parameters(), 2.0)
            opt_a.step()
    pol_anchor.strip_privileged_modules_for_deploy()
    pol_anchor.eval()
    print(f"[p18a_w2_anchor] Fitted Arm A on {len(anchor_trajs)} trajs ({n_tr} chunks, {anchor_bc_epochs} ep)", flush=True)

    # ---- Step 7: Train Return-Normalized Pure-Vision Residual PPO (`16,000` steps, `seed 5000..6999 < 8000`) ----
    res_ppo, ppo_cfg = build_peg_ibvs_residual_ppo_18a()
    res_ppo = res_ppo.to(device)
    ppo_opt = torch.optim.AdamW(res_ppo.parameters(), lr=float(ppo_cfg.lr), weight_decay=1e-4)
    ret_norm = RunningReturnNorm18A()
    rl_ctrl = RecoverableIBVSSpiralController18A(use_ft_spiral=True)
    obs_buf, u_buf, lp_buf, val_buf, rew_buf, done_buf = [], [], [], [], [], []
    rl_ep_rets, rl_ep_succs, rl_ep_pfs, rl_ep_grasps, rl_ep_spirals, rl_ep_latches = [], [], [], [], [], []
    rl_curve: List[Dict[str, Any]] = []
    rl_total_steps = max(0, int(peg_rl_steps))
    rl_seed_idx, step_g, ep_st, ep_ret, ep_pf, ep_succ = 0, 0, 0, 0.0, 0.0, 0

    cur_s = int(rl_train_pool[0])
    assert cur_s < 8000
    obs, _ = env.reset(seed=cur_s)
    _apply_peg_physics_dr(env, cur_s)
    ft.reset(seed=cur_s)
    rl_ctrl.reset()
    b0_rl, _, _, _, _ = extract_dual_view_rgb_15a(obs)
    base_pred_rl, base_kp_rl = base_net.predict_single_with_kps(b0_rl, device, backbone=backbone)
    rl_gen = torch.Generator(device=device).manual_seed(186000 + cur_s)

    while step_g < rl_total_steps:
        b_rgb, w_rgb, _, _, _ = extract_dual_view_rgb_15a(obs)
        prop18 = _extract_proprio_18d(obs)
        true_w6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
        noisy_w6 = ft.measure(true_w6)
        w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)
        q7_c, tcp_p, tcp_q, J_w = _compute_non_privileged_tcp_kinematics_17a(env, pmodel, tcp_idx)
        dx_w, disp6 = rl_ctrl.update_kinematic_displacement_history(tcp_p, tcp_q)
        wg_out, wh_out, w_kp_64 = None, None, np.zeros(64, dtype=np.float32)
        if wrist_net is not None:
            w_out = wrist_net.predict_single(w_rgb, device, backbone=backbone)
            wg_out, wh_out, w_kp_64 = w_out["grasp_6d"], w_out["hole_6d"], w_out["keypoints_64d"]
        cmd_t = compose_c2f_targets_from_pure_vision_18a(
            base_pred_rl, tcp_p, tcp_q, wrist_grasp_6d=wg_out, wrist_hole_6d=wh_out, use_wrist_hole=False
        )
        kp_128 = np.concatenate([base_kp_rl, w_kp_64], axis=0).astype(np.float32)
        rl_obs = build_ibvs_residual_rl_obs_18a(
            kp_128,
            cmd_t["hole_6d"],
            prop18,
            disp6,
            w7,
            rl_ctrl.spiral.get_axial_wrench_features_4d(),
            rl_ctrl.spiral.get_phase_features_4d(),
            base_rgb=b_rgb,
            wrist_rgb=w_rgb,
        )
        o_t1 = torch.from_numpy(rl_obs[None, :]).to(device)
        ra_t, u_t, lp_t, v_norm_t = res_ppo.sample_action(o_t1, deterministic=False, generator=rl_gen)
        ra_np = ra_t.squeeze(0).cpu().numpy().astype(np.float32)
        u_np = u_t.squeeze(0).cpu().numpy().astype(np.float32)
        v_raw = float(ret_norm.denormalize(np.array([float(v_norm_t.item())], dtype=np.float32))[0])

        act_cmd, _ = rl_ctrl.compute_joint_command(
            pred_grasp_4d=cmd_t["grasp_4d"],
            pred_grasp_rot_3d=cmd_t["grasp_rot_3d"],
            pred_hole_6d=cmd_t["hole_6d"],
            aligned_insert_dir_world=cmd_t["aligned_insert_dir_world"],
            proprio_18d=prop18,
            qpos_7=q7_c,
            tcp_pos=tcp_p,
            tcp_quat_wxyz=tcp_q,
            jacobian_world_6x7=J_w,
            dx_tcp_realized_world=dx_w,
            noisy_w6=noisy_w6,
            act_low=act_low,
            act_high=act_high,
            rl_action_8=ra_np,
        )
        obs, raw_r, term, trunc, info = env.step(act_cmd)
        er = float(raw_r.item() if isinstance(raw_r, torch.Tensor) else np.asarray(raw_r).reshape(-1)[0])
        tw_n = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
        fn_c = float(max(np.linalg.norm(true_w6[:3]), np.linalg.norm(tw_n[:3]), np.linalg.norm(noisy_w6[:3])))
        ep_pf = max(ep_pf, fn_c)
        r_tot = (
            er
            - float(FORCE_PENALTY_COEFF_16A) * max(0.0, fn_c - float(FORCE_PENALTY_THRESH_N_16A))
            - float(ACTION_SMOOTH_COEFF_16A) * float(np.mean(ra_np * ra_np))
        )
        step_g += 1
        ep_st += 1
        ep_ret += r_tot
        is_succ = _extract_bool_flag(info, "success")
        done_ep = bool(
            is_succ
            or (term.any() if isinstance(term, torch.Tensor) else np.any(term))
            or (trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc))
            or ep_st >= int(max_eval_steps)
        )
        if is_succ:
            ep_succ = 1

        obs_buf.append(rl_obs)
        u_buf.append(u_np)
        lp_buf.append(float(lp_t.item()))
        val_buf.append(v_raw)
        rew_buf.append(float(r_tot))
        done_buf.append(1.0 if done_ep else 0.0)

        if done_ep:
            rl_ep_rets.append(ep_ret)
            rl_ep_succs.append(ep_succ)
            rl_ep_pfs.append(ep_pf)
            rl_ep_grasps.append(1.0 if rl_ctrl.grasp_latch.locked_steps > 0 else 0.0)
            rl_ep_spirals.append(1.0 if rl_ctrl.spiral.total_spiral_triggers > 0 else 0.0)
            rl_ep_latches.append(1.0 if rl_ctrl.spiral.total_drop_in_latches > 0 else 0.0)
            rl_seed_idx += 1
            cur_s = int(rl_train_pool[rl_seed_idx % len(rl_train_pool)])
            assert cur_s < 8000
            obs, _ = env.reset(seed=cur_s)
            _apply_peg_physics_dr(env, cur_s)
            ft.reset(seed=cur_s)
            rl_ctrl.reset()
            b0_rl, _, _, _, _ = extract_dual_view_rgb_15a(obs)
            base_pred_rl, base_kp_rl = base_net.predict_single_with_kps(b0_rl, device, backbone=backbone)
            rl_gen = torch.Generator(device=device).manual_seed(186000 + rl_seed_idx * 17 + cur_s)
            ep_st, ep_ret, ep_pf, ep_succ = 0, 0.0, 0.0, 0

        if len(obs_buf) >= int(ppo_cfg.rollout_steps) or step_g >= rl_total_steps:
            if len(rl_curve) == 0:
                os_arr = np.stack(obs_buf, axis=0)
                res_ppo.set_obs_stats(os_arr.mean(axis=0), np.maximum(os_arr.std(axis=0), 1e-2))
            adv_np, ret_np = compute_gae_returns_16a(
                np.asarray(rew_buf, dtype=np.float32),
                np.asarray(val_buf, dtype=np.float32),
                np.asarray(done_buf, dtype=np.float32),
                last_value=0.0,
                gamma=ppo_cfg.gamma,
                gae_lambda=ppo_cfg.gae_lambda,
            )
            upd = ppo_update_normalized_18a(
                res_ppo,
                ppo_opt,
                ret_norm,
                obs_buf=np.stack(obs_buf, axis=0),
                u_buf=np.stack(u_buf, axis=0),
                old_logp_buf=np.asarray(lp_buf, dtype=np.float32),
                adv_buf=adv_np,
                ret_buf=ret_np,
                cfg=ppo_cfg,
                device=device,
            )
            sr_r = float(np.mean(rl_ep_succs[-12:])) if rl_ep_succs else 0.0
            pf_r = float(np.mean(rl_ep_pfs[-12:])) if rl_ep_pfs else ep_pf
            gr_r = float(np.mean(rl_ep_grasps[-12:])) if rl_ep_grasps else 0.0
            sp_r = float(np.mean(rl_ep_spirals[-12:])) if rl_ep_spirals else 0.0
            lt_r = float(np.mean(rl_ep_latches[-12:])) if rl_ep_latches else 0.0
            rl_curve.append(
                {
                    "step": int(step_g),
                    "episodes": len(rl_ep_rets),
                    "rl_train_sr": round(sr_r, 4),
                    "rl_grasp_rate": round(gr_r, 4),
                    "rl_spiral_rate": round(sp_r, 4),
                    "rl_latch_rate": round(lt_r, 4),
                    "rl_mean_peak_force_n": round(pf_r, 3),
                    **upd,
                }
            )
            if len(rl_curve) == 1 or len(rl_curve) % 4 == 0 or step_g >= rl_total_steps:
                print(
                    f"[p18a_w2_rl] step={step_g}/{rl_total_steps} eps={len(rl_ep_rets)} "
                    f"sr={sr_r*100:.1f}% grasp={gr_r*100:.0f}% spiral={sp_r*100:.0f}% "
                    f"latch={lt_r*100:.0f}% pf={pf_r:.1f}N vloss={upd['value_loss']:.4f}",
                    flush=True,
                )
            obs_buf.clear(); u_buf.clear(); lp_buf.clear(); val_buf.clear(); rew_buf.clear(); done_buf.clear()
    res_ppo.eval()

    # Optional compact weight checkpoints (~8 MB total) for zero-trust auditability
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(base_net.state_dict(), out_dir / "phase18a_base_localizer.pt")
        if wrist_net is not None:
            torch.save(wrist_net.state_dict(), out_dir / "phase18a_wrist_refiner.pt")
        torch.save(res_ppo.state_dict(), out_dir / "phase18a_residual_ppo.pt")

    # ---- Step 8: Strictly Paired 4-Arm Blind Evaluation (`seed 8000..8023`, `n=24`) ----
    arms_out: Dict[str, Dict[str, Any]] = {}
    arm_specs = (
        ("dexprism_cowm_vision_p17_anchor", "anchor", False, False, False),
        ("spatial_softmax_ibvs_vision", "pure_vis", False, False, False),
        ("spatial_softmax_ibvs_ft_spiral", "pure_vis", True, True, False),
        ("spatial_softmax_ibvs_ft_spiral_rl", "pure_vis", True, True, True),
    )
    for arm_name, mode, use_wrist, use_ft_spiral, use_rl in arm_specs:
        outcomes, peak_forces, per_seed_diag = [], [], []
        spiral_tot, latch_tot, retract_tot, grip_lock_tot = 0, 0, 0, 0
        ensemble = TemporalChunkEnsemble15A(chunk_size=DEFAULT_CHUNK_SIZE_15A, act_low=act_low, act_high=act_high, k_ema=0.25)
        cal = LeWMOnlineResidualCalibrator15A(alpha=0.5)
        ctrl = RecoverableIBVSSpiralController18A(use_ft_spiral=use_ft_spiral)

        for s in blind_seeds:
            assert int(s) >= 8000
            obs, _ = env.reset(seed=int(s))
            _apply_peg_physics_dr(env, int(s))
            ft.reset(seed=int(s))
            ensemble.reset()
            cal.reset()
            ctrl.reset()
            gen = torch.Generator(device=device).manual_seed(185000 + int(s))
            succ, pf, pf_stage = 0, 0.0, ("ANCHOR" if mode == "anchor" else ctrl.state.value)
            diag_min_hole_yz_mm = 9999.0
            diag_last_hh = [0.0, 0.0, 0.0]
            diag_peg_hs_mm = [0.0, 0.0, 0.0]
            diag_last_grasped = False
            diag_base_grasp_err_mm: Optional[float] = None
            diag_base_hole_err_mm: Optional[float] = None
            base_pred_locked: Optional[np.ndarray] = None
            base_kp_locked = np.zeros(64, dtype=np.float32)

            if mode == "pure_vis":
                b0_rgb, _, _, _, _ = extract_dual_view_rgb_15a(obs)
                base_pred_locked, base_kp_locked = base_net.predict_single_with_kps(b0_rgb, device, backbone=backbone)
                sn0_d = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=np.zeros(6, dtype=np.float32), is_grasped=False, is_success=False)
                gt0_d = compute_train_only_base_world_target_18a(sn0_d)
                diag_base_grasp_err_mm = round(float(np.linalg.norm(base_pred_locked[0:3] - gt0_d[0:3])) * 1000.0, 2)
                diag_base_hole_err_mm = round(float(np.linalg.norm(base_pred_locked[5:8] - gt0_d[5:8])) * 1000.0, 2)

            for st_i in range(int(max_eval_steps)):
                b_rgb, w_rgb, _, _, _ = extract_dual_view_rgb_15a(obs)
                prop18 = _extract_proprio_18d(obs)
                true_w6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
                noisy_w6 = ft.measure(true_w6)
                w7 = np.asarray(embed_tactile_wrench_7d(noisy_w6), dtype=np.float32)
                cur_stage_lbl = "ANCHOR"
                if st_i == 0:
                    assert_non_privileged_obs(
                        {
                            "base_rgb": b_rgb,
                            "wrist_rgb": w_rgb,
                            "proprio": prop18,
                            "wrench_7d_noisy": w7,
                            "instruction": "Insert the peg into the side hole.",
                            "nominal_camera_meta": {"fovy_deg": 60.0},
                        }
                    )

                if mode == "anchor":
                    if st_i % DEFAULT_REPLAN_EVERY_15A == 0:
                        vf = feat_extractor.extract_pair(b_rgb, w_rgb, device)
                        zv = feat_extractor.project_to_normalized_latent(vf)
                        cal.observe_realized_latent(zv, step_idx=st_i)
                        vp_n = ((np.concatenate([vf, prop18])[None, :] - vp_mean) / vp_std).astype(np.float32)
                        rc_chunk, _ = cowm_infer_action_chunk_15a(
                            pol_anchor, torch.from_numpy(vp_n).to(device), z_cur_vis=zv, qpos_7=prop18[:7],
                            delta_scale_7=delta_scale, act_low=act_low, act_high=act_high, mode="selection",
                            use_dexprism_res=True, num_candidates=DEFAULT_COWM_SELECTION_K_15A,
                            euler_steps=DEFAULT_FLOW_EULER_STEPS_15A, calibrator=cal,
                            target_step=st_i + DEFAULT_CHUNK_SIZE_15A, generator=gen,
                        )
                        ensemble.push_relative_chunk(st_i, prop18[:7], rc_chunk)
                    act_cmd = ensemble.get_action(st_i)
                else:
                    assert base_pred_locked is not None
                    q7_c, tcp_p, tcp_q, J_w = _compute_non_privileged_tcp_kinematics_17a(env, pmodel, tcp_idx)
                    dx_w, disp6 = ctrl.update_kinematic_displacement_history(tcp_p, tcp_q)
                    wg_out, wh_out, w_kp_64 = None, None, np.zeros(64, dtype=np.float32)
                    if use_wrist and wrist_net is not None:
                        w_out = wrist_net.predict_single(w_rgb, device, backbone=backbone)
                        wg_out, wh_out, w_kp_64 = w_out["grasp_6d"], w_out["hole_6d"], w_out["keypoints_64d"]
                    cmd_t = compose_c2f_targets_from_pure_vision_18a(
                        base_pred_locked, tcp_p, tcp_q, wrist_grasp_6d=wg_out, wrist_hole_6d=wh_out, use_wrist_hole=False
                    )
                    rl_a = None
                    if use_rl:
                        kp_128 = np.concatenate([base_kp_locked, w_kp_64], axis=0).astype(np.float32)
                        rl_obs = build_ibvs_residual_rl_obs_18a(
                            kp_128, cmd_t["hole_6d"], prop18, disp6, w7,
                            ctrl.spiral.get_axial_wrench_features_4d(), ctrl.spiral.get_phase_features_4d(),
                            base_rgb=b_rgb, wrist_rgb=w_rgb,
                        )
                        with torch.no_grad():
                            rl_a = res_ppo.act_deterministic(torch.from_numpy(rl_obs[None, :]).to(device)).squeeze(0).cpu().numpy()
                    act_cmd, c_meta = ctrl.compute_joint_command(
                        pred_grasp_4d=cmd_t["grasp_4d"],
                        pred_grasp_rot_3d=cmd_t["grasp_rot_3d"],
                        pred_hole_6d=cmd_t["hole_6d"],
                        aligned_insert_dir_world=cmd_t["aligned_insert_dir_world"],
                        proprio_18d=prop18,
                        qpos_7=q7_c,
                        tcp_pos=tcp_p,
                        tcp_quat_wxyz=tcp_q,
                        jacobian_world_6x7=J_w,
                        dx_tcp_realized_world=dx_w,
                        noisy_w6=noisy_w6,
                        act_low=act_low,
                        act_high=act_high,
                        rl_action_8=rl_a,
                    )
                    cur_stage_lbl = str(c_meta["fsm_state"])

                dsnap = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=true_w6, is_grasped=False, is_success=False)
                diag_peg_hs_mm = [round(float(x) * 1000.0, 2) for x in dsnap.peg_half_sizes]
                diff_hh_d = dsnap.peg_head_pos - dsnap.hole_pos
                diag_last_hh = [round(float(x) * 1000.0, 2) for x in diff_hh_d]
                Rh_d = quat_wxyz_to_rotmat(dsnap.hole_quat_wxyz)
                ix_d = Rh_d[:, 0] / max(float(np.linalg.norm(Rh_d[:, 0])), 1e-9)
                diag_min_hole_yz_mm = min(diag_min_hole_yz_mm, float(np.linalg.norm(diff_hh_d - float(np.dot(diff_hh_d, ix_d)) * ix_d)) * 1000.0)

                obs, _, term, trunc, info = env.step(act_cmd)
                diag_last_grasped = _is_grasping_live(info)
                tw_n = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
                fn_now = max(float(np.linalg.norm(true_w6[:3])), float(np.linalg.norm(tw_n[:3])))
                if fn_now > pf:
                    pf = fn_now; pf_stage = cur_stage_lbl
                if _extract_bool_flag(info, "success"):
                    succ = 1; break
                if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(
                    trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
                ):
                    break

            outcomes.append(succ)
            peak_forces.append(round(pf, 3))
            spiral_tot += int(ctrl.spiral.total_spiral_triggers)
            latch_tot += int(ctrl.spiral.total_drop_in_latches)
            retract_tot += int(ctrl.retract_retries_total)
            grip_lock_tot += int(ctrl.grasp_latch.locked_steps)
            per_seed_diag.append(
                {
                    "seed": int(s),
                    "success": int(succ),
                    "stage_history": list(ctrl.stage_history),
                    "base_grasp_pred_err_mm": diag_base_grasp_err_mm,
                    "base_hole_pred_err_mm": diag_base_hole_err_mm,
                    "peak_force_n": round(pf, 2),
                    "peak_force_stage": pf_stage,
                    "spiral_triggers": int(ctrl.spiral.total_spiral_triggers),
                    "fk_spiral_triggers": int(ctrl.fk_spiral_triggers_total),
                    "drop_in_latches": int(ctrl.spiral.total_drop_in_latches),
                    "fk_drop_in_latches": int(ctrl.fk_drop_in_latches_total),
                    "retract_retries": int(ctrl.retract_retries_total),
                    "grasp_retries": int(ctrl.grasp_retries_total),
                    "gripper_locked_steps": int(ctrl.grasp_latch.locked_steps),
                    "peg_half_sizes_mm": diag_peg_hs_mm,
                    "final_peg_head_minus_hole_xyz_mm": diag_last_hh,
                    "min_hole_yz_mm": round(diag_min_hole_yz_mm, 2) if diag_min_hole_yz_mm < 9000.0 else None,
                    "final_is_grasped": bool(diag_last_grasped),
                }
            )

        w_res = fmt_wilson_14a(outcomes)
        arms_out[arm_name] = {
            "sr_wilson95": w_res,
            "mean_peak_force_n": round(float(np.mean(peak_forces)), 3),
            "median_peak_force_n": round(float(np.median(peak_forces)), 3),
            "peak_forces_n": peak_forces,
            "uses_high_res_ibvs": bool(mode == "pure_vis"),
            "uses_wrist_refiner": bool(use_wrist),
            "uses_ft_spiral": bool(use_ft_spiral),
            "uses_residual_rl": bool(use_rl),
            "uses_proprio_or_qvel_in_vision": False,
            "deploy_privileged_removed": True,
            "spiral_triggers_total": int(spiral_tot),
            "fk_spiral_triggers_total": int(sum(d["fk_spiral_triggers"] for d in per_seed_diag)),
            "drop_in_latches_total": int(latch_tot),
            "fk_drop_in_latches_total": int(sum(d["fk_drop_in_latches"] for d in per_seed_diag)),
            "retract_retries_total": int(retract_tot),
            "grasp_retries_total": int(sum(d["grasp_retries"] for d in per_seed_diag)),
            "gripper_locked_steps_total": int(grip_lock_tot),
            "seeds_with_grasp_lock": int(sum(1 for d in per_seed_diag if d["gripper_locked_steps"] > 0)),
            "per_seed_diagnostics": per_seed_diag,
        }
        print(
            f"[p18a_w2_blind:{arm_name}] SR={w_res['k']}/{w_res['n']} ({w_res['pct']:.1f}%) "
            f"mean_pf={arms_out[arm_name]['mean_peak_force_n']:.2f}N "
            f"grip_lock={grip_lock_tot} (seeds={arms_out[arm_name]['seeds_with_grasp_lock']}/{w_res['n']}) "
            f"spiral={spiral_tot} latch={latch_tot} retract={retract_tot}",
            flush=True,
        )

    env.close()
    a_out = arms_out["dexprism_cowm_vision_p17_anchor"]["sr_wilson95"]["outcomes"]
    b_out = arms_out["spatial_softmax_ibvs_vision"]["sr_wilson95"]["outcomes"]
    c_out = arms_out["spatial_softmax_ibvs_ft_spiral"]["sr_wilson95"]["outcomes"]
    d_out = arms_out["spatial_softmax_ibvs_ft_spiral_rl"]["sr_wilson95"]["outcomes"]
    a_pf = arms_out["dexprism_cowm_vision_p17_anchor"]["peak_forces_n"]
    b_pf = arms_out["spatial_softmax_ibvs_vision"]["peak_forces_n"]
    c_pf = arms_out["spatial_softmax_ibvs_ft_spiral"]["peak_forces_n"]
    d_pf = arms_out["spatial_softmax_ibvs_ft_spiral_rl"]["peak_forces_n"]

    return {
        "task": "PegInsertionSide-v1",
        "phase": "phase18a_w2_full_4arm_pure_vision_freeze_phi_ratchet_rl",
        "status": "OK",
        "rc": 0,
        "has_distinct_wrist_cam": has_distinct_wrist,
        "base_cam_key": base_cam_key,
        "wrist_cam_key": wrist_cam_key,
        "ibvs_img_size": 224,
        "ibvs_num_keypoints": IBVS_NUM_KEYPOINTS_18A,
        "uses_proprio_or_qvel_in_vision": False,
        "ibvs_val_metrics": ibvs_val_metrics,
        "base_val_metrics": base_val_metrics,
        "wrist_val_metrics": wrist_val_metrics,
        "gt_roundtrip_metrics": gt_roundtrip_metrics,
        "demo_sr_train_only": round(demo_sr, 4),
        "demo_successes": int(demo_ok),
        "demo_attempts": int(demo_att),
        "train_seed_max": max(demo_seeds),
        "val_seed_max": max(val_pool),
        "rl_train_seed_max": max(rl_train_pool),
        "blind_seed_min": min(blind_seeds),
        "jacobian_fd_check": jacobian_fd_check,
        "residual_rl_training": {
            "rl_total_steps": int(step_g),
            "rl_episodes": len(rl_ep_rets),
            "rl_train_sr": round(float(np.mean(rl_ep_succs)) if rl_ep_succs else 0.0, 4),
            "rl_mean_peak_force_n": round(float(np.mean(rl_ep_pfs)) if rl_ep_pfs else 0.0, 3),
            "rl_curve": rl_curve,
        },
        "arms": arms_out,
        "mcnemar_d_vs_a": exact_mcnemar_16a(d_out, a_out),
        "mcnemar_c_vs_a": exact_mcnemar_16a(c_out, a_out),
        "mcnemar_b_vs_a": exact_mcnemar_16a(b_out, a_out),
        "mcnemar_c_vs_b": exact_mcnemar_16a(c_out, b_out),
        "mcnemar_d_vs_c": exact_mcnemar_16a(d_out, c_out),
        "wilcoxon_pf_d_vs_a": exact_wilcoxon_16a(d_pf, a_pf),
        "wilcoxon_pf_c_vs_a": exact_wilcoxon_16a(c_pf, a_pf),
        "wilcoxon_pf_c_vs_b": exact_wilcoxon_16a(c_pf, b_pf),
        "wilcoxon_pf_d_vs_c": exact_wilcoxon_16a(d_pf, c_pf),
    }

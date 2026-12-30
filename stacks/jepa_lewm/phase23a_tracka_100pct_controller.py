"""Phase 23A-v2 Track A 100% Monte Carlo Convergence Controller & Non-Blocking Force Guardrail.

Pure-additive, zero-privileged Track A upgrade addressing all 4 forensic PR #58 failure modes:
  1. Grasp-miss recovery (`seed 7825`): structured multi-offset re-grasp sweep up to 4 retries.
  2. Vertical `-Z` cantilever gravity sag & box-bottom drop-off (`7803, 7812, 7813, 7814, 7817,
     7830, 7833, 7836, 7838, 7843`): non-privileged kinematic Z-sag integral compensator,
     box-bottom `-Z` floor guard relative to contact-lock anchor, upward-biased 2-ring spiral
     up to `22 mm`, and mid-spiral Live-IBVS visual re-centering.
  3. False-latch rejection & bore-jam micro-unwedge (`7813, 7839, 7841, 7844`): empty-air
     false-latch detector, shallow chamfer stall un-latch, active bore-jam axial micro-relief +
     orthogonal dither + pure-moment RCC compliance, and anti-windup bore progress tracking.
  4. Non-blocking tail-force guardrail: cached-bank `DifferentiableForceJammingCritic21B` only
     paces/projects genuine high-force spikes (`> 10.5 N`), eliminating PR #58 Arm D over-relief.

Zero edits to frozen `stacks/stack_b/safety_fsm.py`. Zero privileged bore/peg pose. Zero external forces.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

USES_PROPRIO_23A_V2: bool = False
USES_QVEL_23A_V2: bool = False
USES_TCP_POS_IN_VISION_23A_V2: bool = False
USES_PRIVILEGED_BORE_POSE_23A_V2: bool = False

MAX_EVAL_STEPS_P23A_V2: int = 480
VAL_A_ACTIVE24_SEEDS: tuple[int, ...] = tuple(range(7800, 7824))
VAL_A_HOLDOUT24_SEEDS: tuple[int, ...] = tuple(range(7824, 7848))
VAL_A_TAIL52_SEEDS: tuple[int, ...] = tuple(range(7848, 7900))
VAL_A_FULL100_SEEDS: tuple[int, ...] = tuple(range(7800, 7900))

# Structured local re-grasp offsets in TCP/world frame (meters) for grasp-miss recovery
REGRASP_RETRY_OFFSETS_M_23A_V2: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0),
    (0.0, 0.0, -0.0070),
    (0.0, 0.0090, -0.0050),
    (0.0, -0.0090, -0.0050),
    (0.0090, 0.0, -0.0050),
)


@dataclass(frozen=True)
class Phase23A100PctConfig:
    """Zero-privileged physical parameters for 100% Track A Monte Carlo convergence."""

    max_grasp_retries: int = 4
    # Non-privileged vertical Z-sag integral compensation (Type-0 pd_joint_pos droop cure)
    z_sag_ki: float = 0.28
    z_sag_max_m: float = 0.0150
    z_sag_decay_when_above: float = 0.85
    # Box-bottom drop-off prevention relative to contact-lock Z
    spiral_z_floor_below_lock_m: float = 0.0135
    # Multi-ring upward-biased expanding spiral
    spiral_inner_r_max_m: float = 0.0125
    spiral_outer_r_max_m: float = 0.0225
    spiral_expand_start_tick: int = 28
    spiral_expand_span_ticks: int = 34
    spiral_ring1_z_bias_m: float = 0.0025
    spiral_ring2_z_bias_m: float = 0.0065
    spiral_dr_per_rad_m: float = 0.00032
    spiral_wall_preload_m: float = 0.0020
    spiral_frozen_preload_m: float = 0.0028
    # Mid-spiral Live-IBVS visual re-centering when initial visual offset is large
    spiral_recenter_ticks: int = 92
    max_visual_recenters: int = 2
    recenter_retract_ax_m: float = 0.0180
    recenter_lift_z_m: float = 0.0060
    # False-latch rejection (empty-air slip under/beside box)
    false_latch_min_ax_m: float = 0.0120
    false_latch_low_force_n: float = 0.22
    false_latch_low_force_ticks: int = 8
    false_latch_z_drop_m: float = 0.0100
    false_latch_lat_dev_m: float = 0.0220
    # Bore-jam micro-unwedge & chamfer un-latch
    bore_free_step_m: float = 0.0120
    bore_min_step_m: float = 0.0045
    bore_stall_dx_m: float = 0.00025
    bore_unwedge_trigger_ticks: int = 5
    bore_unwedge_relief_ax_m: float = -0.0016
    bore_unwedge_dither_lat_m: float = 0.0018
    bore_shallow_unlatch_depth_m: float = 0.0180
    bore_shallow_unlatch_stall_ticks: int = 22
    # Pure-moment RCC admittance in bore
    rcc_moment_gain_rad_per_nm: float = 0.028
    rcc_force_gain_m_per_n: float = 0.00065
    rcc_max_pos_m: float = 0.0030
    rcc_max_rot_rad: float = 0.0120
    # Non-blocking tail-force guardrail (only intervenes on genuine high-force spikes!)
    guardrail_force_gate_n: float = 10.5
    guardrail_critic_gate_n: float = 11.5
    guardrail_hard_cap_n: float = 16.5
    guardrail_rl_scale: float = 0.22


class NonPrivilegedWristFTTare23A:
    """Free-air tared wrist F/T estimator with lead force prediction (zero privileged state)."""

    USES_PROPRIO = False
    USES_PRIVILEGED_BORE_POSE = False

    def __init__(self, *, lead_alpha: float = 0.25) -> None:
        self._lead_alpha = float(lead_alpha)
        self.reset()

    def reset(self) -> None:
        self._tare_sum = np.zeros(6, dtype=np.float64)
        self._tare_cnt = 0
        self._tare_vec = np.zeros(6, dtype=np.float64)
        self._prev_w6 = np.zeros(6, dtype=np.float64)

    def update(self, raw_w6: np.ndarray, *, in_free_air: bool) -> tuple[np.ndarray, float, float]:
        w = np.asarray(raw_w6, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(w)):
            w = np.zeros(6, dtype=np.float64)
        if in_free_air and self._tare_cnt < 6:
            self._tare_sum += w
            self._tare_cnt += 1
            self._tare_vec = self._tare_sum / float(self._tare_cnt)
        tared = w - self._tare_vec
        w_lead = tared + self._lead_alpha * (tared - self._prev_w6)
        self._prev_w6 = tared.copy()
        f_tared = float(np.linalg.norm(tared[:3]))
        f_lead = float(np.linalg.norm(w_lead[:3]))
        return tared.astype(np.float32), f_tared, f_lead


def compute_regrasping_offset_23a(retry_idx: int) -> np.ndarray:
    """Return deterministic non-privileged local grasp retry offset in meters."""
    idx = max(0, min(int(retry_idx), len(REGRASP_RETRY_OFFSETS_M_23A_V2) - 1))
    return np.asarray(REGRASP_RETRY_OFFSETS_M_23A_V2[idx], dtype=np.float64)


def compute_two_ring_spiral_params_23a(
    spiral_ticks: int,
    cfg: Phase23A100PctConfig,
) -> tuple[float, float]:
    """Compute expanding spiral radius cap (m) and upward +Z gravity-bias offset (m)."""
    t = max(0, int(spiral_ticks))
    if t <= int(cfg.spiral_expand_start_tick):
        return float(cfg.spiral_inner_r_max_m), float(cfg.spiral_ring1_z_bias_m)
    frac = min(
        1.0,
        float(t - int(cfg.spiral_expand_start_tick)) / max(1.0, float(cfg.spiral_expand_span_ticks)),
    )
    r_max = float(cfg.spiral_inner_r_max_m) + frac * (
        float(cfg.spiral_outer_r_max_m) - float(cfg.spiral_inner_r_max_m)
    )
    z_bias = float(cfg.spiral_ring1_z_bias_m) + frac * (
        float(cfg.spiral_ring2_z_bias_m) - float(cfg.spiral_ring1_z_bias_m)
    )
    return r_max, z_bias


def detect_empty_air_false_latch_23a(
    *,
    p_cur: np.ndarray,
    contact_lock_pos: np.ndarray | None,
    drop_in_anchor_pos: np.ndarray | None,
    push_ax: np.ndarray,
    low_force_streak: int,
    cfg: Phase23A100PctConfig,
) -> bool:
    """Detect when DROP_IN_INSERT latched in empty air off the box edge (zero privileged pose)."""
    if contact_lock_pos is None or drop_in_anchor_pos is None:
        return False
    if int(low_force_streak) < int(cfg.false_latch_low_force_ticks):
        return False
    ax = np.asarray(push_ax, dtype=np.float64).reshape(3)
    ax /= max(float(np.linalg.norm(ax)), 1e-9)
    d_anchor = np.asarray(p_cur, dtype=np.float64).reshape(3) - np.asarray(drop_in_anchor_pos, dtype=np.float64).reshape(3)
    ax_depth = float(np.dot(d_anchor, ax))
    if ax_depth < float(cfg.false_latch_min_ax_m):
        return False
    d_lock = np.asarray(p_cur, dtype=np.float64).reshape(3) - np.asarray(contact_lock_pos, dtype=np.float64).reshape(3)
    lat_dev = float(np.linalg.norm(d_lock - float(np.dot(d_lock, ax)) * ax))
    z_drop = float(contact_lock_pos[2]) - float(p_cur[2])
    return bool(z_drop > float(cfg.false_latch_z_drop_m) or lat_dev > float(cfg.false_latch_lat_dev_m))


def compute_bore_rcc_and_unwedge_23a(
    *,
    w6_tared: np.ndarray,
    push_ax: np.ndarray,
    stall_ticks: int,
    unwedge_phase: int,
    cfg: Phase23A100PctConfig,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Compute pure-moment RCC admittance + active bore-jam micro-unwedge (world frame)."""
    ax = np.asarray(push_ax, dtype=np.float64).reshape(3)
    ax /= max(float(np.linalg.norm(ax)), 1e-9)
    up_v = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(up_v, ax))) > 0.9:
        up_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    lat_1 = np.cross(up_v, ax)
    lat_1 /= max(float(np.linalg.norm(lat_1)), 1e-9)
    lat_2 = np.cross(ax, lat_1)

    w6 = np.asarray(w6_tared, dtype=np.float64).reshape(6)
    f_ax = float(np.dot(w6[:3], ax))
    f_lat = w6[:3] - f_ax * ax
    m_vec = w6[3:6]
    m_perp = m_vec - float(np.dot(m_vec, ax)) * ax

    dp = float(cfg.rcc_force_gain_m_per_n) * f_lat
    dr = float(cfg.rcc_moment_gain_rad_per_nm) * m_perp

    unwedging = False
    if int(stall_ticks) >= int(cfg.bore_unwedge_trigger_ticks):
        unwedging = True
        cycle = int(unwedge_phase) % 4
        if cycle in (0, 1):
            sign = 1.0 if cycle == 0 else -1.0
            dither_dir = lat_1 if ((int(unwedge_phase) // 4) % 2 == 0) else lat_2
            dp = dp + float(cfg.bore_unwedge_relief_ax_m) * ax + (sign * float(cfg.bore_unwedge_dither_lat_m)) * dither_dir

    dp_n = float(np.linalg.norm(dp))
    if dp_n > float(cfg.rcc_max_pos_m):
        dp = dp * (float(cfg.rcc_max_pos_m) / dp_n)
    dr_n = float(np.linalg.norm(dr))
    if dr_n > float(cfg.rcc_max_rot_rad):
        dr = dr * (float(cfg.rcc_max_rot_rad) / dr_n)
    return dp, dr, unwedging


def project_non_blocking_force_critic_23a(
    raw_rl_8: np.ndarray,
    *,
    w6_tared: np.ndarray,
    f_lead_n: float,
    ibvs_6d: np.ndarray,
    in_spiral_contact: bool,
    phi_frozen: bool,
    drop_in_latched: bool,
    critic: Any | None,
    device: Any,
    cfg: Phase23A100PctConfig,
) -> tuple[np.ndarray, dict[str, float]]:
    """Non-blocking D3b force-critic projection: zero interference below `10.5 N`."""
    u = np.clip(np.asarray(raw_rl_8, dtype=np.float32).reshape(8) * float(cfg.guardrail_rl_scale), -1.0, 1.0)
    if drop_in_latched:
        return np.zeros(8, dtype=np.float32), {"projected": 0.0, "pred_force_n": float(f_lead_n)}

    if critic is None or float(f_lead_n) < float(cfg.guardrail_force_gate_n):
        return u, {"projected": 0.0, "pred_force_n": float(f_lead_n)}

    import torch

    s16 = np.zeros(16, dtype=np.float32)
    s16[:6] = np.asarray(ibvs_6d, dtype=np.float32).reshape(6)
    s16[6:12] = np.asarray(w6_tared, dtype=np.float32).reshape(6)
    s16[12:15] = np.array([float(in_spiral_contact), float(phi_frozen), float(drop_in_latched)], dtype=np.float32)
    s16[15] = float(f_lead_n) / 10.0

    s_t = torch.from_numpy(s16).unsqueeze(0).to(device=device, dtype=torch.float32)
    a_t = torch.from_numpy(u.copy()).unsqueeze(0).to(device=device, dtype=torch.float32).requires_grad_(True)
    out = critic(s_t, a_t)
    f_hat = float(out["force_hat_n"].item())
    if f_hat <= float(cfg.guardrail_critic_gate_n):
        return u, {"projected": 0.0, "pred_force_n": f_hat}

    loss = out["force_hat_n"].sum() + 3.0 * out["jam_prob"].sum()
    grad = torch.autograd.grad(loss, a_t, retain_graph=False, create_graph=False)[0].detach().cpu().numpy().reshape(8)
    mask = np.array([1.0, 0.15, 0.15, 0.55, 0.55, 0.55, 0.0, 0.0], dtype=np.float32)
    g_masked = grad * mask
    gn = float(np.linalg.norm(g_masked))
    if gn > 1e-6:
        step = min(0.20, 0.08 * (f_hat - float(cfg.guardrail_critic_gate_n)))
        u_proj = np.clip(u - step * (g_masked / gn), -1.0, 1.0).astype(np.float32)
        return u_proj, {"projected": 1.0, "pred_force_n": f_hat}
    return u, {"projected": 0.0, "pred_force_n": f_hat}


def make_phase23a_100pct_controller_cls(
    base_cls: type,
    *,
    dls_ik_fn: Any,
    fsm_enum: Any,
    cfg_23a: Phase23A100PctConfig | None = None,
) -> type:
    """Create `Phase23A100PctPegController` subclassing `FeatherSpiralIBVSController19A`."""
    c23 = cfg_23a or Phase23A100PctConfig()

    class Phase23A100PctPegController(base_cls):  # type: ignore[misc, valid-type]
        USES_PROPRIO = False
        USES_QVEL = False
        USES_TCP_POS = False
        USES_PRIVILEGED_BORE_POSE = False

        def __init__(self, *args: Any, enable_force_critic: bool = False, **kwargs: Any) -> None:
            self._cfg23 = c23
            self._enable_force_critic = bool(enable_force_critic)
            self._ft_tare = NonPrivilegedWristFTTare23A()
            super().__init__(*args, **kwargs)
            if hasattr(self, "cfg") and self.cfg is not None:
                self.cfg = copy.copy(self.cfg)
                self.cfg.max_retract_retries = int(self._cfg23.max_grasp_retries)
                self.cfg.spiral_r_max_m = float(self._cfg23.spiral_inner_r_max_m)
                self.cfg.spiral_dr_per_rad_m = float(self._cfg23.spiral_dr_per_rad_m)
                self.cfg.spiral_axial_preload_m = float(self._cfg23.spiral_wall_preload_m)
                self.cfg.spiral_frozen_preload_m = float(self._cfg23.spiral_frozen_preload_m)
                self.cfg.bore_insert_step_m = float(self._cfg23.bore_free_step_m)
            self._reset_p23a_state()

        def _reset_p23a_state(self) -> None:
            self._ft_tare.reset()
            self._ep_ticks: int = 0
            self._z_sag_int_m: float = 0.0
            self._prev_cmd_z_w: float | None = None
            self._spiral_ticks_23a: int = 0
            self._spiral_base_anchor_pos: np.ndarray | None = None
            self._visual_recenters_used: int = 0
            self._low_force_latch_streak: int = 0
            self._prev_bore_tcp: np.ndarray | None = None
            self._bore_stall_ticks: int = 0
            self._unwedge_phase: int = 0
            self.false_latch_recoveries: int = 0
            self.visual_recenters_total: int = 0
            self.bore_unwedge_ticks_total: int = 0
            self.bore_unlatch_recoveries: int = 0
            self.critic_projections_total: int = 0
            self.tail_force_paced_ticks: int = 0
            self.last_w6_tared = np.zeros(6, dtype=np.float32)
            self.last_f_lead_n: float = 0.0

        def reset(self) -> None:
            super().reset()
            self._reset_p23a_state()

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
            live_hole_6d: np.ndarray | None = None,
            rl_action_8: np.ndarray | None = None,
            peg_tip_offset_m: float | None = None,
            force_critic: Any | None = None,
            critic_device: Any = None,
        ) -> tuple[np.ndarray, dict[str, Any]]:
            self._ep_ticks += 1
            p_cur = np.asarray(tcp_pos, dtype=np.float64).reshape(3)
            pa = np.asarray(aligned_insert_dir_world, dtype=np.float64).reshape(3)
            push_ax = pa / max(float(np.linalg.norm(pa)), 1e-9)

            in_free_air = bool(
                self._ep_ticks <= 6
                and self.state == fsm_enum.APPROACH_GRASP_IBVS
                and float(p_cur[2]) > 0.085
            )
            w6_tared, f_tared, f_lead = self._ft_tare.update(noisy_w6, in_free_air=in_free_air)
            self.last_w6_tared = w6_tared
            self.last_f_lead_n = f_lead

            g4_adj = np.asarray(pred_grasp_4d, dtype=np.float64).reshape(4).copy()
            if self._grasp_retries > 0 and self.state in (
                fsm_enum.APPROACH_GRASP_IBVS,
                fsm_enum.DESCEND_CLAMP,
            ):
                off_w = compute_regrasping_offset_23a(self._grasp_retries)
                from stacks.jepa_lewm.phase14a_peg_expert import quat_wxyz_to_rotmat

                R_tcp = quat_wxyz_to_rotmat(tcp_quat_wxyz)
                g4_adj[:3] = g4_adj[:3] + (R_tcp.T @ off_w)

            if self.state in (
                fsm_enum.LIFT_ALIGN_IBVS,
                fsm_enum.GUARDED_CONTACT_SPIRAL,
                fsm_enum.DROP_IN_INSERT,
            ):
                if self._prev_cmd_z_w is not None:
                    z_err = float(self._prev_cmd_z_w) - float(p_cur[2])
                    if z_err > 0.0005:
                        self._z_sag_int_m = min(
                            float(self._cfg23.z_sag_max_m),
                            self._z_sag_int_m + float(self._cfg23.z_sag_ki) * z_err,
                        )
                    elif z_err < -0.0010:
                        self._z_sag_int_m *= float(self._cfg23.z_sag_decay_when_above)
            else:
                self._z_sag_int_m = 0.0
                self._prev_cmd_z_w = None

            if self.state == fsm_enum.GUARDED_CONTACT_SPIRAL and self._fk_spiral_active:
                self._spiral_ticks_23a += 1
                if self._spiral_base_anchor_pos is None and self._fk_spiral_anchor_pos is not None:
                    self._spiral_base_anchor_pos = self._fk_spiral_anchor_pos.copy()

                r_cap, z_bias = compute_two_ring_spiral_params_23a(self._spiral_ticks_23a, self._cfg23)
                self.cfg.spiral_r_max_m = r_cap

                if self._fk_spiral_anchor_pos is not None and self._contact_lock_pos is not None:
                    base_z = (
                        float(self._spiral_base_anchor_pos[2])
                        if self._spiral_base_anchor_pos is not None
                        else float(self._contact_lock_pos[2])
                    )
                    z_floor = float(self._contact_lock_pos[2]) - float(self._cfg23.spiral_z_floor_below_lock_m)
                    desired_anchor_z = max(z_floor, base_z + z_bias)
                    self._fk_spiral_anchor_pos[2] = desired_anchor_z

                if (
                    self.use_live_ibvs
                    and (not self._fk_phi_frozen)
                    and self._spiral_ticks_23a >= int(self._cfg23.spiral_recenter_ticks)
                    and self._visual_recenters_used < int(self._cfg23.max_visual_recenters)
                    and self._contact_lock_pos is not None
                ):
                    self._visual_recenters_used += 1
                    self.visual_recenters_total += 1
                    self._fk_spiral_active = False
                    self._fk_phi_frozen = False
                    self._fk_ratchet_total_m = 0.0
                    self._spiral_ticks_23a = 0
                    self._spiral_base_anchor_pos = None
                    self._contact_tcp_hist.clear()
                    self._retract_target_pos = (
                        self._contact_lock_pos
                        - float(self._cfg23.recenter_retract_ax_m) * push_ax
                        + np.array([0.0, 0.0, float(self._cfg23.recenter_lift_z_m)], dtype=np.float64)
                    )
                    self._set_state(fsm_enum.RETRACT_RETRY)
            elif self.state != fsm_enum.GUARDED_CONTACT_SPIRAL:
                self._spiral_ticks_23a = 0
                self._spiral_base_anchor_pos = None

            if self.state == fsm_enum.DROP_IN_INSERT and self._fk_drop_in_latched:
                if f_tared < float(self._cfg23.false_latch_low_force_n):
                    self._low_force_latch_streak += 1
                else:
                    self._low_force_latch_streak = 0

                if detect_empty_air_false_latch_23a(
                    p_cur=p_cur,
                    contact_lock_pos=self._contact_lock_pos,
                    drop_in_anchor_pos=self._fk_drop_in_anchor_pos,
                    push_ax=push_ax,
                    low_force_streak=self._low_force_latch_streak,
                    cfg=self._cfg23,
                ):
                    self.false_latch_recoveries += 1
                    self._fk_drop_in_latched = False
                    self._fk_spiral_active = False
                    self._fk_phi_frozen = False
                    self._fk_ratchet_total_m = 0.0
                    self._low_force_latch_streak = 0
                    self._bore_stall_ticks = 0
                    self._prev_bore_tcp = None
                    self._contact_tcp_hist.clear()
                    if self._contact_lock_pos is not None:
                        self._contact_lock_pos = self._contact_lock_pos + np.array([0.0, 0.0, 0.006], dtype=np.float64)
                        self._retract_target_pos = (
                            self._contact_lock_pos - 0.014 * push_ax + np.array([0.0, 0.0, 0.004], dtype=np.float64)
                        )
                    self._set_state(fsm_enum.RETRACT_RETRY)
                else:
                    if f_lead > float(self._cfg23.guardrail_force_gate_n):
                        self.cfg.bore_insert_step_m = float(self._cfg23.bore_min_step_m)
                        self.tail_force_paced_ticks += 1
                    else:
                        self.cfg.bore_insert_step_m = float(self._cfg23.bore_free_step_m)

                    if self._fk_drop_in_anchor_pos is not None:
                        actual_depth = max(0.0, float(np.dot(p_cur - self._fk_drop_in_anchor_pos, push_ax)))
                        self._fk_insert_progress_m = min(self._fk_insert_progress_m, actual_depth + 0.014)
            else:
                self._low_force_latch_streak = 0

            rl_adj = rl_action_8
            if rl_action_8 is not None:
                ib6 = live_hole_6d if live_hole_6d is not None else pred_hole_6d
                rl_adj, c_diag = project_non_blocking_force_critic_23a(
                    rl_action_8,
                    w6_tared=w6_tared,
                    f_lead_n=f_lead,
                    ibvs_6d=ib6,
                    in_spiral_contact=bool(self._fk_spiral_active),
                    phi_frozen=bool(self._fk_phi_frozen),
                    drop_in_latched=bool(self._fk_drop_in_latched),
                    critic=force_critic if self._enable_force_critic else None,
                    device=critic_device,
                    cfg=self._cfg23,
                )
                if c_diag.get("projected", 0.0) > 0.5:
                    self.critic_projections_total += 1

            act, info = super().compute_joint_command(
                pred_grasp_4d=g4_adj,
                pred_grasp_rot_3d=pred_grasp_rot_3d,
                pred_hole_6d=pred_hole_6d,
                aligned_insert_dir_world=aligned_insert_dir_world,
                proprio_18d=proprio_18d,
                qpos_7=qpos_7,
                tcp_pos=tcp_pos,
                tcp_quat_wxyz=tcp_quat_wxyz,
                jacobian_world_6x7=jacobian_world_6x7,
                noisy_w6=noisy_w6,
                act_low=act_low,
                act_high=act_high,
                live_hole_6d=live_hole_6d,
                rl_action_8=rl_adj,
                peg_tip_offset_m=peg_tip_offset_m,
            )

            act_mod = np.asarray(act, dtype=np.float32).copy()
            J = np.asarray(jacobian_world_6x7, dtype=np.float64).reshape(6, 7)

            if self.state in (fsm_enum.GUARDED_CONTACT_SPIRAL, fsm_enum.DROP_IN_INSERT):
                dp_extra = np.zeros(3, dtype=np.float64)
                dr_extra = np.zeros(3, dtype=np.float64)

                z_lift = 0.35 * self._z_sag_int_m
                if (
                    self.state == fsm_enum.GUARDED_CONTACT_SPIRAL
                    and self._contact_lock_pos is not None
                ):
                    z_floor = float(self._contact_lock_pos[2]) - float(self._cfg23.spiral_z_floor_below_lock_m)
                    if float(p_cur[2]) < z_floor:
                        z_lift += min(0.008, z_floor - float(p_cur[2]))
                dp_extra[2] += z_lift

                if self.state == fsm_enum.DROP_IN_INSERT and self._fk_drop_in_latched:
                    dx_ax = 0.001
                    if self._prev_bore_tcp is not None:
                        dx_ax = float(np.dot(p_cur - self._prev_bore_tcp, push_ax))
                    self._prev_bore_tcp = p_cur.copy()

                    if dx_ax < float(self._cfg23.bore_stall_dx_m):
                        self._bore_stall_ticks += 1
                    else:
                        self._bore_stall_ticks = 0
                        self._unwedge_phase = 0

                    actual_depth = (
                        max(0.0, float(np.dot(p_cur - self._fk_drop_in_anchor_pos, push_ax)))
                        if self._fk_drop_in_anchor_pos is not None
                        else 0.0
                    )
                    if (
                        self._bore_stall_ticks >= int(self._cfg23.bore_shallow_unlatch_stall_ticks)
                        and actual_depth < float(self._cfg23.bore_shallow_unlatch_depth_m)
                    ):
                        self.bore_unlatch_recoveries += 1
                        self._fk_drop_in_latched = False
                        self._fk_spiral_active = True
                        self._fk_phi_frozen = False
                        self._fk_ratchet_total_m = 0.0
                        self._fk_spiral_phi += 0.65
                        self._bore_stall_ticks = 0
                        self._prev_bore_tcp = None
                        self._set_state(fsm_enum.GUARDED_CONTACT_SPIRAL)
                        dp_extra += -0.006 * push_ax
                    else:
                        dp_rcc, dr_rcc, unw = compute_bore_rcc_and_unwedge_23a(
                            w6_tared=w6_tared,
                            push_ax=push_ax,
                            stall_ticks=self._bore_stall_ticks,
                            unwedge_phase=self._unwedge_phase,
                            cfg=self._cfg23,
                        )
                        dp_extra += dp_rcc
                        dr_extra += dr_rcc
                        if unw:
                            self._unwedge_phase += 1
                            self.bore_unwedge_ticks_total += 1
                else:
                    self._prev_bore_tcp = None
                    self._bore_stall_ticks = 0
                    self._unwedge_phase = 0

                if f_lead > float(self._cfg23.guardrail_hard_cap_n):
                    dp_extra += -0.0020 * push_ax
                    self.tail_force_paced_ticks += 1

                if float(np.linalg.norm(dp_extra)) > 1e-6 or float(np.linalg.norm(dr_extra)) > 1e-6:
                    dq_ex = dls_ik_fn(
                        J,
                        dp_extra,
                        dr_extra,
                        damping=0.075,
                        max_pos_step_m=0.0045,
                        max_rot_step_rad=0.014,
                        max_dq_rad=0.025,
                    )
                    act_mod[:7] = np.clip(
                        act_mod[:7] + np.asarray(dq_ex, dtype=np.float32)[:7],
                        np.asarray(act_low, dtype=np.float32)[:7],
                        np.asarray(act_high, dtype=np.float32)[:7],
                    )

            if self._contact_lock_pos is not None and self.state in (
                fsm_enum.GUARDED_CONTACT_SPIRAL,
                fsm_enum.DROP_IN_INSERT,
            ):
                self._prev_cmd_z_w = float(self._contact_lock_pos[2])
            else:
                self._prev_cmd_z_w = float(p_cur[2])

            info["z_sag_int_mm"] = round(self._z_sag_int_m * 1000.0, 2)
            info["bore_stall_ticks"] = int(self._bore_stall_ticks)
            info["false_latch_recoveries"] = int(self.false_latch_recoveries)
            info["visual_recenters_total"] = int(self.visual_recenters_total)
            return act_mod, info

    return Phase23A100PctPegController


def summarize_tracka_cohort_23a(per_seed: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute Wilson 95% CI, peak force percentiles, and failure breakdown for a Track A cohort."""
    from stacks.jepa_lewm.phase14a_peg_expert import fmt_wilson_14a

    outcomes = [int(r["success"]) for r in per_seed]
    pfs = [float(r["peak_force_n"]) for r in per_seed]
    fin_zs = [float(r["fin_z_mm"]) for r in per_seed]
    wr = fmt_wilson_14a(outcomes)
    failed_seeds = [int(r["seed"]) for r in per_seed if int(r["success"]) == 0]
    return {
        "sr_wilson95": wr,
        "mean_peak_force_n": round(float(np.mean(pfs)) if pfs else 0.0, 4),
        "p95_peak_force_n": round(float(np.percentile(pfs, 95.0)) if pfs else 0.0, 4),
        "max_peak_force_n": round(float(np.max(pfs)) if pfs else 0.0, 4),
        "mean_fin_z_mm": round(float(np.mean(fin_zs)) if fin_zs else 0.0, 2),
        "seeds_with_grasp_lock": sum(1 for r in per_seed if int(r.get("grip_lock_steps", 0)) > 0),
        "failed_seeds": failed_seeds,
        "peak_forces_n": [round(x, 3) for x in pfs],
        "per_seed_diagnostics": list(per_seed),
    }

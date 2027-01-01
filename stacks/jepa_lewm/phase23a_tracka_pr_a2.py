"""Phase 23A-A2 Track A: Disjoint train_p21a DAgger Visuo-Wrench Calibrator + Gravity-Preserving Force-Safe Controller."""
from __future__ import annotations
import copy, math
from dataclasses import dataclass
from typing import Any
import numpy as np, torch, torch.nn as nn

USES_PROPRIO_23A_A2 = USES_QVEL_23A_A2 = USES_TCP_POS_IN_VISION_23A_A2 = USES_PRIVILEGED_BORE_POSE_23A_A2 = False
MAX_EVAL_STEPS_P23A_A2, VAL_A_FULL100_SEEDS_A2 = 580, tuple(range(7800, 7900))
TRAIN_P21A_R1_SEEDS_A2, TRAIN_P21A_R2_SEEDS_A2, TRAIN_P21A_HOLDOUT_SEEDS_A2 = tuple(range(20000, 20048)), tuple(range(20048, 20068)), tuple(range(20068, 20080))
REGRASP_OFFSETS_M_A2 = ((0.0, 0.0, 0.0), (0.0, 0.0085, 0.0010), (0.0, -0.0085, 0.0010), (0.0095, 0.0, 0.0010), (-0.0095, 0.0, 0.0010), (0.0070, 0.0070, 0.0015), (-0.0070, -0.0070, 0.0015))

@dataclass(frozen=True)
class Phase23AA2Config:
    max_grasp_retries: int = 6; spiral_z_floor_below_lock_m: float = 0.0135; spiral_ring1_z_bias_m: float = 0.0022; spiral_ring2_z_bias_m: float = 0.0058
    spiral_inner_r_m: float = 0.0120; spiral_outer_r_m: float = 0.0210; spiral_fine_ticks: int = 92; spiral_expand_span: int = 75
    spiral_dr_inner_m: float = 0.00019; spiral_dr_outer_m: float = 0.00028; spiral_wall_preload_m: float = 0.0019; spiral_frozen_preload_m: float = 0.0027
    spiral_roll_shimmer_rad: float = 0.012; spiral_recenter_ticks: int = 185; max_visual_recenters: int = 2; recenter_retract_ax_m: float = 0.0180; recenter_lift_z_m: float = 0.0055
    bore_free_step_m: float = 0.0100; bore_mid_step_m: float = 0.0038; bore_hi_step_m: float = 0.0008; bore_anti_windup_m: float = 0.0045
    bore_stall_dx_m: float = 0.00025; bore_unwedge_ticks: int = 4; shallow_unlatch_ticks: int = 26; shallow_unlatch_depth_m: float = 0.0130
    rcc_moment_gain: float = 0.030; rcc_roll_gain: float = 0.020; rcc_force_gain: float = 0.00070; rcc_max_pos_m: float = 0.0032; rcc_max_rot_rad: float = 0.016
    low_z_slew_z_m: float = 0.082; grasp_max_down_step_m: float = 0.0030; contact_max_dact_rad: float = 0.028
    grasp_top_abort_force_n: float = 9.5; windup_block_force_n: float = 9.0; force_relief_gate_n: float = 12.2; critic_gate_n: float = 10.8

class WristFTTare23AA2:
    USES_PROPRIO = USES_PRIVILEGED_BORE_POSE = False
    def __init__(self) -> None: self.reset()
    def reset(self) -> None: self._sum, self._cnt, self._tare, self._prev = np.zeros(6), 0, np.zeros(6), np.zeros(6)
    def update(self, raw_w6: np.ndarray, *, in_free_air: bool) -> tuple[np.ndarray, float, float]:
        w = np.asarray(raw_w6, dtype=np.float64).reshape(6); w = w if np.all(np.isfinite(w)) else np.zeros(6)
        if in_free_air and self._cnt < 6: self._sum += w; self._cnt += 1; self._tare = self._sum / float(self._cnt)
        t = w - self._tare; lead = t + 0.25 * (t - self._prev); self._prev = t.copy()
        return t.astype(np.float32), float(np.linalg.norm(t[:3])), float(np.linalg.norm(lead[:3]))

def build_visuo_wrench_calib_feat_214d_a2(live_kp_128d: np.ndarray, base_kp_64d: np.ndarray, raw_live_6d: np.ndarray, base_pred_11d: np.ndarray, w6_tared: np.ndarray, phase_4d: np.ndarray) -> np.ndarray:
    rl = np.clip(np.asarray(raw_live_6d, dtype=np.float32).reshape(6) * np.array([20.0, 20.0, 20.0, 2.0, 2.0, 2.0], dtype=np.float32), -4.0, 4.0)
    bp, wn = np.asarray(base_pred_11d, dtype=np.float32).reshape(11)[5:11], np.clip(np.asarray(w6_tared, dtype=np.float32).reshape(6) / 15.0, -2.5, 2.5)
    return np.concatenate([np.asarray(live_kp_128d, dtype=np.float32).reshape(128), np.asarray(base_kp_64d, dtype=np.float32).reshape(64), rl, bp, wn, np.asarray(phase_4d, dtype=np.float32).reshape(4)], axis=0).astype(np.float32)

class VisuoWrenchResidualCalibrator23A2(nn.Module):
    USES_PROPRIO = USES_QVEL = USES_TCP_POS = USES_PRIVILEGED_BORE_POSE = False
    def __init__(self, in_dim: int = 214, hidden_dim: int = 192) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(0.10), nn.Linear(hidden_dim, 128), nn.LayerNorm(128), nn.SiLU())
        self.head = nn.Linear(128, 6); nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.register_buffer("scale_6d", torch.tensor([0.024, 0.024, 0.024, 0.18, 0.18, 0.18], dtype=torch.float32)); self.register_buffer("blend_alpha", torch.tensor(1.0, dtype=torch.float32))
    def forward(self, feat_214d: torch.Tensor) -> torch.Tensor: return torch.tanh(self.head(self.net(feat_214d))) * self.scale_6d * self.blend_alpha
    @torch.no_grad()
    def calibrate_live_6d(self, raw_live_6d: np.ndarray, feat_214d: np.ndarray, device: Any) -> np.ndarray:
        d6 = self.forward(torch.from_numpy(np.asarray(feat_214d, dtype=np.float32)[None, :]).to(device=device, dtype=torch.float32)).squeeze(0).cpu().numpy().astype(np.float64)
        return (np.asarray(raw_live_6d, dtype=np.float64).reshape(6) + d6).astype(np.float64)

def apply_incremental_slew_and_force_guard_a2(act: np.ndarray, prev_act: np.ndarray | None, Jw: np.ndarray, w6_tared: np.ndarray, f_lead_n: float, *, tcp_z_m: float, in_grasp_stage: bool, near_contact: bool, dls_ik_fn: Any, act_low: np.ndarray, act_high: np.ndarray, cfg: Phase23AA2Config) -> tuple[np.ndarray, bool]:
    out = np.asarray(act, dtype=np.float32).copy()
    if prev_act is None: return out, False
    pa7, J, f3 = np.asarray(prev_act[:7], dtype=np.float64), np.asarray(Jw, dtype=np.float64), np.asarray(w6_tared[:3], dtype=np.float64); fn = float(np.linalg.norm(f3)); eff = max(fn, float(f_lead_n))
    if eff > cfg.force_relief_gate_n and fn > 1e-6:
        dp_u = (f3 / fn) * min(0.0062, 0.0015 + 0.00045 * (eff - cfg.force_relief_gate_n)) + np.array([0.0, 0.0, 0.0022 if in_grasp_stage else 0.0])
        dq = dls_ik_fn(J, dp_u, np.zeros(3), damping=0.06, max_pos_step_m=0.008, max_rot_step_rad=0.02, max_dq_rad=0.036)
        out[:7] = np.clip(pa7 + np.asarray(dq, dtype=np.float64)[:7], act_low[:7], act_high[:7]).astype(np.float32); return out, True
    dp_s, dp_fix = J[:3, :] @ (np.asarray(out[:7], dtype=np.float64) - pa7), np.zeros(3, dtype=np.float64)
    low_z_desc = bool(in_grasp_stage and float(tcp_z_m) < cfg.low_z_slew_z_m and float(dp_s[2]) < 0.0)
    if low_z_desc and float(dp_s[2]) < -cfg.grasp_max_down_step_m: dp_fix[2] = -cfg.grasp_max_down_step_m - float(dp_s[2])
    if eff > cfg.windup_block_force_n and fn > 1e-6 and float(np.dot(dp_s + dp_fix, f3 / fn)) < 0.0: dp_fix -= float(np.dot(dp_s + dp_fix, f3 / fn)) * (f3 / fn)
    if float(np.linalg.norm(dp_fix)) > 1e-6:
        dq = dls_ik_fn(J, dp_fix, np.zeros(3), damping=0.06, max_pos_step_m=0.020, max_rot_step_rad=0.02, max_dq_rad=0.08); out[:7] = (np.asarray(out[:7], dtype=np.float64) + np.asarray(dq, dtype=np.float64)[:7]).astype(np.float32)
    if low_z_desc or near_contact or eff > 4.5: out[:7] = np.clip(pa7 + np.clip(np.asarray(out[:7], dtype=np.float64) - pa7, -cfg.contact_max_dact_rad, cfg.contact_max_dact_rad), act_low[:7], act_high[:7]).astype(np.float32)
    return out, False

def compute_bore_rcc_unwedge_a2(w6_tared: np.ndarray, push_ax: np.ndarray, stall_ticks: int, phase: int, cfg: Phase23AA2Config) -> tuple[np.ndarray, np.ndarray, bool]:
    ax = np.asarray(push_ax, dtype=np.float64).reshape(3); ax /= max(float(np.linalg.norm(ax)), 1e-9); up = np.array([0.0, 0.0, 1.0]) if abs(float(ax[2])) < 0.9 else np.array([0.0, 1.0, 0.0])
    l1 = np.cross(up, ax); l1 /= max(float(np.linalg.norm(l1)), 1e-9); l2, w6 = np.cross(ax, l1), np.asarray(w6_tared, dtype=np.float64).reshape(6)
    f_lat, m_ax = w6[:3] - float(np.dot(w6[:3], ax)) * ax, float(np.dot(w6[3:6], ax)) * ax
    dp, dr, unw = cfg.rcc_force_gain * f_lat, cfg.rcc_moment_gain * (w6[3:6] - m_ax) + cfg.rcc_roll_gain * m_ax, int(stall_ticks) >= cfg.bore_unwedge_ticks
    if unw:
        cyc, sgn, d_dir = int(phase) % 6, (1.0 if (int(phase) % 2 == 0) else -1.0), (l1 if ((int(phase) // 6) % 2 == 0) else l2)
        dp, dr = dp + ((-0.0014 if cyc in (0, 1) else 0.0022) * ax) + (0.0015 * sgn * d_dir), dr + (0.012 * sgn * (ax if cyc in (0, 3) else d_dir))
    dp_n, dr_n = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
    return (dp * (cfg.rcc_max_pos_m / dp_n) if dp_n > cfg.rcc_max_pos_m else dp), (dr * (cfg.rcc_max_rot_rad / dr_n) if dr_n > cfg.rcc_max_rot_rad else dr), unw

def make_phase23a_a2_controller_cls(base_cls: type, *, dls_ik_fn: Any, fsm_enum: Any, cfg_a2: Phase23AA2Config | None = None) -> type:
    ca = cfg_a2 or Phase23AA2Config()
    class Phase23AA2PegController(base_cls):  # type: ignore[misc, valid-type]
        USES_PROPRIO = USES_QVEL = USES_TCP_POS = USES_PRIVILEGED_BORE_POSE = False
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._ca, self._tare = ca, WristFTTare23AA2(); super().__init__(*args, **kwargs)
            if getattr(self, "cfg", None) is not None:
                self.cfg = copy.copy(self.cfg); self.cfg.max_retract_retries, self.cfg.spiral_r_max_m, self.cfg.spiral_dr_per_rad_m = ca.max_grasp_retries, ca.spiral_inner_r_m, ca.spiral_dr_inner_m
                self.cfg.spiral_axial_preload_m, self.cfg.spiral_frozen_preload_m, self.cfg.bore_insert_step_m = ca.spiral_wall_preload_m, ca.spiral_frozen_preload_m, ca.bore_free_step_m
            self._reset_a2()
        def _reset_a2(self) -> None:
            self._tare.reset(); self._ticks = self._sp_ticks = self._rec_used = self._stall_ticks = self._unw_phase = self._low_f_streak = self._unlatches = self._grasp_hi_f = 0
            self._base_sp_z, self._prev_bore_p, self._prev_act, self.last_w6_tared = None, None, None, np.zeros(6, dtype=np.float32); self.critic_evals = self.critic_projs = self.unwedge_ticks = self.force_cap_ticks = self.regrasp_abort_ticks = 0
        def reset(self) -> None: super().reset(); self._reset_a2()
        def compute_joint_command(self, **kw: Any) -> tuple[np.ndarray, dict[str, Any]]:
            from stacks.jepa_lewm.phase14a_peg_expert import quat_wxyz_to_rotmat
            self._ticks += 1; p_cur, pa = np.asarray(kw["tcp_pos"], dtype=np.float64).reshape(3), np.asarray(kw["aligned_insert_dir_world"], dtype=np.float64).reshape(3); push_ax = pa / max(float(np.linalg.norm(pa)), 1e-9)
            w6_t, f_t, f_l = self._tare.update(kw["noisy_w6"], in_free_air=bool(self._ticks <= 6 and self.state == fsm_enum.APPROACH_GRASP_IBVS and p_cur[2] > 0.085)); self.last_w6_tared = w6_t
            g4 = np.asarray(kw["pred_grasp_4d"], dtype=np.float64).reshape(4).copy()
            if self._grasp_retries > 0 and self.state in (fsm_enum.APPROACH_GRASP_IBVS, fsm_enum.DESCEND_CLAMP): g4[:3] += quat_wxyz_to_rotmat(kw["tcp_quat_wxyz"]).T @ np.asarray(REGRASP_OFFSETS_M_A2[min(int(self._grasp_retries), len(REGRASP_OFFSETS_M_A2) - 1)])
            kw["pred_grasp_4d"], grasped_ok = g4, bool(getattr(getattr(self, "_grasp_latch", None), "grasped_latched", False))
            if self.state in (fsm_enum.APPROACH_GRASP_IBVS, fsm_enum.DESCEND_CLAMP) and (not grasped_ok) and max(f_t, f_l) > ca.grasp_top_abort_force_n:
                self._grasp_hi_f += 1
                if self._grasp_hi_f >= 2 and self._grasp_retries < ca.max_grasp_retries: self._grasp_retries += 1; self.regrasp_abort_ticks += 1; self._grasp_hi_f = 0; self._retract_target_pos = p_cur + np.array([0.0, 0.0, 0.034]); self._set_state(fsm_enum.RETRACT_RETRY)
            else: self._grasp_hi_f = 0
            if self.state == fsm_enum.GUARDED_CONTACT_SPIRAL and self._fk_spiral_active:
                self._sp_ticks += 1; frac = min(1.0, max(0.0, float(self._sp_ticks - ca.spiral_fine_ticks) / max(1.0, float(ca.spiral_expand_span))))
                self.cfg.spiral_dr_per_rad_m, self.cfg.spiral_r_max_m = (ca.spiral_dr_inner_m if self._sp_ticks <= ca.spiral_fine_ticks else ca.spiral_dr_outer_m), (ca.spiral_inner_r_m + frac * (ca.spiral_outer_r_m - ca.spiral_inner_r_m))
                if self._fk_spiral_anchor_pos is not None and self._contact_lock_pos is not None:
                    self._base_sp_z = float(self._fk_spiral_anchor_pos[2]) if self._base_sp_z is None else self._base_sp_z
                    self._fk_spiral_anchor_pos[2] = max(float(self._contact_lock_pos[2]) - ca.spiral_z_floor_below_lock_m, self._base_sp_z + ca.spiral_ring1_z_bias_m + frac * (ca.spiral_ring2_z_bias_m - ca.spiral_ring1_z_bias_m))
                if self.use_live_ibvs and (not self._fk_phi_frozen) and self._sp_ticks >= ca.spiral_recenter_ticks and self._rec_used < ca.max_visual_recenters and self._contact_lock_pos is not None:
                    self._rec_used += 1; self._fk_spiral_active = self._fk_phi_frozen = False; self._fk_ratchet_total_m, self._sp_ticks, self._base_sp_z = 0.0, 0, None
                    self._contact_tcp_hist.clear(); self._retract_target_pos = self._contact_lock_pos - ca.recenter_retract_ax_m * push_ax + np.array([0.0, 0.0, ca.recenter_lift_z_m]); self._set_state(fsm_enum.RETRACT_RETRY)
            elif self.state != fsm_enum.GUARDED_CONTACT_SPIRAL: self._sp_ticks, self._base_sp_z = 0, None
            if self.state == fsm_enum.DROP_IN_INSERT and self._fk_drop_in_latched:
                self._low_f_streak = (self._low_f_streak + 1) if f_t < 0.22 else 0; act_d = max(0.0, float(np.dot(p_cur - self._fk_drop_in_anchor_pos, push_ax))) if self._fk_drop_in_anchor_pos is not None else 0.0
                self._fk_insert_progress_m = min(self._fk_insert_progress_m, act_d + ca.bore_anti_windup_m)
                self.cfg.bore_insert_step_m = 0.0 if self._stall_ticks >= ca.bore_unwedge_ticks else (ca.bore_hi_step_m if f_l > 13.0 else (ca.bore_mid_step_m if f_l > 8.5 else ca.bore_free_step_m))
                if self._contact_lock_pos is not None and self._low_f_streak >= 8 and act_d >= 0.012:
                    dl = p_cur - self._contact_lock_pos
                    if (float(self._contact_lock_pos[2]) - float(p_cur[2])) > 0.010 or float(np.linalg.norm(dl - float(np.dot(dl, push_ax)) * push_ax)) > 0.022:
                        self._fk_drop_in_latched = self._fk_spiral_active = self._fk_phi_frozen = False; self._fk_ratchet_total_m = 0.0; self._low_f_streak = self._stall_ticks = 0; self._prev_bore_p = None; self._contact_tcp_hist.clear(); self._retract_target_pos = self._contact_lock_pos - 0.015 * push_ax + np.array([0.0, 0.0, 0.0055]); self._set_state(fsm_enum.RETRACT_RETRY)
            else: self._low_f_streak = 0
            fc, cdev = kw.pop("force_critic", None), kw.pop("critic_device", None); kw["rl_action_8"] = None
            if fc is not None and self.state in (fsm_enum.LIFT_ALIGN_IBVS, fsm_enum.GUARDED_CONTACT_SPIRAL, fsm_enum.DROP_IN_INSERT):
                self.critic_evals += 1; ib6 = np.asarray(kw["live_hole_6d"] if kw.get("live_hole_6d") is not None else kw["pred_hole_6d"], dtype=np.float32).reshape(6)
                s16 = np.concatenate([ib6, w6_t, np.array([float(self._fk_spiral_active), float(self._fk_phi_frozen), float(self._fk_drop_in_latched), f_l / 10.0], dtype=np.float32)])
                u0 = torch.zeros((1, 8), device=cdev, dtype=torch.float32, requires_grad=True); out_c = fc(torch.from_numpy(s16[None, :]).to(device=cdev, dtype=torch.float32), u0)
                if max(float(out_c["force_hat_n"].item()), f_l) > ca.critic_gate_n and not self._fk_drop_in_latched:
                    g8 = torch.autograd.grad(out_c["force_hat_n"].sum() + 3.0 * out_c["jam_prob"].sum(), u0)[0].detach().cpu().numpy().reshape(8) * np.array([1.0, 0.2, 0.2, 0.5, 0.5, 0.5, 0.0, 0.0], dtype=np.float32)
                    if float(np.linalg.norm(g8)) > 1e-6: kw["rl_action_8"] = (-0.14 * (g8 / float(np.linalg.norm(g8)))).astype(np.float32); self.critic_projs += 1
            act, info = super().compute_joint_command(**kw); dp_ex, dr_ex = np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
            if self.state == fsm_enum.GUARDED_CONTACT_SPIRAL and self._fk_spiral_active: dr_ex += -0.016 * (np.asarray(w6_t[3:6], dtype=np.float64) - float(np.dot(w6_t[3:6], push_ax)) * push_ax) + (ca.spiral_roll_shimmer_rad * math.sin(0.55 * float(self._sp_ticks))) * push_ax
            if self.state == fsm_enum.DROP_IN_INSERT and self._fk_drop_in_latched:
                adv = float(np.dot(p_cur - self._prev_bore_p, push_ax)) if self._prev_bore_p is not None else 0.001; self._prev_bore_p = p_cur.copy(); self._stall_ticks = (self._stall_ticks + 1) if adv < ca.bore_stall_dx_m else 0
                act_d = max(0.0, float(np.dot(p_cur - self._fk_drop_in_anchor_pos, push_ax))) if self._fk_drop_in_anchor_pos is not None else 0.0
                if self._stall_ticks >= ca.shallow_unlatch_ticks and act_d < ca.shallow_unlatch_depth_m and self._unlatches < 2:
                    self._unlatches += 1; self._fk_drop_in_latched = self._fk_phi_frozen = False; self._fk_spiral_active = True; self._fk_ratchet_total_m = 0.0; self._fk_spiral_phi += 0.55; self._stall_ticks, self._prev_bore_p = 0, None; self._set_state(fsm_enum.GUARDED_CONTACT_SPIRAL); dp_ex += -0.005 * push_ax
                else:
                    dp_b, dr_b, unw = compute_bore_rcc_unwedge_a2(w6_t, push_ax, self._stall_ticks, self._unw_phase, ca); dp_ex += dp_b; dr_ex += dr_b; self._unw_phase += int(unw); self.unwedge_ticks += int(unw)
            else: self._prev_bore_p, self._stall_ticks = None, 0
            if float(np.linalg.norm(dp_ex)) > 1e-6 or float(np.linalg.norm(dr_ex)) > 1e-6:
                dq = dls_ik_fn(kw["jacobian_world_6x7"], dp_ex, dr_ex, damping=0.075, max_pos_step_m=0.0055, max_rot_step_rad=0.022, max_dq_rad=0.028); act = np.asarray(act, dtype=np.float32).copy(); act[:7] = np.clip(act[:7] + np.asarray(dq, dtype=np.float32)[:7], kw["act_low"][:7], kw["act_high"][:7])
            in_grasp, near_c = self.state in (fsm_enum.APPROACH_GRASP_IBVS, fsm_enum.DESCEND_CLAMP, fsm_enum.RETRACT_RETRY), bool(self.state in (fsm_enum.GUARDED_CONTACT_SPIRAL, fsm_enum.DROP_IN_INSERT) or self.should_query_live_ibvs())
            act, capped = apply_incremental_slew_and_force_guard_a2(act, self._prev_act, kw["jacobian_world_6x7"], w6_t, f_l, tcp_z_m=float(p_cur[2]), in_grasp_stage=in_grasp, near_contact=near_c, dls_ik_fn=dls_ik_fn, act_low=kw["act_low"], act_high=kw["act_high"], cfg=ca)
            if in_grasp and (not grasped_ok) and max(f_t, f_l) > ca.grasp_top_abort_force_n and act.shape[0] > 7: act[7] = float(kw["act_high"][7])
            self.force_cap_ticks += int(capped); self._prev_act = act.copy(); return act, info
    return Phase23AA2PegController

"""Phase 23A-A3 Track A: Z-Sag Restored + Tactile Chamfer Dwell + Non-Starving Tail-Force Guard + train_p21a Calibrator."""
from __future__ import annotations
import copy, math
from dataclasses import dataclass
from typing import Any
import numpy as np, torch, torch.nn as nn

USES_PROPRIO_23A_A3 = USES_QVEL_23A_A3 = USES_TCP_POS_IN_VISION_23A_A3 = USES_PRIVILEGED_BORE_POSE_23A_A3 = False
MAX_EVAL_STEPS_P23A_A3, VAL_A_FULL100_SEEDS_A3 = 600, tuple(range(7800, 7900))
TRAIN_P21A_R1_SEEDS_A3, TRAIN_P21A_HOLDOUT_SEEDS_A3 = tuple(range(20000, 20056)), tuple(range(20056, 20072))
REGRASP_OFFSETS_M_A3 = ((0.0, 0.0, 0.0), (0.0, 0.0085, 0.0005), (0.0, -0.0085, 0.0005), (0.0095, 0.0, 0.0005), (-0.0095, 0.0, 0.0005), (0.0070, 0.0070, 0.0010), (-0.0070, -0.0070, 0.0010))

@dataclass(frozen=True)
class Phase23AA3Config:
    max_grasp_retries: int = 6; z_sag_ki: float = 0.28; z_sag_max_m: float = 0.0150; z_sag_decay: float = 0.85; z_sag_ff_gain: float = 0.30
    spiral_z_floor_below_lock_m: float = 0.0135; spiral_ring1_z_bias_m: float = 0.0025; spiral_ring2_z_bias_m: float = 0.0065
    spiral_inner_r_m: float = 0.0125; spiral_outer_r_m: float = 0.0225; spiral_expand_start: int = 28; spiral_expand_span: int = 34
    spiral_dr_per_rad_m: float = 0.00028; spiral_wall_preload_m: float = 0.0022; spiral_frozen_preload_m: float = 0.0034; spiral_dwell_preload_m: float = 0.0038
    spiral_roll_shimmer_rad: float = 0.008; spiral_recenter_ticks: int = 88; max_visual_recenters: int = 4; recenter_retract_ax_m: float = 0.0180; recenter_lift_z_m: float = 0.0060
    bore_free_step_m: float = 0.0120; bore_mid_step_m: float = 0.0052; bore_hi_step_m: float = 0.0016; bore_anti_windup_m: float = 0.0050
    bore_stall_dx_m: float = 0.00025; bore_unwedge_ticks: int = 5; shallow_unlatch_ticks: int = 22; shallow_unlatch_depth_m: float = 0.0160
    rcc_moment_gain: float = 0.028; rcc_roll_gain: float = 0.018; rcc_force_gain: float = 0.00068; rcc_max_pos_m: float = 0.0032; rcc_max_rot_rad: float = 0.014
    low_z_slew_z_m: float = 0.082; grasp_max_down_step_m: float = 0.0030; grasp_max_dact_rad: float = 0.032
    grasp_top_abort_force_n: float = 9.5; force_relief_gate_n: float = 15.5; critic_gate_n: float = 11.5

class WristFTTare23AA3:
    USES_PROPRIO = USES_PRIVILEGED_BORE_POSE = False
    def __init__(self) -> None: self.reset()
    def reset(self) -> None: self._sum, self._cnt, self._tare, self._prev = np.zeros(6), 0, np.zeros(6), np.zeros(6)
    def update(self, raw_w6: np.ndarray, *, in_free_air: bool) -> tuple[np.ndarray, float, float]:
        w = np.asarray(raw_w6, dtype=np.float64).reshape(6); w = w if np.all(np.isfinite(w)) else np.zeros(6)
        if in_free_air and self._cnt < 6: self._sum += w; self._cnt += 1; self._tare = self._sum / float(self._cnt)
        t = w - self._tare; lead = t + 0.25 * (t - self._prev); self._prev = t.copy()
        return t.astype(np.float32), float(np.linalg.norm(t[:3])), float(np.linalg.norm(lead[:3]))

def build_visuo_wrench_calib_feat_214d_a3(live_kp_128d: np.ndarray, base_kp_64d: np.ndarray, raw_live_6d: np.ndarray, base_pred_11d: np.ndarray, w6_tared: np.ndarray, phase_4d: np.ndarray) -> np.ndarray:
    rl = np.clip(np.asarray(raw_live_6d, dtype=np.float32).reshape(6) * np.array([20.0, 20.0, 20.0, 2.0, 2.0, 2.0], dtype=np.float32), -4.0, 4.0)
    bp, wn = np.asarray(base_pred_11d, dtype=np.float32).reshape(11)[5:11], np.clip(np.asarray(w6_tared, dtype=np.float32).reshape(6) / 15.0, -2.5, 2.5)
    return np.concatenate([np.asarray(live_kp_128d, dtype=np.float32).reshape(128), np.asarray(base_kp_64d, dtype=np.float32).reshape(64), rl, bp, wn, np.asarray(phase_4d, dtype=np.float32).reshape(4)], axis=0).astype(np.float32)

class VisuoWrenchResidualCalibrator23A3(nn.Module):
    USES_PROPRIO = USES_QVEL = USES_TCP_POS = USES_PRIVILEGED_BORE_POSE = False
    def __init__(self, in_dim: int = 214, hidden_dim: int = 192) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(0.10), nn.Linear(hidden_dim, 128), nn.LayerNorm(128), nn.SiLU())
        self.head = nn.Linear(128, 6); nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.register_buffer("scale_6d", torch.tensor([0.020, 0.020, 0.020, 0.14, 0.14, 0.14], dtype=torch.float32)); self.register_buffer("blend_alpha", torch.tensor(0.55, dtype=torch.float32))
    def forward(self, feat_214d: torch.Tensor) -> torch.Tensor: return torch.tanh(self.head(self.net(feat_214d))) * self.scale_6d * self.blend_alpha
    @torch.no_grad()
    def calibrate_live_6d(self, raw_live_6d: np.ndarray, feat_214d: np.ndarray, device: Any) -> np.ndarray:
        d6 = self.forward(torch.from_numpy(np.asarray(feat_214d, dtype=np.float32)[None, :]).to(device=device, dtype=torch.float32)).squeeze(0).cpu().numpy().astype(np.float64)
        return (np.asarray(raw_live_6d, dtype=np.float64).reshape(6) + d6).astype(np.float64)

def apply_non_starving_force_guard_a3(act: np.ndarray, prev_act: np.ndarray | None, Jw: np.ndarray, w6_tared: np.ndarray, f_lead_n: float, *, tcp_z_m: float, in_grasp_unlatched: bool, dls_ik_fn: Any, act_low: np.ndarray, act_high: np.ndarray, cfg: Phase23AA3Config) -> tuple[np.ndarray, bool]:
    out = np.asarray(act, dtype=np.float32).copy()
    if prev_act is None: return out, False
    pa7, J, f3 = np.asarray(prev_act[:7], dtype=np.float64), np.asarray(Jw, dtype=np.float64), np.asarray(w6_tared[:3], dtype=np.float64); fn = float(np.linalg.norm(f3)); eff = max(fn, float(f_lead_n))
    if eff > cfg.force_relief_gate_n and fn > 1e-6:
        dp_u = (f3 / fn) * min(0.0060, 0.0016 + 0.00045 * (eff - cfg.force_relief_gate_n)) + np.array([0.0, 0.0, 0.0025 if in_grasp_unlatched else 0.0])
        dq = dls_ik_fn(J, dp_u, np.zeros(3), damping=0.06, max_pos_step_m=0.008, max_rot_step_rad=0.02, max_dq_rad=0.036)
        out[:7] = np.clip(pa7 + np.asarray(dq, dtype=np.float64)[:7], act_low[:7], act_high[:7]).astype(np.float32); return out, True
    if in_grasp_unlatched and float(tcp_z_m) < cfg.low_z_slew_z_m:
        dp_s = J[:3, :] @ (np.asarray(out[:7], dtype=np.float64) - pa7)
        if float(dp_s[2]) < -cfg.grasp_max_down_step_m:
            dq = dls_ik_fn(J, np.array([0.0, 0.0, -cfg.grasp_max_down_step_m - float(dp_s[2])]), np.zeros(3), damping=0.06, max_pos_step_m=0.020, max_rot_step_rad=0.02, max_dq_rad=0.08)
            out[:7] = (np.asarray(out[:7], dtype=np.float64) + np.asarray(dq, dtype=np.float64)[:7]).astype(np.float32)
        out[:7] = np.clip(pa7 + np.clip(np.asarray(out[:7], dtype=np.float64) - pa7, -cfg.grasp_max_dact_rad, cfg.grasp_max_dact_rad), act_low[:7], act_high[:7]).astype(np.float32)
    return out, False

def compute_bore_rcc_unwedge_a3(w6_tared: np.ndarray, push_ax: np.ndarray, stall_ticks: int, phase: int, cfg: Phase23AA3Config) -> tuple[np.ndarray, np.ndarray, bool]:
    ax = np.asarray(push_ax, dtype=np.float64).reshape(3); ax /= max(float(np.linalg.norm(ax)), 1e-9); up = np.array([0.0, 0.0, 1.0]) if abs(float(ax[2])) < 0.9 else np.array([0.0, 1.0, 0.0])
    l1 = np.cross(up, ax); l1 /= max(float(np.linalg.norm(l1)), 1e-9); l2, w6 = np.cross(ax, l1), np.asarray(w6_tared, dtype=np.float64).reshape(6)
    f_lat, m_ax = w6[:3] - float(np.dot(w6[:3], ax)) * ax, float(np.dot(w6[3:6], ax)) * ax
    dp, dr, unw = cfg.rcc_force_gain * f_lat, cfg.rcc_moment_gain * (w6[3:6] - m_ax) + cfg.rcc_roll_gain * m_ax, int(stall_ticks) >= cfg.bore_unwedge_ticks
    if unw:
        cyc, sgn, d_dir = int(phase) % 6, (1.0 if (int(phase) % 2 == 0) else -1.0), (l1 if ((int(phase) // 6) % 2 == 0) else l2)
        dp, dr = dp + ((-0.0015 if cyc in (0, 1) else 0.0022) * ax) + (0.0016 * sgn * d_dir), dr + (0.011 * sgn * (ax if cyc in (0, 3) else d_dir))
    dp_n, dr_n = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
    return (dp * (cfg.rcc_max_pos_m / dp_n) if dp_n > cfg.rcc_max_pos_m else dp), (dr * (cfg.rcc_max_rot_rad / dr_n) if dr_n > cfg.rcc_max_rot_rad else dr), unw

def make_phase23a_a3_controller_cls(base_cls: type, *, dls_ik_fn: Any, fsm_enum: Any, cfg_a3: Phase23AA3Config | None = None) -> type:
    ca = cfg_a3 or Phase23AA3Config()
    class Phase23AA3PegController(base_cls):  # type: ignore[misc, valid-type]
        USES_PROPRIO = USES_QVEL = USES_TCP_POS = USES_PRIVILEGED_BORE_POSE = False
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._ca, self._tare = ca, WristFTTare23AA3(); super().__init__(*args, **kwargs)
            if getattr(self, "cfg", None) is not None:
                self.cfg = copy.copy(self.cfg); self.cfg.max_retract_retries, self.cfg.spiral_r_max_m, self.cfg.spiral_dr_per_rad_m = ca.max_grasp_retries, ca.spiral_inner_r_m, ca.spiral_dr_per_rad_m
                self.cfg.spiral_axial_preload_m, self.cfg.spiral_frozen_preload_m, self.cfg.bore_insert_step_m = ca.spiral_wall_preload_m, ca.spiral_frozen_preload_m, ca.bore_free_step_m
            self._reset_a3()
        def _reset_a3(self) -> None:
            self._tare.reset(); self._ticks = self._sp_ticks = self._rec_used = self._stall_ticks = self._unw_phase = self._low_f_streak = self._unlatches = self._grasp_hi_f = 0
            self._z_sag_int_m, self._prev_cmd_z_w, self._base_sp_z, self._prev_bore_p, self._prev_act, self.last_w6_tared = 0.0, None, None, None, None, np.zeros(6, dtype=np.float32)
            self.critic_evals = self.critic_projs = self.unwedge_ticks = self.force_cap_ticks = self.regrasp_abort_ticks = self.visual_recenters = 0
        def reset(self) -> None: super().reset(); self._reset_a3()
        def compute_joint_command(self, **kw: Any) -> tuple[np.ndarray, dict[str, Any]]:
            from stacks.jepa_lewm.phase14a_peg_expert import quat_wxyz_to_rotmat
            self._ticks += 1; p_cur, pa = np.asarray(kw["tcp_pos"], dtype=np.float64).reshape(3), np.asarray(kw["aligned_insert_dir_world"], dtype=np.float64).reshape(3); push_ax = pa / max(float(np.linalg.norm(pa)), 1e-9)
            w6_t, f_t, f_l = self._tare.update(kw["noisy_w6"], in_free_air=bool(self._ticks <= 6 and self.state == fsm_enum.APPROACH_GRASP_IBVS and p_cur[2] > 0.085)); self.last_w6_tared = w6_t
            g4 = np.asarray(kw["pred_grasp_4d"], dtype=np.float64).reshape(4).copy()
            if self._grasp_retries > 0 and self.state in (fsm_enum.APPROACH_GRASP_IBVS, fsm_enum.DESCEND_CLAMP): g4[:3] += quat_wxyz_to_rotmat(kw["tcp_quat_wxyz"]).T @ np.asarray(REGRASP_OFFSETS_M_A3[min(int(self._grasp_retries), len(REGRASP_OFFSETS_M_A3) - 1)])
            kw["pred_grasp_4d"], grasped_ok = g4, bool(getattr(getattr(self, "_grasp_latch", None), "grasped_latched", False))
            if self.state in (fsm_enum.APPROACH_GRASP_IBVS, fsm_enum.DESCEND_CLAMP) and (not grasped_ok) and max(f_t, f_l) > ca.grasp_top_abort_force_n:
                self._grasp_hi_f += 1
                if self._grasp_hi_f >= 2 and self._grasp_retries < ca.max_grasp_retries: self._grasp_retries += 1; self.regrasp_abort_ticks += 1; self._grasp_hi_f = 0; self._retract_target_pos = p_cur + np.array([0.0, 0.0, 0.036]); self._set_state(fsm_enum.RETRACT_RETRY)
            else: self._grasp_hi_f = 0
            if self.state in (fsm_enum.LIFT_ALIGN_IBVS, fsm_enum.GUARDED_CONTACT_SPIRAL, fsm_enum.DROP_IN_INSERT):
                if self._prev_cmd_z_w is not None:
                    ze = float(self._prev_cmd_z_w) - float(p_cur[2])
                    if ze > 0.0005: self._z_sag_int_m = min(ca.z_sag_max_m, self._z_sag_int_m + ca.z_sag_ki * ze)
                    elif ze < -0.0010: self._z_sag_int_m *= ca.z_sag_decay
            else: self._z_sag_int_m, self._prev_cmd_z_w = 0.0, None
            if self.state == fsm_enum.GUARDED_CONTACT_SPIRAL and self._fk_spiral_active:
                self._sp_ticks += 1; frac = min(1.0, max(0.0, float(self._sp_ticks - ca.spiral_expand_start) / max(1.0, float(ca.spiral_expand_span))))
                self.cfg.spiral_r_max_m = ca.spiral_inner_r_m + frac * (ca.spiral_outer_r_m - ca.spiral_inner_r_m)
                adv_lock = float(np.dot(p_cur - self._contact_lock_pos, push_ax)) if self._contact_lock_pos is not None else 0.0
                self.cfg.spiral_axial_preload_m = ca.spiral_dwell_preload_m if (adv_lock > 0.0004 and f_t < 2.2) else ca.spiral_wall_preload_m
                if self._fk_spiral_anchor_pos is not None and self._contact_lock_pos is not None:
                    self._base_sp_z = float(self._fk_spiral_anchor_pos[2]) if self._base_sp_z is None else self._base_sp_z
                    self._fk_spiral_anchor_pos[2] = max(float(self._contact_lock_pos[2]) - ca.spiral_z_floor_below_lock_m, self._base_sp_z + ca.spiral_ring1_z_bias_m + frac * (ca.spiral_ring2_z_bias_m - ca.spiral_ring1_z_bias_m))
                if self.use_live_ibvs and (not self._fk_phi_frozen) and self._sp_ticks >= ca.spiral_recenter_ticks and self._rec_used < ca.max_visual_recenters and self._contact_lock_pos is not None:
                    self._rec_used += 1; self.visual_recenters += 1; self._fk_spiral_active = self._fk_phi_frozen = False; self._fk_ratchet_total_m, self._sp_ticks, self._base_sp_z = 0.0, 0, None
                    self._contact_tcp_hist.clear(); self._retract_target_pos = self._contact_lock_pos - ca.recenter_retract_ax_m * push_ax + np.array([0.0, 0.0, ca.recenter_lift_z_m]); self._set_state(fsm_enum.RETRACT_RETRY)
            elif self.state != fsm_enum.GUARDED_CONTACT_SPIRAL: self._sp_ticks, self._base_sp_z = 0, None
            if self.state == fsm_enum.DROP_IN_INSERT and self._fk_drop_in_latched:
                self._low_f_streak = (self._low_f_streak + 1) if f_t < 0.22 else 0; act_d = max(0.0, float(np.dot(p_cur - self._fk_drop_in_anchor_pos, push_ax))) if self._fk_drop_in_anchor_pos is not None else 0.0
                self._fk_insert_progress_m = min(self._fk_insert_progress_m, act_d + ca.bore_anti_windup_m)
                self.cfg.bore_insert_step_m = 0.0 if self._stall_ticks >= ca.bore_unwedge_ticks else (ca.bore_hi_step_m if f_l > 14.0 else (ca.bore_mid_step_m if f_l > 9.0 else ca.bore_free_step_m))
                if self._contact_lock_pos is not None and self._low_f_streak >= 8 and act_d >= 0.012:
                    dl = p_cur - self._contact_lock_pos
                    if (float(self._contact_lock_pos[2]) - float(p_cur[2])) > 0.010 or float(np.linalg.norm(dl - float(np.dot(dl, push_ax)) * push_ax)) > 0.022:
                        self._fk_drop_in_latched = self._fk_spiral_active = self._fk_phi_frozen = False; self._fk_ratchet_total_m = 0.0; self._low_f_streak = self._stall_ticks = 0; self._prev_bore_p = None; self._contact_tcp_hist.clear(); self._retract_target_pos = self._contact_lock_pos - 0.015 * push_ax + np.array([0.0, 0.0, 0.0060]); self._set_state(fsm_enum.RETRACT_RETRY)
            else: self._low_f_streak = 0
            fc, cdev = kw.pop("force_critic", None), kw.pop("critic_device", None); kw["rl_action_8"] = None
            if fc is not None and self.state in (fsm_enum.LIFT_ALIGN_IBVS, fsm_enum.GUARDED_CONTACT_SPIRAL, fsm_enum.DROP_IN_INSERT):
                self.critic_evals += 1; ib6 = np.asarray(kw["live_hole_6d"] if kw.get("live_hole_6d") is not None else kw["pred_hole_6d"], dtype=np.float32).reshape(6)
                s16 = np.concatenate([ib6, w6_t, np.array([float(self._fk_spiral_active), float(self._fk_phi_frozen), float(self._fk_drop_in_latched), f_l / 10.0], dtype=np.float32)])
                u0 = torch.zeros((1, 8), device=cdev, dtype=torch.float32, requires_grad=True); out_c = fc(torch.from_numpy(s16[None, :]).to(device=cdev, dtype=torch.float32), u0)
                if max(float(out_c["force_hat_n"].item()), f_l) > ca.critic_gate_n and not self._fk_drop_in_latched:
                    g8 = torch.autograd.grad(out_c["force_hat_n"].sum() + 3.0 * out_c["jam_prob"].sum(), u0)[0].detach().cpu().numpy().reshape(8) * np.array([1.0, 0.15, 0.15, 0.55, 0.55, 0.55, 0.0, 0.0], dtype=np.float32)
                    if float(np.linalg.norm(g8)) > 1e-6: kw["rl_action_8"] = (-0.16 * (g8 / float(np.linalg.norm(g8)))).astype(np.float32); self.critic_projs += 1
            act, info = super().compute_joint_command(**kw); Jw = np.asarray(kw["jacobian_world_6x7"], dtype=np.float64)
            dp_ex, dr_ex = np.array([0.0, 0.0, min(0.0045, ca.z_sag_ff_gain * self._z_sag_int_m) if self.state in (fsm_enum.LIFT_ALIGN_IBVS, fsm_enum.GUARDED_CONTACT_SPIRAL, fsm_enum.DROP_IN_INSERT) else 0.0], dtype=np.float64), np.zeros(3, dtype=np.float64)
            if self.state == fsm_enum.GUARDED_CONTACT_SPIRAL and self._fk_spiral_active: dr_ex += (ca.spiral_roll_shimmer_rad * math.sin(0.55 * float(self._sp_ticks))) * push_ax
            if self.state == fsm_enum.DROP_IN_INSERT and self._fk_drop_in_latched:
                adv = float(np.dot(p_cur - self._prev_bore_p, push_ax)) if self._prev_bore_p is not None else 0.001; self._prev_bore_p = p_cur.copy(); self._stall_ticks = (self._stall_ticks + 1) if adv < ca.bore_stall_dx_m else 0
                act_d = max(0.0, float(np.dot(p_cur - self._fk_drop_in_anchor_pos, push_ax))) if self._fk_drop_in_anchor_pos is not None else 0.0
                if self._stall_ticks >= ca.shallow_unlatch_ticks and act_d < ca.shallow_unlatch_depth_m and self._unlatches < 2:
                    self._unlatches += 1; self._fk_drop_in_latched = self._fk_phi_frozen = False; self._fk_spiral_active = True; self._fk_ratchet_total_m = 0.0; self._fk_spiral_phi += 0.55; self._stall_ticks, self._prev_bore_p = 0, None; self._set_state(fsm_enum.GUARDED_CONTACT_SPIRAL); dp_ex += -0.005 * push_ax
                else:
                    dp_b, dr_b, unw = compute_bore_rcc_unwedge_a3(w6_t, push_ax, self._stall_ticks, self._unw_phase, ca); dp_ex += dp_b; dr_ex += dr_b; self._unw_phase += int(unw); self.unwedge_ticks += int(unw)
            else: self._prev_bore_p, self._stall_ticks = None, 0
            if float(np.linalg.norm(dp_ex)) > 1e-6 or float(np.linalg.norm(dr_ex)) > 1e-6:
                dq = dls_ik_fn(Jw, dp_ex, dr_ex, damping=0.075, max_pos_step_m=0.0055, max_rot_step_rad=0.020, max_dq_rad=0.028); act = np.asarray(act, dtype=np.float32).copy(); act[:7] = np.clip(act[:7] + np.asarray(dq, dtype=np.float32)[:7], kw["act_low"][:7], kw["act_high"][:7])
            in_grasp_u = bool(self.state in (fsm_enum.APPROACH_GRASP_IBVS, fsm_enum.DESCEND_CLAMP, fsm_enum.RETRACT_RETRY) and (not grasped_ok))
            act, capped = apply_non_starving_force_guard_a3(act, self._prev_act, Jw, w6_t, f_l, tcp_z_m=float(p_cur[2]), in_grasp_unlatched=in_grasp_u, dls_ik_fn=dls_ik_fn, act_low=kw["act_low"], act_high=kw["act_high"], cfg=ca)
            if in_grasp_u and max(f_t, f_l) > ca.grasp_top_abort_force_n and act.shape[0] > 7: act[7] = float(kw["act_high"][7])
            self._prev_cmd_z_w = float(p_cur[2] + (Jw[2, :] @ (np.asarray(act[:7], dtype=np.float64) - np.asarray(kw["qpos_7"], dtype=np.float64).reshape(7))))
            self.force_cap_ticks += int(capped); self._prev_act = act.copy(); return act, info
    return Phase23AA3PegController

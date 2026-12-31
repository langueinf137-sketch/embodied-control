"""Phase 23A-A1b Track A: Pre-Impact PD Slew-Rate Cap (<25N) + De-Duplicated Z-Sag Spiral Baseline."""
from __future__ import annotations
import copy
from dataclasses import dataclass
from typing import Any
import numpy as np

USES_PROPRIO_23A_A1B = USES_QVEL_23A_A1B = USES_TCP_POS_IN_VISION_23A_A1B = USES_PRIVILEGED_BORE_POSE_23A_A1B = False
MAX_EVAL_STEPS_P23A_A1B, VAL_A_FULL100_SEEDS_A1B = 480, tuple(range(7800, 7900))
REGRASP_OFFSETS_M_A1B = ((0.0, 0.0, 0.0), (0.0, 0.0075, -0.0010), (0.0, -0.0075, -0.0010), (0.0075, 0.0, -0.0010), (-0.0075, 0.0, -0.0010))

@dataclass(frozen=True)
class Phase23AA1BConfig:
    max_grasp_retries: int = 4; z_sag_ki: float = 0.20; z_sag_max_m: float = 0.0080
    spiral_z_floor_below_lock_m: float = 0.0135; spiral_ring1_z_bias_m: float = 0.0; spiral_ring2_z_bias_m: float = 0.0020
    spiral_inner_r_m: float = 0.0125; spiral_outer_r_m: float = 0.0225; spiral_expand_start: int = 28; spiral_expand_span: int = 34
    spiral_dr_per_rad_m: float = 0.00032; spiral_wall_preload_m: float = 0.0020; spiral_frozen_preload_m: float = 0.0028
    spiral_recenter_ticks: int = 92; max_visual_recenters: int = 2; recenter_retract_ax_m: float = 0.0180; recenter_lift_z_m: float = 0.0025
    bore_free_step_m: float = 0.0120; bore_mid_step_m: float = 0.0042; bore_hi_step_m: float = 0.0015
    bore_stall_dx_m: float = 0.00025; bore_unwedge_ticks: int = 5; shallow_unlatch_ticks: int = 28; shallow_unlatch_depth_m: float = 0.0120
    rcc_moment_gain: float = 0.028; rcc_force_gain: float = 0.00068; rcc_max_pos_m: float = 0.0032; rcc_max_rot_rad: float = 0.014
    grasp_max_dq_rad: float = 0.022; contact_max_dq_rad: float = 0.028; grasp_force_cap_n: float = 10.5
    grasp_abort_force_n: float = 14.0; emergency_force_cap_n: float = 16.5; critic_gate_n: float = 10.5; rl_scale: float = 0.22

class WristFTTare23AA1B:
    USES_PROPRIO = USES_PRIVILEGED_BORE_POSE = False
    def __init__(self) -> None: self.reset()
    def reset(self) -> None: self._sum, self._cnt, self._tare, self._prev = np.zeros(6), 0, np.zeros(6), np.zeros(6)
    def update(self, raw_w6: np.ndarray, *, in_free_air: bool) -> tuple[np.ndarray, float, float]:
        w = np.asarray(raw_w6, dtype=np.float64).reshape(6); w = w if np.all(np.isfinite(w)) else np.zeros(6)
        if in_free_air and self._cnt < 6: self._sum += w; self._cnt += 1; self._tare = self._sum / float(self._cnt)
        t = w - self._tare; lead = t + 0.25 * (t - self._prev); self._prev = t.copy()
        return t.astype(np.float32), float(np.linalg.norm(t[:3])), float(np.linalg.norm(lead[:3]))

def apply_preimpact_and_force_cap_a1b(act: np.ndarray, qpos_7: np.ndarray, Jw: np.ndarray, w6_tared: np.ndarray, f_lead_n: float, *, in_grasp_stage: bool, low_z_grasp: bool, dls_ik_fn: Any, act_low: np.ndarray, act_high: np.ndarray, cfg: Phase23AA1BConfig) -> tuple[np.ndarray, bool]:
    out = np.asarray(act, dtype=np.float32).copy(); q7 = np.asarray(qpos_7, dtype=np.float32).reshape(7)
    f3 = np.asarray(w6_tared[:3], dtype=np.float64); fn = float(np.linalg.norm(f3)); eff = max(fn, float(f_lead_n))
    thr = cfg.grasp_force_cap_n if in_grasp_stage else cfg.emergency_force_cap_n
    if eff > thr:
        dp = ((f3 / fn) * min(0.012, 0.0009 * (eff - thr))) if fn > 1e-6 else np.zeros(3, dtype=np.float64)
        if in_grasp_stage: dp[2] += min(0.008, 0.0035 + 0.0004 * (eff - thr))
        dq = dls_ik_fn(Jw, dp, np.zeros(3, dtype=np.float64), damping=0.06, max_pos_step_m=0.012, max_rot_step_rad=0.020, max_dq_rad=0.055)
        out[:7] = np.clip(q7 + np.asarray(dq, dtype=np.float32)[:7], act_low[:7], act_high[:7])
        if in_grasp_stage and eff > cfg.grasp_abort_force_n and out.shape[0] > 7: out[7] = float(act_high[7])
        return out, True
    if low_z_grasp or eff > 10.0:
        lim = cfg.grasp_max_dq_rad if low_z_grasp else cfg.contact_max_dq_rad
        out[:7] = np.clip(q7 + np.clip(out[:7] - q7, -lim, lim), act_low[:7], act_high[:7])
    return out, False

def compute_bore_rcc_unwedge_a1b(w6_tared: np.ndarray, push_ax: np.ndarray, stall_ticks: int, phase: int, cfg: Phase23AA1BConfig) -> tuple[np.ndarray, np.ndarray, bool]:
    ax = np.asarray(push_ax, dtype=np.float64).reshape(3); ax /= max(float(np.linalg.norm(ax)), 1e-9)
    up = np.array([0.0, 0.0, 1.0]) if abs(float(ax[2])) < 0.9 else np.array([0.0, 1.0, 0.0])
    l1 = np.cross(up, ax); l1 /= max(float(np.linalg.norm(l1)), 1e-9); l2 = np.cross(ax, l1); w6 = np.asarray(w6_tared, dtype=np.float64).reshape(6)
    dp, dr, unw = cfg.rcc_force_gain * (w6[:3] - float(np.dot(w6[:3], ax)) * ax), cfg.rcc_moment_gain * (w6[3:6] - float(np.dot(w6[3:6], ax)) * ax), int(stall_ticks) >= cfg.bore_unwedge_ticks
    if unw:
        cyc, d_dir = int(phase) % 6, (l1 if ((int(phase) // 6) % 2 == 0) else l2)
        dp = dp + ((-0.0007 if cyc == 0 else 0.0026) * ax) + (0.0014 * (1.0 if cyc % 2 == 0 else -1.0) * d_dir)
    dp_n, dr_n = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
    return (dp * (cfg.rcc_max_pos_m / dp_n) if dp_n > cfg.rcc_max_pos_m else dp), (dr * (cfg.rcc_max_rot_rad / dr_n) if dr_n > cfg.rcc_max_rot_rad else dr), unw

def project_force_critic_a1b(raw_rl_8: np.ndarray, *, w6_tared: np.ndarray, f_lead_n: float, ibvs_6d: np.ndarray, in_spiral: bool, phi_frozen: bool, latched: bool, critic: Any | None, device: Any, cfg: Phase23AA1BConfig) -> tuple[np.ndarray, bool]:
    if latched or raw_rl_8 is None: return np.zeros(8, dtype=np.float32), False
    u = np.clip(np.asarray(raw_rl_8, dtype=np.float32).reshape(8) * cfg.rl_scale, -1.0, 1.0)
    if critic is None or float(f_lead_n) < 8.5: return u, False
    import torch
    s16 = np.concatenate([np.asarray(ibvs_6d, dtype=np.float32).reshape(6), np.asarray(w6_tared, dtype=np.float32).reshape(6), np.array([float(in_spiral), float(phi_frozen), float(latched), float(f_lead_n) / 10.0], dtype=np.float32)])
    s_t, a_t = torch.from_numpy(s16).unsqueeze(0).to(device=device, dtype=torch.float32), torch.from_numpy(u.copy()).unsqueeze(0).to(device=device, dtype=torch.float32).requires_grad_(True)
    out = critic(s_t, a_t); fh = max(float(out["force_hat_n"].item()), float(f_lead_n))
    if fh <= cfg.critic_gate_n: return u, False
    gm = torch.autograd.grad(out["force_hat_n"].sum() + 3.0 * out["jam_prob"].sum(), a_t)[0].detach().cpu().numpy().reshape(8) * np.array([1.0, 0.2, 0.2, 0.5, 0.5, 0.5, 0.0, 0.0], dtype=np.float32)
    gn = float(np.linalg.norm(gm))
    return (np.clip(u - min(0.22, 0.09 * (fh - cfg.critic_gate_n)) * (gm / gn), -1.0, 1.0).astype(np.float32), True) if gn > 1e-6 else (u, False)

def make_phase23a_a1b_controller_cls(base_cls: type, *, dls_ik_fn: Any, fsm_enum: Any, cfg_a1b: Phase23AA1BConfig | None = None) -> type:
    ca = cfg_a1b or Phase23AA1BConfig()
    class Phase23AA1BPegController(base_cls):  # type: ignore[misc, valid-type]
        USES_PROPRIO = USES_QVEL = USES_TCP_POS = USES_PRIVILEGED_BORE_POSE = False
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._ca, self._tare = ca, WristFTTare23AA1B(); super().__init__(*args, **kwargs)
            if getattr(self, "cfg", None) is not None:
                self.cfg = copy.copy(self.cfg)
                self.cfg.max_retract_retries, self.cfg.spiral_r_max_m, self.cfg.spiral_dr_per_rad_m = ca.max_grasp_retries, ca.spiral_inner_r_m, ca.spiral_dr_per_rad_m
                self.cfg.spiral_axial_preload_m, self.cfg.spiral_frozen_preload_m, self.cfg.bore_insert_step_m = ca.spiral_wall_preload_m, ca.spiral_frozen_preload_m, ca.bore_free_step_m
            self._reset_a1b()
        def _reset_a1b(self) -> None:
            self._tare.reset(); self._ticks = self._sp_ticks = self._rec_used = self._stall_ticks = self._unw_phase = self._low_f_streak = self._unlatches = self._grasp_hi_f = 0
            self._z_sag, self._prev_z, self._base_sp_z, self._prev_bore_p = 0.0, None, None, None
            self.critic_evals = self.critic_projs = self.unwedge_ticks = self.force_cap_ticks = self.regrasp_abort_ticks = 0
        def reset(self) -> None: super().reset(); self._reset_a1b()
        def compute_joint_command(self, **kw: Any) -> tuple[np.ndarray, dict[str, Any]]:
            from stacks.jepa_lewm.phase14a_peg_expert import quat_wxyz_to_rotmat
            self._ticks += 1; p_cur = np.asarray(kw["tcp_pos"], dtype=np.float64).reshape(3)
            pa = np.asarray(kw["aligned_insert_dir_world"], dtype=np.float64).reshape(3); push_ax = pa / max(float(np.linalg.norm(pa)), 1e-9)
            w6_t, f_t, f_l = self._tare.update(kw["noisy_w6"], in_free_air=bool(self._ticks <= 6 and self.state == fsm_enum.APPROACH_GRASP_IBVS and p_cur[2] > 0.085))
            g4 = np.asarray(kw["pred_grasp_4d"], dtype=np.float64).reshape(4).copy()
            if self._grasp_retries > 0 and self.state in (fsm_enum.APPROACH_GRASP_IBVS, fsm_enum.DESCEND_CLAMP):
                g4[:3] += quat_wxyz_to_rotmat(kw["tcp_quat_wxyz"]).T @ np.asarray(REGRASP_OFFSETS_M_A1B[min(int(self._grasp_retries), len(REGRASP_OFFSETS_M_A1B) - 1)])
            kw["pred_grasp_4d"] = g4
            if self.state in (fsm_enum.APPROACH_GRASP_IBVS, fsm_enum.DESCEND_CLAMP) and max(f_t, f_l) > ca.grasp_abort_force_n:
                self._grasp_hi_f += 1
                if self._grasp_hi_f >= 2 and self._grasp_retries < ca.max_grasp_retries:
                    self._grasp_retries += 1; self.regrasp_abort_ticks += 1; self._grasp_hi_f = 0
                    self._retract_target_pos = p_cur + np.array([0.0, 0.0, 0.035]); self._set_state(fsm_enum.RETRACT_RETRY)
            else: self._grasp_hi_f = 0
            if self.state == fsm_enum.LIFT_ALIGN_IBVS and self._prev_z is not None and (self._prev_z - float(p_cur[2])) > 0.0005:
                self._z_sag = min(ca.z_sag_max_m, self._z_sag + ca.z_sag_ki * (self._prev_z - float(p_cur[2])))
            elif self.state in (fsm_enum.APPROACH_GRASP_IBVS, fsm_enum.DESCEND_CLAMP): self._z_sag, self._prev_z = 0.0, None
            if self.state == fsm_enum.GUARDED_CONTACT_SPIRAL and self._fk_spiral_active:
                self._sp_ticks += 1; frac = min(1.0, max(0.0, float(self._sp_ticks - ca.spiral_expand_start) / max(1.0, float(ca.spiral_expand_span))))
                self.cfg.spiral_r_max_m = ca.spiral_inner_r_m + frac * (ca.spiral_outer_r_m - ca.spiral_inner_r_m)
                if self._fk_spiral_anchor_pos is not None:
                    self._base_sp_z = float(self._fk_spiral_anchor_pos[2]) if self._base_sp_z is None else self._base_sp_z
                    self._fk_spiral_anchor_pos[2] = self._base_sp_z + ca.spiral_ring1_z_bias_m + frac * (ca.spiral_ring2_z_bias_m - ca.spiral_ring1_z_bias_m)
                if self.use_live_ibvs and not self._fk_phi_frozen and self._sp_ticks >= ca.spiral_recenter_ticks and self._rec_used < ca.max_visual_recenters and self._contact_lock_pos is not None:
                    self._rec_used += 1; self._fk_spiral_active = self._fk_phi_frozen = False; self._fk_ratchet_total_m, self._sp_ticks, self._base_sp_z = 0.0, 0, None
                    self._contact_tcp_hist.clear(); self._retract_target_pos = self._contact_lock_pos - ca.recenter_retract_ax_m * push_ax + np.array([0.0, 0.0, ca.recenter_lift_z_m]); self._set_state(fsm_enum.RETRACT_RETRY)
            elif self.state != fsm_enum.GUARDED_CONTACT_SPIRAL: self._sp_ticks, self._base_sp_z = 0, None
            if self.state == fsm_enum.DROP_IN_INSERT and self._fk_drop_in_latched:
                self._low_f_streak = (self._low_f_streak + 1) if f_t < 0.22 else 0
                act_d = max(0.0, float(np.dot(p_cur - self._fk_drop_in_anchor_pos, push_ax))) if self._fk_drop_in_anchor_pos is not None else 0.0
                self._fk_insert_progress_m = min(self._fk_insert_progress_m, act_d + 0.013)
                self.cfg.bore_insert_step_m = ca.bore_hi_step_m if f_l > 15.5 else (ca.bore_mid_step_m if f_l > 10.5 else ca.bore_free_step_m)
                if self._contact_lock_pos is not None and self._low_f_streak >= 8 and act_d >= 0.012:
                    dl = p_cur - self._contact_lock_pos
                    if (float(self._contact_lock_pos[2]) - float(p_cur[2])) > 0.010 or float(np.linalg.norm(dl - float(np.dot(dl, push_ax)) * push_ax)) > 0.022:
                        self._fk_drop_in_latched = self._fk_spiral_active = self._fk_phi_frozen = False; self._fk_ratchet_total_m = 0.0; self._low_f_streak = self._stall_ticks = 0; self._prev_bore_p = None
                        self._contact_tcp_hist.clear(); self._retract_target_pos = self._contact_lock_pos - 0.014 * push_ax + np.array([0.0, 0.0, 0.004]); self._set_state(fsm_enum.RETRACT_RETRY)
            else: self._low_f_streak = 0
            fc, cdev = kw.pop("force_critic", None), kw.pop("critic_device", None)
            if kw.get("rl_action_8") is not None:
                self.critic_evals += 1; ib6 = np.asarray(kw["live_hole_6d"] if kw.get("live_hole_6d") is not None else kw["pred_hole_6d"], dtype=np.float32).reshape(6)
                kw["rl_action_8"], prj = project_force_critic_a1b(kw["rl_action_8"], w6_tared=w6_t, f_lead_n=f_l, ibvs_6d=ib6, in_spiral=bool(self._fk_spiral_active), phi_frozen=bool(self._fk_phi_frozen), latched=bool(self._fk_drop_in_latched), critic=fc, device=cdev, cfg=ca)
                self.critic_projs += int(prj)
            act, info = super().compute_joint_command(**kw)
            dp_ex, dr_ex = np.array([0.0, 0.0, 0.30 * self._z_sag if self.state == fsm_enum.LIFT_ALIGN_IBVS else 0.0]), np.zeros(3)
            if self.state == fsm_enum.GUARDED_CONTACT_SPIRAL and self._contact_lock_pos is not None and float(p_cur[2]) < (float(self._contact_lock_pos[2]) - ca.spiral_z_floor_below_lock_m):
                dp_ex[2] += min(0.006, float(self._contact_lock_pos[2]) - ca.spiral_z_floor_below_lock_m - float(p_cur[2]))
            if self.state == fsm_enum.DROP_IN_INSERT and self._fk_drop_in_latched:
                adv = float(np.dot(p_cur - self._prev_bore_p, push_ax)) if self._prev_bore_p is not None else 0.001
                self._prev_bore_p = p_cur.copy(); self._stall_ticks = (self._stall_ticks + 1) if adv < ca.bore_stall_dx_m else 0
                act_d = max(0.0, float(np.dot(p_cur - self._fk_drop_in_anchor_pos, push_ax))) if self._fk_drop_in_anchor_pos is not None else 0.0
                if self._stall_ticks >= ca.shallow_unlatch_ticks and act_d < ca.shallow_unlatch_depth_m and self._unlatches < 1:
                    self._unlatches += 1; self._fk_drop_in_latched = self._fk_phi_frozen = False; self._fk_spiral_active = True; self._fk_ratchet_total_m = 0.0
                    self._fk_spiral_phi += 0.65; self._stall_ticks, self._prev_bore_p = 0, None; self._set_state(fsm_enum.GUARDED_CONTACT_SPIRAL); dp_ex += -0.006 * push_ax
                else:
                    dp_b, dr_b, unw = compute_bore_rcc_unwedge_a1b(w6_t, push_ax, self._stall_ticks, self._unw_phase, ca)
                    dp_ex += dp_b; dr_ex += dr_b; self._unw_phase += int(unw); self.unwedge_ticks += int(unw)
            else: self._prev_bore_p, self._stall_ticks = None, 0
            if float(np.linalg.norm(dp_ex)) > 1e-6 or float(np.linalg.norm(dr_ex)) > 1e-6:
                dq = dls_ik_fn(kw["jacobian_world_6x7"], dp_ex, dr_ex, damping=0.075, max_pos_step_m=0.006, max_rot_step_rad=0.020, max_dq_rad=0.030)
                act = np.asarray(act, dtype=np.float32).copy(); act[:7] = np.clip(act[:7] + np.asarray(dq, dtype=np.float32)[:7], kw["act_low"][:7], kw["act_high"][:7])
            in_grasp = self.state in (fsm_enum.APPROACH_GRASP_IBVS, fsm_enum.DESCEND_CLAMP, fsm_enum.LIFT_ALIGN_IBVS, fsm_enum.RETRACT_RETRY)
            low_z = bool(self.state == fsm_enum.DESCEND_CLAMP or (self.state == fsm_enum.APPROACH_GRASP_IBVS and float(p_cur[2]) < 0.12))
            act, capped = apply_preimpact_and_force_cap_a1b(act, kw["qpos_7"], kw["jacobian_world_6x7"], w6_t, f_l, in_grasp_stage=in_grasp, low_z_grasp=low_z, dls_ik_fn=dls_ik_fn, act_low=kw["act_low"], act_high=kw["act_high"], cfg=ca)
            self.force_cap_ticks += int(capped); self._prev_z = float(p_cur[2]); return act, info
    return Phase23AA1BPegController

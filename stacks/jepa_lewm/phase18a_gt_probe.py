#!/usr/bin/env python3
"""Phase 18A 60-second GT-Roundtrip Physics Forensics Probe (`7800..7805`, ZERO vision error).

Additive Phase 18A diagnostic (ZERO edits to Phase 0-17 files or frozen `safety_fsm.py`).
Compares `JacobianImpedancePegExpert` baseline vs current `RecoverableIBVSSpiralController18A`
(with 10-tick trace on failing seeds) vs 3 non-privileged preload/force-gate variants in ONE VM boot.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase13a_tier1_env import NoisyWristFTSensor  # noqa: E402
from phase14a_peg_expert import (  # noqa: E402
    JacobianImpedancePegExpert,
    _apply_peg_physics_dr,
    _extract_bool_flag,
    compose_pose,
    damped_least_squares_ik_step,
    extract_sapien_peg_snapshot,
    invert_pose,
    orientation_error_rotvec,
    quat_wxyz_to_rotmat,
)
from phase15a_peg_policy import _extract_proprio_18d  # noqa: E402
from phase18a_peg_ibvs_spiral_rl import (  # noqa: E402
    GRIPPER_CLOSED_14A,
    PEG_VAL_SEEDS_18A,
    IBVSForceFSMState18A,
    RecoverableIBVSSpiralConfig18A,
    RecoverableIBVSSpiralController18A,
)
from phase18a_pure_vision_w17 import compute_train_only_wrist_ibvs_targets_18a  # noqa: E402


def _is_grasping(uw: Any, info_d: Any) -> bool:
    g = _extract_bool_flag(info_d, "is_grasped") or _extract_bool_flag(info_d, "is_peg_grasped")
    if (not g) and hasattr(uw.agent, "is_grasping") and hasattr(uw, "peg"):
        try:
            gv = uw.agent.is_grasping(uw.peg)
            g = bool(gv.any()) if hasattr(gv, "any") else bool(np.any(gv))
        except Exception:
            pass
    return g


def _run_force_gated_variant(
    env: Any,
    pmodel: Any,
    tcp_idx: int,
    act_low: np.ndarray,
    act_high: np.ndarray,
    seeds: List[int],
    *,
    name: str,
    preload_m: float,
    frozen_preload_m: float,
    high_f_thresh_n: float,
    high_f_preload_m: float,
    lat_comp_m_per_n: float,
    ratchet_step_m: float,
    latch_m: float,
    axial_ramp_mode: bool = False,
    spiral_r_max_m: float = 0.0120,
    trace_seeds: Optional[set] = None,
    max_eval_steps: int = 200,
) -> Dict[str, Any]:
    import torch  # type: ignore
    from phase11a_residual_force import extract_real_sapien_ee_wrench  # noqa: E402

    uw = env.unwrapped
    ft = NoisyWristFTSensor(seed=4000)
    cfg = RecoverableIBVSSpiralConfig18A(
        spiral_axial_preload_m=float(preload_m),
        spiral_r_max_m=float(spiral_r_max_m),
        fk_drop_in_advance_m=float(latch_m),
    )
    ok = 0
    per_seed: List[Dict[str, Any]] = []
    for gs in seeds:
        g_obs, g_info = env.reset(seed=int(gs))
        _apply_peg_physics_dr(env, int(gs))
        ft.reset(seed=int(gs))
        ctrl = RecoverableIBVSSpiralController18A(cfg=cfg, use_ft_spiral=True)
        g_locked_ins: Optional[np.ndarray] = None
        g_rel_p: Optional[np.ndarray] = None
        g_rel_q: Optional[np.ndarray] = None
        g_rel_ref = False
        succ, pf, min_yz = 0, 0.0, 9999.0
        last_hh = [0.0, 0.0, 0.0]
        axial_ramp_prog = 0.0
        traces: List[Dict[str, Any]] = []
        for t in range(int(max_eval_steps)):
            gw6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
            gnw6 = ft.measure(gw6)
            gp18 = _extract_proprio_18d(g_obs)
            gg = _is_grasping(uw, g_info)
            gsnap = extract_sapien_peg_snapshot(
                env, pmodel, tcp_idx, wrench_6d=gw6, is_grasped=gg, is_success=_extract_bool_flag(g_info, "success")
            )
            diff_hh = gsnap.peg_head_pos - gsnap.hole_pos
            last_hh = [round(float(x) * 1000.0, 2) for x in diff_hh]
            if g_locked_ins is None:
                Rh = quat_wxyz_to_rotmat(gsnap.hole_quat_wxyz)
                hx_g = Rh[:, 0] / max(float(np.linalg.norm(Rh[:, 0])), 1e-9)
                if float(np.dot(hx_g, gsnap.hole_pos - gsnap.peg_pos)) < 0.0:
                    hx_g = -hx_g
                g_locked_ins = hx_g.copy()
            d_ax = float(np.dot(diff_hh, g_locked_ins))
            yz_mm = float(np.linalg.norm(diff_hh - d_ax * g_locked_ins)) * 1000.0
            if gg:
                min_yz = min(min_yz, yz_mm)
            if gg and g_rel_p is None:
                pi, qi = invert_pose(gsnap.peg_pos, gsnap.peg_quat_wxyz)
                g_rel_p, g_rel_q = compose_pose(pi, qi, gsnap.tcp_pos, gsnap.tcp_quat_wxyz)
            lift_done_now = (
                ctrl._lift_target_z is not None and float(gsnap.tcp_pos[2]) >= float(ctrl._lift_target_z) - 0.015
            )
            if (
                gg
                and (not g_rel_ref)
                and ctrl.state == IBVSForceFSMState18A.LIFT_ALIGN_IBVS
                and (lift_done_now or ctrl._state_ticks >= int(ctrl.cfg.lift_ticks))
            ):
                pi, qi = invert_pose(gsnap.peg_pos, gsnap.peg_quat_wxyz)
                g_rel_p, g_rel_q = compose_pose(pi, qi, gsnap.tcp_pos, gsnap.tcp_quat_wxyz)
                g_rel_ref = True

            gt_w = compute_train_only_wrist_ibvs_targets_18a(
                gsnap, locked_insert_dir=g_locked_ins, grasp_rel_p=g_rel_p, grasp_rel_q=g_rel_q
            )
            gdx, _ = ctrl.update_kinematic_displacement_history(gsnap.tcp_pos, gsnap.tcp_quat_wxyz)

            # Optionally override GUARDED_CONTACT_SPIRAL active target for clean variant comparison
            f_opp = max(0.0, -float(np.dot(gnw6[:3], g_locked_ins)))
            f_lat_v = gnw6[:3] - float(np.dot(gnw6[:3], g_locked_ins)) * g_locked_ins
            if axial_ramp_mode and ctrl.state == IBVSForceFSMState18A.GUARDED_CONTACT_SPIRAL:
                # Force-gated smooth axial advance (matches non-privileged phase14a physics!)
                if f_opp < float(high_f_thresh_n):
                    axial_ramp_prog = min(0.160, axial_ramp_prog + float(preload_m))
                R_t = quat_wxyz_to_rotmat(gsnap.tcp_quat_wxyz)
                dp_hole_w = R_t @ gt_w["hole_6d"][:3]
                dp_lat = dp_hole_w - float(np.dot(dp_hole_w, g_locked_ins)) * g_locked_ins
                comp = f_lat_v * float(lat_comp_m_per_n) if float(np.linalg.norm(f_lat_v)) > 1.5 else np.zeros(3)
                pos_err = 0.70 * dp_lat + comp + float(preload_m if f_opp < float(high_f_thresh_n) else high_f_preload_m) * g_locked_ins
                rot_err = 0.70 * (R_t @ gt_w["hole_6d"][3:6])
                dq = damped_least_squares_ik_step(
                    gsnap.jacobian_6x7, pos_err, rot_err, damping=0.08, max_pos_step_m=0.012, max_rot_step_rad=0.10, max_dq_rad=0.065
                )
                g_act = np.zeros(8, dtype=np.float32)
                g_act[:7] = np.clip(gsnap.qpos_7 + dq, act_low[:7], act_high[:7])
                g_act[7] = float(GRIPPER_CLOSED_14A)
                g_meta = {"fsm_state": ctrl.state.value, "fk_spiral_phi_frozen": False}
            else:
                # Adjust dynamic preload/ratchet params right before step
                if ctrl._fk_spiral_active and ctrl._fk_spiral_anchor_pos is not None:
                    adv_now = float(np.dot(gsnap.tcp_pos - ctrl._fk_spiral_anchor_pos, g_locked_ins))
                    if adv_now >= float(ratchet_step_m) and float(ratchet_step_m) < 0.0008:
                        step_a = min(0.0025, adv_now)
                        ctrl._fk_spiral_anchor_pos = ctrl._fk_spiral_anchor_pos + step_a * g_locked_ins
                        ctrl._fk_ratchet_total_m += step_a
                        ctrl._fk_phi_frozen = True
                        ctrl._fk_phi_freeze_stall_ticks = 0
                if f_opp > float(high_f_thresh_n):
                    ctrl.cfg.spiral_axial_preload_m = float(high_f_preload_m)
                elif ctrl._fk_phi_frozen:
                    ctrl.cfg.spiral_axial_preload_m = float(frozen_preload_m)
                else:
                    ctrl.cfg.spiral_axial_preload_m = float(preload_m)
                g_act, g_meta = ctrl.compute_joint_command(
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

            if trace_seeds and gs in trace_seeds and (t % 15 == 0 or t == max_eval_steps - 1):
                hx_peg = float(gsnap.peg_half_sizes[0])
                ent_mm = round((d_ax + hx_peg) * 1000.0, 2)
                traces.append(
                    {
                        "t": t,
                        "st": g_meta["fsm_state"],
                        "ent_mm": ent_mm,
                        "yz_mm": round(yz_mm, 2),
                        "f_opp": round(f_opp, 2),
                        "f_norm": round(float(np.linalg.norm(gw6[:3])), 2),
                        "cmd_h_mm": [round(float(x) * 1000.0, 1) for x in gt_w["hole_6d"][:3]],
                        "cmd_dr": round(float(np.linalg.norm(gt_w["hole_6d"][3:6])), 3),
                        "sp": int(ctrl._fk_spiral_active),
                        "frz": int(ctrl._fk_phi_frozen),
                        "r_mm": round(float(ctrl._fk_spiral_r) * 1000.0, 2),
                        "rat_mm": round(float(ctrl._fk_ratchet_total_m) * 1000.0, 2),
                    }
                )

            g_obs, _, g_term, g_trunc, g_info = env.step(g_act)
            tw_g = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
            pf = max(pf, float(np.linalg.norm(gw6[:3])), float(np.linalg.norm(tw_g[:3])))
            if _extract_bool_flag(g_info, "success"):
                succ = 1
                break
            if bool(g_term.any() if isinstance(g_term, torch.Tensor) else np.any(g_term)) or bool(
                g_trunc.any() if isinstance(g_trunc, torch.Tensor) else np.any(g_trunc)
            ):
                break
        ok += succ
        rec: Dict[str, Any] = {
            "seed": int(gs),
            "sr": succ,
            "min_yz": round(min_yz, 2) if min_yz < 9000.0 else None,
            "pf": round(pf, 2),
            "sp": int(ctrl.fk_spiral_triggers_total),
            "lat": int(ctrl.fk_drop_in_latches_total),
            "hh": last_hh,
            "hs": [round(float(x) * 1000.0, 2) for x in gsnap.peg_half_sizes],
        }
        if traces:
            rec["trace"] = traces
        per_seed.append(rec)
    out = {"variant": name, "k": ok, "n": len(seeds), "sr_pct": round(100.0 * ok / max(1, len(seeds)), 1), "per_seed": per_seed}
    print(f"[gt_probe:{name}] {ok}/{len(seeds)} ({out['sr_pct']}%) " + " | ".join(f"{r['seed']}:sr={r['sr']},yz={r['min_yz']},pf={r['pf']},lat={r['lat']}" for r in per_seed), flush=True)
    return out


def run_gt_probe_18a(out_dir: Path) -> Dict[str, Any]:
    import gymnasium as gym  # type: ignore
    import mani_skill.envs  # type: ignore  # noqa: F401
    import torch  # type: ignore
    from phase11a_residual_force import extract_real_sapien_ee_wrench  # noqa: E402

    seeds = [int(s) for s in PEG_VAL_SEEDS_18A[:6]]
    env = gym.make(
        "PegInsertionSide-v1",
        robot_uids="panda_wristcam",
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        reward_mode="dense",
        sensor_configs=dict(width=224, height=224),
        sim_backend="cpu",
        render_backend="gpu",
        render_mode="rgb_array",
        num_envs=1,
        max_episode_steps=240,
    )
    uw = env.unwrapped
    robot = uw.agent.robot
    pmodel = robot.create_pinocchio_model()
    tcp_idx = [str(l.name) for l in robot.get_links()].index(str(uw.agent.tcp.name))
    act_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
    act_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)

    # 1. Expert baseline on EXACT same 7800..7805 seeds!
    exp_ok, exp_rows = 0, []
    for gs in seeds:
        obs, info = env.reset(seed=int(gs))
        _apply_peg_physics_dr(env, int(gs))
        exp = JacobianImpedancePegExpert(); exp.reset()
        succ, pf, t_end = 0, 0.0, 0
        for t in range(220):
            w6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
            sn = extract_sapien_peg_snapshot(env, pmodel, tcp_idx, wrench_6d=w6, is_grasped=_is_grasping(uw, info), is_success=_extract_bool_flag(info, "success"))
            act = exp.compute_action(sn)
            obs, _, term, trunc, info = env.step(act)
            pf = max(pf, float(np.linalg.norm(w6[:3])))
            t_end = t + 1
            if _extract_bool_flag(info, "success"):
                succ = 1; break
            if bool(term.any() if isinstance(term, torch.Tensor) else np.any(term)) or bool(trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)):
                break
        exp_ok += succ
        exp_rows.append({"seed": gs, "sr": succ, "pf": round(pf, 2), "t": t_end, "stage": exp.stage.value, "hh": [round(float(x)*1000, 2) for x in (sn.peg_head_pos - sn.hole_pos)], "hs": [round(float(x)*1000, 2) for x in sn.peg_half_sizes]})
    exp_res = {"variant": "expert_p14a_baseline", "k": exp_ok, "n": len(seeds), "sr_pct": round(100.0 * exp_ok / len(seeds), 1), "per_seed": exp_rows}
    print(f"[gt_probe:expert] {exp_ok}/{len(seeds)} ({exp_res['sr_pct']}%) " + " | ".join(f"{r['seed']}:sr={r['sr']},t={r['t']},pf={r['pf']}" for r in exp_rows), flush=True)

    results = [exp_res]
    results.append(
        _run_force_gated_variant(
            env, pmodel, tcp_idx, act_low, act_high, seeds,
            name="current_w112_trace", preload_m=0.0018, frozen_preload_m=0.0020,
            high_f_thresh_n=999.0, high_f_preload_m=0.0018, lat_comp_m_per_n=0.0,
            ratchet_step_m=0.0008, latch_m=0.0040, trace_seeds={7800, 7801},
        )
    )
    results.append(
        _run_force_gated_variant(
            env, pmodel, tcp_idx, act_low, act_high, seeds,
            name="varA_fg_3p8_frz5p5", preload_m=0.0038, frozen_preload_m=0.0055,
            high_f_thresh_n=8.0, high_f_preload_m=0.0012, lat_comp_m_per_n=0.0,
            ratchet_step_m=0.0006, latch_m=0.0035,
        )
    )
    results.append(
        _run_force_gated_variant(
            env, pmodel, tcp_idx, act_low, act_high, seeds,
            name="varB_fg_6p0_frz9p0", preload_m=0.0060, frozen_preload_m=0.0090,
            high_f_thresh_n=12.0, high_f_preload_m=0.0015, lat_comp_m_per_n=0.0,
            ratchet_step_m=0.0005, latch_m=0.0030,
        )
    )
    results.append(
        _run_force_gated_variant(
            env, pmodel, tcp_idx, act_low, act_high, seeds,
            name="varC_p14_axial_ramp_12N", preload_m=0.0060, frozen_preload_m=0.0060,
            high_f_thresh_n=12.0, high_f_preload_m=0.0010, lat_comp_m_per_n=0.0004,
            ratchet_step_m=0.0005, latch_m=0.0030, axial_ramp_mode=True,
        )
    )
    results.append(
        _run_force_gated_variant(
            env, pmodel, tcp_idx, act_low, act_high, seeds,
            name="varD_p14_axial_ramp_18N", preload_m=0.0070, frozen_preload_m=0.0070,
            high_f_thresh_n=18.0, high_f_preload_m=0.0015, lat_comp_m_per_n=0.0005,
            ratchet_step_m=0.0005, latch_m=0.0030, axial_ramp_mode=True,
        )
    )
    env.close()
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = {"status": "OK_GT_PROBE", "results": results}
    (out_dir / "phase18a_gt_probe.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep

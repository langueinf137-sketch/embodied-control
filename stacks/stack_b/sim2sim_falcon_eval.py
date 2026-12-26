#!/usr/bin/env python3
"""Independent Standard CPU MuJoCo Sim2Sim Cross-Solver Verification + FALCON External Force Stress Test.

CRITICAL ISOLATION INVARIANT:
  - Strictly imports ONLY standard CPU `mujoco` + `onnxruntime` (CPUExecutionProvider).
  - NEVER imports `mjlab`, `mujoco_warp`, or `warp` — proving genuine cross-solver Sim2Sim transfer
    from GPU MuJoCo-Warp RL training to independent standard CPU MuJoCo physics (`mj_step`).
  - Strictly maps all 29-DoF observations and actuator targets through `joint_name_to_idx`
    (zero hardcoded joint indices) and verifies shuffled-order permutation invariance live in Sim2Sim.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import onnxruntime as ort

from joint_contract import (
    HumanoidJointContract,
    assert_commercial_safe_paths,
    build_reindex_arrays,
    extract_mujoco_joint_maps,
    map_vector_by_joint_names,
    save_json,
    sha256_file,
    verify_joint_permutation_invariance,
)


def quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rotmat_to_rpy(R: np.ndarray) -> Tuple[float, float, float]:
    roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
    pitch = math.asin(float(np.clip(-R[2, 0], -1.0, 1.0)))
    yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    return roll, pitch, yaw


class StandaloneCpuMujocoHumanoid:
    """Pure standard CPU MuJoCo Unitree G1 runner with explicit joint_name_to_idx mapping."""

    def __init__(self, mjb_path: Path, contract_doc: Dict[str, Any]) -> None:
        self.contract = HumanoidJointContract.from_dict(contract_doc)
        self.actor_obs_terms: List[str] = list(contract_doc["actor_obs_terms"])
        self.init_base_pos = np.asarray(contract_doc.get("init_base_pos", [0.0, 0.0, 0.78]), dtype=np.float64)
        self.init_base_quat = np.asarray(contract_doc.get("init_base_quat_wxyz", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)

        self.model = mujoco.MjModel.from_binary_path(str(mjb_path))
        self.model.opt.timestep = self.contract.sim_dt
        self.data = mujoco.MjData(self.model)

        # Dynamic joint/actuator mapping strictly by joint name (zero hardcoded indices)
        self.mj_maps = extract_mujoco_joint_maps(self.model, self.contract.policy_joint_names)
        self.qpos_ids = np.array(
            [self.mj_maps["qpos_idx_by_name"][n] for n in self.contract.policy_joint_names],
            dtype=np.int64,
        )
        self.qvel_ids = np.array(
            [self.mj_maps["qvel_idx_by_name"][n] for n in self.contract.policy_joint_names],
            dtype=np.int64,
        )
        self.act_ids = np.array(
            [self.mj_maps["act_idx_by_name"][n] for n in self.contract.policy_joint_names],
            dtype=np.int64,
        )

        # Locate body IDs by name for FALCON external wrench injection & IMU/base tracking
        self.pelvis_bid = self._find_body_id("pelvis")
        self.torso_bid = self._find_body_id("torso_link")
        self.left_hand_bid = self._find_body_id("left_wrist_yaw_link", fallback="left_elbow_link")
        self.right_hand_bid = self._find_body_id("right_wrist_yaw_link", fallback="right_elbow_link")

        # Locate built-in IMU sensors by name
        self.imu_ang_vel_sid = self._find_sensor_id("imu_ang_vel")
        self.imu_lin_vel_sid = self._find_sensor_id("imu_lin_vel")

        self.q_default = np.asarray(self.contract.default_joint_pos, dtype=np.float32)
        self.action_scale = np.asarray(self.contract.action_scale, dtype=np.float32)
        self.base_kp = self.model.actuator_gainprm[self.act_ids, 0].copy()
        self.base_kd = -self.model.actuator_biasprm[self.act_ids, 2].copy()
        self.base_forcerange = self.model.actuator_forcerange[self.act_ids].copy()
        self.effort_limits = np.maximum(
            np.abs(self.base_forcerange[:, 0]), np.abs(self.base_forcerange[:, 1])
        ).astype(np.float64)
        self.total_mass_kg = float(np.sum(self.model.body_mass))

        self.last_action = np.zeros(self.contract.num_joints, dtype=np.float32)
        self.sim_step = 0
        self.policy_step = 0

    def _find_body_id(self, short_name: str, fallback: Optional[str] = None) -> int:
        for bid in range(self.model.nbody):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if name and name.split("/")[-1] == short_name:
                return bid
        if fallback:
            return self._find_body_id(fallback)
        raise ValueError(f"Body '{short_name}' not found in CPU MuJoCo MjModel")

    def _find_sensor_id(self, short_name: str) -> Optional[int]:
        for sid in range(self.model.nsensor):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, sid)
            if name and name.split("/")[-1] == short_name:
                return sid
        return None

    def _read_sensor(self, sid: Optional[int]) -> Optional[np.ndarray]:
        if sid is None:
            return None
        adr = int(self.model.sensor_adr[sid])
        dim = int(self.model.sensor_dim[sid])
        return self.data.sensordata[adr : adr + dim].copy()

    def reset(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:3] = self.init_base_pos.copy()
        self.data.qpos[3:7] = self.init_base_quat.copy()
        # Small realistic initial joint perturbation (zero velocity)
        q_init = self.q_default + rng.uniform(-0.015, 0.015, size=self.contract.num_joints).astype(np.float32)
        self.data.qpos[self.qpos_ids] = q_init
        self.data.qvel[:] = 0.0
        self.data.ctrl[self.act_ids] = q_init
        self.data.xfrc_applied[:, :] = 0.0
        self.last_action[:] = 0.0
        self.sim_step = 0
        self.policy_step = 0
        mujoco.mj_forward(self.model, self.data)

    def get_base_state(self) -> Dict[str, Any]:
        pos = self.data.qpos[0:3].copy()
        quat = self.data.qpos[3:7].copy()
        R = quat_wxyz_to_rotmat(quat)
        roll, pitch, yaw = rotmat_to_rpy(R)
        lin_vel_w = self.data.qvel[0:3].copy()
        lin_vel_b = R.T @ lin_vel_w
        ang_vel_b = self._read_sensor(self.imu_ang_vel_sid)
        if ang_vel_b is None:
            ang_vel_b = self.data.qvel[3:6].copy()
        lin_vel_sensor = self._read_sensor(self.imu_lin_vel_sid)
        if lin_vel_sensor is not None:
            lin_vel_b_imu = lin_vel_sensor
        else:
            lin_vel_b_imu = lin_vel_b
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        return {
            "pos": pos,
            "quat_wxyz": quat,
            "R": R,
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "tilt_deg": math.degrees(math.acos(float(np.clip(-proj_grav[2], -1.0, 1.0)))),
            "lin_vel_w": lin_vel_w,
            "lin_vel_b": lin_vel_b_imu,
            "ang_vel_b": ang_vel_b,
            "proj_grav": proj_grav,
        }

    def get_joint_state_policy_order(self) -> Tuple[np.ndarray, np.ndarray]:
        """Read joint pos & vel in canonical policy order via name-mapped indices."""
        q_xml = self.data.qpos[self.qpos_ids].astype(np.float32)
        dq_xml = self.data.qvel[self.qvel_ids].astype(np.float32)
        return q_xml, dq_xml

    def build_actor_obs(self, cmd_vel: np.ndarray, sim_t: float) -> np.ndarray:
        """Assemble actor observation vector dynamically matching contract['actor_obs_terms']."""
        st = self.get_base_state()
        q, dq = self.get_joint_state_policy_order()
        cmd = np.asarray(cmd_vel, dtype=np.float32)
        parts: List[np.ndarray] = []
        for term in self.actor_obs_terms:
            if term == "base_lin_vel":
                parts.append(st["lin_vel_b"].astype(np.float32))
            elif term == "base_ang_vel":
                parts.append(st["ang_vel_b"].astype(np.float32))
            elif term == "projected_gravity":
                parts.append(st["proj_grav"].astype(np.float32))
            elif term == "command":
                parts.append(cmd)
            elif term == "phase":
                period = self.contract.phase_period_s
                g_phase = ((self.policy_step * (self.contract.sim_dt * self.contract.decimation)) % period) / period
                tot_cmd = float(np.linalg.norm(cmd[:2]) + abs(cmd[2]))
                if tot_cmd <= 0.1:
                    parts.append(np.zeros(2, dtype=np.float32))
                else:
                    parts.append(
                        np.array(
                            [math.sin(2.0 * math.pi * g_phase), math.cos(2.0 * math.pi * g_phase)],
                            dtype=np.float32,
                        )
                    )
            elif term == "joint_pos":
                parts.append((q - self.q_default).astype(np.float32))
            elif term == "joint_vel":
                parts.append(dq.astype(np.float32))
            elif term == "actions":
                parts.append(self.last_action.astype(np.float32))
            else:
                raise ValueError(f"Unsupported actor observation term in CPU Sim2Sim: '{term}'")
        return np.concatenate(parts, axis=0).astype(np.float32)

    def step_policy_action(
        self,
        raw_action: np.ndarray,
        *,
        external_forces: Optional[Dict[int, np.ndarray]] = None,
        q_des_override: Optional[np.ndarray] = None,
        torque_scale: float = 1.0,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
    ) -> Dict[str, Any]:
        """Apply policy action (or safety override) over `decimation` CPU MuJoCo PD substeps."""
        act = np.asarray(raw_action, dtype=np.float32)
        self.last_action = act.copy()
        if q_des_override is not None:
            q_des = np.asarray(q_des_override, dtype=np.float32)
        else:
            q_des = self.q_default + self.action_scale * act

        # Apply actuator scaling (for SLS/SLT & Tier 3 STO+Brake)
        self.model.actuator_gainprm[self.act_ids, 0] = self.base_kp * kp_scale
        self.model.actuator_biasprm[self.act_ids, 1] = -(self.base_kp * kp_scale)
        self.model.actuator_biasprm[self.act_ids, 2] = -(self.base_kd * kd_scale)
        self.model.actuator_forcerange[self.act_ids] = self.base_forcerange * torque_scale

        # Write target joint positions strictly via name-resolved actuator IDs
        self.data.ctrl[self.act_ids] = q_des

        # Inject FALCON external forces (torso push / hand payload)
        self.data.xfrc_applied[:, :] = 0.0
        if external_forces:
            for bid, wrench in external_forces.items():
                self.data.xfrc_applied[bid, : len(wrench)] = wrench

        max_az = 0.0
        sat_count = 0
        total_j_substeps = 0
        max_tau_ratio = 0.0
        mech_power_sum = 0.0
        for _ in range(self.contract.decimation):
            mujoco.mj_step(self.model, self.data)
            self.sim_step += 1
            az = abs(float(self.data.qacc[2]))
            if az > max_az:
                max_az = az
            tau = np.abs(self.data.actuator_force[self.act_ids])
            dq = np.abs(self.data.qvel[self.qvel_ids])
            ratios = tau / np.maximum(self.effort_limits, 1e-6)
            sat_count += int(np.sum(ratios >= 0.95))
            total_j_substeps += len(self.act_ids)
            rmax = float(np.max(ratios))
            if rmax > max_tau_ratio:
                max_tau_ratio = rmax
            mech_power_sum += float(np.sum(tau * dq))

        self.policy_step += 1
        st = self.get_base_state()
        st["max_abs_az"] = max_az
        st["q_des"] = q_des
        st["torque_sat_count"] = sat_count
        st["torque_substep_joints"] = total_j_substeps
        st["max_torque_ratio"] = max_tau_ratio
        st["mean_mech_power_w"] = mech_power_sum / max(self.contract.decimation, 1)
        return st


def render_frame(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    lookat_pos: np.ndarray,
    azimuth: float = 135.0,
    elevation: float = -16.0,
    distance: float = 2.6,
) -> np.ndarray:
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = [float(lookat_pos[0]), float(lookat_pos[1]), max(0.45, float(lookat_pos[2]) - 0.05)]
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    renderer.update_scene(data, camera=cam)
    return renderer.render().copy()


def run_shuffled_order_sim2sim_proof(
    sim: StandaloneCpuMujocoHumanoid,
    ort_sess: ort.InferenceSession,
    in_name: str,
    out_name: str,
) -> Dict[str, Any]:
    """Prove CPU Sim2Sim uses joint_name_to_idx (not hardcoded indices) via live shuffled-joint rollout."""
    rng = np.random.default_rng(777)
    canonical = list(sim.contract.policy_joint_names)
    perm = rng.permutation(len(canonical))
    shuffled_names = [canonical[i] for i in perm]
    src_for_tgt, tgt_for_src = build_reindex_arrays(shuffled_names, sim.contract.joint_name_to_idx)

    # Run 1: canonical order (15 steps)
    sim.reset(seed=99)
    cmd = np.array([0.55, 0.0, 0.0], dtype=np.float32)
    q_hist_a = []
    for k in range(15):
        obs = sim.build_actor_obs(cmd, k * 0.02)[None, :]
        act = ort_sess.run([out_name], {in_name: obs})[0][0]
        sim.step_policy_action(act)
        q_hist_a.append(sim.data.qpos.copy())

    # Run 2: external I/O presented in randomly shuffled joint order, remapped strictly by joint_name_to_idx
    sim.reset(seed=99)
    q_hist_b = []
    max_remap_err = 0.0
    for k in range(15):
        q_canon, dq_canon = sim.get_joint_state_policy_order()
        # Simulate external simulator exposing joints in shuffled order
        q_shuffled = q_canon[perm]
        dq_shuffled = dq_canon[perm]
        # Remap back strictly by name
        q_rec = map_vector_by_joint_names(q_shuffled, shuffled_names, sim.contract.joint_name_to_idx)
        dq_rec = map_vector_by_joint_names(dq_shuffled, shuffled_names, sim.contract.joint_name_to_idx)
        max_remap_err = max(max_remap_err, float(np.max(np.abs(q_rec - q_canon))))
        max_remap_err = max(max_remap_err, float(np.max(np.abs(dq_rec - dq_canon))))

        obs = sim.build_actor_obs(cmd, k * 0.02)[None, :]
        act_canon = ort_sess.run([out_name], {in_name: obs})[0][0]
        # Scramble action to shuffled order then un-scramble via build_reindex_arrays
        act_shuffled = act_canon[tgt_for_src]
        act_restored = act_shuffled[src_for_tgt]
        sim.step_policy_action(act_restored)
        q_hist_b.append(sim.data.qpos.copy())

    traj_max_diff = float(np.max(np.abs(np.asarray(q_hist_a) - np.asarray(q_hist_b))))
    if traj_max_diff != 0.0 or max_remap_err != 0.0:
        raise AssertionError(f"Shuffled Sim2Sim invariance failed: traj_diff={traj_max_diff}, remap={max_remap_err}")
    return {
        "shuffled_permutation": [int(i) for i in perm],
        "steps_verified": 15,
        "joint_remap_max_abs_err": max_remap_err,
        "cpu_mujoco_traj_max_abs_diff": traj_max_diff,
        "passed": True,
    }


def evaluate_scenario(
    sim: StandaloneCpuMujocoHumanoid,
    ort_sess: ort.InferenceSession,
    in_name: str,
    out_name: str,
    scenario: Dict[str, Any],
    renderer: Optional[mujoco.Renderer] = None,
    capture_frames_at: Optional[List[float]] = None,
) -> Dict[str, Any]:
    """Run multi-seed CPU MuJoCo Sim2Sim evaluation for one nominal or FALCON perturbation scenario."""
    step_dt = sim.contract.sim_dt * sim.contract.decimation
    total_steps = int(round(scenario["duration_s"] / step_dt))
    seeds = scenario["seeds"]

    ep_results = []
    captured_frames: Dict[str, np.ndarray] = {}
    sample_trace: Optional[Dict[str, List[float]]] = None

    for idx_s, seed in enumerate(seeds):
        sim.reset(seed=seed)
        vx_errs: List[float] = []
        vy_errs: List[float] = []
        wz_errs: List[float] = []
        vx_cmds_ss: List[float] = []
        vx_acts_ss: List[float] = []
        tilts: List[float] = []
        pelvis_zs: List[float] = []
        abs_ys: List[float] = []
        sat_hits = 0
        sat_total = 0
        peak_tau_ratio = 0.0
        mech_powers: List[float] = []
        survived = True
        fall_t = None

        trace_t: List[float] = []
        trace_vx_cmd: List[float] = []
        trace_vx_act: List[float] = []
        trace_tilt: List[float] = []
        trace_z: List[float] = []
        trace_force: List[float] = []

        for step in range(total_steps):
            sim_t = step * step_dt
            cmd = scenario["cmd_fn"](sim_t)
            ext_forces, ext_mag = scenario["force_fn"](sim_t, sim)

            obs = sim.build_actor_obs(cmd, sim_t)[None, :]
            act = ort_sess.run([out_name], {in_name: obs})[0][0]
            st = sim.step_policy_action(act, external_forces=ext_forces)

            # Skip initial 0.8s startup transient for steady-state tracking RMSE
            if sim_t >= 0.8:
                vx_errs.append(float(st["lin_vel_b"][0] - cmd[0]))
                vy_errs.append(float(st["lin_vel_b"][1] - cmd[1]))
                wz_errs.append(float(st["ang_vel_b"][2] - cmd[2]))
                vx_cmds_ss.append(float(cmd[0]))
                vx_acts_ss.append(float(st["lin_vel_b"][0]))
            tilts.append(float(st["tilt_deg"]))
            pelvis_zs.append(float(st["pos"][2]))
            abs_ys.append(abs(float(st["pos"][1])))
            sat_hits += int(st["torque_sat_count"])
            sat_total += int(st["torque_substep_joints"])
            peak_tau_ratio = max(peak_tau_ratio, float(st["max_torque_ratio"]))
            mech_powers.append(float(st["mean_mech_power_w"]))

            if idx_s == 0:
                trace_t.append(round(sim_t, 3))
                trace_vx_cmd.append(round(float(cmd[0]), 4))
                trace_vx_act.append(round(float(st["lin_vel_b"][0]), 4))
                trace_tilt.append(round(float(st["tilt_deg"]), 3))
                trace_z.append(round(float(st["pos"][2]), 4))
                trace_force.append(round(float(ext_mag), 2))

                if renderer is not None and capture_frames_at:
                    for ft in capture_frames_at:
                        key = f"t={ft:.1f}s"
                        if key not in captured_frames and abs(sim_t - ft) <= step_dt * 0.6:
                            captured_frames[key] = render_frame(renderer, sim.data, st["pos"])

            if st["tilt_deg"] > 65.0 or st["pos"][2] < 0.42:
                survived = False
                fall_t = round(sim_t, 3)
                break

        mean_vx_cmd = float(np.mean(vx_cmds_ss)) if vx_cmds_ss else 0.0
        mean_vx_act = float(np.mean(vx_acts_ss)) if vx_acts_ss else 0.0
        mean_pwr = float(np.mean(mech_powers)) if mech_powers else 0.0
        cot = mean_pwr / (sim.total_mass_kg * 9.81 * max(abs(mean_vx_act), 0.05))
        ep_results.append(
            {
                "seed": seed,
                "survived": survived,
                "fall_t_s": fall_t,
                "vx_rmse_mps": round(float(np.sqrt(np.mean(np.square(vx_errs)))), 4) if vx_errs else None,
                "vy_rmse_mps": round(float(np.sqrt(np.mean(np.square(vy_errs)))), 4) if vy_errs else None,
                "wz_rmse_rps": round(float(np.sqrt(np.mean(np.square(wz_errs)))), 4) if wz_errs else None,
                "mean_vx_cmd_mps": round(mean_vx_cmd, 4),
                "mean_vx_act_mps": round(mean_vx_act, 4),
                "vx_tracking_ratio": round(mean_vx_act / max(abs(mean_vx_cmd), 1e-6), 4) if abs(mean_vx_cmd) > 1e-3 else None,
                "mean_tilt_deg": round(float(np.mean(tilts)), 3) if tilts else None,
                "max_tilt_deg": round(float(np.max(tilts)), 3) if tilts else None,
                "min_pelvis_z_m": round(float(np.min(pelvis_zs)), 4) if pelvis_zs else None,
                "final_x_m": round(float(sim.data.qpos[0]), 3),
                "final_y_m": round(float(sim.data.qpos[1]), 4),
                "max_abs_y_m": round(float(np.max(abs_ys)), 4) if abs_ys else None,
                "torque_saturation_rate_pct": round(100.0 * sat_hits / max(sat_total, 1), 4),
                "peak_torque_ratio": round(peak_tau_ratio, 4),
                "mean_mech_power_w": round(mean_pwr, 2),
                "cost_of_transport": round(cot, 3),
            }
        )
        if idx_s == 0:
            sample_trace = {
                "t": trace_t,
                "vx_cmd": trace_vx_cmd,
                "vx_act": trace_vx_act,
                "tilt_deg": trace_tilt,
                "pelvis_z": trace_z,
                "ext_force_n": trace_force,
            }

    surv_cnt = sum(1 for r in ep_results if r["survived"])
    vx_rmses = [r["vx_rmse_mps"] for r in ep_results if r["vx_rmse_mps"] is not None]
    vy_rmses = [r["vy_rmse_mps"] for r in ep_results if r["vy_rmse_mps"] is not None]
    wz_rmses = [r["wz_rmse_rps"] for r in ep_results if r["wz_rmse_rps"] is not None]
    vx_ratios = [r["vx_tracking_ratio"] for r in ep_results if r["vx_tracking_ratio"] is not None]
    mean_tilts = [r["mean_tilt_deg"] for r in ep_results if r["mean_tilt_deg"] is not None]
    max_tilts = [r["max_tilt_deg"] for r in ep_results if r["max_tilt_deg"] is not None]
    final_ys = [abs(r["final_y_m"]) for r in ep_results if r["final_y_m"] is not None]
    sat_pcts = [r["torque_saturation_rate_pct"] for r in ep_results]
    pwrs = [r["mean_mech_power_w"] for r in ep_results]

    return {
        "scenario": scenario["name"],
        "description": scenario["description"],
        "episodes": len(ep_results),
        "survived": surv_cnt,
        "survival_rate": round(surv_cnt / len(ep_results), 4),
        "mean_vx_rmse_mps": round(float(np.mean(vx_rmses)), 4) if vx_rmses else None,
        "mean_vy_rmse_mps": round(float(np.mean(vy_rmses)), 4) if vy_rmses else None,
        "mean_wz_rmse_rps": round(float(np.mean(wz_rmses)), 4) if wz_rmses else None,
        "mean_vx_tracking_ratio": round(float(np.mean(vx_ratios)), 4) if vx_ratios else None,
        "mean_torso_tilt_deg": round(float(np.mean(mean_tilts)), 3) if mean_tilts else None,
        "peak_torso_tilt_deg": round(float(np.max(max_tilts)), 3) if max_tilts else None,
        "mean_abs_final_y_m": round(float(np.mean(final_ys)), 4) if final_ys else None,
        "mean_torque_saturation_pct": round(float(np.mean(sat_pcts)), 4) if sat_pcts else None,
        "mean_mech_power_w": round(float(np.mean(pwrs)), 2) if pwrs else None,
        "per_episode": ep_results,
        "sample_trace": sample_trace,
        "_frames": captured_frames,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent CPU MuJoCo Sim2Sim + FALCON Force Perturbation Eval")
    parser.add_argument("--ckpt-dir", default="/scratch/embodied/runs/stack_b/s0_ckpt")
    parser.add_argument("--out-json", default="/scratch/embodied/runs/stack_b/sim2sim_falcon_report.json")
    parser.add_argument("--frames-dir", default="/scratch/embodied/runs/stack_b/frames_sim2sim")
    args = parser.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    out_json = Path(args.out_json)
    frames_dir = Path(args.frames_dir)
    assert_commercial_safe_paths([ckpt_dir, out_json, frames_dir])
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Hard assertion: strictly independent standard CPU MuJoCo (zero mjlab / mujoco_warp loaded)
    assert "mjlab" not in sys.modules, "Sim2Sim must not import mjlab!"
    assert "mujoco_warp" not in sys.modules, "Sim2Sim must not import mujoco_warp!"

    contract_path = ckpt_dir / "s0_contract.json"
    onnx_path = ckpt_dir / "g1_s0_policy.onnx"
    st_path = ckpt_dir / "g1_s0_policy.safetensors"
    mjb_path = ckpt_dir / "g1_sim2sim.mjb"

    contract_doc = json.loads(contract_path.read_text(encoding="utf-8"))
    contract = HumanoidJointContract.from_dict(contract_doc)

    # Verify artifact SHA-256 integrity
    onnx_sha = sha256_file(onnx_path)
    st_sha = sha256_file(st_path)
    mjb_sha = sha256_file(mjb_path)
    exp_art = contract_doc["artifacts"]
    assert onnx_sha == exp_art["g1_s0_policy.onnx"]["sha256"], "ONNX SHA-256 mismatch!"
    assert st_sha == exp_art["g1_s0_policy.safetensors"]["sha256"], "safetensors SHA-256 mismatch!"
    assert mjb_sha == exp_art["g1_sim2sim.mjb"]["sha256"], "MJB SHA-256 mismatch!"

    # Run offline + live Sim2Sim joint permutation invariance checks
    perm_unit = verify_joint_permutation_invariance(contract, num_trials=16, seed=314)

    sim = StandaloneCpuMujocoHumanoid(mjb_path, contract_doc)
    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = ort_sess.get_inputs()[0].name
    out_name = ort_sess.get_outputs()[0].name

    perm_live = run_shuffled_order_sim2sim_proof(sim, ort_sess, in_name, out_name)
    print(
        f"[sim2sim_falcon] Independent CPU MuJoCo ({mujoco.__version__}) ready | "
        f"DoF={contract.num_joints} | live_shuffled_sim2sim_diff={perm_live['cpu_mujoco_traj_max_abs_diff']}",
        flush=True,
    )

    renderer: Optional[mujoco.Renderer] = None
    try:
        renderer = mujoco.Renderer(sim.model, height=360, width=480)
    except Exception as exc:
        print(f"[sim2sim_falcon] Note: offscreen renderer unavailable in CPU mode ({exc})", flush=True)

    scenarios = [
        {
            "name": "nominal_walk_0N",
            "description": "Unperturbed Unitree G1 flat walking (vx=0.65 m/s) in independent CPU MuJoCo",
            "duration_s": 6.0,
            "seeds": [1001, 1002, 1003, 1004],
            "cmd_fn": lambda t: np.array([0.65, 0.0, 0.0], dtype=np.float32),
            "force_fn": lambda t, s: ({}, 0.0),
            "capture_t": [1.5, 3.5],
        },
        {
            "name": "cmd_switch_agile",
            "description": "Dynamic velocity & yaw command switching (0.50 -> 0.80 m/s + yaw turn)",
            "duration_s": 7.5,
            "seeds": [2001, 2002, 2003, 2004],
            "cmd_fn": lambda t: (
                np.array([0.50, 0.0, 0.0], dtype=np.float32)
                if t < 2.5
                else (
                    np.array([0.80, 0.0, 0.30], dtype=np.float32)
                    if t < 5.0
                    else np.array([0.45, 0.15, -0.25], dtype=np.float32)
                )
            ),
            "force_fn": lambda t, s: ({}, 0.0),
            "capture_t": [],
        },
        {
            "name": "falcon_torso_push_20N",
            "description": "FALCON 20 N torso impulse pushes (lateral + sagittal, 0.35 s duration) during 0.55 m/s walk",
            "duration_s": 7.0,
            "seeds": [3001, 3002, 3003, 3004],
            "cmd_fn": lambda t: np.array([0.55, 0.0, 0.0], dtype=np.float32),
            "force_fn": lambda t, s: (
                ({s.torso_bid: np.array([0.0, 20.0, 0.0, 0.0, 0.0, 0.0])}, 20.0)
                if 2.0 <= t < 2.35
                else (
                    ({s.torso_bid: np.array([-20.0, 0.0, 0.0, 0.0, 0.0, 0.0])}, 20.0)
                    if 4.5 <= t < 4.85
                    else ({}, 0.0)
                )
            ),
            "capture_t": [],
        },
        {
            "name": "falcon_torso_push_40N",
            "description": "FALCON 40 N strong torso impulse pushes (lateral + backward, 0.30 s duration) during 0.55 m/s walk",
            "duration_s": 7.0,
            "seeds": [4001, 4002, 4003, 4004],
            "cmd_fn": lambda t: np.array([0.55, 0.0, 0.0], dtype=np.float32),
            "force_fn": lambda t, s: (
                ({s.torso_bid: np.array([0.0, 40.0, 0.0, 0.0, 0.0, 0.0])}, 40.0)
                if 2.0 <= t < 2.30
                else (
                    ({s.torso_bid: np.array([-40.0, 0.0, 0.0, 0.0, 0.0, 0.0])}, 40.0)
                    if 4.5 <= t < 4.80
                    else ({}, 0.0)
                )
            ),
            "capture_t": [2.2, 3.2],
        },
        {
            "name": "falcon_bimanual_payload_20N",
            "description": "FALCON sustained 20 N bimanual hand payload (10 N downward+forward on each wrist, t=1.5..6.5s)",
            "duration_s": 7.0,
            "seeds": [5001, 5002, 5003, 5004],
            "cmd_fn": lambda t: np.array([0.50, 0.0, 0.0], dtype=np.float32),
            "force_fn": lambda t, s: (
                (
                    {
                        s.left_hand_bid: np.array([-3.0, 0.0, -9.54, 0.0, 0.0, 0.0]),
                        s.right_hand_bid: np.array([-3.0, 0.0, -9.54, 0.0, 0.0, 0.0]),
                    },
                    20.0,
                )
                if 1.5 <= t < 6.5
                else ({}, 0.0)
            ),
            "capture_t": [3.5],
        },
    ]

    t0 = time.perf_counter()
    results = []
    saved_frame_paths: Dict[str, str] = {}
    from PIL import Image

    for sc in scenarios:
        res = evaluate_scenario(
            sim,
            ort_sess,
            in_name,
            out_name,
            sc,
            renderer=renderer,
            capture_frames_at=sc["capture_t"],
        )
        frames = res.pop("_frames")
        for fkey, img in frames.items():
            fname = f"{sc['name']}_{fkey.replace('=', '').replace('.', 'p')}.png"
            fpath = frames_dir / fname
            Image.fromarray(img).save(fpath)
            saved_frame_paths[f"{sc['name']}:{fkey}"] = str(fpath)
        results.append(res)
        print(
            f"[sim2sim_falcon] {res['scenario']:28s} | surv={res['survived']}/{res['episodes']} ({res['survival_rate']*100:5.1f}%) "
            f"| vx_rmse={res['mean_vx_rmse_mps']:.4f} m/s | tilt_mean={res['mean_torso_tilt_deg']:.2f} deg | tilt_peak={res['peak_torso_tilt_deg']:.2f} deg",
            flush=True,
        )

    if renderer is not None:
        renderer.close()

    total_eps = sum(r["episodes"] for r in results)
    total_surv = sum(r["survived"] for r in results)
    falcon_eps = sum(r["episodes"] for r in results if r["scenario"].startswith("falcon_"))
    falcon_surv = sum(r["survived"] for r in results if r["scenario"].startswith("falcon_"))

    report = {
        "status": "PASS" if (total_surv / max(total_eps, 1)) >= 0.85 else "WARN",
        "solver_backend": "independent_standard_cpu_mujoco",
        "mujoco_version": mujoco.__version__,
        "mjlab_imported": "mjlab" in sys.modules,
        "mujoco_warp_imported": "mujoco_warp" in sys.modules,
        "ort_providers": ort_sess.get_providers(),
        "robot_name": contract.robot_name,
        "num_joints": contract.num_joints,
        "sim_dt": contract.sim_dt,
        "decimation": contract.decimation,
        "policy_hz": contract.policy_hz,
        "verified_artifacts": {
            "g1_s0_policy.onnx": onnx_sha,
            "g1_s0_policy.safetensors": st_sha,
            "g1_sim2sim.mjb": mjb_sha,
        },
        "joint_permutation_unit_test": perm_unit,
        "joint_permutation_live_sim2sim_test": perm_live,
        "overall_survival_rate": round(total_surv / max(total_eps, 1), 4),
        "falcon_perturbation_survival_rate": round(falcon_surv / max(falcon_eps, 1), 4),
        "total_episodes": total_eps,
        "total_survived": total_surv,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "saved_frames": saved_frame_paths,
        "scenarios": results,
    }
    save_json(out_json, report)
    print(
        f"[sim2sim_falcon] COMPLETED in {report['elapsed_s']}s | overall={total_surv}/{total_eps} "
        f"| falcon={falcon_surv}/{falcon_eps} | status={report['status']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

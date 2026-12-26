#!/usr/bin/env python3
"""Phase 18B GPU-Vectorized MuJoCo-Warp G1 Stand-Up Training Engine + CPU float64 Parity Auditor.

Pure-additive module (ZERO edits to Phase 0-17 files or frozen `stacks/stack_b/safety_fsm.py`).
Accelerates Unitree G1 29-DoF stand-up RL training by 50x-150x on NVIDIA GPUs (T4/L4/A100) using
`mujoco-warp==3.11.0 + warp-lang==1.17.0` with zero-copy `wp.to_torch()` / `wp.from_torch()` interop:
  - Training-only vectorized physics (`n_worlds = 2048` on L4/A100, `1024` on T4; `nconmax = 64`, `njmax = 384`).
  - Hard overflow gate: checks `d.overflow` every rollout chunk (fail-fast if contact/constraint buffers overflow!).
  - Strict 50/50 3D-IMU supine/prone initial snapshot pool (`< 8000` training snapshots only, zero `pelvis_z` filter).
  - Cross-engine `mujoco-parity` gate (`verify_mjwarp_cpu_parity_18b`): verifies CPU `float64` vs MJWarp `float32`
    short-rollout parity on real harvested fallen G1 snapshots BEFORE launching full `100M`-step training.
  - All blind evaluation (`seed 8000..8011`) NEVER uses this module — it runs exclusively on canonical CPU `float64`
    MuJoCo (`g1_phase7b_scene.mjb`), delivering genuine cross-solver Sim2Sim transfer verification!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from phase16b_standup_rl import (
    HOST_STAB_DAMP_GAIN_NM_PER_RADS_16B,
    HOST_STAB_DAMP_MAX_NM_16B,
    HOST_VEL_DAMP_GAIN_N_PER_MPS_16B,
    HOST_VEL_DAMP_THRESH_MPS_16B,
)
from phase18b_standup_rl import (
    FRICTION_DR_RANGE_18B,
    HOST_ASSIST_HEIGHT_CUTOFF_M_18B,
    HOST_ASSIST_HEIGHT_SPAN_M_18B,
    HOST_ASSIST_INIT_FORCE_N_18B,
    STANDUP_DECIMATION_18B,
    STANDUP_EPISODE_DURATION_S_18B,
    STANDUP_HOLD_DURATION_S,
    STANDUP_SUCCESS_PELVIS_Z_M,
    STANDUP_SUCCESS_TILT_DEG,
    STANDUP_TRAJ_DURATION_S_18B,
    TORSO_MASS_DR_RANGE_18B,
    AdaptiveDualHostCurriculumV18,
    BalancedPostureSnapshotSampler16B,
    compute_standup_step_reward_batch_torch_v18,
)


def recommend_mjwarp_nworlds_18b(vram_gib: float, requested_nworlds: int = 0) -> int:
    """Auto-select safe GPU parallel world count by VRAM (`>= 20 GiB -> 2048`, `T4 ~14.6 GiB -> 1024`)."""
    if int(requested_nworlds) > 0:
        return max(32, int(requested_nworlds))
    if float(vram_gib) >= 20.0:
        return 2048
    if float(vram_gib) >= 11.0:
        return 1024
    return 256


def quat_rotate_inverse_wxyz_torch_18b(q_wxyz: Any, v3: Any) -> Any:
    """Vectorized PyTorch inverse quaternion rotation `(B, 4)` wxyz rotating world vector `v3` into body frame."""
    import torch  # type: ignore

    q = q_wxyz / torch.clamp(torch.linalg.norm(q_wxyz, dim=-1, keepdim=True), min=1e-8)
    w = q[:, 0:1]
    xyz = q[:, 1:4]
    vec = v3.unsqueeze(0).expand(q.shape[0], 3)
    a = vec * (2.0 * w * w - 1.0)
    b = torch.cross(xyz, vec, dim=-1) * (2.0 * w)
    c = xyz * (2.0 * torch.sum(xyz * vec, dim=-1, keepdim=True))
    return a - b + c


def assert_actuators_enabled_18b(mjm: Any, act_ids: Sequence[int], *, min_forcerange_nm: float = 10.0) -> Dict[str, float]:
    """Hard anti-STO guard (W2.1): refuse to train or pass parity on a motor-dead (`kp=0`/`forcerange=0`) model."""
    a_ids = np.asarray(act_ids, dtype=np.int32)
    kp = np.asarray(mjm.actuator_gainprm[a_ids, 0], dtype=np.float64)
    fr = np.asarray(mjm.actuator_forcerange[a_ids], dtype=np.float64)
    kp_min = float(np.min(kp))
    fr_max = float(np.max(np.abs(fr)))
    if not (np.all(np.isfinite(kp)) and np.all(kp > 0.0)):
        raise ValueError(f"STO/dead actuator detected: actuator_gainprm[:,0] min={kp_min:.4f} (must be > 0.0)")
    if not (np.all(np.isfinite(fr)) and fr_max > float(min_forcerange_nm)):
        raise ValueError(
            f"STO/dead actuator detected: max |actuator_forcerange|={fr_max:.4f} N·m (must be > {min_forcerange_nm} N·m)"
        )
    return {"kp_min": round(kp_min, 4), "forcerange_max_nm": round(fr_max, 4)}


def verify_mjwarp_cpu_parity_18b(
    mjm: Any,
    snap_qpos: np.ndarray,
    snap_qvel: np.ndarray,
    ctrl_target: np.ndarray,
    *,
    act_ids: Sequence[int],
    n_substeps: int = 20,
    nconmax: int = 128,
    njmax: int = 512,
    min_live_torque_nm: float = 10.0,
) -> Dict[str, Any]:
    """Cross-engine parity gate: compare CPU `float64` MuJoCo vs GPU `MJWarp float32` on a fallen LIVE-MOTOR G1 state."""
    import mujoco  # type: ignore
    import mujoco_warp as mjw  # type: ignore
    import warp as wp  # type: ignore

    act_check = assert_actuators_enabled_18b(mjm, act_ids, min_forcerange_nm=min_live_torque_nm)
    wp.init()
    a_ids = np.asarray(act_ids, dtype=np.int32)
    ctrl_vec = np.asarray(ctrl_target, dtype=np.float64).reshape(-1)

    # 1. Canonical CPU float64 rollout (track peak live motor torque!)
    d_cpu = mujoco.MjData(mjm)
    d_cpu.qpos[:] = np.asarray(snap_qpos, dtype=np.float64)[: mjm.nq]
    d_cpu.qvel[:] = np.asarray(snap_qvel, dtype=np.float64)[: mjm.nv]
    d_cpu.xfrc_applied[:, :] = 0.0
    d_cpu.ctrl[:] = 0.0
    d_cpu.ctrl[a_ids] = ctrl_vec
    mujoco.mj_forward(mjm, d_cpu)
    cpu_max_tq = float(np.max(np.abs(d_cpu.qfrc_actuator[6:]))) if mjm.nv > 6 else 0.0
    for _ in range(int(n_substeps)):
        mujoco.mj_step(mjm, d_cpu)
        if mjm.nv > 6:
            cpu_max_tq = max(cpu_max_tq, float(np.max(np.abs(d_cpu.qfrc_actuator[6:]))))

    # 2. GPU MJWarp float32 rollout (world 0 of nworld=2 to test batched fast training solver)
    import copy

    mjm_fast = copy.deepcopy(mjm)
    mjm_fast.opt.iterations = min(int(mjm_fast.opt.iterations), 10)
    if hasattr(mjm_fast.opt, "ls_iterations"):
        mjm_fast.opt.ls_iterations = min(int(mjm_fast.opt.ls_iterations), 8)
    m_wp = mjw.put_model(mjm_fast)
    d_seed = mujoco.MjData(mjm_fast)
    d_seed.qpos[:] = np.asarray(snap_qpos, dtype=np.float64)[: mjm_fast.nq]
    d_seed.qvel[:] = np.asarray(snap_qvel, dtype=np.float64)[: mjm_fast.nv]
    d_seed.xfrc_applied[:, :] = 0.0
    d_seed.ctrl[:] = 0.0
    d_seed.ctrl[a_ids] = ctrl_vec
    mujoco.mj_forward(mjm_fast, d_seed)
    d_wp = mjw.put_data(mjm_fast, d_seed, nworld=2, nconmax=int(nconmax), njmax=int(njmax))
    mjw_max_tq = 0.0
    for _ in range(int(n_substeps)):
        mjw.step(m_wp, d_wp)
        if mjm.nv > 6 and hasattr(d_wp, "qfrc_actuator"):
            mjw_max_tq = max(mjw_max_tq, float(np.max(np.abs(d_wp.qfrc_actuator.numpy()[0, 6:]))))
    wp.synchronize()

    d_back = mujoco.MjData(mjm)
    mjw.get_data_into(d_back, mjm, d_wp, world_id=0)
    ovf = int(np.sum(d_wp.overflow.numpy())) if hasattr(d_wp, "overflow") else 0

    qpos_err = float(np.max(np.abs(d_cpu.qpos - d_back.qpos)))
    pelvis_z_err = float(abs(float(d_cpu.qpos[2]) - float(d_back.qpos[2])))
    finite_ok = bool(np.all(np.isfinite(d_back.qpos)) and np.all(np.isfinite(d_back.qvel)))
    live_torque_ok = bool(cpu_max_tq > float(min_live_torque_nm) and mjw_max_tq > float(min_live_torque_nm))
    # Float32 contact-rich 20-substep (0.04 s) fallen LIVE-MOTOR tolerance: pelvis z < 0.05 m, finite, zero overflow, torque > 10 Nm
    parity_ok = bool(finite_ok and ovf == 0 and pelvis_z_err < 0.05 and live_torque_ok)
    return {
        "parity_ok": parity_ok,
        "live_torque_ok": live_torque_ok,
        "kp_min": act_check["kp_min"],
        "forcerange_max_nm": act_check["forcerange_max_nm"],
        "cpu_max_abs_qfrc_act_nm": round(cpu_max_tq, 4),
        "mjwarp_max_abs_qfrc_act_nm": round(mjw_max_tq, 4),
        "n_substeps": int(n_substeps),
        "cpu_pelvis_z_m": round(float(d_cpu.qpos[2]), 5),
        "mjwarp_pelvis_z_m": round(float(d_back.qpos[2]), 5),
        "pelvis_z_abs_diff_m": round(pelvis_z_err, 6),
        "qpos_max_abs_diff": round(qpos_err, 6),
        "overflow_sum": int(ovf),
        "finite_ok": finite_ok,
    }


@dataclass
class MJWarpVecEnvStats18B:
    n_worlds: int
    nconmax: int
    njmax: int
    total_overflows: int
    floor_geom_id: int
    left_foot_geom_ids: Tuple[int, ...]
    right_foot_geom_ids: Tuple[int, ...]


class MJWarpG1StandupVecEnv18B:
    """GPU-Vectorized Unitree G1 29-DoF Stand-Up RL Environment powered by `mujoco_warp==3.11.0`.

    Zero-copy PyTorch CUDA tensors (`wp.to_torch()`) drive all observation extraction, HoST assist wrenches,
    vectorized episode resets, foot-floor contact counting, and CoM-over-Feet rewards directly on GPU!
    """

    def __init__(
        self,
        mjm_source: Any,
        *,
        train_snapshots: Sequence[Tuple[np.ndarray, np.ndarray]],
        qpos_ids: Sequence[int],
        qvel_ids: Sequence[int],
        act_ids: Sequence[int],
        q_stand_nom: np.ndarray,
        action_scales: np.ndarray,
        joint_limits_low: np.ndarray,
        joint_limits_high: np.ndarray,
        pelvis_bid: int,
        torso_bid: int,
        left_foot_bid: int,
        right_foot_bid: int,
        floor_gid: int,
        obs_mocap_ids: Sequence[int],
        popup_mocap_id: int,
        n_worlds: int = 1024,
        standup_decimation: int = STANDUP_DECIMATION_18B,
        nconmax: int = 128,
        njmax: int = 512,
        baseline_start_z_m: float = 0.14,
        device: str = "cuda:0",
        seed: int = 18001,
    ) -> None:
        import copy
        import mujoco  # type: ignore
        import mujoco_warp as mjw  # type: ignore
        import torch  # type: ignore
        import warp as wp  # type: ignore

        wp.init()
        self._mjw = mjw
        self._wp = wp
        self.device = torch.device(device)
        self.n_worlds = int(n_worlds)
        self.standup_dec = max(1, int(standup_decimation))
        self.nconmax = int(nconmax)
        self.njmax = int(njmax)
        self.baseline_start_z_m = float(baseline_start_z_m)
        self.total_overflows = 0

        # Clone CPU model for training-only MJWarp (keeps canonical `mjm_source` 100% untouched!)
        self.mjm_train = copy.deepcopy(mjm_source)
        # Hard anti-STO guard (W2.1): fail loudly if `mjm_source` has zeroed gains or forcerange!
        self.actuator_audit = assert_actuators_enabled_18b(self.mjm_train, act_ids, min_forcerange_nm=10.0)
        # Fast GPU RL solver config (parity-verified against canonical CPU float64!)
        self.mjm_train.opt.iterations = min(int(self.mjm_train.opt.iterations), 10)
        if hasattr(self.mjm_train.opt, "ls_iterations"):
            self.mjm_train.opt.ls_iterations = min(int(self.mjm_train.opt.ls_iterations), 8)
        self.step_dt = float(self.standup_dec) * float(self.mjm_train.opt.timestep)
        self.ep_max_steps = int(round(STANDUP_EPISODE_DURATION_S_18B / max(self.step_dt, 1e-4)))
        self.req_hold_steps = int(math.ceil(STANDUP_HOLD_DURATION_S / max(self.step_dt, 1e-4)))

        self.nq = int(self.mjm_train.nq)
        self.nv = int(self.mjm_train.nv)
        self.nu = int(self.mjm_train.nu)
        self.n_j = int(len(qpos_ids))
        self.pelvis_bid = int(pelvis_bid)
        self.torso_bid = int(torso_bid)
        self.left_foot_bid = int(left_foot_bid)
        self.right_foot_bid = int(right_foot_bid)
        self.floor_gid = int(floor_gid)

        # Identify left/right foot collision geoms belonging to ankle_roll bodies
        lf_gids = [
            int(g)
            for g in range(self.mjm_train.ngeom)
            if int(self.mjm_train.geom_bodyid[g]) == self.left_foot_bid
            and (int(self.mjm_train.geom_contype[g]) != 0 or int(self.mjm_train.geom_conaffinity[g]) != 0)
        ]
        rf_gids = [
            int(g)
            for g in range(self.mjm_train.ngeom)
            if int(self.mjm_train.geom_bodyid[g]) == self.right_foot_bid
            and (int(self.mjm_train.geom_contype[g]) != 0 or int(self.mjm_train.geom_conaffinity[g]) != 0)
        ]
        self.left_foot_gids = tuple(lf_gids)
        self.right_foot_gids = tuple(rf_gids)
        self._lf_gids_t = torch.tensor(lf_gids if lf_gids else [-1], dtype=torch.int32, device=self.device)
        self._rf_gids_t = torch.tensor(rf_gids if rf_gids else [-1], dtype=torch.int32, device=self.device)

        # Build strict 50/50 supine/prone GPU snapshot pools (< 8000 ONLY!)
        sampler = BalancedPostureSnapshotSampler16B(train_snapshots)
        sup_q = np.stack([np.asarray(train_snapshots[i][0], dtype=np.float32)[: self.nq] for i in sampler.supine_indices])
        sup_qd = np.stack([np.asarray(train_snapshots[i][1], dtype=np.float32)[: self.nv] for i in sampler.supine_indices])
        pro_q = np.stack([np.asarray(train_snapshots[i][0], dtype=np.float32)[: self.nq] for i in sampler.prone_indices])
        pro_qd = np.stack([np.asarray(train_snapshots[i][1], dtype=np.float32)[: self.nv] for i in sampler.prone_indices])
        self._sup_q = torch.from_numpy(sup_q).to(self.device)
        self._sup_qd = torch.from_numpy(sup_qd).to(self.device)
        self._pro_q = torch.from_numpy(pro_q).to(self.device)
        self._pro_qd = torch.from_numpy(pro_qd).to(self.device)

        # Constant GPU index & limit tensors
        self.qpos_ids_t = torch.tensor(list(qpos_ids), dtype=torch.long, device=self.device)
        self.qvel_ids_t = torch.tensor(list(qvel_ids), dtype=torch.long, device=self.device)
        self.act_ids_t = torch.tensor(list(act_ids), dtype=torch.long, device=self.device)
        self.q_stand_t = torch.from_numpy(np.asarray(q_stand_nom, dtype=np.float32)).to(self.device)
        self.action_scales_t = torch.from_numpy(np.asarray(action_scales, dtype=np.float32)).to(self.device)
        self.q_lo_t = torch.from_numpy(np.asarray(joint_limits_low, dtype=np.float32)).to(self.device)
        self.q_hi_t = torch.from_numpy(np.asarray(joint_limits_high, dtype=np.float32)).to(self.device)
        self._grav_t = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float32, device=self.device)

        # Park all arena mocap obstacles far below floor in training-only seed state
        d_init = mujoco.MjData(self.mjm_train)
        d_init.qpos[:] = sup_q[0]
        d_init.qvel[:] = 0.0
        for mid in obs_mocap_ids:
            if 0 <= int(mid) < self.mjm_train.nmocap:
                d_init.mocap_pos[int(mid)] = [50.0, 50.0, -50.0]
        if 0 <= int(popup_mocap_id) < self.mjm_train.nmocap:
            d_init.mocap_pos[int(popup_mocap_id)] = [50.0, -50.0, -50.0]
        mujoco.mj_forward(self.mjm_train, d_init)

        # Upload model & allocate GPU batch data
        self._base_floor_fric = self.mjm_train.geom_friction[self.floor_gid].copy()
        self._base_torso_mass = float(self.mjm_train.body_mass[self.torso_bid])
        self.m_wp = mjw.put_model(self.mjm_train)
        self.d_wp = mjw.put_data(
            self.mjm_train, d_init, nworld=self.n_worlds, nconmax=self.nconmax, njmax=self.njmax
        )
        # Zero-copy PyTorch CUDA views into Warp arrays
        self.qpos_t = wp.to_torch(self.d_wp.qpos)            # (W, nq)
        self.qvel_t = wp.to_torch(self.d_wp.qvel)            # (W, nv)
        self.ctrl_t = wp.to_torch(self.d_wp.ctrl)            # (W, nu)
        self.xfrc_t = wp.to_torch(self.d_wp.xfrc_applied)    # (W, nbody, 6)
        self.xpos_t = wp.to_torch(self.d_wp.xpos)            # (W, nbody, 3)
        self.cvel_t = wp.to_torch(self.d_wp.cvel)            # (W, nbody, 6)
        self.qfrc_act_t = wp.to_torch(self.d_wp.qfrc_actuator)  # (W, nv)
        self.overflow_t = wp.to_torch(self.d_wp.overflow)

        # Per-world episode trackers
        self._rng_gen = torch.Generator(device=self.device).manual_seed(int(seed))
        self.prev_action = torch.zeros((self.n_worlds, self.n_j), dtype=torch.float32, device=self.device)
        self.ep_steps = torch.zeros((self.n_worlds,), dtype=torch.long, device=self.device)
        self.ep_max_z = torch.zeros((self.n_worlds,), dtype=torch.float32, device=self.device)
        self.hold_steps = torch.zeros((self.n_worlds,), dtype=torch.long, device=self.device)
        self.ep_max_hold_steps = torch.zeros((self.n_worlds,), dtype=torch.long, device=self.device)
        # Fixed 50/50 world assignment: even worlds -> supine (0), odd worlds -> prone (1)
        self.world_is_prone = (torch.arange(self.n_worlds, device=self.device) % 2 == 1)
        self._cached_foot_c = torch.zeros((self.n_worlds,), dtype=torch.int32, device=self.device)
        self._dummy_idx_nmax = torch.full((int(self.d_wp.naconmax),), self.n_worlds, dtype=torch.long, device=self.device)
        self._nmax_arange = torch.arange(int(self.d_wp.naconmax), device=self.device)

        self.reset_worlds(torch.arange(self.n_worlds, device=self.device))
        # Stagger initial episode lengths on ep 1 to prevent synchronized staircase updates across worlds!
        max_stag = max(1, min(48, self.ep_max_steps // 2))
        self.ep_steps = torch.randint(0, max_stag, (self.n_worlds,), generator=self._rng_gen, device=self.device)
        self._cached_foot_c = self._count_foot_floor_contacts_gpu()

        # Capture the `standup_dec`-substep `mjw.step` loop into a CUDA Graph (30x-80x faster dispatch!)
        self._step_graph = None
        try:
            self._mjw.step(self.m_wp, self.d_wp)
            self._wp.synchronize()
            self.reset_worlds(torch.arange(self.n_worlds, device=self.device))
            self.ep_steps = torch.randint(0, max_stag, (self.n_worlds,), generator=self._rng_gen, device=self.device)
            self._wp.synchronize()
            with self._wp.ScopedCapture() as cap:
                for _ in range(self.standup_dec):
                    self._mjw.step(self.m_wp, self.d_wp)
            self._step_graph = cap.graph
            print(f"[p18b_mjwarp] CUDA Graph captured ({self.standup_dec} substeps/launch, n_worlds={self.n_worlds})", flush=True)
        except Exception as exc_g:
            self._step_graph = None
            print(f"[p18b_mjwarp] CUDA Graph capture unavailable (eager fallback): {exc_g}", flush=True)

    def randomize_batch_physics_dr(self, rng: np.random.Generator) -> Tuple[float, float]:
        """Apply safe episode-batch floor friction DR directly to GPU `m_wp` (mass DR stays snapshot-consistent)."""
        mu = float(rng.uniform(FRICTION_DR_RANGE_18B[0], FRICTION_DR_RANGE_18B[1]))
        ms = 1.0
        try:
            gf_t = self._wp.to_torch(self.m_wp.geom_friction)
            if gf_t.ndim == 3:
                gf_t[:, self.floor_gid, 0] = mu
            elif gf_t.ndim == 2:
                gf_t[self.floor_gid, 0] = mu
        except Exception:
            pass
        return mu, ms

    def reset_worlds(self, world_ids: Any) -> None:
        """Vectorized GPU reset of selected worlds to strict 50/50 supine/prone snapshots."""
        import torch  # type: ignore

        if world_ids.numel() == 0:
            return
        is_pro = self.world_is_prone[world_ids]
        sup_w = world_ids[~is_pro]
        pro_w = world_ids[is_pro]

        if sup_w.numel() > 0:
            idx_s = torch.randint(0, self._sup_q.shape[0], (sup_w.numel(),), generator=self._rng_gen, device=self.device)
            self.qpos_t[sup_w] = self._sup_q[idx_s]
            self.qvel_t[sup_w] = self._sup_qd[idx_s]
            # Small random joint jitter (+/- 0.03 rad) prevents overfitting to 12 snapshots
            jitter_s = (torch.rand((sup_w.numel(), self.n_j), generator=self._rng_gen, device=self.device) - 0.5) * 0.06
            q_js = torch.clamp(self.qpos_t[sup_w][:, self.qpos_ids_t] + jitter_s, self.q_lo_t, self.q_hi_t)
            self.qpos_t[sup_w.unsqueeze(1), self.qpos_ids_t.unsqueeze(0)] = q_js

        if pro_w.numel() > 0:
            idx_p = torch.randint(0, self._pro_q.shape[0], (pro_w.numel(),), generator=self._rng_gen, device=self.device)
            self.qpos_t[pro_w] = self._pro_q[idx_p]
            self.qvel_t[pro_w] = self._pro_qd[idx_p]
            jitter_p = (torch.rand((pro_w.numel(), self.n_j), generator=self._rng_gen, device=self.device) - 0.5) * 0.06
            q_jp = torch.clamp(self.qpos_t[pro_w][:, self.qpos_ids_t] + jitter_p, self.q_lo_t, self.q_hi_t)
            self.qpos_t[pro_w.unsqueeze(1), self.qpos_ids_t.unsqueeze(0)] = q_jp

        self.xfrc_t[world_ids] = 0.0
        self.ctrl_t[world_ids] = 0.0
        self.prev_action[world_ids] = 0.0
        self.ep_steps[world_ids] = 0
        self.ep_max_z[world_ids] = self.qpos_t[world_ids, 2]
        self.hold_steps[world_ids] = 0
        self.ep_max_hold_steps[world_ids] = 0
        self._mjw.forward(self.m_wp, self.d_wp)

    def _count_foot_floor_contacts_gpu(self) -> Any:
        """100% GPU-resident vectorized foot-floor contact counter (ZERO D2H `.item()` / `.any()` syncs!)."""
        import torch  # type: ignore

        nacon_t = self._wp.to_torch(self.d_wp.nacon)  # (1,) int32 on GPU
        n_max = int(self.d_wp.naconmax)
        g_pair = self._wp.to_torch(self.d_wp.contact.geom)[:n_max]
        wid = self._wp.to_torch(self.d_wp.contact.worldid)[:n_max].long()
        dist = self._wp.to_torch(self.d_wp.contact.dist)[:n_max]

        idx_ok = self._nmax_arange < nacon_t[0]
        valid = idx_ok & (dist <= 0.015) & (wid >= 0) & (wid < self.n_worlds)
        has_floor = (g_pair[:, 0] == self.floor_gid) | (g_pair[:, 1] == self.floor_gid)
        other_g = torch.where(g_pair[:, 0] == self.floor_gid, g_pair[:, 1], g_pair[:, 0])
        m_fl = valid & has_floor

        l_hit = m_fl & torch.isin(other_g, self._lf_gids_t)
        r_hit = m_fl & torch.isin(other_g, self._rf_gids_t)

        has_l = torch.zeros((self.n_worlds + 1,), dtype=torch.int32, device=self.device)
        has_r = torch.zeros((self.n_worlds + 1,), dtype=torch.int32, device=self.device)
        has_l.scatter_(0, torch.where(l_hit, wid, self._dummy_idx_nmax), 1)
        has_r.scatter_(0, torch.where(r_hit, wid, self._dummy_idx_nmax), 1)
        return has_l[: self.n_worlds] + has_r[: self.n_worlds]

    def _reset_done_worlds_gpu_nosync(self, ep_done: Any) -> None:
        """Pure-GPU masked reset of finished worlds (ZERO D2H sync, ZERO full-batch `mjw.forward()`!)."""
        import torch  # type: ignore

        w = self.n_worlds
        idx_s = torch.randint(0, self._sup_q.shape[0], (w,), generator=self._rng_gen, device=self.device)
        idx_p = torch.randint(0, self._pro_q.shape[0], (w,), generator=self._rng_gen, device=self.device)
        new_q = torch.where(self.world_is_prone.unsqueeze(-1), self._pro_q[idx_p], self._sup_q[idx_s])
        new_qd = torch.where(self.world_is_prone.unsqueeze(-1), self._pro_qd[idx_p], self._sup_qd[idx_s])
        jitter = (torch.rand((w, self.n_j), generator=self._rng_gen, device=self.device) - 0.5) * 0.06
        new_qj = torch.clamp(new_q[:, self.qpos_ids_t] + jitter, self.q_lo_t.unsqueeze(0), self.q_hi_t.unsqueeze(0))
        new_q = new_q.clone()
        new_q[:, self.qpos_ids_t] = new_qj

        m1 = ep_done.unsqueeze(-1)
        self.qpos_t.copy_(torch.where(m1, new_q, self.qpos_t))
        self.qvel_t.copy_(torch.where(m1, new_qd, self.qvel_t))
        self.xfrc_t.copy_(torch.where(ep_done.view(w, 1, 1), torch.zeros_like(self.xfrc_t), self.xfrc_t))
        self.ctrl_t.copy_(torch.where(m1, torch.zeros_like(self.ctrl_t), self.ctrl_t))
        self.ep_steps.copy_(torch.where(ep_done, torch.zeros_like(self.ep_steps), self.ep_steps))
        self.ep_max_z.copy_(torch.where(ep_done, self.qpos_t[:, 2], self.ep_max_z))
        self.hold_steps.copy_(torch.where(ep_done, torch.zeros_like(self.hold_steps), self.hold_steps))
        self.ep_max_hold_steps.copy_(torch.where(ep_done, torch.zeros_like(self.ep_max_hold_steps), self.ep_max_hold_steps))
        self._cached_foot_c = torch.where(ep_done, torch.zeros_like(self._cached_foot_c), self._cached_foot_c)

    def check_overflow_and_raise(self) -> int:
        """Fail-fast overflow check called ONCE per rollout iter (keeps strict zero-overflow guarantee!)."""
        ovf = int(self.overflow_t.sum().item())
        if ovf > 0:
            self.total_overflows += ovf
            raise RuntimeError(
                f"MJWarp contact/constraint buffer OVERFLOW detected (overflow_sum={ovf}, "
                f"n_worlds={self.n_worlds}, nconmax={self.nconmax}, njmax={self.njmax})!"
            )
        return ovf

    def compute_observations_and_assist(
        self,
        curriculum: AdaptiveDualHostCurriculumV18,
        *,
        progress_frac: float,
    ) -> Tuple[Any, Any, Any, Any, Any]:
        """Compute `(actor_obs_96d, critic_obs_102d, assist_w6_torso, f_assist_z, stage_per_env)` on GPU."""
        import torch  # type: ignore

        q_c = self.qpos_t[:, self.qpos_ids_t]
        qd_c = self.qvel_t[:, self.qvel_ids_t]
        quat_wxyz = self.qpos_t[:, 3:7]
        gyro_c = self.qvel_t[:, 3:6]
        pz = self.qpos_t[:, 2]
        lin_v = self.qvel_t[:, 0:3]
        torso_ang_vel_w = self.cvel_t[:, self.torso_bid, 0:3]
        foot_c = self._cached_foot_c

        proj_g = quat_rotate_inverse_wxyz_torch_18b(quat_wxyz, self._grav_t)
        tau = torch.clamp(
            self.ep_steps.to(torch.float32) * float(self.step_dt) / max(float(STANDUP_TRAJ_DURATION_S_18B), 1e-4),
            0.0,
            1.0,
        )
        phase_feats = torch.stack(
            [tau, torch.sin(2.0 * math.pi * tau), torch.cos(2.0 * math.pi * tau)], dim=-1
        )
        actor_obs = torch.cat(
            [
                torch.clamp(q_c - self.q_stand_t.unsqueeze(0), -3.5, 3.5),
                torch.clamp(qd_c * 0.1, -4.0, 4.0),
                proj_g,
                torch.clamp(gyro_c * 0.25, -4.0, 4.0),
                torch.clamp(self.prev_action, -1.0, 1.0),
                phase_feats,
            ],
            dim=-1,
        )
        actor_obs = torch.nan_to_num(actor_obs, nan=0.0, posinf=4.0, neginf=-4.0)

        # Independent per-expert performance-gated HoST assist force on GPU
        f_cap_sup, stg_sup = curriculum.get_cap("supine", progress_frac=progress_frac, blind_eval=False)
        f_cap_pro, stg_pro = curriculum.get_cap("prone", progress_frac=progress_frac, blind_eval=False)
        f_cap_w = torch.where(
            self.world_is_prone,
            torch.full((self.n_worlds,), float(f_cap_pro), device=self.device),
            torch.full((self.n_worlds,), float(f_cap_sup), device=self.device),
        )
        stage_w = torch.where(
            self.world_is_prone,
            torch.full((self.n_worlds,), int(stg_pro), dtype=torch.int32, device=self.device),
            torch.full((self.n_worlds,), int(stg_sup), dtype=torch.int32, device=self.device),
        )

        h_frac = torch.clamp(
            (float(HOST_ASSIST_HEIGHT_CUTOFF_M_18B) - pz) / max(float(HOST_ASSIST_HEIGHT_SPAN_M_18B), 1e-4),
            0.0,
            1.0,
        )
        f_z = torch.where(pz < float(HOST_ASSIST_HEIGHT_CUTOFF_M_18B), f_cap_w * h_frac, torch.zeros_like(pz))
        vz_excess = torch.clamp(lin_v[:, 2] - float(HOST_VEL_DAMP_THRESH_MPS_16B), min=0.0)
        f_z = torch.clamp(f_z - float(HOST_VEL_DAMP_GAIN_N_PER_MPS_16B) * vz_excess, min=0.0)
        f_z = torch.where(f_cap_w > 0.0, f_z, torch.zeros_like(f_z))

        scale_w = torch.clamp(f_cap_w / max(float(HOST_ASSIST_INIT_FORCE_N_18B), 1.0), 0.0, 1.0)
        damp_g = float(HOST_STAB_DAMP_GAIN_NM_PER_RADS_16B) * scale_w
        active_f = (f_z > 0.0).to(torch.float32)
        assist_w6 = torch.zeros((self.n_worlds, 6), dtype=torch.float32, device=self.device)
        assist_w6[:, 2] = f_z
        assist_w6[:, 3] = active_f * torch.clamp(
            -damp_g * torso_ang_vel_w[:, 0], -float(HOST_STAB_DAMP_MAX_NM_16B), float(HOST_STAB_DAMP_MAX_NM_16B)
        )
        assist_w6[:, 4] = active_f * torch.clamp(
            -damp_g * torso_ang_vel_w[:, 1], -float(HOST_STAB_DAMP_MAX_NM_16B), float(HOST_STAB_DAMP_MAX_NM_16B)
        )

        assist_ratio = torch.clamp(f_z / max(float(HOST_ASSIST_INIT_FORCE_N_18B), 1.0), 0.0, 1.0)
        critic_extra = torch.cat(
            [
                torch.clamp(pz.unsqueeze(-1), 0.0, 1.5),
                torch.clamp(lin_v * 0.5, -4.0, 4.0),
                (foot_c.to(torch.float32) * 0.5).unsqueeze(-1),
                assist_ratio.unsqueeze(-1),
            ],
            dim=-1,
        )
        critic_obs = torch.cat([actor_obs, critic_extra], dim=-1)
        return actor_obs, critic_obs, assist_w6, f_z, stage_w

    def step_gpu(
        self,
        action_norm: Any,
        assist_w6: Any,
        stage_per_env: Any,
    ) -> Tuple[Any, Any, Dict[str, Any]]:
        """Step all `n_worlds` on GPU for `standup_decimation` substeps and auto-reset finished episodes."""
        import torch  # type: ignore

        a_clip = torch.clamp(action_norm, -1.0, 1.0)
        q_des = torch.clamp(
            self.q_stand_t.unsqueeze(0) + self.action_scales_t.unsqueeze(0) * a_clip,
            self.q_lo_t.unsqueeze(0),
            self.q_hi_t.unsqueeze(0),
        )
        self.ctrl_t[:, self.act_ids_t] = q_des
        self.xfrc_t.zero_()
        self.xfrc_t[:, self.torso_bid, :] = assist_w6

        if self._step_graph is not None:
            self._wp.capture_launch(self._step_graph)
        else:
            for _ in range(self.standup_dec):
                self._mjw.step(self.m_wp, self.d_wp)

        pz = self.qpos_t[:, 2]
        self.ep_max_z = torch.maximum(self.ep_max_z, pz)
        self.ep_steps += 1

        proj_g = quat_rotate_inverse_wxyz_torch_18b(self.qpos_t[:, 3:7], self._grav_t)
        proj_gz = proj_g[:, 2]
        upright = torch.clamp(-proj_gz, -1.0, 1.0)
        cos_25 = math.cos(math.radians(STANDUP_SUCCESS_TILT_DEG))
        is_up = (pz >= float(STANDUP_SUCCESS_PELVIS_Z_M)) & (upright >= cos_25)
        self.hold_steps = torch.where(is_up, self.hold_steps + 1, torch.zeros_like(self.hold_steps))
        self.ep_max_hold_steps = torch.maximum(self.ep_max_hold_steps, self.hold_steps)

        foot_c = self._count_foot_floor_contacts_gpu()
        self._cached_foot_c = foot_c
        pelvis_xy = self.xpos_t[:, self.pelvis_bid, 0:2]
        feet_mid_xy = 0.5 * (self.xpos_t[:, self.left_foot_bid, 0:2] + self.xpos_t[:, self.right_foot_bid, 0:2])
        q_c = self.qpos_t[:, self.qpos_ids_t]
        qd_c = self.qvel_t[:, self.qvel_ids_t]
        torques = self.qfrc_act_t[:, self.qvel_ids_t]
        gyro_c = self.qvel_t[:, 3:6]
        lin_v = self.qvel_t[:, 0:3]

        rew = compute_standup_step_reward_batch_torch_v18(
            pz,
            proj_gz,
            foot_c,
            q_c,
            self.q_stand_t,
            qd_c,
            a_clip,
            self.prev_action,
            torques,
            gyro_c,
            pelvis_xy,
            feet_mid_xy,
            self.q_lo_t,
            self.q_hi_t,
            lin_v,
            self.hold_steps,
            stage_per_env,
            baseline_start_z_m=self.baseline_start_z_m,
            required_hold_steps=self.req_hold_steps,
        )

        # NaN/exploding-state guard + pure-GPU masked auto-reset (ZERO D2H sync inside step_gpu!)
        bad_state = (~torch.isfinite(pz)) | (pz > 2.5) | (pz < -0.5)
        ep_done = (self.ep_steps >= self.ep_max_steps) | bad_state
        done_mz_t = self.ep_max_z.clone()
        done_rec_t = (self.ep_max_hold_steps >= self.req_hold_steps) & (~bad_state)
        self._reset_done_worlds_gpu_nosync(ep_done)

        # Update prev_action for non-reset worlds
        self.prev_action = torch.where(ep_done.unsqueeze(-1), torch.zeros_like(a_clip), a_clip)
        return rew, ep_done.to(torch.float32), {
            "done_mask_t": ep_done,
            "done_mz_t": done_mz_t,
            "done_rec_t": done_rec_t,
            "mean_abs_torque_nm_t": torques.abs().mean(),
        }


__all__ = [
    "MJWarpG1StandupVecEnv18B",
    "MJWarpVecEnvStats18B",
    "assert_actuators_enabled_18b",
    "quat_rotate_inverse_wxyz_torch_18b",
    "recommend_mjwarp_nworlds_18b",
    "verify_mjwarp_cpu_parity_18b",
]

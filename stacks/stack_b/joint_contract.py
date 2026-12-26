#!/usr/bin/env python3
"""Stack B Joint Mapping Contract (HC-5, HC-6) — Zero Hardcoded 23/29-DoF Indices.

Enforces strict explicit `joint_name_to_idx` mapping across:
  - mjlab / GPU MuJoCo-Warp policy training order
  - Independent CPU MuJoCo `MjModel` joint (`qpos`/`qvel`) & actuator (`ctrl`) orders
  - Cross-engine BFS (Isaac Lab style) vs XML (MuJoCo / Unitree SDK) orderings
  - Dual-GPU S2+S1 <-> S0 RPC payloads

Includes mandatory permutation-invariance self-test and illegal/missing joint rejection.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

LICENSE_TIER_COMMERCIAL_SAFE = "commercial_safe"
FORBIDDEN_NC_FRAGMENT = "research_nc_only"


def assert_commercial_safe_paths(paths: Sequence[Path | str]) -> None:
    """HC-6 firewall: forbid any reference to non-commercial research_nc_only paths."""
    for p in paths:
        if FORBIDDEN_NC_FRAGMENT in str(p):
            raise ValueError(
                f"HC-6 LICENSE FIREWALL BLOCKED path '{p}': commercial Stack B pipeline "
                f"must never reference '{FORBIDDEN_NC_FRAGMENT}'."
            )


@dataclass
class HumanoidJointContract:
    """Canonical joint & actuator contract extracted dynamically from MuJoCo/mjlab."""

    robot_name: str
    task_id: str
    license_tier: str
    num_joints: int
    policy_joint_names: List[str]
    joint_name_to_idx: Dict[str, int]
    default_joint_pos: List[float]
    action_scale: List[float]
    kp: List[float]
    kd: List[float]
    effort_limit: List[float]
    joint_limits_low: List[float]
    joint_limits_high: List[float]
    sim_dt: float
    decimation: int
    policy_hz: float
    phase_period_s: float = 0.6

    def to_dict(self) -> Dict[str, Any]:
        return {
            "robot_name": self.robot_name,
            "task_id": self.task_id,
            "license_tier": self.license_tier,
            "num_joints": self.num_joints,
            "policy_joint_names": self.policy_joint_names,
            "joint_name_to_idx": self.joint_name_to_idx,
            "default_joint_pos": self.default_joint_pos,
            "action_scale": self.action_scale,
            "kp": self.kp,
            "kd": self.kd,
            "effort_limit": self.effort_limit,
            "joint_limits_low": self.joint_limits_low,
            "joint_limits_high": self.joint_limits_high,
            "sim_dt": self.sim_dt,
            "decimation": self.decimation,
            "policy_hz": self.policy_hz,
            "phase_period_s": self.phase_period_s,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "HumanoidJointContract":
        names = [str(n) for n in data["policy_joint_names"]]
        mapping = {str(k): int(v) for k, v in data["joint_name_to_idx"].items()}
        if len(names) != len(mapping) or set(names) != set(mapping.keys()):
            raise ValueError("Corrupted joint contract: policy_joint_names != joint_name_to_idx keys")
        return cls(
            robot_name=str(data["robot_name"]),
            task_id=str(data["task_id"]),
            license_tier=str(data["license_tier"]),
            num_joints=int(data["num_joints"]),
            policy_joint_names=names,
            joint_name_to_idx=mapping,
            default_joint_pos=[float(x) for x in data["default_joint_pos"]],
            action_scale=[float(x) for x in data["action_scale"]],
            kp=[float(x) for x in data["kp"]],
            kd=[float(x) for x in data["kd"]],
            effort_limit=[float(x) for x in data["effort_limit"]],
            joint_limits_low=[float(x) for x in data["joint_limits_low"]],
            joint_limits_high=[float(x) for x in data["joint_limits_high"]],
            sim_dt=float(data["sim_dt"]),
            decimation=int(data["decimation"]),
            policy_hz=float(data["policy_hz"]),
            phase_period_s=float(data.get("phase_period_s", 0.6)),
        )


def build_name_to_idx(joint_names: Sequence[str]) -> Dict[str, int]:
    """Construct validated 1-to-1 joint_name -> index dictionary (reject duplicates/empty)."""
    names = [str(n) for n in joint_names]
    if not names:
        raise ValueError("Joint name list cannot be empty.")
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate joint names detected: {names}")
    return {name: idx for idx, name in enumerate(names)}


def map_vector_by_joint_names(
    values: np.ndarray,
    source_names: Sequence[str],
    target_name_to_idx: Mapping[str, int],
    limits_low: Optional[Sequence[float]] = None,
    limits_high: Optional[Sequence[float]] = None,
    limit_tol: float = 1e-2,
    clip_to_limits: bool = False,
) -> np.ndarray:
    """Strictly reorder 1D or 2D (..., D) vector from source_names into target_name_to_idx order.

    Never relies on positional assumptions; raises ValueError on:
      - NaN/Inf values
      - duplicate or missing/unexpected joint names
      - joint limit violations (unless clip_to_limits=True)
    """
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values (NaN/Inf) detected in humanoid joint vector.")

    src_list = [str(n) for n in source_names]
    if len(src_list) != len(set(src_list)):
        raise ValueError(f"Duplicate joint names in source_names: {src_list}")
    if arr.shape[-1] != len(src_list):
        raise ValueError(f"Vector dim {arr.shape[-1]} != len(source_names) {len(src_list)}")

    src_set = set(src_list)
    tgt_set = set(target_name_to_idx.keys())
    if src_set != tgt_set:
        missing = sorted(tgt_set - src_set)
        extra = sorted(src_set - tgt_set)
        raise ValueError(
            f"Strict humanoid joint set mismatch! missing={missing}, extra={extra}"
        )

    out_dim = len(target_name_to_idx)
    out = np.empty((*arr.shape[:-1], out_dim), dtype=np.float32)
    for src_col, name in enumerate(src_list):
        dst_col = int(target_name_to_idx[name])
        out[..., dst_col] = arr[..., src_col]

    if limits_low is not None and limits_high is not None:
        lo = np.asarray(limits_low, dtype=np.float32)
        hi = np.asarray(limits_high, dtype=np.float32)
        if clip_to_limits:
            out = np.clip(out, lo, hi)
        else:
            below = float(np.min(out - (lo - limit_tol)))
            above = float(np.max(out - (hi + limit_tol)))
            if below < 0.0 or above > 0.0:
                raise ValueError(
                    f"Mapped joint vector violates limits (below_margin={below:.5f}, above_margin={above:.5f})."
                )
    return out


def build_reindex_arrays(
    source_names: Sequence[str],
    target_name_to_idx: Mapping[str, int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute fast index permutation arrays strictly from joint_name_to_idx.

    Returns (src_for_tgt, tgt_for_src) such that:
      - vec_target = vec_source[src_for_tgt]
      - vec_source = vec_target[tgt_for_src]
    """
    src_map = build_name_to_idx(source_names)
    if set(src_map.keys()) != set(target_name_to_idx.keys()):
        missing = sorted(set(target_name_to_idx.keys()) - set(src_map.keys()))
        extra = sorted(set(src_map.keys()) - set(target_name_to_idx.keys()))
        raise ValueError(f"Joint set mismatch: missing={missing}, extra={extra}")

    n = len(target_name_to_idx)
    tgt_names = [None] * n
    for name, tidx in target_name_to_idx.items():
        tgt_names[int(tidx)] = name

    src_for_tgt = np.array([src_map[name] for name in tgt_names], dtype=np.int64)
    tgt_for_src = np.array([int(target_name_to_idx[name]) for name in source_names], dtype=np.int64)
    return src_for_tgt, tgt_for_src


def verify_joint_permutation_invariance(
    contract: HumanoidJointContract,
    num_trials: int = 8,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Self-test proving zero hardcoded 23/29-DoF indices under random joint permutations & BFS/XML reorder."""
    rng = np.random.default_rng(seed)
    canonical = list(contract.policy_joint_names)
    n = len(canonical)
    lo = np.asarray(contract.joint_limits_low, dtype=np.float32)
    hi = np.asarray(contract.joint_limits_high, dtype=np.float32)
    mid = np.asarray(contract.default_joint_pos, dtype=np.float32)
    span = np.minimum(hi - mid, mid - lo) * 0.4
    sample = (mid[None, :] + rng.uniform(-1.0, 1.0, size=(32, n)).astype(np.float32) * span[None, :]).astype(
        np.float32
    )

    max_err_all = 0.0
    first_perm: List[int] = []
    for trial in range(num_trials):
        perm = rng.permutation(n)
        if trial == 0:
            first_perm = [int(i) for i in perm]
        permuted_names = [canonical[i] for i in perm]
        permuted_vals = sample[:, perm]

        # Test direct name-mapped reordering
        recovered = map_vector_by_joint_names(
            permuted_vals,
            source_names=permuted_names,
            target_name_to_idx=contract.joint_name_to_idx,
            limits_low=contract.joint_limits_low,
            limits_high=contract.joint_limits_high,
            limit_tol=1e-2,
        )
        err = float(np.max(np.abs(recovered - sample)))
        if err != 0.0:
            raise AssertionError(f"Trial {trial}: map_vector_by_joint_names failed with max_err={err}")
        max_err_all = max(max_err_all, err)

        # Test round-trip reindex arrays (simulating Isaac BFS <-> MuJoCo XML order)
        src_for_tgt, tgt_for_src = build_reindex_arrays(permuted_names, contract.joint_name_to_idx)
        rec_fast = permuted_vals[:, src_for_tgt]
        rt_perm = rec_fast[:, tgt_for_src]
        err_fast = float(np.max(np.abs(rec_fast - sample))) + float(np.max(np.abs(rt_perm - permuted_vals)))
        if err_fast != 0.0:
            raise AssertionError(f"Trial {trial}: build_reindex_arrays failed with err={err_fast}")
        max_err_all = max(max_err_all, err_fast)

    # Negative test 1: unknown joint name must raise ValueError
    unknown_rejected = False
    try:
        bad_names = list(canonical)
        bad_names[0] = "ILLEGAL_NONEXISTENT_JOINT"
        map_vector_by_joint_names(sample, bad_names, contract.joint_name_to_idx)
    except ValueError:
        unknown_rejected = True
    if not unknown_rejected:
        raise AssertionError("Expected ValueError for unknown joint name!")

    # Negative test 2: missing joint (28 instead of 29) must raise ValueError
    missing_rejected = False
    try:
        map_vector_by_joint_names(sample[:, :-1], canonical[:-1], contract.joint_name_to_idx)
    except ValueError:
        missing_rejected = True
    if not missing_rejected:
        raise AssertionError("Expected ValueError for missing joint!")

    # Negative test 3: out-of-limit value must raise ValueError when clip_to_limits=False
    limit_rejected = False
    try:
        bad_sample = sample.copy()
        bad_sample[0, 0] = float(hi[0]) + 5.0
        map_vector_by_joint_names(
            bad_sample,
            canonical,
            contract.joint_name_to_idx,
            limits_low=contract.joint_limits_low,
            limits_high=contract.joint_limits_high,
            clip_to_limits=False,
        )
    except ValueError:
        limit_rejected = True
    if not limit_rejected:
        raise AssertionError("Expected ValueError for out-of-limit joint angle!")

    # Negative test 4: NaN injection must raise ValueError
    nan_rejected = False
    try:
        nan_sample = sample.copy()
        nan_sample[0, -1] = np.nan
        map_vector_by_joint_names(nan_sample, canonical, contract.joint_name_to_idx)
    except ValueError:
        nan_rejected = True
    if not nan_rejected:
        raise AssertionError("Expected ValueError for NaN injection!")

    return {
        "num_joints": n,
        "num_random_permutations_tested": num_trials,
        "example_permutation": first_perm,
        "max_abs_err": max_err_all,
        "unknown_joint_rejected": unknown_rejected,
        "missing_joint_rejected": missing_rejected,
        "out_of_limit_rejected": limit_rejected,
        "nan_rejected": nan_rejected,
        "passed": True,
    }


def extract_mujoco_joint_maps(
    mj_model: Any,
    expected_joint_names: Sequence[str],
) -> Dict[str, Any]:
    """Extract dynamic qpos/qvel/actuator index maps from a standard CPU MuJoCo MjModel by name."""
    import mujoco

    exp_set = set(expected_joint_names)
    qpos_idx: Dict[str, int] = {}
    qvel_idx: Dict[str, int] = {}
    jnt_id: Dict[str, int] = {}
    jnt_range: Dict[str, Tuple[float, float]] = {}

    for jid in range(mj_model.njnt):
        if mj_model.jnt_type[jid] not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if not name:
            continue
        # Strip optional mjlab entity prefix ("robot/left_hip_pitch_joint" -> "left_hip_pitch_joint")
        short_name = name.split("/")[-1]
        if short_name in exp_set:
            jnt_id[short_name] = int(jid)
            qpos_idx[short_name] = int(mj_model.jnt_qposadr[jid])
            qvel_idx[short_name] = int(mj_model.jnt_dofadr[jid])
            lo, hi = float(mj_model.jnt_range[jid, 0]), float(mj_model.jnt_range[jid, 1])
            jnt_range[short_name] = (lo, hi)

    if set(qpos_idx.keys()) != exp_set:
        missing = sorted(exp_set - set(qpos_idx.keys()))
        raise ValueError(f"CPU MuJoCo MjModel missing expected hinge joints: {missing}")

    act_idx: Dict[str, int] = {}
    act_ctrlrange: Dict[str, Tuple[float, float]] = {}
    for aid in range(mj_model.nu):
        trnid = int(mj_model.actuator_trnid[aid, 0])
        jname = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, trnid)
        if not jname:
            continue
        short_name = jname.split("/")[-1]
        if short_name in exp_set:
            act_idx[short_name] = int(aid)
            if mj_model.actuator_ctrllimited[aid]:
                act_ctrlrange[short_name] = (
                    float(mj_model.actuator_ctrlrange[aid, 0]),
                    float(mj_model.actuator_ctrlrange[aid, 1]),
                )

    if set(act_idx.keys()) != exp_set:
        missing = sorted(exp_set - set(act_idx.keys()))
        raise ValueError(f"CPU MuJoCo MjModel missing expected actuators for joints: {missing}")

    xml_joint_order = [
        name for name, _ in sorted(qpos_idx.items(), key=lambda kv: kv[1])
    ]
    xml_actuator_order = [
        name for name, _ in sorted(act_idx.items(), key=lambda kv: kv[1])
    ]
    return {
        "jnt_id_by_name": jnt_id,
        "qpos_idx_by_name": qpos_idx,
        "qvel_idx_by_name": qvel_idx,
        "act_idx_by_name": act_idx,
        "jnt_range_by_name": jnt_range,
        "act_ctrlrange_by_name": act_ctrlrange,
        "xml_joint_order": xml_joint_order,
        "xml_actuator_order": xml_actuator_order,
    }


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path | str, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

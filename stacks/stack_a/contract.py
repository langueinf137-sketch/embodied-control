#!/usr/bin/env python3
"""Stack A Data, Interface, Normalization (q01/q99), Joint Mapping & License Contract (HC-5, HC-6).

Enforces configs/cloud_contract.yaml:
- HC-6 commercial-safe whitelist (filters ManiSkill 3 CC BY-NC asset packs).
- Explicit gripper sign convention: open=+1.0, closed=-1.0.
- Strict joint_name_to_idx mapping (no hardcoded joint column indices; strict set & limit checks).
- q01/q99 quantile normalization stored in LeRobot meta/stats.json (forbids uncalibrated mean/std).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# HC-6: Commercial-safe ManiSkill 3 built-in tasks (procedural primitives + Apache-2.0/BSD Panda URDF only)
COMMERCIAL_SAFE_TASKS: Dict[str, Dict[str, str]] = {
    "PickCube-v1": {
        "license_tier": "commercial_safe",
        "asset_license": "Apache-2.0 (ManiSkill 3 procedural cube/goal + BSD/Apache Panda URDF; zero CC BY-NC meshes)",
        "default_prompt": "Pick up the red cube and move it to the green target position.",
    },
    "PushCube-v1": {
        "license_tier": "commercial_safe",
        "asset_license": "Apache-2.0 (ManiSkill 3 procedural cube/goal + BSD/Apache Panda URDF; zero CC BY-NC meshes)",
        "default_prompt": "Push the red cube to the green target region.",
    },
}

FORBIDDEN_NC_PATH_FRAGMENT = "research_nc_only"

GRIPPER_OPEN_VALUE = 1.0
GRIPPER_CLOSED_VALUE = -1.0
GRIPPER_SIGN_DECLARATION: Dict[str, Any] = {
    "open_value": GRIPPER_OPEN_VALUE,
    "closed_value": GRIPPER_CLOSED_VALUE,
    "semantic": "positive (+1.0) opens gripper fingers; negative (-1.0) closes gripper fingers",
    "verified_for_robot": "panda",
}


def assert_commercial_safe_task(env_id: str, output_paths: Sequence[Path | str] = ()) -> Dict[str, str]:
    """HC-6 firewall: reject any non-whitelisted/CC-BY-NC task or research_nc_only path."""
    if env_id not in COMMERCIAL_SAFE_TASKS:
        raise ValueError(
            f"HC-6 LICENSE FIREWALL BLOCKED task '{env_id}'. "
            f"Allowed commercial-safe ManiSkill 3 tasks: {sorted(COMMERCIAL_SAFE_TASKS.keys())}."
        )
    for p in output_paths:
        if FORBIDDEN_NC_PATH_FRAGMENT in str(p):
            raise ValueError(
                f"HC-6 LICENSE FIREWALL BLOCKED path '{p}': commercial pipeline must never touch "
                f"'{FORBIDDEN_NC_PATH_FRAGMENT}'."
            )
    return dict(COMMERCIAL_SAFE_TASKS[env_id])


@dataclass
class JointContract:
    """Canonical joint schema extracted dynamically from the simulator articulation."""

    robot_uid: str
    control_mode: str
    state_joint_names: List[str]
    action_names: List[str]
    joint_name_to_idx: Dict[str, int]
    action_name_to_idx: Dict[str, int]
    joint_limits_low: List[float]
    joint_limits_high: List[float]
    action_limits_low: List[float]
    action_limits_high: List[float]
    gripper_convention: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "robot_uid": self.robot_uid,
            "control_mode": self.control_mode,
            "state_joint_names": self.state_joint_names,
            "action_names": self.action_names,
            "joint_name_to_idx": self.joint_name_to_idx,
            "action_name_to_idx": self.action_name_to_idx,
            "joint_limits_low": self.joint_limits_low,
            "joint_limits_high": self.joint_limits_high,
            "action_limits_low": self.action_limits_low,
            "action_limits_high": self.action_limits_high,
            "gripper_convention": self.gripper_convention,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "JointContract":
        return cls(
            robot_uid=str(data["robot_uid"]),
            control_mode=str(data["control_mode"]),
            state_joint_names=list(data["state_joint_names"]),
            action_names=list(data["action_names"]),
            joint_name_to_idx={str(k): int(v) for k, v in data["joint_name_to_idx"].items()},
            action_name_to_idx={str(k): int(v) for k, v in data["action_name_to_idx"].items()},
            joint_limits_low=[float(x) for x in data["joint_limits_low"]],
            joint_limits_high=[float(x) for x in data["joint_limits_high"]],
            action_limits_low=[float(x) for x in data["action_limits_low"]],
            action_limits_high=[float(x) for x in data["action_limits_high"]],
            gripper_convention=dict(data["gripper_convention"]),
        )


def map_vector_by_joint_names(
    values: np.ndarray,
    source_names: Sequence[str],
    target_name_to_idx: Mapping[str, int],
    limits_low: Optional[Sequence[float]] = None,
    limits_high: Optional[Sequence[float]] = None,
    limit_tol: float = 1e-3,
    clip_to_limits: bool = False,
) -> np.ndarray:
    """Strictly reorder 1D or 2D (..., D) array from source_names into target_name_to_idx order.

    Enforces:
    - Exact joint name set match (no missing, duplicate, or unexpected joint names).
    - Finite values (no NaN / Inf).
    - Optional joint/action limit check (raises ValueError if out of bounds unless clip_to_limits=True).
    """
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim not in (1, 2):
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values (NaN/Inf) detected in joint/action vector.")

    src_list = [str(n) for n in source_names]
    if len(src_list) != len(set(src_list)):
        raise ValueError(f"Duplicate joint names in source_names: {src_list}")
    if arr.shape[-1] != len(src_list):
        raise ValueError(f"Vector dim {arr.shape[-1]} != len(source_names) {len(src_list)}")

    target_set = set(target_name_to_idx.keys())
    src_set = set(src_list)
    if src_set != target_set:
        missing = sorted(target_set - src_set)
        extra = sorted(src_set - target_set)
        raise ValueError(
            f"Strict joint set mismatch! missing={missing}, extra={extra}"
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
            below = np.min(out - (lo - limit_tol))
            above = np.max(out - (hi + limit_tol))
            if below < 0.0 or above > 0.0:
                raise ValueError(
                    f"Mapped vector violates joint/action limits (below_margin={below:.5f}, above_margin={above:.5f})."
                )
    return out


def verify_joint_permutation_invariance(
    sample_actions: np.ndarray,
    canonical_names: Sequence[str],
    name_to_idx: Mapping[str, int],
    limits_low: Sequence[float],
    limits_high: Sequence[float],
    seed: int = 42,
) -> Dict[str, Any]:
    """Prove mapping uses joint_name_to_idx (not hardcoded indices) by permuting columns."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(canonical_names))
    permuted_names = [canonical_names[i] for i in perm]
    permuted_actions = np.asarray(sample_actions, dtype=np.float32)[..., perm]

    recovered = map_vector_by_joint_names(
        permuted_actions,
        source_names=permuted_names,
        target_name_to_idx=name_to_idx,
        limits_low=limits_low,
        limits_high=limits_high,
        limit_tol=1e-2,
    )
    max_abs_err = float(np.max(np.abs(recovered - np.asarray(sample_actions, dtype=np.float32))))
    if max_abs_err != 0.0:
        raise AssertionError(f"Permutation invariance failed: max_abs_err={max_abs_err}")

    # Negative test: verify missing joint name raises ValueError
    negative_rejected = False
    try:
        bad_names = list(permuted_names)
        bad_names[0] = "INVALID_JOINT_NAME"
        map_vector_by_joint_names(permuted_actions, bad_names, name_to_idx)
    except ValueError:
        negative_rejected = True
    if not negative_rejected:
        raise AssertionError("Expected ValueError on unknown joint name, but mapping succeeded!")

    return {
        "permutation_tested": [int(i) for i in perm],
        "permuted_names": permuted_names,
        "max_abs_err": max_abs_err,
        "unknown_joint_rejected": negative_rejected,
        "passed": True,
    }


class QuantileNormalizer:
    """q01/q99 quantile normalizer mapping [q01, q99] -> [-1.0, +1.0].

    Compliant with configs/cloud_contract.yaml (forbids uncalibrated mean/std).
    """

    def __init__(self, stats: Mapping[str, Mapping[str, Any]], eps: float = 1e-6):
        self.stats: Dict[str, Dict[str, np.ndarray]] = {}
        self.eps = float(eps)
        for key, entry in stats.items():
            if "q01" not in entry or "q99" not in entry:
                continue
            self.stats[key] = {
                "q01": np.asarray(entry["q01"], dtype=np.float32),
                "q99": np.asarray(entry["q99"], dtype=np.float32),
                "min": np.asarray(entry.get("min", entry["q01"]), dtype=np.float32),
                "max": np.asarray(entry.get("max", entry["q99"]), dtype=np.float32),
            }

    @staticmethod
    def compute_feature_stats(data: np.ndarray) -> Dict[str, Any]:
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, None]
        q01 = np.quantile(arr, 0.01, axis=0)
        q99 = np.quantile(arr, 0.99, axis=0)
        return {
            "method": "q01_q99",
            "count": [int(arr.shape[0])],
            "min": np.min(arr, axis=0).astype(np.float64).tolist(),
            "max": np.max(arr, axis=0).astype(np.float64).tolist(),
            "mean": np.mean(arr, axis=0).astype(np.float64).tolist(),
            "std": np.std(arr, axis=0).astype(np.float64).tolist(),
            "q01": q01.astype(np.float64).tolist(),
            "q99": q99.astype(np.float64).tolist(),
        }

    def _span(self, key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = self.stats[key]
        q01 = s["q01"]
        q99 = s["q99"]
        raw_span = q99 - q01
        degenerate = np.abs(raw_span) < self.eps
        safe_span = np.where(degenerate, 1.0, raw_span)
        return q01, q99, safe_span

    def normalize(self, key: str, x: np.ndarray, clip: Optional[float] = None) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        q01, q99, span = self._span(key)
        degenerate = np.abs(q99 - q01) < self.eps
        norm = 2.0 * (arr - q01) / span - 1.0
        norm = np.where(degenerate, 0.0, norm).astype(np.float32)
        if clip is not None:
            norm = np.clip(norm, -float(clip), float(clip))
        return norm

    def denormalize(self, key: str, norm_x: np.ndarray) -> np.ndarray:
        arr = np.asarray(norm_x, dtype=np.float32)
        q01, q99, span = self._span(key)
        degenerate = np.abs(q99 - q01) < self.eps
        raw = q01 + 0.5 * (arr + 1.0) * span
        raw = np.where(degenerate, q01, raw).astype(np.float32)
        return raw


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

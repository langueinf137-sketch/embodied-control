"""Phase 21-22 Seven-Partition Disjoint Seed Vault Firewall & Boundary Trajectory Schema.

Seals Phase 18-20 blind seeds (`8000..9023`, specifically `9000..9023`) permanently as
`CALIBRATION_FROZEN` (zero headline blind claim eligibility), locks the new `n=100` per-track
Phase 21 single-shot blind vaults (`10000..10099` Track B 4-posture + slope/friction vault;
`10100..10199` Track A multi-clearance + glare/mount-drift vault) behind an explicit
final-wave unlock guard, allocates disjoint validation (`7800..7899`, `7900..7999`) and
Phase 21-22 training/distillation pools (`20000..29999`), and defines the shared boundary
contact/recovery trajectory contract feeding Direction 4 (`Visuo-Wrench AC-JEPA`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

FROZEN_SAFETY_FSM_SHA256_P21: str = (
    "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"
)
PHASE21_PRE_UNASSIGN_DRAIN_S: float = 35.0
VAULT_UNLOCK_ENV_KEY: str = "PHASE21_UNLOCK_SINGLE_SHOT_VAULT"
VAULT_UNLOCK_TOKEN: str = "SINGLE_SHOT_FINAL_SIGN_OFF"

# Superseded Phase 20 diagnostic draft PRs archived without merge (superseded by PR #14 & PR #15)
SUPERSEDED_PHASE20_DIAGNOSTIC_PRS: tuple[int, ...] = (12, 13)

# ---- 1. Historical & Validation Seed Partitions (< 8000) ----
LEGACY_P18_P19_TRAIN_RANGE: tuple[int, int] = (2000, 7599)
VAL_SEEDS_P21A_POOL: tuple[int, ...] = tuple(range(7800, 7900))   # Track A Val (n=100)
VAL_SEEDS_P21A_ACTIVE24: tuple[int, ...] = tuple(range(7800, 7824))
VAL_SEEDS_P21B_POOL: tuple[int, ...] = tuple(range(7900, 8000))   # Track B Val (n=100)
VAL_SEEDS_P21B_ACTIVE16: tuple[int, ...] = tuple(range(7900, 7916))

# ---- 2. Permanently Sealed Calibration-Frozen Partition (8000..9023) ----
CALIBRATION_FROZEN_P18_P20_RANGE: tuple[int, int] = (8000, 9023)
RETIRED_P20_SEEDS_9000_9023: tuple[int, ...] = tuple(range(9000, 9024))

# ---- 3. Locked Phase 21 Single-Shot Blind Vaults (10000..10199) ----
SINGLE_SHOT_VAULT_P21B_TRACK_B: tuple[int, ...] = tuple(range(10000, 10100))  # n=100 4-posture G1
SINGLE_SHOT_VAULT_P21A_TRACK_A: tuple[int, ...] = tuple(range(10100, 10200))  # n=100 multi-clearance Peg

# ---- 4. Disjoint Phase 21-22 Training & Boundary-Harvest Pools (20000..29999) ----
TRAIN_POOL_P21A_RESCAN_COST_RANGE: tuple[int, int] = (20000, 23999)
TRAIN_POOL_P21B_SOFTMOE_TDJEPA_RANGE: tuple[int, int] = (24000, 27999)
TRAIN_POOL_P22_VISUO_WRENCH_ACJEPA_RANGE: tuple[int, int] = (28000, 29999)

PARTITION_RANGES_P21: Mapping[str, tuple[int, int]] = {
    "legacy_p18_p19_train": LEGACY_P18_P19_TRAIN_RANGE,
    "val_p21a_track_a": (VAL_SEEDS_P21A_POOL[0], VAL_SEEDS_P21A_POOL[-1]),
    "val_p21b_track_b": (VAL_SEEDS_P21B_POOL[0], VAL_SEEDS_P21B_POOL[-1]),
    "calibration_frozen_p18_p20": CALIBRATION_FROZEN_P18_P20_RANGE,
    "single_shot_vault_p21b_track_b": (
        SINGLE_SHOT_VAULT_P21B_TRACK_B[0],
        SINGLE_SHOT_VAULT_P21B_TRACK_B[-1],
    ),
    "single_shot_vault_p21a_track_a": (
        SINGLE_SHOT_VAULT_P21A_TRACK_A[0],
        SINGLE_SHOT_VAULT_P21A_TRACK_A[-1],
    ),
    "train_p21a_rescan_cost": TRAIN_POOL_P21A_RESCAN_COST_RANGE,
    "train_p21b_softmoe_tdjepa": TRAIN_POOL_P21B_SOFTMOE_TDJEPA_RANGE,
    "train_p22_visuo_wrench_acjepa": TRAIN_POOL_P22_VISUO_WRENCH_ACJEPA_RANGE,
}


def _in_inclusive_range(seed: int, bounds: tuple[int, int]) -> bool:
    return int(bounds[0]) <= int(seed) <= int(bounds[1])


def classify_phase21_seed(seed: int) -> str:
    """Return canonical Phase 21-22 partition name for `seed`, or `'unallocated'`."""
    s = int(seed)
    for name, bounds in PARTITION_RANGES_P21.items():
        if _in_inclusive_range(s, bounds):
            return name
    return "unallocated"


def assert_phase21_seed_vault_integrity(
    *,
    pre_unassign_drain_s: float = PHASE21_PRE_UNASSIGN_DRAIN_S,
    safety_fsm_sha256: str = FROZEN_SAFETY_FSM_SHA256_P21,
) -> dict[str, Any]:
    """Verify pairwise disjointness of all Phase 21-22 seed partitions and core invariants."""
    if float(pre_unassign_drain_s) < 35.0:
        raise ValueError(
            f"PRE_UNASSIGN_DRAIN_S ({pre_unassign_drain_s}) must be >= 35.0 seconds."
        )
    if str(safety_fsm_sha256) != FROZEN_SAFETY_FSM_SHA256_P21:
        raise ValueError(
            f"Frozen safety_fsm.py SHA-256 mismatch: {safety_fsm_sha256}"
        )

    items = list(PARTITION_RANGES_P21.items())
    for idx, (name_a, (lo_a, hi_a)) in enumerate(items):
        if lo_a > hi_a:
            raise ValueError(f"Invalid seed interval for {name_a}: [{lo_a}, {hi_a}]")
        for name_b, (lo_b, hi_b) in items[idx + 1 :]:
            if max(lo_a, lo_b) <= min(hi_a, hi_b):
                raise ValueError(
                    f"Seed partition overlap between {name_a} [{lo_a}, {hi_a}] "
                    f"and {name_b} [{lo_b}, {hi_b}]"
                )

    # Confirm 9000..9023 is 100% sealed inside calibration_frozen_p18_p20
    for s in RETIRED_P20_SEEDS_9000_9023:
        part = classify_phase21_seed(s)
        if part != "calibration_frozen_p18_p20":
            raise ValueError(f"Retired Phase 20 seed {s} escaped calibration freeze: {part}")

    # Confirm 10000..10199 vault sizes are strictly n=100 per track
    if len(SINGLE_SHOT_VAULT_P21B_TRACK_B) != 100 or len(SINGLE_SHOT_VAULT_P21A_TRACK_A) != 100:
        raise ValueError("Single-shot Phase 21 vaults must each contain exactly 100 seeds.")

    return {
        "partition_count": len(PARTITION_RANGES_P21),
        "partitions": {k: [v[0], v[1]] for k, v in PARTITION_RANGES_P21.items()},
        "retired_9000_9023_sealed": True,
        "vault_track_b_count": len(SINGLE_SHOT_VAULT_P21B_TRACK_B),
        "vault_track_a_count": len(SINGLE_SHOT_VAULT_P21A_TRACK_A),
        "superseded_phase20_draft_prs": list(SUPERSEDED_PHASE20_DIAGNOSTIC_PRS),
        "pre_unassign_drain_s": float(pre_unassign_drain_s),
        "safety_fsm_sha256": FROZEN_SAFETY_FSM_SHA256_P21,
        "disjoint_verified": True,
    }


def guard_phase21_eval_seeds(
    seeds: Iterable[int],
    *,
    mode: str,
    allow_single_shot_vault: bool = False,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Enforce zero-contamination seed access control for validation, training, calibration, and vault modes."""
    seed_list = [int(s) for s in seeds]
    if not seed_list:
        raise ValueError("Seed sequence must be non-empty.")

    mode_to_partition: dict[str, str] = {
        "val_a": "val_p21a_track_a",
        "val_b": "val_p21b_track_b",
        "train_p21a": "train_p21a_rescan_cost",
        "train_p21b": "train_p21b_softmoe_tdjepa",
        "train_p22": "train_p22_visuo_wrench_acjepa",
        "calibration_regression_only": "calibration_frozen_p18_p20",
        "single_shot_vault_b": "single_shot_vault_p21b_track_b",
        "single_shot_vault_a": "single_shot_vault_p21a_track_a",
    }
    if mode not in mode_to_partition:
        raise ValueError(f"Unsupported Phase 21 seed guard mode: {mode}")

    expected_part = mode_to_partition[mode]
    is_vault_mode = mode in ("single_shot_vault_a", "single_shot_vault_b")
    runtime_env = os.environ if env is None else env

    if is_vault_mode:
        tok = str(runtime_env.get(VAULT_UNLOCK_ENV_KEY, "")).strip()
        if not allow_single_shot_vault or tok != VAULT_UNLOCK_TOKEN:
            raise PermissionError(
                f"Single-shot vault {expected_part} is LOCKED during Wave I/II development. "
                f"Requires allow_single_shot_vault=True and {VAULT_UNLOCK_ENV_KEY}={VAULT_UNLOCK_TOKEN}."
            )

    for s in seed_list:
        actual_part = classify_phase21_seed(s)
        if actual_part in ("single_shot_vault_p21a_track_a", "single_shot_vault_p21b_track_b") and not is_vault_mode:
            raise PermissionError(
                f"Vault contamination blocked: seed {s} ({actual_part}) cannot be accessed in mode='{mode}'."
            )
        if actual_part == "calibration_frozen_p18_p20" and mode != "calibration_regression_only":
            raise ValueError(
                f"Retired calibration seed {s} (8000..9023) is SEALED and forbidden in mode='{mode}'."
            )
        if actual_part != expected_part:
            raise ValueError(
                f"Seed {s} belongs to '{actual_part}', expected '{expected_part}' for mode='{mode}'."
            )

    return {
        "mode": mode,
        "partition": expected_part,
        "seed_count": len(seed_list),
        "seed_range": [min(seed_list), max(seed_list)],
        "headline_blind_claim_permitted": bool(is_vault_mode),
        "vault_locked_clean": not is_vault_mode,
    }


@dataclass(frozen=True)
class BoundaryTrajectoryRecord:
    """Unified non-privileged boundary transition harvested from D2/D3 for D4 Visuo-Wrench AC-JEPA."""

    track: str  # "track_a_peg" | "track_b_g1"
    seed: int
    step_idx: int
    wrench_6d: tuple[float, float, float, float, float, float]
    action_norm: float
    hazard_flag: bool
    regime_tag: str
    uses_privileged_state: bool = False


def validate_boundary_trajectory_batch(
    records: Sequence[BoundaryTrajectoryRecord],
    *,
    for_world_model_training: bool = True,
) -> dict[str, Any]:
    """Validate boundary transition records before ingestion into D4 Visuo-Wrench AC-JEPA."""
    if not records:
        raise ValueError("Boundary trajectory batch cannot be empty.")

    tracks: set[str] = set()
    regimes: set[str] = set()
    hazard_count = 0
    max_wrench_norm = 0.0

    for rec in records:
        if rec.track not in ("track_a_peg", "track_b_g1"):
            raise ValueError(f"Unsupported boundary record track: {rec.track}")
        if rec.uses_privileged_state:
            raise ValueError(f"Privileged state leak in boundary record seed={rec.seed} step={rec.step_idx}")
        if len(rec.wrench_6d) != 6:
            raise ValueError(f"Expected 6D wrench/contact tuple, got len={len(rec.wrench_6d)}")

        part = classify_phase21_seed(rec.seed)
        if part in ("single_shot_vault_p21a_track_a", "single_shot_vault_p21b_track_b"):
            raise PermissionError(
                f"Single-shot vault seed {rec.seed} MUST NEVER enter boundary trajectory pool!"
            )
        if for_world_model_training and part == "calibration_frozen_p18_p20":
            raise ValueError(
                f"Calibration-frozen seed {rec.seed} forbidden in world-model training batch!"
            )

        w_norm = sum(float(x) * float(x) for x in rec.wrench_6d) ** 0.5
        max_wrench_norm = max(max_wrench_norm, w_norm)
        tracks.add(rec.track)
        regimes.add(rec.regime_tag)
        if rec.hazard_flag:
            hazard_count += 1

    return {
        "record_count": len(records),
        "tracks": sorted(tracks),
        "regimes": sorted(regimes),
        "hazard_count": hazard_count,
        "hazard_ratio": round(hazard_count / float(len(records)), 4),
        "max_wrench_norm": round(max_wrench_norm, 4),
        "zero_vault_leak_verified": True,
    }

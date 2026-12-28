"""Phase 20 disjoint seed firewall and hygiene constants."""

from __future__ import annotations

from typing import Iterable

PHASE20_TRAIN_SEED_MAX_EXCLUSIVE: int = 8000
PHASE20_BLIND_SEED_MIN_INCLUSIVE: int = 9000
PHASE20_PRE_UNASSIGN_DRAIN_S: float = 35.0

TRAIN_SEEDS_P20: tuple[int, ...] = tuple(range(6000, 6064))
VAL_SEEDS_P20: tuple[int, ...] = tuple(range(7000, 7016))
BLIND_SEEDS_P20: tuple[int, ...] = tuple(range(9000, 9024))


def assert_phase20_seed_firewall(
    train_seeds: Iterable[int] = TRAIN_SEEDS_P20,
    val_seeds: Iterable[int] = VAL_SEEDS_P20,
    blind_seeds: Iterable[int] = BLIND_SEEDS_P20,
    pre_unassign_drain_s: float = PHASE20_PRE_UNASSIGN_DRAIN_S,
) -> dict[str, object]:
    """Validate Phase 20 seed isolation (<8000 train/val vs >=9000 blind) and drain guard."""
    train_set = {int(s) for s in train_seeds}
    val_set = {int(s) for s in val_seeds}
    blind_set = {int(s) for s in blind_seeds}

    if not train_set or not val_set or not blind_set:
        raise ValueError("Phase 20 seed splits must all be non-empty.")

    if max(train_set) >= PHASE20_TRAIN_SEED_MAX_EXCLUSIVE:
        raise ValueError(
            f"Train seed {max(train_set)} violates < {PHASE20_TRAIN_SEED_MAX_EXCLUSIVE} firewall."
        )
    if max(val_set) >= PHASE20_TRAIN_SEED_MAX_EXCLUSIVE:
        raise ValueError(
            f"Validation seed {max(val_set)} violates < {PHASE20_TRAIN_SEED_MAX_EXCLUSIVE} firewall."
        )
    if min(blind_set) < PHASE20_BLIND_SEED_MIN_INCLUSIVE:
        raise ValueError(
            f"Blind seed {min(blind_set)} violates >= {PHASE20_BLIND_SEED_MIN_INCLUSIVE} firewall."
        )

    if train_set & val_set:
        raise ValueError(f"Train/val seed overlap detected: {sorted(train_set & val_set)}")
    if train_set & blind_set:
        raise ValueError(f"Train/blind seed overlap detected: {sorted(train_set & blind_set)}")
    if val_set & blind_set:
        raise ValueError(f"Val/blind seed overlap detected: {sorted(val_set & blind_set)}")

    if float(pre_unassign_drain_s) < 35.0:
        raise ValueError(
            f"PRE_UNASSIGN_DRAIN_S ({pre_unassign_drain_s}) must be >= 35.0 seconds."
        )

    return {
        "train_count": len(train_set),
        "val_count": len(val_set),
        "blind_count": len(blind_set),
        "train_range": [min(train_set), max(train_set)],
        "val_range": [min(val_set), max(val_set)],
        "blind_range": [min(blind_set), max(blind_set)],
        "pre_unassign_drain_s": float(pre_unassign_drain_s),
        "disjoint_verified": True,
    }

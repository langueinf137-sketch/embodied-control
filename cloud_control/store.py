"""State store abstraction backed by Cloud Firestore Native (with sharded multi-slot GPU locks)."""

from __future__ import annotations

import copy
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from .config import DEFAULT_GPU_POOL_CAPACITIES, gpu_tier_to_pool

LEGACY_SINGLE_SLOT_DOC_ID = "gpu_slot"


def _normalize_pool_capacities(pool_capacities: Optional[Dict[str, int]] = None) -> Dict[str, int]:
    merged = dict(DEFAULT_GPU_POOL_CAPACITIES)
    if pool_capacities:
        for k, v in pool_capacities.items():
            merged[str(k).lower()] = max(1, int(v))
    return merged


def _slot_doc_id(pool: str, idx: int) -> str:
    return f"gpu_slot_{pool}_{idx}"


def _is_active_lock(doc: Optional[Dict[str, Any]], now: float) -> bool:
    if not doc or not doc.get("locked"):
        return False
    expires_at = float(doc.get("expires_at", 0) or 0)
    return expires_at > now


def _summarize_sharded_locks(
    capacities: Dict[str, int],
    raw_docs: Dict[str, Optional[Dict[str, Any]]],
    now: float,
) -> Dict[str, Any]:
    pools_summary: Dict[str, Any] = {}
    active_runs: List[Dict[str, Any]] = []
    seen_run_ids = set()

    legacy_doc = raw_docs.get(LEGACY_SINGLE_SLOT_DOC_ID)
    legacy_active = _is_active_lock(legacy_doc, now)
    legacy_pool = (
        gpu_tier_to_pool(str((legacy_doc or {}).get("gpu_tier", "T4")))
        if legacy_active
        else None
    )

    for pool in ("a100", "l4", "cpu"):
        cap = max(1, int(capacities.get(pool, 1)))
        slot_entries: List[Dict[str, Any]] = []
        active_count = 0
        for idx in range(cap):
            sid = _slot_doc_id(pool, idx)
            cur = raw_docs.get(sid)
            is_act = _is_active_lock(cur, now)
            if is_act and cur is not None:
                active_count += 1
                rid = str(cur.get("run_id") or "")
                if rid:
                    seen_run_ids.add(rid)
                entry = {
                    "slot_id": sid,
                    "pool": pool,
                    "slot_index": idx,
                    "locked": True,
                    "run_id": cur.get("run_id"),
                    "gpu_tier": cur.get("gpu_tier"),
                    "cu_budget_limit": cur.get("cu_budget_limit"),
                    "acquired_at": cur.get("acquired_at"),
                    "expires_at": cur.get("expires_at"),
                }
                slot_entries.append(entry)
                active_runs.append(entry)
            else:
                slot_entries.append(
                    {
                        "slot_id": sid,
                        "pool": pool,
                        "slot_index": idx,
                        "locked": False,
                        "run_id": None,
                    }
                )

        # Account for an in-flight legacy single-slot lock during live zero-downtime rollout.
        if (
            legacy_active
            and legacy_doc is not None
            and legacy_pool == pool
            and str(legacy_doc.get("run_id") or "") not in seen_run_ids
        ):
            active_count += 1
            seen_run_ids.add(str(legacy_doc.get("run_id") or ""))
            legacy_entry = {
                "slot_id": LEGACY_SINGLE_SLOT_DOC_ID,
                "pool": pool,
                "slot_index": -1,
                "locked": True,
                "run_id": legacy_doc.get("run_id"),
                "gpu_tier": legacy_doc.get("gpu_tier"),
                "cu_budget_limit": legacy_doc.get("cu_budget_limit"),
                "acquired_at": legacy_doc.get("acquired_at"),
                "expires_at": legacy_doc.get("expires_at"),
            }
            slot_entries.append(legacy_entry)
            active_runs.append(legacy_entry)

        pools_summary[pool] = {
            "capacity": cap,
            "active": active_count,
            "available": max(0, cap - active_count),
            "saturated": active_count >= cap,
            "slots": slot_entries,
        }

    gpu_active = pools_summary["a100"]["active"] + pools_summary["l4"]["active"]
    gpu_total = pools_summary["a100"]["capacity"] + pools_summary["l4"]["capacity"]
    primary_run_id = active_runs[0]["run_id"] if len(active_runs) == 1 else None
    return {
        "locked": gpu_active >= gpu_total,
        "any_locked": len(active_runs) > 0,
        "run_id": primary_run_id,
        "active_gpu_slots": gpu_active,
        "total_gpu_slots": gpu_total,
        "active_runs": active_runs,
        "pools": pools_summary,
    }


class BaseStateStore:
    """Abstract persistent state interface for OAuth, runs, sharded GPU locks, audits, and ledger."""

    def __init__(self, pool_capacities: Optional[Dict[str, int]] = None) -> None:
        self.pool_capacities = _normalize_pool_capacities(pool_capacities)

    def all_lock_doc_ids(self) -> List[str]:
        doc_ids: List[str] = [LEGACY_SINGLE_SLOT_DOC_ID]
        for pool in ("a100", "l4", "cpu"):
            cap = max(1, int(self.pool_capacities.get(pool, 1)))
            for idx in range(cap):
                doc_ids.append(_slot_doc_id(pool, idx))
        return doc_ids

    def pool_slot_doc_ids(self, pool: str) -> List[str]:
        cap = max(1, int(self.pool_capacities.get(pool, 1)))
        return [_slot_doc_id(pool, idx) for idx in range(cap)]

    def put_doc(self, collection: str, doc_id: str, data: Dict[str, Any]) -> None:
        raise NotImplementedError

    def get_doc(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        raise NotImplementedError

    def update_doc(self, collection: str, doc_id: str, updates: Dict[str, Any]) -> None:
        raise NotImplementedError

    def delete_doc(self, collection: str, doc_id: str) -> None:
        raise NotImplementedError

    def consume_doc(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        """Atomically fetch and delete a one-time document (e.g., OAuth auth code)."""
        raise NotImplementedError

    def list_docs(
        self,
        collection: str,
        *,
        limit: int = 20,
        order_by: Optional[str] = None,
        descending: bool = True,
    ) -> List[Dict[str, Any]]:
        raise NotImplementedError

    def acquire_gpu_lock(
        self,
        run_id: str,
        *,
        gpu_tier: str,
        cu_budget_limit: float,
        max_wall_s: int,
    ) -> Tuple[bool, Dict[str, Any]]:
        """Atomically acquire one sharded GPU slot in the pool matching gpu_tier."""
        raise NotImplementedError

    def release_gpu_lock(
        self,
        run_id: Optional[str] = None,
        *,
        force: bool = False,
        slot_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Release the sharded GPU lock held by run_id (or targeted slot_id when force=True)."""
        raise NotImplementedError

    def get_gpu_lock(self) -> Dict[str, Any]:
        raise NotImplementedError


class MemoryStateStore(BaseStateStore):
    """Thread-safe in-memory state store with sharded multi-slot GPU concurrency locks."""

    def __init__(self, pool_capacities: Optional[Dict[str, int]] = None) -> None:
        super().__init__(pool_capacities=pool_capacities)
        self._lock = threading.RLock()
        self._cols: Dict[str, Dict[str, Dict[str, Any]]] = {}

    def put_doc(self, collection: str, doc_id: str, data: Dict[str, Any]) -> None:
        with self._lock:
            col = self._cols.setdefault(collection, {})
            col[doc_id] = copy.deepcopy(data)

    def get_doc(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            doc = self._cols.get(collection, {}).get(doc_id)
            return copy.deepcopy(doc) if doc is not None else None

    def update_doc(self, collection: str, doc_id: str, updates: Dict[str, Any]) -> None:
        with self._lock:
            col = self._cols.setdefault(collection, {})
            cur = col.get(doc_id, {})
            cur.update(copy.deepcopy(updates))
            col[doc_id] = cur

    def delete_doc(self, collection: str, doc_id: str) -> None:
        with self._lock:
            self._cols.get(collection, {}).pop(doc_id, None)

    def consume_doc(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            doc = self._cols.get(collection, {}).pop(doc_id, None)
            return copy.deepcopy(doc) if doc is not None else None

    def list_docs(
        self,
        collection: str,
        *,
        limit: int = 20,
        order_by: Optional[str] = None,
        descending: bool = True,
    ) -> List[Dict[str, Any]]:
        with self._lock:
            docs = [copy.deepcopy(v) for v in self._cols.get(collection, {}).values()]
        if order_by:
            docs.sort(key=lambda d: d.get(order_by, 0) or 0, reverse=descending)
        return docs[:limit]

    def get_gpu_lock(self) -> Dict[str, Any]:
        now = time.time()
        with self._lock:
            locks_col = self._cols.get("locks", {})
            raw_docs = {did: copy.deepcopy(locks_col.get(did)) for did in self.all_lock_doc_ids()}
        return _summarize_sharded_locks(self.pool_capacities, raw_docs, now)

    def acquire_gpu_lock(
        self,
        run_id: str,
        *,
        gpu_tier: str,
        cu_budget_limit: float,
        max_wall_s: int,
    ) -> Tuple[bool, Dict[str, Any]]:
        now = time.time()
        pool = gpu_tier_to_pool(gpu_tier)
        cap = max(1, int(self.pool_capacities.get(pool, 1)))
        slot_ids = self.pool_slot_doc_ids(pool)
        expires_at = now + max(int(max_wall_s), 60) + 600

        with self._lock:
            locks_col = self._cols.setdefault("locks", {})
            legacy_cur = locks_col.get(LEGACY_SINGLE_SLOT_DOC_ID)

            # 1. Idempotent re-acquire if run_id already holds a shard or legacy slot.
            for idx, sid in enumerate(slot_ids):
                cur = locks_col.get(sid)
                if _is_active_lock(cur, now) and (cur or {}).get("run_id") == run_id:
                    renewed = {
                        "locked": True,
                        "slot_id": sid,
                        "pool": pool,
                        "slot_index": idx,
                        "pool_capacity": cap,
                        "run_id": run_id,
                        "gpu_tier": gpu_tier,
                        "cu_budget_limit": float(cu_budget_limit),
                        "acquired_at": float((cur or {}).get("acquired_at", now)),
                        "expires_at": expires_at,
                    }
                    locks_col[sid] = renewed
                    return True, copy.deepcopy(renewed)

            if _is_active_lock(legacy_cur, now) and (legacy_cur or {}).get("run_id") == run_id:
                renewed_legacy = {
                    **copy.deepcopy(legacy_cur or {}),
                    "locked": True,
                    "slot_id": LEGACY_SINGLE_SLOT_DOC_ID,
                    "pool": pool,
                    "run_id": run_id,
                    "gpu_tier": gpu_tier,
                    "cu_budget_limit": float(cu_budget_limit),
                    "expires_at": expires_at,
                }
                locks_col[LEGACY_SINGLE_SLOT_DOC_ID] = renewed_legacy
                return True, copy.deepcopy(renewed_legacy)

            # 2. Count active slots in target pool (including any in-flight legacy lock in same pool).
            active_indices = set()
            active_holders: List[Dict[str, Any]] = []
            for idx, sid in enumerate(slot_ids):
                cur = locks_col.get(sid)
                if _is_active_lock(cur, now) and cur is not None:
                    active_indices.add(idx)
                    active_holders.append(copy.deepcopy(cur))

            legacy_occupied = 0
            if _is_active_lock(legacy_cur, now) and legacy_cur is not None:
                leg_pool = gpu_tier_to_pool(str(legacy_cur.get("gpu_tier", "T4")))
                if leg_pool == pool:
                    legacy_occupied = 1
                    active_holders.append(copy.deepcopy(legacy_cur))

            if len(active_indices) + legacy_occupied >= cap:
                return (
                    False,
                    {
                        "locked": True,
                        "pool": pool,
                        "pool_capacity": cap,
                        "active_in_pool": len(active_indices) + legacy_occupied,
                        "holders": active_holders,
                    },
                )

            # 3. Claim lowest free shard index in pool.
            chosen_idx = next(i for i in range(cap) if i not in active_indices)
            chosen_sid = _slot_doc_id(pool, chosen_idx)
            new_lock = {
                "locked": True,
                "slot_id": chosen_sid,
                "pool": pool,
                "slot_index": chosen_idx,
                "pool_capacity": cap,
                "run_id": run_id,
                "gpu_tier": gpu_tier,
                "cu_budget_limit": float(cu_budget_limit),
                "acquired_at": now,
                "expires_at": expires_at,
            }
            locks_col[chosen_sid] = new_lock
            return True, copy.deepcopy(new_lock)

    def release_gpu_lock(
        self,
        run_id: Optional[str] = None,
        *,
        force: bool = False,
        slot_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        released_slots: List[str] = []
        with self._lock:
            locks_col = self._cols.setdefault("locks", {})

            # Pass 1: release any slot explicitly owned by run_id (or all if run_id is None and force=True).
            for did in self.all_lock_doc_ids():
                cur = locks_col.get(did)
                if not cur or not cur.get("locked"):
                    continue
                if (run_id is not None and cur.get("run_id") == run_id) or (
                    run_id is None and (force or slot_id == did)
                ):
                    locks_col[did] = {
                        "locked": False,
                        "slot_id": did,
                        "run_id": None,
                        "last_released_run_id": cur.get("run_id"),
                        "released_at": now,
                    }
                    released_slots.append(did)

            # Pass 2: if force=True and slot_id was explicitly provided (and nothing matched run_id yet),
            # force-clear ONLY that targeted slot without disturbing sibling slots.
            if force and not released_slots and slot_id:
                cur = locks_col.get(slot_id)
                if cur and cur.get("locked"):
                    locks_col[slot_id] = {
                        "locked": False,
                        "slot_id": slot_id,
                        "run_id": None,
                        "last_released_run_id": cur.get("run_id"),
                        "released_at": now,
                    }
                    released_slots.append(slot_id)

        summary = self.get_gpu_lock()
        summary["released_slots"] = released_slots
        summary["released_at"] = now if released_slots else None
        return summary


class FirestoreStateStore(BaseStateStore):
    """Cloud Firestore Native state store with transactional sharded GPU pool locks."""

    def __init__(
        self,
        project: str,
        pool_capacities: Optional[Dict[str, int]] = None,
    ) -> None:
        super().__init__(pool_capacities=pool_capacities)
        from google.cloud import firestore  # type: ignore

        self._firestore = firestore
        self._client = firestore.Client(project=project)

    def put_doc(self, collection: str, doc_id: str, data: Dict[str, Any]) -> None:
        self._client.collection(collection).document(doc_id).set(data)

    def get_doc(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        snap = self._client.collection(collection).document(doc_id).get()
        return snap.to_dict() if snap.exists else None

    def update_doc(self, collection: str, doc_id: str, updates: Dict[str, Any]) -> None:
        self._client.collection(collection).document(doc_id).set(updates, merge=True)

    def delete_doc(self, collection: str, doc_id: str) -> None:
        self._client.collection(collection).document(doc_id).delete()

    def consume_doc(self, collection: str, doc_id: str) -> Optional[Dict[str, Any]]:
        doc_ref = self._client.collection(collection).document(doc_id)

        @self._firestore.transactional
        def _txn(transaction: Any) -> Optional[Dict[str, Any]]:
            snap = doc_ref.get(transaction=transaction)
            if not snap.exists:
                return None
            data = snap.to_dict()
            transaction.delete(doc_ref)
            return data

        return _txn(self._client.transaction())

    def list_docs(
        self,
        collection: str,
        *,
        limit: int = 20,
        order_by: Optional[str] = None,
        descending: bool = True,
    ) -> List[Dict[str, Any]]:
        query = self._client.collection(collection)
        if order_by:
            direction = (
                self._firestore.Query.DESCENDING
                if descending
                else self._firestore.Query.ASCENDING
            )
            query = query.order_by(order_by, direction=direction)
        query = query.limit(limit)
        return [snap.to_dict() for snap in query.stream()]

    def get_gpu_lock(self) -> Dict[str, Any]:
        now = time.time()
        locks_col = self._client.collection("locks")
        refs = [locks_col.document(did) for did in self.all_lock_doc_ids()]
        raw_docs: Dict[str, Optional[Dict[str, Any]]] = {}
        for snap in self._client.get_all(refs):
            raw_docs[snap.id] = snap.to_dict() if snap.exists else None
        return _summarize_sharded_locks(self.pool_capacities, raw_docs, now)

    def acquire_gpu_lock(
        self,
        run_id: str,
        *,
        gpu_tier: str,
        cu_budget_limit: float,
        max_wall_s: int,
    ) -> Tuple[bool, Dict[str, Any]]:
        now = time.time()
        pool = gpu_tier_to_pool(gpu_tier)
        cap = max(1, int(self.pool_capacities.get(pool, 1)))
        slot_ids = self.pool_slot_doc_ids(pool)
        expires_at = now + max(int(max_wall_s), 60) + 600

        locks_col = self._client.collection("locks")
        slot_refs = [(idx, sid, locks_col.document(sid)) for idx, sid in enumerate(slot_ids)]
        legacy_ref = locks_col.document(LEGACY_SINGLE_SLOT_DOC_ID)

        @self._firestore.transactional
        def _txn(transaction: Any) -> Tuple[bool, Dict[str, Any]]:
            # Strictly perform ALL reads before any transactional writes.
            shard_docs: List[Tuple[int, str, Any, Optional[Dict[str, Any]]]] = []
            for idx, sid, ref in slot_refs:
                snap = ref.get(transaction=transaction)
                shard_docs.append((idx, sid, ref, snap.to_dict() if snap.exists else None))

            leg_snap = legacy_ref.get(transaction=transaction)
            legacy_cur = leg_snap.to_dict() if leg_snap.exists else None

            # 1. Idempotent re-acquire if run_id already holds a shard or legacy slot.
            for idx, sid, ref, cur in shard_docs:
                if _is_active_lock(cur, now) and (cur or {}).get("run_id") == run_id:
                    renewed = {
                        "locked": True,
                        "slot_id": sid,
                        "pool": pool,
                        "slot_index": idx,
                        "pool_capacity": cap,
                        "run_id": run_id,
                        "gpu_tier": gpu_tier,
                        "cu_budget_limit": float(cu_budget_limit),
                        "acquired_at": float((cur or {}).get("acquired_at", now)),
                        "expires_at": expires_at,
                    }
                    transaction.set(ref, renewed)
                    return True, renewed

            if _is_active_lock(legacy_cur, now) and (legacy_cur or {}).get("run_id") == run_id:
                renewed_legacy = {
                    **(legacy_cur or {}),
                    "locked": True,
                    "slot_id": LEGACY_SINGLE_SLOT_DOC_ID,
                    "pool": pool,
                    "run_id": run_id,
                    "gpu_tier": gpu_tier,
                    "cu_budget_limit": float(cu_budget_limit),
                    "expires_at": expires_at,
                }
                transaction.set(legacy_ref, renewed_legacy)
                return True, renewed_legacy

            # 2. Count active unexpired slots in pool (+ any active legacy lock in same pool).
            active_indices = set()
            active_holders: List[Dict[str, Any]] = []
            for idx, _sid, _ref, cur in shard_docs:
                if _is_active_lock(cur, now) and cur is not None:
                    active_indices.add(idx)
                    active_holders.append(cur)

            legacy_occupied = 0
            if _is_active_lock(legacy_cur, now) and legacy_cur is not None:
                leg_pool = gpu_tier_to_pool(str(legacy_cur.get("gpu_tier", "T4")))
                if leg_pool == pool:
                    legacy_occupied = 1
                    active_holders.append(legacy_cur)

            if len(active_indices) + legacy_occupied >= cap:
                return (
                    False,
                    {
                        "locked": True,
                        "pool": pool,
                        "pool_capacity": cap,
                        "active_in_pool": len(active_indices) + legacy_occupied,
                        "holders": active_holders,
                    },
                )

            # 3. Claim lowest free shard in pool.
            chosen_idx, chosen_sid, chosen_ref, _ = next(
                item for item in shard_docs if item[0] not in active_indices
            )
            new_lock = {
                "locked": True,
                "slot_id": chosen_sid,
                "pool": pool,
                "slot_index": chosen_idx,
                "pool_capacity": cap,
                "run_id": run_id,
                "gpu_tier": gpu_tier,
                "cu_budget_limit": float(cu_budget_limit),
                "acquired_at": now,
                "expires_at": expires_at,
            }
            transaction.set(chosen_ref, new_lock)
            return True, new_lock

        return _txn(self._client.transaction())

    def release_gpu_lock(
        self,
        run_id: Optional[str] = None,
        *,
        force: bool = False,
        slot_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        now = time.time()
        locks_col = self._client.collection("locks")
        doc_ids = self.all_lock_doc_ids()
        refs = [(did, locks_col.document(did)) for did in doc_ids]

        @self._firestore.transactional
        def _txn(transaction: Any) -> List[str]:
            snaps: List[Tuple[str, Any, Optional[Dict[str, Any]]]] = []
            for did, ref in refs:
                snap = ref.get(transaction=transaction)
                snaps.append((did, ref, snap.to_dict() if snap.exists else None))

            released: List[str] = []
            for did, ref, cur in snaps:
                if not cur or not cur.get("locked"):
                    continue
                if (run_id is not None and cur.get("run_id") == run_id) or (
                    run_id is None and (force or slot_id == did)
                ):
                    transaction.set(
                        ref,
                        {
                            "locked": False,
                            "slot_id": did,
                            "run_id": None,
                            "last_released_run_id": cur.get("run_id"),
                            "released_at": now,
                        },
                    )
                    released.append(did)

            if force and not released and slot_id:
                for did, ref, cur in snaps:
                    if did == slot_id and cur and cur.get("locked"):
                        transaction.set(
                            ref,
                            {
                                "locked": False,
                                "slot_id": did,
                                "run_id": None,
                                "last_released_run_id": cur.get("run_id"),
                                "released_at": now,
                            },
                        )
                        released.append(did)
            return released

        released_slots = _txn(self._client.transaction())
        summary = self.get_gpu_lock()
        summary["released_slots"] = released_slots
        summary["released_at"] = now if released_slots else None
        return summary


def create_state_store(
    backend: str,
    gcp_project: str,
    pool_capacities: Optional[Dict[str, int]] = None,
) -> BaseStateStore:
    if backend == "memory":
        return MemoryStateStore(pool_capacities=pool_capacities)
    return FirestoreStateStore(project=gcp_project, pool_capacities=pool_capacities)

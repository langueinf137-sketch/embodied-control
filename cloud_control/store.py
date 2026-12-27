"""State store abstraction backed by Cloud Firestore Native (with in-memory backend for tests)."""

from __future__ import annotations

import copy
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


class BaseStateStore:
    """Abstract persistent state interface for OAuth, runs, GPU lock, audits, and ledger."""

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
        """Atomically acquire the single active GPU slot lock."""
        raise NotImplementedError

    def release_gpu_lock(self, run_id: Optional[str] = None, *, force: bool = False) -> Dict[str, Any]:
        """Release the GPU lock if held by run_id (or always when force=True)."""
        raise NotImplementedError

    def get_gpu_lock(self) -> Dict[str, Any]:
        raise NotImplementedError


class MemoryStateStore(BaseStateStore):
    """Thread-safe in-memory state store for deterministic unit testing."""

    def __init__(self) -> None:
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
        doc = self.get_doc("locks", "gpu_slot")
        return doc or {"locked": False, "run_id": None}

    def acquire_gpu_lock(
        self,
        run_id: str,
        *,
        gpu_tier: str,
        cu_budget_limit: float,
        max_wall_s: int,
    ) -> Tuple[bool, Dict[str, Any]]:
        now = time.time()
        with self._lock:
            cur = self._cols.setdefault("locks", {}).get("gpu_slot")
            if cur and cur.get("locked"):
                expires_at = float(cur.get("expires_at", 0) or 0)
                if expires_at > now and cur.get("run_id") != run_id:
                    return False, copy.deepcopy(cur)
            new_lock = {
                "locked": True,
                "run_id": run_id,
                "gpu_tier": gpu_tier,
                "cu_budget_limit": float(cu_budget_limit),
                "acquired_at": now,
                "expires_at": now + max(int(max_wall_s), 60) + 600,
            }
            self._cols["locks"]["gpu_slot"] = new_lock
            return True, copy.deepcopy(new_lock)

    def release_gpu_lock(self, run_id: Optional[str] = None, *, force: bool = False) -> Dict[str, Any]:
        with self._lock:
            cur = self._cols.setdefault("locks", {}).get("gpu_slot")
            if not cur or not cur.get("locked"):
                return {"locked": False, "run_id": None}
            if force or run_id is None or cur.get("run_id") == run_id:
                cleared = {
                    "locked": False,
                    "run_id": None,
                    "last_released_run_id": cur.get("run_id"),
                    "released_at": time.time(),
                }
                self._cols["locks"]["gpu_slot"] = cleared
                return copy.deepcopy(cleared)
            return copy.deepcopy(cur)


class FirestoreStateStore(BaseStateStore):
    """Cloud Firestore Native state store with transactional GPU lock."""

    def __init__(self, project: str) -> None:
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
        doc = self.get_doc("locks", "gpu_slot")
        return doc or {"locked": False, "run_id": None}

    def acquire_gpu_lock(
        self,
        run_id: str,
        *,
        gpu_tier: str,
        cu_budget_limit: float,
        max_wall_s: int,
    ) -> Tuple[bool, Dict[str, Any]]:
        doc_ref = self._client.collection("locks").document("gpu_slot")
        now = time.time()

        @self._firestore.transactional
        def _txn(transaction: Any) -> Tuple[bool, Dict[str, Any]]:
            snap = doc_ref.get(transaction=transaction)
            if snap.exists:
                cur = snap.to_dict() or {}
                if cur.get("locked"):
                    expires_at = float(cur.get("expires_at", 0) or 0)
                    if expires_at > now and cur.get("run_id") != run_id:
                        return False, cur
            new_lock = {
                "locked": True,
                "run_id": run_id,
                "gpu_tier": gpu_tier,
                "cu_budget_limit": float(cu_budget_limit),
                "acquired_at": now,
                "expires_at": now + max(int(max_wall_s), 60) + 600,
            }
            transaction.set(doc_ref, new_lock)
            return True, new_lock

        return _txn(self._client.transaction())

    def release_gpu_lock(self, run_id: Optional[str] = None, *, force: bool = False) -> Dict[str, Any]:
        doc_ref = self._client.collection("locks").document("gpu_slot")

        @self._firestore.transactional
        def _txn(transaction: Any) -> Dict[str, Any]:
            snap = doc_ref.get(transaction=transaction)
            if not snap.exists:
                return {"locked": False, "run_id": None}
            cur = snap.to_dict() or {}
            if not cur.get("locked"):
                return cur
            if force or run_id is None or cur.get("run_id") == run_id:
                cleared = {
                    "locked": False,
                    "run_id": None,
                    "last_released_run_id": cur.get("run_id"),
                    "released_at": time.time(),
                }
                transaction.set(doc_ref, cleared)
                return cleared
            return cur

        return _txn(self._client.transaction())


def create_state_store(backend: str, gcp_project: str) -> BaseStateStore:
    if backend == "memory":
        return MemoryStateStore()
    return FirestoreStateStore(project=gcp_project)

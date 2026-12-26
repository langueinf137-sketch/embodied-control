#!/usr/bin/env python3
"""Dual-Protocol Msgpack RPC Serialization for Stack B (S2+S1 <-> S0 over emb-net).

Supports both industry-standard decoupled transports:
  - ZMQ REQ/REP (`groot-wbc-zmq-v1` on tcp://s2s1:5565, aligned with GR00T-WholeBodyControl/SONIC)
  - WebSocket binary (`openpi-s2s1-ws-v1` on ws://s2s1:8010)
"""

from __future__ import annotations

from typing import Any

import msgpack
import numpy as np

PROTOCOL_WBC_ZMQ = "groot-wbc-zmq-v1"
PROTOCOL_WBC_WS = "openpi-s2s1-ws-v1"


def _encode_obj(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return {
            "__ndarray__": True,
            "dtype": str(obj.dtype),
            "shape": list(obj.shape),
            "data": obj.tobytes(),
        }
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _encode_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_encode_obj(v) for v in obj]
    return obj


def _decode_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        if obj.get("__ndarray__"):
            arr = np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"]))
            return arr.reshape(obj["shape"]).copy()
        return {k: _decode_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_obj(v) for v in obj]
    return obj


def pack_msg(payload: Any) -> bytes:
    return msgpack.packb(_encode_obj(payload), use_bin_type=True)


def unpack_msg(raw: bytes) -> Any:
    return _decode_obj(msgpack.unpackb(raw, raw=False))

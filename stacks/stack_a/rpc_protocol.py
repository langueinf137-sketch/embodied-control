#!/usr/bin/env python3
"""Standard Dual-Protocol RPC Wire Contract for Stack A (Phase 1 -> Phase 2 zero-diff swap).

Supports both standard embodied VLA server contracts over Docker bridge `emb-net`:
1. openpi-compatible WebSocket binary msgpack RPC (`ws://policy:8000`)
   - Initial server metadata handshake on connect (mirrors openpi-client WebsocketClientPolicy).
   - Binary msgpack request/response frames with typed ndarray payloads.
2. GR00T N1.7-compatible ZMQ REQ/REP msgpack RPC (`tcp://policy:5555`)
   - Mirrors gr00t.eval.service.RobotInferenceServer endpoints:
     `ping`, `get_modality_config`, `reset`, `get_action`.
"""

from __future__ import annotations

from typing import Any, Dict

import msgpack
import numpy as np


PROTOCOL_OPENPI_WS = "openpi-ws-v1"
PROTOCOL_GROOT_ZMQ = "groot-n17-zmq-v1"


def encode_ndarray(arr: np.ndarray) -> Dict[str, Any]:
    c_arr = np.ascontiguousarray(arr)
    return {
        "__ndarray__": True,
        "dtype": str(c_arr.dtype),
        "shape": list(c_arr.shape),
        "data": c_arr.tobytes(),
    }


def decode_ndarray(obj: Any) -> Any:
    if isinstance(obj, dict) and obj.get("__ndarray__"):
        return np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(obj["shape"]).copy()
    return obj


def _pack_hook(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return encode_ndarray(obj)
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    raise TypeError(f"Unsupported msgpack type: {type(obj)}")


def _unpack_hook(obj: Any) -> Any:
    if isinstance(obj, dict) and obj.get("__ndarray__"):
        return decode_ndarray(obj)
    return obj


def pack_msg(payload: Dict[str, Any]) -> bytes:
    return msgpack.packb(payload, default=_pack_hook, use_bin_type=True)


def unpack_msg(raw: bytes) -> Dict[str, Any]:
    return msgpack.unpackb(raw, object_hook=_unpack_hook, raw=False)

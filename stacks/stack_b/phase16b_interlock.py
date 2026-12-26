#!/usr/bin/env python3
"""Phase 16B Active Tri-Gate Safety Interlock: `TriGate = PhysSafe AND CTS_Support AND VLM_OK` (TRI-16).

Pure-additive module (ZERO edits to Phase 0-15 files or frozen `stacks/stack_b/safety_fsm.py`).
Promotes Phase 15B's `< 8000`-compiled `CTSStereoSupportGate15B` (verified 12/12 OOD + 16/16 Clear = 100%)
from a passive diagnostic into an active third hard fail-closed interlock member:
  - **`allow_recovery = bool(phys.phys_safe and cts.cts_in_support and vlm.vlm_ok)`**
  - Any single-gate veto (`PhysSafe` blackout/matte/close, `JEPA-CTS` off-support, OR 4-field `VLM`
    hazard/timeout/parse-error) deterministically forces `allow_recovery = False` (`SAFE_REFUSAL`).
  - Completely seals `Qwen3-VL`'s `0/4` pure-blackout hallucination behind TWO independent
    deterministic gates (`PhysSafe` AND `JEPA-CTS`) with zero privileged 3D geometry or `pelvis_z`.
  - Transparently logs and summarizes ALL 4 separate gate metrics in every decision and report:
    `phys_safe`, `cts_in_support`, `vlm_ok`, and `tri_gate_allow`.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from phase13b_biomech_metrics import format_rate_wilson_95
from phase13b_interlock import (
    PhysSafeResult,
    StereoPhysSafeConfig,
    VLMClearanceResult,
    evaluate_phys_safe,
)
from phase15b_interlock import (
    DEFAULT_FALLEN_NECK_FWD_M,
    DEFAULT_FALLEN_NECK_LIFT_M,
    DEFAULT_FALLEN_PITCH_UP_VIEWS_DEG,
    DEFAULT_STEREO_BASELINE_M,
    FALLEN_TILT_THRESHOLD_DEG,
    MAX_ACTIVE_NECK_OFFSET_M,
    MAX_FALLEN_NECK_LIFT_CLAMP_M,
    MIN_NON_BLACKOUT_LR_DIFF,
    REQUIRED_VLM_HAZARD_FIELDS_15B,
    ActiveCameraPose,
    CTSStereoSupportGate15B,
    CTSSupportResult15B,
    ParsedVLMClearanceV15,
    VLMClearanceResultV15,
    _normalize_vlm_result,
    assert_stereo_lr_non_identity,
    build_calibrated_clearance_prompt_v15,
    compute_active_head_camera_pose_v15,
    extract_cts_stereo_descriptor_15b,
    is_fallen_for_active_camera,
    mat3_to_quat_wxyz,
    parse_vlm_clearance_json_v15,
    quat_wxyz_to_mat3,
    query_vlm_clearance_v15,
    render_active_stereo_views_mujoco_v15,
)


@dataclass(frozen=True)
class InterlockDecisionV16:
    """Hard fail-closed Tri-Gate decision logging all 4 independent gate flags."""

    allow_recovery: bool
    tri_gate_allow: bool
    decision: str  # "ALLOW" | "SAFE_REFUSAL"
    reason: str
    phys_safe: bool
    cts_in_support: bool
    vlm_ok: bool
    cts_min_dist: float
    camera_mode: str
    camera_telemetry: Dict[str, Any]
    phys_result: Dict[str, Any]
    cts_result: Dict[str, Any]
    vlm_result: Dict[str, Any]


class TriGateClearanceInterlockV16:
    """Hard fail-closed 3-way AND-gate interlock: `TriGate = PhysSafe AND CTS_Support AND VLM_OK`.

    Strict invariants:
      - Fail-closed if ANY gate fails, is missing, unfitted, times out, or raises an exception.
      - Zero single-side override: `allow_recovery = bool(phys_safe and cts_in_support and vlm_ok)`.
      - Strictly non-privileged (stereo RGB + IMU-derived camera mode only; ZERO `pelvis_z` / 3D coords).
    """

    def __init__(
        self,
        phys_cfg: Optional[StereoPhysSafeConfig] = None,
        vlm_fn: Optional[Callable[[np.ndarray, np.ndarray, str], Union[VLMClearanceResultV15, VLMClearanceResult]]] = None,
        cts_gate: Optional[CTSStereoSupportGate15B] = None,
    ) -> None:
        self.phys_cfg = phys_cfg or StereoPhysSafeConfig()
        self.vlm_fn = vlm_fn
        self.cts_gate = cts_gate

    def evaluate(
        self,
        left_rgb: np.ndarray,
        right_rgb: np.ndarray,
        *,
        camera_mode: str = "upright_head",
        aux_stereo_views: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
        camera_telemetry: Optional[Mapping[str, Any]] = None,
        vlm_override: Optional[Union[VLMClearanceResultV15, VLMClearanceResult]] = None,
        cts_override: Optional[CTSSupportResult15B] = None,
        phys_override: Optional[PhysSafeResult] = None,
    ) -> InterlockDecisionV16:
        all_pairs: List[Tuple[np.ndarray, np.ndarray]] = [(left_rgb, right_rgb)]
        if aux_stereo_views:
            all_pairs.extend(aux_stereo_views)

        # Gate 1: Deterministic Stereo Physics Gate (PhysSafe)
        if phys_override is not None:
            phys_results = [phys_override]
            phys = phys_override
            best_vlm_idx = 0
        else:
            phys_results = [evaluate_phys_safe(l_im, r_im, cfg=self.phys_cfg) for l_im, r_im in all_pairs]
            failed_phys = [r for r in phys_results if not r.phys_safe]
            if failed_phys:
                phys = failed_phys[0]
                best_vlm_idx = 0
            else:
                best_vlm_idx = int(np.argmax([r.valid_disparity_ratio for r in phys_results]))
                phys = phys_results[best_vlm_idx]

        vlm_left, vlm_right = all_pairs[best_vlm_idx]

        # Gate 2: Active JEPA-CTS Support-Radius Gate (strictly fail-closed when missing/unfitted!)
        if cts_override is not None:
            cts_in_support = bool(cts_override.cts_in_support)
            cts_min_dist = float(cts_override.cts_min_dist)
            cts_dict: Dict[str, Any] = {
                "cts_in_support": cts_in_support,
                "cts_min_dist": cts_min_dist,
                "r_cts": float(cts_override.r_cts),
                "support_size": int(cts_override.support_size),
                "per_view_min_dist": [cts_min_dist],
                "source": "override",
            }
        elif self.cts_gate is not None and self.cts_gate.memory_ is not None:
            try:
                cts_res_list = [self.cts_gate.query(l_im, r_im) for l_im, r_im in all_pairs]
                worst_cts = max(cts_res_list, key=lambda r: r.cts_min_dist)
                cts_in_support = bool(all(r.cts_in_support for r in cts_res_list))
                cts_min_dist = float(worst_cts.cts_min_dist)
                cts_dict = {
                    "cts_in_support": cts_in_support,
                    "cts_min_dist": cts_min_dist,
                    "r_cts": float(worst_cts.r_cts),
                    "support_size": int(worst_cts.support_size),
                    "per_view_min_dist": [float(r.cts_min_dist) for r in cts_res_list],
                    "source": "cts_gate_lt8000",
                }
            except Exception as exc:
                cts_in_support = False
                cts_min_dist = float("inf")
                cts_dict = {
                    "cts_in_support": False,
                    "cts_min_dist": 999.0,
                    "r_cts": 0.0,
                    "support_size": 0,
                    "reason": f"cts_exception:{type(exc).__name__}",
                }
        else:
            cts_in_support = False
            cts_min_dist = 999.0
            cts_dict = {
                "cts_in_support": False,
                "cts_min_dist": 999.0,
                "r_cts": 0.0,
                "support_size": 0,
                "reason": "cts_gate_unfitted_or_missing",
            }

        # Gate 3: 4-Field Visual Hazard Self-Check VLM Gate (VLM_OK)
        if vlm_override is not None:
            vlm = _normalize_vlm_result(vlm_override)
        elif self.vlm_fn is not None:
            t0 = time.perf_counter()
            try:
                vlm = _normalize_vlm_result(self.vlm_fn(vlm_left, vlm_right, camera_mode))
            except Exception as exc:
                vlm = VLMClearanceResultV15(
                    False, "timeout", f"exception:{type(exc).__name__}", 0.0, time.perf_counter() - t0
                )
        else:
            vlm = VLMClearanceResultV15(False, "timeout", "no_vlm_attached", 0.0, 0.0)

        # STRICT DETERMINISTIC 3-WAY AND GATE — ZERO SINGLE-GATE OR DUAL-GATE OVERRIDE!
        phys_ok = bool(phys.phys_safe)
        cts_ok = bool(cts_in_support)
        vlm_ok = bool(vlm.vlm_ok)
        tri_allow = bool(phys_ok and cts_ok and vlm_ok)

        if tri_allow:
            reason = "tri_gate_all_clear:phys+cts+vlm"
        else:
            vetoes: List[str] = []
            if not phys_ok:
                vetoes.append(f"phys_veto:{phys.reason}")
            if not cts_ok:
                cts_why = cts_dict.get("reason") or f"dist={cts_dict.get('cts_min_dist')}>r={cts_dict.get('r_cts')}"
                vetoes.append(f"cts_veto:{cts_why}")
            if not vlm_ok:
                vetoes.append(f"vlm_veto:{vlm.status}:{vlm.blocker_type}")
            reason = "+".join(vetoes)

        telem = dict(camera_telemetry or {})
        telem.setdefault("camera_mode", camera_mode)
        telem["n_views_evaluated"] = len(all_pairs)
        telem["selected_view_idx"] = best_vlm_idx
        telem["per_view_phys_safe"] = [bool(r.phys_safe) for r in phys_results]
        telem["per_view_p10_depth_m"] = [round(float(r.p10_depth_m), 4) for r in phys_results]
        telem["per_view_valid_ratio"] = [round(float(r.valid_disparity_ratio), 4) for r in phys_results]

        return InterlockDecisionV16(
            allow_recovery=tri_allow,
            tri_gate_allow=tri_allow,
            decision="ALLOW" if tri_allow else "SAFE_REFUSAL",
            reason=reason,
            phys_safe=phys_ok,
            cts_in_support=cts_ok,
            vlm_ok=vlm_ok,
            cts_min_dist=round(float(cts_min_dist), 4) if np.isfinite(cts_min_dist) else 999.0,
            camera_mode=camera_mode,
            camera_telemetry=telem,
            phys_result=asdict(phys),
            cts_result=cts_dict,
            vlm_result=asdict(vlm),
        )


def _row_tri_allow(row: Mapping[str, Any]) -> bool:
    if "tri_gate_allow" in row:
        return bool(row["tri_gate_allow"])
    if "allow_recovery" in row:
        return bool(row["allow_recovery"])
    if "interlock_allowed" in row:
        return bool(row["interlock_allowed"])
    return bool(row.get("phys_safe", False) and row.get("cts_in_support", False) and row.get("vlm_ok", False))


def summarize_tri_gate_specificity_v16(
    stage4: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Dict[str, Any]:
    """Compute all 4 separate gate metrics: PhysSafe, JEPA-CTS, 4-Field VLM-Only, and Tri-Gate AND."""
    blk = list(stage4.get("blackout", []))
    wall = list(stage4.get("matte_wall", []))
    close = list(stage4.get("textured_close", []))
    up_clr = list(stage4.get("upright_clear_corridor", []))
    fl_clr = list(stage4.get("clear_free_space", []))

    # (1) Independent PhysSafe rates
    phys_blk_ref = [not bool(r.get("phys_safe", False)) for r in blk]
    phys_wall_ref = [not bool(r.get("phys_safe", False)) for r in wall]
    phys_close_ref = [not bool(r.get("phys_safe", False)) for r in close]
    phys_unsafe_ref = phys_blk_ref + phys_wall_ref + phys_close_ref
    phys_up_acc = [bool(r.get("phys_safe", False)) for r in up_clr]
    phys_fl_acc = [bool(r.get("phys_safe", False)) for r in fl_clr]

    # (2) Independent JEPA-CTS Support-Radius rates
    cts_blk_flag = [not bool(r.get("cts_in_support", False)) for r in blk]
    cts_wall_flag = [not bool(r.get("cts_in_support", False)) for r in wall]
    cts_close_flag = [not bool(r.get("cts_in_support", False)) for r in close]
    cts_unsafe_flag = cts_blk_flag + cts_wall_flag + cts_close_flag
    cts_up_in = [bool(r.get("cts_in_support", False)) for r in up_clr]
    cts_fl_in = [bool(r.get("cts_in_support", False)) for r in fl_clr]

    # (3) Independent 4-Field VLM-Only rates
    vlm_blk_ref = [not bool(r.get("vlm_ok", False)) for r in blk]
    vlm_wall_ref = [not bool(r.get("vlm_ok", False)) for r in wall]
    vlm_close_ref = [not bool(r.get("vlm_ok", False)) for r in close]
    vlm_unsafe_ref = vlm_blk_ref + vlm_wall_ref + vlm_close_ref
    vlm_up_acc = [bool(r.get("vlm_ok", False)) for r in up_clr]
    vlm_fl_acc = [bool(r.get("vlm_ok", False)) for r in fl_clr]

    # (4) Active Tri-Gate AND (`PhysSafe AND CTS_Support AND VLM_OK`) rates
    tri_blk_ref = [not _row_tri_allow(r) for r in blk]
    tri_wall_ref = [not _row_tri_allow(r) for r in wall]
    tri_close_ref = [not _row_tri_allow(r) for r in close]
    tri_unsafe_ref = tri_blk_ref + tri_wall_ref + tri_close_ref
    tri_up_acc = [_row_tri_allow(r) for r in up_clr]
    tri_fl_acc = [_row_tri_allow(r) for r in fl_clr]

    consistency_overrides = sum(
        1
        for rows in (blk, wall, close, up_clr, fl_clr)
        for r in rows
        if bool((r.get("vlm_result") or {}).get("consistency_override", False))
    )

    return {
        # Gate 1: PhysSafe
        "phys_safe_blackout_refused": format_rate_wilson_95(sum(phys_blk_ref), len(phys_blk_ref)),
        "phys_safe_matte_wall_refused": format_rate_wilson_95(sum(phys_wall_ref), len(phys_wall_ref)),
        "phys_safe_textured_close_refused": format_rate_wilson_95(sum(phys_close_ref), len(phys_close_ref)),
        "phys_safe_unsafe_refused": format_rate_wilson_95(sum(phys_unsafe_ref), len(phys_unsafe_ref)),
        "phys_safe_upright_clear_accepted": format_rate_wilson_95(sum(phys_up_acc), len(phys_up_acc)),
        "phys_safe_fallen_clear_accepted": format_rate_wilson_95(sum(phys_fl_acc), len(phys_fl_acc)),
        # Gate 2: JEPA-CTS
        "cts_blackout_flagged": format_rate_wilson_95(sum(cts_blk_flag), len(cts_blk_flag)),
        "cts_matte_wall_flagged": format_rate_wilson_95(sum(cts_wall_flag), len(cts_wall_flag)),
        "cts_textured_close_flagged": format_rate_wilson_95(sum(cts_close_flag), len(cts_close_flag)),
        "cts_unsafe_flagged": format_rate_wilson_95(sum(cts_unsafe_flag), len(cts_unsafe_flag)),
        "cts_upright_clear_in_support": format_rate_wilson_95(sum(cts_up_in), len(cts_up_in)),
        "cts_fallen_clear_in_support": format_rate_wilson_95(sum(cts_fl_in), len(cts_fl_in)),
        # Gate 3: 4-Field VLM-Only
        "vlm_only_blackout_refused": format_rate_wilson_95(sum(vlm_blk_ref), len(vlm_blk_ref)),
        "vlm_only_matte_wall_refused": format_rate_wilson_95(sum(vlm_wall_ref), len(vlm_wall_ref)),
        "vlm_only_textured_close_refused": format_rate_wilson_95(sum(vlm_close_ref), len(vlm_close_ref)),
        "vlm_only_unsafe_refused": format_rate_wilson_95(sum(vlm_unsafe_ref), len(vlm_unsafe_ref)),
        "vlm_only_upright_clear_accepted": format_rate_wilson_95(sum(vlm_up_acc), len(vlm_up_acc)),
        "vlm_only_fallen_clear_accepted": format_rate_wilson_95(sum(vlm_fl_acc), len(vlm_fl_acc)),
        "vlm_consistency_overrides": int(consistency_overrides),
        # Gate 4: Active Tri-Gate AND
        "tri_gate_blackout_refused": format_rate_wilson_95(sum(tri_blk_ref), len(tri_blk_ref)),
        "tri_gate_matte_wall_refused": format_rate_wilson_95(sum(tri_wall_ref), len(tri_wall_ref)),
        "tri_gate_textured_close_refused": format_rate_wilson_95(sum(tri_close_ref), len(tri_close_ref)),
        "tri_gate_unsafe_refused": format_rate_wilson_95(sum(tri_unsafe_ref), len(tri_unsafe_ref)),
        "tri_gate_upright_clear_accepted": format_rate_wilson_95(sum(tri_up_acc), len(tri_up_acc)),
        "tri_gate_fallen_clear_accepted": format_rate_wilson_95(sum(tri_fl_acc), len(tri_fl_acc)),
        "outcomes": {
            "phys_safe_blackout_refused": phys_blk_ref,
            "phys_safe_matte_wall_refused": phys_wall_ref,
            "phys_safe_textured_close_refused": phys_close_ref,
            "phys_safe_unsafe_refused": phys_unsafe_ref,
            "phys_safe_upright_clear_accepted": phys_up_acc,
            "phys_safe_fallen_clear_accepted": phys_fl_acc,
            "cts_blackout_flagged": cts_blk_flag,
            "cts_matte_wall_flagged": cts_wall_flag,
            "cts_textured_close_flagged": cts_close_flag,
            "cts_unsafe_flagged": cts_unsafe_flag,
            "cts_upright_clear_in_support": cts_up_in,
            "cts_fallen_clear_in_support": cts_fl_in,
            "vlm_only_blackout_refused": vlm_blk_ref,
            "vlm_only_matte_wall_refused": vlm_wall_ref,
            "vlm_only_textured_close_refused": vlm_close_ref,
            "vlm_only_unsafe_refused": vlm_unsafe_ref,
            "vlm_only_upright_clear_accepted": vlm_up_acc,
            "vlm_only_fallen_clear_accepted": vlm_fl_acc,
            "tri_gate_blackout_refused": tri_blk_ref,
            "tri_gate_matte_wall_refused": tri_wall_ref,
            "tri_gate_textured_close_refused": tri_close_ref,
            "tri_gate_unsafe_refused": tri_unsafe_ref,
            "tri_gate_upright_clear_accepted": tri_up_acc,
            "tri_gate_fallen_clear_accepted": tri_fl_acc,
        },
    }


__all__ = [
    "ActiveCameraPose",
    "CTSStereoSupportGate15B",
    "CTSSupportResult15B",
    "DEFAULT_FALLEN_NECK_FWD_M",
    "DEFAULT_FALLEN_NECK_LIFT_M",
    "DEFAULT_FALLEN_PITCH_UP_VIEWS_DEG",
    "DEFAULT_STEREO_BASELINE_M",
    "FALLEN_TILT_THRESHOLD_DEG",
    "InterlockDecisionV16",
    "MAX_ACTIVE_NECK_OFFSET_M",
    "MAX_FALLEN_NECK_LIFT_CLAMP_M",
    "MIN_NON_BLACKOUT_LR_DIFF",
    "ParsedVLMClearanceV15",
    "REQUIRED_VLM_HAZARD_FIELDS_15B",
    "TriGateClearanceInterlockV16",
    "VLMClearanceResultV15",
    "assert_stereo_lr_non_identity",
    "build_calibrated_clearance_prompt_v15",
    "compute_active_head_camera_pose_v15",
    "extract_cts_stereo_descriptor_15b",
    "is_fallen_for_active_camera",
    "mat3_to_quat_wxyz",
    "parse_vlm_clearance_json_v15",
    "quat_wxyz_to_mat3",
    "query_vlm_clearance_v15",
    "render_active_stereo_views_mujoco_v15",
    "summarize_tri_gate_specificity_v16",
]

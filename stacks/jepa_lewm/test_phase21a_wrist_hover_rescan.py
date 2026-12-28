"""Wave 0 CPU unit tests for Phase 21A (D3a) 25 mm Hover Multi-Frame Consensus Rescan."""

from __future__ import annotations

import ast
import math
import pathlib

import numpy as np

from stacks.jepa_lewm.phase21a_wrist_hover_rescan import (
    BORE_INSERT_STEP_M_21A,
    POST_LATCH_RESIDUAL_GAIN_21A,
    PRE_LATCH_RESIDUAL_GAIN_21A,
    SPIRAL_OUTER_R_MAX_M_21A,
    SPIRAL_WALL_PRELOAD_M_21A,
    USES_PRIVILEGED_BORE_POSE_21A,
    MultiFrameHoverConsensusFilter21A,
    compute_hover_approach_pacing_21a,
    compute_two_stage_spiral_radius_cap_21a,
)


def test_d3a_zero_proprio_ast_and_strict_1p8mm_preload_constants() -> None:
    assert MultiFrameHoverConsensusFilter21A.USES_PROPRIO is False
    assert MultiFrameHoverConsensusFilter21A.USES_QVEL is False
    assert MultiFrameHoverConsensusFilter21A.USES_TCP_POS is False
    assert USES_PRIVILEGED_BORE_POSE_21A is False
    assert math.isclose(SPIRAL_WALL_PRELOAD_M_21A, 0.0018, abs_tol=1e-9)
    assert SPIRAL_OUTER_R_MAX_M_21A == 0.0160
    assert BORE_INSERT_STEP_M_21A >= 0.0135
    assert PRE_LATCH_RESIDUAL_GAIN_21A == 0.55
    assert POST_LATCH_RESIDUAL_GAIN_21A == 0.0

    mod_path = pathlib.Path("stacks/jepa_lewm/phase21a_wrist_hover_rescan.py")
    src = mod_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert ("dataclasses." + "replace") not in src

    forbidden = {"qpos", "qvel", "tcp_pos", "tcp_quat", "proprio", "proprio_18d", "joint_pos", "joint_vel"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "MultiFrameHoverConsensusFilter21A":
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef):
                    for sub in ast.walk(stmt):
                        if isinstance(sub, ast.Name) and sub.id.lower() in forbidden:
                            raise AssertionError(f"Forbidden proprio symbol {sub.id} in {node.name}.{stmt.name}")


def test_d3a_multiframe_hover_consensus_and_super_init_reset_order() -> None:
    rng = np.random.default_rng(7800)
    true_res = np.array([0.025, -0.004, 0.006, 0.0, -0.04, 0.01], dtype=np.float64)
    filt = MultiFrameHoverConsensusFilter21A()

    raw_errs: list[float] = []
    cons_errs: list[float] = []
    for k in range(5):
        noise = rng.normal(0.0, 0.0045, size=6)
        if k == 2:
            noise[1] += 0.018
        sample = true_res + noise
        cons, diag = filt.update_visual_6d(sample)
        raw_errs.append(float(np.linalg.norm(sample[1:3] - true_res[1:3])))
        cons_errs.append(float(np.linalg.norm(cons[1:3] - true_res[1:3])))

    assert filt.rescan_frames_fused == 5
    assert cons_errs[-1] < np.mean(raw_errs)
    assert diag["consensus_std_yz_mm"] < diag["raw_std_yz_mm"]

    paced, dwelled = compute_hover_approach_pacing_21a(
        true_res, dwell_ticks_used=1, consensus_std_yz_m=0.0035
    )
    assert dwelled is True
    assert abs(paced[0]) < abs(true_res[0])
    assert math.isclose(paced[1], true_res[1]) and math.isclose(paced[2], true_res[2])

    _, dwelled_done = compute_hover_approach_pacing_21a(
        true_res, dwell_ticks_used=4, consensus_std_yz_m=0.0035
    )
    assert dwelled_done is False
    assert math.isclose(compute_two_stage_spiral_radius_cap_21a(10), 0.0120)
    assert math.isclose(compute_two_stage_spiral_radius_cap_21a(80), 0.0160)

    eval_src = pathlib.Path("scripts/phase21a_peg_hover_rescan_val_eval.py").read_text(encoding="utf-8")
    ast.parse(eval_src)
    idx_filter = eval_src.index("self._hover_filter = MultiFrameHoverConsensusFilter21A()")
    idx_super = eval_src.index("super().__init__(*args, **kwargs)")
    assert idx_filter < idx_super, "_hover_filter must be assigned before super().__init__() invokes self.reset()!"

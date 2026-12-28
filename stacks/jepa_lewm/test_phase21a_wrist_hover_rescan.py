"""Wave 0 CPU unit tests for Phase 21A (D3a) 25 mm Hover Multi-Frame Consensus Rescan."""

from __future__ import annotations

import ast
import math
import pathlib
from typing import Any

import numpy as np

from stacks.jepa_lewm.phase21a_wrist_hover_rescan import (
    BORE_INSERT_STEP_M_21A,
    POST_LATCH_RESIDUAL_GAIN_21A,
    PRE_LATCH_RESIDUAL_GAIN_21A,
    SPIRAL_OUTER_R_MAX_M_21A,
    SPIRAL_WALL_PRELOAD_M_21A,
    USES_PRIVILEGED_BORE_POSE_21A,
    MultiFrameHoverConsensusFilter21A,
    apply_hover_consensus_and_pacing_to_output_21a,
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


def test_d3a_multiframe_hover_consensus_tuple_hook_and_super_init_reset_order() -> None:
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

    paced_f1, dwelled_f1 = compute_hover_approach_pacing_21a(
        true_res, dwell_ticks_used=0, consensus_std_yz_m=0.0, frames_in_window=1
    )
    assert dwelled_f1 is True
    assert abs(paced_f1[0]) < abs(true_res[0])
    assert math.isclose(paced_f1[1], true_res[1]) and math.isclose(paced_f1[2], true_res[2])

    _, dwelled_done = compute_hover_approach_pacing_21a(
        true_res, dwell_ticks_used=4, consensus_std_yz_m=0.0035, frames_in_window=5
    )
    assert dwelled_done is False
    assert math.isclose(compute_two_stage_spiral_radius_cap_21a(10), 0.0120)
    assert math.isclose(compute_two_stage_spiral_radius_cap_21a(80), 0.0160)

    filt2 = MultiFrameHoverConsensusFilter21A()
    kps_dummy = np.ones(32, dtype=np.float32)
    out_tup, in_hov, dw = apply_hover_consensus_and_pacing_to_output_21a(
        (true_res.copy(), kps_dummy), filt2, allow_dwell_pacing=True, dwell_ticks_used=0
    )
    assert isinstance(out_tup, tuple) and len(out_tup) == 2
    assert in_hov is True and dw is True
    assert abs(float(out_tup[0][0])) < abs(float(true_res[0]))
    assert np.array_equal(out_tup[1], kps_dummy)

    filt3 = MultiFrameHoverConsensusFilter21A()
    out_3_3, in_hov3, dw3 = apply_hover_consensus_and_pacing_to_output_21a(
        (true_res[:3].copy(), true_res[3:].copy(), kps_dummy), filt3, allow_dwell_pacing=True, dwell_ticks_used=0
    )
    assert isinstance(out_3_3, tuple) and len(out_3_3) == 3
    assert in_hov3 is True and dw3 is True
    assert abs(float(out_3_3[0][0])) < abs(float(true_res[0]))

    eval_src = pathlib.Path("scripts/phase21a_peg_hover_rescan_val_eval.py").read_text(encoding="utf-8")
    ast.parse(eval_src)
    idx_filter = eval_src.index("self._hover_filter = MultiFrameHoverConsensusFilter21A()")
    idx_super = eval_src.index("super().__init__(*args, **kwargs)")
    assert idx_filter < idx_super, "_hover_filter must be assigned before super().__init__() invokes self.reset()!"


def test_d3a_w2a_runner_ast_and_live_ibvs_wrapper_interception() -> None:
    import scripts.phase20_wave2a_peg_blind_eval as w2a
    from scripts.phase21a_peg_hover_rescan_val_eval import (
        build_phase21a_val_ms3_runner,
        wrap_live_ibvs_for_hover_consensus_21a,
    )
    from stacks.jepa_lewm.phase19a_live_peg_ibvs import build_live_peg_to_hole_ibvs_19a
    from stacks.jepa_lewm.phase21_seed_vault import VAL_SEEDS_P21A_ACTIVE24, guard_phase21_eval_seeds

    g = guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")
    assert g["seed_range"] == [7800, 7823]

    runner_fn, rewritten_ast = build_phase21a_val_ms3_runner(w2a, pathlib.Path("."), VAL_SEEDS_P21A_ACTIVE24)
    assert callable(runner_fn)
    legacy_9k = [
        n.value
        for n in ast.walk(rewritten_ast)
        if isinstance(n, ast.Constant)
        and isinstance(n.value, int)
        and not isinstance(n.value, bool)
        and 9000 <= n.value <= 9999
    ]
    assert legacy_9k == [], f"Legacy 9000..9999 literals remained in rewritten runner: {legacy_9k}"

    live_net_calls = [
        node.func.attr
        for node in ast.walk(rewritten_ast)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "live_net"
    ]
    real_live_net = build_live_peg_to_hole_ibvs_19a(dino_dim=384)
    for m in live_net_calls:
        if m not in ("to", "load_state_dict", "eval", "parameters"):
            assert hasattr(real_live_net, m), f"Missing method {m} on LivePegToHoleIBVS19A"
            assert m.startswith("predict") or m.startswith("infer") or m == "forward", (
                f"Unwrapped live_net method {m} in w2a._run_in_ms3_venv!"
            )

    class _DummyLiveNet:
        USES_PROPRIO = False

        def predict_single_with_kps(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
            return np.array([0.024, -0.003, 0.005, 0.0, -0.02, 0.01], dtype=np.float64), np.zeros(32, dtype=np.float32)

    rt_state: dict[str, Any] = {
        "drop_in_latched": False,
        "spiral_active": False,
        "episode_dwell_ticks": 0,
        "in_live_wrap": False,
        "hover_filter": MultiFrameHoverConsensusFilter21A(),
        "total_hover_frames_fused": 0,
        "total_hover_dwell_ticks": 0,
        "live_ibvs_calls_intercepted": 0,
    }
    wrapped_dummy = wrap_live_ibvs_for_hover_consensus_21a(_DummyLiveNet(), rt_state)
    for _ in range(5):
        pred6, _ = wrapped_dummy.predict_single_with_kps()
        assert pred6.shape == (6,)
    assert rt_state["live_ibvs_calls_intercepted"] == 5
    assert rt_state["total_hover_frames_fused"] == 5
    assert rt_state["total_hover_dwell_ticks"] >= 2

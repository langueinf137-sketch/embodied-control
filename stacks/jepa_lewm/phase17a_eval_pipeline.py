#!/usr/bin/env python3
"""Phase 17A Evaluation Pipeline: 4-Arm PegInsertionSide-v1 Spiral Impedance RL + 7-Axis Symmetric Fault Regression.

Pure additive Phase 17A module (ZERO edits to Phase 0-16 files or `stacks/stack_b/safety_fsm.py`).
Combines:
  1. Stage 1 (`7axis_only`): Full regression guard of Phase 16A's verified 7-axis symmetric Step-10
     compound physical fault evaluation (`28/28/28` overforce + physical gripper/object slip),
     True `JEPA-CTS` Adaptive-Gated Recovery FSM (`Arm 2`), `0` S1 interruptions during healthy `NORMAL`,
     2.0 s VLM timeout injection test, and Sync + Async `Qwen3-VL-8B` telemetry.
  2. Stage 2 (`peg_only`, fresh OS subprocess isolation): 4-arm paired blind evaluation on
     `PegInsertionSide-v1` (`seed 8000..8023`, `n = 24`) via `train_and_eval_peg_spiral_impedance_rl_17a`
     (`Arm A: dexprism_cowm_vision`, `Arm B: dexprism_cowm_ft_admittance`,
     `Arm C: dexprism_ft_admittance_spiral`, `Arm D: dexprism_ft_adm_spiral_res_rl` @ `64,000` steps).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Optional

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from phase16a_eval_pipeline import (  # noqa: E402
    ARMS_16A,
    BLIND_SEEDS_16A,
    CTS_COMPILE_SEEDS_16A,
    CTSGatedRecoveryController16A,
    CTSGatedRecoveryStats16A,
    CTSGatedRetryDecision16A,
    EpisodeRunResult16A,
    MAX_MACRO_STEPS_16A,
    PHASE16A_COMPOUND_FAULT_STEP,
    apply_phase16a_compound_fault_to_env_and_action,
    apply_phase16a_environment_slip_only,
    compute_fault_injection_symmetry_16a,
    derive_s2_s1_boundary_isolated_16a,
    make_phase16a_compound_fault_spec,
    run_phase16a_pipeline,
    run_single_episode_16a,
    s1_normal_execution_violates_boundary_16a,
    s2_async_replan_submission_violates_boundary_16a,
    summarize_faulted_and_clean_subsets_16a,
)
from phase17a_peg_spiral_impedance_rl import (  # noqa: E402
    DEFAULT_PEG_RL_STEPS_17A,
    exact_mcnemar_16a,
    exact_wilcoxon_16a,
    format_exact_p_16a,
    train_and_eval_peg_spiral_impedance_rl_17a,
)

DEFAULT_OUT_DIR_17A = Path("/scratch/embodied/runs/phase17_a")
ARMS_17A = ARMS_16A
CTS_COMPILE_SEEDS_17A = list(CTS_COMPILE_SEEDS_16A)
BLIND_SEEDS_17A = list(BLIND_SEEDS_16A)


def run_phase17a_pipeline(
    out_dir: Path,
    *,
    vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct",
    base_ckpt_path: Optional[Path] = None,
    n_per_axis: int = 12,
    peg_blind_n: int = 24,
    peg_train_demos: int = 160,
    peg_epochs: int = 85,
    peg_rl_steps: int = DEFAULT_PEG_RL_STEPS_17A,
    skip_peg_subproc: bool = False,
) -> Dict[str, Any]:
    """Run Stage 1 7-axis symmetric fault regression + Stage 2 isolated 4-arm Peg spiral residual RL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    partial_report = run_phase16a_pipeline(
        out_dir,
        vlm_model=vlm_model,
        base_ckpt_path=base_ckpt_path,
        n_per_axis=n_per_axis,
        peg_blind_n=peg_blind_n,
        peg_train_demos=peg_train_demos,
        peg_epochs=peg_epochs,
        peg_rl_steps=peg_rl_steps,
        skip_peg_subproc=True,
    )
    partial_report["phase"] = "phase17a_peg_20hz_spiral_impedance_rl_and_cts_adaptive_gated_fsm"
    # Remove 16A partial filename written by reused Stage-1 helper and write clean 17A partial
    (out_dir / "phase16a_7axis_partial.json").unlink(missing_ok=True)
    partial_p = out_dir / "phase17a_7axis_partial.json"
    partial_p.write_text(json.dumps(partial_report, indent=2), encoding="utf-8")

    if skip_peg_subproc:
        return partial_report

    peg_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--out-dir",
        str(out_dir),
        "--peg-blind-n",
        str(int(peg_blind_n)),
        "--peg-train-demos",
        str(int(peg_train_demos)),
        "--peg-epochs",
        str(int(peg_epochs)),
        "--peg-rl-steps",
        str(int(peg_rl_steps)),
        "--mode",
        "peg_only",
    ]
    pr = subprocess.run(peg_cmd, check=False)
    peg_path = out_dir / "phase17a_peg_report.json"
    if pr.returncode == 0 and peg_path.is_file():
        partial_report["peg_insertion_paired"] = json.loads(peg_path.read_text(encoding="utf-8"))
    else:
        partial_report["peg_insertion_paired"] = {
            "task": "PegInsertionSide-v1",
            "status": f"SUBPROC_RC_{pr.returncode}",
            "rc": int(pr.returncode),
        }
    (out_dir / "phase17a_report.json").write_text(json.dumps(partial_report, indent=2), encoding="utf-8")
    return partial_report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR_17A)
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--n-per-axis", type=int, default=12)
    ap.add_argument("--peg-blind-n", type=int, default=24)
    ap.add_argument("--peg-train-demos", type=int, default=160)
    ap.add_argument("--peg-epochs", type=int, default=85)
    ap.add_argument("--peg-rl-steps", type=int, default=DEFAULT_PEG_RL_STEPS_17A)
    ap.add_argument("--mode", type=str, default="full", choices=["full", "7axis_only", "peg_only"])
    ap.add_argument("--merge-from", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "peg_only":
        import torch  # type: ignore
        from pretrained_jepa_v3 import DEFAULT_DINOV2_DIR, FrozenPretrainedBackbone  # noqa: E402

        args.out_dir.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=DEFAULT_DINOV2_DIR).to(device).eval()
        peg_res = train_and_eval_peg_spiral_impedance_rl_17a(
            backbone=backbone,
            device=device,
            n_train_demos=int(args.peg_train_demos),
            n_epochs=int(args.peg_epochs),
            peg_rl_steps=int(args.peg_rl_steps),
            n_blind=int(args.peg_blind_n),
        )
        out_p = args.out_dir / "phase17a_peg_report.json"
        out_p.write_text(json.dumps(peg_res, indent=2), encoding="utf-8")
        if args.merge_from is not None and args.merge_from.is_file():
            merged = json.loads(args.merge_from.read_text(encoding="utf-8"))
            merged["peg_insertion_paired"] = peg_res
            (args.out_dir / "phase17a_report.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "OK",
                    "mode": "peg_only",
                    "peg_status": peg_res.get("status"),
                    "demo_sr": peg_res.get("demo_sr_train_only"),
                    "demo_successes": peg_res.get("demo_successes"),
                    "rl_total_steps": peg_res.get("residual_rl_training", {}).get("rl_total_steps", 0),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.mode == "7axis_only":
        rep = run_phase17a_pipeline(
            args.out_dir,
            vlm_model=args.vlm_model,
            n_per_axis=args.n_per_axis,
            peg_blind_n=args.peg_blind_n,
            peg_train_demos=args.peg_train_demos,
            peg_epochs=args.peg_epochs,
            peg_rl_steps=args.peg_rl_steps,
            skip_peg_subproc=True,
        )
        print(
            json.dumps(
                {
                    "status": "OK",
                    "mode": "7axis_only",
                    "vlm": rep["vlm_model_loaded"],
                    "json_ok": rep["vlm_json_valid_wilson95"]["pct"],
                    "total_rehomes": rep["total_rehomes"],
                    "timeout_elapsed_s": rep["inject_timeout_2s_test"]["elapsed_s"],
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    rep = run_phase17a_pipeline(
        args.out_dir,
        vlm_model=args.vlm_model,
        n_per_axis=args.n_per_axis,
        peg_blind_n=args.peg_blind_n,
        peg_train_demos=args.peg_train_demos,
        peg_epochs=args.peg_epochs,
        peg_rl_steps=args.peg_rl_steps,
        skip_peg_subproc=False,
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "mode": "full",
                "vlm": rep["vlm_model_loaded"],
                "json_ok": rep["vlm_json_valid_wilson95"]["pct"],
                "peg_status": rep["peg_insertion_paired"].get("status"),
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


__all__ = [
    "ARMS_17A",
    "BLIND_SEEDS_17A",
    "CTS_COMPILE_SEEDS_17A",
    "CTSGatedRecoveryController16A",
    "CTSGatedRecoveryStats16A",
    "CTSGatedRetryDecision16A",
    "DEFAULT_OUT_DIR_17A",
    "EpisodeRunResult16A",
    "MAX_MACRO_STEPS_16A",
    "PHASE16A_COMPOUND_FAULT_STEP",
    "apply_phase16a_compound_fault_to_env_and_action",
    "apply_phase16a_environment_slip_only",
    "compute_fault_injection_symmetry_16a",
    "derive_s2_s1_boundary_isolated_16a",
    "exact_mcnemar_16a",
    "exact_wilcoxon_16a",
    "format_exact_p_16a",
    "make_phase16a_compound_fault_spec",
    "run_phase17a_pipeline",
    "run_single_episode_16a",
    "s1_normal_execution_violates_boundary_16a",
    "s2_async_replan_submission_violates_boundary_16a",
    "summarize_faulted_and_clean_subsets_16a",
]


if __name__ == "__main__":
    raise SystemExit(main())

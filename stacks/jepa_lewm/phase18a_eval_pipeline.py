#!/usr/bin/env python3
"""Phase 18A Evaluation Pipeline: 4-Arm PegInsertionSide-v1 SpatialSoftmax IBVS+Spiral+RL + 7-Axis Regression.

Pure additive Phase 18A module (ZERO edits to Phase 0-17 files or frozen `stacks/stack_b/safety_fsm.py`).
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

from phase16a_eval_pipeline import run_phase16a_pipeline  # noqa: E402
from phase18a_peg_ibvs_spiral_rl import (  # noqa: E402
    DEFAULT_PEG_DEMOS_18A,
    DEFAULT_PEG_IBVS_EPOCHS_18A,
    DEFAULT_PEG_RL_STEPS_18A,
    train_and_eval_peg_ibvs_spiral_rl_18a,
)

DEFAULT_OUT_DIR_18A = Path("/scratch/embodied/runs/phase18_a")


def run_phase18a_pipeline(
    out_dir: Path,
    *,
    vlm_model: str = "Qwen/Qwen3-VL-8B-Instruct",
    base_ckpt_path: Optional[Path] = None,
    n_per_axis: int = 12,
    peg_blind_n: int = 24,
    peg_train_demos: int = DEFAULT_PEG_DEMOS_18A,
    peg_ibvs_epochs: int = DEFAULT_PEG_IBVS_EPOCHS_18A,
    peg_anchor_epochs: int = 40,
    peg_rl_steps: int = DEFAULT_PEG_RL_STEPS_18A,
    skip_peg_subproc: bool = False,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    peg_res: Optional[Dict[str, Any]] = None
    if not skip_peg_subproc:
        # W2 fail-fast order: run 4-Arm Peg (with built-in 15s gt_roundtrip>=4/6 gate!) BEFORE Qwen3-VL 7-Axis!
        peg_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--out-dir",
            str(out_dir),
            "--peg-blind-n",
            str(int(peg_blind_n)),
            "--peg-train-demos",
            str(int(peg_train_demos)),
            "--peg-ibvs-epochs",
            str(int(peg_ibvs_epochs)),
            "--peg-anchor-epochs",
            str(int(peg_anchor_epochs)),
            "--peg-rl-steps",
            str(int(peg_rl_steps)),
            "--mode",
            "peg_only",
        ]
        pr = subprocess.run(peg_cmd, check=False)
        peg_path = out_dir / "phase18a_peg_report.json"
        if pr.returncode != 0 or (not peg_path.is_file()):
            raise RuntimeError(f"phase18a peg_only failed/gated early rc={pr.returncode} (aborting before 7-Axis!)")
        peg_res = json.loads(peg_path.read_text(encoding="utf-8"))
        if peg_res.get("status") != "OK":
            raise RuntimeError(f"phase18a peg_only gated early status={peg_res.get('status')} (aborting before 7-Axis!)")

    partial_report = run_phase16a_pipeline(
        out_dir,
        vlm_model=vlm_model,
        base_ckpt_path=base_ckpt_path,
        n_per_axis=n_per_axis,
        peg_blind_n=peg_blind_n,
        peg_train_demos=peg_train_demos,
        peg_epochs=peg_anchor_epochs,
        peg_rl_steps=peg_rl_steps,
        skip_peg_subproc=True,
    )
    partial_report["phase"] = "phase18a_highres_ibvs_recoverable_spiral_rl_and_cts_gated_fsm"
    (out_dir / "phase16a_7axis_partial.json").unlink(missing_ok=True)
    (out_dir / "phase18a_7axis_partial.json").write_text(json.dumps(partial_report, indent=2), encoding="utf-8")

    if skip_peg_subproc:
        return partial_report

    assert peg_res is not None
    partial_report["peg_insertion_paired"] = peg_res
    (out_dir / "phase18a_report.json").write_text(json.dumps(partial_report, indent=2), encoding="utf-8")
    return partial_report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR_18A)
    ap.add_argument("--vlm-model", type=str, default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--n-per-axis", type=int, default=12)
    ap.add_argument("--peg-blind-n", type=int, default=24)
    ap.add_argument("--peg-train-demos", type=int, default=DEFAULT_PEG_DEMOS_18A)
    ap.add_argument("--peg-ibvs-epochs", type=int, default=DEFAULT_PEG_IBVS_EPOCHS_18A)
    ap.add_argument("--peg-anchor-epochs", type=int, default=40)
    ap.add_argument("--peg-rl-steps", type=int, default=DEFAULT_PEG_RL_STEPS_18A)
    ap.add_argument("--mode", type=str, default="full", choices=["full", "7axis_only", "peg_only", "w16_diag", "w17_diag", "gt_probe", "seven_axis_merge"])
    ap.add_argument("--merge-from", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "seven_axis_merge":
        from phase18a_seven_axis_merge import run_seven_axis_merge_18a  # noqa: E402

        rep = run_seven_axis_merge_18a(
            args.out_dir,
            vlm_model=args.vlm_model,
            n_per_axis=args.n_per_axis,
            peg_blind_n=args.peg_blind_n,
            peg_train_demos=args.peg_train_demos,
            peg_anchor_epochs=args.peg_anchor_epochs,
            peg_rl_steps=args.peg_rl_steps,
        )
        print(
            json.dumps(
                {
                    "status": "OK",
                    "mode": "seven_axis_merge",
                    "vlm": rep.get("vlm_model_loaded"),
                    "fault_audit": {
                        k: rep.get("fault_injection_symmetry_audit", {}).get(k)
                        for k in ("raw_fault_episodes_by_arm", "raw_overforce_events_by_arm", "raw_slip_events_by_arm", "fault_episodes_symmetric")
                    },
                    "pooled_a2": rep.get("pooled_7axis", {}).get("arm2_vlm_cali_cts_gated_fsm"),
                    "faulted_a2": rep.get("pooled_7axis", {}).get("faulted_subset_sr", {}).get("arm2_vlm_cali_cts_gated_fsm"),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.mode == "gt_probe":
        from phase18a_gt_probe import run_gt_probe_18a  # noqa: E402

        rep = run_gt_probe_18a(args.out_dir)
        print(json.dumps({"status": rep["status"], "summary": [{k: r[k] for k in ("variant", "k", "n", "sr_pct")} for r in rep["results"]]}, indent=2), flush=True)
        return 0

    if args.mode == "w17_diag":
        import torch  # type: ignore
        from phase18a_pure_vision_w17 import run_w17_pure_vision_diag_18a  # noqa: E402
        from pretrained_jepa_v3 import DEFAULT_DINOV2_DIR, FrozenPretrainedBackbone  # noqa: E402

        args.out_dir.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=DEFAULT_DINOV2_DIR).to(device).eval()
        res = run_w17_pure_vision_diag_18a(
            backbone=backbone,
            device=device,
            n_base_reset_seeds=3600,
            n_demo_episodes=max(48, int(args.peg_train_demos)),
            base_epochs=max(90, int(args.peg_ibvs_epochs)),
            wrist_epochs=max(45, int(args.peg_ibvs_epochs) - 10),
            n_blind=int(args.peg_blind_n),
        )
        (args.out_dir / "phase18a_w17_diag_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": "OK",
                    "mode": "w17_diag",
                    "gt_roundtrip": {k: v for k, v in res.get("gt_roundtrip_metrics", {}).items() if k != "per_seed"},
                    "base_val": res.get("base_val_metrics"),
                    "wrist_val": res.get("wrist_val_metrics"),
                    "arm_b0_base_sr": res.get("arms", {}).get("base_only_vision", {}).get("sr_wilson95", {}).get("pct"),
                    "arm_b_c2f_sr": res.get("arms", {}).get("c2f_base_wrist_vision", {}).get("sr_wilson95", {}).get("pct"),
                    "arm_c_c2f_sr": res.get("arms", {}).get("c2f_base_wrist_ft_spiral", {}).get("sr_wilson95", {}).get("pct"),
                    "arm_c_grip_lock_seeds": res.get("arms", {}).get("c2f_base_wrist_ft_spiral", {}).get("seeds_with_grasp_lock"),
                    "arm_c_spiral_triggers": res.get("arms", {}).get("c2f_base_wrist_ft_spiral", {}).get("spiral_triggers_total"),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.mode in ("peg_only", "w16_diag"):
        import torch  # type: ignore
        from pretrained_jepa_v3 import DEFAULT_DINOV2_DIR, FrozenPretrainedBackbone  # noqa: E402

        is_diag = args.mode == "w16_diag"
        args.out_dir.mkdir(parents=True, exist_ok=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        backbone = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=DEFAULT_DINOV2_DIR).to(device).eval()
        if is_diag:
            peg_res = train_and_eval_peg_ibvs_spiral_rl_18a(
                backbone=backbone,
                device=device,
                n_train_demos=int(args.peg_train_demos),
                ibvs_epochs=int(args.peg_ibvs_epochs),
                anchor_bc_epochs=int(args.peg_anchor_epochs),
                peg_rl_steps=0,
                n_blind=int(args.peg_blind_n),
                diag_only=True,
            )
        else:
            from phase18a_pure_vision_w17 import run_w2_full_4arm_peg_18a  # noqa: E402

            peg_res = run_w2_full_4arm_peg_18a(
                backbone=backbone,
                device=device,
                out_dir=args.out_dir,
                n_base_reset_seeds=3600,
                n_demo_episodes=max(80, min(120, int(args.peg_train_demos))),
                base_epochs=max(90, int(args.peg_ibvs_epochs)),
                wrist_epochs=max(45, int(args.peg_ibvs_epochs) // 2),
                anchor_bc_epochs=int(args.peg_anchor_epochs),
                peg_rl_steps=int(args.peg_rl_steps),
                n_blind=int(args.peg_blind_n),
            )
        out_name = "phase18a_w16_diag_report.json" if is_diag else "phase18a_peg_report.json"
        (args.out_dir / out_name).write_text(json.dumps(peg_res, indent=2), encoding="utf-8")
        if args.merge_from is not None and args.merge_from.is_file() and (not is_diag):
            merged = json.loads(args.merge_from.read_text(encoding="utf-8"))
            merged["peg_insertion_paired"] = peg_res
            (args.out_dir / "phase18a_report.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": peg_res.get("status"),
                    "mode": args.mode,
                    "peg_status": peg_res.get("status"),
                    "gt_roundtrip": {k: v for k, v in peg_res.get("gt_roundtrip_metrics", {}).items() if k != "per_seed"},
                    "ibvs_val": peg_res.get("ibvs_val_metrics"),
                    "arm_a_sr": peg_res.get("arms", {}).get("dexprism_cowm_vision_p17_anchor", {}).get("sr_wilson95", {}).get("pct"),
                    "arm_b_sr": peg_res.get("arms", {}).get("spatial_softmax_ibvs_vision", {}).get("sr_wilson95", {}).get("pct"),
                    "arm_c_sr": peg_res.get("arms", {}).get("spatial_softmax_ibvs_ft_spiral", {}).get("sr_wilson95", {}).get("pct"),
                    "arm_c_grip_lock_seeds": peg_res.get("arms", {}).get("spatial_softmax_ibvs_ft_spiral", {}).get("seeds_with_grasp_lock"),
                    "arm_c_spiral_triggers": peg_res.get("arms", {}).get("spatial_softmax_ibvs_ft_spiral", {}).get("spiral_triggers_total"),
                    "arm_d_sr": peg_res.get("arms", {}).get("spatial_softmax_ibvs_ft_spiral_rl", {}).get("sr_wilson95", {}).get("pct"),
                },
                indent=2,
            ),
            flush=True,
        )
        return 0 if peg_res.get("status") in ("OK", "OK_W16_DIAG") else 2

    rep = run_phase18a_pipeline(
        args.out_dir,
        vlm_model=args.vlm_model,
        n_per_axis=args.n_per_axis,
        peg_blind_n=args.peg_blind_n,
        peg_train_demos=args.peg_train_demos,
        peg_ibvs_epochs=args.peg_ibvs_epochs,
        peg_anchor_epochs=args.peg_anchor_epochs,
        peg_rl_steps=args.peg_rl_steps,
        skip_peg_subproc=(args.mode == "7axis_only"),
    )
    print(json.dumps({"status": "OK", "mode": args.mode, "vlm": rep.get("vlm_model_loaded")}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

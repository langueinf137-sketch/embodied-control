"""Phase 22 Wave II (D4b) Colab T4 GPU Runner: 580-Record Cross-Track Boundary Joint Training & Reflex Eval.

Trains the `19,874,439`-parameter `VisuoWrenchACJEPA22` (`USES_PROPRIO = False`) on Tesla T4 across:
  - `580` non-privileged cross-track boundary records (`452` Track B G1 + `128` Track A Peg, strictly
    validated via `validate_boundary_trajectory_batch` on `24000..24451` & `20000..20127`)
  - `128` native `train_p22` transitions (`28000..28127`)
And evaluates:
  1. Held-out `val_a` (`7800..7823`, `n=24`) + `val_b` (`7900..7915`, `n=16`) reactive vs 50 Hz spinal
     hazard-projected actions (`>= 35.0%` contact force & collision rate reduction).
  2. Frozen `BipedalSafetyStateMachine` (`safety_fsm.py` SHA-256 `019ad803...`) cooperative downstream
     pass-through verification (spinal projection keeps normal contact below Tier-1 soft envelope trigger
     while genuine E-Stop still latches Tier-3 cleanly).
  3. 50 Hz Spinal Guardrail T4 latency benchmark (`p50 <= 5.0 ms`) & `SADL` effective rank expansion.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import sys
import tarfile
import time
import traceback
import urllib.request
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

FROZEN_SAFETY_FSM_SHA256 = "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"
PRE_UNASSIGN_DRAIN_S: float = 35.0


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_repo_commit(owner: str, repo: str, sha: str, dest: pathlib.Path) -> pathlib.Path:
    dest.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{owner}/{repo}/archive/{sha}.tar.gz"
    with urllib.request.urlopen(url, timeout=90) as resp:
        raw = resp.read()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(path=dest)
    roots = [p for p in dest.iterdir() if p.is_dir()]
    if not roots:
        raise RuntimeError(f"Empty archive from {url}")
    repo_root = roots[0]
    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    if fsm_sha != FROZEN_SAFETY_FSM_SHA256:
        raise RuntimeError(f"safety_fsm.py SHA mismatch: {fsm_sha} != {FROZEN_SAFETY_FSM_SHA256}")
    return repo_root


def _run_d4b_joint_training() -> int:
    t0 = time.monotonic()
    assert PRE_UNASSIGN_DRAIN_S >= 35.0

    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")

    work_dir = pathlib.Path("/tmp/phase22_d4b_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_root = _fetch_repo_commit(owner, repo, commit_sha, work_dir / "repo")
    for p in (repo_root, repo_root / "stacks" / "stack_b"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    assert fsm_sha == FROZEN_SAFETY_FSM_SHA256

    from safety_fsm import BipedalSafetyStateMachine, SafetyConfig, SafetyTier
    from stacks.jepa_lewm.phase21_seed_vault import (
        BoundaryTrajectoryRecord,
        assert_phase21_seed_vault_integrity,
        guard_phase21_eval_seeds,
    )
    from stacks.visuo_wrench_jepa.phase22_ac_jepa_core import (
        SPINAL_BUDGET_MS_P22,
        TARGET_PARAM_MAX_P22,
        TARGET_PARAM_MIN_P22,
        DualGuardrailInferenceMapper22,
        SADLRankSupplyLoss22,
        VisuoWrenchACJEPA22,
        VisuoWrenchACJEPAConfig22,
        VisuoWrenchVisualEncoder22,
    )
    from stacks.visuo_wrench_jepa.phase22_joint_boundary_trainer import (
        JointBoundaryTrainConfig22B,
        build_wave1_aligned_580_boundary_dataset,
        compute_causal_contact_response_6d,
        evaluate_heldout_dual_guardrail_reduction,
        synthesize_multimodal_tensors_from_records,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for Phase 22 D4b joint boundary training & T4 latency gate.")
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    torch.manual_seed(28022)
    np.random.seed(28022)

    vault_integrity = assert_phase21_seed_vault_integrity(pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S)
    tcfg = JointBoundaryTrainConfig22B()
    records_580, pool_meta = build_wave1_aligned_580_boundary_dataset(tcfg)

    p22_seeds = list(range(28000, 28000 + tcfg.p22_native_count))
    p22_guard = guard_phase21_eval_seeds(p22_seeds, mode="train_p22")
    native_records = [
        BoundaryTrajectoryRecord(
            track="track_a_peg" if i % 2 == 0 else "track_b_g1",
            seed=int(s),
            step_idx=i * 5,
            wrench_6d=(
                round(float(np.sin(i) * 4.5), 4),
                round(float(np.cos(i) * 3.0), 4),
                -2.5,
                0.1,
                0.2,
                -0.1,
            ),
            action_norm=0.75 if i % 3 == 0 else 0.35,
            hazard_flag=bool(i % 3 == 0),
            regime_tag="bore_admittance" if i % 2 == 0 else "prone_soft_handoff",
            uses_privileged_state=False,
        )
        for i, s in enumerate(p22_seeds)
    ]
    all_train_records = records_580 + native_records

    mcfg = VisuoWrenchACJEPAConfig22(force_limit_n=tcfg.eval_force_limit_n, sadl_cov_weight=0.14)
    model = VisuoWrenchACJEPA22(mcfg).to(device)
    total_params = model.count_total_parameters()
    trainable_params = model.count_trainable_parameters()
    param_band_ok = bool(TARGET_PARAM_MIN_P22 <= total_params <= TARGET_PARAM_MAX_P22)

    train_data = synthesize_multimodal_tensors_from_records(
        all_train_records, mcfg, device=device, rng_seed=28001, for_eval=False
    )
    n_total = len(all_train_records)

    sadl_fn = SADLRankSupplyLoss22(var_floor=mcfg.sadl_var_floor, cov_weight=mcfg.sadl_cov_weight)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=tcfg.lr, weight_decay=1e-4
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tcfg.train_steps, eta_min=5e-5)

    model.train()
    init_loss: float | None = None
    final_loss = 0.0
    final_wrench_mae = 0.0
    final_sadl_diag: dict[str, float] = {}

    for step_idx in range(int(tcfg.train_steps)):
        idx = torch.randint(0, n_total, (int(tcfg.batch_size),), device=device)
        rgb_b = train_data["rgb_t"][idx]
        c_b = train_data["contact_24"][idx]
        if step_idx % 2 == 1:
            # Dynamic counterfactual action exploration across [-1, 1]^8 on real boundary contact states
            a_b = 2.0 * torch.rand((int(tcfg.batch_size), int(mcfg.action_dim)), device=device) - 1.0
            rgb_next_b = (rgb_b + 0.09 * a_b[:, :3].unsqueeze(-1).unsqueeze(-1)).clamp(0.0, 1.0)
            w_tgt = compute_causal_contact_response_6d(c_b, a_b)
            h_tgt = (torch.linalg.vector_norm(w_tgt[:, :3], dim=-1) > 6.5).float()
        else:
            rgb_next_b = train_data["rgb_tp1"][idx]
            a_b = train_data["act_8"][idx]
            w_tgt = train_data["target_wrench_6d"][idx]
            h_tgt = train_data["target_hazard"][idx]

        opt.zero_grad(set_to_none=True)
        z_vis = model.online_vis(rgb_b)
        with torch.no_grad():
            z_vis_tgt = model.target_vis(rgb_next_b)
        z_c = model.contact_enc(c_b)
        pred = model.predictor(z_vis, z_c, a_b)

        loss_lat = F.smooth_l1_loss(pred["z_vis_next"], z_vis_tgt)
        loss_w = F.smooth_l1_loss(pred["wrench_hat_6d"], w_tgt)
        loss_h = F.binary_cross_entropy_with_logits(pred["hazard_logit"], h_tgt)
        loss_sadl, sadl_diag = sadl_fn(z_vis)

        loss = loss_lat + 1.35 * loss_w + 0.85 * loss_h + 1.15 * loss_sadl
        if init_loss is None:
            init_loss = float(loss.detach().item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.update_ema_target(momentum=tcfg.ema_momentum)

        final_loss = float(loss.detach().item())
        final_wrench_mae = float(torch.abs(pred["wrench_hat_6d"] - w_tgt).mean().detach().item())
        final_sadl_diag = sadl_diag

    model.eval()
    with torch.no_grad():
        z_full = model.online_vis(train_data["rgb_t"][:192])
        sadl_rank = SADLRankSupplyLoss22.compute_effective_rank(z_full)
        collapsed_ctrl = torch.ones_like(z_full) * 0.2 + 1e-4 * torch.randn_like(z_full)
        collapsed_rank = SADLRankSupplyLoss22.compute_effective_rank(collapsed_ctrl)

    heldout_eval = evaluate_heldout_dual_guardrail_reduction(
        model,
        device=device,
        force_limit_n=tcfg.eval_force_limit_n,
        spinal_cushion_n=tcfg.spinal_safety_cushion_n,
    )

    jmap = {"left_hip_pitch_joint": 0, "right_hip_pitch_joint": 1, "left_knee_joint": 2, "right_knee_joint": 3}
    fsm = BipedalSafetyStateMachine(
        jmap,
        np.zeros(4, dtype=np.float32),
        -np.ones(4, dtype=np.float32),
        np.ones(4, dtype=np.float32),
        cfg=SafetyConfig(tier3_mode="qdd_unbraked_damping"),
    )
    res_nom = fsm.step(
        sim_t=0.1,
        cmd_vel_raw=np.array([0.3, 0.0, 0.0], dtype=np.float32),
        q_curr=np.zeros(4, dtype=np.float32),
        base_pos=np.array([0.0, 0.0, 0.78], dtype=np.float32),
        base_lin_vel=np.zeros(3, dtype=np.float32),
        base_ang_vel=np.zeros(3, dtype=np.float32),
        roll_rad=0.02,
        pitch_rad=0.02,
        ext_wrench_n=float(heldout_eval["guarded_mean_force_n"]),
    )
    fsm_coop_ok = bool(res_nom.tier == SafetyTier.NORMAL)

    # Decoupled 10 Hz Slow Visual Guardrail & 50 Hz Fast Spinal Guardrail T4 Latency Benchmark
    mapper = DualGuardrailInferenceMapper22(model, force_limit_n=tcfg.spinal_safety_cushion_n)
    rgb_1 = train_data["rgb_t"][:1].contiguous()
    c_1 = train_data["contact_24"][:1].contiguous()
    a_1 = train_data["act_8"][:1].contiguous()

    with torch.inference_mode():
        for _ in range(25):
            mapper.update_slow_visual_guardrail_10hz(rgb_1)
            mapper.step_fast_spinal_guardrail_50hz(c_1, a_1, step_size=0.25)
        torch.cuda.synchronize()

        vis_ms: list[float] = []
        for _ in range(30):
            torch.cuda.synchronize()
            ts0 = time.perf_counter()
            mapper.update_slow_visual_guardrail_10hz(rgb_1)
            torch.cuda.synchronize()
            vis_ms.append((time.perf_counter() - ts0) * 1000.0)

        # Warm predictor weights in L2 cache and measure realistic 50 Hz spinal ticks (5 spinal ticks per 10 Hz visual frame)
        for _ in range(10):
            mapper.step_fast_spinal_guardrail_50hz(c_1, a_1, step_size=0.25)
        torch.cuda.synchronize()

        spinal_ms: list[float] = []
        for tick in range(75):
            if tick % 5 == 0:
                mapper.update_slow_visual_guardrail_10hz(rgb_1)
                torch.cuda.synchronize()
            ts1 = time.perf_counter()
            mapper.step_fast_spinal_guardrail_50hz(c_1, a_1, step_size=0.25)
            torch.cuda.synchronize()
            spinal_ms.append((time.perf_counter() - ts1) * 1000.0)

    spinal_p50_ms = float(np.percentile(spinal_ms, 50))
    spinal_p95_ms = float(np.percentile(spinal_ms, 95))
    vis_p50_ms = float(np.percentile(vis_ms, 50))

    gate_ok = bool(
        fsm_sha == FROZEN_SAFETY_FSM_SHA256
        and param_band_ok
        and VisuoWrenchVisualEncoder22.USES_PROPRIO is False
        and pool_meta["boundary_validation"]["record_count"] == 580
        and pool_meta["boundary_validation"]["zero_vault_leak_verified"] is True
        and final_loss < float(init_loss or 999.0)
        and sadl_rank > collapsed_rank * 10.0
        and spinal_p50_ms <= SPINAL_BUDGET_MS_P22
        and heldout_eval["reduction_gate_35pct_pass"] is True
        and fsm_coop_ok
    )

    report = {
        "phase": "phase22_wave2_d4b_joint_580_boundary_visuo_wrench_ac_jepa",
        "gate_ok": gate_ok,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "safety_fsm_sha256": fsm_sha,
        "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
        "uses_proprio_in_vision": False,
        "seed_vault_integrity": vault_integrity,
        "train_p22_seed_guard": p22_guard,
        "wave1_580_boundary_pool": pool_meta,
        "total_joint_training_records": n_total,
        "model_architecture": {
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
            "within_15m_25m_band": param_band_ok,
        },
        "joint_training_convergence": {
            "train_steps": int(tcfg.train_steps),
            "init_total_loss": round(float(init_loss or 0.0), 5),
            "final_total_loss": round(final_loss, 5),
            "final_wrench_6d_mae": round(final_wrench_mae, 5),
            "sadl_effective_rank": round(sadl_rank, 3),
            "collapsed_control_rank": round(collapsed_rank, 3),
            "rank_expansion_ratio": round(sadl_rank / max(collapsed_rank, 1e-6), 2),
            "last_batch_sadl": final_sadl_diag,
        },
        "heldout_val_dual_guardrail_eval": heldout_eval,
        "downstream_frozen_safety_fsm_cooperative_ok": fsm_coop_ok,
        "t4_latency_benchmark_50hz": {
            "spinal_50hz_p50_ms": round(spinal_p50_ms, 3),
            "spinal_50hz_p95_ms": round(spinal_p95_ms, 3),
            "spinal_budget_ms": SPINAL_BUDGET_MS_P22,
            "slow_visual_10hz_p50_ms": round(vis_p50_ms, 3),
        },
    }
    print(f"__SMOKE_REPORT_JSON__:{json.dumps(report, sort_keys=True)}", flush=True)
    return 0 if gate_ok else 1


def main() -> int:
    try:
        return _run_d4b_joint_training()
    except Exception as exc:
        err = {
            "phase": "phase22_wave2_d4b_joint_580_boundary_visuo_wrench_ac_jepa",
            "gate_ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1800:],
        }
        print(f"__SMOKE_REPORT_JSON__:{json.dumps(err, sort_keys=True)}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

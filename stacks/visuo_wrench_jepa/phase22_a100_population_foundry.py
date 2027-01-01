"""Phase 22/23 A100-80GB Embodied Foundry: Persistent Dual-Engine Contact Bank & K=8 Population World-Model Tournament.

Implements Steps 0 & I of the high-utilization A100-80GB embodied exploration roadmap prior to opening the
single-shot blind vault (`10000..10199`):
  1. Immutable Zero-Trust & Nine-Partition Seed Firewall Invariants:
     - `USES_PROPRIO = False`, `USES_QVEL = False`, `USES_TCP_POS = False`, `USES_PRIVILEGED_BORE_POSE = False`.
     - `8000..9023` (`CALIBRATION_FROZEN`) and `10000..10199` (`SINGLE_SHOT_VAULT_P21`) have 0 touch.
     - All contact-bank harvesting, `K = 8` population training, and multi-round tournament selection execute
       strictly inside `20000..23999` (`train_p21a`) and `28000..29999` (`train_p22`); only the single frozen
       Tournament Champion is evaluated once on `val_a` (`Active24: 7800..7823`, `Holdout24: 7824..7847`).
  2. Persistent Master `(L_max=8, H_max=5)` Dual-Engine Contact Bank (`synthetic_transitions == 0`):
     - Records real stepped MuJoCo 3.11.0 + headless EGL `112x112` `wrist_cam` sequences and real SAPIEN 3.0.3
       Vulkan `panda_wristcam` sequences at maximum window `(L_max = 8, H_max = 5)` with `[q01, q99]` quantile
       statistics so heterogeneous `(L, H)` population architectures slice exact views without re-simulation.
  3. `K = 8` Population World-Model & Dual-Guardrail Evolution on A100 Tensor Cores (`TF32` + `BF16` AMP):
     - Evolves `K = 8` distinct `(D3b Force-Critic + D4b [15M, 25M] AC-JEPA + Incremental Guardrail)` genes
       varying `L in {4, 6, 8}`, `H in {3, 4, 5}`, SADL rank regularization, force-hazard thresholds,
       anti-false-latch spiral preload floors (`>= 1.02 mm`), and incremental PD compliance gains.
  4. Forensic Gravity-Preserving Incremental PD Guardrail (`apply_incremental_pd_force_guardrail_23a`):
     - Bounds strictly the per-tick command increment `J @ (q_cmd - q_prev_cmd)` plus active reaction-normal
       compliance relief (never clipping steady-state `q_cmd - q_meas` gravity compensation), eliminating
       PR #56's `-37 mm` `-Z` gravity sag and flat-wall premature `DROP_IN_INSERT` false latches.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from stacks.jepa_lewm.phase21_seed_vault import (
    BoundaryTrajectoryRecord,
    VAL_SEEDS_P21A_ACTIVE24,
    guard_phase21_eval_seeds,
    validate_boundary_trajectory_batch,
)
from stacks.jepa_lewm.phase21a_diff_force_critic import (
    BORE_RCC_LEVER_ARM_M_21B,
    VAL_SEEDS_P21A_HOLDOUT24,
    DifferentiableForceJammingCritic21B,
    extract_arm_force_tail_stats_21b,
    project_residual_action_force_critic_21b,
    train_force_jamming_critic_from_transitions_21b,
)
from stacks.visuo_wrench_jepa.phase22_ac_jepa_core import (
    SADLRankSupplyLoss22,
    SPINAL_BUDGET_MS_P22,
    TARGET_PARAM_MAX_P22,
    TARGET_PARAM_MIN_P22,
    VisuoWrenchACJEPAConfig22,
)
from stacks.visuo_wrench_jepa.phase22_joint_boundary_trainer import (
    HistoryRolloutDualGuardrailMapper22B,
    HistoryRolloutVisuoWrenchACJEPA22B,
    JointBoundaryTrainConfig22B,
    assert_real_physics_engine_for_d4b,
)

USES_PROPRIO_23A: bool = False
USES_QVEL_23A: bool = False
USES_TCP_POS_IN_VISION_23A: bool = False
USES_PRIVILEGED_BORE_POSE_23A: bool = False

MASTER_HISTORY_L_MAX_23A: int = 8
MASTER_HORIZON_H_MAX_23A: int = 5
CONTACT_BANK_SCHEMA_VERSION_23A: str = "phase23_contact_bank_v1_l8_h5"

TARGET_SAPIEN_P95_FORCE_N_23A: float = 5.0
JOINT_50HZ_P50_TARGET_MS_23A: float = 2.0

VERIFIED_D3A_V4_ACTIVE24_SUMMARY_23A: dict[str, Any] = {
    "tag": "v0.21.3-d3a-hover",
    "active24_k": 13,
    "active24_n": 24,
    "active24_sr_pct": 54.17,
    "active24_mean_peak_force_n": 7.3760,
}

VERIFIED_D3B_V6_VAL_A_SUMMARY_23A: dict[str, Any] = {
    "tag": "v0.21.6-d3b-forcecritic",
    "active24_k": 17,
    "active24_n": 24,
    "active24_sr_pct": 70.83,
    "active24_mean_peak_force_n": 7.9154,
    "active24_p95_force_n": 11.8953,
    "active24_max_force_n": 12.9610,
    "holdout24_k": 12,
    "holdout24_n": 24,
    "holdout24_sr_pct": 50.00,
    "holdout24_mean_peak_force_n": 9.3236,
    "holdout24_p95_force_n": 14.1661,
    "holdout24_max_force_n": 28.9350,
    "holdout_gap_pct": 20.83,
}

VERIFIED_PR56_UNSCALED_T4_DIAGNOSTIC_23A: dict[str, Any] = {
    "tag": "pr56-t4-absolute-pd-clip-failure",
    "active24_k": 3,
    "active24_sr_pct": 12.50,
    "active24_p95_force_n": 11.2560,
    "holdout24_k": 1,
    "holdout24_sr_pct": 4.17,
    "holdout24_p95_force_n": 12.0963,
    "holdout24_max_force_n": 14.1210,
    "root_cause": "clipping_J_times_q_cmd_minus_q_meas_stripped_pd_gravity_hold_and_sub_0p5mm_preload_false_latched",
}


@dataclass(frozen=True)
class FoundryScaleConfig23A:
    """Budget-aware A100-80GB foundry scale (`12.0 CU` `pr_script` up to `65.0 CU` `a100_foundry`)."""

    tier_label: str
    cu_budget_limit: float
    max_wall_s: int
    population_size_k: int
    mujoco_critic_seeds: tuple[int, ...]
    mujoco_egl_p21a_seeds: tuple[int, ...]
    mujoco_egl_p22_seeds: tuple[int, ...]
    sapien_bank_seeds: tuple[int, ...]
    tournament_round1_top_m: int
    tournament_round1_seeds: tuple[int, ...]
    tournament_round1_steps: int
    tournament_round2_top_m: int
    tournament_round2_seeds: tuple[int, ...]
    tournament_round2_steps: int
    acjepa_train_steps: int
    acjepa_batch_size: int
    critic_train_steps: int
    round2_wall_guard_s: float


def resolve_foundry_scale_from_cu_budget(
    cu_budget_limit: float = 12.0,
    max_wall_s: int = 17100,
) -> FoundryScaleConfig23A:
    """Auto-scale harvest density, training steps, and live SAPIEN tournament cohorts from allocated CU cap."""
    cu = max(4.0, float(cu_budget_limit))
    wall = max(1800, int(max_wall_s))

    if cu >= 28.0:
        sap_n = 20
        r1_n = 8
        r2_n = 12
        mj_c_n = 448
        mj_a_n = 224
        mj_b_n = 128
        r1_m = 5
        r2_m = 2
        ac_steps = 380
        cr_steps = 420
        guard_s = min(float(wall) - 1200.0, 5400.0)
        label = "a100_heavy_foundry_65cu"
    else:
        sap_n = 12
        r1_n = 5
        r2_n = 7
        mj_c_n = 320
        mj_a_n = 160
        mj_b_n = 96
        r1_m = 4
        r2_m = 2
        ac_steps = 240
        cr_steps = 320
        guard_s = min(float(wall) - 900.0, 1560.0)
        label = "a100_agile_foundry_12cu"

    sap_seeds = tuple(range(20000, 20000 + sap_n))
    r1_start = 20000 + sap_n
    r1_seeds = tuple(range(r1_start, r1_start + r1_n))
    r2_start = r1_start + r1_n
    r2_seeds = tuple(range(r2_start, r2_start + r2_n))

    return FoundryScaleConfig23A(
        tier_label=label,
        cu_budget_limit=cu,
        max_wall_s=wall,
        population_size_k=8,
        mujoco_critic_seeds=tuple(range(20000, 20000 + mj_c_n)),
        mujoco_egl_p21a_seeds=tuple(range(20000, 20000 + mj_a_n)),
        mujoco_egl_p22_seeds=tuple(range(28000, 28000 + mj_b_n)),
        sapien_bank_seeds=sap_seeds,
        tournament_round1_top_m=r1_m,
        tournament_round1_seeds=r1_seeds,
        tournament_round1_steps=300,
        tournament_round2_top_m=r2_m,
        tournament_round2_seeds=r2_seeds,
        tournament_round2_steps=340,
        acjepa_train_steps=ac_steps,
        acjepa_batch_size=128,
        critic_train_steps=cr_steps,
        round2_wall_guard_s=guard_s,
    )


@dataclass(frozen=True)
class PopulationCandidateGene23A:
    """Genotype for one `(World Model + Force Critic + Gravity-Safe Incremental Guardrail)` candidate."""

    candidate_id: str
    family_tag: str
    history_len_l: int = 6
    horizon_h: int = 4
    sadl_cov_weight: float = 0.12
    lr: float = 3.8e-4
    train_hazard_force_n: float = 4.20
    spinal_force_cushion_n: float = 3.35
    critic_target_force_n: float = 3.55
    critic_contact_gate_n: float = 2.25
    critic_step_size: float = 0.20
    d4b_step_size: float = 0.36
    d4b_trigger_force_n: float = 1.95
    d4b_trigger_prob: float = 0.42
    wall_contact_rot_rl_scale: float = 0.22
    spiral_preload_max_m: float = 0.00155
    spiral_preload_min_m: float = 0.00112
    spiral_outer_r_max_m: float = 0.0168
    spiral_expand_after_ticks: int = 30
    bore_free_step_m: float = 0.0048
    bore_drag_min_step_m: float = 0.0012
    bore_stall_step_m: float = 0.00055
    bore_unwedge_step_m: float = -0.00060
    max_inc_table_down_m: float = 0.0018
    max_inc_spiral_axial_m: float = 0.0016
    max_inc_bore_axial_m: float = 0.0032
    max_inc_contact_rot_rad: float = 0.0120
    reaction_relief_knee_n: float = 3.10
    reaction_relief_gain_m_per_n: float = 0.00024
    reaction_max_relief_m: float = 0.00085
    enable_chamfer_rcc: bool = False
    enable_full_bore_rcc: bool = True


DEFAULT_POPULATION_GENES_23A: tuple[PopulationCandidateGene23A, ...] = (
    PopulationCandidateGene23A(
        candidate_id="cand_0_v0216_anchor_gentle",
        family_tag="anchor_l6_h4",
        history_len_l=6,
        horizon_h=4,
        sadl_cov_weight=0.10,
        lr=3.6e-4,
        train_hazard_force_n=4.60,
        spinal_force_cushion_n=3.85,
        critic_target_force_n=3.95,
        critic_contact_gate_n=3.10,
        critic_step_size=0.16,
        d4b_step_size=0.28,
        d4b_trigger_force_n=2.65,
        d4b_trigger_prob=0.52,
        wall_contact_rot_rl_scale=0.35,
        spiral_preload_max_m=0.00172,
        spiral_preload_min_m=0.00128,
        spiral_outer_r_max_m=0.0162,
        spiral_expand_after_ticks=34,
        bore_free_step_m=0.0065,
        bore_drag_min_step_m=0.0016,
        max_inc_table_down_m=0.0022,
        max_inc_spiral_axial_m=0.0020,
        max_inc_bore_axial_m=0.0040,
        max_inc_contact_rot_rad=0.0150,
        reaction_relief_knee_n=3.55,
        reaction_relief_gain_m_per_n=0.00020,
        reaction_max_relief_m=0.00075,
        enable_chamfer_rcc=False,
        enable_full_bore_rcc=False,
    ),
    PopulationCandidateGene23A(
        candidate_id="cand_1_fast_reflex_l4_h3",
        family_tag="fast_l4_h3",
        history_len_l=4,
        horizon_h=3,
        sadl_cov_weight=0.11,
        lr=4.2e-4,
        train_hazard_force_n=4.10,
        spinal_force_cushion_n=3.25,
        critic_target_force_n=3.40,
        critic_contact_gate_n=2.10,
        critic_step_size=0.22,
        d4b_step_size=0.38,
        d4b_trigger_force_n=1.85,
        d4b_trigger_prob=0.40,
        spiral_preload_max_m=0.00150,
        spiral_preload_min_m=0.00110,
        bore_free_step_m=0.0044,
        bore_drag_min_step_m=0.0011,
        max_inc_table_down_m=0.0016,
        max_inc_spiral_axial_m=0.0015,
        max_inc_bore_axial_m=0.0028,
        reaction_relief_knee_n=2.85,
        reaction_relief_gain_m_per_n=0.00028,
        reaction_max_relief_m=0.00090,
        enable_chamfer_rcc=False,
        enable_full_bore_rcc=True,
    ),
    PopulationCandidateGene23A(
        candidate_id="cand_2_balanced_pomdp_l6_h4",
        family_tag="balanced_l6_h4",
        history_len_l=6,
        horizon_h=4,
        sadl_cov_weight=0.12,
        lr=3.8e-4,
        train_hazard_force_n=4.20,
        spinal_force_cushion_n=3.35,
        critic_target_force_n=3.50,
        critic_contact_gate_n=2.20,
        critic_step_size=0.20,
        d4b_step_size=0.36,
        d4b_trigger_force_n=1.95,
        d4b_trigger_prob=0.42,
        spiral_preload_max_m=0.00154,
        spiral_preload_min_m=0.00112,
        bore_free_step_m=0.0048,
        bore_drag_min_step_m=0.0012,
        max_inc_table_down_m=0.0017,
        max_inc_spiral_axial_m=0.0016,
        max_inc_bore_axial_m=0.0030,
        reaction_relief_knee_n=3.00,
        reaction_relief_gain_m_per_n=0.00025,
        reaction_max_relief_m=0.00085,
        enable_chamfer_rcc=False,
        enable_full_bore_rcc=True,
    ),
    PopulationCandidateGene23A(
        candidate_id="cand_3_deep_hist_chamfer_l8_h4",
        family_tag="chamfer_l8_h4",
        history_len_l=8,
        horizon_h=4,
        sadl_cov_weight=0.13,
        lr=3.5e-4,
        train_hazard_force_n=4.25,
        spinal_force_cushion_n=3.40,
        critic_target_force_n=3.55,
        critic_contact_gate_n=2.30,
        critic_step_size=0.20,
        d4b_step_size=0.35,
        d4b_trigger_force_n=2.05,
        d4b_trigger_prob=0.44,
        spiral_preload_max_m=0.00158,
        spiral_preload_min_m=0.00115,
        spiral_outer_r_max_m=0.0172,
        spiral_expand_after_ticks=28,
        bore_free_step_m=0.0050,
        bore_drag_min_step_m=0.0012,
        max_inc_table_down_m=0.0018,
        max_inc_spiral_axial_m=0.0016,
        max_inc_bore_axial_m=0.0032,
        reaction_relief_knee_n=3.05,
        reaction_relief_gain_m_per_n=0.00024,
        reaction_max_relief_m=0.00085,
        enable_chamfer_rcc=True,
        enable_full_bore_rcc=True,
    ),
    PopulationCandidateGene23A(
        candidate_id="cand_4_long_horizon_l6_h5",
        family_tag="anticipatory_l6_h5",
        history_len_l=6,
        horizon_h=5,
        sadl_cov_weight=0.12,
        lr=3.6e-4,
        train_hazard_force_n=4.00,
        spinal_force_cushion_n=3.15,
        critic_target_force_n=3.35,
        critic_contact_gate_n=2.00,
        critic_step_size=0.22,
        d4b_step_size=0.40,
        d4b_trigger_force_n=1.80,
        d4b_trigger_prob=0.38,
        spiral_preload_max_m=0.00148,
        spiral_preload_min_m=0.00108,
        bore_free_step_m=0.0042,
        bore_drag_min_step_m=0.0010,
        max_inc_table_down_m=0.0015,
        max_inc_spiral_axial_m=0.00145,
        max_inc_bore_axial_m=0.0026,
        reaction_relief_knee_n=2.75,
        reaction_relief_gain_m_per_n=0.00028,
        reaction_max_relief_m=0.00092,
        enable_chamfer_rcc=False,
        enable_full_bore_rcc=True,
    ),
    PopulationCandidateGene23A(
        candidate_id="cand_5_high_rank_sadl_l8_h5",
        family_tag="max_pomdp_l8_h5",
        history_len_l=8,
        horizon_h=5,
        sadl_cov_weight=0.16,
        lr=3.4e-4,
        train_hazard_force_n=4.30,
        spinal_force_cushion_n=3.45,
        critic_target_force_n=3.60,
        critic_contact_gate_n=2.35,
        critic_step_size=0.19,
        d4b_step_size=0.34,
        d4b_trigger_force_n=2.10,
        d4b_trigger_prob=0.45,
        spiral_preload_max_m=0.00160,
        spiral_preload_min_m=0.00118,
        bore_free_step_m=0.0052,
        bore_drag_min_step_m=0.0013,
        max_inc_table_down_m=0.0019,
        max_inc_spiral_axial_m=0.0017,
        max_inc_bore_axial_m=0.0033,
        reaction_relief_knee_n=3.15,
        reaction_relief_gain_m_per_n=0.00023,
        reaction_max_relief_m=0.00082,
        enable_chamfer_rcc=True,
        enable_full_bore_rcc=True,
    ),
    PopulationCandidateGene23A(
        candidate_id="cand_6_feather_strict45n_l6_h4",
        family_tag="feather_strict_l6_h4",
        history_len_l=6,
        horizon_h=4,
        sadl_cov_weight=0.12,
        lr=4.0e-4,
        train_hazard_force_n=3.80,
        spinal_force_cushion_n=2.95,
        critic_target_force_n=3.15,
        critic_contact_gate_n=1.80,
        critic_step_size=0.24,
        d4b_step_size=0.42,
        d4b_trigger_force_n=1.65,
        d4b_trigger_prob=0.35,
        spiral_preload_max_m=0.00142,
        spiral_preload_min_m=0.00104,
        bore_free_step_m=0.0038,
        bore_drag_min_step_m=0.00095,
        max_inc_table_down_m=0.00135,
        max_inc_spiral_axial_m=0.00135,
        max_inc_bore_axial_m=0.0024,
        max_inc_contact_rot_rad=0.0100,
        reaction_relief_knee_n=2.45,
        reaction_relief_gain_m_per_n=0.00032,
        reaction_max_relief_m=0.00098,
        enable_chamfer_rcc=False,
        enable_full_bore_rcc=True,
    ),
    PopulationCandidateGene23A(
        candidate_id="cand_7_holdout_unwedge_l8_h3",
        family_tag="holdout_unwedge_l8_h3",
        history_len_l=8,
        horizon_h=3,
        sadl_cov_weight=0.14,
        lr=3.7e-4,
        train_hazard_force_n=4.35,
        spinal_force_cushion_n=3.50,
        critic_target_force_n=3.65,
        critic_contact_gate_n=2.45,
        critic_step_size=0.18,
        d4b_step_size=0.32,
        d4b_trigger_force_n=2.20,
        d4b_trigger_prob=0.46,
        wall_contact_rot_rl_scale=0.26,
        spiral_preload_max_m=0.00164,
        spiral_preload_min_m=0.00120,
        spiral_outer_r_max_m=0.0174,
        spiral_expand_after_ticks=26,
        bore_free_step_m=0.0055,
        bore_drag_min_step_m=0.00135,
        bore_unwedge_step_m=-0.00075,
        max_inc_table_down_m=0.0019,
        max_inc_spiral_axial_m=0.00175,
        max_inc_bore_axial_m=0.0035,
        reaction_relief_knee_n=3.25,
        reaction_relief_gain_m_per_n=0.00022,
        reaction_max_relief_m=0.00080,
        enable_chamfer_rcc=True,
        enable_full_bore_rcc=True,
    ),
)


class NonPrivilegedWristFTLeadEstimator23A:
    """Onboard 4-tick free-air wrist F/T bias tare + 1st-order LPF lead compensator (zero shortcuts)."""

    USES_PROPRIO = False
    USES_QVEL = False
    USES_TCP_POS = False

    def __init__(self, *, tare_ticks: int = 4, tare_max_raw_n: float = 2.40, lead_gain: float = 0.55) -> None:
        self.tare_ticks = int(tare_ticks)
        self.tare_max_raw_n = float(tare_max_raw_n)
        self.lead_gain = float(lead_gain)
        self.reset()

    def reset(self) -> None:
        self._tare_samples: list[np.ndarray] = []
        self._bias_6d: np.ndarray = np.zeros(6, dtype=np.float64)
        self._prev_tared_6d: np.ndarray | None = None
        self.tare_locked: bool = False

    def update(
        self,
        noisy_w6: np.ndarray,
        *,
        in_free_air_approach: bool,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        raw = np.asarray(noisy_w6, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(raw)):
            z = np.zeros(6, dtype=np.float32)
            return z, z, 0.0, 0.0

        raw_fn = float(np.linalg.norm(raw[:3]))
        if (
            in_free_air_approach
            and (not self.tare_locked)
            and len(self._tare_samples) < self.tare_ticks
            and raw_fn <= self.tare_max_raw_n
        ):
            self._tare_samples.append(raw.copy())
            self._bias_6d = np.mean(np.stack(self._tare_samples, axis=0), axis=0)
            if len(self._tare_samples) >= self.tare_ticks:
                self.tare_locked = True
        elif (not in_free_air_approach) and self._tare_samples:
            self.tare_locked = True

        tared = raw - self._bias_6d
        if self._prev_tared_6d is None:
            lead = tared.copy()
        else:
            dw = np.clip(tared - self._prev_tared_6d, -3.2, 3.2)
            lead = tared + self.lead_gain * dw
        self._prev_tared_6d = tared.copy()

        f_tared = float(np.linalg.norm(tared[:3]))
        f_lead = max(f_tared, float(np.linalg.norm(lead[:3])))
        return tared.astype(np.float32), lead.astype(np.float32), f_tared, f_lead


def pack_sapien_zero_proprio_contact_24d_23a(
    w6_tared: np.ndarray,
    ibvs_6d: np.ndarray,
    prev_ibvs_6d: np.ndarray | None = None,
    *,
    in_spiral: bool = False,
    phi_frozen: bool = False,
    drop_in_latched: bool = False,
    f_lead_n: float | None = None,
) -> np.ndarray:
    """Pack 24-D spinal token strictly from tared wrist 6D F/T + visual 6D IBVS residuals (ZERO qpos/qvel/tcp)."""
    w = np.asarray(w6_tared, dtype=np.float32).reshape(6)
    ib = np.asarray(ibvs_6d, dtype=np.float32).reshape(6)
    ib_prev = ib if prev_ibvs_6d is None else np.asarray(prev_ibvs_6d, dtype=np.float32).reshape(6)
    w = np.where(np.isfinite(w), w, 0.0)
    ib = np.where(np.isfinite(ib), ib, 0.0)
    ib_prev = np.where(np.isfinite(ib_prev), ib_prev, 0.0)

    fn = float(np.linalg.norm(w[:3])) if f_lead_n is None else max(float(f_lead_n), float(np.linalg.norm(w[:3])))
    tn = float(np.linalg.norm(w[3:6]))

    c24 = np.zeros(24, dtype=np.float32)
    c24[0:6] = np.clip(w, -25.0, 25.0)
    c24[6] = 1.0
    c24[7:13] = np.clip(ib * 20.0, -4.0, 4.0)
    c24[13:19] = np.clip((ib - ib_prev) * 50.0, -4.0, 4.0)
    c24[19] = min(5.0, fn / 5.0)
    c24[20] = min(5.0, tn / 0.5)
    c24[21] = float(bool(in_spiral))
    c24[22] = float(bool(phi_frozen))
    c24[23] = float(bool(drop_in_latched))
    return c24


def resize_wrist_rgb_to_112_bchw_23a(
    rgb_in: Any,
    *,
    device: torch.device,
) -> torch.Tensor | None:
    """Convert raw SAPIEN `panda_wristcam` RGB array/tensor to `(1, 3, 112, 112)` float32 in `[0, 1]`."""
    if rgb_in is None:
        return None
    if isinstance(rgb_in, torch.Tensor):
        t = rgb_in.detach()
        if t.ndim == 3 and t.shape[-1] == 3:
            t = t.permute(2, 0, 1).unsqueeze(0)
        elif t.ndim == 3 and t.shape[0] == 3:
            t = t.unsqueeze(0)
        elif t.ndim == 4 and t.shape[-1] == 3 and t.shape[1] != 3:
            t = t.permute(0, 3, 1, 2)
        if t.ndim != 4 or t.shape[1] != 3:
            return None
        tf = t[:1].to(device=device, dtype=torch.float32)
        if float(tf.max().item()) > 1.5:
            tf = tf / 255.0
        if tf.shape[-2] != 112 or tf.shape[-1] != 112:
            tf = F.interpolate(tf, size=(112, 112), mode="bilinear", align_corners=False)
        return tf.clamp(0.0, 1.0)

    if isinstance(rgb_in, np.ndarray):
        arr = np.asarray(rgb_in)
        if arr.ndim == 4:
            arr = arr[0]
        if arr.ndim == 3 and arr.shape[2] >= 3:
            t = torch.from_numpy(np.ascontiguousarray(arr[..., :3])).permute(2, 0, 1).unsqueeze(0).to(
                device=device, dtype=torch.float32
            )
        elif arr.ndim == 3 and arr.shape[0] == 3:
            t = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).to(device=device, dtype=torch.float32)
        else:
            return None
        if arr.dtype == np.uint8 or float(t.max().item()) > 1.5:
            t = t / 255.0
        if t.shape[-2] != 112 or t.shape[-1] != 112:
            t = F.interpolate(t, size=(112, 112), mode="bilinear", align_corners=False)
        return t.clamp(0.0, 1.0)
    return None


def extract_wrist_rgb_from_live_ibvs_args_23a(
    f_args: tuple[Any, ...],
    f_kwargs: dict[str, Any],
    *,
    device: torch.device,
) -> torch.Tensor | None:
    """Extract genuine SAPIEN `panda_wristcam` RGB frame from `LivePegToHoleIBVS19A` call arguments."""
    for key in ("wrist_rgb_u8", "wrist_rgb", "wrist_rgb_bchw", "hand_rgb", "wrist_img"):
        if key in f_kwargs and f_kwargs[key] is not None:
            out = resize_wrist_rgb_to_112_bchw_23a(f_kwargs[key], device=device)
            if out is not None:
                return out

    rgb_candidates: list[Any] = []
    for item in f_args:
        if isinstance(item, torch.Tensor):
            if (item.ndim == 4 and item.shape[1] == 3) or (item.ndim == 3 and item.shape[-1] == 3):
                rgb_candidates.append(item)
        elif isinstance(item, np.ndarray):
            if (item.ndim == 3 and item.shape[-1] >= 3 and item.shape[0] >= 32) or (
                item.ndim == 4 and item.shape[-1] >= 3 and item.shape[1] >= 32
            ):
                rgb_candidates.append(item)
    if not rgb_candidates:
        return None
    return resize_wrist_rgb_to_112_bchw_23a(rgb_candidates[-1], device=device)


def _build_zero_proprio_peg_camera_xml_23a(
    *,
    clearance_mm: float,
    hole_dy_m: float,
    hole_dz_m: float,
    hole_dpitch_deg: float,
    hole_dyaw_deg: float,
    friction_mu: float = 0.24,
) -> str:
    hx = 0.045
    pw = 0.015
    b_half = pw + 0.0005 * float(clearance_mm)
    w_thk = 0.040
    b_half_len = 0.040
    outer_span = b_half + 2.0 * w_thk
    wall_offset = b_half + w_thk
    return f"""<mujoco model="phase23a_zero_proprio_peg_foundry">
  <compiler angle="degree"/>
  <option timestep="0.002" integrator="implicitfast" iterations="30" solver="Newton" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="128" offheight="128"/>
  </visual>
  <default>
    <geom friction="{friction_mu:.4f} 0.004 0.0001" solref="0.005 1.0" solimp="0.93 0.98 0.001"/>
  </default>
  <worldbody>
    <light pos="0.04 0.04 0.42" dir="0.2 -0.1 -1.0" diffuse="0.92 0.92 0.92"/>
    <geom name="bg_floor" type="plane" pos="0 0 0" size="0.5 0.5 0.01" rgba="0.16 0.19 0.24 1"/>
    <body name="bore_housing" pos="0.100 {hole_dy_m:.6f} {0.150 + hole_dz_m:.6f}" euler="0 {hole_dpitch_deg:.4f} {hole_dyaw_deg:.4f}">
      <geom name="wall_top" type="box" pos="{b_half_len:.5f} 0 {wall_offset:.6f}" size="{b_half_len:.5f} {outer_span:.6f} {w_thk:.5f}" rgba="0.26 0.50 0.84 1"/>
      <geom name="wall_bot" type="box" pos="{b_half_len:.5f} 0 {-wall_offset:.6f}" size="{b_half_len:.5f} {outer_span:.6f} {w_thk:.5f}" rgba="0.22 0.44 0.76 1"/>
      <geom name="wall_left" type="box" pos="{b_half_len:.5f} {wall_offset:.6f} 0" size="{b_half_len:.5f} {w_thk:.5f} {b_half:.6f}" rgba="0.32 0.60 0.90 1"/>
      <geom name="wall_right" type="box" pos="{b_half_len:.5f} {-wall_offset:.6f} 0" size="{b_half_len:.5f} {w_thk:.5f} {b_half:.6f}" rgba="0.32 0.60 0.90 1"/>
      <geom name="wall_back" type="box" pos="0.084 0 0" size="0.004 {outer_span:.6f} {outer_span:.6f}" rgba="0.10 0.18 0.30 1"/>
    </body>
    <body name="peg_carrier" pos="0.089 0.0 0.150000" gravcomp="1">
      <joint name="tx" type="slide" axis="1 0 0" range="-0.06 0.14" damping="14.0"/>
      <joint name="ty" type="slide" axis="0 1 0" range="-0.05 0.05" damping="16.0"/>
      <joint name="tz" type="slide" axis="0 0 1" range="-0.05 0.05" damping="16.0"/>
      <joint name="rx" type="hinge" axis="1 0 0" range="-15 15" damping="0.40"/>
      <joint name="ry" type="hinge" axis="0 1 0" range="-15 15" damping="0.40"/>
      <joint name="rz" type="hinge" axis="0 0 1" range="-15 15" damping="0.40"/>
      <body name="peg_body" pos="0 0 0" gravcomp="1">
        <camera name="wrist_cam" pos="-0.078 0.015 0.055" xyaxes="-0.18 -0.98 0 0.52 -0.09 0.85" fovy="60"/>
        <geom name="peg_geom" type="box" pos="{-hx:.5f} 0 0" size="{hx:.5f} {pw:.5f} {pw:.5f}" mass="0.22" rgba="0.93 0.48 0.18 1"/>
        <site name="peg_tip_site" pos="0 0 0" size="0.002"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act_tx" joint="tx" kp="540" forcerange="-22 22"/>
    <position name="act_ty" joint="ty" kp="500" forcerange="-22 22"/>
    <position name="act_tz" joint="tz" kp="500" forcerange="-22 22"/>
    <position name="act_rx" joint="rx" kp="6.5" forcerange="-3.0 3.0"/>
    <position name="act_ry" joint="ry" kp="6.5" forcerange="-3.0 3.0"/>
    <position name="act_rz" joint="rz" kp="6.5" forcerange="-3.0 3.0"/>
  </actuator>
</mujoco>
"""


def harvest_real_mujoco_egl_master_bank_23a(
    mujoco_mod: Any,
    *,
    seeds_p21a: Sequence[int],
    seeds_p22: Sequence[int],
    history_l_max: int = MASTER_HISTORY_L_MAX_23A,
    horizon_h_max: int = MASTER_HORIZON_H_MAX_23A,
    img_size: int = 112,
    base_hazard_force_n: float = 4.20,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Harvest real MuJoCo 3.11.0 + EGL `112x112` `wrist_cam` sequences at master `(L_max=8, H_max=5)`."""
    assert_real_physics_engine_for_d4b(mujoco_mod)
    g_p21a = guard_phase21_eval_seeds(seeds_p21a, mode="train_p21a")
    g_p22 = guard_phase21_eval_seeds(seeds_p22, mode="train_p22")

    L = int(history_l_max)
    H = int(horizon_h_max)
    sz = int(img_size)
    all_seeds = [(int(s), "train_p21a") for s in seeds_p21a] + [(int(s), "train_p22") for s in seeds_p22]

    rgb0_list: list[np.ndarray] = []
    hist_list: list[np.ndarray] = []
    acts_h_list: list[np.ndarray] = []
    rgb_seq_list: list[np.ndarray] = []
    wrench_seq_list: list[np.ndarray] = []
    jam_seq_list: list[np.ndarray] = []
    boundary_records: list[BoundaryTrajectoryRecord] = []

    def _render_chw(rend: Any, data_obj: Any) -> np.ndarray:
        rend.update_scene(data_obj, camera="wrist_cam")
        hwc = rend.render()
        return (np.transpose(hwc, (2, 0, 1)).astype(np.float32) / 255.0).copy()

    for idx, (sd, _) in enumerate(all_seeds):
        rng = np.random.default_rng(sd * 313 + 17)
        clr = (0.55, 0.95, 1.45)[idx % 3]
        h_dy = float(rng.uniform(-0.0068, 0.0068))
        h_dz = float(rng.uniform(-0.0068, 0.0068))
        xml = _build_zero_proprio_peg_camera_xml_23a(
            clearance_mm=clr,
            hole_dy_m=h_dy,
            hole_dz_m=h_dz,
            hole_dpitch_deg=float(rng.uniform(-0.90, 0.90)),
            hole_dyaw_deg=float(rng.uniform(-0.90, 0.90)),
            friction_mu=float(rng.uniform(0.18, 0.31)),
        )
        m_peg = mujoco_mod.MjModel.from_xml_string(xml)
        d_peg = mujoco_mod.MjData(m_peg)
        in_bore_mode = idx % 3 == 2
        d_peg.qpos[0] = 0.0155 if in_bore_mode else 0.0112
        d_peg.qpos[1] = (h_dy + float(rng.uniform(-0.0003, 0.0003))) if in_bore_mode else float(rng.uniform(-0.005, 0.005))
        d_peg.qpos[2] = (h_dz + float(rng.uniform(-0.0003, 0.0003))) if in_bore_mode else float(rng.uniform(-0.005, 0.005))
        mujoco_mod.mj_forward(m_peg, d_peg)
        tip_sid = mujoco_mod.mj_name2id(m_peg, mujoco_mod.mjtObj.mjOBJ_SITE, "peg_tip_site")
        vis_bias = rng.normal(0.0, 0.0024, size=3)

        rend_peg = mujoco_mod.Renderer(m_peg, height=sz, width=sz)
        try:
            hist_tokens: list[np.ndarray] = []
            prev_a8 = np.zeros(8, dtype=np.float32)
            prev_ib6: np.ndarray | None = None
            for _ in range(L):
                a_warm = np.clip(rng.normal(0.0, 0.35, size=8), -1.0, 1.0).astype(np.float32)
                q_cmd = d_peg.qpos[:6].copy()
                q_cmd[0] += 0.0013 + 0.0036 * float(a_warm[0])
                q_cmd[1:3] += 0.0026 * a_warm[1:3]
                d_peg.ctrl[:] = q_cmd
                for _ in range(5):
                    d_peg.xfrc_applied[:, :] = 0.0
                    mujoco_mod.mj_step(m_peg, d_peg)

                w6_on_ee = np.asarray(d_peg.qfrc_constraint[:6], dtype=np.float64) + rng.normal(0.0, 0.06, size=6)
                tip_pos = d_peg.site_xpos[tip_sid].copy()
                est_hole = np.array([0.100, h_dy, 0.150 + h_dz], dtype=np.float64) + vis_bias
                ib6 = np.zeros(6, dtype=np.float32)
                ib6[:3] = (est_hole - tip_pos).astype(np.float32)
                ib6[3:6] = (-d_peg.qpos[3:6] + rng.normal(0.0, 0.003, size=3)).astype(np.float32)
                in_b = bool(tip_pos[0] >= 0.1012)
                in_sp = bool((not in_b) and float(np.linalg.norm(w6_on_ee[:3])) >= 0.45)
                c24 = pack_sapien_zero_proprio_contact_24d_23a(
                    w6_on_ee.astype(np.float32),
                    ib6,
                    prev_ib6,
                    in_spiral=in_sp,
                    phi_frozen=in_b,
                    drop_in_latched=in_b,
                )
                prev_ib6 = ib6.copy()
                hist_tokens.append(np.concatenate([c24, prev_a8], axis=0))
                prev_a8 = a_warm

            rgb_0 = _render_chw(rend_peg, d_peg)
            w6_0 = np.asarray(d_peg.qfrc_constraint[:6], dtype=np.float64).tolist()
            boundary_records.append(
                BoundaryTrajectoryRecord(
                    track="track_a_peg",
                    seed=int(sd),
                    step_idx=L * 5,
                    wrench_6d=tuple(round(float(x), 4) for x in w6_0),  # type: ignore[arg-type]
                    action_norm=round(float(np.linalg.norm(prev_a8)), 4),
                    hazard_flag=bool(np.linalg.norm(w6_0[:3]) > float(base_hazard_force_n)),
                    regime_tag=("hover_rescan", "spiral_contact", "bore_admittance")[idx % 3],
                    uses_privileged_state=False,
                )
            )

            a0_cand = np.clip(rng.uniform(-1.0, 1.0, size=8), -1.0, 1.0).astype(np.float32)
            a0_cand[0] = float(rng.uniform(0.40, 1.0)) if (idx % 2 == 0) else float(rng.uniform(-0.85, 0.08))

            acts_h = np.zeros((H, 8), dtype=np.float32)
            rgbs_h = np.zeros((H, 3, sz, sz), dtype=np.float32)
            wrenches_h = np.zeros((H, 6), dtype=np.float32)
            jams_h = np.zeros(H, dtype=np.float32)

            for h_i in range(H):
                prev_x = float(d_peg.qpos[0])
                a_hi = (a0_cand * (0.88 ** h_i)).astype(np.float32)
                acts_h[h_i] = a_hi
                q_cmd = d_peg.qpos[:6].copy()
                q_cmd[0] += 0.0018 + 0.0095 * float(a_hi[0])
                q_cmd[1:3] += 0.0040 * a_hi[1:3]
                q_cmd[3:6] = np.clip(d_peg.qpos[3:6] + 0.045 * a_hi[3:6], -0.20, 0.20)
                d_peg.ctrl[:] = q_cmd
                for _ in range(5):
                    d_peg.xfrc_applied[:, :] = 0.0
                    mujoco_mod.mj_step(m_peg, d_peg)
                w6_next = np.asarray(d_peg.qfrc_constraint[:6], dtype=np.float32)
                dx_ax = float(d_peg.qpos[0]) - prev_x
                fn_next = float(np.linalg.norm(w6_next[:3]))
                rgbs_h[h_i] = _render_chw(rend_peg, d_peg)
                wrenches_h[h_i] = w6_next
                jams_h[h_i] = float(fn_next > 3.2 and dx_ax < 0.00022)

            rgb0_list.append(rgb_0)
            hist_list.append(np.stack(hist_tokens, axis=0).astype(np.float32))
            acts_h_list.append(acts_h)
            rgb_seq_list.append(rgbs_h)
            wrench_seq_list.append(wrenches_h)
            jam_seq_list.append(jams_h)
        finally:
            rend_peg.close()

    b_meta = validate_boundary_trajectory_batch(boundary_records, for_world_model_training=True)
    arrays = {
        "rgb0": np.stack(rgb0_list, axis=0).astype(np.float32),
        "hist_blc": np.stack(hist_list, axis=0).astype(np.float32),
        "acts_bhd": np.stack(acts_h_list, axis=0).astype(np.float32),
        "rgb_seq": np.stack(rgb_seq_list, axis=0).astype(np.float32),
        "wrench_seq": np.stack(wrench_seq_list, axis=0).astype(np.float32),
        "jam_seq": np.stack(jam_seq_list, axis=0).astype(np.float32),
    }
    meta = {
        "schema": CONTACT_BANK_SCHEMA_VERSION_23A,
        "history_l_max": L,
        "horizon_h_max": H,
        "train_p21a_guard": g_p21a,
        "train_p22_guard": g_p22,
        "boundary_validation": b_meta,
        "mujoco_egl_trajectories": int(arrays["rgb0"].shape[0]),
        "synthetic_trajectories": 0,
        "uses_proprio_in_c24": False,
    }
    return arrays, meta


def build_sapien_master_sliding_windows_23a(
    episode_streams: Sequence[list[dict[str, Any]]],
    *,
    history_l_max: int = MASTER_HISTORY_L_MAX_23A,
    horizon_h_max: int = MASTER_HORIZON_H_MAX_23A,
    stride: int = 2,
) -> dict[str, np.ndarray]:
    """Convert recorded live SAPIEN 3.0.3 Vulkan episode streams into master `(L_max=8, H_max=5)` windows."""
    L = int(history_l_max)
    H = int(horizon_h_max)
    rgb0_rows: list[np.ndarray] = []
    hist_rows: list[np.ndarray] = []
    acts_rows: list[np.ndarray] = []
    rgb_seq_rows: list[np.ndarray] = []
    w_seq_rows: list[np.ndarray] = []
    jam_seq_rows: list[np.ndarray] = []
    ep_idx_rows: list[int] = []

    for ep_i, stream in enumerate(episode_streams):
        m = len(stream)
        if m < L + H + 1:
            continue
        for t_idx in range(L - 1, m - H, max(1, int(stride))):
            cur_rgb = stream[t_idx].get("rgb_112_chw")
            if cur_rgb is None:
                continue
            hist_toks = [
                np.concatenate([stream[k]["c24"], stream[k]["prev_a8"]], axis=0).astype(np.float32)
                for k in range(t_idx - L + 1, t_idx + 1)
            ]
            acts_h = np.stack([stream[t_idx + h]["a8"] for h in range(H)], axis=0).astype(np.float32)
            rgbs_h = np.stack(
                [
                    stream[t_idx + h + 1]["rgb_112_chw"]
                    if stream[t_idx + h + 1].get("rgb_112_chw") is not None
                    else cur_rgb
                    for h in range(H)
                ],
                axis=0,
            ).astype(np.float32)
            w_h = np.stack([stream[t_idx + h + 1]["w6_tared"] for h in range(H)], axis=0).astype(np.float32)
            jam_h = np.asarray(
                [float(bool(stream[t_idx + h + 1].get("jammed", False))) for h in range(H)],
                dtype=np.float32,
            )
            rgb0_rows.append(cur_rgb.astype(np.float32))
            hist_rows.append(np.stack(hist_toks, axis=0))
            acts_rows.append(acts_h)
            rgb_seq_rows.append(rgbs_h)
            w_seq_rows.append(w_h)
            jam_seq_rows.append(jam_h)
            ep_idx_rows.append(int(ep_i))

    if not rgb0_rows:
        return {}
    return {
        "rgb0": np.stack(rgb0_rows, axis=0).astype(np.float32),
        "hist_blc": np.stack(hist_rows, axis=0).astype(np.float32),
        "acts_bhd": np.stack(acts_rows, axis=0).astype(np.float32),
        "rgb_seq": np.stack(rgb_seq_rows, axis=0).astype(np.float32),
        "wrench_seq": np.stack(w_seq_rows, axis=0).astype(np.float32),
        "jam_seq": np.stack(jam_seq_rows, axis=0).astype(np.float32),
        "ep_idx": np.asarray(ep_idx_rows, dtype=np.int32),
    }


def compute_contact_bank_quantile_stats_23a(
    master_ds: dict[str, np.ndarray],
    critic_ds: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute `[q01, q50, q95, q99]` physical wrench & action normalization quantiles for `meta_stats_q01_q99.json`."""
    w = np.asarray(master_ds["wrench_seq"], dtype=np.float64).reshape(-1, 6)
    f_norm = np.linalg.norm(w[:, :3], axis=-1)
    t_norm = np.linalg.norm(w[:, 3:6], axis=-1)
    acts = np.asarray(master_ds["acts_bhd"], dtype=np.float64).reshape(-1, 8)
    cf = np.asarray(critic_ds["target_force_n"], dtype=np.float64).reshape(-1)
    return {
        "schema": CONTACT_BANK_SCHEMA_VERSION_23A,
        "master_windows_total": int(master_ds["rgb0"].shape[0]),
        "critic_transitions_total": int(cf.shape[0]),
        "wrench_6d_q01": [round(float(x), 5) for x in np.quantile(w, 0.01, axis=0)],
        "wrench_6d_q99": [round(float(x), 5) for x in np.quantile(w, 0.99, axis=0)],
        "force_norm_quantiles_n": {
            "q01": round(float(np.quantile(f_norm, 0.01)), 4),
            "q50": round(float(np.quantile(f_norm, 0.50)), 4),
            "q95": round(float(np.quantile(f_norm, 0.95)), 4),
            "q99": round(float(np.quantile(f_norm, 0.99)), 4),
        },
        "torque_norm_quantiles_nm": {
            "q01": round(float(np.quantile(t_norm, 0.01)), 5),
            "q50": round(float(np.quantile(t_norm, 0.50)), 5),
            "q95": round(float(np.quantile(t_norm, 0.95)), 5),
            "q99": round(float(np.quantile(t_norm, 0.99)), 5),
        },
        "action_8d_q01": [round(float(x), 5) for x in np.quantile(acts, 0.01, axis=0)],
        "action_8d_q99": [round(float(x), 5) for x in np.quantile(acts, 0.99, axis=0)],
        "critic_force_quantiles_n": {
            "q01": round(float(np.quantile(cf, 0.01)), 4),
            "q50": round(float(np.quantile(cf, 0.50)), 4),
            "q95": round(float(np.quantile(cf, 0.95)), 4),
            "q99": round(float(np.quantile(cf, 0.99)), 4),
        },
    }


def slice_candidate_lh_dataset_23a(
    master_ds: dict[str, np.ndarray],
    *,
    history_len_l: int,
    horizon_h: int,
    hazard_force_n: float,
) -> dict[str, np.ndarray]:
    """Slice a master `(L_max=8, H_max=5)` contact bank into a candidate's `(L, H)` + hazard threshold."""
    L = int(history_len_l)
    H = int(horizon_h)
    hist_full = np.asarray(master_ds["hist_blc"], dtype=np.float32)
    acts_full = np.asarray(master_ds["acts_bhd"], dtype=np.float32)
    rgb_seq_full = np.asarray(master_ds["rgb_seq"], dtype=np.float32)
    w_seq_full = np.asarray(master_ds["wrench_seq"], dtype=np.float32)
    jam_full = (
        np.asarray(master_ds["jam_seq"], dtype=np.float32)
        if "jam_seq" in master_ds
        else np.zeros(w_seq_full.shape[:2], dtype=np.float32)
    )

    if L > hist_full.shape[1] or H > acts_full.shape[1]:
        raise ValueError(
            f"Requested (L={L}, H={H}) exceeds master bank ({hist_full.shape[1]}, {acts_full.shape[1]})"
        )

    w_h = w_seq_full[:, :H, :]
    f_h = np.linalg.norm(w_h[:, :, :3], axis=-1)
    haz_h = ((f_h > float(hazard_force_n)) | (jam_full[:, :H] > 0.5)).astype(np.float32)

    return {
        "rgb0": np.asarray(master_ds["rgb0"], dtype=np.float32),
        "hist_blc": hist_full[:, -L:, :],
        "acts_bhd": acts_full[:, :H, :],
        "rgb_seq": rgb_seq_full[:, :H, :, :, :],
        "wrench_seq": w_h,
        "hazard_seq": haz_h,
    }


@torch.no_grad()
def benchmark_joint_candidate_50hz_latency_23a(
    critic: DifferentiableForceJammingCritic21B,
    mapper: HistoryRolloutDualGuardrailMapper22B,
    *,
    gene: PopulationCandidateGene23A,
    device: torch.device,
    sample_rgb_112: torch.Tensor,
    warmup_iters: int = 30,
    timed_iters: int = 150,
) -> dict[str, Any]:
    """Benchmark serialized `D3b Critic + D4b (L, H) FP16 CUDA-Graph` 50 Hz fast-loop latency."""
    mapper.reset_history()
    mapper.update_slow_visual_guardrail_10hz(sample_rgb_112.to(device=device, dtype=torch.float32))
    s16 = np.zeros(16, dtype=np.float32)
    s16[6] = -2.6
    s16[15] = 0.26
    a8 = np.array([0.45, 0.12, -0.08, 0.05, -0.04, 0.02, 0.0, 0.0], dtype=np.float32)
    c24_t = torch.zeros((1, 24), device=device, dtype=torch.float32)
    c24_t[0, 0] = -2.6
    c24_t[0, 6] = 1.0
    prev_a_t = torch.zeros((1, 8), device=device, dtype=torch.float32)

    for _ in range(int(warmup_iters)):
        a_d3, _ = project_residual_action_force_critic_21b(
            critic,
            s16,
            a8,
            device=device,
            target_force_n=gene.critic_target_force_n,
            contact_gate_n=gene.critic_contact_gate_n,
        )
        h_blc = mapper.push_contact_observation(c24_t, prev_a_t)
        a_d3_t = torch.from_numpy(a_d3).unsqueeze(0).to(device=device, dtype=torch.float32)
        prev_a_t, _ = mapper.step_fast_spinal_guardrail_50hz(h_blc, a_d3_t, step_size=gene.d4b_step_size, num_iters=1)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    samples_ms: list[float] = []
    for _ in range(int(timed_iters)):
        t_start = time.perf_counter()
        a_d3, _ = project_residual_action_force_critic_21b(
            critic,
            s16,
            a8,
            device=device,
            target_force_n=gene.critic_target_force_n,
            contact_gate_n=gene.critic_contact_gate_n,
        )
        h_blc = mapper.push_contact_observation(c24_t, prev_a_t)
        a_d3_t = torch.from_numpy(a_d3).unsqueeze(0).to(device=device, dtype=torch.float32)
        prev_a_t, _ = mapper.step_fast_spinal_guardrail_50hz(h_blc, a_d3_t, step_size=gene.d4b_step_size, num_iters=1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        samples_ms.append((time.perf_counter() - t_start) * 1000.0)

    arr = np.asarray(samples_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50.0))
    p95 = float(np.percentile(arr, 95.0))
    return {
        "spinal_backend": mapper.spinal_backend_name,
        "timed_iterations": int(timed_iters),
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_le_2ms_target_ok": bool(p50 <= JOINT_50HZ_P50_TARGET_MS_23A),
        "p50_le_5ms_redline_ok": bool(p50 <= SPINAL_BUDGET_MS_P22),
    }


def train_single_population_candidate_a100_23a(
    gene: PopulationCandidateGene23A,
    *,
    train_master_ds: dict[str, np.ndarray],
    val_sapien_master_ds: dict[str, np.ndarray],
    critic_ds: dict[str, np.ndarray],
    device: torch.device,
    acjepa_steps: int = 240,
    acjepa_batch_size: int = 128,
    critic_steps: int = 320,
    rng_seed: int = 23001,
) -> dict[str, Any]:
    """Train one `(D3b Critic + D4b (L, H) AC-JEPA)` candidate using A100 Tensor Cores (`TF32` + `BF16` AMP)."""
    t_start = time.perf_counter()
    torch.manual_seed(int(rng_seed))

    c_forces = np.asarray(critic_ds["target_force_n"], dtype=np.float32)
    c_jams_base = np.asarray(critic_ds["target_jam"], dtype=np.float32)
    c_jams_gene = ((c_forces > float(gene.train_hazard_force_n)) | (c_jams_base > 0.5)).astype(np.float32)
    cand_critic_ds = {
        "state_16d": critic_ds["state_16d"],
        "action_8d": critic_ds["action_8d"],
        "target_force_n": c_forces,
        "target_jam": c_jams_gene,
    }
    critic, critic_meta = train_force_jamming_critic_from_transitions_21b(
        cand_critic_ds,
        device=device,
        steps=int(critic_steps),
        batch_size=min(128, int(c_forces.shape[0])),
    )

    ds_train = slice_candidate_lh_dataset_23a(
        train_master_ds,
        history_len_l=gene.history_len_l,
        horizon_h=gene.horizon_h,
        hazard_force_n=gene.train_hazard_force_n,
    )
    ds_val = slice_candidate_lh_dataset_23a(
        val_sapien_master_ds,
        history_len_l=gene.history_len_l,
        horizon_h=gene.horizon_h,
        hazard_force_n=gene.train_hazard_force_n,
    )

    tcfg = JointBoundaryTrainConfig22B(
        history_len_l=int(gene.history_len_l),
        rollout_horizon_h=int(gene.horizon_h),
        train_steps=int(acjepa_steps),
        batch_size=int(acjepa_batch_size),
        lr=float(gene.lr),
        eval_force_limit_n=float(gene.train_hazard_force_n),
        spinal_safety_cushion_n=float(gene.spinal_force_cushion_n),
    )
    mcfg = VisuoWrenchACJEPAConfig22(
        force_limit_n=float(gene.train_hazard_force_n),
        sadl_cov_weight=float(gene.sadl_cov_weight),
    )
    model = HistoryRolloutVisuoWrenchACJEPA22B(mcfg, tcfg).to(device)
    total_params = model.count_total_parameters()
    trainable_params = model.count_trainable_parameters()
    param_band_ok = bool(TARGET_PARAM_MIN_P22 <= total_params <= TARGET_PARAM_MAX_P22)
    if not param_band_ok:
        raise RuntimeError(f"Candidate {gene.candidate_id} params {total_params} outside [15M, 25M].")

    t_rgb0 = torch.from_numpy(ds_train["rgb0"]).to(device)
    t_hist = torch.from_numpy(ds_train["hist_blc"]).to(device)
    t_acts = torch.from_numpy(ds_train["acts_bhd"]).to(device)
    t_rgb_seq = torch.from_numpy(ds_train["rgb_seq"]).to(device)
    t_w_seq = torch.from_numpy(ds_train["wrench_seq"]).to(device)
    t_h_seq = torch.from_numpy(ds_train["hazard_seq"]).to(device)

    n_total = int(t_rgb0.shape[0])
    H = int(gene.horizon_h)
    img_sz = int(mcfg.img_size)
    eff_bs = min(int(acjepa_batch_size), n_total)

    use_bf16_amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16_amp else torch.float32

    sadl_fn = SADLRankSupplyLoss22(var_floor=mcfg.sadl_var_floor, cov_weight=mcfg.sadl_cov_weight)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=gene.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(acjepa_steps)), eta_min=5e-5)

    model.train()
    init_loss: float | None = None
    final_loss = 0.0
    train_wrench_mae = 0.0
    for _ in range(int(acjepa_steps)):
        idx = torch.randint(0, n_total, (eff_bs,), device=device)
        b_rgb0 = t_rgb0[idx]
        b_hist = t_hist[idx]
        b_acts = t_acts[idx]
        b_rgb_seq = t_rgb_seq[idx]
        b_w_seq = t_w_seq[idx]
        b_h_seq = t_h_seq[idx]

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_bf16_amp):
            z_v0 = model.online_vis(b_rgb0)
            with torch.no_grad():
                z_v_tgt = model.target_vis(b_rgb_seq.reshape(eff_bs * H, 3, img_sz, img_sz)).reshape(eff_bs, H, -1)
            pred = model.forward_multistep_rollout(z_v0, b_hist, b_acts, predict_vis=True)
            bel = model.encode_deep_pomdp_belief(z_v0, b_hist)
            loss_lat = F.smooth_l1_loss(pred["z_vis_next_seq_bhd"].float(), z_v_tgt.float())
            loss_w = F.smooth_l1_loss(pred["wrench_hat_seq_bh6"].float(), b_w_seq)
            loss_h = F.binary_cross_entropy_with_logits(pred["hazard_logit_seq_bh"].float(), b_h_seq)
        loss_sv, _ = sadl_fn(z_v0.float())
        loss_sb, _ = sadl_fn(bel.float())
        loss = loss_lat + 1.35 * loss_w + 0.90 * loss_h + 0.625 * (loss_sv + loss_sb)
        if init_loss is None:
            init_loss = float(loss.detach().item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.update_ema_target(momentum=tcfg.ema_momentum)
        final_loss = float(loss.detach().item())
        train_wrench_mae = float(torch.abs(pred["wrench_hat_seq_bh6"].float() - b_w_seq).mean().detach().item())

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    mapper = HistoryRolloutDualGuardrailMapper22B(
        model,
        force_limit_n=gene.spinal_force_cushion_n,
        use_fp16_on_cuda=True,
        enable_cuda_graph=True,
    )

    with torch.no_grad():
        v_rgb0 = torch.from_numpy(ds_val["rgb0"]).to(device)
        v_hist = torch.from_numpy(ds_val["hist_blc"]).to(device)
        v_acts = torch.from_numpy(ds_val["acts_bhd"]).to(device)
        v_w = torch.from_numpy(ds_val["wrench_seq"]).to(device)
        v_h = torch.from_numpy(ds_val["hazard_seq"]).to(device)

        zv_val = model.online_vis(v_rgb0)
        pred_val = model.forward_multistep_rollout(zv_val, v_hist, v_acts, predict_vis=False)
        val_wrench_mae = float(torch.abs(pred_val["wrench_hat_seq_bh6"] - v_w).mean().item())
        val_probs = torch.sigmoid(pred_val["hazard_logit_seq_bh"])
        val_brier = float(((val_probs - v_h) ** 2).mean().item())

        eval_idx = torch.linspace(0, n_total - 1, steps=min(192, n_total), device=device).long()
        zv_e = model.online_vis(t_rgb0[eval_idx])
        zb_e = model.encode_deep_pomdp_belief(zv_e, t_hist[eval_idx])
        sadl_vis_rank = SADLRankSupplyLoss22.compute_effective_rank(zv_e)
        sadl_bel_rank = SADLRankSupplyLoss22.compute_effective_rank(zb_e)
        collapsed_ctrl = torch.ones_like(zb_e) * 0.2 + 1e-4 * torch.randn_like(zb_e)
        collapsed_rank = SADLRankSupplyLoss22.compute_effective_rank(collapsed_ctrl)

    latency = benchmark_joint_candidate_50hz_latency_23a(
        critic,
        mapper,
        gene=gene,
        device=device,
        sample_rgb_112=t_rgb0[:1],
        warmup_iters=25 if device.type == "cuda" else 4,
        timed_iters=120 if device.type == "cuda" else 16,
    )

    anti_collapse_ok = bool(sadl_bel_rank > 8.0 * collapsed_rank)
    offline_score = (
        100.0
        - 32.0 * val_wrench_mae
        - 24.0 * val_brier
        + 0.08 * min(140.0, sadl_bel_rank)
        - 2.0 * max(0.0, latency["p50_ms"] - 1.0)
        - (40.0 if not anti_collapse_ok else 0.0)
    )

    return {
        "candidate_id": gene.candidate_id,
        "gene": gene,
        "critic": critic,
        "model": model,
        "mapper": mapper,
        "metrics": {
            "candidate_id": gene.candidate_id,
            "family_tag": gene.family_tag,
            "gene_config": asdict(gene),
            "total_parameters": int(total_params),
            "trainable_parameters": int(trainable_params),
            "param_band_15m_25m_ok": param_band_ok,
            "history_len_l": int(gene.history_len_l),
            "rollout_horizon_h": int(gene.horizon_h),
            "bf16_amp_enabled": use_bf16_amp,
            "train_windows": int(n_total),
            "val_sapien_windows": int(ds_val["rgb0"].shape[0]),
            "synthetic_trajectories": 0,
            "critic_force_mae_n": critic_meta["final_force_mae_n"],
            "init_loss": round(float(init_loss or 0.0), 5),
            "final_loss": round(final_loss, 5),
            "train_wrench_mae_n": round(train_wrench_mae, 4),
            "heldout_sapien_wrench_mae_n": round(val_wrench_mae, 4),
            "heldout_sapien_hazard_brier": round(val_brier, 5),
            "sadl_visual_effective_rank": round(float(sadl_vis_rank), 3),
            "sadl_belief_effective_rank": round(float(sadl_bel_rank), 3),
            "collapsed_control_rank": round(float(collapsed_rank), 3),
            "anti_collapse_8x_ok": anti_collapse_ok,
            "latency_50hz": latency,
            "offline_calibration_score": round(float(offline_score), 3),
            "train_wall_s": round(time.perf_counter() - t_start, 3),
        },
    }


def train_population_candidates_a100_23a(
    genes: Sequence[PopulationCandidateGene23A],
    *,
    train_master_ds: dict[str, np.ndarray],
    val_sapien_master_ds: dict[str, np.ndarray],
    critic_ds: dict[str, np.ndarray],
    device: torch.device,
    acjepa_steps: int = 240,
    acjepa_batch_size: int = 128,
    critic_steps: int = 320,
    top_m_for_live_round1: int = 4,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Train all `K` population members on A100 and select diverse `Top-M` finalists for live SAPIEN Round 1."""
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    trained: list[dict[str, Any]] = []
    for idx, g in enumerate(genes):
        bundle = train_single_population_candidate_a100_23a(
            g,
            train_master_ds=train_master_ds,
            val_sapien_master_ds=val_sapien_master_ds,
            critic_ds=critic_ds,
            device=device,
            acjepa_steps=acjepa_steps,
            acjepa_batch_size=acjepa_batch_size,
            critic_steps=critic_steps,
            rng_seed=23100 + idx * 97,
        )
        trained.append(bundle)

    ranked = sorted(trained, key=lambda b: float(b["metrics"]["offline_calibration_score"]), reverse=True)
    selected_ids: list[str] = [genes[0].candidate_id]
    for b in ranked:
        cid = str(b["candidate_id"])
        if cid not in selected_ids and len(selected_ids) < int(top_m_for_live_round1):
            selected_ids.append(cid)
    return trained, selected_ids


@torch.no_grad()
def project_candidate_d3b_d4b_rl_action_23a(
    raw_scaled_a8: np.ndarray,
    *,
    gene: PopulationCandidateGene23A,
    w6_tared: np.ndarray,
    f_lead_n: float,
    ibvs_6d: np.ndarray,
    prev_ibvs_6d: np.ndarray | None,
    prev_exec_a8: np.ndarray,
    in_spiral_contact: bool,
    phi_frozen: bool,
    drop_in_latched: bool,
    critic: DifferentiableForceJammingCritic21B | None,
    d4b_mapper: HistoryRolloutDualGuardrailMapper22B | None,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run candidate's serialized `D3b Critic -> D4b (L, H) AC-JEPA` projection with event-triggered blending."""
    a_in = np.clip(np.asarray(raw_scaled_a8, dtype=np.float32).reshape(8), -1.0, 1.0)
    w = np.asarray(w6_tared, dtype=np.float32).reshape(6)
    ib = np.asarray(ibvs_6d, dtype=np.float32).reshape(6)

    s16 = np.zeros(16, dtype=np.float32)
    s16[0:6] = ib
    s16[6:12] = w
    s16[12] = float(bool(in_spiral_contact))
    s16[13] = float(bool(phi_frozen))
    s16[14] = float(bool(drop_in_latched))
    s16[15] = float(f_lead_n) / 10.0

    a_d3 = a_in.copy()
    d3_projected = 0.0
    if critic is not None and not (drop_in_latched or phi_frozen):
        a_d3, c_diag = project_residual_action_force_critic_21b(
            critic,
            s16,
            a_in,
            device=device,
            target_force_n=gene.critic_target_force_n,
            contact_gate_n=gene.critic_contact_gate_n,
            step_size=gene.critic_step_size,
        )
        d3_projected = float(c_diag.get("projected", 0.0))

    d4_pred_force_n = float(f_lead_n)
    d4_hazard_prob = 0.0
    d4_projected = 0.0
    a_d4 = a_d3.copy()

    if d4b_mapper is not None and d4b_mapper._cached_z_vis is not None:
        c24_np = pack_sapien_zero_proprio_contact_24d_23a(
            w,
            ib,
            prev_ibvs_6d,
            in_spiral=in_spiral_contact,
            phi_frozen=phi_frozen,
            drop_in_latched=drop_in_latched,
            f_lead_n=f_lead_n,
        )
        c24_t = torch.from_numpy(c24_np).unsqueeze(0).to(device=device, dtype=torch.float32)
        prev_t = torch.from_numpy(np.asarray(prev_exec_a8, dtype=np.float32).reshape(1, 8)).to(
            device=device, dtype=torch.float32
        )
        h_blc = d4b_mapper.push_contact_observation(c24_t, prev_t)
        probe_a = np.zeros(8, dtype=np.float32) if (drop_in_latched or phi_frozen) else a_d3
        a_d3_t = torch.from_numpy(probe_a).unsqueeze(0).to(device=device, dtype=torch.float32)
        a_safe_t, m_d4 = d4b_mapper.step_fast_spinal_guardrail_50hz(
            h_blc,
            a_d3_t,
            step_size=gene.d4b_step_size,
            num_iters=1,
            return_metrics=True,
        )
        a_d4_cand = a_safe_t.squeeze(0).detach().cpu().numpy().astype(np.float32)
        p_before = float(m_d4.get("max_rollout_hazard_prob_before", 0.0))
        p_after = float(m_d4.get("max_rollout_hazard_prob_after", 0.0))
        f_before = float(m_d4.get("max_rollout_pred_force_before_n", f_lead_n))
        f_after = float(m_d4.get("max_rollout_pred_force_after_n", f_lead_n))
        d4_hazard_prob = max(p_after, 0.70 * p_before)
        d4_pred_force_n = max(f_after, 0.80 * f_before)

        triggered = bool(
            f_lead_n >= float(gene.d4b_trigger_force_n)
            or f_before >= float(gene.spinal_force_cushion_n)
            or p_before >= float(gene.d4b_trigger_prob)
        )
        if triggered:
            over_f = max(0.0, max(f_lead_n, f_before) - float(gene.d4b_trigger_force_n))
            blend = min(0.85, max(0.25, 0.35 * over_f, p_before))
            blend_vec = np.full(8, float(blend), dtype=np.float32)
            if not in_spiral_contact:
                blend_vec[1:3] *= 0.35
            a_d4 = np.clip((1.0 - blend_vec) * a_d3 + blend_vec * a_d4_cand, -1.0, 1.0).astype(np.float32)
            if float(np.linalg.norm(a_d4 - a_d3)) > 1e-3:
                d4_projected = 1.0

    if drop_in_latched or phi_frozen:
        a_final = np.zeros(8, dtype=np.float32)
    elif in_spiral_contact:
        if f_lead_n >= float(gene.train_hazard_force_n):
            mask_wall = np.array(
                [0.0, 0.0, 0.0, gene.wall_contact_rot_rl_scale, gene.wall_contact_rot_rl_scale, gene.wall_contact_rot_rl_scale, 0.0, 0.0],
                dtype=np.float32,
            )
            a_final = (a_d4 * mask_wall).astype(np.float32)
        else:
            a_final = a_d4
    else:
        a_final = a_d4

    return a_final, {
        "d3_projected": d3_projected,
        "d4_projected": d4_projected,
        "d4_pred_force_n": round(d4_pred_force_n, 4),
        "d4_hazard_prob": round(d4_hazard_prob, 5),
    }


def compute_gene_spiral_preload_23a(
    w6_tared: np.ndarray,
    *,
    gene: PopulationCandidateGene23A,
    f_lead_n: float,
    d4_pred_force_n: float = 0.0,
) -> float:
    """Modulate spiral wall preload strictly inside `[gene.spiral_preload_min_m, gene.spiral_preload_max_m]`."""
    w = np.asarray(w6_tared, dtype=np.float64).reshape(6)
    f_cur = float(np.linalg.norm(w[:3])) if np.all(np.isfinite(w)) else 0.0
    f_eff = max(f_cur, float(f_lead_n), 0.72 * float(d4_pred_force_n))

    hi = float(gene.spiral_preload_max_m)
    lo = max(0.00100, min(hi, float(gene.spiral_preload_min_m)))
    knee = max(1.60, float(gene.reaction_relief_knee_n) - 0.55)
    span = 2.10
    if f_eff <= knee:
        return hi
    frac = min(1.0, (f_eff - knee) / span)
    return float(hi - frac * (hi - lo))


def compute_gene_bore_step_23a(
    w6_tared: np.ndarray,
    *,
    gene: PopulationCandidateGene23A,
    f_lead_n: float,
    d4_pred_force_n: float = 0.0,
    stall_ticks: int = 0,
) -> float:
    """Modulate post-latch `DROP_IN_INSERT` bore step from 3D contact force + D4b forecast."""
    if int(stall_ticks) >= 3 and (int(stall_ticks) % 4 == 3):
        return float(gene.bore_unwedge_step_m)
    if int(stall_ticks) >= 1:
        return float(gene.bore_stall_step_m)

    w = np.asarray(w6_tared, dtype=np.float64).reshape(6)
    f_norm = float(np.linalg.norm(w[:3])) if np.all(np.isfinite(w)) else 0.0
    f_eff = max(f_norm, float(f_lead_n), 0.75 * float(d4_pred_force_n))
    if f_eff <= 1.65:
        return float(gene.bore_free_step_m)
    frac = min(1.0, (f_eff - 1.65) / 2.20)
    return float(gene.bore_free_step_m - frac * (float(gene.bore_free_step_m) - float(gene.bore_drag_min_step_m)))


def compute_chamfer_pure_moment_rcc_23a(
    w6_tared: np.ndarray,
    aligned_insert_dir_world: np.ndarray,
    *,
    torque_deadband_nm: float = 0.14,
    rot_compliance_rad_per_nm: float = 0.010,
    max_rot_rad: float = 0.0035,
    rcc_lever_arm_m: float = BORE_RCC_LEVER_ARM_M_21B,
) -> tuple[np.ndarray, np.ndarray]:
    """Peg-tip pure angular moment alignment (`dp_tip == 0`) during chamfer mouth contact."""
    w = np.asarray(w6_tared, dtype=np.float64).reshape(6)
    if not np.all(np.isfinite(w)):
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)
    ins = np.asarray(aligned_insert_dir_world, dtype=np.float64).reshape(3)
    ins_n = float(np.linalg.norm(ins))
    axis = (ins / ins_n) if ins_n > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    tau = w[3:6]
    tau_perp = tau - float(np.dot(tau, axis)) * axis
    tn = float(np.linalg.norm(tau_perp))
    if tn <= float(torque_deadband_nm):
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64)

    rmag = min(float(max_rot_rad), (tn - float(torque_deadband_nm)) * float(rot_compliance_rad_per_nm))
    dr = (tau_perp / tn) * rmag
    dp_tcp = -np.cross(dr, float(rcc_lever_arm_m) * axis)
    return dp_tcp, dr


def apply_incremental_pd_force_guardrail_23a(
    act: np.ndarray,
    *,
    prev_q_cmd_7: np.ndarray | None,
    jacobian_world_6x7: np.ndarray,
    w6_tared: np.ndarray,
    f_lead_n: float,
    tcp_pos: np.ndarray | None,
    aligned_insert_dir_world: np.ndarray | None,
    act_low: np.ndarray,
    act_high: np.ndarray,
    fsm_state_str: str,
    dls_ik_fn: Any,
    gene: PopulationCandidateGene23A,
    d4_pred_force_n: float = 0.0,
) -> tuple[np.ndarray, dict[str, bool]]:
    """Gravity-preserving incremental PD force guardrail (`dq_inc = q_cmd - prev_q_cmd_7`, zero `-Z` sag)."""
    act_arr = np.asarray(act, dtype=np.float32).copy()
    if prev_q_cmd_7 is None or dls_ik_fn is None:
        return act_arr, {"table_paced": False, "step_paced": False, "reaction_relieved": False}

    q_cmd = act_arr[:7].astype(np.float64)
    q_prev = np.asarray(prev_q_cmd_7, dtype=np.float64).reshape(7)
    J = np.asarray(jacobian_world_6x7, dtype=np.float64).reshape(6, 7)
    lo7 = np.asarray(act_low, dtype=np.float64).reshape(-1)[:7]
    hi7 = np.asarray(act_high, dtype=np.float64).reshape(-1)[:7]

    dq_inc = q_cmd - q_prev
    dp_inc = J[:3, :] @ dq_inc
    dr_inc = J[3:6, :] @ dq_inc

    delta_p = np.zeros(3, dtype=np.float64)
    delta_r = np.zeros(3, dtype=np.float64)
    table_paced = False
    step_paced = False
    reaction_relieved = False

    st_upper = str(fsm_state_str).upper()
    is_post_grasp = any(tag in st_upper for tag in ("LIFT", "GUARDED", "SPIRAL", "DROP_IN", "INSERT", "RETRACT"))
    is_spiral = ("GUARDED" in st_upper or "SPIRAL" in st_upper) and ("DROP_IN" not in st_upper)
    is_bore = ("DROP_IN" in st_upper) or ("COMPLIANT_INSERTION" in st_upper)

    w = np.asarray(w6_tared, dtype=np.float64).reshape(6)
    f_vec = w[:3] if np.all(np.isfinite(w[:3])) else np.zeros(3, dtype=np.float64)
    f_norm = float(np.linalg.norm(f_vec))
    f_eff = max(f_norm, float(f_lead_n), 0.72 * float(d4_pred_force_n))

    if (not is_post_grasp) and tcp_pos is not None:
        z_cur = float(np.asarray(tcp_pos, dtype=np.float64).reshape(3)[2])
        if z_cur <= 0.036 and dp_inc[2] < -float(gene.max_inc_table_down_m):
            delta_p[2] += -float(gene.max_inc_table_down_m) - dp_inc[2]
            table_paced = True

    axis: np.ndarray | None = None
    if aligned_insert_dir_world is not None:
        ins = np.asarray(aligned_insert_dir_world, dtype=np.float64).reshape(3)
        ins_n = float(np.linalg.norm(ins))
        if ins_n > 1e-9:
            axis = ins / ins_n

    if f_eff >= 1.65 or is_spiral or is_bore:
        rn = float(np.linalg.norm(dr_inc))
        if rn > float(gene.max_inc_contact_rot_rad) and rn > 1e-12:
            delta_r = dr_inc * (float(gene.max_inc_contact_rot_rad) / rn - 1.0)
            step_paced = True

    if axis is not None and (is_spiral or is_bore):
        ax_cap = float(gene.max_inc_bore_axial_m) if is_bore else float(gene.max_inc_spiral_axial_m)
        d_ax_inc = float(np.dot(dp_inc + delta_p, axis))
        if d_ax_inc > ax_cap:
            delta_p += (ax_cap - d_ax_inc) * axis
            step_paced = True

    if f_norm > 1e-6 and f_eff > float(gene.reaction_relief_knee_n):
        n_into = -f_vec / f_norm
        dp_cur_inc = dp_inc + delta_p
        d_into_inc = float(np.dot(dp_cur_inc, n_into))
        if d_into_inc > 0.00025:
            delta_p += (0.00025 - d_into_inc) * n_into
            reaction_relieved = True
        excess_n = f_eff - float(gene.reaction_relief_knee_n)
        backoff_m = min(float(gene.reaction_max_relief_m), excess_n * float(gene.reaction_relief_gain_m_per_n))
        relief_vec = -backoff_m * n_into
        if is_post_grasp and relief_vec[2] < 0.0 and f_vec[2] > -2.5:
            relief_vec[2] = 0.0
        if float(np.linalg.norm(relief_vec)) > 1e-7:
            delta_p += relief_vec
            reaction_relieved = True

    if float(np.linalg.norm(delta_p)) > 1e-7 or float(np.linalg.norm(delta_r)) > 1e-7:
        dq_corr = np.asarray(
            dls_ik_fn(
                J,
                delta_p,
                delta_r,
                damping=0.055,
                max_pos_step_m=0.0060,
                max_rot_step_rad=0.025,
                max_dq_rad=0.030,
            ),
            dtype=np.float64,
        )[:7]
        act_arr[:7] = np.clip(q_cmd + dq_corr, lo7, hi7).astype(np.float32)

    return act_arr, {
        "table_paced": table_paced,
        "step_paced": step_paced,
        "reaction_relieved": reaction_relieved,
    }


def score_sapien_tournament_arm_23a(
    arm_d_report: dict[str, Any],
    *,
    arm_c_report: dict[str, Any] | None = None,
    target_p95_force_n: float = TARGET_SAPIEN_P95_FORCE_N_23A,
) -> dict[str, Any]:
    """Score a candidate's live SAPIEN `train_p21a` closed-loop performance."""
    sr_obj = arm_d_report.get("sr_wilson95", {})
    k_d = int(sr_obj.get("k", 0))
    n_d = max(1, int(sr_obj.get("n", 1)))
    sr_pct = 100.0 * k_d / float(n_d)
    f_stats = extract_arm_force_tail_stats_21b(arm_d_report)

    diags = arm_d_report.get("per_seed_diagnostics", []) or []
    latches = int(arm_d_report.get("drop_in_latches_total", 0))
    false_gravity_sag_count = 0
    valid_bore_engagement_count = 0
    fin_z_vals: list[float] = []
    for d in diags:
        fz = float(d.get("fin_z_mm", 0.0))
        fin_z_vals.append(fz)
        succ = bool(d.get("success", False))
        lat = bool(d.get("drop_in_latched", False))
        if (not succ) and lat and fz < -22.0:
            false_gravity_sag_count += 1
        if succ or (lat and fz >= -18.0):
            valid_bore_engagement_count += 1

    mean_fin_z_mm = float(np.mean(fin_z_vals)) if fin_z_vals else 0.0
    sr_delta_vs_c = 0.0
    if arm_c_report:
        kc = int(arm_c_report.get("sr_wilson95", {}).get("k", 0))
        nc = max(1, int(arm_c_report.get("sr_wilson95", {}).get("n", n_d)))
        sr_delta_vs_c = sr_pct - (100.0 * kc / float(nc))

    p95_excess = max(0.0, float(f_stats["p95_n"]) - float(target_p95_force_n))
    composite_fitness = (
        1.25 * sr_pct
        + 0.35 * sr_delta_vs_c
        + 14.0 * (valid_bore_engagement_count / float(n_d))
        - 3.40 * p95_excess
        - 1.15 * float(f_stats["mean_n"])
        - 22.0 * (false_gravity_sag_count / float(n_d))
    )

    return {
        "k": k_d,
        "n": n_d,
        "sr_pct": round(sr_pct, 2),
        "sr_delta_vs_reactive_arm_c_pct": round(sr_delta_vs_c, 2),
        "latches_total": latches,
        "valid_bore_engagements": valid_bore_engagement_count,
        "false_gravity_sag_latches": false_gravity_sag_count,
        "mean_fin_z_mm": round(mean_fin_z_mm, 2),
        "mean_peak_force_n": f_stats["mean_n"],
        "p95_peak_force_n": f_stats["p95_n"],
        "max_peak_force_n": f_stats["max_n"],
        "composite_fitness": round(float(composite_fitness), 3),
    }


def audit_foundry_champion_val_a_23a(
    active_arm_c: dict[str, Any],
    active_arm_d: dict[str, Any],
    holdout_arm_c: dict[str, Any],
    holdout_arm_d: dict[str, Any],
    *,
    champion_metrics: dict[str, Any],
    target_p95_force_n: float = TARGET_SAPIEN_P95_FORCE_N_23A,
    min_active24_k: int = 17,
    min_holdout24_k: int = 14,
    max_holdout_gap_pct: float = 20.85,
) -> dict[str, Any]:
    """Audit the Tournament Champion's paired `val_a` (`7800..7823` & `7824..7847`) performance."""
    act_kc = int(active_arm_c.get("sr_wilson95", {}).get("k", 0))
    act_kd = int(active_arm_d.get("sr_wilson95", {}).get("k", 0))
    hld_kc = int(holdout_arm_c.get("sr_wilson95", {}).get("k", 0))
    hld_kd = int(holdout_arm_d.get("sr_wilson95", {}).get("k", 0))

    fc_act = extract_arm_force_tail_stats_21b(active_arm_c)
    fd_act = extract_arm_force_tail_stats_21b(active_arm_d)
    fc_hld = extract_arm_force_tail_stats_21b(holdout_arm_c)
    fd_hld = extract_arm_force_tail_stats_21b(holdout_arm_d)

    act_sr_d = round(100.0 * act_kd / 24.0, 2)
    hld_sr_d = round(100.0 * hld_kd / 24.0, 2)
    gap_d_pct = round(abs(act_sr_d - hld_sr_d), 2)

    p95_act_drop_vs_v0216 = round(
        100.0
        * (VERIFIED_D3B_V6_VAL_A_SUMMARY_23A["active24_p95_force_n"] - fd_act["p95_n"])
        / VERIFIED_D3B_V6_VAL_A_SUMMARY_23A["active24_p95_force_n"],
        2,
    )
    p95_hld_drop_vs_v0216 = round(
        100.0
        * (VERIFIED_D3B_V6_VAL_A_SUMMARY_23A["holdout24_p95_force_n"] - fd_hld["p95_n"])
        / VERIFIED_D3B_V6_VAL_A_SUMMARY_23A["holdout24_p95_force_n"],
        2,
    )

    lat_info = champion_metrics.get("latency_50hz", {})
    wm_and_lat_ok = bool(
        champion_metrics.get("param_band_15m_25m_ok", False)
        and champion_metrics.get("anti_collapse_8x_ok", False)
        and lat_info.get("p50_le_5ms_redline_ok", False)
    )
    sr_non_inferior_ok = bool(
        act_kd >= min(act_kc, int(min_active24_k))
        and hld_kd >= min(hld_kc, int(min_holdout24_k))
        and gap_d_pct <= float(max_holdout_gap_pct)
    )
    strict_sub_5n_ok = bool(
        fd_act["p95_n"] <= float(target_p95_force_n) and fd_hld["p95_n"] <= float(target_p95_force_n)
    )
    force_improved_vs_reactive_ok = bool(
        fd_act["p95_n"] <= fc_act["p95_n"] and fd_hld["p95_n"] <= fc_hld["p95_n"]
    )

    return {
        "champion_id": champion_metrics.get("candidate_id"),
        "progression_comparison": {
            "tier1_d3a_v0213": VERIFIED_D3A_V4_ACTIVE24_SUMMARY_23A,
            "tier2_d3b_v0216": VERIFIED_D3B_V6_VAL_A_SUMMARY_23A,
            "tier3_pr56_unscaled_t4": VERIFIED_PR56_UNSCALED_T4_DIAGNOSTIC_23A,
            "tier4_live_arm_c_reactive_reference": {
                "active24_k": act_kc,
                "active24_sr_pct": round(100.0 * act_kc / 24.0, 2),
                "active24_force": fc_act,
                "holdout24_k": hld_kc,
                "holdout24_sr_pct": round(100.0 * hld_kc / 24.0, 2),
                "holdout24_force": fc_hld,
            },
            "tier5_a100_foundry_tournament_champion_arm_d": {
                "active24_k": act_kd,
                "active24_sr_pct": act_sr_d,
                "active24_force": fd_act,
                "holdout24_k": hld_kd,
                "holdout24_sr_pct": hld_sr_d,
                "holdout24_force": fd_hld,
                "holdout_gap_pct": gap_d_pct,
            },
        },
        "p95_force_reduction_vs_v0216_active24_pct": p95_act_drop_vs_v0216,
        "p95_force_reduction_vs_v0216_holdout24_pct": p95_hld_drop_vs_v0216,
        "world_model_and_50hz_latency_pass": wm_and_lat_ok,
        "sr_and_holdout_generalization_pass": sr_non_inferior_ok,
        "force_improved_vs_reactive_pass": force_improved_vs_reactive_ok,
        "strict_p95_sub_5n_vault_ready": strict_sub_5n_ok,
        "foundry_tournament_gate_pass": bool(
            wm_and_lat_ok and sr_non_inferior_ok and force_improved_vs_reactive_ok
        ),
    }

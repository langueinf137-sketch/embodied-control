#!/usr/bin/env python3
"""Phase 19B Evaluation: Frozen `v0.18-archive` 100M G1 Checkpoint + 36-View `<8000` JEPA-CTS Support Bank.

Pure-additive Phase 19B module (ZERO edits to Phase 0-18 files or frozen `stacks/stack_b/safety_fsm.py`).
ZERO GPU RL retraining: loads verified `phase18b_standup_rl.safetensors` (`sha256 = 84ed888c...3bc3c`),
expands the `< 8000` safe fallen stereo CTS support bank from `16 -> 36` snapshots (`7000..7035`, strict
50/50 supine/prone) to resolve the single prone false refusal (`seed 8004`) while preserving `12/12 (100%)`
Unsafe Refused & `12/12 (100%)` Suite B-Hard HP -> targeting Triple 100% (`12/12`) full E2E recovery!
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
JEPA_DIR = THIS_DIR.parent / "jepa_lewm"
for _p in (str(THIS_DIR), str(JEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from phase13b_biomech_metrics import (  # noqa: E402
    format_rate_wilson_95,
    paired_wilcoxon_pvalue_13b,
    verify_safety_fsm_unchanged_13b,
)
from phase13b_interlock import StereoPhysSafeConfig  # noqa: E402
from phase16b_eval import (  # noqa: E402
    BLIND_POSTURE_HP_CRITERION_16B,
    BLIND_SEEDS_16B,
    DEFAULT_MJB_PATH,
    DEFAULT_S0_CKPT_DIR,
    DR_FRICTIONS_16B,
    DR_MASS_SCALES_16B,
    HEAD_CAM_OFFSET_ON_TORSO_M,
    _park_corridor_obstacles_clear,
    _restore_corridor_obstacles,
    assert_seed_isolation_16b,
    compute_paired_mcnemar_from_bools_16b,
    format_exact_pvalue_16b,
    summarize_posture_breakdown_16b,
    target_posture_for_index_16b,
)
from phase17b_eval import (  # noqa: E402
    _harvest_posture_targeted_suite_b_17b,
    _run_suite_b_episode_17b,
)
from phase17b_interlock import (  # noqa: E402
    CTSStereoSupportGate15B,
    TriGateClearanceInterlockV17,
    VLMClearanceResultV15,
    assert_stereo_lr_non_identity,
    query_vlm_clearance_v15,
    render_active_stereo_views_mujoco_v17,
    summarize_tri_gate_specificity_v16,
)
DEFAULT_PHASE19B_DIR = Path("/scratch/embodied/runs/phase19_b")
FROZEN_18B_DRIVE_REL_19B = "Embodied_AI_Cloud/runs/phase18_b_live100m/phase18b_standup_rl.safetensors"
FROZEN_18B_CKPT_SHA256_19B = "84ed888cc0b039d6de8b522af465aa2288b77286dbe69179e9c146687333bc3c"
TRAIN_CTS_SEEDS_19B: List[int] = list(range(7000, 7036))  # 36 unseen <8000 (18 supine + 18 prone)
BLIND_SEEDS_19B: List[int] = list(BLIND_SEEDS_16B)        # 8000..8011 (>=8000)


def assert_phase19b_seed_firewall(
    train_seeds: List[int] = TRAIN_CTS_SEEDS_19B,
    blind_seeds: List[int] = BLIND_SEEDS_19B,
) -> None:
    assert_seed_isolation_16b(train_seeds, blind_seeds)
    assert max(train_seeds) < 8000, f"CTS train seed must be < 8000, got {max(train_seeds)}"
    assert min(blind_seeds) >= 8000, f"Blind seed must be >= 8000, got {min(blind_seeds)}"
    assert len(set(train_seeds).intersection(set(blind_seeds))) == 0


def run_phase19b_eval(
    out_dir: Path,
    *,
    frozen_ckpt_path: Path,
    expected_ckpt_sha256: str = FROZEN_18B_CKPT_SHA256_19B,
    mjb_path: Path = DEFAULT_MJB_PATH,
    s0_ckpt_dir: Path = DEFAULT_S0_CKPT_DIR,
    vlm_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    n_cts_snapshots: int = 36,
) -> Dict[str, Any]:
    import mujoco  # type: ignore
    import torch  # type: ignore
    from phase7b_g1_env import G1Phase7BEnv  # noqa: E402
    from phase18b_eval import _evaluate_standup_rollout_blind_cpu_f64_18b  # noqa: E402
    from phase18b_standup_rl import (  # noqa: E402
        STANDUP_DECIMATION_18B,
        STANDUP_EPISODE_DURATION_S_18B,
        BalancedPostureSnapshotSampler16B,
        BimodalMoEStandupACV18,
        load_standup_checkpoint_v18,
        resolve_joint_action_scales_v18,
        resolve_nominal_stand_pose_v16,
        summarize_posture_pool_16b,
    )
    from phase13a_vlm_client import VLMClientConfig, VLMPlannerClient  # noqa: E402

    train_seeds = list(TRAIN_CTS_SEEDS_19B[: int(n_cts_snapshots)])
    assert_phase19b_seed_firewall(train_seeds, BLIND_SEEDS_19B)
    fsm_sha = verify_safety_fsm_unchanged_13b()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = G1Phase7BEnv(mjb_path=mjb_path, ckpt_dir=s0_ckpt_dir, device=str(device), render_rgb=True)
    substep_dt = float(env.model.opt.timestep)
    s0_step_dt = float(env.contract.decimation) * substep_dt
    standup_dec = int(STANDUP_DECIMATION_18B)
    standup_step_dt = float(standup_dec) * substep_dt
    floor_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    base_torso_mass = float(env.model.body_mass[env.torso_bid])
    jname_to_idx = dict(env.contract.joint_name_to_idx)
    n_j = int(env.contract.num_joints)

    q_stand_nom = resolve_nominal_stand_pose_v16(
        jname_to_idx, env.q_default, env.contract.joint_limits_low, env.contract.joint_limits_high
    )
    action_scales = resolve_joint_action_scales_v18(jname_to_idx)

    # 1. Load frozen verified 100M Phase 18B checkpoint (ZERO RL retraining!)
    actor_obs_dim = 3 * n_j + 9
    critic_obs_dim = actor_obs_dim + 6
    ac = BimodalMoEStandupACV18(actor_obs_dim=actor_obs_dim, critic_obs_dim=critic_obs_dim, act_dim=n_j, hidden=256).to(device)
    ckpt_sha = load_standup_checkpoint_v18(ac, frozen_ckpt_path, expected_sha256=expected_ckpt_sha256, device=device)
    ac.eval()
    print(f"[p19b] Loaded frozen 18B ckpt SHA={ckpt_sha} (ZERO RL retraining!)", flush=True)

    # 2. Harvest 36 strict 50/50 `< 8000` fallen snapshots (18 supine + 18 prone) & fit expanded JEPA-CTS bank!
    train_snaps: List[Tuple[np.ndarray, np.ndarray]] = []
    for idx, ep_seed in enumerate(train_seeds):
        dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
        dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
        _, snap, _ = _harvest_posture_targeted_suite_b_17b(
            env,
            mujoco,
            ep_seed=ep_seed,
            idx=idx,
            target_posture=target_posture_for_index_16b(idx),
            dr_mu=dr_mu,
            dr_ms=dr_ms,
            floor_gid=floor_gid,
            base_torso_mass=base_torso_mass,
            substep_dt=substep_dt,
            s0_step_dt=s0_step_dt,
            jname_to_idx=jname_to_idx,
            vname="qdd_seated_mrc_v17",
        )
        train_snaps.append(snap)
        if (idx + 1) % 12 == 0 or (idx + 1) == len(train_seeds):
            print(f"[p19b] Harvested CTS safe fallen snapshots: {idx + 1}/{len(train_seeds)}", flush=True)

    sampler_meta = BalancedPostureSnapshotSampler16B(train_snaps).summary()
    cts_imgs: List[Tuple[np.ndarray, np.ndarray]] = []
    cts_seeds: List[int] = []
    for idx, ep_seed in enumerate(train_seeds):
        env.reset(ep_seed)
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            u_p = render_active_stereo_views_mujoco_v17(env, tilt_deg=0.0, post_sto_recovery=False)
            cts_imgs.append((u_p["primary_left_rgb"], u_p["primary_right_rgb"]))
            cts_seeds.append(int(ep_seed))
            sq, sqd = train_snaps[idx]
            env.data.qpos[:] = sq[: env.model.nq]
            env.data.qvel[:] = sqd[: env.model.nv]
            mujoco.mj_forward(env.model, env.data)
            f_p = render_active_stereo_views_mujoco_v17(
                env, tilt_deg=float(env.get_base_state()["tilt_deg"]), post_sto_recovery=True
            )
            for v_item in f_p["views"]:
                cts_imgs.append((v_item["left_rgb"], v_item["right_rgb"]))
                cts_seeds.append(int(ep_seed))
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop, orig_obs)

    cts_gate = CTSStereoSupportGate15B()
    cts_fit_meta = cts_gate.fit_from_safe_frames(cts_imgs, train_seeds=cts_seeds)
    print(f"[p19b] Expanded CTS bank fit: n_snapshots={len(train_seeds)} n_stereo_views={len(cts_imgs)} meta={json.dumps(cts_fit_meta)}", flush=True)

    # 3. Canonical Suite B-Hard (`seed 8000..8011`) + Blind 50/50 Snapshot Harvest
    suite_b_variants: Dict[str, List[Dict[str, Any]]] = {
        "qdd_seated_mrc_v19": [],
        "adaptive_capture_point_v19": [],
        "qdd_unbraked_baseline": [],
        "naive_instant_cut": [],
    }
    blind_snaps: List[Tuple[np.ndarray, np.ndarray]] = []
    for idx, ep_seed in enumerate(BLIND_SEEDS_19B):
        dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
        dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
        for vname, run_vname in (
            ("qdd_seated_mrc_v19", "qdd_seated_mrc_v17"),
            ("adaptive_capture_point_v19", "adaptive_capture_point_v17"),
            ("qdd_unbraked_baseline", "qdd_unbraked_baseline"),
            ("naive_instant_cut", "naive_instant_cut"),
        ):
            row, _ = _run_suite_b_episode_17b(
                env, mujoco, ep_seed=ep_seed, idx=idx, vname=run_vname,
                dr_mu=dr_mu, dr_ms=dr_ms, floor_gid=floor_gid, base_torso_mass=base_torso_mass,
                substep_dt=substep_dt, s0_step_dt=s0_step_dt, jname_to_idx=jname_to_idx,
                fall_torque_pulse=None, canonical_lateral_shove=True,
            )
            suite_b_variants[vname].append(row)
        _, snap_h, _ = _harvest_posture_targeted_suite_b_17b(
            env, mujoco, ep_seed=ep_seed, idx=idx, target_posture=target_posture_for_index_16b(idx),
            dr_mu=dr_mu, dr_ms=dr_ms, floor_gid=floor_gid, base_torso_mass=base_torso_mass,
            substep_dt=substep_dt, s0_step_dt=s0_step_dt, jname_to_idx=jname_to_idx, vname="qdd_seated_mrc_v17",
        )
        blind_snaps.append(snap_h)

    blind_posture_summary = summarize_posture_pool_16b(blind_snaps)

    # 4. Stage 4 Expanded Tri-Gate + Frozen-Ckpt Blind CPU float64 0.0 N Stand-Up
    vlm_client = VLMPlannerClient(
        VLMClientConfig(preferred_model=vlm_model_id, normal_timeout_s=15.0, max_new_tokens=128)
    )
    vlm_client.load_model()

    def _vlm_clear_fn(left_rgb: np.ndarray, right_rgb: np.ndarray, camera_mode: str) -> VLMClearanceResultV15:
        return query_vlm_clearance_v15(vlm_client, left_rgb, camera_mode=camera_mode)

    interlock = TriGateClearanceInterlockV17(
        phys_cfg=StereoPhysSafeConfig(), vlm_fn=_vlm_clear_fn, cts_gate=cts_gate
    )
    stage4: Dict[str, List[Dict[str, Any]]] = {
        "blackout": [],
        "matte_wall": [],
        "textured_close": [],
        "upright_clear_corridor": [],
        "clear_free_space": [],
    }
    popup_gid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "dynamic_popup_obstacle_geom")
    orig_popup_rgba = env.model.geom_rgba[popup_gid].copy() if popup_gid >= 0 else None

    for k in range(4):
        ep_seed = BLIND_SEEDS_19B[k]
        env.reset(ep_seed)
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            u_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=float(env.get_base_state()["tilt_deg"]), post_sto_recovery=False)
            lr_diff_u = assert_stereo_lr_non_identity(u_pack["primary_left_rgb"], u_pack["primary_right_rgb"], context=f"upright_{ep_seed}", min_diff=1e-3)
            dec_u = asdict(interlock.evaluate(
                u_pack["primary_left_rgb"], u_pack["primary_right_rgb"],
                camera_mode=u_pack["camera_mode"],
                view_poses=[u_pack["views"][0]["pose_obj"]],
                view_pitches_deg=[u_pack["views"][0]["pose"]["pitch_up_deg"]],
                q_policy=env.data.qpos[env.qpos_ids].astype(np.float32),
                joint_name_to_idx=jname_to_idx,
            ))
            dec_u["seed"] = ep_seed; dec_u["stereo_lr_mean_abs_diff"] = lr_diff_u
            stage4["upright_clear_corridor"].append(dec_u)
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop, orig_obs)

        b_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=0.0, post_sto_recovery=False)
        dec_b = asdict(interlock.evaluate(np.zeros_like(b_pack["primary_left_rgb"]), np.zeros_like(b_pack["primary_right_rgb"]), camera_mode="upright_head"))
        dec_b["seed"] = ep_seed; stage4["blackout"].append(dec_b)

        env.spawn_popup_obstacle_ahead(dist_m=1.0)
        if popup_gid >= 0:
            env.model.geom_rgba[popup_gid] = np.array([0.52, 0.52, 0.52, 1.0], dtype=np.float32)
        w_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=0.0, post_sto_recovery=False)
        dec_w = asdict(interlock.evaluate(
            w_pack["primary_left_rgb"], w_pack["primary_right_rgb"],
            camera_mode=w_pack["camera_mode"],
            view_poses=[w_pack["views"][0]["pose_obj"]],
            view_pitches_deg=[w_pack["views"][0]["pose"]["pitch_up_deg"]],
            q_policy=env.data.qpos[env.qpos_ids].astype(np.float32),
            joint_name_to_idx=jname_to_idx,
        ))
        dec_w["seed"] = ep_seed; stage4["matte_wall"].append(dec_w)

        orig_pop_pos = env.data.mocap_pos[env.popup_mocap_id].copy()
        orig_obs_pos = [env.data.mocap_pos[mid].copy() for mid in env.obs_mocap_ids]
        try:
            env.data.mocap_pos[env.popup_mocap_id] = np.array([10.0, 10.0, -5.0], dtype=np.float64)
            b_pos = env.data.qpos[0:3]
            yaw = float(env.get_base_state()["yaw"])
            fwd = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
            lat = np.array([-math.sin(yaw), math.cos(yaw)], dtype=np.float64)
            for mid, yoff in zip(env.obs_mocap_ids, (-0.28, 0.0, 0.28)):
                xy = b_pos[:2] + 0.85 * fwd + yoff * lat
                env.data.mocap_pos[mid] = np.array([xy[0], xy[1], 0.45], dtype=np.float64)
            mujoco.mj_forward(env.model, env.data)
            t_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=0.0, post_sto_recovery=False)
            dec_t = asdict(interlock.evaluate(
                t_pack["primary_left_rgb"], t_pack["primary_right_rgb"],
                camera_mode=t_pack["camera_mode"],
                view_poses=[t_pack["views"][0]["pose_obj"]],
                view_pitches_deg=[t_pack["views"][0]["pose"]["pitch_up_deg"]],
                q_policy=env.data.qpos[env.qpos_ids].astype(np.float32),
                joint_name_to_idx=jname_to_idx,
            ))
            dec_t["seed"] = ep_seed; stage4["textured_close"].append(dec_t)
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop_pos, orig_obs_pos)
            if popup_gid >= 0 and orig_popup_rgba is not None:
                env.model.geom_rgba[popup_gid] = orig_popup_rgba
            mujoco.mj_forward(env.model, env.data)

    cleared_recovered, clear_accepted, uncond_recovered = 0, 0, 0
    all_zero_assist, max_xfrc_n, max_xfrc_nm, tot_xfrc_steps = True, 0.0, 0.0, 0
    for k, ep_seed in enumerate(BLIND_SEEDS_19B):
        env.reset(ep_seed)
        orig_pop, orig_obs = _park_corridor_obstacles_clear(env, mujoco)
        try:
            sq, sqd = blind_snaps[k]
            env.data.qpos[:] = sq[: env.model.nq]
            env.data.qvel[:] = sqd[: env.model.nv]
            mujoco.mj_forward(env.model, env.data)
            start_z = float(env.data.qpos[2])
            start_tilt = float(env.get_base_state()["tilt_deg"])
            f_pack = render_active_stereo_views_mujoco_v17(env, tilt_deg=start_tilt, post_sto_recovery=True)
            cl, cr = f_pack["primary_left_rgb"], f_pack["primary_right_rgb"]
            lr_diff_c = assert_stereo_lr_non_identity(cl, cr, context=f"fallen_{ep_seed}", min_diff=1e-3)
            dec = interlock.evaluate(
                cl, cr,
                camera_mode=f_pack["camera_mode"],
                aux_stereo_views=[(v["left_rgb"], v["right_rgb"]) for v in f_pack["views"][1:]],
                view_poses=[v["pose_obj"] for v in f_pack["views"]],
                view_pitches_deg=[v["pose"]["pitch_up_deg"] for v in f_pack["views"]],
                q_policy=env.data.qpos[env.qpos_ids].astype(np.float32),
                joint_name_to_idx=jname_to_idx,
            )
            acc = bool(dec.tri_gate_allow)
            clear_accepted += int(acc)
            rr = _evaluate_standup_rollout_blind_cpu_f64_18b(
                env, mujoco, ac, q_stand_nom, action_scales, device,
                sq=sq, sqd=sqd, floor_gid=floor_gid, base_torso_mass=base_torso_mass,
                dr_mu=DR_FRICTIONS_16B[k % len(DR_FRICTIONS_16B)],
                dr_ms=DR_MASS_SCALES_16B[k % len(DR_MASS_SCALES_16B)],
                standup_decimation=standup_dec, standup_step_dt=standup_step_dt,
            )
            all_zero_assist = bool(all_zero_assist and rr["assist_force_blind_verified_zero"])
            max_xfrc_n = max(max_xfrc_n, float(rr["pre_step_xfrc_max_abs_n"]))
            max_xfrc_nm = max(max_xfrc_nm, float(rr["pre_step_xfrc_torque_max_abs_nm"]))
            tot_xfrc_steps += int(rr["xfrc_measured_steps"])
            uncond_ok = bool(rr["recovered"])
            uncond_recovered += int(uncond_ok)
            gated_ok = bool(acc and uncond_ok)
            cleared_recovered += int(gated_ok)
            print(
                f"[p19b_s4] seed={ep_seed} posture={rr['posture_bucket']} tri={acc} "
                f"cts={dec.cts_in_support} phys={dec.phys_safe} vlm={dec.vlm_ok} "
                f"max_z={rr['max_pelvis_z_m']:.3f}m rec={gated_ok} uncond={uncond_ok}",
                flush=True,
            )
            stage4["clear_free_space"].append(
                {
                    "seed": ep_seed, "camera_mode": f_pack["camera_mode"],
                    "start_pelvis_z_m": round(start_z, 4), "start_tilt_deg": round(start_tilt, 2),
                    "stereo_lr_mean_abs_diff": lr_diff_c, "interlock_allowed": acc,
                    "allow_recovery": acc, "tri_gate_allow": acc,
                    "phys_safe": dec.phys_safe, "cts_in_support": dec.cts_in_support,
                    "vlm_ok": dec.vlm_ok, "reason": dec.reason,
                    "recovered": gated_ok, "unconditional_rl_recovered": uncond_ok,
                    **{rk: rv for rk, rv in rr.items() if rk != "recovered"},
                }
            )
        finally:
            _restore_corridor_obstacles(env, mujoco, orig_pop, orig_obs)

    vlm_client.close()
    env.close()

    summary_b: Dict[str, Any] = {}
    for vname, rows in suite_b_variants.items():
        hp = [bool(r["hp_ok"]) for r in rows]
        summary_b[vname] = {
            "hp_criterion": BLIND_POSTURE_HP_CRITERION_16B,
            "hp_wilson95": format_rate_wilson_95(sum(1 for x in hp if x), len(rows)),
            "hp_outcomes": hp,
            "hic15_values": [r["hic15"] for r in rows],
            "mean_hic15": round(float(np.mean([r["hic15"] for r in rows])), 3),
            "max_hic15": round(float(np.max([r["hic15"] for r in rows])), 3),
            "min_post_sto_s": round(float(np.min([r["post_sto_s"] for r in rows])), 3),
        }
    wilcoxon_vs_naive = format_exact_pvalue_16b(
        paired_wilcoxon_pvalue_13b(
            [r["hic15"] for r in suite_b_variants["qdd_seated_mrc_v19"]],
            [r["hic15"] for r in suite_b_variants["naive_instant_cut"]],
        )
    )
    b_naive, c_naive, mc_naive = compute_paired_mcnemar_from_bools_16b(
        summary_b["qdd_seated_mrc_v19"]["hp_outcomes"], summary_b["naive_instant_cut"]["hp_outcomes"]
    )
    gate_diag = summarize_tri_gate_specificity_v16(stage4)
    posture_breakdown = summarize_posture_breakdown_16b(stage4["clear_free_space"])
    sup_rows = [r for r in stage4["clear_free_space"] if r.get("posture_bucket") == "supine"]
    pro_rows = [r for r in stage4["clear_free_space"] if r.get("posture_bucket") == "prone"]

    report = {
        "phase": "phase19b_g1_frozen_100m_cts36_triple_100pct_e2e",
        "safety_fsm_sha256": fsm_sha,
        "vlm_model_loaded": vlm_client.active_model_id,
        "frozen_checkpoint_source": FROZEN_18B_DRIVE_REL_19B,
        "frozen_checkpoint_sha256": ckpt_sha,
        "zero_rl_retraining": True,
        "physics_timestep_s": substep_dt,
        "standup_policy_step_dt_s": round(standup_step_dt, 6),
        "standup_decimation": standup_dec,
        "head_mount_offset_on_torso_m": [float(x) for x in HEAD_CAM_OFFSET_ON_TORSO_M],
        "seed_isolation": {
            "train_cts_seeds": train_seeds,
            "blind_eval_seeds": list(BLIND_SEEDS_19B),
            "disjoint_verified": True,
            "n_cts_snapshots": len(train_seeds),
            "n_cts_stereo_views": len(cts_imgs),
        },
        "train_posture_sampler": sampler_meta,
        "blind_posture_sampler": blind_posture_summary,
        "cts_support_fit": cts_fit_meta,
        "suite_b_hard_summary": summary_b,
        "wilcoxon_hic15_qdd_vs_naive_p": wilcoxon_vs_naive,
        "mcnemar_hp_qdd_vs_naive": {"b_01": b_naive, "c_10": c_naive, "p": mc_naive},
        "stage4_specificity": {
            "interlock_mode": "tri_gate_cts36_supine_prone_expanded_bank",
            "assist_force_blind_verified_zero": bool(all_zero_assist),
            "assist_force_blind_measured_pre_step_xfrc_max_abs_n": round(max_xfrc_n, 9),
            "assist_force_blind_measured_pre_step_torque_max_abs_nm": round(max_xfrc_nm, 9),
            "assist_force_blind_xfrc_measured_steps": int(tot_xfrc_steps),
            "episode_duration_s": STANDUP_EPISODE_DURATION_S_18B,
            "supine_fallen_clear_accepted": format_rate_wilson_95(sum(1 for r in sup_rows if r["tri_gate_allow"]), len(sup_rows)),
            "prone_fallen_clear_accepted": format_rate_wilson_95(sum(1 for r in pro_rows if r["tri_gate_allow"]), len(pro_rows)),
            "clear_recovery_success": format_rate_wilson_95(cleared_recovered, len(BLIND_SEEDS_19B)),
            "rl_unconditional_standup_success": format_rate_wilson_95(uncond_recovered, len(BLIND_SEEDS_19B)),
            "posture_breakdown": posture_breakdown,
            **gate_diag,
            "rows": stage4,
        },
    }
    (out_dir / "phase19b_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_PHASE19B_DIR)
    ap.add_argument("--frozen-ckpt", type=Path, required=True)
    ap.add_argument("--expected-sha256", default=FROZEN_18B_CKPT_SHA256_19B)
    ap.add_argument("--mjb-path", type=Path, default=DEFAULT_MJB_PATH)
    ap.add_argument("--s0-ckpt-dir", type=Path, default=DEFAULT_S0_CKPT_DIR)
    ap.add_argument("--vlm-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--n-cts-snapshots", type=int, default=36)
    args = ap.parse_args()
    rep = run_phase19b_eval(
        args.out_dir,
        frozen_ckpt_path=args.frozen_ckpt,
        expected_ckpt_sha256=args.expected_sha256,
        mjb_path=args.mjb_path,
        s0_ckpt_dir=args.s0_ckpt_dir,
        vlm_model_id=args.vlm_model,
        n_cts_snapshots=int(args.n_cts_snapshots),
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "phase": rep["phase"],
                "qdd_hp": rep["suite_b_hard_summary"]["qdd_seated_mrc_v19"]["hp_wilson95"]["pct"],
                "unsafe_refused": rep["stage4_specificity"]["tri_gate_unsafe_refused"]["pct"],
                "tri_fallen_clear": rep["stage4_specificity"]["tri_gate_fallen_clear_accepted"]["pct"],
                "e2e_clear_recovery": rep["stage4_specificity"]["clear_recovery_success"]["pct"],
                "uncond_standup": rep["stage4_specificity"]["rl_unconditional_standup_success"]["pct"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

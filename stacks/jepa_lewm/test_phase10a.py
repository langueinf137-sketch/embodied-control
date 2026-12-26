#!/usr/bin/env python3
"""Comprehensive CPU-Only Offline Unit-Test Gate for Phase 10A (18 tests).

Supports BOTH:
  - `--mac-no-torch`: runs pure-Python / NumPy / Matplotlib tests (01, 02, 15, 16, 17, 18) on Mac without torch/h5py.
  - Full suite (default): runs ALL 18 tests inside `emb-jepa-ms3:cu124` Docker / Colab CPU preflight!

Verifies ALL Phase 10A scientific, 3D BG-Rand, shard-sequential super-batching, augmented-view-consistent
V-JEPA 2-AC distillation, parity, preview, and Colab security contracts strictly offline:
   1. 100% disjoint `train_3d` vs `eval_unseen_3d` 3D BG palettes, cube red/green exclusion, opposite warmth, & textures.
   2. ManiSkill 3 / SAPIEN BG snapshot, randomize, zero cube/robot/collision mutation, bit-exact Clean restore, & fallback.
   3. Streaming `render_paired_3d_bg_for_task_demos` zero blind-seed leakage, physics alignment, & diverged-tail fallback.
   4. `plan_episode_shards` zero episode splits across 8 shards & balanced 4-task stratification per shard.
   5. `Phase10AShardedBank` selective key loading (`Arm 0/1/2`), exact fp16 shapes, & zero cross-shard bleed.
   6. Augmented-View-Consistent Dense 80-Token `V-JEPA 2-AC` distillation loss: BOTH clean (0.50) & aug (0.50) grads,
      exact 0.0 grad on dropped camera views & `has_next == 0`, zero NaNs.
   7. `REM-P4-3` bit-identical `119/119` inference init tensors & exact `5,974,120` stripped param parity across all 3 arms.
   8. 4-task tightened causal goal contract (`StackCube/Push/Pull eff_gate == 0.000%`, PickCube-only 19D gate) & 1:1:1:1 balance.
   9. End-to-end 3-arm CPU sharded GPU-local super-batch training smoke + `.safetensors` strip & `strict=True` reload.
  10. `real_3d_bg_swap` blind evaluator: paired deterministic unseen 3D scenes across arms, zero 2D overlay, & Clean restore.
  11. Exact `delta_stride_macro_steps == 1` across `replan_every=1`, `replan_every=2`, and `real_3d_bg_swap`.
  12. Pure-model timing isolation audit & hard-asserted zero non-PickCube goal coordinates in eval loop.
  13. Pooled 4-task summaries (`n=192`/`n=576`), expanded `n=48` 3D & 2D BG-Swap stats, & `write_phase10a_manifest` SHA-256.
  14. Orthogonal global-only photometric jitter & unsupervised `||Delta_phi||` token perturbation zero-leakage check.
  15. `phase10a_make_preview.py` smoke (`< 1 MB` valid 4-panel PNG w/ & w/o `--report-9a`) + inside-bar `< 20 ms` label rule.
  16. `phase10a_colab_launch.py` A100 Standard probe -> L4 fallback, zero `--high-mem`, zero `H100`, minimal `access_token` conf.
  17. `phase10a_colab_runner.py` `>= 20 GiB` honest GPU tier, `3-try 30s cooldown + 1.5s pace + post-upload verify`, `25.0s`
      settle, `validate_drive_target`, unconditional shred, zero `rclone` binary, & direct subprocess import `WORKSPACE` check.
  18. AST/source memory-safety audit: ZERO `(total_frames, 224, 224, 3)` full-dataset raw RGB allocation in RAM!
"""

from __future__ import annotations

import argparse
import ast
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent.parent
BIN_DIR = ROOT_DIR / "bin"
for _p in (str(THIS_DIR), str(BIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import phase10a_colab_launch as p10l  # noqa: E402
import phase10a_colab_runner as p10r  # noqa: E402
import phase10a_make_preview as p10prev  # noqa: E402
import phase10a_ms3_bg_rand as p10bg  # noqa: E402


# ---------------------------------------------------------------------------
# Lightweight Mock ManiSkill 3 / SAPIEN Scene Graph (No SAPIEN Needed!)
# ---------------------------------------------------------------------------

class _MockRenderMaterial:
    def __init__(self, base_color=(0.75, 0.72, 0.68, 1.0), roughness=0.5, metallic=0.0, specular=0.4, tex="ORIG_WOOD_TEX"):
        self.base_color = list(base_color)
        self.roughness = float(roughness)
        self.metallic = float(metallic)
        self.specular = float(specular)
        self.base_color_texture = tex

    def set_base_color(self, rgba):
        self.base_color = [float(x) for x in rgba]

    def set_roughness(self, r):
        self.roughness = float(r)

    def set_metallic(self, m):
        self.metallic = float(m)

    def set_specular(self, s):
        self.specular = float(s)

    def set_base_color_texture(self, tex):
        self.base_color_texture = tex


class _MockPart:
    def __init__(self, mat: _MockRenderMaterial):
        self.material = mat


class _MockShape:
    def __init__(self, mats: List[_MockRenderMaterial], direct_mat: Optional[_MockRenderMaterial] = None):
        self.parts = [_MockPart(m) for m in mats] if mats else []
        self.material = direct_mat


class _MockRenderBodyComponent:
    def __init__(self, shapes: List[_MockShape]):
        self.render_shapes = shapes


class _MockCollisionComponent:
    def __init__(self, box_half_size=(0.6, 0.6, 0.05)):
        self.box_half_size = tuple(box_half_size)


class _MockEntity:
    def __init__(self, name: str, mats: List[_MockRenderMaterial], direct_mat: Optional[_MockRenderMaterial] = None):
        self.name = name
        self._render_comp = _MockRenderBodyComponent([_MockShape(mats, direct_mat=direct_mat)])
        self._coll_comp = _MockCollisionComponent()

    def get_components(self):
        return [self._render_comp, self._coll_comp]


class _MockActor:
    def __init__(self, name: str, mats: List[_MockRenderMaterial], direct_mat: Optional[_MockRenderMaterial] = None):
        self.name = name
        self._objs = [_MockEntity(name, mats, direct_mat=direct_mat)]


class _MockDirectionalLight:
    light_type = "directional"

    def __init__(self, color=(1.0, 1.0, 1.0)):
        self.color = list(color)

    def set_color(self, c):
        self.color = [float(x) for x in c]


class _MockSubScene:
    def __init__(self):
        self.ambient_light = [0.5, 0.5, 0.5]
        self._lights = [_MockDirectionalLight([1.0, 0.98, 0.95])]
        self.render_updates = 0

    def set_ambient_light(self, rgb):
        self.ambient_light = [float(x) for x in rgb]

    def get_all_lights(self):
        return list(self._lights)

    def update_render(self):
        self.render_updates += 1


class _MockMS3Env:
    def __init__(self):
        self.table_mat = _MockRenderMaterial((0.72, 0.65, 0.55, 1.0), 0.6, 0.0, 0.35, "TABLE_WOOD_TEX")
        self.ground_mat = _MockRenderMaterial((0.35, 0.35, 0.38, 1.0), 0.8, 0.0, 0.20, "GROUND_TEX")
        self.cubeA_mat = _MockRenderMaterial((0.95, 0.05, 0.05, 1.0), 0.4, 0.0, 0.50, None)
        self.cubeB_mat = _MockRenderMaterial((0.05, 0.85, 0.08, 1.0), 0.4, 0.0, 0.50, None)
        self.robot_mat = _MockRenderMaterial((0.92, 0.92, 0.92, 1.0), 0.3, 0.2, 0.60, None)

        class _TableScene:
            pass

        self.table_scene = _TableScene()
        self.table_scene.table = _MockActor("table", [self.table_mat])
        self.table_scene.ground = _MockActor("ground", [], direct_mat=self.ground_mat)
        self.cubeA = _MockActor("cubeA", [self.cubeA_mat])
        self.cubeB = _MockActor("cubeB", [self.cubeB_mat])
        self.robot_link = _MockActor("panda_link0", [self.robot_mat])

        sub0 = _MockSubScene()

        class _Scene:
            sub_scenes = [sub0]

            def update_render(self):
                sub0.update_render()

        self.scene = _Scene()
        self.unwrapped = self


def _import_torch_suite():
    import h5py
    import torch
    from safetensors.torch import load_file as safetensors_load
    import phase10a_vjepa2_spatial_4task as p10m
    from phase4_eval_contract import BLIND_EVAL_SEEDS, EVAL_DOMAINS, PROPRIO_DIM
    from phase5b_dualview_multitask import make_goal_flow_norm_tensors, sample_view_dropout_mask
    from phase6a_4task_dualview import FOUR_TASKS, TASK_TO_IDX
    from vjepa2_ac_phase3b import set_all_seeds
    return {
        "h5py": h5py,
        "torch": torch,
        "safetensors_load": safetensors_load,
        "p10m": p10m,
        "BLIND_EVAL_SEEDS": BLIND_EVAL_SEEDS,
        "EVAL_DOMAINS": EVAL_DOMAINS,
        "PROPRIO_DIM": PROPRIO_DIM,
        "make_goal_flow_norm_tensors": make_goal_flow_norm_tensors,
        "sample_view_dropout_mask": sample_view_dropout_mask,
        "FOUR_TASKS": FOUR_TASKS,
        "TASK_TO_IDX": TASK_TO_IDX,
        "set_all_seeds": set_all_seeds,
    }


# ---------------------------------------------------------------------------
# Tests 01 & 02 (Pure NumPy/Python — run in BOTH --mac-no-torch & Docker!)
# ---------------------------------------------------------------------------

def test_01_disjoint_3d_bg_palettes_and_cube_exclusion() -> None:
    audit = p10bg.verify_disjoint_3d_bg_palettes()
    assert audit["disjoint_verified"] is True
    assert p10bg.TRAIN_3D_BG_HUE_INTERVALS == ((0.06, 0.20), (0.48, 0.64))
    assert p10bg.EVAL_UNSEEN_3D_BG_HUE_INTERVALS == ((0.40, 0.45), (0.70, 0.88))

    rng = np.random.default_rng(10001)
    cube_excl = p10bg.RED_CUBE_HUE_EXCLUSION + p10bg.GREEN_CUBE_HUE_EXCLUSION
    seen_train_pats, seen_eval_pats = set(), set()

    for _ in range(300):
        st = p10bg.sample_3d_bg_scene_spec(rng, palette_split="train_3d")
        se = p10bg.sample_3d_bg_scene_spec(rng, palette_split="eval_unseen_3d")

        # Disjoint hue intervals + cube exclusion on BOTH primary & secondary hues for BOTH table & ground!
        for surf in ("table", "ground"):
            for hk in ("hue_primary", "hue_secondary"):
                ht = st[surf][hk]
                he = se[surf][hk]
                assert p10bg.hue_in_intervals(ht, p10bg.TRAIN_3D_BG_HUE_INTERVALS)
                assert not p10bg.hue_in_intervals(ht, p10bg.EVAL_UNSEEN_3D_BG_HUE_INTERVALS)
                assert not p10bg.hue_in_intervals(ht, cube_excl)
                assert p10bg.hue_in_intervals(he, p10bg.EVAL_UNSEEN_3D_BG_HUE_INTERVALS)
                assert not p10bg.hue_in_intervals(he, p10bg.TRAIN_3D_BG_HUE_INTERVALS)
                assert not p10bg.hue_in_intervals(he, cube_excl)
            assert st[surf]["pattern"] in p10bg.TRAIN_3D_BG_PATTERNS
            assert se[surf]["pattern"] in p10bg.EVAL_UNSEEN_3D_BG_PATTERNS
            assert 0.35 <= st[surf]["roughness"] <= 0.88
            seen_train_pats.add(st[surf]["pattern"])
            seen_eval_pats.add(se[surf]["pattern"])

        # Disjoint ambient ranges & strictly opposite warmth signs!
        amb_t = st["ambient_rgb"]
        amb_e = se["ambient_rgb"]
        assert all(0.32 <= c <= 0.72 for c in amb_t), f"train_3d ambient out of [0.32,0.72]: {amb_t}"
        assert all((0.22 <= c <= 0.30) or (0.76 <= c <= 0.90) for c in amb_e), f"eval ambient leaked: {amb_e}"
        assert amb_t[0] > amb_t[2], f"train_3d must be warm (r > b): {amb_t}"
        assert amb_e[2] > amb_e[0], f"eval_unseen_3d must have opposite cool warmth (b > r): {amb_e}"

    assert seen_train_pats == set(p10bg.TRAIN_3D_BG_PATTERNS)
    assert seen_eval_pats == set(p10bg.EVAL_UNSEEN_3D_BG_PATTERNS)

    # Procedural RGBA texture synthesis check across ALL 5 patterns
    for split, pats in (("train_3d", p10bg.TRAIN_3D_BG_PATTERNS), ("eval_unseen_3d", p10bg.EVAL_UNSEEN_3D_BG_PATTERNS)):
        spec = p10bg.sample_3d_bg_scene_spec(rng, palette_split=split)
        for pat in pats:
            spec["table"]["pattern"] = pat
            tex = p10bg.generate_procedural_bg_texture_rgba(spec, surface="table", resolution=128)
            assert tex.shape == (128, 128, 4) and tex.dtype == np.uint8
            assert int(tex[..., 3].min()) == 255
            assert float(tex[..., :3].std()) > 3.0, f"Pattern {pat} produced flat degenerate texture!"
    print("[PASS] test_01_disjoint_3d_bg_palettes_and_cube_exclusion")


def test_02_ms3_bg_snapshot_randomize_and_bit_exact_restore() -> None:
    env = _MockMS3Env()
    cubeA_orig = list(env.cubeA_mat.base_color)
    cubeB_orig = list(env.cubeB_mat.base_color)
    robot_orig = list(env.robot_mat.base_color)
    table_coll_orig = env.table_scene.table._objs[0]._coll_comp.box_half_size
    table_bc_orig = list(env.table_mat.base_color)
    ground_bc_orig = list(env.ground_mat.base_color)
    amb_orig = list(env.scene.sub_scenes[0].ambient_light)
    dir_orig = list(env.scene.sub_scenes[0]._lights[0].color)

    snap = p10bg.capture_ms3_bg_snapshot(env)
    assert snap["touched_surfaces"] == ["table", "ground"]
    assert len(snap["materials"]) == 2

    rng = np.random.default_rng(10002)
    for split in ("train_3d", "eval_unseen_3d"):
        meta = p10bg.randomize_ms3_bg_materials(env, rng, palette_split=split, enable_textures=True, base_snapshot=snap)
        assert meta["table_materials_updated"] == 1 and meta["ground_materials_updated"] == 1
        assert meta["ambient_updated"] is True and meta["directional_lights_updated"] == 1
        # Table, ground, and ambient MUST change!
        assert env.table_mat.base_color != table_bc_orig
        assert env.ground_mat.base_color != ground_bc_orig
        assert env.scene.sub_scenes[0].ambient_light != amb_orig
        # Cubes, robot, and collision shapes MUST remain 100% untouched!
        assert env.cubeA_mat.base_color == cubeA_orig
        assert env.cubeB_mat.base_color == cubeB_orig
        assert env.robot_mat.base_color == robot_orig
        assert env.table_scene.table._objs[0]._coll_comp.box_half_size == table_coll_orig

    # Bit-exact Clean restore!
    rmeta = p10bg.restore_ms3_bg_materials(env, snap)
    assert rmeta["restored_materials"] == 2 and rmeta["ambient_restored"] is True
    assert rmeta["max_base_color_diff"] == 0.0
    assert np.allclose(env.table_mat.base_color, table_bc_orig, atol=1e-6)
    assert np.allclose(env.ground_mat.base_color, ground_bc_orig, atol=1e-6)
    assert env.table_mat.base_color_texture == "TABLE_WOOD_TEX"
    assert env.ground_mat.base_color_texture == "GROUND_TEX"
    assert np.allclose(env.scene.sub_scenes[0].ambient_light, amb_orig, atol=1e-6)
    assert np.allclose(env.scene.sub_scenes[0]._lights[0].color, dir_orig, atol=1e-6)
    print("[PASS] test_02_ms3_bg_snapshot_randomize_and_bit_exact_restore")


# ---------------------------------------------------------------------------
# Tests 03 - 14 (Full PyTorch + h5py CPU Suite — runs in Docker / Colab!)
# ---------------------------------------------------------------------------

def test_03_paired_3d_replay_zero_leakage_and_divergence_fallback() -> None:
    env_t = _import_torch_suite()
    h5py, torch = env_t["h5py"], env_t["torch"]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # 3a. Blind seed leakage MUST be rejected immediately!
        bad_h5 = td_p / "bad_blind.h5"
        with h5py.File(bad_h5, "w") as f:
            f.create_dataset("ep_seeds", data=np.array([3000, 8000], dtype=np.int64))
            f.create_dataset("ep_starts", data=np.array([0, 4], dtype=np.int64))
            f.create_dataset("ep_lengths", data=np.array([4, 4], dtype=np.int64))
            f.create_dataset("actions", data=np.zeros((8, 8), dtype=np.float32))
            f.create_dataset("qpos", data=np.zeros((8, 9), dtype=np.float32))
            f.create_dataset("base_pixels", data=np.zeros((8, 32, 32, 3), dtype=np.uint8))
            f.create_dataset("hand_pixels", data=np.zeros((8, 32, 32, 3), dtype=np.uint8))

        leak_caught = False
        try:
            p10bg.render_paired_3d_bg_for_task_demos(
                "PickCube-v1", bad_h5, None, torch.device("cpu"),
                ep_shard_targets=[(0, 0, 4), (0, 4, 4)],
                shard_base_aug_maps=[np.zeros((8, 256, 16), dtype=np.float16)],
                shard_hand_aug_maps=[np.zeros((8, 256, 16), dtype=np.float16)],
            )
        except AssertionError:
            leak_caught = True
        assert leak_caught, "render_paired_3d_bg_for_task_demos failed to reject blind seed 8000!"

        # 3b. 3 episodes x 6 steps: ep 0 & 1 exact qpos replay; ep 2 diverges at step 3 -> 15/18 real 3D, 3/18 fallback!
        good_h5 = td_p / "good_train.h5"
        L = 6
        qpos_gt = np.zeros((3 * L, 9), dtype=np.float32)
        for ei in range(3):
            for t in range(L):
                qpos_gt[ei * L + t] = 0.05 * t + 0.01 * ei
        with h5py.File(good_h5, "w") as f:
            f.create_dataset("ep_seeds", data=np.array([3000, 3001, 3002], dtype=np.int64))
            f.create_dataset("ep_starts", data=np.array([0, L, 2 * L], dtype=np.int64))
            f.create_dataset("ep_lengths", data=np.array([L, L, L], dtype=np.int64))
            f.create_dataset("actions", data=np.zeros((3 * L, 8), dtype=np.float32))
            f.create_dataset("qpos", data=qpos_gt)
            f.create_dataset("base_pixels", data=np.full((3 * L, 32, 32, 3), 90, dtype=np.uint8))
            f.create_dataset("hand_pixels", data=np.full((3 * L, 32, 32, 3), 110, dtype=np.uint8))

        closed_flag = {"closed": False}
        mock_env = _MockMS3Env()
        orig_table_bc = list(mock_env.table_mat.base_color)

        class _ReplayWrapper:
            def __init__(self):
                self.env = mock_env
                self.u = mock_env
                self.cur_ep = 0
                self.t = 0

            def reset(self, seed: int):
                self.cur_ep = int(seed - 3000)
                self.t = 0
                return self.read_state()

            def step_action(self, act, repeat=2):
                self.t += 1
                return self.read_state()

            def read_state(self):
                q = np.full((9,), 0.05 * self.t + 0.01 * self.cur_ep, dtype=np.float32)
                if self.cur_ep == 2 and self.t >= 3:
                    q = q + 0.25  # deliberate physics divergence on tail frames 3, 4, 5!
                return {
                    "base_rgb": np.full((32, 32, 3), 160, dtype=np.uint8),
                    "hand_rgb": np.full((32, 32, 3), 180, dtype=np.uint8),
                    "qpos": q,
                }

            def close(self):
                closed_flag["closed"] = True

        def _mock_enc(_bb, imgs, _dev, batch_size=64):
            B = len(imgs)
            out = np.zeros((B, 257, 16), dtype=np.float16)
            for i in range(B):
                out[i] = np.float16(float(imgs[i].mean()) / 255.0)
            return out

        sh0_b = np.zeros((12, 256, 16), dtype=np.float16)
        sh0_h = np.zeros((12, 256, 16), dtype=np.float16)
        sh1_b = np.zeros((6, 256, 16), dtype=np.float16)
        sh1_h = np.zeros((6, 256, 16), dtype=np.float16)

        audit = p10bg.render_paired_3d_bg_for_task_demos(
            "StackCube-v1", good_h5, None, torch.device("cpu"),
            ep_shard_targets=[(0, 0, L), (1, 0, L), (0, L, L)],
            shard_base_aug_maps=[sh0_b, sh1_b],
            shard_hand_aug_maps=[sh0_h, sh1_h],
            seed=10003,
            qpos_tol=0.03,
            env_factory=lambda _tid, _ms: _ReplayWrapper(),
            encode_fn=_mock_enc,
        )
        assert closed_flag["closed"] is True
        assert np.allclose(mock_env.table_mat.base_color, orig_table_bc, atol=1e-6), "Clean BG not restored in finally!"
        assert audit["total_frames"] == 18
        assert audit["real_3d_frames"] == 15 and audit["fallback_tail_frames"] == 3
        assert abs(audit["real_3d_replay_frame_rate"] - (15.0 / 18.0)) < 1e-5
        assert audit["diverged_episodes"] == 1
        assert audit["max_qpos_err_replayed"] < 1e-5 and audit["max_qpos_err_all"] >= 0.24
        assert float(np.abs(sh0_b).sum()) > 0.0 and float(np.abs(sh1_b).sum()) > 0.0
    print("[PASS] test_03_paired_3d_replay_zero_leakage_and_divergence_fallback")


def test_04_episode_shard_planning_zero_split_and_4task_stratification() -> None:
    env_t = _import_torch_suite()
    p10m, FOUR_TASKS, TASK_TO_IDX = env_t["p10m"], env_t["FOUR_TASKS"], env_t["TASK_TO_IDX"]

    ep_starts, ep_lengths, ep_tids, tr_mask = [], [], [], []
    off = 0
    for tid in FOUR_TASKS:
        n_ep = 32 if tid == "StackCube-v1" else 16
        for ei in range(n_ep):
            L = 20 + (ei % 7)
            ep_starts.append(off)
            ep_lengths.append(L)
            ep_tids.append(TASK_TO_IDX[tid])
            tr_mask.append(ei < int(n_ep * 0.9))
            off += L

    plan = p10m.plan_episode_shards(
        np.asarray(ep_starts, dtype=np.int64),
        np.asarray(ep_lengths, dtype=np.int64),
        np.asarray(ep_tids, dtype=np.int64),
        np.asarray(tr_mask, dtype=bool),
        num_shards=8,
    )
    assert plan["num_shards"] == 8 and plan["total_frames"] == off
    assert plan["zero_episode_splits_verified"] is True
    # Every shard MUST contain training episodes from ALL 4 tasks!
    for k in range(8):
        tr_tids = {e["tid"] for e in plan["shard_episodes"][k] if e["is_train"]}
        assert tr_tids == {0, 1, 2, 3}, f"Shard {k} missing task(s): {tr_tids}"
    # Every global episode mapped cleanly once with contiguous frame span
    assert len(plan["ep_to_shard"]) == len(ep_starts)
    assert sum(plan["shard_frame_counts"]) == off
    print("[PASS] test_04_episode_shard_planning_zero_split_and_4task_stratification")


def test_05_phase10a_sharded_bank_selective_load_and_intra_shard_integrity() -> None:
    env_t = _import_torch_suite()
    torch, p10m = env_t["torch"], env_t["p10m"]
    PROPRIO_DIM, FOUR_TASKS, TASK_TO_IDX = env_t["PROPRIO_DIM"], env_t["FOUR_TASKS"], env_t["TASK_TO_IDX"]

    rng = np.random.default_rng(10005)
    ep_starts, ep_lengths, ep_tids, tr_mask = [], [], [], []
    off = 0
    for tid in FOUR_TASKS:
        for ei in range(5):
            L = 6
            ep_starts.append(off); ep_lengths.append(L); ep_tids.append(TASK_TO_IDX[tid])
            tr_mask.append(ei < 4)
            off += L
    N = off
    plan = p10m.plan_episode_shards(
        np.asarray(ep_starts), np.asarray(ep_lengths), np.asarray(ep_tids), np.asarray(tr_mask), num_shards=4,
    )

    with tempfile.TemporaryDirectory() as td:
        sd = Path(td)
        for k in range(plan["num_shards"]):
            nk = plan["shard_frame_counts"][k]
            np.savez(
                str(sd / f"shard_{k}.npz"),
                base_clean=rng.normal(size=(nk, 256, 16)).astype(np.float16),
                hand_clean=rng.normal(size=(nk, 256, 16)).astype(np.float16),
                base_aug=rng.normal(size=(nk, 256, 16)).astype(np.float16),
                hand_aug=rng.normal(size=(nk, 256, 16)).astype(np.float16),
                vjepa2_dense80=rng.normal(size=(nk, 80, 32)).astype(np.float16),
            )
        nv = plan["total_val_frames"]
        np.savez(
            str(sd / "val_clean.npz"),
            base_clean=rng.normal(size=(nv, 256, 16)).astype(np.float16),
            hand_clean=rng.normal(size=(nv, 256, 16)).astype(np.float16),
        )
        bank = p10m.Phase10AShardedBank(sd, plan, token_dim=16, vjepa2_dim=32)
        ver = bank.verify_shards_exist_and_shapes()
        assert ver["verified"] is True and ver["num_shards"] == 4

        # Arm 0 loads ONLY clean; Arm 1 loads clean+aug; Arm 2 loads clean+aug+vjepa2
        d0 = bank.load_shard_to_device(0, torch.device("cpu"), load_aug=False, load_vjepa2=False)
        assert set(d0.keys()) == {"base_clean", "hand_clean"} and d0["base_clean"].dtype == torch.float16
        bank.release_shard(d0)
        assert len(d0) == 0

        d1 = bank.load_shard_to_device(0, torch.device("cpu"), load_aug=True, load_vjepa2=False)
        assert set(d1.keys()) == {"base_clean", "hand_clean", "base_aug", "hand_aug"}
        bank.release_shard(d1)

        d2 = bank.load_shard_to_device(0, torch.device("cpu"), load_aug=True, load_vjepa2=True)
        assert set(d2.keys()) == {"base_clean", "hand_clean", "base_aug", "hand_aug", "vjepa2_dense80"}
        bank.release_shard(d2)
    print("[PASS] test_05_phase10a_sharded_bank_selective_load_and_intra_shard_integrity")


def test_06_augmented_view_consistent_vjepa2_distill_loss_and_view_mask_isolation() -> None:
    env_t = _import_torch_suite()
    torch, p10m, set_all_seeds, PROPRIO_DIM = env_t["torch"], env_t["p10m"], env_t["set_all_seeds"], env_t["PROPRIO_DIM"]
    set_all_seeds(10006)

    pol = p10m.SpatialCrossAttnFlowPolicyV9(
        token_dim=384, num_keypoints=8, num_motion_keypoints=4, d_model=64, num_heads=4, num_blocks=2, ffn_dim=128,
        embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8,
        use_cali_idm=True, use_vjepa2_distill=True, vjepa2_dim=1408,
    )
    B = 4
    sc_t = torch.randn(B, 80, 64, requires_grad=True)
    sc_n = torch.randn(B, 80, 64, requires_grad=True)
    sa_t = torch.randn(B, 80, 64, requires_grad=True)
    sa_n = torch.randn(B, 80, 64, requires_grad=True)
    tea_t = torch.randn(B, 80, 1408)
    tea_n = torch.randn(B, 80, 1408)
    vm = torch.tensor([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    hnext = torch.tensor([1.0, 1.0, 0.0, 1.0])

    loss, parts = p10m.compute_augmented_view_consistent_vjepa2_distill_loss(
        pol, sc_t, sa_t, tea_t, vm,
        student_kv_clean_next=sc_n, student_kv_aug_next=sa_n,
        teacher_tok_next=tea_n, has_next=hnext,
        clean_weight=0.50, aug_weight=0.50, motion_weight=0.50,
    )
    assert torch.isfinite(loss)
    assert parts["clean_total"] > 0.0 and parts["aug_total"] > 0.0
    assert parts["clean_static"] > 0.0 and parts["clean_motion"] > 0.0
    assert parts["aug_static"] > 0.0 and parts["aug_motion"] > 0.0
    loss.backward()

    # Exact 0.0 gradient on dropped views for BOTH clean AND augmented student streams!
    for g_t, g_n in ((sc_t.grad, sc_n.grad), (sa_t.grad, sa_n.grad)):
        assert float(g_t[0, :16].abs().max()) == 0.0 and float(g_n[0, :16].abs().max()) == 0.0
        assert float(g_t[1, 16:].abs().max()) == 0.0 and float(g_n[1, 16:].abs().max()) == 0.0
        assert float(g_t[3, :16].abs().max()) == 0.0 and float(g_n[3, :16].abs().max()) == 0.0
        # has_next=0 on sample 2 -> exact 0.0 grad on next!
        assert float(g_n[2].abs().max()) == 0.0
        # Active views MUST receive strictly positive grads on BOTH clean AND augmented views!
        assert float(g_t[0, 16:].abs().max()) > 0.0 and float(g_n[0, 16:].abs().max()) > 0.0
        assert float(g_t[1, :16].abs().max()) > 0.0 and float(g_n[1, :16].abs().max()) > 0.0
        assert float(g_t[2, :16].abs().max()) > 0.0 and float(g_t[2, 16:].abs().max()) > 0.0
    print("[PASS] test_06_augmented_view_consistent_vjepa2_distill_loss_and_view_mask_isolation")


def test_07_rem_p4_3_bit_identical_119_tensors_and_5974120_param_parity() -> None:
    env_t = _import_torch_suite()
    torch, p10m, set_all_seeds, PROPRIO_DIM = env_t["torch"], env_t["p10m"], env_t["set_all_seeds"], env_t["PROPRIO_DIM"]

    inf_sds, full_sds, shas, counts = [], [], [], []
    for arm_name in p10m.ARM_ORDER_P10A:
        cfg = p10m.ARM_CONFIGS_P10A[arm_name]
        set_all_seeds(10900)
        m = p10m.SpatialCrossAttnFlowPolicyV9(
            token_dim=384, num_keypoints=32, num_motion_keypoints=16, d_model=256, num_heads=8, num_blocks=3, ffn_dim=1024,
            embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, num_tasks=4, task_emb_dim=32, chunk_size=8, action_dim=8,
            use_cali_idm=True, use_vjepa2_distill=(cfg["lambda_vjepa2"] > 0.0),
        )
        inf_sd = m.inference_state_dict()
        assert len(inf_sd) == p10m.EXPECTED_INFERENCE_TENSORS_V10 == 119, f"Expected 119 tensors, got {len(inf_sd)}"
        assert m.inference_param_count() == p10m.EXPECTED_INFERENCE_PARAMS_V10 == 5974120, (
            f"Expected 5,974,120 inference params, got {m.inference_param_count()}"
        )
        assert not any(p10m.is_p9a_training_only_key(k) for k in inf_sd.keys())
        inf_sds.append(inf_sd)
        full_sds.append({k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        shas.append(p10m.inference_state_checksum(m.state_dict()))
        counts.append(m.inference_param_count())

        # Strict reload into inference-only policy
        m_inf = p10m.SpatialCrossAttnFlowPolicyV9(
            token_dim=384, num_keypoints=32, num_motion_keypoints=16, d_model=256, num_heads=8, num_blocks=3, ffn_dim=1024,
            embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, num_tasks=4, task_emb_dim=32, chunk_size=8, action_dim=8,
            use_cali_idm=False, use_vjepa2_distill=False,
        )
        m_inf.load_state_dict(inf_sd, strict=True)
        assert sum(p.numel() for p in m_inf.parameters()) == 5974120

    assert shas[0] == shas[1] == shas[2]
    assert counts == [5974120, 5974120, 5974120]
    ref = inf_sds[0]
    for i in (1, 2):
        assert list(inf_sds[i].keys()) == list(ref.keys())
        assert all(torch.equal(ref[k], inf_sds[i][k]) for k in ref)
        cali_keys = [k for k in full_sds[0] if k.startswith("cali_idm_")]
        assert all(torch.equal(full_sds[0][k], full_sds[i][k]) for k in cali_keys)
    print(f"[PASS] test_07_rem_p4_3_bit_identical_119_tensors_and_5974120_param_parity (sha={shas[0][:12]})")


def test_08_causal_goal_contract_zero_push_pull_stack_and_pickcube_19d_gate() -> None:
    env_t = _import_torch_suite()
    torch, p10m = env_t["torch"], env_t["p10m"]
    PROPRIO_DIM, FOUR_TASKS, TASK_TO_IDX = env_t["PROPRIO_DIM"], env_t["FOUR_TASKS"], env_t["TASK_TO_IDX"]
    sample_view_dropout_mask = env_t["sample_view_dropout_mask"]

    rng = np.random.default_rng(10008)
    ep_counts = {"PushCube-v1": 5, "PullCube-v1": 5, "PickCube-v1": 5, "StackCube-v1": 10}
    ep_len = 10
    props, goals, is_picks, acts, qpos_l = [], [], [], [], []
    ep_starts, ep_lengths, ep_tids, tr_mask = [], [], [], []
    off = 0
    for tid in FOUR_TASKS:
        ti = TASK_TO_IDX[tid]
        for ei in range(ep_counts[tid]):
            p = rng.normal(scale=0.1, size=(ep_len, PROPRIO_DIM)).astype(np.float32)
            p[:, 7:9] = 0.040
            p[1, 7:9] = 0.009
            p[3:7, 7:9] = 0.020
            g = rng.normal(loc=0.5, scale=0.2, size=(ep_len, 3)).astype(np.float32)
            a = rng.normal(scale=0.1, size=(ep_len, 8)).astype(np.float32)
            a[:3, 7] = 1.0; a[3:7, 7] = -1.0; a[7:, 7] = 1.0
            q = rng.normal(scale=0.1, size=(ep_len, 9)).astype(np.float32)
            props.append(p); goals.append(g)
            is_picks.append(np.full((ep_len,), tid == "PickCube-v1", dtype=bool))
            acts.append(a); qpos_l.append(q)
            ep_starts.append(off); ep_lengths.append(ep_len); ep_tids.append(ti)
            tr_mask.append(ei < ep_counts[tid] - 1)
            off += ep_len

    N = off
    plan = p10m.plan_episode_shards(
        np.asarray(ep_starts), np.asarray(ep_lengths), np.asarray(ep_tids), np.asarray(tr_mask), num_shards=4,
    )
    vm0 = np.ones((N, 2), dtype=np.float32)
    vm1 = sample_view_dropout_mask(N, p_drop=0.20, generator=torch.Generator().manual_seed(10008)).numpy()
    sd = p10m.build_spatial_4task_sharded_datasets(
        [vm0, vm1],
        np.concatenate(props), np.concatenate(goals), np.concatenate(is_picks),
        np.concatenate(acts), np.concatenate(qpos_l),
        np.asarray(ep_starts), np.asarray(ep_lengths), np.asarray(ep_tids), np.asarray(tr_mask),
        shard_plan=plan, chunk_size=8,
    )
    for tid in ("PushCube-v1", "PullCube-v1", "StackCube-v1"):
        assert sd["train_gate_active_rate_by_task"][tid] == 0.0
    assert abs(sd["train_gate_active_rate_by_task"]["PickCube-v1"] - 0.4) < 1e-5
    for tid in FOUR_TASKS:
        assert abs(sd["task_sampling_mass_share"][tid] - 0.25) < 1e-5
    # Verify every shard's local indices stay strictly intra-shard
    for k, sh_d in enumerate(sd["shards"]):
        sh_len = plan["shard_frame_counts"][k]
        assert int(sh_d["tr_fidx"].max()) < sh_len and int(sh_d["tr_pidx"].max()) < sh_len and int(sh_d["tr_nidx"].max()) < sh_len
    print("[PASS] test_08_causal_goal_contract_zero_push_pull_stack_and_pickcube_19d_gate")


def test_09_sharded_3arm_cpu_training_smoke_and_strip_reload() -> None:
    env_t = _import_torch_suite()
    torch, safetensors_load, p10m = env_t["torch"], env_t["safetensors_load"], env_t["p10m"]
    PROPRIO_DIM, FOUR_TASKS, TASK_TO_IDX = env_t["PROPRIO_DIM"], env_t["FOUR_TASKS"], env_t["TASK_TO_IDX"]
    sample_view_dropout_mask, set_all_seeds = env_t["sample_view_dropout_mask"], env_t["set_all_seeds"]

    rng = np.random.default_rng(10009)
    ep_len = 8
    props, goals, is_picks, acts, qpos_l = [], [], [], [], []
    ep_starts, ep_lengths, ep_tids, tr_mask = [], [], [], []
    off = 0
    for tid in FOUR_TASKS:
        ti = TASK_TO_IDX[tid]
        for ei in range(5):
            p = rng.normal(scale=0.1, size=(ep_len, PROPRIO_DIM)).astype(np.float32)
            p[:, 7:9] = 0.020
            props.append(p)
            goals.append(rng.normal(scale=0.1, size=(ep_len, 3)).astype(np.float32))
            is_picks.append(np.full((ep_len,), tid == "PickCube-v1", dtype=bool))
            acts.append(rng.normal(scale=0.1, size=(ep_len, 8)).astype(np.float32))
            qpos_l.append(rng.normal(scale=0.1, size=(ep_len, 9)).astype(np.float32))
            ep_starts.append(off); ep_lengths.append(ep_len); ep_tids.append(ti)
            tr_mask.append(ei < 4)
            off += ep_len

    N = off
    plan = p10m.plan_episode_shards(
        np.asarray(ep_starts), np.asarray(ep_lengths), np.asarray(ep_tids), np.asarray(tr_mask), num_shards=4,
    )
    vm0 = np.ones((N, 2), dtype=np.float32)
    vm1 = sample_view_dropout_mask(N, p_drop=0.20, generator=torch.Generator().manual_seed(10009)).numpy()
    sdata = p10m.build_spatial_4task_sharded_datasets(
        [vm0, vm1],
        np.concatenate(props), np.concatenate(goals), np.concatenate(is_picks),
        np.concatenate(acts), np.concatenate(qpos_l),
        np.asarray(ep_starts), np.asarray(ep_lengths), np.asarray(ep_tids), np.asarray(tr_mask),
        shard_plan=plan, chunk_size=8,
    )

    saved_counts = []
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        sh_dir = td_p / "shards"
        sh_dir.mkdir()
        for k in range(plan["num_shards"]):
            nk = plan["shard_frame_counts"][k]
            np.savez(
                str(sh_dir / f"shard_{k}.npz"),
                base_clean=rng.normal(size=(nk, 256, 32)).astype(np.float16),
                hand_clean=rng.normal(size=(nk, 256, 32)).astype(np.float16),
                base_aug=rng.normal(size=(nk, 256, 32)).astype(np.float16),
                hand_aug=rng.normal(size=(nk, 256, 32)).astype(np.float16),
                vjepa2_dense80=rng.normal(size=(nk, 80, 64)).astype(np.float16),
            )
        nv = plan["total_val_frames"]
        np.savez(
            str(sh_dir / "val_clean.npz"),
            base_clean=rng.normal(size=(nv, 256, 32)).astype(np.float16),
            hand_clean=rng.normal(size=(nv, 256, 32)).astype(np.float16),
        )
        bank = p10m.Phase10AShardedBank(sh_dir, plan, token_dim=32, vjepa2_dim=64)

        for arm_name in p10m.ARM_ORDER_P10A:
            cfg = p10m.ARM_CONFIGS_P10A[arm_name]
            set_all_seeds(10009)
            pol = p10m.SpatialCrossAttnFlowPolicyV9(
                token_dim=32, num_keypoints=4, num_motion_keypoints=2, d_model=48, num_heads=4, num_blocks=2, ffn_dim=96,
                embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.10,
                use_cali_idm=True, use_vjepa2_distill=(cfg["lambda_vjepa2"] > 0.0), vjepa2_dim=64,
            )
            ckpt = td_p / f"flow_{arm_name}.safetensors"
            pol_inf, meta = p10m.train_spatial_4task_flow_v10_sharded(
                sdata, bank, pol, epochs=2, batch_size=16, lr=3e-4, ode_steps=2, seed=10009,
                device=torch.device("cpu"), ckpt_path=ckpt, tag=arm_name,
                use_aug=cfg["use_aug"], lambda_cali_idm=0.15,
                lambda_invar=cfg["lambda_invar"], lambda_vjepa2=cfg["lambda_vjepa2"],
            )
            assert ckpt.is_file() and meta["sharded_super_batching"] is True
            sd_disk = safetensors_load(str(ckpt))
            assert not any(p10m.is_p9a_training_only_key(k) for k in sd_disk.keys())
            assert pol_inf.cali_idm_head is None and pol_inf.vjepa2_spatial_distill_head is None
            if cfg["use_aug"]:
                assert meta["final_train_invar_loss"] > 0.0
            if cfg["lambda_vjepa2"] > 0.0:
                assert meta["final_train_vjepa2_distill_loss"] > 0.0
                assert meta["final_train_vjepa2_clean_loss"] > 0.0
                assert meta["final_train_vjepa2_aug_loss"] > 0.0
            saved_counts.append(meta["inference_policy_params"])

    assert len(set(saved_counts)) == 1
    print(f"[PASS] test_09_sharded_3arm_cpu_training_smoke_and_strip_reload (params={saved_counts[0]:,})")


def _make_mock_eval_fixture(env_t):
    torch, p10m, PROPRIO_DIM = env_t["torch"], env_t["p10m"], env_t["PROPRIO_DIM"]
    make_goal_flow_norm_tensors = env_t["make_goal_flow_norm_tensors"]
    mock_ms3 = _MockMS3Env()

    class _MockEvalWrapper:
        act_low = np.full((8,), -2.0, dtype=np.float32)
        act_high = np.full((8,), 2.0, dtype=np.float32)

        def __init__(self):
            self.env = mock_ms3
            self.u = mock_ms3
            self.t = 0
            self.seen_table_colors: List[Tuple[int, List[float]]] = []
            self.cur_seed = 0

        def read_state(self):
            val = int(self.t)
            return {
                "base_rgb": np.full((64, 64, 3), val, dtype=np.uint8),
                "hand_rgb": np.full((64, 64, 3), val + 100, dtype=np.uint8),
                "proprio_16d": np.zeros((PROPRIO_DIM,), dtype=np.float32),
                "qpos": np.zeros((9,), dtype=np.float32),
                "cube_pos": np.array([0.0, 0.0, 0.02], dtype=np.float32),
                "goal_pos": np.array([0.1, 0.1, 0.02], dtype=np.float32),
                "tcp_pose": np.array([0.0, 0.0, 0.15, 1.0, 0.0, 0.0, 0.0], dtype=np.float32),
                "is_grasped": False,
                "is_success": False,
            }

        def reset(self, seed: int):
            self.cur_seed = int(seed)
            self.t = 0
            return self.read_state()

        def step_action(self, act, repeat=2):
            if self.t == 0:
                self.seen_table_colors.append((self.cur_seed, list(mock_ms3.table_mat.base_color)))
            self.t += 1
            return self.read_state()

    class _MockDino:
        def extract_tokens(self, rgb_batch: torch.Tensor) -> torch.Tensor:
            vals = rgb_batch[:, 0, 0, 0].float().view(-1, 1, 1)
            return vals.expand(-1, 257, 384).clone()

    pol = p10m.SpatialCrossAttnFlowPolicyV9(
        token_dim=384, num_keypoints=8, num_motion_keypoints=4, d_model=64, num_heads=4, num_blocks=1, ffn_dim=128,
        embed_dim=0, proprio_dim=PROPRIO_DIM, goal_dim=4, chunk_size=8, action_dim=8, dropout=0.0,
        use_cali_idm=False, use_vjepa2_distill=False,
    )
    pol.eval()
    norm_t = make_goal_flow_norm_tensors(
        {
            "chunk_size": 8,
            "z_mean": np.zeros(1, dtype=np.float32), "z_std": np.ones(1, dtype=np.float32),
            "p_mean": np.zeros(PROPRIO_DIM, dtype=np.float32), "p_std": np.ones(PROPRIO_DIM, dtype=np.float32),
            "g_mean": np.zeros(4, dtype=np.float32), "g_std": np.ones(4, dtype=np.float32),
            "a_q01": np.full(8, -1.0, dtype=np.float32), "a_q99": np.full(8, 1.0, dtype=np.float32),
        },
        torch.device("cpu"),
    )
    return _MockEvalWrapper(), _MockDino(), pol, norm_t, mock_ms3


def test_10_real_3d_bg_swap_eval_paired_scenes_and_clean_restore() -> None:
    env_t = _import_torch_suite()
    torch, p10m, set_all_seeds = env_t["torch"], env_t["p10m"], env_t["set_all_seeds"]
    set_all_seeds(10010)
    w, dino, pol, norm_t, ms3 = _make_mock_eval_fixture(env_t)
    orig_table_bc = list(ms3.table_mat.base_color)
    orig_amb = list(ms3.scene.sub_scenes[0].ambient_light)

    # Evaluate two arms on exact same blind seeds -> MUST experience bit-identical unseen 3D scenes & restore Clean!
    r1 = p10m.evaluate_spatial_4task_domain_p10a(
        "arm_a", "StackCube-v1", "real_3d_bg_swap", w, dino, pol, norm_t,
        test_seeds=[8000, 8001], max_macro_steps=4, replan_every=1, ode_steps=2,
        use_ema=False, k_ema=0.0, k_grip=0.0, grip_window=1, device=torch.device("cpu"),
    )
    colors_a = list(w.seen_table_colors)
    w.seen_table_colors.clear()
    # After arm_a finishes, scene MUST be restored bit-exact to Clean!
    assert np.allclose(ms3.table_mat.base_color, orig_table_bc, atol=1e-6)
    assert np.allclose(ms3.scene.sub_scenes[0].ambient_light, orig_amb, atol=1e-6)

    r2 = p10m.evaluate_spatial_4task_domain_p10a(
        "arm_b", "StackCube-v1", "real_3d_bg_swap", w, dino, pol, norm_t,
        test_seeds=[8000, 8001], max_macro_steps=4, replan_every=1, ode_steps=2,
        use_ema=False, k_ema=0.0, k_grip=0.0, grip_window=1, device=torch.device("cpu"),
    )
    colors_b = list(w.seen_table_colors)
    assert colors_a == colors_b, f"Unseen 3D scenes were NOT paired across arms: {colors_a} vs {colors_b}"
    assert colors_a[0][1] != orig_table_bc and colors_a[0][1] != colors_a[1][1]
    assert r1["palette_split"] == "eval_unseen_3d" and r2["palette_split"] == "eval_unseen_3d"
    assert np.allclose(ms3.table_mat.base_color, orig_table_bc, atol=1e-6)
    print("[PASS] test_10_real_3d_bg_swap_eval_paired_scenes_and_clean_restore")


def test_11_delta_stride_eq_1_across_replan1_replan2_and_real_3d_bg_swap() -> None:
    env_t = _import_torch_suite()
    torch, p10m, set_all_seeds = env_t["torch"], env_t["p10m"], env_t["set_all_seeds"]
    set_all_seeds(10011)
    w, dino, pol, norm_t, _ms3 = _make_mock_eval_fixture(env_t)

    for dom, rep_every in (("clean_id", 2), ("clean_id", 1), ("real_3d_bg_swap", 2)):
        recorded: List[Tuple[float, float, float]] = []
        orig_sample = pol.sample_chunks

        def _spy(bt, ht, pn, gn, delta_base_tokens=None, delta_hand_tokens=None, **kw):
            recorded.append((float(bt[0, 1, 0]), float(delta_base_tokens[0, 0, 0]), float(delta_hand_tokens[0, 0, 0])))
            return orig_sample(bt, ht, pn, gn, delta_base_tokens=delta_base_tokens, delta_hand_tokens=delta_hand_tokens, **kw)

        pol.sample_chunks = _spy  # type: ignore[method-assign]
        try:
            res = p10m.evaluate_spatial_4task_domain_p10a(
                "mock_arm", "StackCube-v1", dom, w, dino, pol, norm_t,
                test_seeds=[8000], max_macro_steps=8, replan_every=rep_every, ode_steps=2,
                use_ema=False, k_ema=0.0, k_grip=0.0, grip_window=1, device=torch.device("cpu"),
            )
        finally:
            pol.sample_chunks = orig_sample  # type: ignore[method-assign]
        assert res["delta_stride_macro_steps"] == 1 and res["delta_stride_verified_all_eq_1"] is True
        assert recorded[0] == (0.0, 0.0, 0.0)
        for _sv, db, dh in recorded[1:]:
            assert abs(db - 1.0) < 1e-6 and abs(dh - 1.0) < 1e-6
    print("[PASS] test_11_delta_stride_eq_1_across_replan1_replan2_and_real_3d_bg_swap")


def test_12_pure_model_timing_isolation_and_zero_non_pickcube_goal_eval() -> None:
    env_t = _import_torch_suite()
    p10m = env_t["p10m"]
    src = inspect.getsource(p10m.evaluate_spatial_4task_domain_p10a)
    loop_src = src[src.index("for step in range("):]
    idx_pert = loop_src.index("_apply_eval_perturbation_p10a(")
    idx_t0 = loop_src.index("t0 = time.perf_counter()")
    idx_dt = loop_src.index("dt_ms = (time.perf_counter() - t0) * 1000.0")
    idx_step = loop_src.index("wrapper.step_action(")
    assert idx_pert < idx_t0 < idx_dt < idx_step, "Pure-model GPU timing boundary violated!"
    assert loop_src.count("torch.cuda.synchronize()") >= 2
    assert "assert non_pickcube_nonzero_goal_count == 0" in src
    print("[PASS] test_12_pure_model_timing_isolation_and_zero_non_pickcube_goal_eval")


def _make_synthetic_phase10a_report() -> Dict[str, Any]:
    rng = np.random.default_rng(10015)
    tasks = ("PushCube-v1", "PullCube-v1", "PickCube-v1", "StackCube-v1")
    domains = ("clean_id", "visual_ood", "partial_occlusion")
    arms = ("p10a_spatial_zeroaug_v10", "p10a_spatial_3dbg_ortho_v10", "p10a_spatial_aug_vjepa2_v10")
    seeds = list(range(8000, 8048))

    def _mk_rec(arm: str, tid: str, dom: str, p_solve: float, lat_step: float, lat_rep: float) -> Dict[str, Any]:
        eps = []
        for s in seeds:
            solved = bool(rng.random() < p_solve)
            lifted = solved or bool(rng.random() < 0.7)
            grasped = lifted or bool(rng.random() < 0.85)
            eps.append({
                "seed": int(s), "task_id": tid,
                "reached_cube": True, "grasped_cube": grasped, "lifted_cube": lifted, "solved": solved,
                "init_cube_to_goal_dist_m": 0.20,
                "final_cube_to_goal_dist_m": 0.015 if solved else float(rng.uniform(0.05, 0.18)),
                "near_stack_under_3cm": solved,
            })
        sr = float(np.mean([e["solved"] for e in eps]))
        return {
            "method": f"{arm}__{tid}__{dom}", "domain": dom, "num_episodes": len(eps),
            "success_count": int(sum(e["solved"] for e in eps)), "success_rate": round(sr, 4),
            "funnel": {
                "reached_cube_rate": 1.0,
                "grasped_cube_rate": round(float(np.mean([e["grasped_cube"] for e in eps])), 4),
                "lifted_cube_rate": round(float(np.mean([e["lifted_cube"] for e in eps])), 4),
                "solved_rate": round(sr, 4),
            },
            "mean_final_cube_to_goal_dist_m": round(float(np.mean([e["final_cube_to_goal_dist_m"] for e in eps])), 5),
            "mean_step_latency_ms": lat_step, "mean_replan_latency_ms": lat_rep,
            "delta_stride_macro_steps": 1, "episodes": eps,
        }

    eval_matrix: Dict[str, Any] = {t: {d: {} for d in domains} for t in tasks}
    for t in tasks:
        for d in domains:
            base_p = 0.78 if d == "clean_id" else (0.45 if d == "visual_ood" else 0.62)
            for i, a in enumerate(arms):
                eval_matrix[t][d][a] = _mk_rec(a, t, d, min(0.96, base_p + 0.07 * i), 18.4 + 0.3 * i, 18.4 + 0.3 * i)

    def _pair_stub(sr_a: float, sr_b: float) -> Dict[str, Any]:
        return {
            "sr_diff_pct_pts": round((sr_a - sr_b) * 100.0, 2),
            "mcnemar_exact_p_2sided": 0.004,
            "fisher_exact_p_2sided": 0.008,
            "dist_paired_t_p": 0.002,
            "funnel_stage_stats": {"solved": {"diff_pct_pts": round((sr_a - sr_b) * 100.0, 2)}},
        }

    pooled_dom: Dict[str, Any] = {}
    for d in domains:
        d_arms = {}
        for i, a in enumerate(arms):
            sr = float(np.mean([eval_matrix[t][d][a]["success_rate"] for t in tasks]))
            d_arms[a] = {
                "success_rate": round(sr, 4), "success_count": int(round(sr * len(seeds) * 4)),
                "num_episodes": len(seeds) * 4, "mean_step_latency_ms": 18.4 + 0.3 * i, "mean_replan_latency_ms": 18.4 + 0.3 * i,
            }
        pooled_dom[d] = {"arms": d_arms, "paired_stats_n192": {}}

    grand_arms = {}
    for i, a in enumerate(arms):
        sr = float(np.mean([pooled_dom[d]["arms"][a]["success_rate"] for d in domains]))
        grand_arms[a] = {
            "success_rate": round(sr, 4), "success_count": int(round(sr * len(seeds) * 12)),
            "num_episodes": len(seeds) * 12, "mean_step_latency_ms": 18.4 + 0.3 * i, "mean_replan_latency_ms": 18.4 + 0.3 * i,
        }
    grand_pooled = {
        "arms": grand_arms,
        "paired_stats_n576": {
            f"{arms[0]}__vs__{arms[1]}": _pair_stub(grand_arms[arms[0]]["success_rate"], grand_arms[arms[1]]["success_rate"]),
            f"{arms[0]}__vs__{arms[2]}": _pair_stub(grand_arms[arms[0]]["success_rate"], grand_arms[arms[2]]["success_rate"]),
            f"{arms[1]}__vs__{arms[2]}": _pair_stub(grand_arms[arms[1]]["success_rate"], grand_arms[arms[2]]["success_rate"]),
        },
    }

    r3d_arms = {a: _mk_rec(a, "StackCube-v1", "real_3d_bg_swap", 0.55 + 0.14 * i, 18.5, 18.5) for i, a in enumerate(arms)}
    r3d_vs_cl = {a: {"task_retention_vs_clean_pct": 72.0 + 11.0 * i} for i, a in enumerate(arms)}
    r2d_arms = {a: _mk_rec(a, "StackCube-v1", "bg_swap_stress", 0.52 + 0.13 * i, 18.5, 18.5) for i, a in enumerate(arms)}
    r2d_vs_cl = {a: {"task_retention_vs_clean_pct": 70.0 + 10.5 * i} for i, a in enumerate(arms)}

    abl_modes = {
        "replan2_no_ema": _mk_rec(arms[2], "StackCube-v1", "clean_id", 0.79, 11.2, 22.4),
        "replan1_no_ema": _mk_rec(arms[2], "StackCube-v1", "clean_id", 0.82, 18.8, 18.8),
        "replan1_act_ema": _mk_rec(arms[2], "StackCube-v1", "clean_id", 0.86, 18.9, 18.9),
    }

    macro_bg = {
        "dinov2_raw_phi_appearance": {"mean_act_to_bg_snr_bg12": 0.42, "mean_fork_dist_spearman_clean_vs_bg1": 0.61, "mean_cross_bg_within_fork_match_rate": 0.52},
        "dinov2_raw_delta_phi_motion": {"mean_act_to_bg_snr_bg12": 2.45, "mean_fork_dist_spearman_clean_vs_bg1": 0.94, "mean_cross_bg_within_fork_match_rate": 0.96},
        "p10a_spatial_zeroaug_v10__h_spatial": {"mean_act_to_bg_snr_bg12": 1.18, "mean_fork_dist_spearman_clean_vs_bg1": 0.84, "mean_cross_bg_within_fork_match_rate": 0.82},
        "p10a_spatial_zeroaug_v10__cali_delta_h": {"mean_act_to_bg_snr_bg12": 2.90, "mean_fork_dist_spearman_clean_vs_bg1": 0.95, "mean_cross_bg_within_fork_match_rate": 0.97},
        "p10a_spatial_3dbg_ortho_v10__h_spatial": {"mean_act_to_bg_snr_bg12": 2.15, "mean_fork_dist_spearman_clean_vs_bg1": 0.92, "mean_cross_bg_within_fork_match_rate": 0.94},
        "p10a_spatial_3dbg_ortho_v10__cali_delta_h": {"mean_act_to_bg_snr_bg12": 3.55, "mean_fork_dist_spearman_clean_vs_bg1": 0.97, "mean_cross_bg_within_fork_match_rate": 0.99},
        "p10a_spatial_aug_vjepa2_v10__h_spatial": {"mean_act_to_bg_snr_bg12": 2.55, "mean_fork_dist_spearman_clean_vs_bg1": 0.94, "mean_cross_bg_within_fork_match_rate": 0.96},
        "p10a_spatial_aug_vjepa2_v10__cali_delta_h": {"mean_act_to_bg_snr_bg12": 4.10, "mean_fork_dist_spearman_clean_vs_bg1": 0.98, "mean_cross_bg_within_fork_match_rate": 0.99},
    }

    return {
        "phase": "10A",
        "status": "PASS",
        "gpu_name": "NVIDIA L4",
        "gpu_vram_gib": 22.49,
        "best_arm": arms[2],
        "total_demo_frames": 29625,
        "real_3d_bg_replay_audit": {"real_3d_replay_frame_rate": 0.9985},
        "sharded_super_batching": {"num_shards": 8},
        "blind_eval_pool": {"seed_start": 8000, "seed_end": 8047, "n_per_task": 48, "n_pooled_domain": 192, "n_grand_pooled": 576},
        "architecture_and_contract": {"ode_steps": 4, "ode_solver": "rk2"},
        "rem_p4_3_identical_init": {"inference_tensors_equal_across_all_3_arms": 119, "inference_param_count_equal_across_all_3_arms": 5974120},
        "vjepa2_ac_dense80_teacher": {"ckpt_sha256": "0b5e3c4bf77a473cd8c61d32fbd87b28cdbba043fb3b8267f3b8bcfb1d5b9e6b", "num_frames": 29625},
        "eval_matrix": eval_matrix,
        "pooled_by_domain_n192": pooled_dom,
        "grand_pooled_n576": grand_pooled,
        "stackcube_real_3d_bg_swap_all_3_arms_n48": {"palette_split": "eval_unseen_3d", "n_per_arm": 48, "arms": r3d_arms, "vs_clean_n48_by_arm": r3d_vs_cl},
        "stackcube_bg_swap_stress_all_3_arms_n48": {"n_per_arm": 48, "arms": r2d_arms, "vs_clean_n48_by_arm": r2d_vs_cl},
        "stride1_aligned_ablation_stackcube_clean_id": {"best_arm": arms[2], "by_mode": abl_modes},
        "anti_bg_override_fork_audit_4task": {"macro_4task_avg": macro_bg},
    }


def test_13_expanded_n48_bg_swap_both_3d_and_2d_stats_and_manifest() -> None:
    env_t = _import_torch_suite()
    p10m = env_t["p10m"]
    syn = _make_synthetic_phase10a_report()
    pooled_dom, grand = p10m.compute_4task_pooled_summaries_p10a(syn["eval_matrix"], p10m.ARM_ORDER_P10A)
    assert len(pooled_dom) == 3 and len(grand["paired_stats_n576"]) == 3
    for dom in env_t["EVAL_DOMAINS"]:
        assert len(pooled_dom[dom]["paired_stats_n192"]) == 3
    assert syn["stackcube_real_3d_bg_swap_all_3_arms_n48"]["n_per_arm"] == 48
    assert syn["stackcube_bg_swap_stress_all_3_arms_n48"]["n_per_arm"] == 48

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        f1 = td_p / "phase10a_4task_vjepa2_report.json"
        f2 = td_p / "jepa_v10_phase10a_preview.png"
        f1.write_text('{"ok": true}', encoding="utf-8")
        f2.write_bytes(b"p10a-png-bytes")
        mp = p10m.write_phase10a_manifest(td_p, [f1, f2])
        mdoc = json.loads(mp.read_text(encoding="utf-8"))
        assert mdoc["phase"] == "10A" and mdoc["schema"] == "phase10a_manifest_sha256_v1"
        assert len(mdoc["files"]["phase10a_4task_vjepa2_report.json"]["sha256"]) == 64
    print("[PASS] test_13_expanded_n48_bg_swap_both_3d_and_2d_stats_and_manifest")


def test_14_orthogonal_photojitter_and_motion_gated_bg_reg_zero_leakage() -> None:
    env_t = _import_torch_suite()
    torch, p10m = env_t["torch"], env_t["p10m"]
    rng = np.random.default_rng(10014)
    uni = np.full((64, 64, 3), [132, 96, 178], dtype=np.uint8)
    for _ in range(25):
        out = p10m.apply_orthogonal_global_photometric_jitter(uni, rng)
        assert float(out.std(axis=(0, 1)).max()) == 0.0

    bp = torch.randn(2, 256, 384)
    hp = torch.randn(2, 256, 384)
    dbp = torch.zeros(2, 256, 384); dbp[:, :128] = 0.01; dbp[:, 128:] = 5.0
    dhp = torch.zeros(2, 256, 384); dhp[:, :128] = 0.01; dhp[:, 128:] = 5.0
    bp_p, hp_p = p10m.perturb_static_background_tokens(
        bp, hp, dbp, dhp, torch.Generator().manual_seed(10014),
        style_scale_range=(1.0, 1.0), style_shift_std=0.0, patch_dropout_p=0.0,
    )
    assert float((bp_p[:, 128:] - bp[:, 128:]).abs().max()) == 0.0
    assert float((hp_p[:, 128:] - hp[:, 128:]).abs().max()) == 0.0
    assert float((bp_p[:, :128] - bp[:, :128]).abs().mean()) > 0.05
    print("[PASS] test_14_orthogonal_photojitter_and_motion_gated_bg_reg_zero_leakage")


# ---------------------------------------------------------------------------
# Tests 15 - 18 (Pure Python/NumPy/Matplotlib — run in BOTH --mac-no-torch & Docker!)
# ---------------------------------------------------------------------------

def test_15_phase10a_make_preview_smoke_under_1mb_and_inside_bar_label_rule() -> None:
    syn10 = _make_synthetic_phase10a_report()
    syn9 = {
        "best_arm": "p9a_spatial_orthoreg_v9",
        "gpu_name": "NVIDIA L4",
        "grand_pooled_n576": {"arms": {"p9a_spatial_orthoreg_v9": {"success_rate": 0.65, "mean_step_latency_ms": 22.8, "mean_replan_latency_ms": 22.8}}},
        "eval_matrix": {"StackCube-v1": {"clean_id": {"p9a_spatial_orthoreg_v9": {"success_rate": 0.72}}}},
    }
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        rep10 = td_p / "phase10a_4task_vjepa2_report.json"
        rep9 = td_p / "phase9a_4task_vjepa2_report.json"
        rep10.write_text(json.dumps(syn10, indent=2), encoding="utf-8")
        rep9.write_text(json.dumps(syn9, indent=2), encoding="utf-8")

        for tag, r9_arg in (("standalone", None), ("with_p9a_ref", rep9)):
            out_png = td_p / f"jepa_v10_phase10a_preview_{tag}.png"
            meta = p10prev.generate_phase10a_preview(rep10, out_png, report_9a_path=r9_arg)
            assert out_png.is_file()
            raw = out_png.read_bytes()
            assert raw[:8] == b"\x89PNG\r\n\x1a\n"
            kb = len(raw) / 1024.0
            assert 20.0 < kb < 1024.0, f"Unexpected preview PNG size ({tag}): {kb:.1f} KB"
            assert abs(meta["size_kb"] - kb) < 0.2

    # Audit inside-bar white < 20 ms label with zorder=10 rule
    ann_src = inspect.getsource(p10prev._annotate_latency_bars_clean)
    assert 'color="white"' in ann_src and "zorder=10" in ann_src
    print(f"[PASS] test_15_phase10a_make_preview_smoke_under_1mb_and_inside_bar_label_rule ({kb:.1f} KB)")


def test_16_colab_launcher_a100_std_to_l4_fallback_and_zero_h100_highmem() -> None:
    # 16a. Default probe plan: A100 standard (NO --high-mem, NO H100!) -> L4 fallback
    plan = p10l.build_phase10a_probe_plan(primary_gpu="A100", enable_l4_fallback=True, allow_dual_tier=True)
    assert len(plan) == 2
    assert plan[0]["gpu"] == "A100" and plan[0]["fallback_gpu"] == "" and plan[0]["high_mem"] is False and plan[0]["allow_dual_tier"] is True
    assert plan[1]["gpu"] == "L4" and plan[1]["fallback_gpu"] == "" and plan[1]["high_mem"] is False and plan[1]["allow_dual_tier"] is True
    assert p10l.DEFAULT_CU_BUDGET == 35.0
    assert p10l.DEFAULT_RUN_DRIVE_REL == "Embodied_AI_Cloud/runs/jepa_v10_4task"

    # H100 must be explicitly rejected!
    h100_blocked = False
    try:
        p10l.build_phase10a_probe_plan(primary_gpu="H100")
    except ValueError:
        h100_blocked = True
    assert h100_blocked, "Launcher failed to forbid H100!"

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cmd_a100 = p10l.build_up_cmd(
            session="emb_p10a", gpu="A100", fallback_gpu="", high_mem=False,
            allow_dual_tier=True, cu_budget=35.0, minimal_rclone_conf=td_p / "min.conf",
        )
        assert "--high-mem" not in cmd_a100 and "H100" not in cmd_a100
        for tok in ("--gpu", "A100", "--allow-dual-tier", "--cu-budget", "35.0", "--rclone-conf"):
            assert tok in cmd_a100

        cmd_l4 = p10l.build_up_cmd(
            session="emb_p10a", gpu="L4", fallback_gpu="", high_mem=False,
            allow_dual_tier=True, cu_budget=35.0, minimal_rclone_conf=td_p / "min.conf",
        )
        assert "--high-mem" not in cmd_l4 and "H100" not in cmd_l4
        assert "--gpu" in cmd_l4 and "L4" in cmd_l4 and "--fallback-gpu" in cmd_l4

        # Minimal access_token-only payload (ZERO refresh_token / client_secret / client_id!)
        full_conf = td_p / "full_rclone.conf"
        full_conf.write_text(
            "[gdrive]\ntype = drive\nclient_id = SECRET_CID\nclient_secret = SECRET_CSEC\n"
            'token = {"access_token":"tok_p10a_123","refresh_token":"SECRET_RT","expiry":"2099-01-01T00:00:00Z"}\n',
            encoding="utf-8",
        )
        min_ini = p10l.build_minimal_rclone_conf_text(full_conf)
        assert min_ini is not None and "tok_p10a_123" in min_ini
        for leak in ("SECRET_RT", "SECRET_CSEC", "SECRET_CID", "refresh_token", "client_secret"):
            assert leak not in min_ini

    launch_src = (THIS_DIR / "phase10a_colab_launch.py").read_text(encoding="utf-8")
    assert "finally:" in launch_src and '"stop"' in launch_src and '"status"' in launch_src
    assert "/dev/shm/.rclone_refresh.json" in launch_src
    print("[PASS] test_16_colab_launcher_a100_std_to_l4_fallback_and_zero_h100_highmem")


def test_17_colab_runner_security_20gib_honest_gpu_verified_upload_and_direct_import() -> None:
    # 17a. >= 20 GiB gate: rejects CPU & T4 15GB; accepts L4 22GB & A100 40/80GB WITHOUT mislabeling L4 as A100!
    for bad in (
        {"gpu_available": False, "gpu_name": None, "gpu_tier": "CPU", "vram_bytes": 0, "vram_gib": 0.0},
        {"gpu_available": True, "gpu_name": "Tesla T4", "gpu_tier": "T4", "vram_bytes": 15 * 1024**3, "vram_gib": 15.0},
    ):
        failed = False
        try:
            p10r.assert_phase10a_vram_20gib(bad)
        except RuntimeError:
            failed = True
        assert failed, f"Failed to reject <20 GiB GPU: {bad}"

    l4_honest = p10r.assert_phase10a_vram_20gib(
        {"gpu_available": True, "gpu_name": "NVIDIA L4", "gpu_tier": "A100_80GB", "vram_bytes": int(22.49 * 1024**3), "vram_gib": 22.49}
    )
    assert l4_honest["gpu_tier"] == "L4" and l4_honest["gpu_name"] == "NVIDIA L4", "L4 must NEVER be mislabeled as A100!"

    a100_honest = p10r.assert_phase10a_vram_20gib(
        {"gpu_available": True, "gpu_name": "NVIDIA A100-SXM4-40GB", "gpu_tier": "A100_40GB", "vram_bytes": 40 * 1024**3, "vram_gib": 40.0}
    )
    assert a100_honest["gpu_tier"] == "A100_40GB"

    # 17b. Runner security invariants: >=20 GiB gate before downloads, 3-try 30s cooldown + 1.5s pace + 25s settle + shred!
    runner_src = (THIS_DIR / "phase10a_colab_runner.py").read_text(encoding="utf-8")
    main_src = inspect.getsource(p10r.main)
    assert main_src.index("assert_phase10a_vram_20gib(gpu_info)") < main_src.index("setup_system_vulkan_and_egl(")
    assert main_src.index("assert_phase10a_vram_20gib(gpu_info)") < main_src.index("restore_ms3_env_pack(")
    assert main_src.index("assert_phase10a_vram_20gib(gpu_info)") < main_src.index("restore_weights_and_datasets(")
    assert str(p10r.RCLONE_REFRESH_CONF) == "/dev/shm/.rclone_refresh.json"
    assert sum(p10r.RATE_LIMIT_BACKOFF_SCHEDULE_S) >= 135.0
    assert p10r.UPLOAD_MAX_RETRIES == 3 and p10r.UPLOAD_RETRY_COOLDOWN_S == 30.0
    assert p10r.UPLOAD_INTER_FILE_PACE_S == 1.5 and p10r.PRE_UNASSIGN_SETTLE_S == 25.0
    assert p10r.DEFAULT_RUN_DRIVE_REL == "Embodied_AI_Cloud/runs/jepa_v10_4task"
    assert "google.colab.drive" not in runner_src and "drive.mount" not in runner_src
    assert '["rclone"' not in runner_src and "'rclone'" not in runner_src and "rclone copy" not in runner_src
    shred_idx = main_src.index("for secret_p in (")
    assert "if auto_unassign:" not in main_src[max(0, shred_idx - 250) : shred_idx]
    assert len(p10r.CORE_4TASK_DATASETS) == 8

    # 17c. Phase10AGDriveClient blocks forbidden Drive roots + tests 3-try retry cooldown + post-upload verification!
    fake_requests = mock.MagicMock()
    with mock.patch.dict(sys.modules, {"requests": fake_requests}):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_conf = td_p / "rclone.conf"
            fake_conf.write_text('[gdrive]\ntoken = {"access_token":"tok_p10a_test"}\n', encoding="utf-8")
            cli = p10r.Phase10AGDriveClient(conf_path=fake_conf)
            dummy = td_p / "x.bin"
            dummy.write_bytes(b"hello-p10a")
            for bad in ("Restricted_Tenant/a", "../Restricted_Tenant/b", "Embodied_AI_Cloud/../Private_Cloud/c", "OtherRoot/d"):
                for fn in (
                    lambda b=bad: cli.download_file(b, td_p / "o.bin", 9e9),
                    lambda b=bad: cli.upload_file(dummy, b, 9e9),
                    lambda b=bad: cli.upload_file_verified(dummy, b, 9e9),
                ):
                    raised = False
                    try:
                        fn()
                    except ValueError:
                        raised = True
                    assert raised, f"Drive isolation failed for {bad}!"
            assert not fake_requests.Session.return_value.request.called

            # Verify upload_file_verified retries on transient error, verifies size, and paces!
            attempts = {"n": 0}
            slept: List[float] = []

            def _fake_ul(src, rel, dl, chunk_mib=128):
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise RuntimeError("transient 503")
                return "fid_10a"

            def _fake_ver(fid, exp_b, dl):
                assert fid == "fid_10a" and exp_b == len(b"hello-p10a")
                return {"id": fid, "name": "x.bin", "size": exp_b, "verified": True}

            with mock.patch.object(cli, "upload_file", side_effect=_fake_ul), \
                 mock.patch.object(cli, "verify_remote_file_size", side_effect=_fake_ver), \
                 mock.patch("phase10a_colab_runner.time.sleep", side_effect=lambda s: slept.append(s)):
                res = cli.upload_file_verified(
                    dummy, "Embodied_AI_Cloud/runs/jepa_v10_4task/x.bin", 9e9,
                    max_retries=3, retry_cooldown_s=30.0, inter_file_pace_s=1.5,
                )
            assert res["post_upload_verified"] is True and res["attempts"] == 2
            assert slept == [30.0, 1.5], f"Expected [30.0, 1.5] cooldown+pace, got {slept}"

            # Shred verification
            assert p10r.shred_secret_file(fake_conf) is True and not fake_conf.exists()

    # 17d. Direct subprocess import of phase10a_colab_runner.py WITHOUT pre-seeding `bin/` on sys.path!
    repo_root = THIS_DIR.parent.parent.resolve()
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    chk_out = subprocess.check_output(
        [
            sys.executable, "-c",
            f"import sys; sys.path.insert(0, {str(THIS_DIR)!r}); import phase10a_colab_runner as r; "
            f"assert str(r.WORKSPACE.resolve()) == {str(repo_root)!r}, f'bad WORKSPACE: {{r.WORKSPACE}}'; print('P10A_IMPORT_OK')",
        ],
        env=clean_env,
        text=True,
    )
    assert "P10A_IMPORT_OK" in chk_out
    print("[PASS] test_17_colab_runner_security_20gib_honest_gpu_verified_upload_and_direct_import")


def test_18_real_3d_replay_pixel_ram_cap_audit() -> None:
    """AST/source audit verifying Phase 10A NEVER loads all 29,625 raw RGB frames into RAM simultaneously."""
    main_src = (THIS_DIR / "phase10a_vjepa2_spatial_4task.py").read_text(encoding="utf-8")
    bg_src = (THIS_DIR / "phase10a_ms3_bg_rand.py").read_text(encoding="utf-8")
    for forbidden in ("load_4task_demo_datasets(", "all_base = np.empty", "all_hand = np.empty"):
        assert forbidden not in main_src, f"Full-dataset RGB RAM allocation detected in phase10a_vjepa2_spatial_4task.py: {forbidden}"
        assert forbidden not in bg_src, f"Full-dataset RGB RAM allocation detected in phase10a_ms3_bg_rand.py: {forbidden}"
    # Verify AST parses cleanly for ALL 6 Phase 10A files
    for fname in (
        "phase10a_ms3_bg_rand.py",
        "phase10a_vjepa2_spatial_4task.py",
        "phase10a_make_preview.py",
        "phase10a_colab_runner.py",
        "phase10a_colab_launch.py",
        "test_phase10a.py",
    ):
        ast.parse((THIS_DIR / fname).read_text(encoding="utf-8"), filename=fname)
    print("[PASS] test_18_real_3d_replay_pixel_ram_cap_audit")


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 10A CPU-only offline unit-test suite (18 tests)")
    ap.add_argument(
        "--mac-no-torch",
        action="store_true",
        help="Run pure-Python/NumPy/Matplotlib subset (tests 01, 02, 15, 16, 17, 18) on Mac without torch/h5py",
    )
    args, _unknown = ap.parse_known_args()

    if args.mac_no_torch:
        test_01_disjoint_3d_bg_palettes_and_cube_exclusion()
        test_02_ms3_bg_snapshot_randomize_and_bit_exact_restore()
        test_15_phase10a_make_preview_smoke_under_1mb_and_inside_bar_label_rule()
        test_16_colab_launcher_a100_std_to_l4_fallback_and_zero_h100_highmem()
        test_17_colab_runner_security_20gib_honest_gpu_verified_upload_and_direct_import()
        test_18_real_3d_replay_pixel_ram_cap_audit()
        print("[test_phase10a] MAC NO-TORCH SUBSET (6 tests: 01, 02, 15-18) PASSED 100%!")
        return 0

    test_01_disjoint_3d_bg_palettes_and_cube_exclusion()
    test_02_ms3_bg_snapshot_randomize_and_bit_exact_restore()
    test_03_paired_3d_replay_zero_leakage_and_divergence_fallback()
    test_04_episode_shard_planning_zero_split_and_4task_stratification()
    test_05_phase10a_sharded_bank_selective_load_and_intra_shard_integrity()
    test_06_augmented_view_consistent_vjepa2_distill_loss_and_view_mask_isolation()
    test_07_rem_p4_3_bit_identical_119_tensors_and_5974120_param_parity()
    test_08_causal_goal_contract_zero_push_pull_stack_and_pickcube_19d_gate()
    test_09_sharded_3arm_cpu_training_smoke_and_strip_reload()
    test_10_real_3d_bg_swap_eval_paired_scenes_and_clean_restore()
    test_11_delta_stride_eq_1_across_replan1_replan2_and_real_3d_bg_swap()
    test_12_pure_model_timing_isolation_and_zero_non_pickcube_goal_eval()
    test_13_expanded_n48_bg_swap_both_3d_and_2d_stats_and_manifest()
    test_14_orthogonal_photojitter_and_motion_gated_bg_reg_zero_leakage()
    test_15_phase10a_make_preview_smoke_under_1mb_and_inside_bar_label_rule()
    test_16_colab_launcher_a100_std_to_l4_fallback_and_zero_h100_highmem()
    test_17_colab_runner_security_20gib_honest_gpu_verified_upload_and_direct_import()
    test_18_real_3d_replay_pixel_ram_cap_audit()
    print("[test_phase10a] ALL 18 PHASE 10A UNIT-TEST GATES PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

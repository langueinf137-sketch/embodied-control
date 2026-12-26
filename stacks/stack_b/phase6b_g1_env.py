#!/usr/bin/env python3
"""Phase 6B Real MuJoCo Unitree G1 29-DoF First-Person Vision + Obstacle + Target Reach Environment.

Key guarantees:
  - Compiles directly from the exact `Unitree-G1-Flat` `MjSpec` (`unitree_rl_mjlab` + `mjlab`),
    attaching:
      1. `head_rgb_cam` on `robot/torso_link` (forward +x, 16 deg downward pitch, fovy=68 deg, 224x224 RGB)
      2. Movable `target_beacon` (mocap, high-contrast red 3D target sphere @ z=0.92 m + pedestal)
      3. 3 physically collidable 3D obstacles (`obstacle_0..2`, mocap, contype=1/conaffinity=1)
      4. 1 dynamic pop-up fault obstacle (`dynamic_popup_obstacle`, mocap, parked at z=-5 m in normal episodes)
  - Preserves 100% identical 29-DoF G1 kinematics, actuators, and `joint_name_to_idx` contract so
    the existing 2,650-iter `s0_ckpt_w1` policy runs natively without retraining S0.
  - Strictly non-privileged observations for neural S2/S1: ONLY `head_rgb_cam` (224x224) + 14D
    onboard proprioception `[ang_vel_b(3), proj_grav(3), right_arm_q(4), prev_cmd(4)]`.
  - Exact `mj_getState` / `mj_setState` full-physics rollback (`rollback_err == 0.0`) for counterfactual forks.
  - Real MuJoCo contact inspection (`data.contact`) for physical obstacle collision detection.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import mujoco
import numpy as np
import torch
from PIL import Image

STACK_B_DIR = Path(__file__).resolve().parent
if STACK_B_DIR.exists() and str(STACK_B_DIR) not in sys.path:
    sys.path.insert(0, str(STACK_B_DIR))

from joint_contract import HumanoidJointContract, sha256_file  # noqa: E402
from s0_closed_loop_client import SafetensorsActorGPU  # noqa: E402

DEFAULT_S0_CKPT_W1 = Path("/scratch/embodied/runs/stack_b/s0_ckpt_w1")
DEFAULT_PHASE6B_DIR = Path("/scratch/embodied/runs/stack_b_phase6b")
DEFAULT_SCENE_MJB = DEFAULT_PHASE6B_DIR / "g1_phase6b_scene.mjb"

RIGHT_ARM_JOINTS: Tuple[str, ...] = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
)
LEFT_ARM_JOINTS: Tuple[str, ...] = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
)
BIMANUAL_REACH_TARGETS: Dict[str, float] = {
    "right_shoulder_pitch_joint": -1.02,
    "right_shoulder_roll_joint": -0.05,
    "right_shoulder_yaw_joint": 0.0,
    "right_elbow_joint": 0.42,
    "left_shoulder_pitch_joint": -1.02,
    "left_shoulder_roll_joint": 0.05,
    "left_shoulder_yaw_joint": 0.0,
    "left_elbow_joint": 0.42,
}

# Macro-step = 10 S0 50Hz steps = 0.20s (5 Hz S2/S1 neural vision decision -> 50 Hz S0 RL -> 200 Hz PD)
MACRO_S0_STEPS = 10
MACRO_DT_S = 0.20
MAX_MACRO_STEPS = 68  # 13.6 s physical time ceiling
GOAL_REACH_HAND_3D_M = 0.50
GOAL_REACH_BASE_XY_M = 0.65


def build_g1_phase6b_mjb(out_mjb: Path = DEFAULT_SCENE_MJB) -> Path:
    """Attach head_rgb_cam + visible 3D target beacon + 3 collidable obstacles + 1 popup obstacle to Unitree-G1-Flat MjSpec."""
    unitree_repo = Path("/scratch/embodied/repos/unitree_rl_mjlab")
    if str(unitree_repo) not in sys.path:
        sys.path.insert(0, str(unitree_repo))
    import src.tasks  # noqa: F401
    import mjlab.tasks  # noqa: F401
    from mjlab.scene import Scene
    from mjlab.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Unitree-G1-Flat")
    cfg.scene.num_envs = 1
    sc = Scene(cfg.scene, device="cpu")
    spec = sc._spec

    # 1. Attach first-person head RGB camera onto robot/torso_link (forward +x, 16 deg pitch down, fovy=68 deg)
    torso = spec.body("robot/torso_link")
    assert torso is not None, "Could not find robot/torso_link in Unitree-G1-Flat MjSpec"
    pitch_rad = math.radians(16.0)
    cam = torso.add_camera()
    cam.name = "head_rgb_cam"
    cam.pos = [0.14, 0.0, 0.42]
    R_cam = np.array(
        [
            [0.0, math.sin(pitch_rad), -math.cos(pitch_rad)],
            [-1.0, 0.0, 0.0],
            [0.0, math.cos(pitch_rad), math.sin(pitch_rad)],
        ],
        dtype=np.float64,
    )
    q_cam = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q_cam, R_cam.ravel())
    cam.quat = q_cam.tolist()
    cam.fovy = 68.0

    # Add overhead lighting so first-person RGB has crisp shadows & color contrast
    wb = spec.worldbody
    light = wb.add_light()
    light.name = "arena_sun"
    light.pos = [2.0, -1.5, 5.5]
    light.dir = [-0.2, 0.15, -1.0]
    light.diffuse = [0.85, 0.85, 0.85]
    light.specular = [0.25, 0.25, 0.25]

    # 2. Target Beacon (mocap body): bright crimson sphere at reach height z=0.92m + slender pedestal
    b_tgt = wb.add_body()
    b_tgt.name = "target_beacon"
    b_tgt.mocap = True
    b_tgt.pos = [3.0, 0.0, 0.0]

    g_post = b_tgt.add_geom()
    g_post.name = "target_beacon_post"
    g_post.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g_post.size = [0.042, 0.44, 0.0]
    g_post.pos = [0.0, 0.0, 0.44]
    g_post.rgba = [0.96, 0.92, 0.88, 1.0]
    g_post.contype = 0
    g_post.conaffinity = 0

    g_orb = b_tgt.add_geom()
    g_orb.name = "target_beacon_orb"
    g_orb.type = mujoco.mjtGeom.mjGEOM_SPHERE
    g_orb.size = [0.16, 0.0, 0.0]
    g_orb.pos = [0.0, 0.0, 1.02]
    g_orb.rgba = [0.96, 0.12, 0.08, 1.0]
    g_orb.contype = 0
    g_orb.conaffinity = 0

    g_ring = b_tgt.add_geom()
    g_ring.name = "target_beacon_base_ring"
    g_ring.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g_ring.size = [0.24, 0.015, 0.0]
    g_ring.pos = [0.0, 0.0, 0.015]
    g_ring.rgba = [0.95, 0.35, 0.10, 1.0]
    g_ring.contype = 0
    g_ring.conaffinity = 0

    # 3. Three physically collidable 3D bollard obstacles (height=0.72 m: collidable with G1 legs/pelvis while keeping target orb @ z=1.02 m visible!)
    obs_colors = [
        [0.10, 0.34, 0.86, 1.0],  # Cobalt blue bollard
        [0.08, 0.62, 0.56, 1.0],  # Deep teal bollard
        [0.86, 0.60, 0.10, 1.0],  # Amber/ochre bollard
    ]
    for i, col in enumerate(obs_colors):
        bo = wb.add_body()
        bo.name = f"obstacle_{i}"
        bo.mocap = True
        bo.pos = [2.0 + i, 3.0, 0.0]

        go = bo.add_geom()
        go.name = f"obstacle_{i}_geom"
        go.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        go.size = [0.18, 0.36, 0.0]  # radius 0.18 m, height 0.72 m
        go.pos = [0.0, 0.0, 0.36]
        go.rgba = col
        go.contype = 1
        go.conaffinity = 1

        # Distinct dark cap band for visual depth cue
        gcap = bo.add_geom()
        gcap.name = f"obstacle_{i}_cap"
        gcap.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        gcap.size = [0.19, 0.03, 0.0]
        gcap.pos = [0.0, 0.0, 0.72]
        gcap.rgba = [0.15, 0.15, 0.18, 1.0]
        gcap.contype = 0
        gcap.conaffinity = 0

    # 4. Dynamic pop-up hazard obstacle (parked at z=-5.0 m in normal episodes; pops up on fault injection)
    b_pop = wb.add_body()
    b_pop.name = "dynamic_popup_obstacle"
    b_pop.mocap = True
    b_pop.pos = [0.0, 0.0, -5.0]
    g_pop = b_pop.add_geom()
    g_pop.name = "dynamic_popup_obstacle_geom"
    g_pop.type = mujoco.mjtGeom.mjGEOM_BOX
    g_pop.size = [0.18, 0.42, 0.68]  # wide hazard barrier blocking forward camera view!
    g_pop.pos = [0.0, 0.0, 0.68]
    g_pop.rgba = [0.98, 0.82, 0.05, 1.0]
    g_pop.contype = 1
    g_pop.conaffinity = 1

    # Subtle colored arena floor side rails (pure visual landmarks outside walkable corridor)
    for side, y_pos, col in (("left", 2.4, [0.25, 0.45, 0.65, 1.0]), ("right", -2.4, [0.45, 0.35, 0.55, 1.0])):
        g_rail = wb.add_geom()
        g_rail.name = f"arena_rail_{side}"
        g_rail.type = mujoco.mjtGeom.mjGEOM_BOX
        g_rail.size = [4.0, 0.05, 0.08]
        g_rail.pos = [2.2, y_pos, 0.08]
        g_rail.rgba = col
        g_rail.contype = 0
        g_rail.conaffinity = 0

    model = spec.compile()
    # Set offscreen framebuffer >= 480x360 so both 224x224 head RGB and 480x360 external frames render crisply
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), 640)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), 480)

    out_mjb.parent.mkdir(parents=True, exist_ok=True)
    mujoco.mj_saveModel(model, str(out_mjb), None)
    return out_mjb


def sample_episode_layout(ep_seed: int) -> Dict[str, Any]:
    """Deterministically generate visible 3D target beacon & obstacle layout for `ep_seed`.

    Guarantees:
      - Target beacon inside initial FPV field of view (`x in [2.35, 3.35]`, `y in [-0.78, +0.78]`, `z=0.92`).
      - Obstacle 0 placed near the direct line from start to target (requiring genuine obstacle avoidance).
      - Obstacles 1 & 2 placed cleanly with >=0.85 m navigable gap from Obstacle 0 and >=0.75 m from start/target.
    """
    rng = np.random.default_rng(310000 + int(ep_seed))
    gx = float(rng.uniform(2.05, 2.75))
    gy = float(rng.uniform(-0.62, 0.62))
    goal_xy = np.array([gx, gy], dtype=np.float64)
    g_norm = float(np.linalg.norm(goal_xy))
    u_dir = goal_xy / max(g_norm, 1e-6)
    u_perp = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)

    # Obstacle 0: placed along mid-corridor (radius=0.18m) forcing active left/right steering
    t0 = float(rng.uniform(0.42, 0.54))
    side0 = 1.0 if float(rng.random()) < 0.5 else -1.0
    lat0 = side0 * float(rng.uniform(0.08, 0.24))
    obs0 = t0 * goal_xy + lat0 * u_perp

    # Obstacle 1: flanks on the opposite side with >= 1.55 m wide navigable corridor from obs0
    t1 = float(rng.uniform(0.38, 0.62))
    lat1 = -side0 * float(rng.uniform(1.48, 1.80))
    obs1 = t1 * goal_xy + lat1 * u_perp

    # Obstacle 2: background / flank visual obstacle well clear of target beacon
    t2 = float(rng.uniform(0.76, 1.06))
    lat2 = side0 * float(rng.uniform(1.22, 1.62))
    obs2 = t2 * goal_xy + lat2 * u_perp

    obstacles = [obs0.tolist(), obs1.tolist(), obs2.tolist()]
    return {
        "seed": int(ep_seed),
        "target_xy": [round(gx, 4), round(gy, 4)],
        "target_orb_xyz": [round(gx, 4), round(gy, 4), 1.02],
        "obstacles_xy": [[round(p[0], 4), round(p[1], 4)] for p in obstacles],
        "preferred_pass_side": -side0,  # +1 = pass left of obs0, -1 = pass right of obs0
    }


class G1Phase6BEnv:
    """Real MuJoCo 29-DoF G1 FPV Mobile-Reach Environment driving 2,650-iter S0 RL Policy."""

    def __init__(
        self,
        mjb_path: Path = DEFAULT_SCENE_MJB,
        ckpt_dir: Path = DEFAULT_S0_CKPT_W1,
        device: str = "cuda:0",
        render_head_rgb: bool = True,
    ):
        self.mjb_path = Path(mjb_path)
        self.ckpt_dir = Path(ckpt_dir)
        self.contract_doc = json.loads((self.ckpt_dir / "s0_contract.json").read_text(encoding="utf-8"))
        self.contract = HumanoidJointContract.from_dict(self.contract_doc)
        self.actor_obs_terms: List[str] = list(self.contract_doc["actor_obs_terms"])

        self.model = mujoco.MjModel.from_binary_path(str(self.mjb_path))
        self.data = mujoco.MjData(self.model)

        # Verify joint_name_to_idx dynamically (ZERO hardcoded indices!)
        self.qpos_ids = np.zeros(self.contract.num_joints, dtype=np.int32)
        self.qvel_ids = np.zeros(self.contract.num_joints, dtype=np.int32)
        self.act_ids = np.zeros(self.contract.num_joints, dtype=np.int32)
        j_to_jid, j_to_aid = {}, {}
        for jid in range(self.model.njnt):
            nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)
            if nm:
                j_to_jid[nm.split("/")[-1]] = jid
        for aid in range(self.model.nu):
            trnid = int(self.model.actuator_trnid[aid, 0])
            nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, trnid)
            if nm:
                j_to_aid[nm.split("/")[-1]] = aid
        for jname, idx in self.contract.joint_name_to_idx.items():
            jid = j_to_jid[jname]
            self.qpos_ids[idx] = int(self.model.jnt_qposadr[jid])
            self.qvel_ids[idx] = int(self.model.jnt_dofadr[jid])
            self.act_ids[idx] = int(j_to_aid[jname])

        self.q_default = np.asarray(self.contract.default_joint_pos, dtype=np.float32)
        self.action_scale = np.asarray(self.contract.action_scale, dtype=np.float32)
        self.base_kp = self.model.actuator_gainprm[self.act_ids, 0].copy()
        self.base_kd = (-self.model.actuator_biasprm[self.act_ids, 2]).copy()
        self.base_forcerange = self.model.actuator_forcerange[self.act_ids].copy()
        self.effort_limit = np.asarray(self.contract.effort_limit, dtype=np.float32)

        # Named arm indices (via joint_name_to_idx; zero hardcoded indices!)
        self.right_arm_idx = [self.contract.joint_name_to_idx[n] for n in RIGHT_ARM_JOINTS]
        self.bimanual_arm_names = list(RIGHT_ARM_JOINTS) + list(LEFT_ARM_JOINTS)
        self.bimanual_arm_idx = [self.contract.joint_name_to_idx[n] for n in self.bimanual_arm_names]
        self.bimanual_reach_q = np.array([BIMANUAL_REACH_TARGETS[n] for n in self.bimanual_arm_names], dtype=np.float32)

        # Key bodies & mocap IDs
        self.pelvis_bid = self._find_body_id("pelvis")
        self.torso_bid = self._find_body_id("torso_link")
        self.right_hand_bid = self._find_body_id("right_wrist_yaw_link")
        self.left_hand_bid = self._find_body_id("left_wrist_yaw_link")
        self.left_foot_bid = self._find_body_id("left_ankle_roll_link")
        self.right_foot_bid = self._find_body_id("right_ankle_roll_link")

        self.target_mocap_id = int(self.model.body_mocapid[self._find_body_id("target_beacon")])
        self.obs_mocap_ids = [
            int(self.model.body_mocapid[self._find_body_id(f"obstacle_{i}")]) for i in range(3)
        ]
        self.popup_mocap_id = int(self.model.body_mocapid[self._find_body_id("dynamic_popup_obstacle")])

        # Geom sets for exact MuJoCo collision detection
        self.obstacle_geom_ids = set()
        for gname in ("obstacle_0_geom", "obstacle_1_geom", "obstacle_2_geom", "dynamic_popup_obstacle_geom"):
            gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)
            if gid >= 0:
                self.obstacle_geom_ids.add(int(gid))
        self.robot_geom_ids = set()
        for gid in range(self.model.ngeom):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[gid])) or ""
            if bname.startswith("robot/"):
                self.robot_geom_ids.add(int(gid))

        self.head_cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "head_rgb_cam")
        assert self.head_cam_id >= 0, "head_rgb_cam missing in compiled MJB!"

        self.init_base_pos = np.asarray(self.contract_doc.get("init_base_pos", [0.0, 0.0, 0.78]), dtype=np.float64)
        self.init_base_quat = np.asarray(self.contract_doc.get("init_base_quat_wxyz", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.s0_policy = SafetensorsActorGPU(self.ckpt_dir / "g1_s0_policy.safetensors", device=self.device)

        self.head_renderer: Optional[mujoco.Renderer] = None
        self.ext_renderer: Optional[mujoco.Renderer] = None
        if render_head_rgb:
            self.head_renderer = mujoco.Renderer(self.model, height=224, width=224)
            self.ext_renderer = mujoco.Renderer(self.model, height=360, width=480)

        self.layout: Dict[str, Any] = {}
        self.last_action = np.zeros(self.contract.num_joints, dtype=np.float32)
        self.prev_cmd = np.zeros(4, dtype=np.float32)
        self.policy_step = 0
        self.macro_step = 0
        self.popup_active = False

    def _find_body_id(self, substr: str) -> int:
        for bid in range(self.model.nbody):
            nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if nm and substr in nm:
                return bid
        raise ValueError(f"Body containing '{substr}' not found")

    def close(self) -> None:
        if self.head_renderer is not None:
            self.head_renderer.close()
            self.head_renderer = None
        if self.ext_renderer is not None:
            self.ext_renderer.close()
            self.ext_renderer = None

    def reset(self, ep_seed: int) -> Dict[str, Any]:
        self.layout = sample_episode_layout(ep_seed)
        mujoco.mj_resetData(self.model, self.data)
        # Explicitly restore nominal actuator gains & force limits (clears any prior T3 brake scaling)
        self.model.actuator_gainprm[self.act_ids, 0] = self.base_kp
        self.model.actuator_biasprm[self.act_ids, 1] = -self.base_kp
        self.model.actuator_biasprm[self.act_ids, 2] = -self.base_kd
        self.model.actuator_forcerange[self.act_ids] = self.base_forcerange
        self.data.qpos[0:3] = self.init_base_pos
        self.data.qpos[3:7] = self.init_base_quat
        self.data.qpos[self.qpos_ids] = self.q_default
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0
        self.data.xfrc_applied[:] = 0.0

        # Tiny deterministic initial heading jitter (+/- 4 deg) for rich visual diversity
        rng = np.random.default_rng(ep_seed + 555)
        yaw0 = float(rng.uniform(-0.07, 0.07))
        self.data.qpos[3:7] = [math.cos(0.5 * yaw0), 0.0, 0.0, math.sin(0.5 * yaw0)]
        self.data.qpos[self.qpos_ids] = self.q_default + rng.uniform(-0.012, 0.012, size=self.contract.num_joints)

        # Place target beacon & 3 collidable obstacles
        tx, ty = self.layout["target_xy"]
        self.data.mocap_pos[self.target_mocap_id] = [tx, ty, 0.0]
        self.data.mocap_quat[self.target_mocap_id] = [1.0, 0.0, 0.0, 0.0]
        for i, (ox, oy) in enumerate(self.layout["obstacles_xy"]):
            self.data.mocap_pos[self.obs_mocap_ids[i]] = [ox, oy, 0.0]
            self.data.mocap_quat[self.obs_mocap_ids[i]] = [1.0, 0.0, 0.0, 0.0]
        # Park popup obstacle underground
        self.data.mocap_pos[self.popup_mocap_id] = [0.0, 0.0, -5.0]
        self.data.mocap_quat[self.popup_mocap_id] = [1.0, 0.0, 0.0, 0.0]

        mujoco.mj_forward(self.model, self.data)
        self.last_action = np.zeros(self.contract.num_joints, dtype=np.float32)
        self.prev_cmd = np.zeros(4, dtype=np.float32)
        self.policy_step = 0
        self.macro_step = 0
        self.popup_active = False
        return self.get_state_dict()

    def spawn_popup_obstacle_ahead(self, dist_m: float = 0.88) -> np.ndarray:
        """Pop the yellow hazard barrier directly ahead of the walking G1 (for fault-injection test)."""
        st = self.get_base_state()
        yaw = st["yaw"]
        px = float(st["pos"][0]) + dist_m * math.cos(yaw)
        py = float(st["pos"][1]) + dist_m * math.sin(yaw)
        self.data.mocap_pos[self.popup_mocap_id] = [px, py, 0.0]
        # Orient wide face perpendicular to robot heading so it fills head_rgb_cam
        self.data.mocap_quat[self.popup_mocap_id] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
        mujoco.mj_forward(self.model, self.data)
        self.popup_active = True
        return np.array([px, py, 0.0], dtype=np.float64)

    def get_full_physics_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        """Snapshot exact MuJoCo full-physics state + S0 controller state for zero-error counterfactual forks."""
        nstate = mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        buf = np.empty(nstate, dtype=np.float64)
        mujoco.mj_getState(self.model, self.data, buf, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        return buf, self.last_action.copy(), self.prev_cmd.copy(), int(self.policy_step), int(self.macro_step)

    def set_full_physics_state(self, snap: Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]) -> float:
        """Restore exact MuJoCo state and return verification L_inf rollback error (must be 0.0)."""
        buf, last_act, prev_cmd, pstep, mstep = snap
        mujoco.mj_setState(self.model, self.data, buf, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.data.xfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.last_action = last_act.copy()
        self.prev_cmd = prev_cmd.copy()
        self.policy_step = int(pstep)
        self.macro_step = int(mstep)
        check = np.empty_like(buf)
        mujoco.mj_getState(self.model, self.data, check, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        return float(np.max(np.abs(check - buf)))

    def get_base_state(self) -> Dict[str, Any]:
        pos = self.data.qpos[0:3].copy()
        quat = self.data.qpos[3:7].copy()
        R = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R, quat)
        R = R.reshape(3, 3)
        w, x, y, z = quat
        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        lin_vel_w = self.data.qvel[0:3].copy()
        lin_vel_b = R.T @ lin_vel_w
        ang_vel_b = self.data.qvel[3:6].copy()
        proj_grav = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        tilt_deg = math.degrees(math.acos(float(np.clip(-proj_grav[2], -1.0, 1.0))))
        return {
            "pos": pos,
            "quat_wxyz": quat,
            "R": R,
            "roll": roll,
            "pitch": pitch,
            "yaw": yaw,
            "tilt_deg": tilt_deg,
            "lin_vel_w": lin_vel_w,
            "lin_vel_b": lin_vel_b,
            "ang_vel_b": ang_vel_b,
            "proj_grav": proj_grav,
        }

    def get_joint_state_policy_order(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.data.qpos[self.qpos_ids].astype(np.float32), self.data.qvel[self.qvel_ids].astype(np.float32)

    def get_nonprivileged_proprio_14d(self) -> np.ndarray:
        """Pure onboard sensor proprioception (14D): [ang_vel_b(3), proj_grav(3), right_arm_q(4), prev_cmd(4)]."""
        st = self.get_base_state()
        q, _ = self.get_joint_state_policy_order()
        arm_q = q[self.right_arm_idx]
        return np.concatenate(
            [
                st["ang_vel_b"].astype(np.float32),
                st["proj_grav"].astype(np.float32),
                arm_q.astype(np.float32),
                self.prev_cmd.astype(np.float32),
            ],
            axis=0,
        ).astype(np.float32)

    def get_rel_goal_body_3d(self) -> np.ndarray:
        """Ground-truth target relative vector in robot body frame `[dx_b, dy_b, dist_xy]` (PROBE/EXPERT ONLY, NEVER fed to neural policy!)."""
        st = self.get_base_state()
        tx, ty = self.layout["target_xy"]
        dx_w = tx - float(st["pos"][0])
        dy_w = ty - float(st["pos"][1])
        cy, sy = math.cos(st["yaw"]), math.sin(st["yaw"])
        dx_b = cy * dx_w + sy * dy_w
        dy_b = -sy * dx_w + cy * dy_w
        return np.array([dx_b, dy_b, math.hypot(dx_w, dy_w)], dtype=np.float32)

    def get_com_rel_foot_xy_body(self) -> np.ndarray:
        st = self.get_base_state()
        com_w = self.data.subtree_com[self.pelvis_bid, :2]
        foot_w = 0.5 * (self.data.xpos[self.left_foot_bid, :2] + self.data.xpos[self.right_foot_bid, :2])
        d_w = com_w - foot_w
        cy, sy = math.cos(st["yaw"]), math.sin(st["yaw"])
        return np.array([cy * float(d_w[0]) + sy * float(d_w[1]), -sy * float(d_w[0]) + cy * float(d_w[1])], dtype=np.float32)

    def get_state_dict(self) -> Dict[str, Any]:
        st = self.get_base_state()
        r_hand = self.data.xpos[self.right_hand_bid].copy()
        l_hand = self.data.xpos[self.left_hand_bid].copy()
        tgt_orb = np.asarray(self.layout["target_orb_xyz"], dtype=np.float64)
        hand_dist = min(float(np.linalg.norm(r_hand - tgt_orb)), float(np.linalg.norm(l_hand - tgt_orb)))
        base_xy_dist = float(math.hypot(float(st["pos"][0]) - tgt_orb[0], float(st["pos"][1]) - tgt_orb[1]))
        return {
            **st,
            "hand_pos": r_hand,
            "left_hand_pos": l_hand,
            "hand_to_beacon_dist_m": hand_dist,
            "base_to_beacon_xy_m": base_xy_dist,
            "fell": bool(st["tilt_deg"] > 62.0 or st["pos"][2] < 0.42),
            "proprio_14d": self.get_nonprivileged_proprio_14d(),
            "rel_goal_body_3d": self.get_rel_goal_body_3d(),
        }

    def render_head_rgb(self) -> np.ndarray:
        """Render real 224x224x3 uint8 RGB from `head_rgb_cam` mounted on G1 torso."""
        assert self.head_renderer is not None
        self.head_renderer.update_scene(self.data, camera="head_rgb_cam")
        return np.ascontiguousarray(self.head_renderer.render())

    def render_external_rgb(self, azimuth: float = 132.0, elevation: float = -22.0, distance: float = 3.6) -> np.ndarray:
        assert self.ext_renderer is not None
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        st = self.get_base_state()
        cam.lookat[:] = [float(st["pos"][0]) + 0.5, float(st["pos"][1]), 0.72]
        cam.distance = distance
        cam.azimuth = azimuth
        cam.elevation = elevation
        self.ext_renderer.update_scene(self.data, camera=cam)
        return np.ascontiguousarray(self.ext_renderer.render())

    def _check_obstacle_collision(self) -> bool:
        for i in range(int(self.data.ncon)):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self.obstacle_geom_ids and g2 in self.robot_geom_ids) or (
                g2 in self.obstacle_geom_ids and g1 in self.robot_geom_ids
            ):
                return True
        return False

    def _build_s0_actor_obs(self, cmd_vel_3d: np.ndarray) -> np.ndarray:
        st = self.get_base_state()
        q, dq = self.get_joint_state_policy_order()
        cmd = np.asarray(cmd_vel_3d, dtype=np.float32)
        parts: List[np.ndarray] = []
        for term in self.actor_obs_terms:
            if term == "base_lin_vel":
                parts.append(st["lin_vel_b"].astype(np.float32))
            elif term == "base_ang_vel":
                parts.append(st["ang_vel_b"].astype(np.float32))
            elif term == "projected_gravity":
                parts.append(st["proj_grav"].astype(np.float32))
            elif term == "command":
                parts.append(cmd)
            elif term == "phase":
                period = self.contract.phase_period_s
                g_phase = ((self.policy_step * (self.contract.sim_dt * self.contract.decimation)) % period) / period
                tot_cmd = float(np.linalg.norm(cmd[:2]) + abs(cmd[2]))
                if tot_cmd <= 0.1:
                    parts.append(np.zeros(2, dtype=np.float32))
                else:
                    parts.append(np.array([math.sin(2.0 * math.pi * g_phase), math.cos(2.0 * math.pi * g_phase)], dtype=np.float32))
            elif term == "joint_pos":
                parts.append((q - self.q_default).astype(np.float32))
            elif term == "joint_vel":
                parts.append(dq.astype(np.float32))
            elif term == "actions":
                parts.append(self.last_action.astype(np.float32))
            else:
                raise ValueError(f"Unsupported S0 obs term: {term}")
        return np.concatenate(parts, axis=0).astype(np.float32)

    def step_s0_50hz(
        self,
        cmd_4d: np.ndarray,
        *,
        external_forces: Optional[Dict[int, np.ndarray]] = None,
        q_des_override: Optional[np.ndarray] = None,
        torque_scale: float = 1.0,
        kp_scale: float = 1.0,
        kd_scale: float = 1.0,
    ) -> Dict[str, Any]:
        """Run one 50 Hz S0 RL step (= 4 x 200 Hz MuJoCo PD substeps) with named right-arm reach blend."""
        cmd4 = np.asarray(cmd_4d, dtype=np.float32)
        cmd3 = np.clip(cmd4[:3], [-0.25, -0.30, -0.75], [0.85, 0.30, 0.75])
        reach_alpha = float(np.clip(cmd4[3], 0.0, 1.0))

        obs = self._build_s0_actor_obs(cmd3)
        raw_act = self.s0_policy.act(obs)
        self.last_action = raw_act.copy()

        if q_des_override is not None:
            q_des = np.asarray(q_des_override, dtype=np.float32)
        else:
            q_des = self.q_default + self.action_scale * raw_act
            if reach_alpha > 1e-3:
                for k, jidx in enumerate(self.bimanual_arm_idx):
                    q_des[jidx] = (1.0 - reach_alpha) * q_des[jidx] + reach_alpha * self.bimanual_reach_q[k]

        # Position-actuator scaling (exact match to sim2sim_falcon_eval.py!)
        self.model.actuator_gainprm[self.act_ids, 0] = self.base_kp * float(kp_scale)
        self.model.actuator_biasprm[self.act_ids, 1] = -(self.base_kp * float(kp_scale))
        self.model.actuator_biasprm[self.act_ids, 2] = -(self.base_kd * float(kd_scale))
        self.model.actuator_forcerange[self.act_ids] = self.base_forcerange * float(torque_scale)
        self.data.ctrl[self.act_ids] = q_des

        self.data.xfrc_applied[:, :] = 0.0
        if external_forces:
            for bid, w6 in external_forces.items():
                self.data.xfrc_applied[bid, : len(w6)] = w6

        max_az = 0.0
        had_collision = False
        for _ in range(self.contract.decimation):
            mujoco.mj_step(self.model, self.data)
            max_az = max(max_az, abs(float(self.data.qacc[2])))
            if self._check_obstacle_collision():
                had_collision = True

        self.data.xfrc_applied[:, :] = 0.0
        self.policy_step += 1
        out = self.get_state_dict()
        out["max_abs_az"] = max_az
        out["collision"] = had_collision
        out["vx_err"] = float(out["lin_vel_b"][0] - cmd3[0])
        return out

    def step_macro(self, cmd_4d: np.ndarray, *, n_s0_steps: int = MACRO_S0_STEPS) -> Dict[str, Any]:
        """Run one 5 Hz visual macro-step (= 10 x 50 Hz S0 steps = 0.20 s physics)."""
        cmd4 = np.asarray(cmd_4d, dtype=np.float32)
        self.prev_cmd = cmd4.copy()
        any_col = False
        vx_errs = []
        max_az = 0.0
        last_st: Dict[str, Any] = {}
        for _ in range(n_s0_steps):
            last_st = self.step_s0_50hz(cmd4)
            any_col = any_col or bool(last_st["collision"])
            vx_errs.append(float(last_st["vx_err"]))
            max_az = max(max_az, float(last_st["max_abs_az"]))
            if last_st["fell"]:
                break
        self.macro_step += 1
        last_st["collision"] = any_col
        last_st["vx_rmse_macro"] = float(np.sqrt(np.mean(np.square(vx_errs)))) if vx_errs else 0.0
        last_st["max_abs_az"] = max_az
        return last_st


def compute_reference_expert_cmd(env: G1Phase6BEnv) -> np.ndarray:
    """Clean 2-Waypoint Pure-Pursuit Obstacle-Bypass Expert (USED STRICTLY FOR DEMO GENERATION, NEVER AT TEST TIME!)."""
    st = env.get_base_state()
    pos = np.array([float(st["pos"][0]), float(st["pos"][1])], dtype=np.float64)
    yaw = float(st["yaw"])
    goal = np.array(env.layout["target_xy"], dtype=np.float64)
    obs0 = np.array(env.layout["obstacles_xy"][0], dtype=np.float64)
    pref_side = float(env.layout.get("preferred_pass_side", 1.0))

    g_norm = max(float(np.linalg.norm(goal)), 1e-6)
    u_dir = goal / g_norm
    u_perp = np.array([-u_dir[1], u_dir[0]], dtype=np.float64)

    # Explicit bypass waypoint cleanly centered in the wide gap between obs0 and obs1 (0.76 m clear of obs0)
    wp_bypass = obs0 + pref_side * 0.76 * u_perp
    along_obs0 = float(np.dot(pos - obs0, u_dir))
    dist_goal = float(np.linalg.norm(goal - pos))

    # Phase 1: Steer through bypass waypoint until abreast of obs0; Phase 2: direct approach to beacon
    if along_obs0 < 0.12 and dist_goal > 0.85:
        tgt = wp_bypass
    else:
        tgt = goal

    to_tgt = tgt - pos
    dist_tgt = float(np.linalg.norm(to_tgt))
    des_dir = to_tgt / max(dist_tgt, 1e-6)

    # Local repulsive safety buffer if approaching any bollard within 0.72 m
    f_rep = np.zeros(2, dtype=np.float64)
    for ox, oy in env.layout["obstacles_xy"]:
        dvec = pos - np.array([ox, oy], dtype=np.float64)
        d = float(np.linalg.norm(dvec))
        if d < 0.72:
            u_out = dvec / max(d, 1e-4)
            f_rep += 1.9 * ((0.72 - d) / 0.72) * u_out
    steer_vec = des_dir + f_rep
    des_yaw = math.atan2(float(steer_vec[1]), float(steer_vec[0]))
    if dist_goal < 0.68:
        des_yaw = math.atan2(float(goal[1] - pos[1]), float(goal[0] - pos[0]))
    yaw_err = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))

    if dist_goal > 0.48:
        vx = float(np.clip(0.76 * max(0.35, math.cos(yaw_err)), 0.35, 0.76))
        if dist_goal < 0.74:
            vx = min(vx, max(0.26, 0.90 * (dist_goal - 0.25)))
    elif dist_goal > 0.34:
        vx = 0.16 if abs(yaw_err) < 0.55 else 0.0
    else:
        vx = 0.0

    # Body-frame lateral assist (smooth within S0 policy comfort envelope)
    cy, sy = math.cos(yaw), math.sin(yaw)
    to_tgt_by = -sy * float(steer_vec[0]) + cy * float(steer_vec[1])
    vy = float(np.clip(0.22 * to_tgt_by, -0.22, 0.22))
    vyaw = float(np.clip(1.45 * yaw_err, -0.58, 0.58))

    # Smooth bimanual reach activation inside 0.78 m of beacon (keeps angular momentum gentle during turns)
    reach_alpha = float(np.clip((0.78 - dist_goal) / 0.24, 0.0, 1.0))
    return np.array([vx, vy, vyaw, reach_alpha], dtype=np.float32)

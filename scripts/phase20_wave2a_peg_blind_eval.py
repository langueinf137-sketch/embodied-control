"""Phase 20 Wave 2A Track A Real ManiSkill3 / SAPIEN PegInsertionSide-v1 Blind Eval (seeds >= 9000).

Evaluates frozen Phase 19A pure-vision and disjoint residual RL checkpoints across 24 brand-new
Phase 20 blind seeds (9000..9023) in real 6-DoF contact-rich SAPIEN Vulkan simulation (<= 12.0 CU).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import time
import traceback
import urllib.parse
import urllib.request
from typing import Any

FROZEN_SAFETY_FSM_SHA256 = "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"
EXPECTED_ENV_PACK_SHA256 = "db94fd89453ad4cb24ebc8c9fada0b9e3dcc22873f9c3bbe22c75607a57ec72a"
EXPECTED_ENV_PACK_BYTES = 2889814132

EXPECTED_DINOV2_SHAS: dict[str, str] = {
    "config.json": "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d",
    "model.safetensors": "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1",
}

FROZEN_P19A_CKPT_SHAS: dict[str, str] = {
    "phase19a_base_localizer.pt": "8e1d99f95d6e3dde62b9715ce9bd697185e0ca016eef7542612fb3c8d5b82c6e",
    "phase19a_wrist_refiner.pt": "8c2fc65ed195f3d4ccfc6f524eaaf59c729f3898246516dac71456c003341e5b",
    "phase19a_live_ibvs.pt": "2fa424297ffc0006915172bf2e4e9e4abfb3ec7259c52bca36d1fe8dddddd42b",
    "phase19a_residual_ppo.pt": "8c4f0c423f65a642f4fdd01bf7aa5fc7fcad9b14e8edfe2014bc94a86088d389",
}

PRE_UNASSIGN_DRAIN_S: float = 35.0
BLIND_SEEDS_P20_WAVE2A: tuple[int, ...] = tuple(range(9000, 9024))
MAX_EVAL_STEPS_W2A: int = 280

DRIVE_API_V3 = "https://www.googleapis.com/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"
SCRATCH_ROOT = pathlib.Path("/content/scratch")
ENV_DIR = SCRATCH_ROOT / "envs" / "emb-ms3-cu124"


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_drive_token() -> str:
    tok_path = os.environ.get("EMBODIED_DRIVE_TOKEN_PATH", "").strip()
    if not tok_path or not pathlib.Path(tok_path).is_file():
        raise RuntimeError("Missing ephemeral /dev/shm Drive access token.")
    data = json.loads(pathlib.Path(tok_path).read_text(encoding="utf-8"))
    tok = str(data.get("access_token") or "").strip()
    if not tok:
        raise RuntimeError("Empty access_token in EMBODIED_DRIVE_TOKEN_PATH.")
    return tok


def _drive_get_json(token: str, url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _drive_find_child(
    token: str, parent_id: str, name: str, *, is_folder: bool | None = None
) -> dict[str, Any]:
    esc = name.replace("\\", "\\\\").replace("'", "\\'")
    clauses = [f"name = '{esc}'", f"'{parent_id}' in parents", "trashed = false"]
    if is_folder is True:
        clauses.append(f"mimeType = '{FOLDER_MIME}'")
    elif is_folder is False:
        clauses.append(f"mimeType != '{FOLDER_MIME}'")
    qs = urllib.parse.urlencode(
        {"q": " and ".join(clauses), "fields": "files(id,name,mimeType,size)", "pageSize": 5}
    )
    data = _drive_get_json(token, f"{DRIVE_API_V3}/files?{qs}")
    files = data.get("files", [])
    if not files:
        raise FileNotFoundError(f"Drive item not found: {name} under parent {parent_id}")
    return files[0]


def _drive_resolve_path(
    token: str, rel_parts: list[str], *, expect_folder: bool = False
) -> dict[str, Any]:
    cur_id = "root"
    last_item: dict[str, Any] = {"id": "root", "name": "root"}
    for idx, part in enumerate(rel_parts):
        is_last = idx == len(rel_parts) - 1
        want_folder = True if not is_last else expect_folder
        last_item = _drive_find_child(token, cur_id, part, is_folder=want_folder)
        cur_id = last_item["id"]
    return last_item


def _drive_download_file(
    token: str,
    file_id: str,
    dest: pathlib.Path,
    expected_sha256: str = "",
    *,
    timeout_s: int = 600,
    max_retries: int = 3,
) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and expected_sha256 and _sha256_file(dest) == expected_sha256:
        return expected_sha256
    url = f"{DRIVE_API_V3}/files/{file_id}?alt=media"
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(dest, "wb") as fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    fh.write(chunk)
            got_sha = _sha256_file(dest)
            if expected_sha256 and got_sha != expected_sha256:
                dest.unlink(missing_ok=True)
                raise RuntimeError(
                    f"SHA-256 mismatch for {dest.name}: got={got_sha} expected={expected_sha256}"
                )
            return got_sha
        except Exception as exc:
            last_err = exc
            dest.unlink(missing_ok=True)
            print(f"[p20_w2a:dl] attempt {attempt}/{max_retries} failed for {dest.name}: {exc}", flush=True)
            if attempt < max_retries:
                time.sleep(3.0 * attempt)
    raise RuntimeError(f"Download failed for {dest.name}: {last_err}")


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


def _ensure_scratch_and_vulkan_egl() -> dict[str, str | None]:
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    p_scratch = pathlib.Path("/scratch")
    p_scratch.mkdir(parents=True, exist_ok=True)
    link = p_scratch / "embodied"
    if link.is_symlink():
        if os.readlink(link) != str(SCRATCH_ROOT):
            link.unlink()
            link.symlink_to(SCRATCH_ROOT)
    elif not link.exists():
        link.symlink_to(SCRATCH_ROOT)

    pkgs = [
        "zstd",
        "libvulkan1",
        "vulkan-tools",
        "libegl1",
        "libgl1",
        "libgles2",
        "libglvnd0",
        "libglib2.0-0",
        "libsm6",
        "libxext6",
        "libxrender1",
    ]
    print(f"[p20_w2a:sys] Installing Vulkan/EGL/zstd packages: {pkgs}", flush=True)
    rc = subprocess.run(
        [
            "bash",
            "-lc",
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
            + " ".join(pkgs),
        ],
        check=False,
    ).returncode
    if rc != 0 and shutil.which("zstd") is None:
        raise RuntimeError(f"apt-get install failed (rc={rc}) and zstd is missing")

    egl_so = next(
        (
            p
            for p in (
                pathlib.Path("/usr/lib64-nvidia/libEGL_nvidia.so.0"),
                pathlib.Path("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0"),
            )
            if p.exists()
        ),
        None,
    )
    egl_icd_path: str | None = None
    if egl_so is not None:
        icd_dir = pathlib.Path("/usr/share/glvnd/egl_vendor.d")
        icd_dir.mkdir(parents=True, exist_ok=True)
        egl_icd = icd_dir / "10_nvidia.json"
        egl_icd.write_text(
            json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": str(egl_so)}}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        egl_icd_path = str(egl_icd)

    existing_vk = [
        str(p)
        for d in (pathlib.Path("/etc/vulkan/icd.d"), pathlib.Path("/usr/share/vulkan/icd.d"))
        if d.is_dir()
        for p in sorted(d.glob("*.json"))
    ]
    vk_icd_path: str | None = next(
        (c for c in existing_vk if "nvidia" in pathlib.Path(c).name.lower()), None
    )
    glx_so = next(
        (
            p
            for p in (
                pathlib.Path("/usr/lib64-nvidia/libGLX_nvidia.so.0"),
                pathlib.Path("/usr/lib/x86_64-linux-gnu/libGLX_nvidia.so.0"),
            )
            if p.exists()
        ),
        None,
    )
    if vk_icd_path is None and glx_so is not None:
        vk_dir = pathlib.Path("/usr/share/vulkan/icd.d")
        vk_dir.mkdir(parents=True, exist_ok=True)
        vk_icd = vk_dir / "nvidia_icd.json"
        vk_icd.write_text(
            json.dumps(
                {
                    "file_format_version": "1.0.0",
                    "ICD": {"library_path": str(glx_so), "api_version": "1.3.280"},
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        vk_icd_path = str(vk_icd)

    return {"egl_icd_path": egl_icd_path, "vk_icd_path": vk_icd_path}


def _sanitize_ld_library_path(env: dict[str, str]) -> dict[str, str]:
    out = dict(env)
    ld = out.get("LD_LIBRARY_PATH", "")
    if ld:
        out["LD_LIBRARY_PATH"] = ":".join(
            p for p in ld.split(":") if p and "/usr/local/cuda" not in p
        )
    return out


def _restore_ms3_env_pack(token: str, drive_root: str) -> pathlib.Path:
    venv_py = ENV_DIR / "bin" / "python"
    if not venv_py.is_file():
        pack_item = _drive_resolve_path(
            token, [drive_root, "env_packs", "noble", "emb-ms3-cu124.tar.zst"]
        )
        pack_local = SCRATCH_ROOT / "emb-ms3-cu124.tar.zst"
        print("[p20_w2a:env] Downloading emb-ms3-cu124.tar.zst from Drive...", flush=True)
        _drive_download_file(
            token, pack_item["id"], pack_local, EXPECTED_ENV_PACK_SHA256, timeout_s=600
        )
        if pack_local.stat().st_size != EXPECTED_ENV_PACK_BYTES:
            pack_local.unlink(missing_ok=True)
            raise RuntimeError("emb-ms3-cu124.tar.zst byte count mismatch")
        ENV_DIR.parent.mkdir(parents=True, exist_ok=True)
        if ENV_DIR.exists():
            shutil.rmtree(ENV_DIR)
        print("[p20_w2a:env] Extracting emb-ms3-cu124.tar.zst...", flush=True)
        subprocess.run(
            ["tar", "-I", "zstd -T0", "-xf", str(pack_local), "-C", str(ENV_DIR.parent)],
            check=True,
        )
        pack_local.unlink(missing_ok=True)

    scratch_repos = SCRATCH_ROOT / "repos"
    scratch_repos.mkdir(parents=True, exist_ok=True)
    for rname in ("le-wm", "vjepa2"):
        rsrc = ENV_DIR / "repos" / rname
        if rsrc.is_dir():
            slink = scratch_repos / rname
            if slink.is_symlink():
                slink.unlink()
            elif slink.exists():
                shutil.rmtree(slink)
            slink.symlink_to(rsrc)

    sub_env = _sanitize_ld_library_path(os.environ.copy())
    chk = subprocess.run(
        [str(venv_py), "-c", "import torchvision, PIL"],
        env=sub_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if chk.returncode != 0:
        print("[p20_w2a:env] Installing torchvision==0.21.0 and pillow into venv...", flush=True)
        subprocess.run(
            [
                "bash",
                "-lc",
                f"({venv_py} -m pip install -q --no-deps --extra-index-url https://download.pytorch.org/whl/cu124 'torchvision==0.21.0' || "
                f"{venv_py} -m pip install -q --no-deps 'torchvision==0.21.0') && "
                f"{venv_py} -m pip install -q pillow safetensors",
            ],
            env=sub_env,
            check=True,
        )
    return venv_py


def _bootstrap_parent() -> int:
    assert min(BLIND_SEEDS_P20_WAVE2A) >= 9000
    assert PRE_UNASSIGN_DRAIN_S >= 35.0

    token = _load_drive_token()
    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")

    work_dir = pathlib.Path("/tmp/phase20_wave2a_work")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    repo_root = _fetch_repo_commit(owner, repo, commit_sha, work_dir / "repo")
    gfx = _ensure_scratch_and_vulkan_egl()
    venv_py = _restore_ms3_env_pack(token, drive_root)

    dino_folder = _drive_resolve_path(
        token, [drive_root, "weights", "dinov2-small"], expect_folder=True
    )
    dino_dir = SCRATCH_ROOT / "hf_cache" / "dinov2-small"
    dino_dir.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in EXPECTED_DINOV2_SHAS.items():
        item = _drive_find_child(token, dino_folder["id"], fname, is_folder=False)
        _drive_download_file(token, item["id"], dino_dir / fname, exp_sha, timeout_s=300)

    p19a_folder = _drive_resolve_path(
        token, [drive_root, "runs", "phase19_a"], expect_folder=True
    )
    ckpt_dir = work_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in FROZEN_P19A_CKPT_SHAS.items():
        item = _drive_find_child(token, p19a_folder["id"], fname, is_folder=False)
        _drive_download_file(token, item["id"], ckpt_dir / fname, exp_sha, timeout_s=300)
        print(f"[p20_w2a:ckpt] Verified {fname} SHA-256 ({exp_sha[:12]}...)", flush=True)

    child_env = _sanitize_ld_library_path(os.environ.copy())
    child_env["MPLBACKEND"] = "Agg"
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env["HF_HOME"] = str(SCRATCH_ROOT / "hf_cache")
    if gfx.get("vk_icd_path"):
        child_env["VK_ICD_FILENAMES"] = str(gfx["vk_icd_path"])
    if gfx.get("egl_icd_path"):
        child_env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(gfx["egl_icd_path"])

    worker_script = repo_root / "scripts" / "phase20_wave2a_peg_blind_eval.py"
    proc = subprocess.Popen(
        [
            str(venv_py),
            "-u",
            str(worker_script),
            "--in-ms3-venv",
            "--repo-root",
            str(repo_root),
            "--ckpt-dir",
            str(ckpt_dir),
            "--dinov2-dir",
            str(dino_dir),
        ],
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line.rstrip("\r\n"), flush=True)
    return int(proc.wait())


def _run_in_ms3_venv(
    repo_root: pathlib.Path, ckpt_dir: pathlib.Path, dinov2_dir: pathlib.Path
) -> int:
    t0 = time.monotonic()
    for p in (
        repo_root,
        repo_root / "stacks" / "jepa_lewm",
        repo_root / "stacks" / "stack_b",
        repo_root / "bin",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    if fsm_sha != FROZEN_SAFETY_FSM_SHA256:
        raise RuntimeError(f"safety_fsm.py SHA mismatch: {fsm_sha}")

    verified_ckpts: dict[str, str] = {}
    for fname, exp_sha in FROZEN_P19A_CKPT_SHAS.items():
        got = _sha256_file(ckpt_dir / fname)
        if got != exp_sha:
            raise RuntimeError(f"Checkpoint SHA mismatch for {fname}: {got} != {exp_sha}")
        verified_ckpts[fname] = got

    import gymnasium as gym  # type: ignore[import-not-found]
    import mani_skill  # type: ignore[import-not-found]
    import mani_skill.envs  # type: ignore[import-not-found]  # noqa: F401
    import numpy as np
    import sapien  # type: ignore[import-not-found]
    import torch

    from phase11a_residual_force import extract_real_sapien_ee_wrench
    from phase12a_residual_force import embed_tactile_wrench_7d
    from phase13a_tier1_env import NoisyWristFTSensor, assert_non_privileged_obs
    from phase14a_peg_expert import (
        _apply_peg_physics_dr,
        _extract_bool_flag,
        extract_sapien_peg_snapshot,
        fmt_wilson_14a,
        quat_wxyz_to_rotmat,
        verify_sapien_tcp_jacobian_fd,
    )
    from phase15a_peg_policy import _extract_proprio_18d, extract_dual_view_rgb_15a
    from phase16a_peg_residual_rl import exact_mcnemar_16a, exact_wilcoxon_16a
    from phase17a_peg_spiral_impedance_rl import _compute_non_privileged_tcp_kinematics_17a
    from phase18a_peg_ibvs_spiral_rl import (
        IBVSForceFSMState18A,
        build_ibvs_residual_rl_obs_18a,
        build_peg_ibvs_residual_ppo_18a,
    )
    from phase18a_pure_vision_w17 import (
        build_wrist_cam_ibvs_refiner_18a,
        compose_c2f_targets_from_pure_vision_18a,
        compute_train_only_wrist_ibvs_targets_18a,
    )
    from phase19a_live_peg_ibvs import (
        BASE_CAM_SEEDS_19A,
        DEFAULT_PEG_TIP_OFFSET_M_19A,
        DEMO_IBVS_SEEDS_19A,
        RL_TRAIN_SEEDS_19A,
        VAL_SEEDS_19A,
        FeatherSpiralConfig19A,
        FeatherSpiralIBVSController19A,
        assert_phase19a_seed_firewall,
        build_highres_base_cam_localizer_19a,
        build_live_peg_to_hole_ibvs_19a,
        compute_train_only_live_peg_to_hole_target_19a,
    )
    from phase20_seed_firewall import assert_phase20_seed_firewall
    from pretrained_jepa_v3 import FrozenPretrainedBackbone

    assert_phase19a_seed_firewall(
        BASE_CAM_SEEDS_19A,
        DEMO_IBVS_SEEDS_19A,
        RL_TRAIN_SEEDS_19A,
        VAL_SEEDS_19A,
        BLIND_SEEDS_P20_WAVE2A,
    )
    p20_fw = assert_phase20_seed_firewall(
        train_seeds=sorted(set(BASE_CAM_SEEDS_19A) | set(DEMO_IBVS_SEEDS_19A) | set(RL_TRAIN_SEEDS_19A)),
        val_seeds=VAL_SEEDS_19A,
        blind_seeds=BLIND_SEEDS_P20_WAVE2A,
        pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable in emb-ms3-cu124 runtime.")
    gpu_name = torch.cuda.get_device_name(0)

    backbone = FrozenPretrainedBackbone("dinov2_small", dinov2_dir=dinov2_dir).to(device).eval()
    dino_dim = int(getattr(backbone, "token_dim", 384))

    base_net = build_highres_base_cam_localizer_19a(dino_dim=dino_dim).to(device)
    base_net.load_state_dict(
        torch.load(ckpt_dir / "phase19a_base_localizer.pt", map_location=device, weights_only=True)
    )
    base_net.eval()
    for p in base_net.parameters():
        p.requires_grad_(False)

    wrist_net = build_wrist_cam_ibvs_refiner_18a(dino_dim=dino_dim).to(device)
    wrist_net.load_state_dict(
        torch.load(ckpt_dir / "phase19a_wrist_refiner.pt", map_location=device, weights_only=True)
    )
    wrist_net.eval()
    for p in wrist_net.parameters():
        p.requires_grad_(False)

    live_net = build_live_peg_to_hole_ibvs_19a(dino_dim=dino_dim).to(device)
    live_net.load_state_dict(
        torch.load(ckpt_dir / "phase19a_live_ibvs.pt", map_location=device, weights_only=True)
    )
    live_net.eval()
    for p in live_net.parameters():
        p.requires_grad_(False)

    res_ppo, _ = build_peg_ibvs_residual_ppo_18a()
    res_ppo = res_ppo.to(device)
    res_ppo.load_state_dict(
        torch.load(ckpt_dir / "phase19a_residual_ppo.pt", map_location=device, weights_only=True)
    )
    res_ppo.eval()
    for p in res_ppo.parameters():
        p.requires_grad_(False)

    zero_shortcut_flags_ok = bool(
        getattr(base_net, "USES_PROPRIO", True) is False
        and getattr(base_net, "USES_QVEL", True) is False
        and getattr(base_net, "USES_TCP_POS", True) is False
        and getattr(live_net, "USES_PROPRIO", True) is False
        and getattr(live_net, "USES_QVEL", True) is False
        and getattr(live_net, "USES_TCP_POS", True) is False
        and getattr(wrist_net, "USES_PROPRIO", True) is False
        and getattr(wrist_net, "USES_QVEL", True) is False
        and getattr(wrist_net, "USES_TCP_POS", True) is False
    )
    if not zero_shortcut_flags_ok:
        raise RuntimeError("Vision network zero-shortcut invariant failed.")

    env = gym.make(
        "PegInsertionSide-v1",
        robot_uids="panda_wristcam",
        obs_mode="rgbd",
        control_mode="pd_joint_pos",
        reward_mode="dense",
        sensor_configs=dict(width=224, height=224),
        sim_backend="cpu",
        render_backend="gpu",
        render_mode="rgb_array",
        num_envs=1,
        max_episode_steps=MAX_EVAL_STEPS_W2A + 45,
    )

    try:
        uw = env.unwrapped
        robot = uw.agent.robot
        pmodel = robot.create_pinocchio_model()
        tcp_idx = [str(link.name) for link in robot.get_links()].index(str(uw.agent.tcp.name))
        jac_fd = verify_sapien_tcp_jacobian_fd(env, pmodel, tcp_idx)
        act_low = np.asarray(env.action_space.low, dtype=np.float32).reshape(-1)
        act_high = np.asarray(env.action_space.high, dtype=np.float32).reshape(-1)
        ft = NoisyWristFTSensor(seed=4000)
        cfg19 = FeatherSpiralConfig19A()

        # Pre-blind <8000 GT controller sanity gate (7800..7805)
        gt_ok = 0
        gt_ctrl = FeatherSpiralIBVSController19A(
            cfg=cfg19, use_live_ibvs=True, use_feather_spiral=True
        )
        for gs in VAL_SEEDS_19A[:6]:
            g_obs, g_info = env.reset(seed=int(gs))
            _apply_peg_physics_dr(env, int(gs))
            ft.reset(seed=int(gs))
            gt_ctrl.reset()
            g_ins = None
            for _ in range(MAX_EVAL_STEPS_W2A):
                gw6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
                gnw6 = ft.measure(gw6)
                gp18 = _extract_proprio_18d(g_obs)
                gg = _extract_bool_flag(g_info, "is_grasped") or _extract_bool_flag(
                    g_info, "is_peg_grasped"
                )
                gsn = extract_sapien_peg_snapshot(
                    env,
                    pmodel,
                    tcp_idx,
                    wrench_6d=gw6,
                    is_grasped=gg,
                    is_success=_extract_bool_flag(g_info, "success"),
                )
                if g_ins is None:
                    rh = quat_wxyz_to_rotmat(gsn.hole_quat_wxyz)
                    hx_g = rh[:, 0] / max(float(np.linalg.norm(rh[:, 0])), 1e-9)
                    if float(np.dot(hx_g, gsn.hole_pos - gsn.peg_pos)) < 0.0:
                        hx_g = -hx_g
                    g_ins = hx_g.copy()
                live_gt = compute_train_only_live_peg_to_hole_target_19a(
                    gsn, locked_insert_dir=g_ins, contact_standoff_m=0.004
                )
                r_tcp_g = quat_wxyz_to_rotmat(gsn.tcp_quat_wxyz)
                pred_hole_tcp_gt = np.concatenate(
                    [r_tcp_g.T @ live_gt[:3], r_tcp_g.T @ live_gt[3:6]], axis=0
                )
                g_tip_off = (
                    float(np.clip(np.dot(gsn.peg_head_pos - gsn.tcp_pos, g_ins), 0.08, 0.24))
                    if gg
                    else DEFAULT_PEG_TIP_OFFSET_M_19A
                )
                gw_gt = compute_train_only_wrist_ibvs_targets_18a(
                    gsn, locked_insert_dir=g_ins, grasp_rel_p=None, grasp_rel_q=None
                )
                gt_ctrl.update_kinematic_displacement_history(gsn.tcp_pos, gsn.tcp_quat_wxyz)
                g_act, _ = gt_ctrl.compute_joint_command(
                    pred_grasp_4d=np.array(
                        [
                            gw_gt["grasp_6d"][0],
                            gw_gt["grasp_6d"][1],
                            gw_gt["grasp_6d"][2],
                            gw_gt["grasp_6d"][5],
                        ]
                    ),
                    pred_grasp_rot_3d=gw_gt["grasp_6d"][3:6],
                    pred_hole_6d=pred_hole_tcp_gt,
                    live_hole_6d=live_gt,
                    aligned_insert_dir_world=g_ins,
                    proprio_18d=gp18,
                    qpos_7=gsn.qpos_7,
                    tcp_pos=gsn.tcp_pos,
                    tcp_quat_wxyz=gsn.tcp_quat_wxyz,
                    jacobian_world_6x7=gsn.jacobian_6x7,
                    noisy_w6=gnw6,
                    act_low=act_low,
                    act_high=act_high,
                    peg_tip_offset_m=g_tip_off,
                )
                g_obs, _, gt_term, gt_trunc, g_info = env.step(g_act)
                if _extract_bool_flag(g_info, "success"):
                    gt_ok += 1
                    break
                if bool(
                    gt_term.any() if isinstance(gt_term, torch.Tensor) else np.any(gt_term)
                ) or bool(
                    gt_trunc.any() if isinstance(gt_trunc, torch.Tensor) else np.any(gt_trunc)
                ):
                    break
        print(f"[p20_w2a:gt_gate] val_7800_7805={gt_ok}/6", flush=True)
        if gt_ok < 5:
            raise RuntimeError(f"GT controller sanity gate < 5/6 ({gt_ok}/6)")

        # Strictly Paired 4-Arm Blind Evaluation on Phase 20 Seeds 9000..9023 (n = 24)
        arm_specs = (
            ("p18_base_only_anchor", False, False, False),
            ("p19_live_dual_ibvs_vision", True, False, False),
            ("p19_live_dual_ibvs_feather_spiral", True, True, False),
            ("p19_live_dual_ibvs_feather_spiral_rl", True, True, True),
        )

        arms_out: dict[str, dict[str, Any]] = {}
        non_priv_checks = 0

        for arm_name, use_live, use_sp, use_rl in arm_specs:
            outcomes: list[int] = []
            pfs: list[float] = []
            fin_zs: list[float] = []
            per_seed: list[dict[str, Any]] = []
            sp_tot, lat_tot = 0, 0
            ctrl = FeatherSpiralIBVSController19A(
                cfg=cfg19, use_live_ibvs=use_live, use_feather_spiral=use_sp
            )

            for s in BLIND_SEEDS_P20_WAVE2A:
                assert int(s) >= 9000
                obs, _ = env.reset(seed=int(s))
                _apply_peg_physics_dr(env, int(s))
                ft.reset(seed=int(s))
                ctrl.reset()
                b0, _, _, _, _ = extract_dual_view_rgb_15a(obs)
                b0_lock = np.asarray(b0, dtype=np.uint8).copy()
                bp_lock, bkp_lock = base_net.predict_single_with_kps(
                    b0_lock, device, backbone=backbone
                )

                succ = 0
                pf = 0.0
                fin_z_mm = 0.0
                fin_ax_mm = 0.0
                min_yz_mm = 9999.0
                fin_pitch_deg = 0.0
                fin_roll_deg = 0.0
                steps_used = 0
                info: Any = {}

                for st_i in range(MAX_EVAL_STEPS_W2A):
                    steps_used = st_i + 1
                    br, wr, _, _, _ = extract_dual_view_rgb_15a(obs)
                    p18 = _extract_proprio_18d(obs)
                    tw6 = np.asarray(extract_real_sapien_ee_wrench(env), dtype=np.float32)
                    nw6 = ft.measure(tw6)
                    w7 = np.asarray(embed_tactile_wrench_7d(nw6), dtype=np.float32)
                    if st_i == 0:
                        assert_non_privileged_obs(
                            {
                                "base_rgb": br,
                                "wrist_rgb": wr,
                                "proprio": p18,
                                "wrench_7d_noisy": w7,
                                "instruction": "Insert the peg into the side hole.",
                                "nominal_camera_meta": {"fovy_deg": 60.0},
                            }
                        )
                        non_priv_checks += 1

                    q7_c, tp, tq, jw = _compute_non_privileged_tcp_kinematics_17a(
                        env, pmodel, tcp_idx
                    )
                    _, disp6 = ctrl.update_kinematic_displacement_history(tp, tq)
                    wg_o = None
                    wk_64 = np.zeros(64, dtype=np.float32)
                    if ctrl.state in (
                        IBVSForceFSMState18A.APPROACH_GRASP_IBVS,
                        IBVSForceFSMState18A.DESCEND_CLAMP,
                    ):
                        wo = wrist_net.predict_single(wr, device, backbone=backbone)
                        wg_o = wo["grasp_6d"]
                        wk_64 = wo["keypoints_64d"]

                    ct = compose_c2f_targets_from_pure_vision_18a(
                        bp_lock, tp, tq, wrist_grasp_6d=wg_o, use_wrist_hole=False
                    )
                    live_o = None
                    live_kp = np.concatenate([bkp_lock, wk_64], axis=0)
                    if use_live and ctrl.should_query_live_ibvs():
                        live_o, live_kp = live_net.predict_single_with_kps(
                            br, b0_lock, wr, device, backbone=backbone
                        )

                    rl_a = None
                    if use_rl:
                        ro = build_ibvs_residual_rl_obs_18a(
                            live_kp,
                            (live_o if live_o is not None else ct["hole_6d"]),
                            p18,
                            disp6,
                            w7,
                            ctrl.get_axial_wrench_features_4d(),
                            ctrl.get_phase_features_4d(),
                            base_rgb=br,
                            wrist_rgb=wr,
                        )
                        with torch.no_grad():
                            rl_a = (
                                res_ppo.act_deterministic(torch.from_numpy(ro[None, :]).to(device))
                                .squeeze(0)
                                .cpu()
                                .numpy()
                            )

                    act_cmd, _ = ctrl.compute_joint_command(
                        pred_grasp_4d=ct["grasp_4d"],
                        pred_grasp_rot_3d=ct["grasp_rot_3d"],
                        pred_hole_6d=ct["hole_6d"],
                        live_hole_6d=live_o,
                        aligned_insert_dir_world=ct["aligned_insert_dir_world"],
                        proprio_18d=p18,
                        qpos_7=q7_c,
                        tcp_pos=tp,
                        tcp_quat_wxyz=tq,
                        jacobian_world_6x7=jw,
                        noisy_w6=nw6,
                        act_low=act_low,
                        act_high=act_high,
                        rl_action_8=rl_a,
                        peg_tip_offset_m=float(np.clip(bp_lock[10], 0.08, 0.24)),
                    )

                    # Read-only post-command diagnostic telemetry (never fed back to policy)
                    dsn = extract_sapien_peg_snapshot(
                        env, pmodel, tcp_idx, wrench_6d=tw6, is_grasped=False, is_success=False
                    )
                    d_hh = dsn.peg_head_pos - dsn.hole_pos
                    fin_z_mm = float(d_hh[2]) * 1000.0
                    rh_d = quat_wxyz_to_rotmat(dsn.hole_quat_wxyz)
                    ix_d = rh_d[:, 0] / max(float(np.linalg.norm(rh_d[:, 0])), 1e-9)
                    if float(np.dot(ix_d, dsn.hole_pos - dsn.peg_pos)) < 0.0:
                        ix_d = -ix_d
                    fin_ax_mm = float(np.dot(d_hh, ix_d)) * 1000.0
                    min_yz_mm = min(
                        min_yz_mm,
                        float(np.linalg.norm(d_hh - float(np.dot(d_hh, ix_d)) * ix_d)) * 1000.0,
                    )
                    if st_i == MAX_EVAL_STEPS_W2A - 1:
                        drot_b = compute_train_only_live_peg_to_hole_target_19a(
                            dsn, locked_insert_dir=ix_d
                        )[3:6]
                        fin_roll_deg = math.degrees(float(np.dot(drot_b, ix_d)))
                        fin_pitch_deg = math.degrees(float(drot_b[1]))

                    obs, _, term, trunc, info = env.step(act_cmd)
                    pf = max(pf, float(np.linalg.norm(tw6[:3])))
                    if _extract_bool_flag(info, "success"):
                        drot_b = compute_train_only_live_peg_to_hole_target_19a(
                            dsn, locked_insert_dir=ix_d
                        )[3:6]
                        fin_roll_deg = math.degrees(float(np.dot(drot_b, ix_d)))
                        fin_pitch_deg = math.degrees(float(drot_b[1]))
                        succ = 1
                        break
                    if bool(
                        term.any() if isinstance(term, torch.Tensor) else np.any(term)
                    ) or bool(
                        trunc.any() if isinstance(trunc, torch.Tensor) else np.any(trunc)
                    ):
                        break

                outcomes.append(succ)
                pfs.append(round(pf, 3))
                fin_zs.append(round(fin_z_mm, 2))
                sp_tot += ctrl.fk_spiral_triggers_total
                lat_tot += ctrl.fk_drop_in_latches_total
                per_seed.append(
                    {
                        "seed": int(s),
                        "success": succ,
                        "steps_used": int(steps_used),
                        "final_state": ctrl.state.value,
                        "peak_force_n": round(pf, 2),
                        "fin_ax_mm": round(fin_ax_mm, 2),
                        "fin_z_mm": round(fin_z_mm, 2),
                        "min_hole_yz_mm": round(min_yz_mm, 2),
                        "fin_pitch_deg": round(fin_pitch_deg, 2),
                        "fin_roll_deg": round(fin_roll_deg, 2),
                        "spiral": ctrl.fk_spiral_triggers_total,
                        "latch": ctrl.fk_drop_in_latches_total,
                        "grip_lock_steps": ctrl.grasp_latch.locked_steps,
                    }
                )

            wr_s = fmt_wilson_14a(outcomes)
            arms_out[arm_name] = {
                "sr_wilson95": wr_s,
                "mean_peak_force_n": round(float(np.mean(pfs)), 3),
                "peak_forces_n": pfs,
                "mean_fin_z_mm": round(float(np.mean(fin_zs)), 2),
                "fin_z_values_mm": fin_zs,
                "seeds_with_grasp_lock": sum(1 for d in per_seed if d["grip_lock_steps"] > 0),
                "spiral_triggers_total": sp_tot,
                "drop_in_latches_total": lat_tot,
                "per_seed_diagnostics": per_seed,
            }
            print(
                f"[p20_w2a:{arm_name}] SR={wr_s['k']}/{wr_s['n']} ({wr_s['pct']:.2f}%) "
                f"CI95=[{wr_s['ci95_low_pct']:.2f}%, {wr_s['ci95_high_pct']:.2f}%] "
                f"mean_pf={arms_out[arm_name]['mean_peak_force_n']:.2f}N "
                f"mean_fin_z={arms_out[arm_name]['mean_fin_z_mm']:+.2f}mm "
                f"sp={sp_tot} lat={lat_tot}",
                flush=True,
            )
    finally:
        env.close()

    a_o = arms_out["p18_base_only_anchor"]["sr_wilson95"]["outcomes"]
    b_o = arms_out["p19_live_dual_ibvs_vision"]["sr_wilson95"]["outcomes"]
    c_o = arms_out["p19_live_dual_ibvs_feather_spiral"]["sr_wilson95"]["outcomes"]
    d_o = arms_out["p19_live_dual_ibvs_feather_spiral_rl"]["sr_wilson95"]["outcomes"]
    a_pf = arms_out["p18_base_only_anchor"]["peak_forces_n"]
    c_pf = arms_out["p19_live_dual_ibvs_feather_spiral"]["peak_forces_n"]
    d_pf = arms_out["p19_live_dual_ibvs_feather_spiral_rl"]["peak_forces_n"]

    gate_ok = bool(
        fsm_sha == FROZEN_SAFETY_FSM_SHA256
        and zero_shortcut_flags_ok
        and bool(jac_fd.get("fd_ok"))
        and gt_ok >= 5
        and non_priv_checks == len(BLIND_SEEDS_P20_WAVE2A) * len(arm_specs)
        and bool(p20_fw.get("disjoint_verified"))
    )

    report = {
        "phase": "phase20_wave2a_maniskill3_peg_blind_9000plus",
        "task": "PegInsertionSide-v1",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "gpu_name": gpu_name,
        "torch_version": str(torch.__version__),
        "mani_skill_version": str(getattr(mani_skill, "__version__", "unknown")),
        "sapien_version": str(getattr(sapien, "__version__", "unknown")),
        "safety_fsm_sha256": fsm_sha,
        "env_pack_sha256": EXPECTED_ENV_PACK_SHA256,
        "frozen_p19a_ckpt_sha256": verified_ckpts,
        "uses_proprio_or_qvel_in_vision": False,
        "non_privileged_obs_checks": non_priv_checks,
        "blind_seed_range": [min(BLIND_SEEDS_P20_WAVE2A), max(BLIND_SEEDS_P20_WAVE2A)],
        "blind_seed_count": len(BLIND_SEEDS_P20_WAVE2A),
        "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
        "seed_firewall_summary": p20_fw,
        "jacobian_fd_check": jac_fd,
        "gt_val_7800_7805_k": gt_ok,
        "spiral_r_max_mm": round(float(cfg19.spiral_r_max_m) * 1000.0, 1),
        "spiral_axial_preload_mm": round(float(cfg19.spiral_axial_preload_m) * 1000.0, 2),
        "arms": arms_out,
        "mcnemar_b_vs_a": exact_mcnemar_16a(b_o, a_o),
        "mcnemar_c_vs_a": exact_mcnemar_16a(c_o, a_o),
        "mcnemar_c_vs_b": exact_mcnemar_16a(c_o, b_o),
        "mcnemar_d_vs_a": exact_mcnemar_16a(d_o, a_o),
        "mcnemar_d_vs_c": exact_mcnemar_16a(d_o, c_o),
        "wilcoxon_pf_c_vs_a": exact_wilcoxon_16a(c_pf, a_pf),
        "wilcoxon_pf_d_vs_a": exact_wilcoxon_16a(d_pf, a_pf),
        "gate_ok": gate_ok,
    }
    print(f"__SMOKE_REPORT_JSON__:{json.dumps(report, sort_keys=True)}", flush=True)
    time.sleep(5.0)
    return 0 if gate_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-ms3-venv", action="store_true")
    parser.add_argument("--repo-root", type=pathlib.Path, default=None)
    parser.add_argument("--ckpt-dir", type=pathlib.Path, default=None)
    parser.add_argument("--dinov2-dir", type=pathlib.Path, default=None)
    args = parser.parse_args()
    try:
        if args.in_ms3_venv:
            assert args.repo_root and args.ckpt_dir and args.dinov2_dir
            return _run_in_ms3_venv(args.repo_root, args.ckpt_dir, args.dinov2_dir)
        return _bootstrap_parent()
    except Exception as exc:
        err_report = {
            "phase": "phase20_wave2a_maniskill3_peg_blind_9000plus",
            "gate_ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1800:],
        }
        print(f"__SMOKE_REPORT_JSON__:{json.dumps(err_report, sort_keys=True)}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

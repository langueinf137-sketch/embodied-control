"""Phase 20 Wave 2B Track B Real Unitree G1 Stand-Up Closed-Loop Blind Eval (seeds >= 9000).

Executed on Colab L4 (<= 10.0 CU) via `pr_script` with ephemeral `/dev/shm` Drive access token
injected by `cloud_control/colab_runner_job.py` (mode 0600, zero-byte shredded in `finally:`).

Zero-trust invariants:
- Fetches exact public GitHub commit tarball and verifies frozen `stacks/stack_b/safety_fsm.py` SHA-256.
- Downloads frozen 100M `phase18b_standup_rl.safetensors` from private Google Drive and verifies exact
  SHA-256 (`84ed888cc0b039d6de8b522af465aa2288b77286dbe69179e9c146687333bc3c`).
- Runs REAL Unitree G1 MuJoCo CPU `float64` closed-loop standup (`G1Phase7BEnv`, `BimodalMoEStandupACV18`
  with 96D onboard IMU `actor_obs` routing, `assist_force == 0.0`, `xfrc_applied == 0.0`,
  `pelvis_z >= 0.72 m`, `tilt < 25 deg`, `hold >= 1.0 s`) on brand-new Phase 20 blind seeds `9000..9011`.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from typing import Any

FROZEN_SAFETY_FSM_SHA256 = "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"
FROZEN_18B_CKPT_SHA256 = "84ed888cc0b039d6de8b522af465aa2288b77286dbe69179e9c146687333bc3c"
PRE_UNASSIGN_DRAIN_S: float = 35.0

BLIND_SEEDS_P20_WAVE2B: tuple[int, ...] = tuple(range(9000, 9012))  # 12 blind seeds (6 supine + 6 prone)
DRIVE_API_V3 = "https://www.googleapis.com/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_drive_token() -> str:
    tok_path = os.environ.get("EMBODIED_DRIVE_TOKEN_PATH", "").strip()
    if not tok_path or not pathlib.Path(tok_path).is_file():
        raise RuntimeError(
            "Missing ephemeral /dev/shm Drive access token (EMBODIED_DRIVE_TOKEN_PATH). "
            "Redeploy cloud_control/colab_runner_job.py to enable Drive asset bootstrap."
        )
    data = json.loads(pathlib.Path(tok_path).read_text(encoding="utf-8"))
    tok = str(data.get("access_token") or "").strip()
    if not tok:
        raise RuntimeError("Empty access_token in EMBODIED_DRIVE_TOKEN_PATH.")
    return tok


def _drive_get_json(token: str, url: str) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _drive_find_child(token: str, parent_id: str, name: str, *, is_folder: bool | None = None) -> dict[str, Any]:
    esc = name.replace("\\", "\\\\").replace("'", "\\'")
    clauses = [f"name = '{esc}'", f"'{parent_id}' in parents", "trashed = false"]
    if is_folder is True:
        clauses.append(f"mimeType = '{FOLDER_MIME}'")
    elif is_folder is False:
        clauses.append(f"mimeType != '{FOLDER_MIME}'")
    qs = urllib.parse.urlencode({"q": " and ".join(clauses), "fields": "files(id,name,mimeType,size)", "pageSize": 5})
    data = _drive_get_json(token, f"{DRIVE_API_V3}/files?{qs}")
    files = data.get("files", [])
    if not files:
        raise FileNotFoundError(f"Drive item not found: {name} under parent {parent_id}")
    return files[0]


def _drive_resolve_path(token: str, rel_parts: list[str], *, expect_folder: bool = False) -> dict[str, Any]:
    cur_id = "root"
    last_item: dict[str, Any] = {"id": "root", "name": "root"}
    for idx, part in enumerate(rel_parts):
        is_last = idx == len(rel_parts) - 1
        want_folder = True if not is_last else expect_folder
        last_item = _drive_find_child(token, cur_id, part, is_folder=want_folder)
        cur_id = last_item["id"]
    return last_item


def _drive_download_file(token: str, file_id: str, dest: pathlib.Path) -> pathlib.Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{DRIVE_API_V3}/files/{file_id}?alt=media"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as fh:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
    return dest


def _drive_download_folder(token: str, folder_id: str, dest_dir: pathlib.Path) -> list[str]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    qs = urllib.parse.urlencode(
        {"q": f"'{folder_id}' in parents and trashed = false", "fields": "files(id,name,mimeType)", "pageSize": 100}
    )
    data = _drive_get_json(token, f"{DRIVE_API_V3}/files?{qs}")
    downloaded: list[str] = []
    for item in data.get("files", []):
        if item.get("mimeType") == FOLDER_MIME:
            continue
        _drive_download_file(token, item["id"], dest_dir / item["name"])
        downloaded.append(item["name"])
    return downloaded


def _fetch_repo_commit(owner: str, repo: str, sha: str, dest: pathlib.Path) -> pathlib.Path:
    url = f"https://github.com/{owner}/{repo}/archive/{sha}.tar.gz"
    with urllib.request.urlopen(url, timeout=90) as resp:
        raw = resp.read()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        tf.extractall(path=dest)
    roots = [p for p in dest.iterdir() if p.is_dir()]
    if not roots:
        raise RuntimeError(f"Empty tarball from {url}")
    repo_root = roots[0]
    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    if fsm_sha != FROZEN_SAFETY_FSM_SHA256:
        raise RuntimeError(f"safety_fsm.py SHA mismatch: {fsm_sha} != {FROZEN_SAFETY_FSM_SHA256}")
    return repo_root


def _ensure_deps() -> None:
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"
    os.environ["MPLBACKEND"] = "Agg"
    egl_path = pathlib.Path("/usr/share/glvnd/egl_vendor.d/10_nvidia.json")
    if not egl_path.exists():
        try:
            egl_path.parent.mkdir(parents=True, exist_ok=True)
            egl_path.write_text(
                json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": "libEGL_nvidia.so.0"}}, indent=2)
                + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass
    for mod, pkg in [("mujoco", "mujoco"), ("safetensors", "safetensors")]:
        try:
            __import__(mod)
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)


def main() -> int:
    t0 = time.monotonic()
    assert min(BLIND_SEEDS_P20_WAVE2B) >= 9000
    assert PRE_UNASSIGN_DRAIN_S >= 35.0

    _ensure_deps()
    token = _load_drive_token()
    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")

    work_dir = pathlib.Path("/tmp/phase20_wave2b_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    repo_root = _fetch_repo_commit(owner, repo, commit_sha, work_dir / "repo")

    for p in (repo_root / "stacks" / "stack_b", repo_root / "stacks" / "jepa_lewm", repo_root / "bin"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    # Download frozen 100M Phase 18B G1 checkpoint & G1 scene assets from private Drive
    ckpt_item = _drive_resolve_path(
        token, [drive_root, "runs", "phase18_b_live100m", "phase18b_standup_rl.safetensors"]
    )
    ckpt_local = work_dir / "assets" / "phase18b_standup_rl.safetensors"
    _drive_download_file(token, ckpt_item["id"], ckpt_local)
    got_ckpt_sha = _sha256_file(ckpt_local)
    if got_ckpt_sha != FROZEN_18B_CKPT_SHA256:
        raise RuntimeError(f"Frozen 18B ckpt SHA mismatch: {got_ckpt_sha} != {FROZEN_18B_CKPT_SHA256}")

    mjb_item = _drive_resolve_path(token, [drive_root, "runs", "stack_b_phase7b", "g1_phase7b_scene.mjb"])
    mjb_local = work_dir / "assets" / "g1_phase7b_scene.mjb"
    _drive_download_file(token, mjb_item["id"], mjb_local)

    s0_folder = _drive_resolve_path(token, [drive_root, "runs", "stack_b", "s0_ckpt_w1"], expect_folder=True)
    s0_dir = work_dir / "assets" / "s0_ckpt_w1"
    _drive_download_folder(token, s0_folder["id"], s0_dir)

    import mujoco  # type: ignore[import-not-found]
    import numpy as np
    import torch

    from phase13b_biomech_metrics import format_rate_wilson_95, verify_safety_fsm_unchanged_13b  # noqa: E402
    from phase16b_eval import (  # noqa: E402
        DR_FRICTIONS_16B,
        DR_MASS_SCALES_16B,
        summarize_posture_breakdown_16b,
        target_posture_for_index_16b,
    )
    from phase17b_eval import _harvest_posture_targeted_suite_b_17b  # noqa: E402
    from phase18b_eval import _evaluate_standup_rollout_blind_cpu_f64_18b  # noqa: E402
    from phase18b_standup_rl import (  # noqa: E402
        STANDUP_DECIMATION_18B,
        BimodalMoEStandupACV18,
        load_standup_checkpoint_v18,
        resolve_joint_action_scales_v18,
        resolve_nominal_stand_pose_v16,
    )
    from phase7b_g1_env import G1Phase7BEnv  # noqa: E402

    fsm_sha = verify_safety_fsm_unchanged_13b()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = G1Phase7BEnv(mjb_path=mjb_local, ckpt_dir=s0_dir, device=str(device), render_rgb=False)
    try:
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

        actor_obs_dim = 3 * n_j + 9
        critic_obs_dim = actor_obs_dim + 6
        ac = BimodalMoEStandupACV18(
            actor_obs_dim=actor_obs_dim, critic_obs_dim=critic_obs_dim, act_dim=n_j, hidden=256
        ).to(device)
        load_standup_checkpoint_v18(ac, ckpt_local, expected_sha256=FROZEN_18B_CKPT_SHA256, device=device)
        ac.eval()

        rows: list[dict[str, Any]] = []
        all_zero_assist = True
        max_xfrc_n = 0.0
        max_xfrc_nm = 0.0
        tot_xfrc_steps = 0

        for idx, ep_seed in enumerate(BLIND_SEEDS_P20_WAVE2B):
            dr_mu = DR_FRICTIONS_16B[idx % len(DR_FRICTIONS_16B)]
            dr_ms = DR_MASS_SCALES_16B[idx % len(DR_MASS_SCALES_16B)]
            _, (sq, sqd), _ = _harvest_posture_targeted_suite_b_17b(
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
            rr = _evaluate_standup_rollout_blind_cpu_f64_18b(
                env,
                mujoco,
                ac,
                q_stand_nom,
                action_scales,
                device,
                sq=sq,
                sqd=sqd,
                floor_gid=floor_gid,
                base_torso_mass=base_torso_mass,
                dr_mu=dr_mu,
                dr_ms=dr_ms,
                standup_decimation=standup_dec,
                standup_step_dt=standup_step_dt,
            )
            all_zero_assist = bool(all_zero_assist and rr["assist_force_blind_verified_zero"])
            max_xfrc_n = max(max_xfrc_n, float(rr["pre_step_xfrc_max_abs_n"]))
            max_xfrc_nm = max(max_xfrc_nm, float(rr["pre_step_xfrc_torque_max_abs_nm"]))
            tot_xfrc_steps += int(rr["xfrc_measured_steps"])
            row = {"seed": ep_seed, **rr}
            rows.append(row)
            print(
                f"[p20_w2b] seed={ep_seed} posture={rr['posture_bucket']} "
                f"max_z={rr['max_pelvis_z_m']:.3f}m rec={rr['recovered']} "
                f"xfrc={rr['pre_step_xfrc_max_abs_n']:.1f}N",
                flush=True,
            )
    finally:
        env.close()

    recovered_count = sum(1 for r in rows if r["recovered"])
    posture_breakdown = summarize_posture_breakdown_16b(rows)
    zero_trust_ok = bool(
        fsm_sha == FROZEN_SAFETY_FSM_SHA256
        and got_ckpt_sha == FROZEN_18B_CKPT_SHA256
        and all_zero_assist
        and max_xfrc_n == 0.0
        and max_xfrc_nm == 0.0
        and tot_xfrc_steps > 0
        and actor_obs_dim == 96
    )

    report = {
        "phase": "phase20_wave2b_g1_standup_blind_9000plus",
        "elapsed_s": round(time.monotonic() - t0, 3),
        "safety_fsm_sha256": fsm_sha,
        "frozen_ckpt_sha256": got_ckpt_sha,
        "actor_obs_dim": actor_obs_dim,
        "blind_seed_range": [min(BLIND_SEEDS_P20_WAVE2B), max(BLIND_SEEDS_P20_WAVE2B)],
        "blind_seed_count": len(BLIND_SEEDS_P20_WAVE2B),
        "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
        "assist_force_blind_verified_zero": all_zero_assist,
        "pre_step_xfrc_max_abs_n": max_xfrc_n,
        "pre_step_xfrc_torque_max_abs_nm": max_xfrc_nm,
        "xfrc_measured_steps": tot_xfrc_steps,
        "recovered_count": recovered_count,
        "total_episodes": len(rows),
        "recovery_wilson95": format_rate_wilson_95(recovered_count, len(rows)),
        "posture_breakdown": posture_breakdown,
        "zero_trust_ok": zero_trust_ok,
    }
    print(f"__SMOKE_REPORT_JSON__:{json.dumps(report, sort_keys=True)}", flush=True)
    return 0 if zero_trust_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

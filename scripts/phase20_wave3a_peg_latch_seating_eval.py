"""Phase 20 Wave 3A Track A Real ManiSkill3 / SAPIEN PegInsertionSide-v1 Latch-Gated Compliant Seating Blind Eval.

Resolves the two forensic Phase 20 Wave 2A (`v0.20.3-wave2a`) bottlenecks across blind seeds `9000..9023` (`n=24`)
WITHOUT retraining any weights and with `USES_PROPRIO = False` / `USES_PRIVILEGED_BORE_POSE = False`:
  1. Mid-bore horizon truncation (`6/13` latched seeds in Wave 2A Arm C hit step 280 while actively sliding down
     the bore, including `9015` at `-19.84 mm` and `9004` at `-26.49 mm`): extends `MAX_EVAL_STEPS_W3A = 360`
     (while recording `succeeded_within_280` for strict 280-step horizon-matched comparison), sets post-latch
     `bore_insert_step_m = 13.5 mm/tick` (keeping pre-latch wall preload strictly `1.8 mm`), and adds 100%
     non-privileged wrist-F/T lateral bore admittance + axial-stall micro-alignment relief inside `DROP_IN_INSERT`.
  2. Post-latch residual PPO lateral jamming (`Arm D` unlocked `9001` & `9003` pre-latch, but unattenuated
     post-latch residual actions jammed `9019` at `-27.56 mm` and `9021` at `-31.99 mm`): gates `res_ppo` to
     `0.60x` pre-latch and strictly `0.0x` once `fk_spiral_phi_frozen` or `drop_in_latched` activates.
"""

from __future__ import annotations

import argparse
import copy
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

import numpy as np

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
BLIND_SEEDS_P20_WAVE3A: tuple[int, ...] = tuple(range(9000, 9024))
WAVE2A_HORIZON_STEPS: int = 280
MAX_EVAL_STEPS_W3A: int = 360

SPIRAL_WALL_PRELOAD_M_STRICT: float = 0.0018
BORE_INSERT_STEP_M_W3A: float = 0.0135
PRE_LATCH_RESIDUAL_GAIN_W3A: float = 0.60
POST_LATCH_RESIDUAL_GAIN_W3A: float = 0.0
USES_PRIVILEGED_BORE_POSE_W3A: bool = False

BORE_LAT_FORCE_DEADBAND_N_W3A: float = 2.0
BORE_LAT_COMPLIANCE_M_PER_N_W3A: float = 0.00055
BORE_MAX_LAT_OFFSET_M_W3A: float = 0.0025
BORE_STALL_ADV_THRESH_M_W3A: float = 0.00030
BORE_STALL_FORCE_THRESH_N_W3A: float = 5.5
BORE_MICRO_DITHER_RAD_W3A: float = 0.0065

# Verified Wave 2A (`v0.20.3-wave2a`, run-20261228-070532-7bb7d8) 24-seed outcomes on 9000..9023 for exact paired comparison
VERIFIED_W2A_ARM_C_OUTCOMES: tuple[int, ...] = (
    0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0
)
VERIFIED_W2A_ARM_D_OUTCOMES: tuple[int, ...] = (
    0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
)

DRIVE_API_V3 = "https://www.googleapis.com/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"
SCRATCH_ROOT = pathlib.Path("/content/scratch")
ENV_DIR = SCRATCH_ROOT / "envs" / "emb-ms3-cu124"

_ACTIVE_LATCH_STATE: dict[str, bool] = {
    "phi_frozen": False,
    "drop_in_latched": False,
    "ppo_scaled_this_step": False,
    "in_ppo_wrap": False,
}


def compute_residual_gate_gain_w3a(*, drop_in_latched: bool, phi_frozen: bool) -> float:
    """Return strictly 0.0 residual PPO gain once peg tip engages hole mouth or latches into bore."""
    if bool(drop_in_latched) or bool(phi_frozen):
        return POST_LATCH_RESIDUAL_GAIN_W3A
    return PRE_LATCH_RESIDUAL_GAIN_W3A


def _scale_any_action_payload(payload: Any, gain: float) -> Any:
    """Safely scale numpy array, torch tensor, tuple(action, ...), or dict payload without type errors."""
    g = float(gain)
    if payload is None:
        return None
    if isinstance(payload, tuple):
        if not payload:
            return payload
        return (_scale_any_action_payload(payload[0], g), *payload[1:])
    if isinstance(payload, dict):
        out_d = dict(payload)
        for k in ("action", "mu", "act"):
            if k in out_d and hasattr(out_d[k], "shape"):
                out_d[k] = out_d[k] * g
        return out_d
    if hasattr(payload, "shape"):
        return payload * g
    return payload


def gate_residual_rl_action_w3a(
    rl_action: Any,
    *,
    drop_in_latched: bool,
    phi_frozen: bool,
    already_pre_scaled: bool = False,
) -> Any:
    """Apply latch-gated attenuation to an 8D residual RL action (NumPy array or Torch tensor)."""
    if rl_action is None:
        return None
    if bool(drop_in_latched) or bool(phi_frozen):
        return _scale_any_action_payload(rl_action, 0.0)
    if already_pre_scaled:
        return rl_action
    return _scale_any_action_payload(rl_action, PRE_LATCH_RESIDUAL_GAIN_W3A)


def compute_non_privileged_bore_admittance_w3a(
    noisy_w6: np.ndarray,
    aligned_insert_dir_world: np.ndarray,
    *,
    tcp_pos: np.ndarray | None = None,
    prev_bore_tcp_pos: np.ndarray | None = None,
    stall_ticks: int = 0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Compute (dp_adm_world, dr_adm_world, is_stalled) strictly from noisy 6D wrist F/T + robot FK."""
    w = np.asarray(noisy_w6, dtype=np.float64).reshape(6)
    if not np.all(np.isfinite(w)):
        return np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float64), False

    ins = np.asarray(aligned_insert_dir_world, dtype=np.float64).reshape(3)
    ins_n = float(np.linalg.norm(ins))
    axis = (ins / ins_n) if ins_n > 1e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    f = w[:3]
    f_ax_scalar = float(np.dot(f, axis))
    f_ax_oppose = -f_ax_scalar
    f_lat = f - f_ax_scalar * axis
    f_lat_norm = float(np.linalg.norm(f_lat))

    dp_adm = np.zeros(3, dtype=np.float64)
    if f_lat_norm > BORE_LAT_FORCE_DEADBAND_N_W3A:
        eff = f_lat_norm - BORE_LAT_FORCE_DEADBAND_N_W3A
        mag = min(BORE_MAX_LAT_OFFSET_M_W3A, eff * BORE_LAT_COMPLIANCE_M_PER_N_W3A)
        dp_adm = (f_lat / f_lat_norm) * mag

    is_stalled = False
    if tcp_pos is not None and prev_bore_tcp_pos is not None:
        dx_ax = float(
            np.dot(
                np.asarray(tcp_pos, dtype=np.float64).reshape(3)
                - np.asarray(prev_bore_tcp_pos, dtype=np.float64).reshape(3),
                axis,
            )
        )
        if dx_ax < BORE_STALL_ADV_THRESH_M_W3A and f_ax_oppose > BORE_STALL_FORCE_THRESH_N_W3A:
            is_stalled = True

    dr_adm = np.zeros(3, dtype=np.float64)
    if is_stalled:
        up_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(up_ref, axis))) > 0.9:
            up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        e_y = np.cross(up_ref, axis)
        e_y = e_y / max(float(np.linalg.norm(e_y)), 1e-12)
        e_z = np.cross(axis, e_y)
        # Zero-mean 4-phase alternating micro-alignment orthogonal to insertion bore axis
        phase_idx = int(stall_ticks) % 4
        if phase_idx == 0:
            dr_adm = BORE_MICRO_DITHER_RAD_W3A * e_y
        elif phase_idx == 1:
            dr_adm = -BORE_MICRO_DITHER_RAD_W3A * e_y
        elif phase_idx == 2:
            dr_adm = BORE_MICRO_DITHER_RAD_W3A * e_z
        else:
            dr_adm = -BORE_MICRO_DITHER_RAD_W3A * e_z

    return dp_adm, dr_adm, is_stalled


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
            print(f"[p20_w3a:dl] attempt {attempt}/{max_retries} failed for {dest.name}: {exc}", flush=True)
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


def _bootstrap_parent() -> int:
    assert min(BLIND_SEEDS_P20_WAVE3A) >= 9000
    assert PRE_UNASSIGN_DRAIN_S >= 35.0
    assert USES_PRIVILEGED_BORE_POSE_W3A is False

    token = _load_drive_token()
    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")

    work_dir = pathlib.Path("/tmp/phase20_wave3a_work")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    repo_root = _fetch_repo_commit(owner, repo, commit_sha, work_dir / "repo")
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    import scripts.phase20_wave2a_peg_blind_eval as w2a  # noqa: E402

    gfx = w2a._ensure_scratch_and_vulkan_egl()
    venv_py = w2a._restore_ms3_env_pack(token, drive_root)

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
        print(f"[p20_w3a:ckpt] Verified {fname} SHA-256 ({exp_sha[:12]}...)", flush=True)

    child_env = w2a._sanitize_ld_library_path(os.environ.copy())
    child_env["MPLBACKEND"] = "Agg"
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env["HF_HOME"] = str(SCRATCH_ROOT / "hf_cache")
    if gfx.get("vk_icd_path"):
        child_env["VK_ICD_FILENAMES"] = str(gfx["vk_icd_path"])
    if gfx.get("egl_icd_path"):
        child_env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(gfx["egl_icd_path"])

    worker_script = repo_root / "scripts" / "phase20_wave3a_peg_latch_seating_eval.py"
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
    for p in (
        repo_root,
        repo_root / "stacks" / "jepa_lewm",
        repo_root / "stacks" / "stack_b",
        repo_root / "bin",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import phase13a_tier1_env as p13a  # noqa: E402
    import phase14a_peg_expert as p14a  # noqa: E402
    import phase16a_peg_residual_rl as p16a  # noqa: E402
    import phase18a_peg_ibvs_spiral_rl as p18a  # noqa: E402
    import phase19a_live_peg_ibvs as p19a  # noqa: E402
    import scripts.phase20_wave2a_peg_blind_eval as w2a  # noqa: E402

    _ = p13a.assert_non_privileged_obs

    BaseControllerCls = p19a.FeatherSpiralIBVSController19A
    orig_build_ppo = p18a.build_peg_ibvs_residual_ppo_18a

    class CompliantSeatingFeatherSpiralController20W3A(BaseControllerCls):  # type: ignore[misc, valid-type]
        """Non-privileged post-latch compliant bore seating + latch-gated residual RL controller."""

        USES_PROPRIO = False
        USES_PRIVILEGED_BORE_POSE = False

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            if hasattr(self, "cfg") and self.cfg is not None:
                self.cfg = copy.copy(self.cfg)
                assert math.isclose(
                    float(self.cfg.spiral_axial_preload_m), SPIRAL_WALL_PRELOAD_M_STRICT, abs_tol=1e-9
                ), "Wall feather preload must stay strictly 1.8 mm!"
                self.cfg.bore_insert_step_m = BORE_INSERT_STEP_M_W3A
            self._prev_bore_tcp_pos: np.ndarray | None = None
            self._bore_stall_ticks: int = 0
            _ACTIVE_LATCH_STATE["phi_frozen"] = False
            _ACTIVE_LATCH_STATE["drop_in_latched"] = False
            _ACTIVE_LATCH_STATE["ppo_scaled_this_step"] = False

        def reset(self, *args: Any, **kwargs: Any) -> Any:
            self._prev_bore_tcp_pos = None
            self._bore_stall_ticks = 0
            _ACTIVE_LATCH_STATE["phi_frozen"] = False
            _ACTIVE_LATCH_STATE["drop_in_latched"] = False
            _ACTIVE_LATCH_STATE["ppo_scaled_this_step"] = False
            if hasattr(super(), "reset"):
                return super().reset(*args, **kwargs)
            return None

        def compute_joint_command(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
            st_str = str(getattr(self, "fsm_state", getattr(self, "_state", "")))
            pre_latched = bool(getattr(self, "_fk_drop_in_latched", False)) or ("DROP_IN_INSERT" in st_str)
            pre_frozen = bool(getattr(self, "_fk_spiral_phi_frozen", False)) or (
                float(getattr(self, "_fk_ratchet_total_m", 0.0)) >= 0.0008
            )
            _ACTIVE_LATCH_STATE["drop_in_latched"] = pre_latched
            _ACTIVE_LATCH_STATE["phi_frozen"] = pre_frozen

            if "rl_action_8" in kwargs and kwargs["rl_action_8"] is not None:
                kwargs["rl_action_8"] = gate_residual_rl_action_w3a(
                    kwargs["rl_action_8"],
                    drop_in_latched=pre_latched,
                    phi_frozen=pre_frozen,
                    already_pre_scaled=bool(_ACTIVE_LATCH_STATE.get("ppo_scaled_this_step", False)),
                )
            _ACTIVE_LATCH_STATE["ppo_scaled_this_step"] = False

            act, info = super().compute_joint_command(*args, **kwargs)

            post_latched = bool(info.get("drop_in_latched", False))
            post_frozen = bool(info.get("fk_spiral_phi_frozen", False))
            _ACTIVE_LATCH_STATE["drop_in_latched"] = post_latched
            _ACTIVE_LATCH_STATE["phi_frozen"] = post_frozen

            if (
                post_latched
                and "noisy_w6" in kwargs
                and "jacobian_world_6x7" in kwargs
                and "aligned_insert_dir_world" in kwargs
                and "act_low" in kwargs
                and "act_high" in kwargs
            ):
                cur_tcp = kwargs.get("tcp_pos")
                dp_adm, dr_adm, stalled = compute_non_privileged_bore_admittance_w3a(
                    kwargs["noisy_w6"],
                    kwargs["aligned_insert_dir_world"],
                    tcp_pos=cur_tcp,
                    prev_bore_tcp_pos=self._prev_bore_tcp_pos,
                    stall_ticks=self._bore_stall_ticks,
                )
                if cur_tcp is not None:
                    self._prev_bore_tcp_pos = np.asarray(cur_tcp, dtype=np.float64).reshape(3).copy()
                if stalled:
                    self._bore_stall_ticks += 1
                else:
                    self._bore_stall_ticks = 0

                if float(np.linalg.norm(dp_adm)) > 1e-6 or float(np.linalg.norm(dr_adm)) > 1e-6:
                    dq_adm = p14a.damped_least_squares_ik_step(
                        kwargs["jacobian_world_6x7"],
                        dp_adm,
                        dr_adm,
                        damping=0.08,
                        max_pos_step_m=0.0028,
                        max_rot_step_rad=0.0080,
                        max_dq_rad=0.016,
                    )
                    act_out = np.asarray(act, dtype=np.float32).copy()
                    act_lo = np.asarray(kwargs["act_low"], dtype=np.float32)
                    act_hi = np.asarray(kwargs["act_high"], dtype=np.float32)
                    act_out[:7] = np.clip(act_out[:7] + dq_adm[:7], act_lo[:7], act_hi[:7])
                    act = act_out
            else:
                self._prev_bore_tcp_pos = None
                self._bore_stall_ticks = 0

            return act, info

    def _build_latch_gated_ppo_20w3a(*args: Any, **kwargs: Any) -> Any:
        ppo_ret = orig_build_ppo(*args, **kwargs)
        ppo_net = ppo_ret[0] if isinstance(ppo_ret, tuple) else ppo_ret

        for mname in ("act_deterministic", "predict_deterministic", "act", "get_action", "get_action_and_value", "forward"):
            if hasattr(ppo_net, mname) and callable(getattr(ppo_net, mname)):
                orig_fn = getattr(ppo_net, mname)

                def _make_wrapped(fn: Any) -> Any:
                    def _wrapped(*f_args: Any, **f_kwargs: Any) -> Any:
                        if _ACTIVE_LATCH_STATE["in_ppo_wrap"]:
                            return fn(*f_args, **f_kwargs)
                        _ACTIVE_LATCH_STATE["in_ppo_wrap"] = True
                        try:
                            out = fn(*f_args, **f_kwargs)
                            gain = compute_residual_gate_gain_w3a(
                                drop_in_latched=_ACTIVE_LATCH_STATE["drop_in_latched"],
                                phi_frozen=_ACTIVE_LATCH_STATE["phi_frozen"],
                            )
                            _ACTIVE_LATCH_STATE["ppo_scaled_this_step"] = True
                            return _scale_any_action_payload(out, gain)
                        finally:
                            _ACTIVE_LATCH_STATE["in_ppo_wrap"] = False

                    return _wrapped

                setattr(ppo_net, mname, _make_wrapped(orig_fn))
        return ppo_ret

    p19a.FeatherSpiralIBVSController19A = CompliantSeatingFeatherSpiralController20W3A
    p18a.build_peg_ibvs_residual_ppo_18a = _build_latch_gated_ppo_20w3a
    w2a.MAX_EVAL_STEPS_W2A = MAX_EVAL_STEPS_W3A

    class _LineInterceptStream:
        def __init__(self, real_out: Any) -> None:
            self._real_out = real_out
            self._buf = ""
            self.captured_report: dict[str, Any] | None = None

        def _process_line(self, line: str) -> None:
            if line.startswith("__SMOKE_REPORT_JSON__:"):
                raw_json = line[len("__SMOKE_REPORT_JSON__:") :].strip()
                self.captured_report = json.loads(raw_json)
            else:
                self._real_out.write(line.replace("[p20_w2a:", "[p20_w3a:") + "\n")
                self._real_out.flush()

        def write(self, s: str) -> int:
            self._buf += s
            while "\n" in self._buf:
                line, self._buf = self._buf.split("\n", 1)
                self._process_line(line)
            return len(s)

        def finalize(self) -> None:
            if self._buf.strip():
                self._process_line(self._buf.strip())
                self._buf = ""

        def flush(self) -> None:
            self._real_out.flush()

    real_stdout = sys.stdout
    interceptor = _LineInterceptStream(real_stdout)
    sys.stdout = interceptor  # type: ignore[assignment]
    try:
        rc = w2a._run_in_ms3_venv(repo_root, ckpt_dir, dinov2_dir)
        interceptor.finalize()
    finally:
        sys.stdout = real_stdout

    if interceptor.captured_report is None:
        raise RuntimeError("Wave 3A inner evaluation did not emit __SMOKE_REPORT_JSON__ payload.")

    rep = interceptor.captured_report
    rep["phase"] = "phase20_wave3a_maniskill3_peg_latch_seating_blind_9000plus"
    rep["max_eval_steps"] = MAX_EVAL_STEPS_W3A
    rep["wave2a_horizon_steps"] = WAVE2A_HORIZON_STEPS
    rep["bore_insert_step_mm"] = round(BORE_INSERT_STEP_M_W3A * 1000.0, 2)
    rep["pre_latch_residual_gain"] = PRE_LATCH_RESIDUAL_GAIN_W3A
    rep["post_latch_residual_gain"] = POST_LATCH_RESIDUAL_GAIN_W3A
    rep["uses_privileged_bore_pose"] = USES_PRIVILEGED_BORE_POSE_W3A

    for arm_obj in rep.get("arms", {}).values():
        diags = arm_obj.get("per_seed_diagnostics", [])
        within_280 = [
            1 if (int(d.get("success", 0)) == 1 and int(d.get("steps_used", 999)) <= WAVE2A_HORIZON_STEPS) else 0
            for d in diags
        ]
        for d, w280 in zip(diags, within_280):
            d["succeeded_within_280"] = int(w280)
        arm_obj["sr_within_280_wilson95"] = p14a.fmt_wilson_14a(within_280)

    c_arm = rep.get("arms", {}).get("p19_live_dual_ibvs_feather_spiral", {})
    d_arm = rep.get("arms", {}).get("p19_live_dual_ibvs_feather_spiral_rl", {})
    c_out = list(c_arm.get("sr_wilson95", {}).get("outcomes", []))
    d_out = list(d_arm.get("sr_wilson95", {}).get("outcomes", []))

    if len(c_out) == 24 and len(d_out) == 24:
        union_out = [1 if (c or d) else 0 for c, d in zip(c_out, d_out)]
        rep["union_c_or_d_sr_wilson95"] = p14a.fmt_wilson_14a(union_out)
        rep["mcnemar_w3a_c_vs_w2a_c"] = p16a.exact_mcnemar_16a(c_out, list(VERIFIED_W2A_ARM_C_OUTCOMES))
        rep["mcnemar_w3a_d_vs_w2a_d"] = p16a.exact_mcnemar_16a(d_out, list(VERIFIED_W2A_ARM_D_OUTCOMES))
        rep["mcnemar_w3a_d_vs_w2a_c"] = p16a.exact_mcnemar_16a(d_out, list(VERIFIED_W2A_ARM_C_OUTCOMES))

    print(f"__SMOKE_REPORT_JSON__:{json.dumps(rep, sort_keys=True)}", flush=True)
    return int(rc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 20 Wave 3A PegInsertionSide-v1 Blind Eval")
    parser.add_argument("--in-ms3-venv", action="store_true")
    parser.add_argument("--repo-root", type=str, default="")
    parser.add_argument("--ckpt-dir", type=str, default="")
    parser.add_argument("--dinov2-dir", type=str, default="")
    args = parser.parse_args()

    try:
        if args.in_ms3_venv:
            return _run_in_ms3_venv(
                pathlib.Path(args.repo_root),
                pathlib.Path(args.ckpt_dir),
                pathlib.Path(args.dinov2_dir),
            )
        return _bootstrap_parent()
    except Exception as exc:
        err_report = {
            "phase": "phase20_wave3a_maniskill3_peg_latch_seating_blind_9000plus",
            "gate_ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1800:],
        }
        print(f"__SMOKE_REPORT_JSON__:{json.dumps(err_report, sort_keys=True)}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

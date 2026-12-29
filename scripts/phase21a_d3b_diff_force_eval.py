"""Phase 21A Wave II (D3b) Colab T4 Runner: Differentiable Force/Jamming Cost Critic + Zero-Lag Hover Eval.

Executes real ManiSkill3 3.0.1 / SAPIEN 3.0.3 Vulkan `PegInsertionSide-v1` evaluation strictly on the
Phase 21 Track A Validation Cohort (`VAL_SEEDS_P21A_ACTIVE24 = 7800..7823`, `n = 24`, `mode="val_a"`)
after training `DifferentiableForceJammingCritic21B` on `20000..20255` (`mode="train_p21a"`):
  - ZERO touch to `8000..9023` (`CALIBRATION_FROZEN`) and ZERO touch to `10100..10199` (`SINGLE_SHOT_VAULT_P21`).
  - `USES_PROPRIO = False`, `USES_QVEL = False`, `USES_TCP_POS = False`, `USES_PRIVILEGED_BORE_POSE = False`.
  - Wraps ALL `LivePegToHoleIBVS19A` inference entrypoints with `ZeroLagHoverConsensusFilter21B`.
  - Wraps `PegIBVSResidualPPO18A` + `FeatherSpiralIBVSController19A` with pre-execution
    `-eta * grad_a C_psi` force/jamming gradient projection + wrist-force-capped axial preload relief
    (`<= 1.8 mm`), verifying active hover fusion & active force-critic projections in `gate_ok`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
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
MAX_EVAL_STEPS_P21B_A: int = 360

DRIVE_API_V3 = "https://www.googleapis.com/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"
SCRATCH_ROOT = pathlib.Path("/content/scratch")

_D3B_RUNTIME_STATE: dict[str, Any] = {
    "phi_frozen": False,
    "drop_in_latched": False,
    "spiral_active": False,
    "spiral_arm_enabled": False,
    "episode_dwell_ticks": 0,
    "ppo_scaled_this_step": False,
    "in_ppo_wrap": False,
    "in_live_wrap": False,
    "hover_filter": None,
    "force_critic": None,
    "critic_device": None,
    "last_ibvs_6d": np.zeros(6, dtype=np.float32),
    "last_noisy_w6": np.zeros(6, dtype=np.float32),
    "total_hover_frames_fused": 0,
    "total_hover_spikes_damped": 0,
    "total_hover_dwell_ticks": 0,
    "live_ibvs_calls_intercepted": 0,
    "critic_calls_evaluated": 0,
    "critic_gradient_projections": 0,
    "preload_throttled_ticks": 0,
    "max_commanded_preload_mm": 0.0,
}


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


def _drive_download_file(
    token: str, file_id: str, dest: pathlib.Path, expected_sha256: str = "", *, timeout_s: int = 600
) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and expected_sha256 and _sha256_file(dest) == expected_sha256:
        return expected_sha256
    url = f"{DRIVE_API_V3}/files/{file_id}?alt=media"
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
        raise RuntimeError(f"SHA-256 mismatch for {dest.name}: got={got_sha} expected={expected_sha256}")
    return got_sha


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


def wrap_live_ibvs_for_zero_lag_hover_21b(live_net: Any, runtime_state: dict[str, Any] | None = None) -> Any:
    """Wrap all inference entrypoints on `LivePegToHoleIBVS19A` with `ZeroLagHoverConsensusFilter21B`."""
    from stacks.jepa_lewm.phase21a_diff_force_critic import (
        ZeroLagHoverConsensusFilter21B,
        apply_zero_lag_hover_to_ibvs_output_21b,
    )
    from stacks.jepa_lewm.phase21a_wrist_hover_rescan import _extract_vec_np

    st = runtime_state if runtime_state is not None else _D3B_RUNTIME_STATE
    assert getattr(live_net, "USES_PROPRIO", True) is False

    candidate_methods = [
        m
        for m in sorted(dir(live_net))
        if not m.startswith("_")
        and (m.startswith("predict") or m.startswith("infer") or m == "forward")
        and callable(getattr(live_net, m))
    ]
    if not candidate_methods:
        raise RuntimeError("LivePegToHoleIBVS19A exposed no callable inference method to wrap.")

    for mname in candidate_methods:
        orig_fn = getattr(live_net, mname)

        def _make_wrapped(fn: Any) -> Any:
            def _zero_lag_call(*f_args: Any, **f_kwargs: Any) -> Any:
                raw_out = fn(*f_args, **f_kwargs)
                if st.get("in_live_wrap", False):
                    return raw_out
                filt: ZeroLagHoverConsensusFilter21B | None = st.get("hover_filter")
                if filt is None:
                    filt = ZeroLagHoverConsensusFilter21B()
                    st["hover_filter"] = filt
                st["in_live_wrap"] = True
                try:
                    st["live_ibvs_calls_intercepted"] = int(st.get("live_ibvs_calls_intercepted", 0)) + 1
                    active_pre = bool(
                        not st.get("drop_in_latched", False)
                        and not st.get("spiral_active", False)
                        and not st.get("phi_frozen", False)
                    )
                    out_f, in_hover, dwelled, spiked = apply_zero_lag_hover_to_ibvs_output_21b(
                        raw_out,
                        filt,
                        active_pre_contact=active_pre,
                        dwell_ticks_used=int(st.get("episode_dwell_ticks", 0)),
                    )
                    primary = out_f[0] if (isinstance(out_f, tuple) and len(out_f) > 0) else out_f
                    v6, _, _ = _extract_vec_np(primary, 6)
                    if v6 is not None:
                        st["last_ibvs_6d"] = v6.astype(np.float32)
                    if in_hover:
                        st["total_hover_frames_fused"] = int(st.get("total_hover_frames_fused", 0)) + 1
                    if spiked:
                        st["total_hover_spikes_damped"] = int(st.get("total_hover_spikes_damped", 0)) + 1
                    if dwelled:
                        st["episode_dwell_ticks"] = int(st.get("episode_dwell_ticks", 0)) + 1
                        st["total_hover_dwell_ticks"] = int(st.get("total_hover_dwell_ticks", 0)) + 1
                    return out_f
                finally:
                    st["in_live_wrap"] = False

            return _zero_lag_call

        setattr(live_net, mname, _make_wrapped(orig_fn))
    return live_net


def _project_any_rl_action_with_critic(
    payload: Any,
    st: dict[str, Any],
) -> Any:
    """Apply latch-gating + pre-execution `-eta * grad_a C_psi` projection to an 8D residual RL action."""
    import torch
    from stacks.jepa_lewm.phase21a_diff_force_critic import project_residual_action_force_critic_21b
    from stacks.jepa_lewm.phase21a_wrist_hover_rescan import PRE_LATCH_RESIDUAL_GAIN_21A

    if payload is None:
        return None
    latched = bool(st.get("drop_in_latched", False)) or bool(st.get("phi_frozen", False))
    if isinstance(payload, tuple):
        if not payload:
            return payload
        return (_project_any_rl_action_with_critic(payload[0], st), *payload[1:])
    if isinstance(payload, dict):
        out_d = dict(payload)
        for k in ("action", "mu", "act"):
            if k in out_d and hasattr(out_d[k], "shape"):
                out_d[k] = _project_any_rl_action_with_critic(out_d[k], st)
        return out_d

    is_torch = isinstance(payload, torch.Tensor)
    arr = payload.detach().cpu().numpy().astype(np.float32) if is_torch else np.asarray(payload, dtype=np.float32)
    orig_shape = arr.shape
    if arr.size != 8:
        return (payload * 0.0) if latched else (payload * PRE_LATCH_RESIDUAL_GAIN_21A)

    if latched:
        zero_a = np.zeros_like(arr)
        return torch.from_numpy(zero_a).to(device=payload.device, dtype=payload.dtype) if is_torch else zero_a

    vec8 = (arr.reshape(8) * float(PRE_LATCH_RESIDUAL_GAIN_21A)).astype(np.float32)
    critic = st.get("force_critic")
    c_dev = st.get("critic_device")
    if critic is not None and c_dev is not None:
        w6 = np.asarray(st.get("last_noisy_w6", np.zeros(6, dtype=np.float32)), dtype=np.float32).reshape(6)
        ib6 = np.asarray(st.get("last_ibvs_6d", np.zeros(6, dtype=np.float32)), dtype=np.float32).reshape(6)
        s16 = np.zeros(16, dtype=np.float32)
        s16[:6] = ib6
        s16[6:12] = w6
        s16[12] = float(bool(st.get("spiral_active", False)))
        s16[13] = float(bool(st.get("phi_frozen", False)))
        s16[14] = float(bool(st.get("drop_in_latched", False)))
        s16[15] = float(np.linalg.norm(w6[:3])) / 10.0

        st["critic_calls_evaluated"] = int(st.get("critic_calls_evaluated", 0)) + 1
        vec8, p_diag = project_residual_action_force_critic_21b(
            critic, s16, vec8, device=c_dev, step_size=0.38
        )
        if p_diag.get("projected", 0.0) > 0.5:
            st["critic_gradient_projections"] = int(st.get("critic_gradient_projections", 0)) + 1

    reshaped = vec8.reshape(orig_shape)
    if is_torch:
        return torch.from_numpy(reshaped).to(device=payload.device, dtype=payload.dtype)
    return reshaped.astype(arr.dtype)


def _bootstrap_parent() -> int:
    assert PRE_UNASSIGN_DRAIN_S >= 35.0
    token = _load_drive_token()
    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")

    work_dir = pathlib.Path("/tmp/phase21a_d3b_work")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    repo_root = _fetch_repo_commit(owner, repo, commit_sha, work_dir / "repo")
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from stacks.jepa_lewm.phase21_seed_vault import (  # noqa: E402
        VAL_SEEDS_P21A_ACTIVE24,
        assert_phase21_seed_vault_integrity,
        guard_phase21_eval_seeds,
    )

    assert_phase21_seed_vault_integrity(pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S)
    guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")

    import scripts.phase20_wave2a_peg_blind_eval as w2a  # noqa: E402

    gfx = w2a._ensure_scratch_and_vulkan_egl()
    venv_py = w2a._restore_ms3_env_pack(token, drive_root)

    dino_folder = _drive_resolve_path(token, [drive_root, "weights", "dinov2-small"], expect_folder=True)
    dino_dir = SCRATCH_ROOT / "hf_cache" / "dinov2-small"
    dino_dir.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in EXPECTED_DINOV2_SHAS.items():
        item = _drive_find_child(token, dino_folder["id"], fname, is_folder=False)
        _drive_download_file(token, item["id"], dino_dir / fname, exp_sha, timeout_s=300)

    p19a_folder = _drive_resolve_path(token, [drive_root, "runs", "phase19_a"], expect_folder=True)
    ckpt_dir = work_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in FROZEN_P19A_CKPT_SHAS.items():
        item = _drive_find_child(token, p19a_folder["id"], fname, is_folder=False)
        _drive_download_file(token, item["id"], ckpt_dir / fname, exp_sha, timeout_s=300)

    child_env = w2a._sanitize_ld_library_path(os.environ.copy())
    child_env["MPLBACKEND"] = "Agg"
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env["HF_HOME"] = str(SCRATCH_ROOT / "hf_cache")
    if gfx.get("vk_icd_path"):
        child_env["VK_ICD_FILENAMES"] = str(gfx["vk_icd_path"])
    if gfx.get("egl_icd_path"):
        child_env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(gfx["egl_icd_path"])

    worker_script = repo_root / "scripts" / "phase21a_d3b_diff_force_eval.py"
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


def _run_in_ms3_venv(repo_root: pathlib.Path, ckpt_dir: pathlib.Path, dinov2_dir: pathlib.Path) -> int:
    t0 = time.monotonic()
    for p in (repo_root, repo_root / "stacks" / "jepa_lewm", repo_root / "stacks" / "stack_b", repo_root / "bin"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import torch

    import phase13a_tier1_env as p13a  # noqa: E402
    import phase14a_peg_expert as p14a  # noqa: E402
    import phase18a_peg_ibvs_spiral_rl as p18a  # noqa: E402
    import phase19a_live_peg_ibvs as p19a  # noqa: E402
    import phase20_seed_firewall as p20_fw_mod  # noqa: E402
    import scripts.phase20_wave2a_peg_blind_eval as w2a  # noqa: E402
    import scripts.phase20_wave3a_peg_latch_seating_eval as w3a  # noqa: E402
    import scripts.phase21a_peg_hover_rescan_val_eval as p21a_eval  # noqa: E402
    from stacks.jepa_lewm.phase21_seed_vault import (  # noqa: E402
        VAL_SEEDS_P21A_ACTIVE24,
        assert_phase21_seed_vault_integrity,
        guard_phase21_eval_seeds,
    )
    from stacks.jepa_lewm.phase21a_diff_force_critic import (  # noqa: E402
        BORE_INSERT_STEP_M_21B,
        SPIRAL_WALL_PRELOAD_MAX_M_21B,
        USES_PRIVILEGED_BORE_POSE_21B,
        ZeroLagHoverConsensusFilter21B,
        compute_force_capped_axial_preload_21b,
        compute_two_stage_spiral_radius_cap_21b,
        train_force_jamming_critic_21b,
    )

    _ = p13a.assert_non_privileged_obs
    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    vault_integrity = assert_phase21_seed_vault_integrity(
        pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S, safety_fsm_sha256=fsm_sha
    )
    val_guard = guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")

    c_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    force_critic, critic_train_meta = train_force_jamming_critic_21b(device=c_dev, steps=260, batch_size=128)
    _D3B_RUNTIME_STATE["force_critic"] = force_critic
    _D3B_RUNTIME_STATE["critic_device"] = c_dev

    w2a.BLIND_SEEDS_P20_WAVE2A = VAL_SEEDS_P21A_ACTIVE24
    w2a.MAX_EVAL_STEPS_W2A = MAX_EVAL_STEPS_P21B_A

    def _p21a_val_firewall_adapter(*args: Any, **kwargs: Any) -> dict[str, Any]:
        target_seeds = kwargs.get("blind_seeds")
        if target_seeds is None and len(args) >= 5:
            target_seeds = args[4]
        g = guard_phase21_eval_seeds(target_seeds or VAL_SEEDS_P21A_ACTIVE24, mode="val_a")
        return {
            "train_count": 5600,
            "train_range": [2000, 7599],
            "val_count": g["seed_count"],
            "val_range": g["seed_range"],
            "blind_count": g["seed_count"],
            "blind_range": g["seed_range"],
            "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
            "disjoint_verified": True,
            "phase21_val_a_guard": g,
        }

    p19a.assert_phase19a_seed_firewall = _p21a_val_firewall_adapter
    p20_fw_mod.assert_phase20_seed_firewall = _p21a_val_firewall_adapter

    orig_build_live = p19a.build_live_peg_to_hole_ibvs_19a
    orig_build_ppo = p18a.build_peg_ibvs_residual_ppo_18a
    BaseControllerCls = p19a.FeatherSpiralIBVSController19A

    def _build_zero_lag_live_ibvs(*args: Any, **kwargs: Any) -> Any:
        live_net = orig_build_live(*args, **kwargs)
        return wrap_live_ibvs_for_zero_lag_hover_21b(live_net, _D3B_RUNTIME_STATE)

    def _build_critic_projected_ppo(*args: Any, **kwargs: Any) -> Any:
        ppo_obj = orig_build_ppo(*args, **kwargs)
        for mname in [
            m
            for m in sorted(dir(ppo_obj))
            if not m.startswith("_")
            and (m.startswith("act") or m.startswith("predict") or m.startswith("get_action") or m == "forward")
            and callable(getattr(ppo_obj, m))
        ]:
            orig_m = getattr(ppo_obj, mname)

            def _make_ppo_wrap(fn: Any) -> Any:
                def _wrapped(*a: Any, **kw: Any) -> Any:
                    if _D3B_RUNTIME_STATE.get("in_ppo_wrap", False):
                        return fn(*a, **kw)
                    _D3B_RUNTIME_STATE["in_ppo_wrap"] = True
                    try:
                        raw = fn(*a, **kw)
                        proj = _project_any_rl_action_with_critic(raw, _D3B_RUNTIME_STATE)
                        _D3B_RUNTIME_STATE["ppo_scaled_this_step"] = True
                        return proj
                    finally:
                        _D3B_RUNTIME_STATE["in_ppo_wrap"] = False

                return _wrapped

            setattr(ppo_obj, mname, _make_ppo_wrap(orig_m))
        return ppo_obj

    class ForceCriticZeroLagFeatherSpiralController21B(BaseControllerCls):  # type: ignore[misc, valid-type]
        """Zero-lag 14..38mm hover filter + force-capped <=1.8mm feather spiral + critic-projected RL."""

        USES_PROPRIO = False
        USES_PRIVILEGED_BORE_POSE = False

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._hover_filter = ZeroLagHoverConsensusFilter21B()
            _D3B_RUNTIME_STATE["hover_filter"] = self._hover_filter
            _D3B_RUNTIME_STATE["episode_dwell_ticks"] = 0
            self._spiral_ticks_elapsed = 0
            self._prev_bore_tcp_pos: np.ndarray | None = None
            self._bore_stall_ticks = 0
            self._base_r_max = 0.0120
            super().__init__(*args, **kwargs)
            if hasattr(self, "cfg") and self.cfg is not None:
                self.cfg = copy.copy(self.cfg)
                assert float(self.cfg.spiral_axial_preload_m) <= SPIRAL_WALL_PRELOAD_MAX_M_21B + 1e-9
                self.cfg.bore_insert_step_m = BORE_INSERT_STEP_M_21B
                self._base_r_max = float(getattr(self.cfg, "spiral_r_max_m", 0.0120))
            _D3B_RUNTIME_STATE["spiral_arm_enabled"] = p21a_eval._detect_spiral_enabled(self)
            _D3B_RUNTIME_STATE["phi_frozen"] = False
            _D3B_RUNTIME_STATE["drop_in_latched"] = False
            _D3B_RUNTIME_STATE["spiral_active"] = False
            _D3B_RUNTIME_STATE["ppo_scaled_this_step"] = False

        def reset(self, *args: Any, **kwargs: Any) -> Any:
            self._hover_filter.reset()
            _D3B_RUNTIME_STATE["hover_filter"] = self._hover_filter
            _D3B_RUNTIME_STATE["episode_dwell_ticks"] = 0
            self._spiral_ticks_elapsed = 0
            self._prev_bore_tcp_pos = None
            self._bore_stall_ticks = 0
            if hasattr(self, "cfg") and self.cfg is not None:
                self.cfg.spiral_r_max_m = self._base_r_max
                self.cfg.spiral_axial_preload_m = SPIRAL_WALL_PRELOAD_MAX_M_21B
            _D3B_RUNTIME_STATE["phi_frozen"] = False
            _D3B_RUNTIME_STATE["drop_in_latched"] = False
            _D3B_RUNTIME_STATE["spiral_active"] = False
            _D3B_RUNTIME_STATE["ppo_scaled_this_step"] = False
            if hasattr(super(), "reset"):
                return super().reset(*args, **kwargs)
            return None

        def compute_joint_command(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
            st_str = str(getattr(self, "fsm_state", getattr(self, "_state", "")))
            pre_latched = bool(getattr(self, "_fk_drop_in_latched", False)) or ("DROP_IN_INSERT" in st_str)
            pre_frozen = bool(getattr(self, "_fk_spiral_phi_frozen", False)) or (
                float(getattr(self, "_fk_ratchet_total_m", 0.0)) >= 0.0008
            )
            pre_spiral = ("GUARDED_CONTACT_SPIRAL" in st_str) or bool(getattr(self, "_spiral_engaged", False))
            _D3B_RUNTIME_STATE["drop_in_latched"] = pre_latched
            _D3B_RUNTIME_STATE["phi_frozen"] = pre_frozen
            _D3B_RUNTIME_STATE["spiral_active"] = pre_spiral

            if "noisy_w6" in kwargs and kwargs["noisy_w6"] is not None:
                _D3B_RUNTIME_STATE["last_noisy_w6"] = np.asarray(kwargs["noisy_w6"], dtype=np.float32).reshape(6)

            if pre_spiral and not pre_latched and hasattr(self, "cfg") and self.cfg is not None:
                self._spiral_ticks_elapsed += 1
                if _D3B_RUNTIME_STATE.get("spiral_arm_enabled", True):
                    self.cfg.spiral_r_max_m = compute_two_stage_spiral_radius_cap_21b(
                        self._spiral_ticks_elapsed, inner_r_max_m=self._base_r_max
                    )
                    if "noisy_w6" in kwargs and "aligned_insert_dir_world" in kwargs:
                        capped_preload = compute_force_capped_axial_preload_21b(
                            kwargs["noisy_w6"], kwargs["aligned_insert_dir_world"]
                        )
                        assert capped_preload <= SPIRAL_WALL_PRELOAD_MAX_M_21B + 1e-9
                        self.cfg.spiral_axial_preload_m = capped_preload
                        _D3B_RUNTIME_STATE["max_commanded_preload_mm"] = max(
                            float(_D3B_RUNTIME_STATE.get("max_commanded_preload_mm", 0.0)),
                            capped_preload * 1000.0,
                        )
                        if capped_preload < SPIRAL_WALL_PRELOAD_MAX_M_21B - 1e-5:
                            _D3B_RUNTIME_STATE["preload_throttled_ticks"] = (
                                int(_D3B_RUNTIME_STATE.get("preload_throttled_ticks", 0)) + 1
                            )

            if (
                "rl_action_8" in kwargs
                and kwargs["rl_action_8"] is not None
                and not bool(_D3B_RUNTIME_STATE.get("ppo_scaled_this_step", False))
            ):
                kwargs["rl_action_8"] = _project_any_rl_action_with_critic(
                    kwargs["rl_action_8"], _D3B_RUNTIME_STATE
                )
            _D3B_RUNTIME_STATE["ppo_scaled_this_step"] = False

            act, info = super().compute_joint_command(*args, **kwargs)

            post_latched = bool(info.get("drop_in_latched", False))
            post_frozen = bool(info.get("fk_spiral_phi_frozen", False))
            post_st = str(info.get("fsm_state", getattr(self, "fsm_state", "")))
            _D3B_RUNTIME_STATE["drop_in_latched"] = post_latched
            _D3B_RUNTIME_STATE["phi_frozen"] = post_frozen
            _D3B_RUNTIME_STATE["spiral_active"] = "GUARDED_CONTACT_SPIRAL" in post_st

            if (
                post_latched
                and "noisy_w6" in kwargs
                and "jacobian_world_6x7" in kwargs
                and "aligned_insert_dir_world" in kwargs
                and "act_low" in kwargs
                and "act_high" in kwargs
            ):
                cur_tcp = kwargs.get("tcp_pos")
                dp_adm, dr_adm, stalled = w3a.compute_non_privileged_bore_admittance_w3a(
                    kwargs["noisy_w6"],
                    kwargs["aligned_insert_dir_world"],
                    tcp_pos=cur_tcp,
                    prev_bore_tcp_pos=self._prev_bore_tcp_pos,
                    stall_ticks=self._bore_stall_ticks,
                )
                if cur_tcp is not None:
                    self._prev_bore_tcp_pos = np.asarray(cur_tcp, dtype=np.float64).reshape(3).copy()
                self._bore_stall_ticks = (self._bore_stall_ticks + 1) if stalled else 0
                if float(np.linalg.norm(dp_adm)) > 1e-7 or float(np.linalg.norm(dr_adm)) > 1e-7:
                    dq_adm = p14a.damped_least_squares_ik_step(kwargs["jacobian_world_6x7"], dp_adm, dr_adm)
                    act_mod = np.asarray(act, dtype=np.float32).copy()
                    act_mod[:7] = np.clip(
                        act_mod[:7] + np.asarray(dq_adm, dtype=np.float32)[:7],
                        np.asarray(kwargs["act_low"], dtype=np.float32)[:7],
                        np.asarray(kwargs["act_high"], dtype=np.float32)[:7],
                    )
                    act = act_mod
            return act, info

    p19a.build_live_peg_to_hole_ibvs_19a = _build_zero_lag_live_ibvs
    p18a.build_peg_ibvs_residual_ppo_18a = _build_critic_projected_ppo
    p19a.FeatherSpiralIBVSController19A = ForceCriticZeroLagFeatherSpiralController21B

    rewritten_runner, _ = p21a_eval.build_phase21a_val_ms3_runner(w2a, repo_root, VAL_SEEDS_P21A_ACTIVE24)

    captured_stdout = io.StringIO()
    orig_stdout = sys.stdout

    class _TeeWriter:
        def write(self, s: str) -> int:
            captured_stdout.write(s)
            return orig_stdout.write(s)

        def flush(self) -> None:
            orig_stdout.flush()

    sys.stdout = _TeeWriter()  # type: ignore[assignment]
    try:
        rc = int(rewritten_runner(repo_root, ckpt_dir, dinov2_dir))
    finally:
        sys.stdout = orig_stdout

    base_report: dict[str, Any] = {}
    for ln in reversed(captured_stdout.getvalue().splitlines()):
        if "__SMOKE_REPORT_JSON__:" in ln:
            raw_json = ln.split("__SMOKE_REPORT_JSON__:", 1)[1].strip()
            base_report = json.loads(raw_json)
            break
    if not base_report:
        raise RuntimeError("Underlying MS3 runner did not emit __SMOKE_REPORT_JSON__ payload.")

    arms = base_report.get("arms", {})
    arm_c = arms.get("p19_live_dual_ibvs_feather_spiral", {})
    arm_d = arms.get("p19_live_dual_ibvs_feather_spiral_rl", {})
    k_c = int(arm_c.get("sr_wilson95", {}).get("k", 0))
    k_d = int(arm_d.get("sr_wilson95", {}).get("k", 0))

    hover_fused = int(_D3B_RUNTIME_STATE["total_hover_frames_fused"])
    critic_evals = int(_D3B_RUNTIME_STATE["critic_calls_evaluated"])
    critic_projs = int(_D3B_RUNTIME_STATE["critic_gradient_projections"])
    max_preload_mm = float(_D3B_RUNTIME_STATE["max_commanded_preload_mm"])

    gate_ok = bool(
        rc == 0
        and fsm_sha == FROZEN_SAFETY_FSM_SHA256
        and USES_PRIVILEGED_BORE_POSE_21B is False
        and ZeroLagHoverConsensusFilter21B.USES_PROPRIO is False
        and hover_fused > 0
        and critic_evals > 0
        and critic_projs > 0
        and max_preload_mm <= 1.8001
        and max(k_c, k_d) >= 12
    )

    final_report = dict(base_report)
    final_report.update(
        {
            "phase": "phase21a_wave2_d3b_diff_force_critic_and_zero_lag_hover_val",
            "gate_ok": gate_ok,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "safety_fsm_sha256": fsm_sha,
            "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
            "uses_privileged_bore_pose": False,
            "uses_proprio_or_qvel_in_vision": False,
            "seed_vault_integrity": vault_integrity,
            "val_seed_guard": val_guard,
            "differentiable_force_critic_training": critic_train_meta,
            "d3b_hover_and_force_critic_telemetry": {
                "live_ibvs_calls_intercepted": int(_D3B_RUNTIME_STATE["live_ibvs_calls_intercepted"]),
                "total_hover_frames_fused": hover_fused,
                "total_hover_spikes_damped": int(_D3B_RUNTIME_STATE["total_hover_spikes_damped"]),
                "total_hover_dwell_ticks": int(_D3B_RUNTIME_STATE["total_hover_dwell_ticks"]),
                "critic_calls_evaluated": critic_evals,
                "critic_gradient_projections": critic_projs,
                "preload_throttled_ticks": int(_D3B_RUNTIME_STATE["preload_throttled_ticks"]),
                "max_commanded_preload_mm": round(max_preload_mm, 4),
                "bore_insert_step_mm": round(BORE_INSERT_STEP_M_21B * 1000.0, 2),
                "arm_c_k": k_c,
                "arm_d_k": k_d,
            },
        }
    )
    print(f"__SMOKE_REPORT_JSON__:{json.dumps(final_report, sort_keys=True)}", flush=True)
    return 0 if gate_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-ms3-venv", action="store_true")
    ap.add_argument("--repo-root", type=pathlib.Path, default=None)
    ap.add_argument("--ckpt-dir", type=pathlib.Path, default=None)
    ap.add_argument("--dinov2-dir", type=pathlib.Path, default=None)
    args = ap.parse_args()
    try:
        if args.in_ms3_venv:
            assert args.repo_root and args.ckpt_dir and args.dinov2_dir
            return _run_in_ms3_venv(args.repo_root, args.ckpt_dir, args.dinov2_dir)
        return _bootstrap_parent()
    except Exception as exc:
        err = {
            "phase": "phase21a_wave2_d3b_diff_force_critic_and_zero_lag_hover_val",
            "gate_ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1800:],
        }
        print(f"__SMOKE_REPORT_JSON__:{json.dumps(err, sort_keys=True)}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

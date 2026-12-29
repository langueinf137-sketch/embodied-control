"""Phase 21A Wave II (D3b-v5) Colab T4 Runner: Differentiable Force/Jamming Cost Critic + Zero-Lag Hover Eval.

Executes real ManiSkill3 3.0.1 / SAPIEN 3.0.3 Vulkan `PegInsertionSide-v1` evaluation strictly on the
Phase 21 Track A Validation Cohort (`VAL_SEEDS_P21A_ACTIVE24 = 7800..7823`, `n = 24`, `mode="val_a"`)
after training `DifferentiableForceJammingCritic21B` on `20000..20255` (`mode="train_p21a"`):
  - ZERO touch to `8000..9023` (`CALIBRATION_FROZEN`) and ZERO touch to `10100..10199` (`SINGLE_SHOT_VAULT_P21`).
  - `USES_PROPRIO = False`, `USES_QVEL = False`, `USES_TCP_POS = False`, `USES_PRIVILEGED_BORE_POSE = False`.
  - Wraps ALL `LivePegToHoleIBVS19A` inference entrypoints with `ZeroLagHoverConsensusFilter21B`
    (strictly pre-spiral/pre-latch inside `14..38 mm` to eliminate trailing ramp lag while damping spikes).
  - Wraps `PegIBVSResidualPPO18A` + `FeatherSpiralIBVSController19A` with pre-execution
    `-eta * grad_a C_psi` force/jamming gradient projection + wrist-force-capped axial preload relief
    (`<= 1.8 mm`), verifying active hover fusion & active force-critic projections in `gate_ok`.
"""

from __future__ import annotations

import argparse
import ast
import copy
import importlib.util
import inspect
import tempfile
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
WAVE2A_HORIZON_STEPS: int = 280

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
    "harvest_sapien_transitions": False,
    "prev_harvest_s16": None,
    "prev_harvest_a8": None,
    "sapien_harvest_rows": [],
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



class _GeneralizedCohortSeedASTRewriter(ast.NodeTransformer):
    """Rewrite legacy Phase-20 9000..9024 seed literals inside w2a._run_in_ms3_venv to an arbitrary disjoint cohort."""

    def __init__(self, cohort_seeds: tuple[int, ...]) -> None:
        lo = int(min(cohort_seeds))
        hi = int(max(cohort_seeds))
        self._seed_map = {9000: lo, 9023: hi, 9024: hi + 1}
        self._base = lo

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            if node.value in self._seed_map:
                return ast.copy_location(ast.Constant(value=self._seed_map[node.value]), node)
            if 9000 <= node.value <= 9999:
                return ast.copy_location(ast.Constant(value=self._base + (node.value - 9000)), node)
        return node


def build_generalized_ms3_cohort_runner(
    w2a_mod: Any,
    repo_root: pathlib.Path,
    cohort_seeds: tuple[int, ...],
    *,
    max_eval_steps: int = MAX_EVAL_STEPS_P21B_A,
) -> Any:
    """Build a cohort-parameterized ManiSkill3/SAPIEN runner supporting `7800..7823`, `7824..7847`, or `20000+`."""
    w2a_path = repo_root / "scripts" / "phase20_wave2a_peg_blind_eval.py"
    tree = ast.parse(w2a_path.read_text(encoding="utf-8"), filename=str(w2a_path))
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_in_ms3_venv"]
    if not fn_nodes:
        raise RuntimeError(f"_run_in_ms3_venv not found in {w2a_path}")
    rewritten_fn = _GeneralizedCohortSeedASTRewriter(cohort_seeds).visit(copy.deepcopy(fn_nodes[0]))
    assert isinstance(rewritten_fn, ast.FunctionDef)
    ast.fix_missing_locations(rewritten_fn)

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="p21a_d3b_v3_ms3_"))
    gen_py = tmp_dir / "_p21a_d3b_v3_runner.py"
    gen_py.write_text("from __future__ import annotations\n\n" + ast.unparse(rewritten_fn) + "\n", encoding="utf-8")

    spec = importlib.util.spec_from_file_location("_p21a_d3b_v3_runner", gen_py)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to create importlib spec")
    mod = importlib.util.module_from_spec(spec)
    for k, v in w2a_mod.__dict__.items():
        if not k.startswith("__"):
            setattr(mod, k, v)
    setattr(mod, "BLIND_SEEDS_P20_WAVE2A", tuple(int(s) for s in cohort_seeds))
    setattr(mod, "MAX_EVAL_STEPS_W2A", int(max_eval_steps))
    spec.loader.exec_module(mod)
    return getattr(mod, "_run_in_ms3_venv")


def _is_wrappable_instance_method(owner: Any, attr_name: str) -> bool:
    """Return True strictly for bound/function methods, excluding registered nn.Module submodules/params/buffers."""
    if attr_name.startswith("_"):
        return False
    for reg_name in ("_modules", "_parameters", "_buffers"):
        reg = getattr(owner, reg_name, None)
        if isinstance(reg, dict) and attr_name in reg:
            return False
    try:
        attr = getattr(owner, attr_name)
    except Exception:
        return False
    if not callable(attr) or isinstance(attr, type):
        return False
    for cls in getattr(type(attr), "__mro__", ()):
        if cls.__name__ in ("Module", "Parameter", "Tensor") and cls.__module__.startswith("torch"):
            return False
    return bool(inspect.ismethod(attr) or inspect.isfunction(attr))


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
        if _is_wrappable_instance_method(live_net, m)
        and (m.startswith("predict") or m.startswith("infer") or m == "forward")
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

    if not isinstance(payload, (torch.Tensor, np.ndarray)):
        return payload
    is_torch = isinstance(payload, torch.Tensor)
    arr = payload.detach().cpu().numpy().astype(np.float32) if is_torch else np.asarray(payload, dtype=np.float32)
    orig_shape = arr.shape
    if arr.size != 8:
        if len(orig_shape) >= 1 and orig_shape[-1] == 8:
            st["ppo_scaled_this_step"] = True
            return (payload * 0.0) if latched else (payload * PRE_LATCH_RESIDUAL_GAIN_21A)
        return payload

    st["ppo_scaled_this_step"] = True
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


def wrap_residual_ppo_for_force_critic_21b(ppo_ret: Any, runtime_state: dict[str, Any] | None = None) -> Any:
    """Wrap action-inference methods on `PegIBVSResidualPPO18A` while excluding child `nn.Module`s (`actor_net`)."""
    st = runtime_state if runtime_state is not None else _D3B_RUNTIME_STATE
    is_tup = isinstance(ppo_ret, tuple)
    ppo_obj = ppo_ret[0] if is_tup else ppo_ret

    candidate_methods = [
        m
        for m in sorted(dir(ppo_obj))
        if _is_wrappable_instance_method(ppo_obj, m)
        and not m.endswith("_dim")
        and (
            m == "forward"
            or m.startswith("act")
            or m.startswith("predict")
            or m.startswith("get_action")
            or m.startswith("select_action")
            or m.startswith("infer")
            or m.startswith("sample_action")
            or m.startswith("compute_action")
            or m.startswith("eval_act")
        )
    ]
    if not candidate_methods:
        raise RuntimeError("PegIBVSResidualPPO18A exposed no wrappable inference method.")

    for mname in candidate_methods:
        orig_m = getattr(ppo_obj, mname)

        def _make_ppo_wrap(fn: Any) -> Any:
            def _wrapped(*a: Any, **kw: Any) -> Any:
                if st.get("in_ppo_wrap", False):
                    return fn(*a, **kw)
                st["in_ppo_wrap"] = True
                try:
                    raw = fn(*a, **kw)
                    return _project_any_rl_action_with_critic(raw, st)
                finally:
                    st["in_ppo_wrap"] = False

            return _wrapped

        setattr(ppo_obj, mname, _make_ppo_wrap(orig_m))
    return (ppo_obj, *ppo_ret[1:]) if is_tup else ppo_obj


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

    for p_extra in (repo_root / "stacks" / "jepa_lewm", repo_root / "stacks" / "stack_b"):
        if str(p_extra) not in sys.path:
            sys.path.insert(0, str(p_extra))

    from stacks.jepa_lewm.phase21_seed_vault import (  # noqa: E402
        VAL_SEEDS_P21A_ACTIVE24,
        assert_phase21_seed_vault_integrity,
        guard_phase21_eval_seeds,
    )
    from stacks.jepa_lewm.phase21a_diff_force_critic import (  # noqa: E402
        TRAIN_SEEDS_P21A_CRITIC256,
        VAL_SEEDS_P21A_HOLDOUT24,
        harvest_real_physics_force_critic_dataset_21b,
    )

    assert_phase21_seed_vault_integrity(pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S)
    guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")
    guard_phase21_eval_seeds(VAL_SEEDS_P21A_HOLDOUT24, mode="val_a")
    guard_phase21_eval_seeds(TRAIN_SEEDS_P21A_CRITIC256, mode="train_p21a")

    try:
        import mujoco  # type: ignore[import-not-found]
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mujoco==3.11.0"], check=True)
        import mujoco  # type: ignore[import-not-found]

    real_mj_arrays, real_mj_meta = harvest_real_physics_force_critic_dataset_21b(
        mujoco, seeds=TRAIN_SEEDS_P21A_CRITIC256, steps_per_seed=18
    )
    real_npz_path = work_dir / "real_mujoco_train_p21a_transitions.npz"
    np.savez(
        real_npz_path,
        state_16d=real_mj_arrays["state_16d"],
        action_8d=real_mj_arrays["action_8d"],
        target_force_n=real_mj_arrays["target_force_n"],
        target_jam=real_mj_arrays["target_jam"],
        meta_json=np.array(json.dumps(real_mj_meta)),
    )
    print(f"[p21a_d3b_v3:harvest] Harvested {real_mj_meta['real_mujoco_transitions']} real MuJoCo mj_step transitions on 20000..20255", flush=True)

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
            "--real-npz",
            str(real_npz_path),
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


def _run_in_ms3_venv(repo_root: pathlib.Path, ckpt_dir: pathlib.Path, dinov2_dir: pathlib.Path, real_npz_path: pathlib.Path) -> int:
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
    from stacks.jepa_lewm.phase21_seed_vault import classify_phase21_seed  # noqa: E402
    from stacks.jepa_lewm.phase21a_diff_force_critic import (  # noqa: E402
        BORE_INSERT_STEP_M_21B,
        SPIRAL_WALL_PRELOAD_MAX_M_21B,
        USES_PRIVILEGED_BORE_POSE_21B,
        VAL_SEEDS_P21A_HOLDOUT24,
        ZeroLagHoverConsensusFilter21B,
        audit_d3b_holdout_and_tail_force_21b,
        compute_force_capped_axial_preload_21b,
        compute_two_stage_spiral_radius_cap_21b,
        train_force_jamming_critic_from_transitions_21b,
    )

    _ = p13a.assert_non_privileged_obs
    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    vault_integrity = assert_phase21_seed_vault_integrity(
        pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S, safety_fsm_sha256=fsm_sha
    )
    val_guard = guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")
    holdout_guard = guard_phase21_eval_seeds(VAL_SEEDS_P21A_HOLDOUT24, mode="val_a")
    sapien_train_seeds = tuple(range(20000, 20006))  # 6 train_p21a seeds (20000..20005) with full 360-step horizon
    sapien_train_guard = guard_phase21_eval_seeds(sapien_train_seeds, mode="train_p21a")

    c_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _D3B_RUNTIME_STATE["critic_device"] = c_dev

    w2a.BLIND_SEEDS_P20_WAVE2A = VAL_SEEDS_P21A_ACTIVE24
    w2a.MAX_EVAL_STEPS_W2A = MAX_EVAL_STEPS_P21B_A

    def _p21a_val_firewall_adapter(*args: Any, **kwargs: Any) -> dict[str, Any]:
        target_seeds = list(kwargs.get("blind_seeds") or (args[4] if len(args) >= 5 else VAL_SEEDS_P21A_ACTIVE24))
        part = classify_phase21_seed(int(target_seeds[0]))
        g_mode = "train_p21a" if part == "train_p21a_rescan_cost" else "val_a"
        g = guard_phase21_eval_seeds(target_seeds, mode=g_mode)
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
        return wrap_residual_ppo_for_force_critic_21b(orig_build_ppo(*args, **kwargs), _D3B_RUNTIME_STATE)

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
            _D3B_RUNTIME_STATE["prev_harvest_s16"] = None
            _D3B_RUNTIME_STATE["prev_harvest_a8"] = None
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
                cur_w6 = np.asarray(kwargs["noisy_w6"], dtype=np.float32).reshape(6)
                if bool(_D3B_RUNTIME_STATE.get("harvest_sapien_transitions", False)):
                    prev_s16 = _D3B_RUNTIME_STATE.get("prev_harvest_s16")
                    prev_a8 = _D3B_RUNTIME_STATE.get("prev_harvest_a8")
                    if prev_s16 is not None and prev_a8 is not None:
                        fn_now = float(np.linalg.norm(cur_w6[:3]))
                        _D3B_RUNTIME_STATE["sapien_harvest_rows"].append((prev_s16, prev_a8, fn_now, float(fn_now > 5.8)))
                    ib_now = np.asarray(_D3B_RUNTIME_STATE.get("last_ibvs_6d", np.zeros(6, dtype=np.float32)), dtype=np.float32).reshape(6)
                    s16_now = np.zeros(16, dtype=np.float32)
                    s16_now[:6] = ib_now
                    s16_now[6:12] = cur_w6
                    s16_now[12:15] = np.array([float(pre_spiral), float(pre_frozen), float(pre_latched)], dtype=np.float32)
                    s16_now[15] = float(np.linalg.norm(cur_w6[:3])) / 10.0
                    raw_rl = kwargs.get("rl_action_8")
                    a8_now = (
                        raw_rl.detach().cpu().numpy().reshape(8).astype(np.float32)
                        if hasattr(raw_rl, "detach")
                        else (np.asarray(raw_rl, dtype=np.float32).reshape(8) if raw_rl is not None else np.zeros(8, dtype=np.float32))
                    )
                    _D3B_RUNTIME_STATE["prev_harvest_s16"] = s16_now
                    _D3B_RUNTIME_STATE["prev_harvest_a8"] = np.clip(a8_now, -1.0, 1.0)
                _D3B_RUNTIME_STATE["last_noisy_w6"] = cur_w6

            # Expand two-stage spiral radius cap + wrist-force-capped axial preload relief (<= 1.8 mm!)
            if pre_spiral and not pre_latched and hasattr(self, "cfg") and self.cfg is not None:
                self._spiral_ticks_elapsed += 1
                if _D3B_RUNTIME_STATE.get("spiral_arm_enabled", True):
                    self.cfg.spiral_r_max_m = compute_two_stage_spiral_radius_cap_21b(
                        self._spiral_ticks_elapsed, inner_r_max_m=self._base_r_max
                    )
                    if _D3B_RUNTIME_STATE.get("force_critic") is not None and "noisy_w6" in kwargs and "aligned_insert_dir_world" in kwargs:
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

            # Post-latch non-privileged 6D wrist-F/T lateral & angular bore seating compliance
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
                    dq_adm = p14a.damped_least_squares_ik_step(
                        kwargs["jacobian_world_6x7"], dp_adm, dr_adm, damping=0.055, max_Joint_step=0.045
                    ) if "max_Joint_step" in p14a.damped_least_squares_ik_step.__code__.co_varnames else p14a.damped_least_squares_ik_step(
                        kwargs["jacobian_world_6x7"], dp_adm, dr_adm
                    )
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

    def _invoke_ms3_cohort(seeds_tuple: tuple[int, ...], *, max_steps: int) -> tuple[int, dict[str, Any]]:
        runner_fn = build_generalized_ms3_cohort_runner(w2a, repo_root, seeds_tuple, max_eval_steps=max_steps)
        cap = io.StringIO()
        orig_out = sys.stdout

        class _Tee:
            def write(self, s: str) -> int:
                cap.write(s)
                return orig_out.write(s)

            def flush(self) -> None:
                orig_out.flush()

        sys.stdout = _Tee()  # type: ignore[assignment]
        try:
            r_code = int(runner_fn(repo_root, ckpt_dir, dinov2_dir))
        finally:
            sys.stdout = orig_out
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        rep: dict[str, Any] = {}
        for ln in reversed(cap.getvalue().splitlines()):
            if "__SMOKE_REPORT_JSON__:" in ln:
                rep = json.loads(ln.split("__SMOKE_REPORT_JSON__:", 1)[1].strip())
                break
        if not rep:
            raise RuntimeError("Underlying MS3 runner did not emit __SMOKE_REPORT_JSON__ payload.")
        return r_code, rep

    # Step 1: Harvest genuine SAPIEN 3.0.3 Vulkan contact transitions on train_p21a (20000..20005)
    _D3B_RUNTIME_STATE["harvest_sapien_transitions"] = True
    _D3B_RUNTIME_STATE["force_critic"] = None
    _invoke_ms3_cohort(sapien_train_seeds, max_steps=MAX_EVAL_STEPS_P21B_A)
    _D3B_RUNTIME_STATE["harvest_sapien_transitions"] = False
    sapien_rows = list(_D3B_RUNTIME_STATE["sapien_harvest_rows"])
    if not sapien_rows:
        raise RuntimeError("Failed to harvest live SAPIEN 3.0.3 contact transitions on train_p21a.")

    mj_npz = np.load(real_npz_path, allow_pickle=False)
    mj_meta = json.loads(str(mj_npz["meta_json"]))
    sap_s16 = np.stack([r[0] for r in sapien_rows], axis=0).astype(np.float32)
    sap_a8 = np.stack([r[1] for r in sapien_rows], axis=0).astype(np.float32)
    sap_f = np.asarray([r[2] for r in sapien_rows], dtype=np.float32)
    sap_j = np.asarray([r[3] for r in sapien_rows], dtype=np.float32)

    merged_real_transitions = {
        "state_16d": np.concatenate([mj_npz["state_16d"], sap_s16], axis=0),
        "action_8d": np.concatenate([mj_npz["action_8d"], sap_a8], axis=0),
        "target_force_n": np.concatenate([mj_npz["target_force_n"], sap_f], axis=0),
        "target_jam": np.concatenate([mj_npz["target_jam"], sap_j], axis=0),
    }
    force_critic, critic_train_meta = train_force_jamming_critic_from_transitions_21b(
        merged_real_transitions, device=c_dev, steps=280, batch_size=128
    )
    critic_train_meta["real_mujoco_20000_20255_meta"] = mj_meta
    critic_train_meta["real_sapien_train_p21a_guard"] = sapien_train_guard
    critic_train_meta["real_sapien_transitions"] = int(len(sapien_rows))

    # Reset telemetry counters before frozen-hyperparameter evaluation on active24 & untouched holdout24
    for cnt_key in (
        "total_hover_frames_fused",
        "total_hover_spikes_damped",
        "total_hover_dwell_ticks",
        "live_ibvs_calls_intercepted",
        "critic_calls_evaluated",
        "critic_gradient_projections",
        "preload_throttled_ticks",
    ):
        _D3B_RUNTIME_STATE[cnt_key] = 0
    _D3B_RUNTIME_STATE["max_commanded_preload_mm"] = 0.0
    _D3B_RUNTIME_STATE["force_critic"] = force_critic

    # Step 2: Frozen-hyperparameter SAPIEN evaluation on active24 (7800..7823) + untouched holdout24 (7824..7847)
    rc_act, base_report = _invoke_ms3_cohort(VAL_SEEDS_P21A_ACTIVE24, max_steps=MAX_EVAL_STEPS_P21B_A)
    rc_hld, holdout_report = _invoke_ms3_cohort(VAL_SEEDS_P21A_HOLDOUT24, max_steps=MAX_EVAL_STEPS_P21B_A)

    arms = base_report.get("arms", {})
    arm_c = arms.get("p19_live_dual_ibvs_feather_spiral", {})
    arm_d = arms.get("p19_live_dual_ibvs_feather_spiral_rl", {})
    h_arms = holdout_report.get("arms", {})
    h_arm_c = h_arms.get("p19_live_dual_ibvs_feather_spiral", {})
    h_arm_d = h_arms.get("p19_live_dual_ibvs_feather_spiral_rl", {})
    k_c = int(arm_c.get("sr_wilson95", {}).get("k", 0))
    k_d = int(arm_d.get("sr_wilson95", {}).get("k", 0))

    holdout_tail_audit = audit_d3b_holdout_and_tail_force_21b(arm_c, arm_d, h_arm_c, h_arm_d)

    hover_fused = int(_D3B_RUNTIME_STATE["total_hover_frames_fused"])
    critic_evals = int(_D3B_RUNTIME_STATE["critic_calls_evaluated"])
    critic_projs = int(_D3B_RUNTIME_STATE["critic_gradient_projections"])
    max_preload_mm = float(_D3B_RUNTIME_STATE["max_commanded_preload_mm"])

    gate_ok = bool(
        rc_act == 0
        and rc_hld == 0
        and fsm_sha == FROZEN_SAFETY_FSM_SHA256
        and USES_PRIVILEGED_BORE_POSE_21B is False
        and ZeroLagHoverConsensusFilter21B.USES_PROPRIO is False
        and critic_train_meta["synthetic_transitions"] == 0
        and critic_train_meta["real_sapien_transitions"] > 0
        and hover_fused > 0
        and critic_evals > 0
        and critic_projs > 0
        and max_preload_mm <= 1.8001
        and max(k_c, k_d) >= 12
        and holdout_tail_audit["holdout_no_cliff_pass"]
        and holdout_tail_audit["tail_force_non_inferior_pass"]
    )

    final_report = dict(base_report)
    final_report.update(
        {
            "phase": "phase21a_wave2_d3b_v5_real_physics_force_critic_and_holdout_val",
            "gate_ok": gate_ok,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "safety_fsm_sha256": fsm_sha,
            "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
            "uses_privileged_bore_pose": False,
            "uses_proprio_or_qvel_in_vision": False,
            "seed_vault_integrity": vault_integrity,
            "val_seed_guard": val_guard,
            "val_holdout24_seed_guard": holdout_guard,
            "differentiable_force_critic_training": critic_train_meta,
            "holdout24_7824_7847_and_tail_force_audit": holdout_tail_audit,
            "holdout24_arms_summary": {
                "arm_c_sr_wilson95": h_arm_c.get("sr_wilson95"),
                "arm_d_sr_wilson95": h_arm_d.get("sr_wilson95"),
            },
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
    ap.add_argument("--real-npz", type=pathlib.Path, default=None)
    args = ap.parse_args()
    try:
        if args.in_ms3_venv:
            assert args.repo_root and args.ckpt_dir and args.dinov2_dir and args.real_npz
            return _run_in_ms3_venv(args.repo_root, args.ckpt_dir, args.dinov2_dir, args.real_npz)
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

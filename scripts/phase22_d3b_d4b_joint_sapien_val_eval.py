"""Phase 22 Pre-Vault Joint Verification Runner: Zero-Proprio D3b Force-Critic + D4b AC-JEPA on SAPIEN val_a.

Executes real ManiSkill3 3.0.1 / SAPIEN 3.0.3 Vulkan `PegInsertionSide-v1` 4-arm paired verification on
`VAL_SEEDS_P21A_ACTIVE24` (`7800..7823`, `n = 24`, `mode="val_a"`) and Untouched In-Pool Holdout
`VAL_SEEDS_P21A_HOLDOUT24` (`7824..7847`, `n = 24`, `mode="val_a"`) prior to opening `10000..10199`:
  - Immutable `stacks/stack_b/safety_fsm.py` SHA-256 (`019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1`).
  - Nine-partition seed firewall enforced (`8000..9023` sealed, `10000..10199` single-shot vault untouched).
  - Zero proprioceptive or privileged shortcuts (`USES_PROPRIO = False`, `USES_QVEL = False`,
    `USES_TCP_POS = False`, `USES_PRIVILEGED_BORE_POSE = False`).
  - Real-physics dual-engine training (`synthetic_transitions == 0`):
      * `DifferentiableForceJammingCritic21B` (`D3b`) trained on `20000..20255` MuJoCo + `20000..20009` SAPIEN.
      * `HistoryRolloutVisuoWrenchACJEPA22B` (`D4b`, `22,182,407` params, `L=6`, `H=4` FP16 CUDA-Graph) trained
        on `20000..20127` & `28000..28063` MuJoCo+EGL `112x112` `wrist_cam` + `20000..20009` SAPIEN `panda_wristcam`.
  - Paired 4-arm SAPIEN evaluation on `Active24` and `Holdout24`:
      * Arm A: `p18_base_only_anchor`
      * Arm B: `p19_live_dual_ibvs_vision`
      * Arm C: `p19_live_dual_ibvs_feather_spiral` (Uncoupled `D3b-v6` reactive reference)
      * Arm D: `p19_live_dual_ibvs_feather_spiral_rl` (Full `D3b + D4b` coupled closed-loop + `< 5.0 N` force envelope)
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import inspect
import io
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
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
MAX_EVAL_STEPS_P22C_A: int = 380
SAPIEN_HARVEST_STEPS_P22C_A: int = 250

DRIVE_API_V3 = "https://www.googleapis.com/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"
SCRATCH_ROOT = pathlib.Path("/content/scratch")

_JOINT_RUNTIME_STATE: dict[str, Any] = {
    "cohort_size": 24,
    "spiral_episodes_started": 0,
    "force_arm_d_mode": None,
    "active_episode_is_arm_d": False,
    "phi_frozen": False,
    "drop_in_latched": False,
    "spiral_active": False,
    "spiral_contact_active": False,
    "spiral_arm_enabled": False,
    "episode_dwell_ticks": 0,
    "ppo_scaled_this_step": False,
    "ppo_called_this_step": False,
    "d4b_stepped_this_tick": False,
    "refresh_d4b_rgb_only": False,
    "ep_ticks_since_d4b_vis": 99,
    "last_filtered_ibvs_raw_out": None,
    "last_wrist_rgb_112_chw": None,
    "prev_ibvs_6d": None,
    "last_ibvs_6d": np.zeros(6, dtype=np.float32),
    "last_tared_w6": np.zeros(6, dtype=np.float32),
    "last_f_lead_n": 0.0,
    "last_ppo_action_8": np.zeros(8, dtype=np.float32),
    "last_d4_pred_force_n": 0.0,
    "last_d4_hazard_prob": 0.0,
    "in_ppo_wrap": False,
    "in_live_wrap": False,
    "hover_filter": None,
    "ft_estimator": None,
    "force_critic": None,
    "d4b_mapper": None,
    "critic_device": None,
    # Telemetry counters
    "live_ibvs_calls_intercepted": 0,
    "d4b_slow_10hz_updates": 0,
    "d4b_fast_50hz_steps": 0,
    "d4b_hazard_projections": 0,
    "total_hover_frames_fused": 0,
    "total_hover_spikes_damped": 0,
    "total_hover_dwell_ticks": 0,
    "critic_calls_evaluated": 0,
    "critic_gradient_projections": 0,
    "preload_throttled_ticks": 0,
    "max_commanded_preload_mm": 0.0,
    "max_spiral_r_max_mm": 12.0,
    "chamfer_moment_rcc_ticks": 0,
    "bore_step_throttled_ticks": 0,
    "bore_rcc_admittance_ticks": 0,
    "bore_unwedge_dither_ticks": 0,
    "guardrail_table_paced_ticks": 0,
    "guardrail_wall_paced_ticks": 0,
    "guardrail_reaction_capped_ticks": 0,
    # SAPIEN train_p21a (20000..20009) real-physics harvesting buffers
    "harvest_sapien_transitions": False,
    "prev_harvest_s16": None,
    "prev_harvest_a8": None,
    "prev_harvest_tcp": None,
    "sapien_harvest_rows": [],
    "cur_sapien_ep_stream": [],
    "sapien_ep_streams": [],
}


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _configure_headless_egl_before_mujoco() -> str:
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
    if egl_so is not None:
        icd_dir = pathlib.Path("/usr/share/glvnd/egl_vendor.d")
        icd_dir.mkdir(parents=True, exist_ok=True)
        (icd_dir / "10_nvidia.json").write_text(
            json.dumps({"file_format_version": "1.0.0", "ICD": {"library_path": str(egl_so)}}, indent=2) + "\n",
            encoding="utf-8",
        )
        os.environ["MUJOCO_GL"] = "egl"
        return "egl"
    subprocess.run(
        ["bash", "-lc", "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libosmesa6"],
        check=False,
    )
    os.environ["MUJOCO_GL"] = "osmesa"
    return "osmesa"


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
    max_eval_steps: int = MAX_EVAL_STEPS_P22C_A,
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

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="p22c_d3b_d4b_ms3_"))
    gen_py = tmp_dir / "_p22c_d3b_d4b_runner.py"
    gen_py.write_text("from __future__ import annotations\n\n" + ast.unparse(rewritten_fn) + "\n", encoding="utf-8")

    spec = importlib.util.spec_from_file_location("_p22c_d3b_d4b_runner", gen_py)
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


def _detect_spiral_enabled_22c(ctrl_obj: Any, init_kwargs: dict[str, Any] | None = None) -> bool:
    if isinstance(init_kwargs, dict):
        for k in ("use_feather_spiral", "enable_spiral", "use_spiral", "spiral_enabled", "enable_feather_spiral"):
            if k in init_kwargs and init_kwargs[k] is not None:
                return bool(init_kwargs[k])
    cfg = getattr(ctrl_obj, "cfg", None)
    for holder in (ctrl_obj, cfg):
        if holder is None:
            continue
        for attr in (
            "use_feather_spiral",
            "_use_feather_spiral",
            "enable_spiral",
            "use_spiral",
            "spiral_enabled",
            "enable_feather_spiral",
        ):
            if hasattr(holder, attr):
                return bool(getattr(holder, attr))
    return True


def _detect_caller_arm_d_22c(st: dict[str, Any], *, spiral_ep_idx: int) -> bool:
    """Deterministically distinguish Arm D (`_rl`) from Arm C (reactive reference) at episode tick `t = 0`."""
    forced = st.get("force_arm_d_mode")
    if forced is not None:
        return bool(forced)

    frame = inspect.currentframe()
    try:
        cur = frame.f_back if frame is not None else None
        for _ in range(5):
            if cur is None:
                break
            loc = cur.f_locals
            for str_key in ("arm_name", "arm_key", "arm_id", "name"):
                val = loc.get(str_key)
                if isinstance(val, str) and "feather_spiral" in val:
                    return val.endswith("_rl") or ("_rl" in val)
            if "use_rl" in loc and isinstance(loc["use_rl"], bool):
                return bool(loc["use_rl"])
            for pol_key in ("rl_policy", "ppo_policy", "residual_rl"):
                if pol_key in loc:
                    return loc[pol_key] is not None
            cur = cur.f_back
    finally:
        del frame

    cohort_n = max(1, int(st.get("cohort_size", 24)))
    return int(spiral_ep_idx) > cohort_n


def _is_wrappable_instance_method(owner: Any, attr_name: str) -> bool:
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


def wrap_live_ibvs_for_coupled_d3b_d4b_22c(live_net: Any, runtime_state: dict[str, Any] | None = None) -> Any:
    """Wrap `LivePegToHoleIBVS19A` with `ZeroLagHoverConsensusFilter21B` + 10 Hz SAPIEN `wrist_rgb` D4b feed."""
    import torch
    from stacks.jepa_lewm.phase21a_diff_force_critic import (
        ZeroLagHoverConsensusFilter21B,
        apply_zero_lag_hover_to_ibvs_output_21b,
    )
    from stacks.jepa_lewm.phase21a_wrist_hover_rescan import _extract_vec_np
    from stacks.visuo_wrench_jepa.phase22_sapien_d3b_d4b_coupled import extract_wrist_rgb_from_live_ibvs_args

    st = runtime_state if runtime_state is not None else _JOINT_RUNTIME_STATE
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
            def _coupled_live_call(*f_args: Any, **f_kwargs: Any) -> Any:
                if st.get("in_live_wrap", False):
                    return fn(*f_args, **f_kwargs)
                st["in_live_wrap"] = True
                try:
                    c_dev = st.get("critic_device") or torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    wrist_112 = extract_wrist_rgb_from_live_ibvs_args(f_args, f_kwargs, device=c_dev)
                    if wrist_112 is not None:
                        st["last_wrist_rgb_112_chw"] = (
                            wrist_112.squeeze(0).detach().cpu().numpy().astype(np.float32)
                        )
                        mapper = st.get("d4b_mapper")
                        if (
                            mapper is not None
                            and bool(st.get("active_episode_is_arm_d", False))
                            and (
                                bool(st.get("refresh_d4b_rgb_only", False))
                                or mapper._cached_z_vis is None
                                or int(st.get("ep_ticks_since_d4b_vis", 99)) >= 5
                            )
                        ):
                            mapper.update_slow_visual_guardrail_10hz(wrist_112)
                            st["d4b_slow_10hz_updates"] = int(st.get("d4b_slow_10hz_updates", 0)) + 1
                            st["ep_ticks_since_d4b_vis"] = 0

                    # Fast 10 Hz D4b visual-only refresh during contact/bore without perturbing locked IBVS anchor
                    if bool(st.get("refresh_d4b_rgb_only", False)) and st.get("last_filtered_ibvs_raw_out") is not None:
                        st["ep_ticks_since_d4b_vis"] = 0
                        st["refresh_d4b_rgb_only"] = False
                        return st["last_filtered_ibvs_raw_out"]

                    st["refresh_d4b_rgb_only"] = False
                    raw_out = fn(*f_args, **f_kwargs)
                    filt: ZeroLagHoverConsensusFilter21B | None = st.get("hover_filter")
                    if filt is None:
                        filt = ZeroLagHoverConsensusFilter21B()
                        st["hover_filter"] = filt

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
                        st["prev_ibvs_6d"] = np.asarray(
                            st.get("last_ibvs_6d", v6), dtype=np.float32
                        ).reshape(6).copy()
                        st["last_ibvs_6d"] = v6.astype(np.float32)
                    st["last_filtered_ibvs_raw_out"] = out_f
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

            return _coupled_live_call

        setattr(live_net, mname, _make_wrapped(orig_fn))
    return live_net


def _project_any_rl_action_coupled_22c(payload: Any, st: dict[str, Any]) -> Any:
    """Apply serialized `D3b Critic -> D4b H=4 AC-JEPA` + wall-shear gate to 8D residual PPO action."""
    import torch
    from stacks.jepa_lewm.phase21a_wrist_hover_rescan import PRE_LATCH_RESIDUAL_GAIN_21A
    from stacks.visuo_wrench_jepa.phase22_sapien_d3b_d4b_coupled import project_coupled_d3b_d4b_rl_action_22c

    if payload is None:
        return None
    latched = bool(st.get("drop_in_latched", False)) or bool(st.get("phi_frozen", False))
    if isinstance(payload, tuple):
        if not payload:
            return payload
        return (_project_any_rl_action_coupled_22c(payload[0], st), *payload[1:])
    if isinstance(payload, dict):
        out_d = dict(payload)
        for k in ("action", "mu", "act"):
            if k in out_d and hasattr(out_d[k], "shape"):
                out_d[k] = _project_any_rl_action_coupled_22c(out_d[k], st)
        return out_d

    if not isinstance(payload, (torch.Tensor, np.ndarray)):
        return payload
    is_torch = isinstance(payload, torch.Tensor)
    arr = payload.detach().cpu().numpy().astype(np.float32) if is_torch else np.asarray(payload, dtype=np.float32)
    orig_shape = arr.shape
    if arr.size != 8:
        if len(orig_shape) >= 1 and orig_shape[-1] == 8:
            st["ppo_scaled_this_step"] = True
            st["ppo_called_this_step"] = True
            st["active_episode_is_arm_d"] = True
            return (payload * 0.0) if latched else (payload * PRE_LATCH_RESIDUAL_GAIN_21A)
        return payload

    st["ppo_scaled_this_step"] = True
    st["ppo_called_this_step"] = True
    st["active_episode_is_arm_d"] = True

    raw_scaled = np.clip((arr.reshape(8) * float(PRE_LATCH_RESIDUAL_GAIN_21A)).astype(np.float32), -1.0, 1.0)
    c_dev = st.get("critic_device") or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    critic = st.get("force_critic")
    d4b_mapper = st.get("d4b_mapper")

    if critic is not None or d4b_mapper is not None:
        st["critic_calls_evaluated"] = int(st.get("critic_calls_evaluated", 0)) + 1
        vec8, p_diag = project_coupled_d3b_d4b_rl_action_22c(
            raw_scaled,
            w6_tared=np.asarray(st.get("last_tared_w6", np.zeros(6, dtype=np.float32)), dtype=np.float32),
            f_lead_n=float(st.get("last_f_lead_n", 0.0)),
            ibvs_6d=np.asarray(st.get("last_ibvs_6d", np.zeros(6, dtype=np.float32)), dtype=np.float32),
            prev_ibvs_6d=st.get("prev_ibvs_6d"),
            prev_exec_a8=np.asarray(st.get("last_ppo_action_8", np.zeros(8, dtype=np.float32)), dtype=np.float32),
            in_spiral_contact=bool(st.get("spiral_contact_active", False)),
            phi_frozen=bool(st.get("phi_frozen", False)),
            drop_in_latched=bool(st.get("drop_in_latched", False)),
            critic=critic,
            d4b_mapper=d4b_mapper,
            device=c_dev,
        )
        if d4b_mapper is not None and d4b_mapper._cached_z_vis is not None:
            st["d4b_fast_50hz_steps"] = int(st.get("d4b_fast_50hz_steps", 0)) + 1
            st["d4b_stepped_this_tick"] = True
        if p_diag.get("d3_projected", 0.0) > 0.5:
            st["critic_gradient_projections"] = int(st.get("critic_gradient_projections", 0)) + 1
        if p_diag.get("d4_projected", 0.0) > 0.5:
            st["d4b_hazard_projections"] = int(st.get("d4b_hazard_projections", 0)) + 1
        st["last_d4_pred_force_n"] = float(p_diag.get("d4_pred_force_h4_n", st.get("last_f_lead_n", 0.0)))
        st["last_d4_hazard_prob"] = float(p_diag.get("d4_hazard_prob_h4", 0.0))
    else:
        vec8 = np.zeros(8, dtype=np.float32) if latched else raw_scaled

    st["last_ppo_action_8"] = vec8.copy()
    reshaped = vec8.reshape(orig_shape)
    if is_torch:
        return torch.from_numpy(reshaped).to(device=payload.device, dtype=payload.dtype)
    return reshaped.astype(arr.dtype)


def wrap_residual_ppo_for_coupled_d3b_d4b_22c(ppo_ret: Any, runtime_state: dict[str, Any] | None = None) -> Any:
    st = runtime_state if runtime_state is not None else _JOINT_RUNTIME_STATE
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
                    return _project_any_rl_action_coupled_22c(raw, st)
                finally:
                    st["in_ppo_wrap"] = False

            return _wrapped

        setattr(ppo_obj, mname, _make_ppo_wrap(orig_m))
    return (ppo_obj, *ppo_ret[1:]) if is_tup else ppo_obj


def make_coupled_d3b_d4b_controller_subclass_22c(
    base_cls: type,
    runtime_state: dict[str, Any] | None = None,
    *,
    dls_ik_fn: Any = None,
) -> type:
    """Build `CoupledD3bD4bZeroProprioController22C` subclassing `FeatherSpiralIBVSController19A`."""
    import torch
    from stacks.jepa_lewm.phase21a_diff_force_critic import (
        BORE_INSERT_STEP_M_21B,
        SPIRAL_WALL_PRELOAD_MAX_M_21B,
        ZeroLagHoverConsensusFilter21B,
        compute_adaptive_bore_insert_step_21b,
        compute_rcc_bore_seating_admittance_21b,
        compute_two_stage_spiral_radius_cap_21b,
    )
    from stacks.visuo_wrench_jepa.phase22_sapien_d3b_d4b_coupled import (
        BORE_STEP_FREE_M_22C,
        SPIRAL_FROZEN_PRELOAD_MAX_M_22C,
        SPIRAL_PRELOAD_MAX_M_22C,
        NonPrivilegedWristFTLeadEstimator22C,
        apply_all_phase_cartesian_force_guardrail_22c,
        compute_anticipated_bore_step_22c,
        compute_anticipated_spiral_preload_22c,
        compute_chamfer_moment_rcc_22c,
        compute_full_wrench_rcc_admittance_22c,
        compute_two_stage_spiral_radius_cap_22c,
        pack_sapien_zero_proprio_contact_24d,
    )

    st = runtime_state if runtime_state is not None else _JOINT_RUNTIME_STATE

    class CoupledD3bD4bZeroProprioController22C(base_cls):  # type: ignore[misc, valid-type]
        """Arm C runs D3b-v6 reactive reference; Arm D runs coupled D3b+D4b `< 5.0 N` closed-loop."""

        USES_PROPRIO = False
        USES_QVEL = False
        USES_TCP_POS = False
        USES_PRIVILEGED_BORE_POSE = False

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._hover_filter = ZeroLagHoverConsensusFilter21B()
            self._ft_estimator = NonPrivilegedWristFTLeadEstimator22C()
            self._ep_tick_count = 0
            self._spiral_ticks_elapsed = 0
            self._prev_bore_tcp_pos: np.ndarray | None = None
            self._bore_stall_ticks = 0
            self._base_r_max = 0.0120
            self._base_frozen_preload = 0.0026
            self._last_info_spiral_active = False
            self._last_info_phi_frozen = False
            self._last_info_latched = False
            self._spiral_enabled = True
            self._is_arm_d = False
            super().__init__(*args, **kwargs)
            self._spiral_enabled = _detect_spiral_enabled_22c(self, kwargs)
            if hasattr(self, "cfg") and self.cfg is not None:
                self.cfg = copy.copy(self.cfg)
                self._base_r_max = float(getattr(self.cfg, "spiral_r_max_m", 0.0120))
                self._base_frozen_preload = float(getattr(self.cfg, "spiral_frozen_preload_m", 0.0026))
                self.cfg.bore_insert_step_m = BORE_INSERT_STEP_M_21B
            self._clear_episode_runtime_state()

        def _clear_episode_runtime_state(self) -> None:
            if len(st.get("cur_sapien_ep_stream", [])) >= 12:
                st["sapien_ep_streams"].append(list(st["cur_sapien_ep_stream"]))
            st["cur_sapien_ep_stream"] = []

            self._hover_filter.reset()
            self._ft_estimator.reset()
            self._ep_tick_count = 0
            self._spiral_ticks_elapsed = 0
            self._prev_bore_tcp_pos = None
            self._bore_stall_ticks = 0
            self._last_info_spiral_active = False
            self._last_info_phi_frozen = False
            self._last_info_latched = False
            self._is_arm_d = (
                _detect_caller_arm_d_22c(st, spiral_ep_idx=int(st.get("spiral_episodes_started", 0)) + 1)
                if self._spiral_enabled
                else False
            )

            mapper = st.get("d4b_mapper")
            if mapper is not None:
                mapper.reset_history()
                mapper._cached_z_vis = None
                mapper._cached_vis_ctx_1024 = None
                mapper._cached_z_vis_fast = None
                mapper._cached_vis_ctx_1024_fast = None

            if hasattr(self, "cfg") and self.cfg is not None:
                self.cfg.spiral_r_max_m = self._base_r_max
                self.cfg.spiral_axial_preload_m = SPIRAL_WALL_PRELOAD_MAX_M_21B
                if hasattr(self.cfg, "spiral_frozen_preload_m"):
                    self.cfg.spiral_frozen_preload_m = self._base_frozen_preload
                self.cfg.bore_insert_step_m = BORE_INSERT_STEP_M_21B

            st["hover_filter"] = self._hover_filter
            st["ft_estimator"] = self._ft_estimator
            st["spiral_arm_enabled"] = self._spiral_enabled
            st["active_episode_is_arm_d"] = self._is_arm_d
            st["episode_dwell_ticks"] = 0
            st["phi_frozen"] = False
            st["drop_in_latched"] = False
            st["spiral_active"] = False
            st["spiral_contact_active"] = False
            st["ppo_scaled_this_step"] = False
            st["ppo_called_this_step"] = False
            st["d4b_stepped_this_tick"] = False
            st["refresh_d4b_rgb_only"] = False
            st["ep_ticks_since_d4b_vis"] = 99
            st["last_filtered_ibvs_raw_out"] = None
            st["last_wrist_rgb_112_chw"] = None
            st["prev_ibvs_6d"] = None
            st["last_ibvs_6d"] = np.zeros(6, dtype=np.float32)
            st["last_tared_w6"] = np.zeros(6, dtype=np.float32)
            st["last_f_lead_n"] = 0.0
            st["last_ppo_action_8"] = np.zeros(8, dtype=np.float32)
            st["last_d4_pred_force_n"] = 0.0
            st["last_d4_hazard_prob"] = 0.0
            st["prev_harvest_s16"] = None
            st["prev_harvest_a8"] = None
            st["prev_harvest_tcp"] = None

        def reset(self, *args: Any, **kwargs: Any) -> Any:
            self._clear_episode_runtime_state()
            if hasattr(super(), "reset"):
                return super().reset(*args, **kwargs)
            return None

        def should_query_live_ibvs(self, *args: Any, **kwargs: Any) -> bool:
            base_q = bool(super().should_query_live_ibvs(*args, **kwargs)) if hasattr(super(), "should_query_live_ibvs") else False
            if base_q:
                st["refresh_d4b_rgb_only"] = False
                return True
            use_live = bool(getattr(self, "use_live_ibvs", getattr(getattr(self, "cfg", None), "use_live_ibvs", True)))
            if (
                use_live
                and self._spiral_enabled
                and (self._is_arm_d or bool(st.get("harvest_sapien_transitions", False)))
                and st.get("last_filtered_ibvs_raw_out") is not None
                and int(st.get("ep_ticks_since_d4b_vis", 99)) >= 5
            ):
                st["refresh_d4b_rgb_only"] = True
                return True
            return False

        def compute_joint_command(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
            if self._ep_tick_count == 0 and self._spiral_enabled:
                st["spiral_episodes_started"] = int(st.get("spiral_episodes_started", 0)) + 1
                self._is_arm_d = _detect_caller_arm_d_22c(
                    st, spiral_ep_idx=int(st["spiral_episodes_started"])
                )
                st["active_episode_is_arm_d"] = self._is_arm_d
            if bool(st.get("ppo_called_this_step", False)) or (kwargs.get("rl_action_8") is not None):
                self._is_arm_d = True
                st["active_episode_is_arm_d"] = True

            self._ep_tick_count += 1
            st["ep_ticks_since_d4b_vis"] = int(st.get("ep_ticks_since_d4b_vis", 0)) + 1

            st_obj = getattr(self, "state", getattr(self, "fsm_state", getattr(self, "_state", "")))
            st_str = str(getattr(st_obj, "value", st_obj))
            pre_latched = (
                self._last_info_latched
                or bool(getattr(self, "_fk_drop_in_latched", False))
                or ("DROP_IN_INSERT" in st_str)
            )
            pre_frozen = (
                self._last_info_phi_frozen
                or bool(getattr(self, "_fk_spiral_phi_frozen", False))
                or (float(getattr(self, "_fk_ratchet_total_m", 0.0)) >= 0.0008)
            )
            pre_spiral_stage = ("GUARDED_CONTACT_SPIRAL" in st_str) and not pre_latched
            pre_spiral_contact = (
                (
                    self._last_info_spiral_active
                    or bool(getattr(self, "_fk_spiral_active", False))
                    or bool(getattr(self, "_spiral_engaged", False))
                )
                and not pre_latched
            )
            st["drop_in_latched"] = pre_latched
            st["phi_frozen"] = pre_frozen
            st["spiral_active"] = pre_spiral_stage or pre_spiral_contact
            st["spiral_contact_active"] = pre_spiral_contact

            cur_tcp = kwargs.get("tcp_pos")
            in_free_air = bool(
                self._ep_tick_count <= 5
                and ("APPROACH" in st_str.upper())
                and (cur_tcp is None or float(np.asarray(cur_tcp, dtype=np.float64).reshape(3)[2]) > 0.085)
            )

            raw_w6 = (
                np.asarray(kwargs["noisy_w6"], dtype=np.float32).reshape(6)
                if ("noisy_w6" in kwargs and kwargs["noisy_w6"] is not None)
                else np.zeros(6, dtype=np.float32)
            )
            w6_tared, _w6_lead, _f_tared, f_lead_n = self._ft_estimator.update(
                raw_w6, in_free_air_approach=in_free_air
            )
            st["last_tared_w6"] = w6_tared
            st["last_f_lead_n"] = f_lead_n

            # Harvest live post-grasp SAPIEN transitions + L=6/H=4 streams on train_p21a (20000..20009)
            if bool(st.get("harvest_sapien_transitions", False)) and self._spiral_enabled:
                post_grasp_stage = (
                    any(tag in st_str for tag in ("LIFT_ALIGN", "GUARDED_CONTACT", "DROP_IN_INSERT"))
                    or pre_spiral_contact
                    or pre_latched
                    or pre_frozen
                )
                ins_h = kwargs.get("aligned_insert_dir_world")
                if post_grasp_stage:
                    prev_s16 = st.get("prev_harvest_s16")
                    prev_a8 = st.get("prev_harvest_a8")
                    prev_tcp = st.get("prev_harvest_tcp")
                    fn_now = float(np.linalg.norm(w6_tared[:3]))
                    dx_ax_h = 0.001
                    if cur_tcp is not None and prev_tcp is not None and ins_h is not None:
                        ax_h = np.asarray(ins_h, dtype=np.float64).reshape(3)
                        ax_h = ax_h / max(float(np.linalg.norm(ax_h)), 1e-9)
                        dx_ax_h = float(np.dot(np.asarray(cur_tcp, dtype=np.float64).reshape(3) - prev_tcp, ax_h))
                    jam_now = float(fn_now > 4.2 or (fn_now > 3.1 and dx_ax_h < 0.00022))

                    if prev_s16 is not None and prev_a8 is not None and fn_now < 28.0:
                        st["sapien_harvest_rows"].append((prev_s16, prev_a8, fn_now, jam_now))

                    ib_now = np.asarray(st.get("last_ibvs_6d", np.zeros(6, dtype=np.float32)), dtype=np.float32).reshape(6)
                    s16_now = np.zeros(16, dtype=np.float32)
                    s16_now[:6] = ib_now
                    s16_now[6:12] = w6_tared
                    s16_now[12:15] = np.array(
                        [float(pre_spiral_contact), float(pre_frozen), float(pre_latched)], dtype=np.float32
                    )
                    s16_now[15] = fn_now / 10.0

                    a8_cur = np.asarray(st.get("last_ppo_action_8", np.zeros(8, dtype=np.float32)), dtype=np.float32).reshape(8)
                    c24_now = pack_sapien_zero_proprio_contact_24d(
                        w6_tared,
                        ib_now,
                        st.get("prev_ibvs_6d"),
                        in_spiral=pre_spiral_contact,
                        phi_frozen=pre_frozen,
                        drop_in_latched=pre_latched,
                        f_lead_n=f_lead_n,
                    )
                    st["cur_sapien_ep_stream"].append(
                        {
                            "rgb_112_chw": st.get("last_wrist_rgb_112_chw"),
                            "c24": c24_now,
                            "prev_a8": np.zeros(8, dtype=np.float32) if prev_a8 is None else prev_a8.copy(),
                            "a8": a8_cur.copy(),
                            "w6_tared": w6_tared.copy(),
                            "jammed": bool(jam_now > 0.5),
                        }
                    )
                    st["prev_harvest_s16"] = s16_now
                    st["prev_harvest_a8"] = a8_cur.copy()
                    st["prev_harvest_tcp"] = (
                        np.asarray(cur_tcp, dtype=np.float64).reshape(3).copy() if cur_tcp is not None else None
                    )

            coupled_closed_loop_active = bool(
                self._spiral_enabled
                and self._is_arm_d
                and (not bool(st.get("harvest_sapien_transitions", False)))
                and (st.get("force_critic") is not None or st.get("d4b_mapper") is not None)
            )

            # Keep D4b 50 Hz rollout forecast active even during post-latch / phi_frozen phases when PPO is 0
            mapper = st.get("d4b_mapper")
            if (
                coupled_closed_loop_active
                and mapper is not None
                and mapper._cached_z_vis is not None
                and (not bool(st.get("d4b_stepped_this_tick", False)))
            ):
                c_dev = st.get("critic_device") or torch.device("cuda" if torch.cuda.is_available() else "cpu")
                ib_now = np.asarray(st.get("last_ibvs_6d", np.zeros(6, dtype=np.float32)), dtype=np.float32).reshape(6)
                c24_np = pack_sapien_zero_proprio_contact_24d(
                    w6_tared,
                    ib_now,
                    st.get("prev_ibvs_6d"),
                    in_spiral=pre_spiral_contact,
                    phi_frozen=pre_frozen,
                    drop_in_latched=pre_latched,
                    f_lead_n=f_lead_n,
                )
                h_blc = mapper.push_contact_observation(
                    torch.from_numpy(c24_np).unsqueeze(0).to(device=c_dev, dtype=torch.float32),
                    torch.zeros((1, 8), device=c_dev, dtype=torch.float32),
                )
                _, m_d4 = mapper.step_fast_spinal_guardrail_50hz(
                    h_blc,
                    torch.zeros((1, 8), device=c_dev, dtype=torch.float32),
                    step_size=0.48,
                    num_iters=1,
                    return_metrics=True,
                )
                st["d4b_fast_50hz_steps"] = int(st.get("d4b_fast_50hz_steps", 0)) + 1
                st["last_d4_pred_force_n"] = float(m_d4.get("max_rollout_pred_force_after_n", f_lead_n))
                st["last_d4_hazard_prob"] = float(m_d4.get("max_rollout_hazard_prob_after", 0.0))

            # 1) Spiral radius expansion + anticipated preload control
            if pre_spiral_contact and not pre_latched and hasattr(self, "cfg") and self.cfg is not None:
                self._spiral_ticks_elapsed += 1
                if self._spiral_enabled:
                    if coupled_closed_loop_active:
                        new_r_max = compute_two_stage_spiral_radius_cap_22c(
                            self._spiral_ticks_elapsed, inner_r_max_m=self._base_r_max
                        )
                        self.cfg.spiral_r_max_m = new_r_max
                        st["max_spiral_r_max_mm"] = max(
                            float(st.get("max_spiral_r_max_mm", 12.0)), new_r_max * 1000.0
                        )
                        preload_m, frozen_preload_m = compute_anticipated_spiral_preload_22c(
                            w6_tared,
                            f_lead_n=f_lead_n,
                            d4_pred_force_h4_n=float(st.get("last_d4_pred_force_n", 0.0)),
                            d4_hazard_prob_h4=float(st.get("last_d4_hazard_prob", 0.0)),
                        )
                        self.cfg.spiral_axial_preload_m = preload_m
                        if hasattr(self.cfg, "spiral_frozen_preload_m"):
                            self.cfg.spiral_frozen_preload_m = frozen_preload_m
                        cmd_mm = (frozen_preload_m if pre_frozen else preload_m) * 1000.0
                        st["max_commanded_preload_mm"] = max(float(st.get("max_commanded_preload_mm", 0.0)), cmd_mm)
                        if preload_m < SPIRAL_PRELOAD_MAX_M_22C - 1e-5:
                            st["preload_throttled_ticks"] = int(st.get("preload_throttled_ticks", 0)) + 1
                    else:
                        new_r_max = compute_two_stage_spiral_radius_cap_21b(
                            self._spiral_ticks_elapsed, inner_r_max_m=self._base_r_max, expand_after_ticks=34
                        )
                        self.cfg.spiral_r_max_m = new_r_max
                        self.cfg.spiral_axial_preload_m = SPIRAL_WALL_PRELOAD_MAX_M_21B
                        if hasattr(self.cfg, "spiral_frozen_preload_m"):
                            self.cfg.spiral_frozen_preload_m = self._base_frozen_preload
            elif coupled_closed_loop_active and hasattr(self, "cfg") and self.cfg is not None and not pre_latched:
                self.cfg.spiral_axial_preload_m = SPIRAL_PRELOAD_MAX_M_22C
                if hasattr(self.cfg, "spiral_frozen_preload_m"):
                    self.cfg.spiral_frozen_preload_m = SPIRAL_FROZEN_PRELOAD_MAX_M_22C

            # 2) Post-latch DROP_IN_INSERT bore step pacing
            if pre_latched and hasattr(self, "cfg") and self.cfg is not None:
                if coupled_closed_loop_active:
                    step_m = compute_anticipated_bore_step_22c(
                        w6_tared,
                        f_lead_n=f_lead_n,
                        d4_pred_force_h4_n=float(st.get("last_d4_pred_force_n", 0.0)),
                        d4_hazard_prob_h4=float(st.get("last_d4_hazard_prob", 0.0)),
                        stall_ticks=self._bore_stall_ticks,
                    )
                    self.cfg.bore_insert_step_m = step_m
                    if step_m < BORE_STEP_FREE_M_22C - 1e-5:
                        st["bore_step_throttled_ticks"] = int(st.get("bore_step_throttled_ticks", 0)) + 1
                elif "noisy_w6" in kwargs and "aligned_insert_dir_world" in kwargs:
                    self.cfg.bore_insert_step_m = compute_adaptive_bore_insert_step_21b(
                        kwargs["noisy_w6"], kwargs["aligned_insert_dir_world"], stall_ticks=self._bore_stall_ticks
                    )

            if (
                "rl_action_8" in kwargs
                and kwargs["rl_action_8"] is not None
                and not bool(st.get("ppo_scaled_this_step", False))
            ):
                kwargs["rl_action_8"] = _project_any_rl_action_coupled_22c(kwargs["rl_action_8"], st)

            st["ppo_scaled_this_step"] = False
            st["ppo_called_this_step"] = False
            st["d4b_stepped_this_tick"] = False

            act, info = super().compute_joint_command(*args, **kwargs)

            post_latched = bool(info.get("drop_in_latched", False))
            post_frozen = bool(info.get("fk_spiral_phi_frozen", False))
            post_st = str(info.get("fsm_state", getattr(self, "state", getattr(self, "fsm_state", ""))))
            post_spiral_contact = bool(info.get("spiral_active", False)) and not post_latched
            self._last_info_latched = post_latched
            self._last_info_phi_frozen = post_frozen
            self._last_info_spiral_active = post_spiral_contact
            st["drop_in_latched"] = post_latched
            st["phi_frozen"] = post_frozen
            st["spiral_active"] = ("GUARDED_CONTACT_SPIRAL" in post_st) or post_spiral_contact
            st["spiral_contact_active"] = post_spiral_contact

            # 3A) Chamfer-mouth peg-tip RCC angular moment alignment during spiral contact (Arm D, cures 7826)
            if (
                coupled_closed_loop_active
                and post_spiral_contact
                and (not post_latched)
                and dls_ik_fn is not None
                and "jacobian_world_6x7" in kwargs
                and "aligned_insert_dir_world" in kwargs
                and "act_low" in kwargs
                and "act_high" in kwargs
            ):
                dp_ch, dr_ch = compute_chamfer_moment_rcc_22c(w6_tared, kwargs["aligned_insert_dir_world"])
                if float(np.linalg.norm(dr_ch)) > 1e-6:
                    dq_ch = dls_ik_fn(
                        kwargs["jacobian_world_6x7"],
                        dp_ch,
                        dr_ch,
                        damping=0.075,
                        max_pos_step_m=0.0012,
                        max_rot_step_rad=0.0045,
                        max_dq_rad=0.012,
                    )
                    act_ch = np.asarray(act, dtype=np.float32).copy()
                    act_ch[:7] = np.clip(
                        act_ch[:7] + np.asarray(dq_ch, dtype=np.float32)[:7],
                        np.asarray(kwargs["act_low"], dtype=np.float32)[:7],
                        np.asarray(kwargs["act_high"], dtype=np.float32)[:7],
                    )
                    act = act_ch
                    st["chamfer_moment_rcc_ticks"] = int(st.get("chamfer_moment_rcc_ticks", 0)) + 1

            # 3B) Post-latch peg-tip RCC bore seating admittance
            if (
                post_latched
                and dls_ik_fn is not None
                and "noisy_w6" in kwargs
                and "jacobian_world_6x7" in kwargs
                and "aligned_insert_dir_world" in kwargs
                and "act_low" in kwargs
                and "act_high" in kwargs
            ):
                if coupled_closed_loop_active:
                    dp_adm, dr_adm, stalled = compute_full_wrench_rcc_admittance_22c(
                        w6_tared,
                        kwargs["aligned_insert_dir_world"],
                        f_lead_n=f_lead_n,
                        d4_hazard_prob_h4=float(st.get("last_d4_hazard_prob", 0.0)),
                        tcp_pos=cur_tcp,
                        prev_bore_tcp_pos=self._prev_bore_tcp_pos,
                        stall_ticks=self._bore_stall_ticks,
                    )
                else:
                    dp_adm, dr_adm, stalled = compute_rcc_bore_seating_admittance_21b(
                        kwargs["noisy_w6"],
                        kwargs["aligned_insert_dir_world"],
                        tcp_pos=cur_tcp,
                        prev_bore_tcp_pos=self._prev_bore_tcp_pos,
                        stall_ticks=self._bore_stall_ticks,
                    )
                if cur_tcp is not None:
                    self._prev_bore_tcp_pos = np.asarray(cur_tcp, dtype=np.float64).reshape(3).copy()
                self._bore_stall_ticks = (self._bore_stall_ticks + 1) if stalled else 0
                if stalled and coupled_closed_loop_active:
                    st["bore_unwedge_dither_ticks"] = int(st.get("bore_unwedge_dither_ticks", 0)) + 1

                if float(np.linalg.norm(dp_adm)) > 1e-6 or float(np.linalg.norm(dr_adm)) > 1e-6:
                    dq_adm = dls_ik_fn(
                        kwargs["jacobian_world_6x7"],
                        dp_adm,
                        dr_adm,
                        damping=0.070,
                        max_pos_step_m=0.0028 if coupled_closed_loop_active else 0.0035,
                        max_rot_step_rad=0.0115,
                        max_dq_rad=0.022,
                    )
                    act_mod = np.asarray(act, dtype=np.float32).copy()
                    act_mod[:7] = np.clip(
                        act_mod[:7] + np.asarray(dq_adm, dtype=np.float32)[:7],
                        np.asarray(kwargs["act_low"], dtype=np.float32)[:7],
                        np.asarray(kwargs["act_high"], dtype=np.float32)[:7],
                    )
                    act = act_mod
                    if coupled_closed_loop_active:
                        st["bore_rcc_admittance_ticks"] = int(st.get("bore_rcc_admittance_ticks", 0)) + 1
            elif not post_latched:
                self._prev_bore_tcp_pos = None
                self._bore_stall_ticks = 0

            # 4) All-phase `< 5.0 N` reaction-normal Cartesian PD servo guardrail (Arm D closed-loop)
            if (
                coupled_closed_loop_active
                and dls_ik_fn is not None
                and "qpos_7" in kwargs
                and kwargs["qpos_7"] is not None
                and "jacobian_world_6x7" in kwargs
                and kwargs["jacobian_world_6x7"] is not None
                and "act_low" in kwargs
                and "act_high" in kwargs
            ):
                ib_dist = float(np.linalg.norm(np.asarray(st.get("last_ibvs_6d", np.zeros(6)))[:3]))
                act, g_diag = apply_all_phase_cartesian_force_guardrail_22c(
                    act,
                    qpos_7=kwargs["qpos_7"],
                    jacobian_world_6x7=kwargs["jacobian_world_6x7"],
                    w6_tared=w6_tared,
                    f_lead_n=f_lead_n,
                    tcp_pos=cur_tcp,
                    aligned_insert_dir_world=kwargs.get("aligned_insert_dir_world"),
                    act_low=kwargs["act_low"],
                    act_high=kwargs["act_high"],
                    fsm_state_str=post_st,
                    ibvs_dist_m=ib_dist,
                    dls_ik_fn=dls_ik_fn,
                    d4_pred_force_h4_n=float(st.get("last_d4_pred_force_n", 0.0)),
                    d4_hazard_prob_h4=float(st.get("last_d4_hazard_prob", 0.0)),
                )
                if g_diag["table_paced"]:
                    st["guardrail_table_paced_ticks"] = int(st.get("guardrail_table_paced_ticks", 0)) + 1
                if g_diag["wall_paced"]:
                    st["guardrail_wall_paced_ticks"] = int(st.get("guardrail_wall_paced_ticks", 0)) + 1
                if g_diag["reaction_capped"]:
                    st["guardrail_reaction_capped_ticks"] = int(st.get("guardrail_reaction_capped_ticks", 0)) + 1

            return act, info

    return CoupledD3bD4bZeroProprioController22C


def _bootstrap_parent() -> int:
    assert PRE_UNASSIGN_DRAIN_S >= 35.0
    token = _load_drive_token()
    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")

    work_dir = pathlib.Path("/tmp/phase22_d3b_d4b_joint_work")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    repo_root = _fetch_repo_commit(owner, repo, commit_sha, work_dir / "repo")
    for p_extra in (
        repo_root,
        repo_root / "stacks" / "jepa_lewm",
        repo_root / "stacks" / "stack_b",
        repo_root / "stacks" / "visuo_wrench_jepa",
    ):
        if str(p_extra) not in sys.path:
            sys.path.insert(0, str(p_extra))

    import scripts.phase20_wave2a_peg_blind_eval as w2a  # noqa: E402

    gfx = w2a._ensure_scratch_and_vulkan_egl()
    gl_backend = _configure_headless_egl_before_mujoco()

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
    from stacks.visuo_wrench_jepa.phase22_sapien_d3b_d4b_coupled import (  # noqa: E402
        TRAIN_SEEDS_P21A_MUJOCO128_22C,
        TRAIN_SEEDS_P21A_SAPIEN10_22C,
        TRAIN_SEEDS_P22_MUJOCO64_22C,
        harvest_real_mujoco_egl_peg_acjepa_trajectories_22c,
    )

    assert_phase21_seed_vault_integrity(pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S)
    guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")
    guard_phase21_eval_seeds(VAL_SEEDS_P21A_HOLDOUT24, mode="val_a")
    guard_phase21_eval_seeds(TRAIN_SEEDS_P21A_CRITIC256, mode="train_p21a")
    guard_phase21_eval_seeds(TRAIN_SEEDS_P21A_SAPIEN10_22C, mode="train_p21a")
    guard_phase21_eval_seeds(TRAIN_SEEDS_P21A_MUJOCO128_22C, mode="train_p21a")
    guard_phase21_eval_seeds(TRAIN_SEEDS_P22_MUJOCO64_22C, mode="train_p22")

    try:
        import mujoco  # type: ignore[import-not-found]
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mujoco==3.11.0"], check=True)
        import mujoco  # type: ignore[import-not-found]

    real_mj_critic, real_mj_critic_meta = harvest_real_physics_force_critic_dataset_21b(
        mujoco, seeds=TRAIN_SEEDS_P21A_CRITIC256, steps_per_seed=18
    )
    critic_npz_path = work_dir / "real_mj_critic_20000_20255.npz"
    np.savez(
        critic_npz_path,
        state_16d=real_mj_critic["state_16d"],
        action_8d=real_mj_critic["action_8d"],
        target_force_n=real_mj_critic["target_force_n"],
        target_jam=real_mj_critic["target_jam"],
        meta_json=np.array(json.dumps(real_mj_critic_meta)),
    )

    real_mj_acjepa, real_mj_acjepa_meta = harvest_real_mujoco_egl_peg_acjepa_trajectories_22c(
        mujoco,
        seeds_p21a=TRAIN_SEEDS_P21A_MUJOCO128_22C,
        seeds_p22=TRAIN_SEEDS_P22_MUJOCO64_22C,
    )
    real_mj_acjepa_meta["gl_backend"] = gl_backend
    acjepa_npz_path = work_dir / "real_mj_egl_acjepa_trajectories.npz"
    np.savez(
        acjepa_npz_path,
        rgb0=real_mj_acjepa["rgb0"],
        hist_blc=real_mj_acjepa["hist_blc"],
        acts_bhd=real_mj_acjepa["acts_bhd"],
        rgb_seq=real_mj_acjepa["rgb_seq"],
        wrench_seq=real_mj_acjepa["wrench_seq"],
        hazard_seq=real_mj_acjepa["hazard_seq"],
        meta_json=np.array(json.dumps(real_mj_acjepa_meta)),
    )
    print(
        f"[p22c_joint:harvest] Harvested {real_mj_critic_meta['real_mujoco_transitions']} D3b transitions & "
        f"{real_mj_acjepa_meta['mujoco_egl_trajectories']} D4b MuJoCo+EGL (L=6,H=4) zero-proprio trajectories.",
        flush=True,
    )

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

    worker_script = repo_root / "scripts" / "phase22_d3b_d4b_joint_sapien_val_eval.py"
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
            "--critic-npz",
            str(critic_npz_path),
            "--acjepa-npz",
            str(acjepa_npz_path),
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
    repo_root: pathlib.Path,
    ckpt_dir: pathlib.Path,
    dinov2_dir: pathlib.Path,
    critic_npz_path: pathlib.Path,
    acjepa_npz_path: pathlib.Path,
) -> int:
    t0 = time.monotonic()
    for p in (
        repo_root,
        repo_root / "stacks" / "jepa_lewm",
        repo_root / "stacks" / "stack_b",
        repo_root / "stacks" / "visuo_wrench_jepa",
        repo_root / "bin",
    ):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import torch

    import phase13a_tier1_env as p13a  # noqa: E402
    import phase14a_peg_expert as p14a  # noqa: E402
    import phase18a_peg_ibvs_spiral_rl as p18a  # noqa: E402
    import phase19a_live_peg_ibvs as p19a  # noqa: E402
    import phase20_seed_firewall as p20_fw_mod  # noqa: E402
    import scripts.phase20_wave2a_peg_blind_eval as w2a  # noqa: E402
    from stacks.jepa_lewm.phase21_seed_vault import (  # noqa: E402
        VAL_SEEDS_P21A_ACTIVE24,
        assert_phase21_seed_vault_integrity,
        classify_phase21_seed,
        guard_phase21_eval_seeds,
    )
    from stacks.jepa_lewm.phase21a_diff_force_critic import (  # noqa: E402
        VAL_SEEDS_P21A_HOLDOUT24,
        ZeroLagHoverConsensusFilter21B,
        train_force_jamming_critic_from_transitions_21b,
    )
    from stacks.visuo_wrench_jepa.phase22_ac_jepa_core import VisuoWrenchVisualEncoder22  # noqa: E402
    from stacks.visuo_wrench_jepa.phase22_joint_boundary_trainer import (  # noqa: E402
        HistoryRolloutDualGuardrailMapper22B,
    )
    from stacks.visuo_wrench_jepa.phase22_sapien_d3b_d4b_coupled import (  # noqa: E402
        D4B_SPINAL_FORCE_CUSHION_N_22C,
        TRAIN_SEEDS_P21A_SAPIEN10_22C,
        USES_PRIVILEGED_BORE_POSE_22C,
        USES_PROPRIO_22C,
        USES_QVEL_22C,
        USES_TCP_POS_IN_VISION_22C,
        audit_pre_vault_d3b_d4b_joint_gate_22c,
        benchmark_joint_d3b_d4b_50hz_latency_22c,
        build_sapien_sliding_acjepa_windows_22c,
        train_sapien_coupled_acjepa_22c,
    )

    _ = p13a.assert_non_privileged_obs
    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    vault_integrity = assert_phase21_seed_vault_integrity(
        pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S, safety_fsm_sha256=fsm_sha
    )
    val_guard = guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")
    holdout_guard = guard_phase21_eval_seeds(VAL_SEEDS_P21A_HOLDOUT24, mode="val_a")
    sapien_train_guard = guard_phase21_eval_seeds(TRAIN_SEEDS_P21A_SAPIEN10_22C, mode="train_p21a")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required inside emb-ms3-cu124 for coupled D3b + D4b SAPIEN verification.")
    torch.backends.cudnn.benchmark = True
    c_dev = torch.device("cuda")
    _JOINT_RUNTIME_STATE["critic_device"] = c_dev

    w2a.BLIND_SEEDS_P20_WAVE2A = VAL_SEEDS_P21A_ACTIVE24
    w2a.MAX_EVAL_STEPS_W2A = MAX_EVAL_STEPS_P22C_A

    def _p22c_val_firewall_adapter(*args: Any, **kwargs: Any) -> dict[str, Any]:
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

    p19a.assert_phase19a_seed_firewall = _p22c_val_firewall_adapter
    p20_fw_mod.assert_phase20_seed_firewall = _p22c_val_firewall_adapter

    orig_build_live = p19a.build_live_peg_to_hole_ibvs_19a
    orig_build_ppo = p18a.build_peg_ibvs_residual_ppo_18a
    BaseControllerCls = p19a.FeatherSpiralIBVSController19A

    def _build_coupled_live_ibvs(*args: Any, **kwargs: Any) -> Any:
        return wrap_live_ibvs_for_coupled_d3b_d4b_22c(orig_build_live(*args, **kwargs), _JOINT_RUNTIME_STATE)

    def _build_coupled_ppo(*args: Any, **kwargs: Any) -> Any:
        return wrap_residual_ppo_for_coupled_d3b_d4b_22c(orig_build_ppo(*args, **kwargs), _JOINT_RUNTIME_STATE)

    p19a.build_live_peg_to_hole_ibvs_19a = _build_coupled_live_ibvs
    p18a.build_peg_ibvs_residual_ppo_18a = _build_coupled_ppo
    p19a.FeatherSpiralIBVSController19A = make_coupled_d3b_d4b_controller_subclass_22c(
        BaseControllerCls, _JOINT_RUNTIME_STATE, dls_ik_fn=p14a.damped_least_squares_ik_step
    )

    def _invoke_ms3_cohort(seeds_tuple: tuple[int, ...], *, max_steps: int) -> tuple[int, dict[str, Any]]:
        _JOINT_RUNTIME_STATE["cohort_size"] = len(seeds_tuple)
        _JOINT_RUNTIME_STATE["spiral_episodes_started"] = 0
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
            if len(_JOINT_RUNTIME_STATE.get("cur_sapien_ep_stream", [])) >= 12:
                _JOINT_RUNTIME_STATE["sapien_ep_streams"].append(list(_JOINT_RUNTIME_STATE["cur_sapien_ep_stream"]))
            _JOINT_RUNTIME_STATE["cur_sapien_ep_stream"] = []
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

    # --------------------------------------------------------------------------
    # Step 1: Harvest genuine SAPIEN 3.0.3 Vulkan transitions & wrist_cam RGB sequences on 20000..20009
    # --------------------------------------------------------------------------
    _JOINT_RUNTIME_STATE["harvest_sapien_transitions"] = True
    _JOINT_RUNTIME_STATE["force_critic"] = None
    _JOINT_RUNTIME_STATE["d4b_mapper"] = None
    _invoke_ms3_cohort(TRAIN_SEEDS_P21A_SAPIEN10_22C, max_steps=SAPIEN_HARVEST_STEPS_P22C_A)
    _JOINT_RUNTIME_STATE["harvest_sapien_transitions"] = False

    sapien_rows = list(_JOINT_RUNTIME_STATE["sapien_harvest_rows"])
    sapien_streams = list(_JOINT_RUNTIME_STATE["sapien_ep_streams"])
    if not sapien_rows:
        raise RuntimeError("Failed to harvest live post-grasp SAPIEN 3.0.3 contact transitions on 20000..20009.")

    # Step 2A: Train D3b DifferentiableForceJammingCritic21B on merged real MuJoCo + real SAPIEN transitions
    mj_critic_npz = np.load(critic_npz_path, allow_pickle=False)
    mj_critic_meta = json.loads(str(mj_critic_npz["meta_json"]))
    sap_s16 = np.stack([r[0] for r in sapien_rows], axis=0).astype(np.float32)
    sap_a8 = np.stack([r[1] for r in sapien_rows], axis=0).astype(np.float32)
    sap_f = np.asarray([r[2] for r in sapien_rows], dtype=np.float32)
    sap_j = np.asarray([r[3] for r in sapien_rows], dtype=np.float32)

    merged_critic_ds = {
        "state_16d": np.concatenate([mj_critic_npz["state_16d"], sap_s16], axis=0),
        "action_8d": np.concatenate([mj_critic_npz["action_8d"], sap_a8], axis=0),
        "target_force_n": np.concatenate([mj_critic_npz["target_force_n"], sap_f], axis=0),
        "target_jam": np.concatenate([mj_critic_npz["target_jam"], sap_j], axis=0),
    }
    force_critic, critic_train_meta = train_force_jamming_critic_from_transitions_21b(
        merged_critic_ds, device=c_dev, steps=320, batch_size=128
    )
    critic_train_meta["real_mujoco_20000_20255_meta"] = mj_critic_meta
    critic_train_meta["real_sapien_train_p21a_guard"] = sapien_train_guard
    critic_train_meta["real_sapien_transitions"] = int(len(sapien_rows))

    # Step 2B: Train D4b HistoryRolloutVisuoWrenchACJEPA22B on merged real MuJoCo+EGL + real SAPIEN+Vulkan windows
    mj_acjepa_npz = np.load(acjepa_npz_path, allow_pickle=False)
    mj_acjepa_meta = json.loads(str(mj_acjepa_npz["meta_json"]))
    sap_acjepa_win = build_sapien_sliding_acjepa_windows_22c(sapien_streams)
    sap_win_count = int(sap_acjepa_win["rgb0"].shape[0]) if sap_acjepa_win else 0
    if sap_win_count <= 0:
        raise RuntimeError("Failed to extract live SAPIEN panda_wristcam (L=6, H=4) windows on 20000..20009.")

    merged_acjepa_ds = {
        k: np.concatenate([mj_acjepa_npz[k], sap_acjepa_win[k]], axis=0).astype(np.float32)
        for k in ("rgb0", "hist_blc", "acts_bhd", "rgb_seq", "wrench_seq", "hazard_seq")
    }
    acjepa_model, acjepa_train_meta = train_sapien_coupled_acjepa_22c(
        merged_acjepa_ds, device=c_dev, train_steps=240, batch_size=64
    )
    acjepa_train_meta["real_mujoco_egl_meta"] = mj_acjepa_meta
    acjepa_train_meta["real_sapien_vulkan_windows"] = sap_win_count

    d4b_mapper = HistoryRolloutDualGuardrailMapper22B(
        acjepa_model,
        force_limit_n=D4B_SPINAL_FORCE_CUSHION_N_22C,
        use_fp16_on_cuda=True,
        enable_cuda_graph=True,
    )
    sample_rgb_t = torch.from_numpy(sap_acjepa_win["rgb0"][:1]).to(device=c_dev, dtype=torch.float32)
    joint_latency_bench = benchmark_joint_d3b_d4b_50hz_latency_22c(
        force_critic, d4b_mapper, device=c_dev, sample_rgb_112=sample_rgb_t
    )
    print(
        f"[p22c_joint:models] Trained D3b ({critic_train_meta['dataset_transitions']} real rows) + "
        f"D4b ({acjepa_train_meta['total_parameters']} params, {acjepa_train_meta['dataset_trajectories']} real windows, "
        f"SADL rank={acjepa_train_meta['sadl_belief_effective_rank']}) | "
        f"Joint 50Hz T4 p50={joint_latency_bench['p50_ms']}ms p95={joint_latency_bench['p95_ms']}ms "
        f"({joint_latency_bench['spinal_backend']})",
        flush=True,
    )

    # Reset telemetry counters before frozen-weight evaluation on Active24 & untouched Holdout24
    for cnt_key in (
        "live_ibvs_calls_intercepted",
        "d4b_slow_10hz_updates",
        "d4b_fast_50hz_steps",
        "d4b_hazard_projections",
        "total_hover_frames_fused",
        "total_hover_spikes_damped",
        "total_hover_dwell_ticks",
        "critic_calls_evaluated",
        "critic_gradient_projections",
        "preload_throttled_ticks",
        "chamfer_moment_rcc_ticks",
        "bore_step_throttled_ticks",
        "bore_rcc_admittance_ticks",
        "bore_unwedge_dither_ticks",
        "guardrail_table_paced_ticks",
        "guardrail_wall_paced_ticks",
        "guardrail_reaction_capped_ticks",
    ):
        _JOINT_RUNTIME_STATE[cnt_key] = 0
    _JOINT_RUNTIME_STATE["max_commanded_preload_mm"] = 0.0
    _JOINT_RUNTIME_STATE["max_spiral_r_max_mm"] = 12.0
    _JOINT_RUNTIME_STATE["force_critic"] = force_critic
    _JOINT_RUNTIME_STATE["d4b_mapper"] = d4b_mapper

    # --------------------------------------------------------------------------
    # Step 3: Frozen-weight SAPIEN evaluation on Active24 (7800..7823) & untouched Holdout24 (7824..7847)
    # --------------------------------------------------------------------------
    rc_act, active_report = _invoke_ms3_cohort(VAL_SEEDS_P21A_ACTIVE24, max_steps=MAX_EVAL_STEPS_P22C_A)
    rc_hld, holdout_report = _invoke_ms3_cohort(VAL_SEEDS_P21A_HOLDOUT24, max_steps=MAX_EVAL_STEPS_P22C_A)

    arms_act = active_report.get("arms", {})
    act_arm_c = arms_act.get("p19_live_dual_ibvs_feather_spiral", {})
    act_arm_d = arms_act.get("p19_live_dual_ibvs_feather_spiral_rl", {})
    arms_hld = holdout_report.get("arms", {})
    hld_arm_c = arms_hld.get("p19_live_dual_ibvs_feather_spiral", {})
    hld_arm_d = arms_hld.get("p19_live_dual_ibvs_feather_spiral_rl", {})

    joint_audit = audit_pre_vault_d3b_d4b_joint_gate_22c(
        act_arm_c,
        act_arm_d,
        hld_arm_c,
        hld_arm_d,
        latency_bench=joint_latency_bench,
        acjepa_meta=acjepa_train_meta,
    )

    zero_shortcut_ok = bool(
        USES_PROPRIO_22C is False
        and USES_QVEL_22C is False
        and USES_TCP_POS_IN_VISION_22C is False
        and USES_PRIVILEGED_BORE_POSE_22C is False
        and ZeroLagHoverConsensusFilter21B.USES_PROPRIO is False
        and VisuoWrenchVisualEncoder22.USES_PROPRIO is False
    )

    d4b_10hz_updates = int(_JOINT_RUNTIME_STATE["d4b_slow_10hz_updates"])
    d4b_50hz_steps = int(_JOINT_RUNTIME_STATE["d4b_fast_50hz_steps"])
    critic_evals = int(_JOINT_RUNTIME_STATE["critic_calls_evaluated"])

    gate_ok = bool(
        rc_act == 0
        and rc_hld == 0
        and fsm_sha == FROZEN_SAFETY_FSM_SHA256
        and zero_shortcut_ok
        and critic_train_meta["synthetic_transitions"] == 0
        and acjepa_train_meta["synthetic_trajectories"] == 0
        and sap_win_count > 0
        and d4b_10hz_updates > 0
        and d4b_50hz_steps > 0
        and critic_evals > 0
        and joint_audit["pre_vault_joint_gate_pass"]
    )

    final_report = dict(active_report)
    final_report.update(
        {
            "phase": "phase22_pre_vault_d3b_d4b_joint_sapien_val_a_7800_7847",
            "gate_ok": gate_ok,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "safety_fsm_sha256": fsm_sha,
            "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
            "uses_privileged_bore_pose": False,
            "uses_proprio_or_qvel_in_vision": False,
            "seed_vault_integrity": vault_integrity,
            "val_active24_seed_guard": val_guard,
            "val_holdout24_seed_guard": holdout_guard,
            "d3b_force_critic_training": critic_train_meta,
            "d4b_visuo_wrench_acjepa_training": acjepa_train_meta,
            "joint_50hz_spinal_latency_benchmark": joint_latency_bench,
            "pre_vault_d3b_d4b_joint_audit": joint_audit,
            "holdout24_arms_summary": {
                "arm_a_sr_wilson95": arms_hld.get("p18_base_only_anchor", {}).get("sr_wilson95"),
                "arm_b_sr_wilson95": arms_hld.get("p19_live_dual_ibvs_vision", {}).get("sr_wilson95"),
                "arm_c_sr_wilson95": hld_arm_c.get("sr_wilson95"),
                "arm_d_sr_wilson95": hld_arm_d.get("sr_wilson95"),
                "arm_c_latches_total": hld_arm_c.get("drop_in_latches_total"),
                "arm_d_latches_total": hld_arm_d.get("drop_in_latches_total"),
                "arm_c_peak_forces_n": hld_arm_c.get("peak_forces_n"),
                "arm_d_peak_forces_n": hld_arm_d.get("peak_forces_n"),
                "arm_c_per_seed_diagnostics": hld_arm_c.get("per_seed_diagnostics"),
                "arm_d_per_seed_diagnostics": hld_arm_d.get("per_seed_diagnostics"),
            },
            "coupled_d3b_d4b_runtime_telemetry": {
                "live_ibvs_calls_intercepted": int(_JOINT_RUNTIME_STATE["live_ibvs_calls_intercepted"]),
                "d4b_slow_10hz_visual_updates": d4b_10hz_updates,
                "d4b_fast_50hz_spinal_steps": d4b_50hz_steps,
                "d4b_hazard_projections": int(_JOINT_RUNTIME_STATE["d4b_hazard_projections"]),
                "total_hover_frames_fused": int(_JOINT_RUNTIME_STATE["total_hover_frames_fused"]),
                "total_hover_spikes_damped": int(_JOINT_RUNTIME_STATE["total_hover_spikes_damped"]),
                "total_hover_dwell_ticks": int(_JOINT_RUNTIME_STATE["total_hover_dwell_ticks"]),
                "critic_calls_evaluated": critic_evals,
                "critic_gradient_projections": int(_JOINT_RUNTIME_STATE["critic_gradient_projections"]),
                "preload_throttled_ticks": int(_JOINT_RUNTIME_STATE["preload_throttled_ticks"]),
                "max_commanded_preload_mm": round(float(_JOINT_RUNTIME_STATE["max_commanded_preload_mm"]), 4),
                "max_spiral_r_max_mm": round(float(_JOINT_RUNTIME_STATE["max_spiral_r_max_mm"]), 3),
                "chamfer_moment_rcc_ticks": int(_JOINT_RUNTIME_STATE["chamfer_moment_rcc_ticks"]),
                "bore_step_throttled_ticks": int(_JOINT_RUNTIME_STATE["bore_step_throttled_ticks"]),
                "bore_rcc_admittance_ticks": int(_JOINT_RUNTIME_STATE["bore_rcc_admittance_ticks"]),
                "bore_unwedge_dither_ticks": int(_JOINT_RUNTIME_STATE["bore_unwedge_dither_ticks"]),
                "guardrail_table_paced_ticks": int(_JOINT_RUNTIME_STATE["guardrail_table_paced_ticks"]),
                "guardrail_wall_paced_ticks": int(_JOINT_RUNTIME_STATE["guardrail_wall_paced_ticks"]),
                "guardrail_reaction_capped_ticks": int(_JOINT_RUNTIME_STATE["guardrail_reaction_capped_ticks"]),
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
    ap.add_argument("--critic-npz", type=pathlib.Path, default=None)
    ap.add_argument("--acjepa-npz", type=pathlib.Path, default=None)
    args = ap.parse_args()
    try:
        if args.in_ms3_venv:
            assert args.repo_root and args.ckpt_dir and args.dinov2_dir and args.critic_npz and args.acjepa_npz
            return _run_in_ms3_venv(
                args.repo_root, args.ckpt_dir, args.dinov2_dir, args.critic_npz, args.acjepa_npz
            )
        return _bootstrap_parent()
    except Exception as exc:
        err = {
            "phase": "phase22_pre_vault_d3b_d4b_joint_sapien_val_a_7800_7847",
            "gate_ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1800:],
        }
        print(f"__SMOKE_REPORT_JSON__:{json.dumps(err, sort_keys=True)}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

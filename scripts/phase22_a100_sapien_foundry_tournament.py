"""Phase 22/23 A100-80GB Embodied Foundry Runner: Persistent Contact Bank + K=8 Population World-Model Tournament.

Executes the A100-80GB high-density SAPIEN/MuJoCo contact-bank foundry and `K = 8` population world-model
and dual-guardrail tournament prior to opening `10000..10199`:
  1. Immutable `stacks/stack_b/safety_fsm.py` SHA-256 (`019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1`).
  2. Nine-partition seed vault enforced (`8000..9023` sealed, `10000..10199` untouched).
  3. Zero proprioceptive or privileged shortcuts (`USES_PROPRIO = False`, `USES_QVEL = False`,
     `USES_TCP_POS = False`, `USES_PRIVILEGED_BORE_POSE = False`, `synthetic_transitions == 0`).
  4. Persistent Google Drive Contact Bank (`Embodied_AI_Cloud/datasets/phase23_sapien_contact_bank/`):
     - Automatic SHA-256 verified cache reuse across runs or one-time harvest + upload of compressed `.npz`
       shards (`(L_max=8, H_max=5)`), `meta_stats_q01_q99.json`, and `contact_bank_manifest.sha256.json`.
  5. Parallel A100 Tensor-Core (`TF32` + `BF16` AMP + `FP16 CUDA Graph`) training of `K = 8` heterogeneous
     `(L in {4,6,8}, H in {3,4,5})` world-model + force-critic + gravity-preserving guardrail candidates,
     followed by a 2-round live SAPIEN `train_p21a` successive-halving tournament and paired 4-arm frozen
     verification of the Champion on `val_a` (`Active24: 7800..7823`, `Holdout24: 7824..7847`).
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
PRE_UNASSIGN_DRAIN_S: float = 35.0
MAX_EVAL_STEPS_P23A: int = 380
SAPIEN_HARVEST_STEPS_P23A: int = 250
CONTACT_BANK_SUBDIR_PARTS: tuple[str, ...] = ("datasets", "phase23_sapien_contact_bank")

DRIVE_API_V3 = "https://www.googleapis.com/drive/v3"
DRIVE_UPLOAD_V3 = "https://www.googleapis.com/upload/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"
SCRATCH_ROOT = pathlib.Path("/content/scratch")

_FOUNDRY_RUNTIME_STATE: dict[str, Any] = {
    "cohort_size": 24,
    "spiral_episodes_started": 0,
    "force_arm_d_mode": None,
    "active_episode_is_arm_d": False,
    "active_gene": None,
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
    "guardrail_step_paced_ticks": 0,
    "guardrail_reaction_relieved_ticks": 0,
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


def _configure_egl_env() -> str:
    for cand in (
        pathlib.Path("/usr/lib64-nvidia/libEGL_nvidia.so.0"),
        pathlib.Path("/usr/lib/x86_64-linux-gnu/libEGL_nvidia.so.0"),
    ):
        if cand.exists():
            os.environ["MUJOCO_GL"] = "egl"
            return "egl"
    os.environ["MUJOCO_GL"] = "osmesa"
    return "osmesa"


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
        raise RuntimeError(f"safety_fsm.py SHA mismatch: {fsm_sha}")
    return repo_root


def _drive_find_optional(
    w2a_mod: Any, token: str, parent_id: str, name: str, *, is_folder: bool | None = None
) -> dict[str, Any] | None:
    esc = name.replace("\\", "\\\\").replace("'", "\\'")
    clauses = [f"name = '{esc}'", f"'{parent_id}' in parents", "trashed = false"]
    if is_folder is True:
        clauses.append(f"mimeType = '{FOLDER_MIME}'")
    elif is_folder is False:
        clauses.append(f"mimeType != '{FOLDER_MIME}'")
    qs = urllib.parse.urlencode({"q": " and ".join(clauses), "fields": "files(id,name,mimeType,size)", "pageSize": 5})
    data = w2a_mod._drive_get_json(token, f"{DRIVE_API_V3}/files?{qs}")
    files = data.get("files", [])
    return files[0] if files else None


def _drive_ensure_subpath(w2a_mod: Any, token: str, rel_parts: list[str]) -> str:
    cur_id = "root"
    hdr = {"Authorization": f"Bearer {token}", "Content-Type": "application/json; charset=utf-8"}
    for part in rel_parts:
        found = _drive_find_optional(w2a_mod, token, cur_id, part, is_folder=True)
        if found is not None:
            cur_id = str(found["id"])
            continue
        meta = json.dumps({"name": part, "mimeType": FOLDER_MIME, "parents": [cur_id]}).encode("utf-8")
        req = urllib.request.Request(f"{DRIVE_API_V3}/files?fields=id,name", data=meta, method="POST", headers=hdr)
        with urllib.request.urlopen(req, timeout=45) as resp:
            created = json.loads(resp.read().decode("utf-8"))
        cur_id = str(created["id"])
    return cur_id


def _drive_put_file(
    w2a_mod: Any,
    token: str,
    parent_id: str,
    name: str,
    local_path: pathlib.Path,
    *,
    mime_type: str = "application/octet-stream",
) -> dict[str, Any]:
    raw = local_path.read_bytes()
    existing = _drive_find_optional(w2a_mod, token, parent_id, name, is_folder=False)
    auth_key = "Authorization"
    auth_val = f"Bearer {token}"
    if existing is not None:
        fid = str(existing["id"])
        req = urllib.request.Request(
            f"{DRIVE_UPLOAD_V3}/files/{fid}?uploadType=media&fields=id,name,size",
            data=raw,
            method="PATCH",
            headers={auth_key: auth_val, "Content-Type": mime_type},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            out = json.loads(resp.read().decode("utf-8"))
    else:
        boundary = f"foundry_part_{int(time.time() * 1000)}"
        meta_json = json.dumps({"name": name, "parents": [parent_id]}).encode("utf-8")
        body = (
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8")
            + meta_json
            + f"\r\n--{boundary}\r\nContent-Type: {mime_type}\r\n\r\n".encode("utf-8")
            + raw
            + f"\r\n--{boundary}--\r\n".encode("utf-8")
        )
        req = urllib.request.Request(
            f"{DRIVE_UPLOAD_V3}/files?uploadType=multipart&fields=id,name,size",
            data=body,
            method="POST",
            headers={auth_key: auth_val, "Content-Type": f"multipart/related; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            out = json.loads(resp.read().decode("utf-8"))
    return {
        "name": name,
        "bytes": len(raw),
        "sha256": _sha256_file(local_path),
        "uploaded_size": int(out.get("size", len(raw))),
    }


def _probe_sapien_a100_gpu_vectorized_throughput(
    venv_py: pathlib.Path, child_env: dict[str, str]
) -> dict[str, Any]:
    """Isolated probe benchmarking SAPIEN 3.0.3 GPU-PhysX vectorized simulation throughput on A100."""
    code = (
        "import json, time\n"
        "import gymnasium as gym\n"
        "import mani_skill.envs\n"
        "import torch\n"
        "out = {'cuda_device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}\n"
        "for env_id, n_envs in (('PegInsertionSide-v1', 32), ('PickCube-v1', 64)):\n"
        "    key = env_id.replace('-', '_').lower()\n"
        "    try:\n"
        "        t0 = time.perf_counter()\n"
        "        env = gym.make(env_id, num_envs=n_envs, sim_backend='gpu', obs_mode='state', control_mode='pd_joint_pos')\n"
        "        env.reset(seed=20000)\n"
        "        act = torch.zeros((n_envs, env.single_action_space.shape[0]), device='cuda', dtype=torch.float32)\n"
        "        for _ in range(40):\n"
        "            env.step(act)\n"
        "        torch.cuda.synchronize()\n"
        "        dt = max(1e-6, time.perf_counter() - t0)\n"
        "        env.close()\n"
        "        out[key] = {'gpu_physx_ok': True, 'num_envs': n_envs, 'total_steps': n_envs * 40, 'elapsed_s': round(dt, 4), 'vectorized_sps': round((n_envs * 40) / dt, 1)}\n"
        "    except Exception as exc:\n"
        "        out[key] = {'gpu_physx_ok': False, 'num_envs': n_envs, 'note': str(exc)[:220]}\n"
        "print('__GPU_VEC_PROBE__:' + json.dumps(out, sort_keys=True))\n"
    )
    proc = subprocess.run(
        [str(venv_py), "-c", code],
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=120,
        check=False,
    )
    for ln in reversed((proc.stdout or "").splitlines()):
        if "__GPU_VEC_PROBE__:" in ln:
            return json.loads(ln.split("__GPU_VEC_PROBE__:", 1)[1].strip())
    return {"probe_rc": int(proc.returncode), "note": (proc.stdout or "")[-240:]}


class _GeneralizedCohortSeedASTRewriter(ast.NodeTransformer):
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
    max_eval_steps: int = MAX_EVAL_STEPS_P23A,
) -> Any:
    w2a_path = repo_root / "scripts" / "phase20_wave2a_peg_blind_eval.py"
    tree = ast.parse(w2a_path.read_text(encoding="utf-8"), filename=str(w2a_path))
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_in_ms3_venv"]
    if not fn_nodes:
        raise RuntimeError(f"_run_in_ms3_venv not found in {w2a_path}")
    rewritten_fn = _GeneralizedCohortSeedASTRewriter(cohort_seeds).visit(copy.deepcopy(fn_nodes[0]))
    assert isinstance(rewritten_fn, ast.FunctionDef)
    ast.fix_missing_locations(rewritten_fn)

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="p23a_foundry_ms3_"))
    gen_py = tmp_dir / "_p23a_foundry_runner.py"
    gen_py.write_text("from __future__ import annotations\n\n" + ast.unparse(rewritten_fn) + "\n", encoding="utf-8")

    spec = importlib.util.spec_from_file_location("_p23a_foundry_runner", gen_py)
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


def _detect_spiral_enabled_23a(ctrl_obj: Any, init_kwargs: dict[str, Any] | None = None) -> bool:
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


def _detect_caller_arm_d_23a(st: dict[str, Any], *, spiral_ep_idx: int) -> bool:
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


def wrap_live_ibvs_for_foundry_23a(live_net: Any, runtime_state: dict[str, Any] | None = None) -> Any:
    import torch
    from stacks.jepa_lewm.phase21a_diff_force_critic import (
        ZeroLagHoverConsensusFilter21B,
        apply_zero_lag_hover_to_ibvs_output_21b,
    )
    from stacks.jepa_lewm.phase21a_wrist_hover_rescan import _extract_vec_np
    from stacks.visuo_wrench_jepa.phase22_a100_population_foundry import extract_wrist_rgb_from_live_ibvs_args_23a

    st = runtime_state if runtime_state is not None else _FOUNDRY_RUNTIME_STATE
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
            def _foundry_live_call(*f_args: Any, **f_kwargs: Any) -> Any:
                if st.get("in_live_wrap", False):
                    return fn(*f_args, **f_kwargs)
                st["in_live_wrap"] = True
                try:
                    c_dev = st.get("critic_device") or torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    wrist_112 = extract_wrist_rgb_from_live_ibvs_args_23a(f_args, f_kwargs, device=c_dev)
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

            return _foundry_live_call

        setattr(live_net, mname, _make_wrapped(orig_fn))
    return live_net


def _project_any_rl_action_foundry_23a(payload: Any, st: dict[str, Any]) -> Any:
    import torch
    from stacks.jepa_lewm.phase21a_wrist_hover_rescan import PRE_LATCH_RESIDUAL_GAIN_21A
    from stacks.visuo_wrench_jepa.phase22_a100_population_foundry import (
        DEFAULT_POPULATION_GENES_23A,
        project_candidate_d3b_d4b_rl_action_23a,
    )

    if payload is None:
        return None
    latched = bool(st.get("drop_in_latched", False)) or bool(st.get("phi_frozen", False))
    if isinstance(payload, tuple):
        if not payload:
            return payload
        return (_project_any_rl_action_foundry_23a(payload[0], st), *payload[1:])
    if isinstance(payload, dict):
        out_d = dict(payload)
        for k in ("action", "mu", "act"):
            if k in out_d and hasattr(out_d[k], "shape"):
                out_d[k] = _project_any_rl_action_foundry_23a(out_d[k], st)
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
    gene = st.get("active_gene") or DEFAULT_POPULATION_GENES_23A[0]

    if critic is not None or d4b_mapper is not None:
        st["critic_calls_evaluated"] = int(st.get("critic_calls_evaluated", 0)) + 1
        vec8, p_diag = project_candidate_d3b_d4b_rl_action_23a(
            raw_scaled,
            gene=gene,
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
        st["last_d4_pred_force_n"] = float(p_diag.get("d4_pred_force_n", st.get("last_f_lead_n", 0.0)))
        st["last_d4_hazard_prob"] = float(p_diag.get("d4_hazard_prob", 0.0))
    else:
        vec8 = np.zeros(8, dtype=np.float32) if latched else raw_scaled

    st["last_ppo_action_8"] = vec8.copy()
    reshaped = vec8.reshape(orig_shape)
    if is_torch:
        return torch.from_numpy(reshaped).to(device=payload.device, dtype=payload.dtype)
    return reshaped.astype(arr.dtype)


def wrap_residual_ppo_for_foundry_23a(ppo_ret: Any, runtime_state: dict[str, Any] | None = None) -> Any:
    st = runtime_state if runtime_state is not None else _FOUNDRY_RUNTIME_STATE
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
                    return _project_any_rl_action_foundry_23a(raw, st)
                finally:
                    st["in_ppo_wrap"] = False

            return _wrapped

        setattr(ppo_obj, mname, _make_ppo_wrap(orig_m))
    return (ppo_obj, *ppo_ret[1:]) if is_tup else ppo_obj


def make_foundry_controller_subclass_23a(
    base_cls: type,
    runtime_state: dict[str, Any] | None = None,
    *,
    dls_ik_fn: Any = None,
) -> type:
    """Build `FoundryPopulationZeroProprioController23A` subclassing `FeatherSpiralIBVSController19A`."""
    import torch
    from stacks.jepa_lewm.phase21a_diff_force_critic import (
        BORE_INSERT_STEP_M_21B,
        SPIRAL_WALL_PRELOAD_MAX_M_21B,
        ZeroLagHoverConsensusFilter21B,
        compute_adaptive_bore_insert_step_21b,
        compute_rcc_bore_seating_admittance_21b,
        compute_two_stage_spiral_radius_cap_21b,
    )
    from stacks.visuo_wrench_jepa.phase22_a100_population_foundry import (
        DEFAULT_POPULATION_GENES_23A,
        NonPrivilegedWristFTLeadEstimator23A,
        apply_incremental_pd_force_guardrail_23a,
        compute_chamfer_pure_moment_rcc_23a,
        compute_gene_bore_step_23a,
        compute_gene_spiral_preload_23a,
        pack_sapien_zero_proprio_contact_24d_23a,
    )

    st = runtime_state if runtime_state is not None else _FOUNDRY_RUNTIME_STATE

    class FoundryPopulationZeroProprioController23A(base_cls):  # type: ignore[misc, valid-type]
        """Arm C runs D3b-v6 reactive reference; Arm D runs active tournament candidate gene."""

        USES_PROPRIO = False
        USES_QVEL = False
        USES_TCP_POS = False
        USES_PRIVILEGED_BORE_POSE = False

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._hover_filter = ZeroLagHoverConsensusFilter21B()
            self._ft_estimator = NonPrivilegedWristFTLeadEstimator23A()
            self._ep_tick_count = 0
            self._spiral_ticks_elapsed = 0
            self._prev_bore_tcp_pos: np.ndarray | None = None
            self._prev_q_cmd_7: np.ndarray | None = None
            self._bore_stall_ticks = 0
            self._base_r_max = 0.0120
            self._base_frozen_preload = 0.0026
            self._last_info_spiral_active = False
            self._last_info_phi_frozen = False
            self._last_info_latched = False
            self._spiral_enabled = True
            self._is_arm_d = False
            super().__init__(*args, **kwargs)
            self._spiral_enabled = _detect_spiral_enabled_23a(self, kwargs)
            if hasattr(self, "cfg") and self.cfg is not None:
                self.cfg = copy.copy(self.cfg)
                self._base_r_max = float(getattr(self.cfg, "spiral_r_max_m", 0.0120))
                self._base_frozen_preload = float(getattr(self.cfg, "spiral_frozen_preload_m", 0.0026))
                self.cfg.bore_insert_step_m = BORE_INSERT_STEP_M_21B
            self._clear_episode_runtime_state()

        def _clear_episode_runtime_state(self) -> None:
            if len(st.get("cur_sapien_ep_stream", [])) >= 15:
                st["sapien_ep_streams"].append(list(st["cur_sapien_ep_stream"]))
            st["cur_sapien_ep_stream"] = []

            self._hover_filter.reset()
            self._ft_estimator.reset()
            self._ep_tick_count = 0
            self._spiral_ticks_elapsed = 0
            self._prev_bore_tcp_pos = None
            self._prev_q_cmd_7 = None
            self._bore_stall_ticks = 0
            self._last_info_spiral_active = False
            self._last_info_phi_frozen = False
            self._last_info_latched = False
            self._is_arm_d = (
                _detect_caller_arm_d_23a(st, spiral_ep_idx=int(st.get("spiral_episodes_started", 0)) + 1)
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
                self._is_arm_d = _detect_caller_arm_d_23a(
                    st, spiral_ep_idx=int(st["spiral_episodes_started"])
                )
                st["active_episode_is_arm_d"] = self._is_arm_d
            if bool(st.get("ppo_called_this_step", False)) or (kwargs.get("rl_action_8") is not None):
                self._is_arm_d = True
                st["active_episode_is_arm_d"] = True

            self._ep_tick_count += 1
            st["ep_ticks_since_d4b_vis"] = int(st.get("ep_ticks_since_d4b_vis", 0)) + 1
            gene = st.get("active_gene") or DEFAULT_POPULATION_GENES_23A[0]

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
                    c24_now = pack_sapien_zero_proprio_contact_24d_23a(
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

            mapper = st.get("d4b_mapper")
            if (
                coupled_closed_loop_active
                and mapper is not None
                and mapper._cached_z_vis is not None
                and (not bool(st.get("d4b_stepped_this_tick", False)))
            ):
                c_dev = st.get("critic_device") or torch.device("cuda" if torch.cuda.is_available() else "cpu")
                ib_now = np.asarray(st.get("last_ibvs_6d", np.zeros(6, dtype=np.float32)), dtype=np.float32).reshape(6)
                c24_np = pack_sapien_zero_proprio_contact_24d_23a(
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
                    step_size=gene.d4b_step_size,
                    num_iters=1,
                    return_metrics=True,
                )
                st["d4b_fast_50hz_steps"] = int(st.get("d4b_fast_50hz_steps", 0)) + 1
                st["last_d4_pred_force_n"] = float(m_d4.get("max_rollout_pred_force_after_n", f_lead_n))
                st["last_d4_hazard_prob"] = float(m_d4.get("max_rollout_hazard_prob_after", 0.0))

            if pre_spiral_contact and not pre_latched and hasattr(self, "cfg") and self.cfg is not None:
                self._spiral_ticks_elapsed += 1
                if self._spiral_enabled:
                    if coupled_closed_loop_active:
                        if self._spiral_ticks_elapsed <= int(gene.spiral_expand_after_ticks):
                            new_r_max = float(self._base_r_max)
                        else:
                            frac_r = min(
                                1.0, float(self._spiral_ticks_elapsed - int(gene.spiral_expand_after_ticks)) / 26.0
                            )
                            new_r_max = float(
                                self._base_r_max + frac_r * (float(gene.spiral_outer_r_max_m) - float(self._base_r_max))
                            )
                        self.cfg.spiral_r_max_m = new_r_max
                        st["max_spiral_r_max_mm"] = max(float(st.get("max_spiral_r_max_mm", 12.0)), new_r_max * 1000.0)

                        preload_m = (
                            float(gene.spiral_preload_max_m)
                            if pre_frozen
                            else compute_gene_spiral_preload_23a(
                                w6_tared,
                                gene=gene,
                                f_lead_n=f_lead_n,
                                d4_pred_force_n=float(st.get("last_d4_pred_force_n", 0.0)),
                            )
                        )
                        self.cfg.spiral_axial_preload_m = preload_m
                        st["max_commanded_preload_mm"] = max(
                            float(st.get("max_commanded_preload_mm", 0.0)), preload_m * 1000.0
                        )
                        if preload_m < float(gene.spiral_preload_max_m) - 1e-5:
                            st["preload_throttled_ticks"] = int(st.get("preload_throttled_ticks", 0)) + 1
                    else:
                        self.cfg.spiral_r_max_m = compute_two_stage_spiral_radius_cap_21b(
                            self._spiral_ticks_elapsed, inner_r_max_m=self._base_r_max, expand_after_ticks=34
                        )
                        self.cfg.spiral_axial_preload_m = SPIRAL_WALL_PRELOAD_MAX_M_21B

            if pre_latched and hasattr(self, "cfg") and self.cfg is not None:
                if coupled_closed_loop_active:
                    step_m = compute_gene_bore_step_23a(
                        w6_tared,
                        gene=gene,
                        f_lead_n=f_lead_n,
                        d4_pred_force_n=float(st.get("last_d4_pred_force_n", 0.0)),
                        stall_ticks=self._bore_stall_ticks,
                    )
                    self.cfg.bore_insert_step_m = step_m
                    if step_m < float(gene.bore_free_step_m) - 1e-5:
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
                kwargs["rl_action_8"] = _project_any_rl_action_foundry_23a(kwargs["rl_action_8"], st)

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

            if (
                coupled_closed_loop_active
                and bool(gene.enable_chamfer_rcc)
                and post_spiral_contact
                and (not post_latched)
                and dls_ik_fn is not None
                and "jacobian_world_6x7" in kwargs
                and "aligned_insert_dir_world" in kwargs
                and "act_low" in kwargs
                and "act_high" in kwargs
            ):
                dp_ch, dr_ch = compute_chamfer_pure_moment_rcc_23a(w6_tared, kwargs["aligned_insert_dir_world"])
                if float(np.linalg.norm(dr_ch)) > 1e-6:
                    dq_ch = dls_ik_fn(
                        kwargs["jacobian_world_6x7"],
                        dp_ch,
                        dr_ch,
                        damping=0.075,
                        max_pos_step_m=0.0010,
                        max_rot_step_rad=0.0038,
                        max_dq_rad=0.010,
                    )
                    act_ch = np.asarray(act, dtype=np.float32).copy()
                    act_ch[:7] = np.clip(
                        act_ch[:7] + np.asarray(dq_ch, dtype=np.float32)[:7],
                        np.asarray(kwargs["act_low"], dtype=np.float32)[:7],
                        np.asarray(kwargs["act_high"], dtype=np.float32)[:7],
                    )
                    act = act_ch
                    st["chamfer_moment_rcc_ticks"] = int(st.get("chamfer_moment_rcc_ticks", 0)) + 1

            if (
                post_latched
                and dls_ik_fn is not None
                and "noisy_w6" in kwargs
                and "jacobian_world_6x7" in kwargs
                and "aligned_insert_dir_world" in kwargs
                and "act_low" in kwargs
                and "act_high" in kwargs
            ):
                w_for_bore = w6_tared if (coupled_closed_loop_active and bool(gene.enable_full_bore_rcc)) else kwargs["noisy_w6"]
                dp_adm, dr_adm, stalled = compute_rcc_bore_seating_admittance_21b(
                    w_for_bore,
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
                        damping=0.075,
                        max_pos_step_m=0.0032,
                        max_rot_step_rad=0.0110,
                        max_dq_rad=0.020,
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

            if (
                coupled_closed_loop_active
                and dls_ik_fn is not None
                and "jacobian_world_6x7" in kwargs
                and kwargs["jacobian_world_6x7"] is not None
                and "act_low" in kwargs
                and "act_high" in kwargs
            ):
                act, g_diag = apply_incremental_pd_force_guardrail_23a(
                    act,
                    prev_q_cmd_7=self._prev_q_cmd_7,
                    jacobian_world_6x7=kwargs["jacobian_world_6x7"],
                    w6_tared=w6_tared,
                    f_lead_n=f_lead_n,
                    tcp_pos=cur_tcp,
                    aligned_insert_dir_world=kwargs.get("aligned_insert_dir_world"),
                    act_low=kwargs["act_low"],
                    act_high=kwargs["act_high"],
                    fsm_state_str=post_st,
                    dls_ik_fn=dls_ik_fn,
                    gene=gene,
                    d4_pred_force_n=float(st.get("last_d4_pred_force_n", 0.0)),
                )
                if g_diag["table_paced"]:
                    st["guardrail_table_paced_ticks"] = int(st.get("guardrail_table_paced_ticks", 0)) + 1
                if g_diag["step_paced"]:
                    st["guardrail_step_paced_ticks"] = int(st.get("guardrail_step_paced_ticks", 0)) + 1
                if g_diag["reaction_relieved"]:
                    st["guardrail_reaction_relieved_ticks"] = int(st.get("guardrail_reaction_relieved_ticks", 0)) + 1

            self._prev_q_cmd_7 = np.asarray(act, dtype=np.float64).reshape(-1)[:7].copy()
            return act, info

    return FoundryPopulationZeroProprioController23A


def _try_load_cached_contact_bank_from_drive(
    w2a_mod: Any,
    token: str,
    drive_root: str,
    bank_dir: pathlib.Path,
    *,
    expected_schema: str,
    min_sapien_seeds: int,
    min_mj_critic_seeds: int,
) -> dict[str, Any] | None:
    try:
        folder = w2a_mod._drive_resolve_path(token, [drive_root, *CONTACT_BANK_SUBDIR_PARTS], expect_folder=True)
        man_item = _drive_find_optional(w2a_mod, token, str(folder["id"]), "contact_bank_manifest.sha256.json", is_folder=False)
        if man_item is None:
            return None
        man_local = bank_dir / "contact_bank_manifest.sha256.json"
        w2a_mod._drive_download_file(token, str(man_item["id"]), man_local, timeout_s=60)
        manifest = json.loads(man_local.read_text(encoding="utf-8"))
        if manifest.get("schema") != expected_schema:
            return None
        if int(manifest.get("sapien_seed_count", 0)) < int(min_sapien_seeds):
            return None
        if int(manifest.get("mujoco_critic_seed_count", 0)) < int(min_mj_critic_seeds):
            return None

        files_map = manifest.get("files", {})
        for fname in (
            "mujoco_critic_bank.npz",
            "mujoco_egl_master_l8_h5.npz",
            "sapien_vulkan_master_l8_h5.npz",
            "meta_stats_q01_q99.json",
        ):
            finfo = files_map.get(fname)
            if not isinstance(finfo, dict) or not finfo.get("sha256"):
                return None
            item = _drive_find_optional(w2a_mod, token, str(folder["id"]), fname, is_folder=False)
            if item is None:
                return None
            w2a_mod._drive_download_file(token, str(item["id"]), bank_dir / fname, str(finfo["sha256"]), timeout_s=300)
        manifest["drive_cache_hit"] = True
        return manifest
    except Exception as exc:
        print(f"[p23a_foundry:cache] Drive contact bank cache miss/skip: {exc}", flush=True)
        return None


def _upload_contact_bank_to_drive(
    w2a_mod: Any,
    token: str,
    drive_root: str,
    bank_dir: pathlib.Path,
    *,
    schema: str,
    sapien_seed_count: int,
    mujoco_critic_seed_count: int,
    mujoco_egl_seed_count: int,
) -> dict[str, Any]:
    folder_id = _drive_ensure_subpath(w2a_mod, token, [drive_root, *CONTACT_BANK_SUBDIR_PARTS])
    uploaded_files: dict[str, Any] = {}
    for fname, mtype in (
        ("mujoco_critic_bank.npz", "application/octet-stream"),
        ("mujoco_egl_master_l8_h5.npz", "application/octet-stream"),
        ("sapien_vulkan_master_l8_h5.npz", "application/octet-stream"),
        ("meta_stats_q01_q99.json", "application/json"),
    ):
        uploaded_files[fname] = _drive_put_file(w2a_mod, token, folder_id, fname, bank_dir / fname, mime_type=mtype)

    manifest = {
        "schema": schema,
        "drive_subpath": "/".join([drive_root, *CONTACT_BANK_SUBDIR_PARTS]),
        "sapien_seed_count": int(sapien_seed_count),
        "mujoco_critic_seed_count": int(mujoco_critic_seed_count),
        "mujoco_egl_seed_count": int(mujoco_egl_seed_count),
        "synthetic_transitions": 0,
        "files": uploaded_files,
        "created_at_unix": round(time.time(), 3),
    }
    man_path = bank_dir / "contact_bank_manifest.sha256.json"
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    man_up = _drive_put_file(
        w2a_mod, token, folder_id, "contact_bank_manifest.sha256.json", man_path, mime_type="application/json"
    )
    manifest["manifest_sha256"] = man_up["sha256"]
    manifest["drive_cache_hit"] = False
    return manifest


def _bootstrap_parent() -> int:
    assert PRE_UNASSIGN_DRAIN_S >= 35.0
    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")
    cu_budget = float(os.environ.get("EMBODIED_CU_BUDGET_LIMIT", "12.0") or "12.0")
    max_wall_s = int(float(os.environ.get("EMBODIED_MAX_WALL_S", "17100") or "17100"))

    work_dir = pathlib.Path("/tmp/phase23_a100_foundry_work")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    bank_dir = work_dir / "contact_bank"
    bank_dir.mkdir(parents=True, exist_ok=True)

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
    from stacks.jepa_lewm.phase21_seed_vault import (  # noqa: E402
        VAL_SEEDS_P21A_ACTIVE24,
        assert_phase21_seed_vault_integrity,
        guard_phase21_eval_seeds,
    )
    from stacks.jepa_lewm.phase21a_diff_force_critic import (  # noqa: E402
        VAL_SEEDS_P21A_HOLDOUT24,
        harvest_real_physics_force_critic_dataset_21b,
    )
    from stacks.visuo_wrench_jepa.phase22_a100_population_foundry import (  # noqa: E402
        CONTACT_BANK_SCHEMA_VERSION_23A,
        harvest_real_mujoco_egl_master_bank_23a,
        resolve_foundry_scale_from_cu_budget,
    )

    token = w2a._load_drive_token()
    scale = resolve_foundry_scale_from_cu_budget(cu_budget_limit=cu_budget, max_wall_s=max_wall_s)
    assert_phase21_seed_vault_integrity(pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S)
    guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")
    guard_phase21_eval_seeds(VAL_SEEDS_P21A_HOLDOUT24, mode="val_a")
    guard_phase21_eval_seeds(scale.mujoco_critic_seeds, mode="train_p21a")
    guard_phase21_eval_seeds(scale.mujoco_egl_p21a_seeds, mode="train_p21a")
    guard_phase21_eval_seeds(scale.mujoco_egl_p22_seeds, mode="train_p22")
    guard_phase21_eval_seeds(scale.sapien_bank_seeds, mode="train_p21a")
    guard_phase21_eval_seeds(scale.tournament_round1_seeds, mode="train_p21a")
    guard_phase21_eval_seeds(scale.tournament_round2_seeds, mode="train_p21a")

    gfx = w2a._ensure_scratch_and_vulkan_egl()
    gl_backend = _configure_egl_env()

    cached_manifest = _try_load_cached_contact_bank_from_drive(
        w2a,
        token,
        drive_root,
        bank_dir,
        expected_schema=CONTACT_BANK_SCHEMA_VERSION_23A,
        min_sapien_seeds=len(scale.sapien_bank_seeds),
        min_mj_critic_seeds=len(scale.mujoco_critic_seeds),
    )

    if cached_manifest is None:
        try:
            import mujoco  # type: ignore[import-not-found]
        except ImportError:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "mujoco==3.11.0"], check=True)
            import mujoco  # type: ignore[import-not-found]

        mj_critic, mj_critic_meta = harvest_real_physics_force_critic_dataset_21b(
            mujoco, seeds=scale.mujoco_critic_seeds, steps_per_seed=18
        )
        np.savez_compressed(
            bank_dir / "mujoco_critic_bank.npz",
            state_16d=mj_critic["state_16d"],
            action_8d=mj_critic["action_8d"],
            target_force_n=mj_critic["target_force_n"],
            target_jam=mj_critic["target_jam"],
            meta_json=np.array(json.dumps(mj_critic_meta)),
        )

        mj_egl_master, mj_egl_meta = harvest_real_mujoco_egl_master_bank_23a(
            mujoco,
            seeds_p21a=scale.mujoco_egl_p21a_seeds,
            seeds_p22=scale.mujoco_egl_p22_seeds,
        )
        mj_egl_meta["gl_backend"] = gl_backend
        np.savez_compressed(
            bank_dir / "mujoco_egl_master_l8_h5.npz",
            rgb0=mj_egl_master["rgb0"],
            hist_blc=mj_egl_master["hist_blc"],
            acts_bhd=mj_egl_master["acts_bhd"],
            rgb_seq=mj_egl_master["rgb_seq"],
            wrench_seq=mj_egl_master["wrench_seq"],
            jam_seq=mj_egl_master["jam_seq"],
            meta_json=np.array(json.dumps(mj_egl_meta)),
        )
        print(
            f"[p23a_foundry:mj_bank] Harvested {mj_critic_meta['real_mujoco_transitions']} real MuJoCo critic rows & "
            f"{mj_egl_meta['mujoco_egl_trajectories']} master (L=8,H=5) EGL visual-contact sequences.",
            flush=True,
        )
    else:
        print(
            f"[p23a_foundry:cache_hit] Verified cached Drive contact bank ({cached_manifest.get('manifest_sha256', '')[:12]}...)",
            flush=True,
        )

    venv_py = w2a._restore_ms3_env_pack(token, drive_root)

    dino_folder = w2a._drive_resolve_path(token, [drive_root, "weights", "dinov2-small"], expect_folder=True)
    dino_dir = SCRATCH_ROOT / "hf_cache" / "dinov2-small"
    dino_dir.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in w2a.EXPECTED_DINOV2_SHAS.items():
        item = w2a._drive_find_child(token, dino_folder["id"], fname, is_folder=False)
        w2a._drive_download_file(token, item["id"], dino_dir / fname, exp_sha, timeout_s=300)

    p19a_folder = w2a._drive_resolve_path(token, [drive_root, "runs", "phase19_a"], expect_folder=True)
    ckpt_dir = work_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for fname, exp_sha in w2a.FROZEN_P19A_CKPT_SHAS.items():
        item = w2a._drive_find_child(token, p19a_folder["id"], fname, is_folder=False)
        w2a._drive_download_file(token, item["id"], ckpt_dir / fname, exp_sha, timeout_s=300)

    child_env = w2a._sanitize_ld_library_path(os.environ.copy())
    child_env["MPLBACKEND"] = "Agg"
    child_env["PYTHONUNBUFFERED"] = "1"
    child_env["HF_HOME"] = str(SCRATCH_ROOT / "hf_cache")
    if gfx.get("vk_icd_path"):
        child_env["VK_ICD_FILENAMES"] = str(gfx["vk_icd_path"])
    if gfx.get("egl_icd_path"):
        child_env["__EGL_VENDOR_LIBRARY_FILENAMES"] = str(gfx["egl_icd_path"])

    gpu_vec_probe = _probe_sapien_a100_gpu_vectorized_throughput(venv_py, child_env)
    (work_dir / "gpu_vec_probe.json").write_text(json.dumps(gpu_vec_probe, indent=2), encoding="utf-8")
    if cached_manifest is not None:
        (work_dir / "cached_bank_manifest.json").write_text(json.dumps(cached_manifest, indent=2), encoding="utf-8")

    worker_script = repo_root / "scripts" / "phase22_a100_sapien_foundry_tournament.py"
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
            "--bank-dir",
            str(bank_dir),
            "--work-dir",
            str(work_dir),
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


def _reset_foundry_telemetry_counters(st: dict[str, Any]) -> None:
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
        "guardrail_step_paced_ticks",
        "guardrail_reaction_relieved_ticks",
    ):
        st[cnt_key] = 0
    st["max_commanded_preload_mm"] = 0.0
    st["max_spiral_r_max_mm"] = 12.0


def _run_in_ms3_venv(
    repo_root: pathlib.Path,
    ckpt_dir: pathlib.Path,
    dinov2_dir: pathlib.Path,
    bank_dir: pathlib.Path,
    work_dir: pathlib.Path,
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
    )
    from stacks.visuo_wrench_jepa.phase22_ac_jepa_core import VisuoWrenchVisualEncoder22  # noqa: E402
    from stacks.visuo_wrench_jepa.phase22_a100_population_foundry import (  # noqa: E402
        CONTACT_BANK_SCHEMA_VERSION_23A,
        DEFAULT_POPULATION_GENES_23A,
        USES_PRIVILEGED_BORE_POSE_23A,
        USES_PROPRIO_23A,
        USES_QVEL_23A,
        USES_TCP_POS_IN_VISION_23A,
        audit_foundry_champion_val_a_23a,
        build_sapien_master_sliding_windows_23a,
        compute_contact_bank_quantile_stats_23a,
        resolve_foundry_scale_from_cu_budget,
        score_sapien_tournament_arm_23a,
        train_population_candidates_a100_23a,
    )

    _ = p13a.assert_non_privileged_obs
    cu_budget = float(os.environ.get("EMBODIED_CU_BUDGET_LIMIT", "12.0") or "12.0")
    max_wall_s = int(float(os.environ.get("EMBODIED_MAX_WALL_S", "17100") or "17100"))
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")
    scale = resolve_foundry_scale_from_cu_budget(cu_budget_limit=cu_budget, max_wall_s=max_wall_s)

    fsm_sha = _sha256_file(repo_root / "stacks" / "stack_b" / "safety_fsm.py")
    vault_integrity = assert_phase21_seed_vault_integrity(
        pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S, safety_fsm_sha256=fsm_sha
    )
    val_guard = guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")
    holdout_guard = guard_phase21_eval_seeds(VAL_SEEDS_P21A_HOLDOUT24, mode="val_a")
    sap_bank_guard = guard_phase21_eval_seeds(scale.sapien_bank_seeds, mode="train_p21a")
    r1_guard = guard_phase21_eval_seeds(scale.tournament_round1_seeds, mode="train_p21a")
    r2_guard = guard_phase21_eval_seeds(scale.tournament_round2_seeds, mode="train_p21a")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required inside emb-ms3-cu124 for A100 population foundry.")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    c_dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    _FOUNDRY_RUNTIME_STATE["critic_device"] = c_dev

    w2a.BLIND_SEEDS_P20_WAVE2A = VAL_SEEDS_P21A_ACTIVE24
    w2a.MAX_EVAL_STEPS_W2A = MAX_EVAL_STEPS_P23A

    def _p23a_firewall_adapter(*args: Any, **kwargs: Any) -> dict[str, Any]:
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
            "phase21_guard": g,
        }

    p19a.assert_phase19a_seed_firewall = _p23a_firewall_adapter
    p20_fw_mod.assert_phase20_seed_firewall = _p23a_firewall_adapter

    orig_build_live = p19a.build_live_peg_to_hole_ibvs_19a
    orig_build_ppo = p18a.build_peg_ibvs_residual_ppo_18a
    BaseControllerCls = p19a.FeatherSpiralIBVSController19A

    p19a.build_live_peg_to_hole_ibvs_19a = lambda *a, **kw: wrap_live_ibvs_for_foundry_23a(
        orig_build_live(*a, **kw), _FOUNDRY_RUNTIME_STATE
    )
    p18a.build_peg_ibvs_residual_ppo_18a = lambda *a, **kw: wrap_residual_ppo_for_foundry_23a(
        orig_build_ppo(*a, **kw), _FOUNDRY_RUNTIME_STATE
    )
    p19a.FeatherSpiralIBVSController19A = make_foundry_controller_subclass_23a(
        BaseControllerCls, _FOUNDRY_RUNTIME_STATE, dls_ik_fn=p14a.damped_least_squares_ik_step
    )

    def _invoke_ms3_cohort(seeds_tuple: tuple[int, ...], *, max_steps: int) -> tuple[int, dict[str, Any]]:
        _FOUNDRY_RUNTIME_STATE["cohort_size"] = len(seeds_tuple)
        _FOUNDRY_RUNTIME_STATE["spiral_episodes_started"] = 0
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
            if len(_FOUNDRY_RUNTIME_STATE.get("cur_sapien_ep_stream", [])) >= 15:
                _FOUNDRY_RUNTIME_STATE["sapien_ep_streams"].append(list(_FOUNDRY_RUNTIME_STATE["cur_sapien_ep_stream"]))
            _FOUNDRY_RUNTIME_STATE["cur_sapien_ep_stream"] = []
            import gc

            gc.collect()
            torch.cuda.empty_cache()

        rep: dict[str, Any] = {}
        for ln in reversed(cap.getvalue().splitlines()):
            if "__SMOKE_REPORT_JSON__:" in ln:
                rep = json.loads(ln.split("__SMOKE_REPORT_JSON__:", 1)[1].strip())
                break
        if not rep:
            raise RuntimeError("Underlying MS3 runner did not emit __SMOKE_REPORT_JSON__ payload.")
        return r_code, rep

    cached_man_file = work_dir / "cached_bank_manifest.json"
    sap_npz_path = bank_dir / "sapien_vulkan_master_l8_h5.npz"
    if cached_man_file.is_file() and sap_npz_path.is_file():
        contact_bank_manifest = json.loads(cached_man_file.read_text(encoding="utf-8"))
    else:
        _FOUNDRY_RUNTIME_STATE["harvest_sapien_transitions"] = True
        _FOUNDRY_RUNTIME_STATE["force_critic"] = None
        _FOUNDRY_RUNTIME_STATE["d4b_mapper"] = None
        _invoke_ms3_cohort(scale.sapien_bank_seeds, max_steps=SAPIEN_HARVEST_STEPS_P23A)
        _FOUNDRY_RUNTIME_STATE["harvest_sapien_transitions"] = False

        sapien_rows = list(_FOUNDRY_RUNTIME_STATE["sapien_harvest_rows"])
        sapien_streams = list(_FOUNDRY_RUNTIME_STATE["sapien_ep_streams"])
        if not sapien_rows:
            raise RuntimeError("Failed to harvest real post-grasp SAPIEN 3.0.3 transitions.")
        sap_master = build_sapien_master_sliding_windows_23a(sapien_streams)
        if not sap_master or int(sap_master["rgb0"].shape[0]) < 16:
            raise RuntimeError("Insufficient live SAPIEN panda_wristcam (L=8, H=5) windows harvested.")

        sap_s16 = np.stack([r[0] for r in sapien_rows], axis=0).astype(np.float32)
        sap_a8 = np.stack([r[1] for r in sapien_rows], axis=0).astype(np.float32)
        sap_f = np.asarray([r[2] for r in sapien_rows], dtype=np.float32)
        sap_j = np.asarray([r[3] for r in sapien_rows], dtype=np.float32)
        np.savez_compressed(
            sap_npz_path,
            rgb0=sap_master["rgb0"],
            hist_blc=sap_master["hist_blc"],
            acts_bhd=sap_master["acts_bhd"],
            rgb_seq=sap_master["rgb_seq"],
            wrench_seq=sap_master["wrench_seq"],
            jam_seq=sap_master["jam_seq"],
            ep_idx=sap_master["ep_idx"],
            critic_state_16d=sap_s16,
            critic_action_8d=sap_a8,
            critic_target_force_n=sap_f,
            critic_target_jam=sap_j,
        )

        mj_c_tmp = np.load(bank_dir / "mujoco_critic_bank.npz", allow_pickle=False)
        mj_e_tmp = np.load(bank_dir / "mujoco_egl_master_l8_h5.npz", allow_pickle=False)
        merged_tmp_master = {
            k: np.concatenate([mj_e_tmp[k], sap_master[k]], axis=0)
            for k in ("rgb0", "hist_blc", "acts_bhd", "rgb_seq", "wrench_seq", "jam_seq")
        }
        merged_tmp_critic = {
            "target_force_n": np.concatenate([mj_c_tmp["target_force_n"], sap_f], axis=0),
        }
        q_stats = compute_contact_bank_quantile_stats_23a(merged_tmp_master, merged_tmp_critic)
        (bank_dir / "meta_stats_q01_q99.json").write_text(
            json.dumps(q_stats, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        token = w2a._load_drive_token()
        contact_bank_manifest = _upload_contact_bank_to_drive(
            w2a,
            token,
            drive_root,
            bank_dir,
            schema=CONTACT_BANK_SCHEMA_VERSION_23A,
            sapien_seed_count=len(scale.sapien_bank_seeds),
            mujoco_critic_seed_count=len(scale.mujoco_critic_seeds),
            mujoco_egl_seed_count=len(scale.mujoco_egl_p21a_seeds) + len(scale.mujoco_egl_p22_seeds),
        )
        print(
            f"[p23a_foundry:drive_sync] Uploaded SHA-256 verified Contact Bank to Drive "
            f"({contact_bank_manifest['manifest_sha256'][:12]}...)",
            flush=True,
        )

    mj_critic_npz = np.load(bank_dir / "mujoco_critic_bank.npz", allow_pickle=False)
    mj_egl_npz = np.load(bank_dir / "mujoco_egl_master_l8_h5.npz", allow_pickle=False)
    sap_bank_npz = np.load(sap_npz_path, allow_pickle=False)
    meta_stats_q01_q99 = json.loads((bank_dir / "meta_stats_q01_q99.json").read_text(encoding="utf-8"))

    merged_critic_ds = {
        "state_16d": np.concatenate([mj_critic_npz["state_16d"], sap_bank_npz["critic_state_16d"]], axis=0).astype(
            np.float32
        ),
        "action_8d": np.concatenate([mj_critic_npz["action_8d"], sap_bank_npz["critic_action_8d"]], axis=0).astype(
            np.float32
        ),
        "target_force_n": np.concatenate(
            [mj_critic_npz["target_force_n"], sap_bank_npz["critic_target_force_n"]], axis=0
        ).astype(np.float32),
        "target_jam": np.concatenate([mj_critic_npz["target_jam"], sap_bank_npz["critic_target_jam"]], axis=0).astype(
            np.float32
        ),
    }

    n_sap_win = int(sap_bank_npz["rgb0"].shape[0])
    n_val_sap = max(16, int(round(0.22 * n_sap_win)))
    n_trn_sap = max(8, n_sap_win - n_val_sap)

    train_master_ds = {
        k: np.concatenate([mj_egl_npz[k], sap_bank_npz[k][:n_trn_sap]], axis=0).astype(np.float32)
        for k in ("rgb0", "hist_blc", "acts_bhd", "rgb_seq", "wrench_seq", "jam_seq")
    }
    val_sapien_master_ds = {
        k: np.asarray(sap_bank_npz[k][n_trn_sap:], dtype=np.float32)
        for k in ("rgb0", "hist_blc", "acts_bhd", "rgb_seq", "wrench_seq", "jam_seq")
    }

    t_pop0 = time.perf_counter()
    population_bundles, r1_candidate_ids = train_population_candidates_a100_23a(
        DEFAULT_POPULATION_GENES_23A,
        train_master_ds=train_master_ds,
        val_sapien_master_ds=val_sapien_master_ds,
        critic_ds=merged_critic_ds,
        device=c_dev,
        acjepa_steps=scale.acjepa_train_steps,
        acjepa_batch_size=scale.acjepa_batch_size,
        critic_steps=scale.critic_train_steps,
        top_m_for_live_round1=scale.tournament_round1_top_m,
    )
    pop_train_wall_s = round(time.perf_counter() - t_pop0, 3)
    bundle_by_id = {str(b["candidate_id"]): b for b in population_bundles}
    print(
        f"[p23a_foundry:pop_train] Trained K={len(population_bundles)} [15M,25M] AC-JEPA + Force-Critic members "
        f"on {gpu_name} in {pop_train_wall_s}s | Round-1 qualifiers: {r1_candidate_ids}",
        flush=True,
    )

    round1_leaderboard: list[dict[str, Any]] = []
    for cid in r1_candidate_ids:
        b = bundle_by_id[cid]
        _FOUNDRY_RUNTIME_STATE["active_gene"] = b["gene"]
        _FOUNDRY_RUNTIME_STATE["force_critic"] = b["critic"]
        _FOUNDRY_RUNTIME_STATE["d4b_mapper"] = b["mapper"]
        _rc_r1, rep_r1 = _invoke_ms3_cohort(scale.tournament_round1_seeds, max_steps=scale.tournament_round1_steps)
        arms_r1 = rep_r1.get("arms", {})
        sc_r1 = score_sapien_tournament_arm_23a(
            arms_r1.get("p19_live_dual_ibvs_feather_spiral_rl", {}),
            arm_c_report=arms_r1.get("p19_live_dual_ibvs_feather_spiral", {}),
        )
        sc_r1["candidate_id"] = cid
        sc_r1["family_tag"] = b["gene"].family_tag
        sc_r1["history_len_l"] = b["gene"].history_len_l
        sc_r1["horizon_h"] = b["gene"].horizon_h
        round1_leaderboard.append(sc_r1)
        print(f"[p23a_foundry:round1] {cid} -> SR={sc_r1['sr_pct']}% P95={sc_r1['p95_peak_force_n']}N fit={sc_r1['composite_fitness']}", flush=True)

    round1_leaderboard.sort(key=lambda x: float(x["composite_fitness"]), reverse=True)
    r2_finalist_ids = [str(x["candidate_id"]) for x in round1_leaderboard[: scale.tournament_round2_top_m]]

    round2_leaderboard: list[dict[str, Any]] = []
    elapsed_before_r2 = time.monotonic() - t0
    if elapsed_before_r2 <= float(scale.round2_wall_guard_s):
        for cid in r2_finalist_ids:
            b = bundle_by_id[cid]
            _FOUNDRY_RUNTIME_STATE["active_gene"] = b["gene"]
            _FOUNDRY_RUNTIME_STATE["force_critic"] = b["critic"]
            _FOUNDRY_RUNTIME_STATE["d4b_mapper"] = b["mapper"]
            _rc_r2, rep_r2 = _invoke_ms3_cohort(scale.tournament_round2_seeds, max_steps=scale.tournament_round2_steps)
            arms_r2 = rep_r2.get("arms", {})
            sc_r2 = score_sapien_tournament_arm_23a(
                arms_r2.get("p19_live_dual_ibvs_feather_spiral_rl", {}),
                arm_c_report=arms_r2.get("p19_live_dual_ibvs_feather_spiral", {}),
            )
            r1_fit = next(float(x["composite_fitness"]) for x in round1_leaderboard if x["candidate_id"] == cid)
            sc_r2["candidate_id"] = cid
            sc_r2["round1_fitness"] = r1_fit
            sc_r2["combined_tournament_fitness"] = round(0.40 * r1_fit + 0.60 * float(sc_r2["composite_fitness"]), 3)
            round2_leaderboard.append(sc_r2)
            print(
                f"[p23a_foundry:round2] {cid} -> SR={sc_r2['sr_pct']}% P95={sc_r2['p95_peak_force_n']}N "
                f"combined_fit={sc_r2['combined_tournament_fitness']}",
                flush=True,
            )
        round2_leaderboard.sort(key=lambda x: float(x["combined_tournament_fitness"]), reverse=True)
        champion_id = str(round2_leaderboard[0]["candidate_id"])
        round2_executed = True
    else:
        champion_id = str(round1_leaderboard[0]["candidate_id"])
        round2_executed = False
        print(
            f"[p23a_foundry:wall_guard] Elapsed {elapsed_before_r2:.1f}s > {scale.round2_wall_guard_s:.1f}s; "
            f"promoting Round-1 leader {champion_id} directly to val_a.",
            flush=True,
        )

    champion_bundle = bundle_by_id[champion_id]
    _reset_foundry_telemetry_counters(_FOUNDRY_RUNTIME_STATE)
    _FOUNDRY_RUNTIME_STATE["active_gene"] = champion_bundle["gene"]
    _FOUNDRY_RUNTIME_STATE["force_critic"] = champion_bundle["critic"]
    _FOUNDRY_RUNTIME_STATE["d4b_mapper"] = champion_bundle["mapper"]

    rc_act, active_report = _invoke_ms3_cohort(VAL_SEEDS_P21A_ACTIVE24, max_steps=MAX_EVAL_STEPS_P23A)
    rc_hld, holdout_report = _invoke_ms3_cohort(VAL_SEEDS_P21A_HOLDOUT24, max_steps=MAX_EVAL_STEPS_P23A)

    arms_act = active_report.get("arms", {})
    act_arm_c = arms_act.get("p19_live_dual_ibvs_feather_spiral", {})
    act_arm_d = arms_act.get("p19_live_dual_ibvs_feather_spiral_rl", {})
    arms_hld = holdout_report.get("arms", {})
    hld_arm_c = arms_hld.get("p19_live_dual_ibvs_feather_spiral", {})
    hld_arm_d = arms_hld.get("p19_live_dual_ibvs_feather_spiral_rl", {})

    champion_audit = audit_foundry_champion_val_a_23a(
        act_arm_c,
        act_arm_d,
        hld_arm_c,
        hld_arm_d,
        champion_metrics=champion_bundle["metrics"],
    )

    zero_shortcut_ok = bool(
        USES_PROPRIO_23A is False
        and USES_QVEL_23A is False
        and USES_TCP_POS_IN_VISION_23A is False
        and USES_PRIVILEGED_BORE_POSE_23A is False
        and ZeroLagHoverConsensusFilter21B.USES_PROPRIO is False
        and VisuoWrenchVisualEncoder22.USES_PROPRIO is False
    )

    d4b_10hz_updates = int(_FOUNDRY_RUNTIME_STATE["d4b_slow_10hz_updates"])
    d4b_50hz_steps = int(_FOUNDRY_RUNTIME_STATE["d4b_fast_50hz_steps"])
    critic_evals = int(_FOUNDRY_RUNTIME_STATE["critic_calls_evaluated"])

    gpu_vec_probe: dict[str, Any] = {}
    probe_file = work_dir / "gpu_vec_probe.json"
    if probe_file.is_file():
        gpu_vec_probe = json.loads(probe_file.read_text(encoding="utf-8"))

    gate_ok = bool(
        rc_act == 0
        and rc_hld == 0
        and fsm_sha == FROZEN_SAFETY_FSM_SHA256
        and zero_shortcut_ok
        and d4b_10hz_updates > 0
        and d4b_50hz_steps > 0
        and critic_evals > 0
        and champion_audit["foundry_tournament_gate_pass"]
    )

    final_report = dict(active_report)
    final_report.update(
        {
            "phase": "phase23_a100_sapien_contact_bank_k8_population_tournament_val_a",
            "gate_ok": gate_ok,
            "gpu_device_name": gpu_name,
            "foundry_scale_tier": scale.tier_label,
            "cu_budget_limit": cu_budget,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "safety_fsm_sha256": fsm_sha,
            "pre_unassign_drain_s": PRE_UNASSIGN_DRAIN_S,
            "uses_privileged_bore_pose": False,
            "uses_proprio_or_qvel_in_vision": False,
            "seed_vault_integrity": vault_integrity,
            "seed_guards": {
                "val_active24": val_guard,
                "val_holdout24": holdout_guard,
                "sapien_contact_bank": sap_bank_guard,
                "tournament_round1": r1_guard,
                "tournament_round2": r2_guard,
            },
            "a100_sapien_gpu_vectorized_probe": gpu_vec_probe,
            "persistent_drive_contact_bank": {
                "manifest": contact_bank_manifest,
                "meta_stats_q01_q99": meta_stats_q01_q99,
            },
            "k8_population_training_summary": {
                "population_size_k": len(population_bundles),
                "total_train_wall_s": pop_train_wall_s,
                "candidates": [b["metrics"] for b in population_bundles],
                "round1_qualified_ids": r1_candidate_ids,
            },
            "live_sapien_tournament": {
                "round1_leaderboard": round1_leaderboard,
                "round2_executed": round2_executed,
                "round2_leaderboard": round2_leaderboard,
                "selected_champion_id": champion_id,
                "champion_model_metrics": champion_bundle["metrics"],
            },
            "foundry_champion_val_a_audit": champion_audit,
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
            "champion_runtime_telemetry": {
                "live_ibvs_calls_intercepted": int(_FOUNDRY_RUNTIME_STATE["live_ibvs_calls_intercepted"]),
                "d4b_slow_10hz_visual_updates": d4b_10hz_updates,
                "d4b_fast_50hz_spinal_steps": d4b_50hz_steps,
                "d4b_hazard_projections": int(_FOUNDRY_RUNTIME_STATE["d4b_hazard_projections"]),
                "total_hover_frames_fused": int(_FOUNDRY_RUNTIME_STATE["total_hover_frames_fused"]),
                "total_hover_spikes_damped": int(_FOUNDRY_RUNTIME_STATE["total_hover_spikes_damped"]),
                "total_hover_dwell_ticks": int(_FOUNDRY_RUNTIME_STATE["total_hover_dwell_ticks"]),
                "critic_calls_evaluated": critic_evals,
                "critic_gradient_projections": int(_FOUNDRY_RUNTIME_STATE["critic_gradient_projections"]),
                "preload_throttled_ticks": int(_FOUNDRY_RUNTIME_STATE["preload_throttled_ticks"]),
                "max_commanded_preload_mm": round(float(_FOUNDRY_RUNTIME_STATE["max_commanded_preload_mm"]), 4),
                "max_spiral_r_max_mm": round(float(_FOUNDRY_RUNTIME_STATE["max_spiral_r_max_mm"]), 3),
                "chamfer_moment_rcc_ticks": int(_FOUNDRY_RUNTIME_STATE["chamfer_moment_rcc_ticks"]),
                "bore_step_throttled_ticks": int(_FOUNDRY_RUNTIME_STATE["bore_step_throttled_ticks"]),
                "bore_rcc_admittance_ticks": int(_FOUNDRY_RUNTIME_STATE["bore_rcc_admittance_ticks"]),
                "bore_unwedge_dither_ticks": int(_FOUNDRY_RUNTIME_STATE["bore_unwedge_dither_ticks"]),
                "guardrail_table_paced_ticks": int(_FOUNDRY_RUNTIME_STATE["guardrail_table_paced_ticks"]),
                "guardrail_step_paced_ticks": int(_FOUNDRY_RUNTIME_STATE["guardrail_step_paced_ticks"]),
                "guardrail_reaction_relieved_ticks": int(_FOUNDRY_RUNTIME_STATE["guardrail_reaction_relieved_ticks"]),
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
    ap.add_argument("--bank-dir", type=pathlib.Path, default=None)
    ap.add_argument("--work-dir", type=pathlib.Path, default=None)
    args = ap.parse_args()
    try:
        if args.in_ms3_venv:
            assert args.repo_root and args.ckpt_dir and args.dinov2_dir and args.bank_dir and args.work_dir
            return _run_in_ms3_venv(
                args.repo_root, args.ckpt_dir, args.dinov2_dir, args.bank_dir, args.work_dir
            )
        return _bootstrap_parent()
    except Exception as exc:
        err = {
            "phase": "phase23_a100_sapien_contact_bank_k8_population_tournament_val_a",
            "gate_ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1800:],
        }
        print(f"__SMOKE_REPORT_JSON__:{json.dumps(err, sort_keys=True)}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

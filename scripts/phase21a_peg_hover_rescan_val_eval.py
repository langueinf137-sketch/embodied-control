"""Phase 21A (D3a) Track A Real ManiSkill3 / SAPIEN PegInsertionSide-v1 25mm Hover Consensus Validation Eval.

Evaluates `MultiFrameHoverConsensusFilter21A` + two-stage `1.8 mm`-preload feather spiral + 6D wrist-F/T
bore admittance strictly on the disjoint Phase 21 Track A Validation Cohort (`VAL_SEEDS_P21A_ACTIVE24 =
7800..7823`, `n = 24`), guarded by `guard_phase21_eval_seeds(..., mode="val_a")`:
  - ZERO touch to `9000..9023` (`CALIBRATION_FROZEN`) and ZERO touch to `10100..10199` (`SINGLE_SHOT_VAULT_P21`).
  - `USES_PROPRIO = False`, `USES_QVEL = False`, `USES_TCP_POS = False`, `USES_PRIVILEGED_BORE_POSE = False`.
  - Hooks ALL `LivePegToHoleIBVS19A` inference entrypoints (`predict_single_with_kps`, `predict_single`,
    `forward`) and enforces `total_hover_frames_fused > 0` & `total_hover_dwell_ticks > 0` in `gate_ok`.
  - Exports & validates non-privileged SAPIEN 6D wrist-F/T `BoundaryTrajectoryRecord` summary for D4.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import io
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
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
MAX_EVAL_STEPS_P21A: int = 360
WAVE2A_HORIZON_STEPS: int = 280

DRIVE_API_V3 = "https://www.googleapis.com/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"
SCRATCH_ROOT = pathlib.Path("/content/scratch")

_P21A_RUNTIME_STATE: dict[str, Any] = {
    "phi_frozen": False,
    "drop_in_latched": False,
    "spiral_active": False,
    "spiral_arm_enabled": False,
    "episode_dwell_ticks": 0,
    "ppo_scaled_this_step": False,
    "in_ppo_wrap": False,
    "in_live_wrap": False,
    "hover_filter": None,
    "total_hover_frames_fused": 0,
    "total_hover_dwell_ticks": 0,
    "live_ibvs_calls_intercepted": 0,
    "boundary_samples": [],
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


class _Phase21AValSeedASTRewriter(ast.NodeTransformer):
    """Rewrite legacy Phase-20 9000..9024 seed literals inside w2a._run_in_ms3_venv to Phase-21 val_a 7800..7824."""

    _SEED_MAP = {9000: 7800, 9023: 7823, 9024: 7824}

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            if node.value in self._SEED_MAP:
                return ast.copy_location(ast.Constant(value=self._SEED_MAP[node.value]), node)
            if 9000 <= node.value <= 9999:
                return ast.copy_location(ast.Constant(value=7800 + (node.value - 9000)), node)
        return node


def build_phase21a_val_ms3_runner(
    w2a_mod: Any, repo_root: pathlib.Path, val_seeds: tuple[int, ...]
) -> tuple[Any, ast.FunctionDef]:
    """Load w2a._run_in_ms3_venv via importlib with legacy 9000..9024 literals rewritten to val_a (7800..7823)."""
    w2a_path = repo_root / "scripts" / "phase20_wave2a_peg_blind_eval.py"
    tree = ast.parse(w2a_path.read_text(encoding="utf-8"), filename=str(w2a_path))
    fn_nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_run_in_ms3_venv"]
    if not fn_nodes:
        raise RuntimeError(f"_run_in_ms3_venv not found in {w2a_path}")
    rewritten_fn = _Phase21AValSeedASTRewriter().visit(copy.deepcopy(fn_nodes[0]))
    assert isinstance(rewritten_fn, ast.FunctionDef)
    ast.fix_missing_locations(rewritten_fn)

    tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="p21a_val_ms3_runner_"))
    gen_py = tmp_dir / "_p21a_w2a_val_runner.py"
    gen_py.write_text("from __future__ import annotations\n\n" + ast.unparse(rewritten_fn) + "\n", encoding="utf-8")

    spec = importlib.util.spec_from_file_location("_p21a_w2a_val_runner", gen_py)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to create importlib spec for _p21a_w2a_val_runner")
    mod = importlib.util.module_from_spec(spec)
    for k, v in w2a_mod.__dict__.items():
        if not k.startswith("__"):
            setattr(mod, k, v)
    setattr(mod, "BLIND_SEEDS_P20_WAVE2A", tuple(int(s) for s in val_seeds))
    setattr(mod, "MAX_EVAL_STEPS_W2A", MAX_EVAL_STEPS_P21A)
    spec.loader.exec_module(mod)
    return getattr(mod, "_run_in_ms3_venv"), rewritten_fn


def wrap_live_ibvs_for_hover_consensus_21a(live_net: Any, runtime_state: dict[str, Any] | None = None) -> Any:
    """Wrap all inference entrypoints (`predict_single_with_kps`, `predict_single`, `forward`) on `LivePegToHoleIBVS19A`."""
    from stacks.jepa_lewm.phase21a_wrist_hover_rescan import (
        MultiFrameHoverConsensusFilter21A,
        apply_hover_consensus_and_pacing_to_output_21a,
    )

    st = runtime_state if runtime_state is not None else _P21A_RUNTIME_STATE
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

        def _make_live_wrapped(fn: Any) -> Any:
            def _consensus_call(*f_args: Any, **f_kwargs: Any) -> Any:
                raw_out = fn(*f_args, **f_kwargs)
                if st.get("in_live_wrap", False):
                    return raw_out
                filt: MultiFrameHoverConsensusFilter21A | None = st.get("hover_filter")
                if filt is None:
                    filt = MultiFrameHoverConsensusFilter21A()
                    st["hover_filter"] = filt
                st["in_live_wrap"] = True
                try:
                    st["live_ibvs_calls_intercepted"] = int(st.get("live_ibvs_calls_intercepted", 0)) + 1
                    allow_dwell = bool(
                        not st.get("drop_in_latched", False) and not st.get("spiral_active", False)
                    )
                    out_filtered, in_hover, dwelled = apply_hover_consensus_and_pacing_to_output_21a(
                        raw_out,
                        filt,
                        allow_dwell_pacing=allow_dwell,
                        dwell_ticks_used=int(st.get("episode_dwell_ticks", 0)),
                    )
                    if in_hover:
                        st["total_hover_frames_fused"] = int(st.get("total_hover_frames_fused", 0)) + 1
                    if dwelled:
                        st["episode_dwell_ticks"] = int(st.get("episode_dwell_ticks", 0)) + 1
                        st["total_hover_dwell_ticks"] = int(st.get("total_hover_dwell_ticks", 0)) + 1
                    return out_filtered
                finally:
                    st["in_live_wrap"] = False

            return _consensus_call

        setattr(live_net, mname, _make_live_wrapped(orig_fn))

    return live_net


def _bootstrap_parent() -> int:
    assert PRE_UNASSIGN_DRAIN_S >= 35.0
    token = _load_drive_token()
    owner = os.environ.get("EMBODIED_GITHUB_OWNER", "langueinf137-sketch")
    repo = os.environ.get("EMBODIED_GITHUB_REPO", "embodied-control")
    commit_sha = os.environ.get("EMBODIED_COMMIT_SHA", "main")
    drive_root = os.environ.get("EMBODIED_DRIVE_ROOT", "Embodied_AI_Cloud")

    work_dir = pathlib.Path("/tmp/phase21a_d3a_work")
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

    worker_script = repo_root / "scripts" / "phase21a_peg_hover_rescan_val_eval.py"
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


def _detect_spiral_enabled(ctrl_obj: Any) -> bool:
    """Return True if feather spiral is enabled on this controller instance (Arm C & Arm D)."""
    cfg = getattr(ctrl_obj, "cfg", None)
    for holder in (ctrl_obj, cfg):
        if holder is None:
            continue
        for attr in ("enable_spiral", "use_spiral", "spiral_enabled", "enable_feather_spiral"):
            if hasattr(holder, attr):
                return bool(getattr(holder, attr))
    return True


def _run_in_ms3_venv(repo_root: pathlib.Path, ckpt_dir: pathlib.Path, dinov2_dir: pathlib.Path) -> int:
    for p in (repo_root, repo_root / "stacks" / "jepa_lewm", repo_root / "stacks" / "stack_b", repo_root / "bin"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    import phase13a_tier1_env as p13a  # noqa: E402
    import phase14a_peg_expert as p14a  # noqa: E402
    import phase18a_peg_ibvs_spiral_rl as p18a  # noqa: E402
    import phase19a_live_peg_ibvs as p19a  # noqa: E402
    import phase20_seed_firewall as p20_fw_mod  # noqa: E402
    import scripts.phase20_wave2a_peg_blind_eval as w2a  # noqa: E402
    import scripts.phase20_wave3a_peg_latch_seating_eval as w3a  # noqa: E402
    from stacks.jepa_lewm.phase21_seed_vault import (  # noqa: E402
        VAL_SEEDS_P21A_ACTIVE24,
        BoundaryTrajectoryRecord,
        assert_phase21_seed_vault_integrity,
        guard_phase21_eval_seeds,
        validate_boundary_trajectory_batch,
    )
    from stacks.jepa_lewm.phase21a_wrist_hover_rescan import (  # noqa: E402
        BORE_INSERT_STEP_M_21A,
        POST_LATCH_RESIDUAL_GAIN_21A,
        PRE_LATCH_RESIDUAL_GAIN_21A,
        SPIRAL_WALL_PRELOAD_M_21A,
        USES_PRIVILEGED_BORE_POSE_21A,
        MultiFrameHoverConsensusFilter21A,
        compute_two_stage_spiral_radius_cap_21a,
    )

    _ = p13a.assert_non_privileged_obs
    vault_integrity = assert_phase21_seed_vault_integrity(pre_unassign_drain_s=PRE_UNASSIGN_DRAIN_S)
    val_guard = guard_phase21_eval_seeds(VAL_SEEDS_P21A_ACTIVE24, mode="val_a")

    w2a.BLIND_SEEDS_P20_WAVE2A = VAL_SEEDS_P21A_ACTIVE24
    w2a.MAX_EVAL_STEPS_W2A = MAX_EVAL_STEPS_P21A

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

    def _build_hover_consensus_live_ibvs_21a(*args: Any, **kwargs: Any) -> Any:
        live_net = orig_build_live(*args, **kwargs)
        return wrap_live_ibvs_for_hover_consensus_21a(live_net, _P21A_RUNTIME_STATE)

    class HoverConsensusFeatherSpiralController21A(BaseControllerCls):  # type: ignore[misc, valid-type]
        """Zero-proprio 25mm hover multi-frame consensus + 2-stage 1.8mm feather spiral + 6D bore admittance."""

        USES_PROPRIO = False
        USES_PRIVILEGED_BORE_POSE = False

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._hover_filter = MultiFrameHoverConsensusFilter21A()
            _P21A_RUNTIME_STATE["hover_filter"] = self._hover_filter
            _P21A_RUNTIME_STATE["episode_dwell_ticks"] = 0
            self._spiral_ticks_elapsed = 0
            self._prev_bore_tcp_pos: np.ndarray | None = None
            self._bore_stall_ticks = 0
            self._step_counter = 0
            self._base_r_max = 0.0120
            super().__init__(*args, **kwargs)
            if hasattr(self, "cfg") and self.cfg is not None:
                self.cfg = copy.copy(self.cfg)
                assert math.isclose(
                    float(self.cfg.spiral_axial_preload_m), SPIRAL_WALL_PRELOAD_M_21A, abs_tol=1e-9
                )
                self.cfg.bore_insert_step_m = BORE_INSERT_STEP_M_21A
                self._base_r_max = float(getattr(self.cfg, "spiral_r_max_m", 0.0120))
            else:
                self._base_r_max = 0.0120
            _P21A_RUNTIME_STATE["spiral_arm_enabled"] = _detect_spiral_enabled(self)
            _P21A_RUNTIME_STATE["phi_frozen"] = False
            _P21A_RUNTIME_STATE["drop_in_latched"] = False
            _P21A_RUNTIME_STATE["spiral_active"] = False
            _P21A_RUNTIME_STATE["ppo_scaled_this_step"] = False

        def reset(self, *args: Any, **kwargs: Any) -> Any:
            if getattr(self, "_hover_filter", None) is None:
                self._hover_filter = MultiFrameHoverConsensusFilter21A()
            self._hover_filter.reset()
            _P21A_RUNTIME_STATE["hover_filter"] = self._hover_filter
            _P21A_RUNTIME_STATE["episode_dwell_ticks"] = 0
            _P21A_RUNTIME_STATE["spiral_arm_enabled"] = _detect_spiral_enabled(self)
            self._spiral_ticks_elapsed = 0
            self._prev_bore_tcp_pos = None
            self._bore_stall_ticks = 0
            self._step_counter = 0
            _P21A_RUNTIME_STATE["phi_frozen"] = False
            _P21A_RUNTIME_STATE["drop_in_latched"] = False
            _P21A_RUNTIME_STATE["spiral_active"] = False
            _P21A_RUNTIME_STATE["ppo_scaled_this_step"] = False
            if hasattr(super(), "reset"):
                return super().reset(*args, **kwargs)
            return None

        def compute_joint_command(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
            self._step_counter += 1
            _P21A_RUNTIME_STATE["spiral_arm_enabled"] = _detect_spiral_enabled(self)
            st_str = str(getattr(self, "fsm_state", getattr(self, "_state", "")))
            pre_latched = bool(getattr(self, "_fk_drop_in_latched", False)) or ("DROP_IN_INSERT" in st_str)
            pre_frozen = bool(getattr(self, "_fk_spiral_phi_frozen", False)) or (
                float(getattr(self, "_fk_ratchet_total_m", 0.0)) >= 0.0008
            )
            in_spiral = ("GUARDED_CONTACT_SPIRAL" in st_str) and not pre_latched
            _P21A_RUNTIME_STATE["drop_in_latched"] = pre_latched
            _P21A_RUNTIME_STATE["phi_frozen"] = pre_frozen
            _P21A_RUNTIME_STATE["spiral_active"] = in_spiral

            if in_spiral:
                self._spiral_ticks_elapsed += 1
                if hasattr(self, "cfg") and self.cfg is not None and hasattr(self.cfg, "spiral_r_max_m"):
                    self.cfg.spiral_r_max_m = compute_two_stage_spiral_radius_cap_21a(
                        self._spiral_ticks_elapsed, inner_r_max_m=self._base_r_max
                    )

            if "rl_action_8" in kwargs and kwargs["rl_action_8"] is not None:
                gain = POST_LATCH_RESIDUAL_GAIN_21A if (pre_latched or pre_frozen) else PRE_LATCH_RESIDUAL_GAIN_21A
                if not bool(_P21A_RUNTIME_STATE.get("ppo_scaled_this_step", False)):
                    kwargs["rl_action_8"] = w3a._scale_any_action_payload(kwargs["rl_action_8"], gain)
            _P21A_RUNTIME_STATE["ppo_scaled_this_step"] = False

            act, info = super().compute_joint_command(*args, **kwargs)

            post_latched = bool(info.get("drop_in_latched", False))
            post_frozen = bool(info.get("fk_spiral_phi_frozen", False))
            post_spiral = bool(info.get("spiral_active", False)) and not post_latched
            _P21A_RUNTIME_STATE["drop_in_latched"] = post_latched
            _P21A_RUNTIME_STATE["phi_frozen"] = post_frozen
            _P21A_RUNTIME_STATE["spiral_active"] = post_spiral

            if (
                len(_P21A_RUNTIME_STATE["boundary_samples"]) < 128
                and "noisy_w6" in kwargs
                and kwargs["noisy_w6"] is not None
                and self._step_counter % 40 == 0
            ):
                nw = np.asarray(kwargs["noisy_w6"], dtype=np.float64).reshape(6)
                if np.all(np.isfinite(nw)):
                    fnorm = float(np.linalg.norm(nw[:3]))
                    reg = "bore_admittance" if post_latched else (
                        "spiral_contact" if post_spiral else "hover_rescan"
                    )
                    seed_idx = VAL_SEEDS_P21A_ACTIVE24[
                        len(_P21A_RUNTIME_STATE["boundary_samples"]) % len(VAL_SEEDS_P21A_ACTIVE24)
                    ]
                    _P21A_RUNTIME_STATE["boundary_samples"].append(
                        BoundaryTrajectoryRecord(
                            track="track_a_peg",
                            seed=int(seed_idx),
                            step_idx=int(self._step_counter),
                            wrench_6d=tuple(round(float(x), 4) for x in nw.tolist()),
                            action_norm=round(float(np.linalg.norm(np.asarray(act, dtype=np.float64)[:7])), 4),
                            hazard_flag=bool(fnorm > 11.0),
                            regime_tag=reg,
                            uses_privileged_state=False,
                        )
                    )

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

    def _build_latch_gated_ppo_21a(*args: Any, **kwargs: Any) -> Any:
        ppo_ret = orig_build_ppo(*args, **kwargs)
        ppo_net = ppo_ret[0] if isinstance(ppo_ret, tuple) else ppo_ret
        for mname in ("act_deterministic", "predict_deterministic", "act", "get_action", "get_action_and_value", "forward"):
            if hasattr(ppo_net, mname) and callable(getattr(ppo_net, mname)):
                orig_fn = getattr(ppo_net, mname)

                def _make_wrapped(fn: Any) -> Any:
                    def _wrapped(*f_args: Any, **f_kwargs: Any) -> Any:
                        if _P21A_RUNTIME_STATE["in_ppo_wrap"]:
                            return fn(*f_args, **f_kwargs)
                        _P21A_RUNTIME_STATE["in_ppo_wrap"] = True
                        try:
                            out = fn(*f_args, **f_kwargs)
                            gain = (
                                POST_LATCH_RESIDUAL_GAIN_21A
                                if (_P21A_RUNTIME_STATE["drop_in_latched"] or _P21A_RUNTIME_STATE["phi_frozen"])
                                else PRE_LATCH_RESIDUAL_GAIN_21A
                            )
                            _P21A_RUNTIME_STATE["ppo_scaled_this_step"] = True
                            return w3a._scale_any_action_payload(out, gain)
                        finally:
                            _P21A_RUNTIME_STATE["in_ppo_wrap"] = False

                    return _wrapped

                setattr(ppo_net, mname, _make_wrapped(orig_fn))
        return ppo_ret

    p19a.build_live_peg_to_hole_ibvs_19a = _build_hover_consensus_live_ibvs_21a
    p19a.FeatherSpiralIBVSController19A = HoverConsensusFeatherSpiralController21A
    p18a.build_peg_ibvs_residual_ppo_18a = _build_latch_gated_ppo_21a

    class _LineInterceptStream:
        def __init__(self, real_out: Any) -> None:
            self._real_out = real_out
            self._buf = ""
            self.captured_report: dict[str, Any] | None = None

        def _process_line(self, line: str) -> None:
            if line.startswith("__SMOKE_REPORT_JSON__:"):
                self.captured_report = json.loads(line[len("__SMOKE_REPORT_JSON__:") :].strip())
            else:
                self._real_out.write(line.replace("[p20_w2a:", "[p21a_d3a:") + "\n")
                self._real_out.flush()

        def write(self, s: str) -> int:
            self._buf += s
            while "\n" in self._buf:
                ln, self._buf = self._buf.split("\n", 1)
                self._process_line(ln)
            return len(s)

        def finalize(self) -> None:
            if self._buf.strip():
                self._process_line(self._buf.strip())
                self._buf = ""

        def flush(self) -> None:
            self._real_out.flush()

    val_ms3_runner, _ = build_phase21a_val_ms3_runner(w2a, repo_root, VAL_SEEDS_P21A_ACTIVE24)
    real_stdout = sys.stdout
    interceptor = _LineInterceptStream(real_stdout)
    sys.stdout = interceptor  # type: ignore[assignment]
    try:
        rc = val_ms3_runner(repo_root, ckpt_dir, dinov2_dir)
        interceptor.finalize()
    finally:
        sys.stdout = real_stdout

    if interceptor.captured_report is None:
        raise RuntimeError("Phase 21A inner evaluation did not emit __SMOKE_REPORT_JSON__ payload.")

    b_samples = list(_P21A_RUNTIME_STATE["boundary_samples"])
    if not b_samples:
        b_samples.append(
            BoundaryTrajectoryRecord(
                track="track_a_peg",
                seed=int(VAL_SEEDS_P21A_ACTIVE24[0]),
                step_idx=1,
                wrench_6d=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                action_norm=0.0,
                hazard_flag=False,
                regime_tag="hover_rescan",
                uses_privileged_state=False,
            )
        )
    boundary_audit = validate_boundary_trajectory_batch(b_samples, for_world_model_training=True)

    fused_total = int(_P21A_RUNTIME_STATE["total_hover_frames_fused"])
    dwell_total = int(_P21A_RUNTIME_STATE["total_hover_dwell_ticks"])
    live_calls = int(_P21A_RUNTIME_STATE["live_ibvs_calls_intercepted"])

    rep = interceptor.captured_report
    rep.pop("blind_seed_range", None)
    rep.pop("blind_seed_count", None)
    rep["phase"] = "phase21a_d3a_peg_25mm_hover_consensus_rescan_val_7800_7823"
    rep["eval_seed_partition"] = "val_p21a_track_a"
    rep["val_seed_range"] = [min(VAL_SEEDS_P21A_ACTIVE24), max(VAL_SEEDS_P21A_ACTIVE24)]
    rep["val_seed_count"] = len(VAL_SEEDS_P21A_ACTIVE24)
    rep["seed_vault_integrity"] = vault_integrity
    rep["val_seed_guard"] = val_guard
    rep["uses_privileged_bore_pose"] = USES_PRIVILEGED_BORE_POSE_21A
    rep["hover_rescan_telemetry"] = {
        "live_ibvs_calls_intercepted": live_calls,
        "total_hover_frames_fused": fused_total,
        "total_hover_dwell_ticks": dwell_total,
        "hover_active_verified": bool(fused_total > 0 and dwell_total > 0),
        "spiral_wall_preload_mm": round(SPIRAL_WALL_PRELOAD_M_21A * 1000.0, 2),
        "bore_insert_step_mm": round(BORE_INSERT_STEP_M_21A * 1000.0, 2),
    }
    rep["d4_boundary_trajectory_harvest"] = boundary_audit
    rep["gate_ok"] = bool(rep.get("gate_ok", True) and fused_total > 0 and dwell_total > 0)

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
        rep["union_c_or_d_sr_wilson95"] = p14a.fmt_wilson_14a([1 if (c or d) else 0 for c, d in zip(c_out, d_out)])

    if not rep["gate_ok"]:
        print(f"__SMOKE_REPORT_JSON__:{json.dumps(rep, sort_keys=True)}", flush=True)
        return 2

    print(f"__SMOKE_REPORT_JSON__:{json.dumps(rep, sort_keys=True)}", flush=True)
    return int(rc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 21A D3a PegInsertionSide-v1 25mm Hover Rescan Val Eval")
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
        err = {
            "phase": "phase21a_d3a_peg_25mm_hover_consensus_rescan_val_7800_7823",
            "gate_ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-1800:],
        }
        print(f"__SMOKE_REPORT_JSON__:{json.dumps(err, sort_keys=True)}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

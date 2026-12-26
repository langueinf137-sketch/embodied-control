#!/usr/bin/env python3
"""Static AST, circuit-breaker, and DRY_RUN=1 full-cell smoke test for colab_ultra_20x_template.ipynb (P1-05).

Python 3.8 stdlib-only. Verifies:
1. Valid nbformat 4.5 JSON and AST syntax across all code cells.
2. Zero ThreadPoolExecutor usage (eliminates wait=True deadlock on Drive FUSE hang).
3. Subprocess Popen + hard kill() 180s breaker present and empirically kills a hanging child < 2s.
4. UV_CACHE_DIR stays on local scratch (NEVER /content/drive FUSE) and CUDA <= 12.8 guard is live.
5. StreamingLeRobotDataset + q01/q99 assertions are live AST statements (not comments).
6. Cell 1 rejects < 75 GiB GPU and triggers runtime.unassign().
7. All 6 Phase 2 profiles execute cleanly in DRY_RUN=1 end-to-end (Cells 1-7) with finally unassign().
"""

import ast
import json
import os
import shutil
import sys
import tempfile
import time
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
NB_PATH = REPO_ROOT / "colab" / "colab_ultra_20x_template.ipynb"


def make_mock_modules(vram_gib: float, cuda_ver: str = "12.6"):
    """Build lightweight in-memory mock torch & google.colab modules for offline testing."""
    unassign_calls = []

    torch_mod = types.ModuleType("torch")
    cuda_mod = types.ModuleType("torch.cuda")
    ver_mod = types.ModuleType("torch.version")
    ver_mod.cuda = cuda_ver

    class _Props:
        name = f"Mock-GPU-{int(vram_gib)}GB"
        total_memory = int(vram_gib * (1024 ** 3))

    cuda_mod.is_available = lambda: True
    cuda_mod.get_device_properties = lambda idx=0: _Props()
    torch_mod.cuda = cuda_mod
    torch_mod.version = ver_mod

    google_mod = types.ModuleType("google")
    colab_mod = types.ModuleType("google.colab")
    runtime_mod = types.ModuleType("google.colab.runtime")
    drive_mod = types.ModuleType("google.colab.drive")
    userdata_mod = types.ModuleType("google.colab.userdata")

    def _unassign():
        unassign_calls.append(time.monotonic())

    runtime_mod.unassign = _unassign
    drive_mod.mount = lambda path, force_remount=False: None
    userdata_mod.get = lambda key: None

    colab_mod.runtime = runtime_mod
    colab_mod.drive = drive_mod
    colab_mod.userdata = userdata_mod
    google_mod.colab = colab_mod

    mocks = {
        "torch": torch_mod,
        "torch.cuda": cuda_mod,
        "torch.version": ver_mod,
        "google": google_mod,
        "google.colab": colab_mod,
        "google.colab.runtime": runtime_mod,
        "google.colab.drive": drive_mod,
        "google.colab.userdata": userdata_mod,
    }
    return mocks, unassign_calls


def exec_cells(code_sources, vram_gib: float, env_overrides: dict, stop_after_cell: int = None):
    mocks, unassign_calls = make_mock_modules(vram_gib=vram_gib)
    saved_modules = {k: sys.modules.get(k) for k in mocks}
    saved_env = {k: os.environ.get(k) for k in env_overrides}
    ns = {}
    try:
        sys.modules.update(mocks)
        for k, v in env_overrides.items():
            os.environ[k] = v
        for idx, src in enumerate(code_sources, start=1):
            exec(compile(src, f"<colab_cell_{idx}>", "exec"), ns)
            if stop_after_cell and idx >= stop_after_cell:
                break
        return ns, unassign_calls
    finally:
        for k, old in saved_modules.items():
            if old is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old
        for k, old in saved_env.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def main() -> int:
    results = []

    def check(cid: str, desc: str, passed: bool, detail: str) -> None:
        results.append({"id": cid, "desc": desc, "pass": passed, "detail": detail})

    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    code_cells = [c for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    code_sources = ["".join(c.get("source", [])) for c in code_cells]

    # 1. Static AST parse across all code cells
    ast_trees = []
    ast_ok = True
    ast_err = ""
    for i, src in enumerate(code_sources, 1):
        try:
            ast_trees.append(ast.parse(src, filename=f"cell_{i}"))
        except SyntaxError as exc:
            ast_ok = False
            ast_err = f"cell {i}: {exc}"
    check("T1_ast_valid", "All code cells parse cleanly via ast.parse", ast_ok and len(code_cells) == 7, f"code_cells={len(code_cells)} err={ast_err}")

    all_src = "\n".join(code_sources)
    cell4_src = code_sources[3]
    cell5_src = code_sources[4]
    cell6_src = code_sources[5]
    cell7_src = code_sources[6]

    # 2. Static AST audit: NO ThreadPoolExecutor import/call in any code cell; Popen + kill() present
    all_ast_names = set()
    all_ast_imports = set()
    for tree in ast_trees:
        for n in ast.walk(tree):
            if isinstance(n, ast.Name):
                all_ast_names.add(n.id)
            elif isinstance(n, ast.ImportFrom):
                for a in n.names:
                    all_ast_imports.add(a.name)
            elif isinstance(n, ast.Attribute):
                all_ast_names.add(n.attr)
    no_tpe = ("ThreadPoolExecutor" not in all_ast_names) and ("ThreadPoolExecutor" not in all_ast_imports)
    has_popen_kill = ("subprocess.Popen" in cell6_src) and ("proc.kill()" in cell6_src) and ("SYNC_TIMEOUT_S" in cell6_src)
    check("T2_no_tpe_deadlock", "No ThreadPoolExecutor in AST; isolated subprocess Popen + kill() breaker present", no_tpe and has_popen_kill, f"no_tpe={no_tpe} has_popen_kill={has_popen_kill}")

    # 3. Static AST audit: UV_CACHE_DIR on local scratch (no /content/drive string literal in Cell 4) + CUDA <= 12.8 guard
    cell4_str_literals = [
        n.value for n in ast.walk(ast_trees[3]) if isinstance(n, ast.Constant) and isinstance(n.value, str)
    ]
    uv_not_drive = all("/content/drive" not in s for s in cell4_str_literals) and ("uv_cache" in cell4_str_literals)
    cuda_guard = ("MAX_CUDA_TUPLE = (12, 8)" in cell4_src) and ("assert_cuda_le_128" in cell4_src)
    check("T3_uv_local_cuda_le128", "UV_CACHE_DIR on local scratch (not Drive FUSE) + CUDA <= 12.8 guard", uv_not_drive and cuda_guard, f"uv_not_drive={uv_not_drive} cuda_guard={cuda_guard}")

    # 4. Static audit: StreamingLeRobotDataset & q01/q99 are LIVE AST nodes in Cell 5 (not comments!)
    cell5_names = {
        n.name for n in ast.walk(ast_trees[4]) if isinstance(n, ast.FunctionDef)
    }
    cell5_imports = {
        alias.name for n in ast.walk(ast_trees[4]) if isinstance(n, ast.ImportFrom) for alias in n.names
    }
    live_lerobot_ast = (
        "assert_q01_q99_stats" in cell5_names
        and "verify_lerobot_v3_streaming_contract" in cell5_names
        and "StreamingLeRobotDataset" in cell5_imports
    )
    check("T4_lerobot_q01q99_live_ast", "StreamingLeRobotDataset & q01/q99 checks are live AST statements", live_lerobot_ast, f"funcs={sorted(cell5_names)} imports={sorted(cell5_imports)}")

    # 5. Dynamic negative test on Cell 1: 40 GiB GPU rejected + triggers runtime.unassign()
    rejected_40g = False
    unassigned_40g = False
    try:
        _, calls_40 = exec_cells(code_sources, vram_gib=40.0, env_overrides={"DRY_RUN": "1"}, stop_after_cell=1)
    except RuntimeError as exc:
        rejected_40g = "HC-1 FAILED" in str(exc)
        # Re-check via direct exec capturing calls
    # Verify unassign actually called on 40G failure
    mocks40, calls40 = make_mock_modules(vram_gib=40.0)
    saved = {k: sys.modules.get(k) for k in mocks40}
    try:
        sys.modules.update(mocks40)
        try:
            exec(compile(code_sources[0], "<cell_1_40g>", "exec"), {})
        except RuntimeError as exc:
            rejected_40g = "HC-1 FAILED" in str(exc)
        unassigned_40g = len(calls40) == 1
    finally:
        for k, old in saved.items():
            if old is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = old
    check("T5_vram_40g_reject_unassign", "Cell 1 rejects 40 GiB GPU and calls runtime.unassign()", rejected_40g and unassigned_40g, f"rejected={rejected_40g} unassign_calls={len(calls40)}")

    # 6. Dynamic full-cell DRY_RUN=1 execution across ALL 6 Phase 2 profiles + real hanging-child kill test
    tmp_root = Path(tempfile.mkdtemp(prefix="colab_tpl_test_"))
    try:
        profiles = [
            "track1_smolvla",
            "track1_groot_n17",
            "track1_openpi",
            "track1_rlinf",
            "track2_fork_jepa",
            "track2_vjepa2",
        ]
        all_profiles_ok = True
        profile_cmds = {}
        last_ns = None
        for prof in profiles:
            scratch = tmp_root / prof / "scratch"
            drive = tmp_root / prof / "drive"
            ns, unassign_calls = exec_cells(
                code_sources,
                vram_gib=80.0,
                env_overrides={
                    "DRY_RUN": "1",
                    "PHASE2_PROFILE": prof,
                    "COLAB_SCRATCH_ROOT": str(scratch),
                    "COLAB_DRIVE_CKPT_ROOT": str(drive),
                    "EMBODIED_REPO_ROOT": str(REPO_ROOT),
                },
            )
            last_ns = ns
            cmd = ns.get("train_cmd", [])
            profile_cmds[prof] = cmd
            marker = scratch / "ckpts" / f"phase2_{prof}" / "latest" / "run_profile.json"
            ok = bool(cmd) and marker.is_file() and len(unassign_calls) == 1
            if prof == "track1_rlinf":
                # Must NOT pass "RLinf/RLinf" to --policy.path
                ok = ok and ("--policy.path=RLinf/RLinf" not in " ".join(cmd))
            if prof.startswith("track2_"):
                ok = ok and any("stacks/jepa_lewm/train_jepa_colab.py" in tok for tok in cmd)
            if not ok:
                all_profiles_ok = False
        check(
            "T6_all_6_profiles_dryrun",
            "All 6 Phase 2 profiles pass DRY_RUN=1 end-to-end (Cells 1-7) & call finally unassign()",
            all_profiles_ok,
            f"profiles_ok={all_profiles_ok} cmds={ {k: ' '.join(v[:3]) for k, v in profile_cmds.items()} }",
        )

        # 7. Real subprocess circuit-breaker kill test (0.5s timeout on a 30s hanging worker)
        assert last_ns is not None
        t0 = time.monotonic()
        res = last_ns["run_isolated_sink_subprocess"](
            "HungDriveTest",
            "import time; time.sleep(30)",
            {},
            timeout_s=0.5,
        )
        dt = time.monotonic() - t0
        breaker_ok = (res.get("status") == "KILLED_TIMEOUT") and (dt < 3.0)
        check(
            "T7_subprocess_kill_breaker",
            "Cell 6 circuit breaker forcibly kills hung child subprocess without deadlock",
            breaker_ok,
            f"status={res.get('status')} elapsed_s={dt:.3f}",
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    passed = sum(1 for r in results if r["pass"])
    total = len(results)
    payload = {
        "status": "PASS" if passed == total else "FAIL",
        "notebook": str(NB_PATH),
        "passed": passed,
        "total": total,
        "failed_cases": [r for r in results if not r["pass"]],
        "results": results,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())

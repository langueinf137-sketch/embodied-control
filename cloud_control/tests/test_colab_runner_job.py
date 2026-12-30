"""Wave 0 CPU unit tests for colab_runner_job wrapper streaming, 65 CU a100_foundry ceiling, and Wave 2B G1 eval."""

from __future__ import annotations

import ast
import json
import pathlib
import subprocess
import sys

import pytest

from cloud_control.colab_runner_job import (
    _build_colab_bootstrap_wrapper,
    _effective_colab_timeout_s,
    _estimate_run_cu,
    _validate_target_entrypoint,
)


def test_effective_colab_timeout_respects_template_ceilings() -> None:
    assert _effective_colab_timeout_s("gpu_vulkan_egl_smoke", 900) == 900
    assert _effective_colab_timeout_s("gpu_vulkan_egl_smoke", 9999) == 1800
    assert _effective_colab_timeout_s("phase19b_eval", 7200) == 7200
    assert _effective_colab_timeout_s("phase19b_eval", 20000) == 14400
    assert _effective_colab_timeout_s("pr_script", 10800) == 10800
    assert _effective_colab_timeout_s("pr_script", 30000) == 17100
    assert _effective_colab_timeout_s("a100_foundry", 12000) == 12000
    assert _effective_colab_timeout_s("a100_foundry", 30000) == 18000
    with pytest.raises(ValueError, match="Template not whitelisted"):
        _effective_colab_timeout_s("unknown_tpl", 900)


def test_a100_foundry_entrypoint_validation_and_cu_estimate(tmp_path: pathlib.Path) -> None:
    scripts_dir = tmp_path / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)
    entry = scripts_dir / "foundry_job.py"
    entry.write_text("print('ok')\n", encoding="utf-8")

    resolved = _validate_target_entrypoint("a100_foundry", "scripts/foundry_job.py", tmp_path)
    assert resolved == entry
    with pytest.raises(ValueError, match="Disallowed script_path"):
        _validate_target_entrypoint("a100_foundry", "../evil.py", tmp_path)
    with pytest.raises(FileNotFoundError):
        _validate_target_entrypoint("a100_foundry", "scripts/missing.py", tmp_path)

    # 1 hour on A100 = 13.08 CU; ~4.97 hours (~17890s) <= 65.0 CU
    assert _estimate_run_cu("A100", 3600.0) == 13.08
    assert _estimate_run_cu("L4", 3600.0) == 2.33
    assert _estimate_run_cu("T4", 3600.0) == 1.17


def test_colab_bootstrap_wrapper_streams_stdout_and_cleans_up(tmp_path: pathlib.Path) -> None:
    shm_rclone = tmp_path / "rclone.conf"
    shm_token = tmp_path / "drive_token.json"
    probe_out = tmp_path / "probe.json"

    target_script = f"""
import json, os, pathlib, stat
tok_p = pathlib.Path(os.environ["EMBODIED_DRIVE_TOKEN_PATH"])
rc_p = pathlib.Path(os.environ["EMBODIED_RCLONE_CONF"])
info = {{
    "tok_mode": oct(stat.S_IMODE(tok_p.stat().st_mode)),
    "rc_mode": oct(stat.S_IMODE(rc_p.stat().st_mode)),
    "tok_ok": json.loads(tok_p.read_text())["access_token"] == "ephemeral_tok_value",
    "commit": os.environ["EMBODIED_COMMIT_SHA"],
    "template_id": os.environ["EMBODIED_TEMPLATE_ID"],
    "slot_id": os.environ["EMBODIED_SLOT_ID"],
    "cu_budget": float(os.environ["EMBODIED_CU_BUDGET_LIMIT"]),
}}
pathlib.Path({str(probe_out)!r}).write_text(json.dumps(info))
print("__SMOKE_REPORT_JSON__:" + json.dumps({{"ok": True}}), flush=True)
"""
    wrapper_src = _build_colab_bootstrap_wrapper(
        target_script,
        run_id="run-test-foundry",
        commit_sha="a" * 40,
        github_owner="langueinf137-sketch",
        github_repo="embodied-control",
        drive_root="Embodied_AI_Cloud",
        drive_access_token="ephemeral_tok_value",
        template_id="a100_foundry",
        gpu_tier="A100",
        slot_id="gpu_slot_a100_1",
        cu_budget_limit=65.0,
        max_wall_s=18000,
        shm_rclone_path=str(shm_rclone),
        shm_token_path=str(shm_token),
    )
    wrapper_file = tmp_path / "wrapper.py"
    wrapper_file.write_text(wrapper_src, encoding="utf-8")

    proc = subprocess.run([sys.executable, str(wrapper_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    assert '__SMOKE_REPORT_JSON__:{"ok": true}' in proc.stdout
    assert "ephemeral_tok_value" not in proc.stdout
    assert "ephemeral_tok_value" not in proc.stderr
    assert not shm_rclone.exists()
    assert not shm_token.exists()

    probe = json.loads(probe_out.read_text(encoding="utf-8"))
    assert probe["tok_mode"] == "0o600"
    assert probe["rc_mode"] == "0o600"
    assert probe["tok_ok"] is True
    assert probe["template_id"] == "a100_foundry"
    assert probe["slot_id"] == "gpu_slot_a100_1"
    assert probe["cu_budget"] == 65.0


def test_phase20_wave2b_g1_eval_ast_and_guardrails() -> None:
    p = pathlib.Path("scripts/phase20_wave2b_g1_standup_eval.py")
    if not p.is_file():
        return
    src = p.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body)
    assert "84ed888cc0b039d6de8b522af465aa2288b77286dbe69179e9c146687333bc3c" in src
    assert "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1" in src
    assert "G1Phase7BEnv" in src
    assert "BimodalMoEStandupACV18" in src
    assert "_evaluate_standup_rollout_blind_cpu_f64_18b" in src
    assert "dataclasses.replace" not in src
    assert "PRE_UNASSIGN_DRAIN_S: float = 35.0" in src

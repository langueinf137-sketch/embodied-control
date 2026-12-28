"""Wave 0 CPU unit tests for colab_runner_job wrapper streaming, timeout ceiling, and Wave 2B G1 eval."""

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
)


def test_effective_colab_timeout_respects_template_ceilings() -> None:
    assert _effective_colab_timeout_s("gpu_vulkan_egl_smoke", 900) == 900
    assert _effective_colab_timeout_s("gpu_vulkan_egl_smoke", 9999) == 1800
    assert _effective_colab_timeout_s("phase19b_eval", 7200) == 7200
    assert _effective_colab_timeout_s("phase19b_eval", 20000) == 14400
    assert _effective_colab_timeout_s("pr_script", 10800) == 10800
    assert _effective_colab_timeout_s("pr_script", 30000) == 17100
    with pytest.raises(ValueError, match="Template not whitelisted"):
        _effective_colab_timeout_s("unknown_tpl", 900)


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
}}
pathlib.Path({str(probe_out)!r}).write_text(json.dumps(info))
print("__SMOKE_REPORT_JSON__:" + json.dumps({{"ok": True}}), flush=True)
"""
    wrapper_src = _build_colab_bootstrap_wrapper(
        target_script,
        run_id="run-test-w2b",
        commit_sha="a" * 40,
        github_owner="langueinf137-sketch",
        github_repo="embodied-control",
        drive_root="Embodied_AI_Cloud",
        drive_access_token="ephemeral_tok_value",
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


def test_phase20_wave2b_g1_eval_ast_and_guardrails() -> None:
    src = pathlib.Path("scripts/phase20_wave2b_g1_standup_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body)
    assert "84ed888cc0b039d6de8b522af465aa2288b77286dbe69179e9c146687333bc3c" in src
    assert "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1" in src
    assert "G1Phase7BEnv" in src
    assert "BimodalMoEStandupACV18" in src
    assert "_evaluate_standup_rollout_blind_cpu_f64_18b" in src
    assert "dataclasses.replace" not in src
    assert "PRE_UNASSIGN_DRAIN_S: float = 35.0" in src

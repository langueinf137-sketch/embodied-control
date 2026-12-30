"""Offline zero-trust unit tests for MCP Gateway, OAuth 2.1, sharded 2xA100+2xL4 locks, and 65 CU a100_foundry."""

from __future__ import annotations

import base64
import hashlib
import json
import time
import urllib.parse
from typing import Any, Dict, List, Optional

from fastapi.testclient import TestClient

from cloud_control.app import create_app
from cloud_control.config import (
    ALLOWED_TEMPLATES,
    FROZEN_SAFETY_FSM_PATH,
    FROZEN_SAFETY_FSM_SHA256,
    GatewayConfig,
    scan_public_hygiene,
)
from cloud_control.oauth2 import is_allowed_redirect_uri
from cloud_control.store import LEGACY_SINGLE_SLOT_DOC_ID, MemoryStateStore


class _FakeGitHub:
    def __init__(self, *, ci_green: bool = True, fsm_intact: bool = True) -> None:
        self.ci_green = ci_green
        self.fsm_intact = fsm_intact
        self.merged_prs: List[int] = []
        self.submitted_patchsets: List[Dict[str, Any]] = []

    async def get_branch_head_sha(self, branch: str = "main") -> str:
        return "a" * 40

    async def read_file(self, path: str, *, ref: str = "main", max_chars: int = 20000) -> Dict[str, Any]:
        return {"type": "file", "path": path, "ref": ref, "content": "# ok\n", "sha256": "0" * 64}

    async def verify_safety_fsm_sha(self, ref: str = "main") -> Dict[str, Any]:
        actual = FROZEN_SAFETY_FSM_SHA256 if self.fsm_intact else ("f" * 64)
        return {
            "path": FROZEN_SAFETY_FSM_PATH,
            "ref": ref,
            "expected_sha256": FROZEN_SAFETY_FSM_SHA256,
            "actual_sha256": actual,
            "intact": self.fsm_intact,
        }

    async def get_pr_summary(self, pr_number: int) -> Dict[str, Any]:
        return {
            "pr_number": pr_number,
            "title": "Test PR",
            "state": "open",
            "draft": True,
            "html_url": f"https://github.com/example/repo/pull/{pr_number}",
            "head_ref": "phase20/test",
            "head_sha": "b" * 40,
            "base_ref": "main",
            "changed_files": [{"filename": "stacks/phase20_demo.py", "status": "added"}],
        }

    async def get_ci_status(self, commit_sha: str) -> Dict[str, Any]:
        return {
            "commit_sha": commit_sha,
            "total_count": 1,
            "all_green": self.ci_green,
            "any_failed": not self.ci_green,
            "check_runs": [
                {
                    "name": "Wave 0 Static, Security & Unit Firewall (0 GPU)",
                    "status": "completed",
                    "conclusion": "success" if self.ci_green else "failure",
                }
            ],
        }

    async def submit_wave0_patchset(
        self,
        *,
        branch_name: str,
        title: str,
        summary: str,
        files: List[Dict[str, str]],
        base_branch: str = "main",
    ) -> Dict[str, Any]:
        for f in files:
            v = scan_public_hygiene(f["path"], f["content"])
            if v:
                raise ValueError(v)
        self.submitted_patchsets.append({"branch": branch_name, "title": title, "files": files})
        pr_num = 6 + len(self.submitted_patchsets)
        return {
            "branch": branch_name,
            "pr_number": pr_num,
            "pr_url": f"https://github.com/example/repo/pull/{pr_num}",
            "pr_head_sha": "b" * 40,
            "files_count": len(files),
        }

    async def merge_and_tag(
        self, *, pr_number: int, expected_head_sha: str, tag_name: Optional[str] = None
    ) -> Dict[str, Any]:
        self.merged_prs.append(pr_number)
        return {
            "merged": True,
            "pr_number": pr_number,
            "merged_sha": "c" * 40,
            "tag_name": tag_name,
        }

    async def post_clean_pr_summary(self, pr_number: int, summary_lines: List[str]) -> Dict[str, Any]:
        return {"posted": True, "pr_number": pr_number, "lines": len(summary_lines)}


class _FakeDrive:
    configured = True

    async def list_artifacts(self, subpath: str = "") -> Dict[str, Any]:
        return {
            "found": True,
            "path": f"Embodied_AI_Cloud/{subpath}",
            "files": [
                {
                    "name": "smoke_manifest.sha256.json",
                    "id": "fake-id-1",
                    "is_folder": False,
                    "view_url": "https://example.invalid/artifact/fake-id-1/view",
                    "download_url": "https://example.invalid/artifact/fake-id-1/download",
                }
            ],
        }

    async def read_json_file(self, file_id: str, *, max_bytes: int = 262144) -> Dict[str, Any]:
        return {"all_verified": True, "safety_fsm_sha256": FROZEN_SAFETY_FSM_SHA256}


class _FakeDispatcher:
    def __init__(self) -> None:
        self.dispatched: List[Dict[str, Any]] = []
        self.cancelled: List[str] = []

    async def dispatch_run(self, **kwargs: Any) -> Dict[str, Any]:
        self.dispatched.append(kwargs)
        return {
            "dispatched": True,
            "execution_name": f"projects/p/locations/us-central1/jobs/j/executions/exec-{len(self.dispatched)}",
        }

    async def get_execution_status(self, execution_name: str) -> Dict[str, Any]:
        return {"name": execution_name, "running_count": 1, "succeeded_count": 0}

    async def cancel_execution(self, execution_name: str) -> Dict[str, Any]:
        self.cancelled.append(execution_name)
        return {"cancelled": True, "execution_name": execution_name}


def _make_client(
    *,
    ci_green: bool = True,
    fsm_intact: bool = True,
    a100_slots: int = 2,
    l4_slots: int = 2,
):
    cfg = GatewayConfig(
        public_base_url="https://gateway.example.run.app",
        owner_email="owner@example.com",
        mcp_client_id="static-client-id",
        mcp_client_secret="static-client-secret-xyz",
        audit_mcp_client_id="static-audit-client-id",
        audit_mcp_client_secret="static-audit-secret-xyz",
        owner_passkey="super-secret-owner-passkey-1234",
        github_token="fake-test-token-value",
        store_backend="memory",
        max_concurrent_a100_slots=a100_slots,
        max_concurrent_l4_slots=l4_slots,
    )
    store = MemoryStateStore(pool_capacities=cfg.gpu_pool_capacities())
    gh = _FakeGitHub(ci_green=ci_green, fsm_intact=fsm_intact)
    drv = _FakeDrive()
    disp = _FakeDispatcher()
    app = create_app(config=cfg, store=store, github=gh, drive=drv, dispatcher=disp)
    return TestClient(app), store, gh, disp


def _pkce_pair() -> tuple[str, str]:
    verifier = "v" * 64
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    return verifier, challenge


def _obtain_token(client: TestClient) -> Dict[str, Any]:
    verifier, challenge = _pkce_pair()
    redirect_uri = "https://oauth-redirect.googleusercontent.com/r/test-project-123"
    r = client.get(
        "/oauth/authorize",
        params={
            "client_id": "static-client-id",
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": "s" * 2048,
            "scope": "mcp:exec mcp:audit",
        },
    )
    assert r.status_code == 200
    assert 'action="/oauth/approve"' in r.text

    import re

    login_id = re.search(r'name="login_id" value="([^"]+)"', r.text).group(1)
    csrf_nonce = re.search(r'name="csrf_nonce" value="([^"]+)"', r.text).group(1)

    r2 = client.post(
        "/oauth/approve",
        data={
            "login_id": login_id,
            "csrf_nonce": csrf_nonce,
            "passkey": "super-secret-owner-passkey-1234",
        },
        follow_redirects=False,
    )
    assert r2.status_code == 303
    loc = r2.headers["location"]
    parsed = urllib.parse.urlsplit(loc)
    qs = urllib.parse.parse_qs(parsed.query)
    assert qs["iss"] == ["https://gateway.example.run.app"]
    assert qs["state"] == ["s" * 2048]
    code = qs["code"][0]

    r3 = client.post(
        "/oauth/token",
        data={
            "grant_type": "authorization_code",
            "client_id": "static-client-id",
            "client_secret": "static-client-secret-xyz",
            "code": code,
            "redirect_uri": redirect_uri,
            "code_verifier": verifier,
        },
    )
    assert r3.status_code == 200
    return r3.json()


def test_redirect_uri_allowlist():
    assert is_allowed_redirect_uri("https://oauth-redirect.googleusercontent.com/r/proj")
    assert is_allowed_redirect_uri("https://oauth-redirect-sandbox.googleusercontent.com/a/proj")
    assert is_allowed_redirect_uri("https://oauth-redirect-test.googleusercontent.com/r/proj")
    assert not is_allowed_redirect_uri("https://evil.example.com/callback")
    assert not is_allowed_redirect_uri("http://127.0.0.1:8080/cb", allow_localhost=False)
    assert is_allowed_redirect_uri("http://127.0.0.1:8080/cb", allow_localhost=True)


def test_oauth_discovery_pkce_iss_and_refresh():
    client, _, _, _ = _make_client()
    prm = client.get("/.well-known/oauth-protected-resource/mcp/exec").json()
    assert prm["resource"] == "https://gateway.example.run.app/mcp/exec"
    assert prm["authorization_servers"] == ["https://gateway.example.run.app"]

    meta = client.get("/.well-known/oauth-authorization-server").json()
    assert meta["authorization_response_iss_parameter_supported"] is True
    assert "registration_endpoint" not in meta
    assert meta["code_challenge_methods_supported"] == ["S256"]

    unauth = client.post("/mcp/exec", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert unauth.status_code == 401
    assert "resource_metadata=" in unauth.headers["www-authenticate"]

    tok = _obtain_token(client)
    assert tok["token_type"] == "Bearer"
    assert tok["access_token"] and tok["refresh_token"]

    ref = client.post(
        "/oauth/token",
        data={
            "grant_type": "refresh_token",
            "client_id": "static-client-id",
            "client_secret": "static-client-secret-xyz",
            "refresh_token": tok["refresh_token"],
        },
    )
    assert ref.status_code == 200
    assert ref.json()["access_token"] != tok["access_token"]


def test_dual_path_separation_and_full_gated_lifecycle():
    client, _, gh, disp = _make_client(ci_green=True, fsm_intact=True)
    tok = _obtain_token(client)
    headers = {"Authorization": f"Bearer {tok['access_token']}"}

    # Exec lists 10 tools (including run_experiment_pipeline); Audit lists 6 tools
    exec_tools = {
        t["name"]
        for t in client.post(
            "/mcp/exec",
            headers=headers,
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        ).json()["result"]["tools"]
    }
    audit_tools = {
        t["name"]
        for t in client.post(
            "/mcp/audit",
            headers=headers,
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        ).json()["result"]["tools"]
    }
    assert len(exec_tools) == 10
    assert len(audit_tools) == 6
    assert "run_experiment_pipeline" in exec_tools
    assert "run_experiment_pipeline" not in audit_tools
    assert "record_supervisor_verdict" not in exec_tools
    assert "record_supervisor_verdict" in audit_tools
    assert "approve_merge_and_tag" not in audit_tools
    assert "dispatch_colab_wave" not in audit_tools

    # Audit endpoint blocks exec-only tools
    blocked = client.post(
        "/mcp/audit",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "dispatch_colab_wave", "arguments": {"template_id": "gpu_vulkan_egl_smoke"}},
        },
    ).json()
    assert "error" in blocked

    # Frozen file edit blocked by hygiene firewall
    bad_pr = client.post(
        "/mcp/exec",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "submit_wave0_patchset",
                "arguments": {
                    "title": "bad",
                    "summary": "bad",
                    "files": [{"path": FROZEN_SAFETY_FSM_PATH, "content": "# tampered"}],
                },
            },
        },
    ).json()["result"]
    assert bad_pr["isError"] is True

    # Valid Draft PR submission succeeds
    good_pr = client.post(
        "/mcp/exec",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "submit_wave0_patchset",
                "arguments": {
                    "title": "feat: phase20 smoke script",
                    "summary": "Clean additive smoke test",
                    "files": [{"path": "scripts/phase20_smoke_demo.py", "content": "print('ok')\n"}],
                },
            },
        },
    ).json()["result"]
    assert good_pr["isError"] is False
    pr_payload = json.loads(good_pr["content"][0]["text"])
    run_id = pr_payload["run_id"]
    head_sha = pr_payload["pr_head_sha"]

    # Default L4/T4 pool has 2 sharded slots: slot 0 and slot 1 succeed; 3rd concurrent L4/T4 fails
    d1 = client.post(
        "/mcp/exec",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "dispatch_colab_wave",
                "arguments": {"run_id": run_id, "template_id": "gpu_vulkan_egl_smoke", "gpu_tier": "T4"},
            },
        },
    ).json()["result"]
    assert d1["isError"] is False
    d1_payload = json.loads(d1["content"][0]["text"])
    assert d1_payload["slot_id"] == "gpu_slot_l4_0"

    d2 = client.post(
        "/mcp/exec",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "dispatch_colab_wave",
                "arguments": {"template_id": "gpu_vulkan_egl_smoke", "gpu_tier": "L4"},
            },
        },
    ).json()["result"]
    assert d2["isError"] is False
    d2_payload = json.loads(d2["content"][0]["text"])
    assert d2_payload["slot_id"] == "gpu_slot_l4_1"
    assert len(disp.dispatched) == 2

    d3_busy = client.post(
        "/mcp/exec",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 71,
            "method": "tools/call",
            "params": {
                "name": "dispatch_colab_wave",
                "arguments": {"template_id": "gpu_vulkan_egl_smoke", "gpu_tier": "T4"},
            },
        },
    ).json()["result"]
    assert d3_busy["isError"] is True
    assert "GPU concurrency lock busy" in d3_busy["content"][0]["text"]

    # Merge MUST fail before independent @EmbodiedAudit PASS
    m_fail = client.post(
        "/mcp/exec",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "approve_merge_and_tag",
                "arguments": {"run_id": run_id, "pr_number": 7, "expected_head_sha": head_sha},
            },
        },
    ).json()["result"]
    assert m_fail["isError"] is True

    # Independent @EmbodiedAudit records PASS
    v_ok = client.post(
        "/mcp/audit",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "record_supervisor_verdict",
                "arguments": {
                    "run_id": run_id,
                    "pr_number": 7,
                    "pr_head_sha": head_sha,
                    "verdict": "PASS",
                    "notes": "All deterministic checks and smoke metrics verified.",
                },
            },
        },
    ).json()["result"]
    assert v_ok["isError"] is False

    # Now merge succeeds and releases cleanly
    m_ok = client.post(
        "/mcp/exec",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "approve_merge_and_tag",
                "arguments": {
                    "run_id": run_id,
                    "pr_number": 7,
                    "expected_head_sha": head_sha,
                    "tag_name": "v0.20.1",
                },
            },
        },
    ).json()["result"]
    assert m_ok["isError"] is False
    assert gh.merged_prs == [7]

    # Abort run_id releases ONLY gpu_slot_l4_0 while gpu_slot_l4_1 remains active
    ab = client.post(
        "/mcp/exec",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "abort_run", "arguments": {"run_id": run_id}},
        },
    ).json()["result"]
    assert ab["isError"] is False
    ab_payload = json.loads(ab["content"][0]["text"])
    assert ab_payload["gpu_lock"]["released_slots"] == ["gpu_slot_l4_0"]
    assert ab_payload["gpu_lock"]["pools"]["l4"]["active"] == 1
    assert len(disp.cancelled) == 1


def test_sharded_2xa100_plus_2xl4_concurrency_and_65cu_a100_foundry():
    assert "a100_foundry" in ALLOWED_TEMPLATES
    assert ALLOWED_TEMPLATES["a100_foundry"]["max_cu_budget"] == 65.0
    assert ALLOWED_TEMPLATES["a100_foundry"]["max_wall_s"] == 18000

    client, store, _, disp = _make_client(ci_green=True, fsm_intact=True, a100_slots=2, l4_slots=2)
    tok = _obtain_token(client)
    headers = {"Authorization": f"Bearer {tok['access_token']}"}

    def _call_exec(req_id: int, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        return client.post(
            "/mcp/exec",
            headers=headers,
            json={"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
        ).json()["result"]

    # 1. Dispatch two 65.0 CU A100 jobs concurrently via a100_foundry
    a1 = _call_exec(
        101,
        "dispatch_colab_wave",
        {
            "template_id": "a100_foundry",
            "gpu_tier": "A100",
            "cu_budget_limit": 65.0,
            "max_wall_s": 18000,
            "script_path": "scripts/phase22_a100_sapien_foundry_tournament.py",
        },
    )
    assert a1["isError"] is False
    a1_data = json.loads(a1["content"][0]["text"])
    assert a1_data["slot_id"] == "gpu_slot_a100_0"
    assert a1_data["cu_budget_limit"] == 65.0
    assert a1_data["max_wall_s"] == 18000

    a2 = _call_exec(
        102,
        "dispatch_colab_wave",
        {
            "template_id": "a100_foundry",
            "gpu_tier": "A100",
            "cu_budget_limit": 48.0,
            "max_wall_s": 14400,
            "script_path": "scripts/phase22_a100_sapien_foundry_tournament.py",
        },
    )
    assert a2["isError"] is False
    a2_data = json.loads(a2["content"][0]["text"])
    assert a2_data["slot_id"] == "gpu_slot_a100_1"

    # 2. A 3rd A100 job is blocked, while 2 L4 jobs STILL succeed in parallel (4 concurrent GPU jobs!)
    a3_blocked = _call_exec(
        103,
        "dispatch_colab_wave",
        {
            "template_id": "a100_foundry",
            "gpu_tier": "A100",
            "cu_budget_limit": 20.0,
            "script_path": "scripts/phase22_a100_sapien_foundry_tournament.py",
        },
    )
    assert a3_blocked["isError"] is True
    assert "GPU concurrency lock busy for pool 'a100'" in a3_blocked["content"][0]["text"]

    # Exceeding 65 CU or using T4 on a100_foundry is rejected
    over_cu = _call_exec(
        104,
        "dispatch_colab_wave",
        {
            "template_id": "a100_foundry",
            "gpu_tier": "A100",
            "cu_budget_limit": 66.0,
            "script_path": "scripts/phase22_a100_sapien_foundry_tournament.py",
        },
    )
    assert over_cu["isError"] is True
    assert "exceeds allowed range" in over_cu["content"][0]["text"]

    t4_disallowed = _call_exec(
        105,
        "dispatch_colab_wave",
        {
            "template_id": "a100_foundry",
            "gpu_tier": "T4",
            "cu_budget_limit": 10.0,
            "script_path": "scripts/phase22_a100_sapien_foundry_tournament.py",
        },
    )
    assert t4_disallowed["isError"] is True

    # Two L4 jobs dispatch cleanly while both A100 slots are busy!
    l1 = _call_exec(106, "dispatch_colab_wave", {"template_id": "phase19a_eval", "gpu_tier": "L4"})
    l2 = _call_exec(107, "dispatch_colab_wave", {"template_id": "phase19b_eval", "gpu_tier": "L4"})
    assert l1["isError"] is False
    assert l2["isError"] is False
    assert len(disp.dispatched) == 4

    lock_state = store.get_gpu_lock()
    assert lock_state["locked"] is True
    assert lock_state["active_gpu_slots"] == 4
    assert lock_state["total_gpu_slots"] == 4
    assert lock_state["pools"]["a100"]["active"] == 2
    assert lock_state["pools"]["l4"]["active"] == 2

    # 3. Releasing a2 frees ONLY gpu_slot_a100_1; legacy single-slot migration also accounted properly
    rel = store.release_gpu_lock(a2_data["run_id"])
    assert rel["released_slots"] == ["gpu_slot_a100_1"]
    assert rel["active_gpu_slots"] == 3
    assert rel["locked"] is False

    # Simulate an in-flight legacy `locks/gpu_slot` on A100: consumes the remaining 1 A100 capacity
    now = time.time()
    store.put_doc(
        "locks",
        LEGACY_SINGLE_SLOT_DOC_ID,
        {
            "locked": True,
            "run_id": "run-legacy-inflight",
            "gpu_tier": "A100",
            "cu_budget_limit": 4.0,
            "acquired_at": now,
            "expires_at": now + 1200,
        },
    )
    ok_leg, _ = store.acquire_gpu_lock("run-blocked-by-legacy", gpu_tier="A100", cu_budget_limit=10.0, max_wall_s=600)
    assert ok_leg is False
    store.release_gpu_lock("run-legacy-inflight")
    ok_after, slot_after = store.acquire_gpu_lock("run-after-legacy", gpu_tier="A100", cu_budget_limit=10.0, max_wall_s=600)
    assert ok_after is True
    assert slot_after["slot_id"] == "gpu_slot_a100_1"


def test_audit_refuses_pass_when_ci_fails():
    client, _, _, _ = _make_client(ci_green=False, fsm_intact=True)
    tok = _obtain_token(client)
    headers = {"Authorization": f"Bearer {tok['access_token']}"}
    res = client.post(
        "/mcp/audit",
        headers=headers,
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "record_supervisor_verdict",
                "arguments": {
                    "run_id": "run-x",
                    "pr_head_sha": "b" * 40,
                    "verdict": "PASS",
                    "notes": "trying to pass red CI",
                },
            },
        },
    ).json()["result"]
    assert res["isError"] is True
    assert "Wave 0 CI is not all green" in res["content"][0]["text"]


def test_dedicated_audit_client_cannot_access_exec():
    import re

    client, _, _, _ = _make_client()
    verifier, challenge = _pkce_pair()
    redirect_uri = "https://oauth-redirect.googleusercontent.com/r/audit-app"
    r = client.get(
        "/oauth/authorize",
        params={
            "client_id": "static-audit-client-id",
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "state": "audit-st",
            "scope": "mcp:audit",
        },
    )
    assert r.status_code == 200
    login_id = re.search(r'name="login_id" value="([^"]+)"', r.text).group(1)
    csrf_nonce = re.search(r'name="csrf_nonce" value="([^"]+)"', r.text).group(1)
    r2 = client.post(
        "/oauth/approve",
        data={"login_id": login_id, "csrf_nonce": csrf_nonce, "passkey": "super-secret-owner-passkey-1234"},
        follow_redirects=False,
    )
    assert r2.status_code == 303
    code = urllib.parse.parse_qs(urllib.parse.urlsplit(r2.headers["location"]).query)["code"][0]
    r3 = client.post(
        "/oauth/token",
        data={
            "grant_type": "authorization_code",
            "client_id": "static-audit-client-id",
            "client_secret": "static-audit-secret-xyz",
            "code": code,
            "redirect_uri": redirect_uri,
            "code_verifier": verifier,
        },
    )
    assert r3.status_code == 200
    audit_hdr = {"Authorization": f"Bearer {r3.json()['access_token']}"}
    assert client.post("/mcp/audit", headers=audit_hdr, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).status_code == 200
    assert client.post("/mcp/exec", headers=audit_hdr, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}).status_code == 403


def test_tool_schemas_are_gemini_compatible():
    from cloud_control.mcp_server import AUDIT_WRITE_TOOLS, EXEC_WRITE_TOOLS, READ_ONLY_TOOLS

    def _walk(node: Any, path: str) -> None:
        if not isinstance(node, dict):
            return
        assert "additionalProperties" not in node, f"Forbidden additionalProperties at {path}"
        assert "minimum" not in node and "maximum" not in node, f"Unsupported bounds at {path}"
        if "required" in node:
            assert node["required"], f"Empty required array at {path}"
        if node.get("type") == "object":
            props = node.get("properties")
            assert isinstance(props, dict) and len(props) > 0, f"Empty object schema at {path}"
            for k, v in props.items():
                _walk(v, f"{path}.{k}")
        if node.get("type") == "array" and "items" in node:
            _walk(node["items"], f"{path}[]")

    for t in READ_ONLY_TOOLS + EXEC_WRITE_TOOLS + AUDIT_WRITE_TOOLS:
        _walk(t["inputSchema"], t["name"])

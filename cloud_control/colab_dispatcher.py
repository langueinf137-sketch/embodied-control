"""Async Cloud Run Jobs Admin API v2 dispatcher for Mode A headless Colab runs."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

import httpx

from .config import GatewayConfig

RUN_API_V2 = "https://run.googleapis.com/v2"


class ColabJobDispatcher:
    """Triggers, inspects, and cancels the Cloud Run Job `embodied-colab-runner`."""

    def __init__(self, config: GatewayConfig) -> None:
        self.config = config

    def _job_resource(self) -> str:
        return (
            f"projects/{self.config.gcp_project}/locations/{self.config.gcp_region}"
            f"/jobs/{self.config.colab_job_name}"
        )

    def _get_gcp_token(self) -> str:
        import google.auth  # type: ignore
        from google.auth.transport.requests import Request  # type: ignore

        creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        if not creds.valid:
            creds.refresh(Request())
        return str(creds.token)

    async def dispatch_run(
        self,
        *,
        run_id: str,
        pr_head_sha: str,
        gpu_tier: str,
        template_id: str,
        cu_budget_limit: float,
        max_wall_s: int,
        script_path: str = "",
        slot_id: str = "",
        extra_args: Optional[Dict[str, Any]] = None,
        wait_for_wave0_ci: bool = False,
        ci_wait_timeout_s: int = 600,
    ) -> Dict[str, Any]:
        token = self._get_gcp_token()
        env_overrides = [
            {"name": "RUN_ID", "value": run_id},
            {"name": "PR_HEAD_SHA", "value": pr_head_sha},
            {"name": "GPU_TIER", "value": gpu_tier},
            {"name": "TEMPLATE_ID", "value": template_id},
            {"name": "CU_BUDGET_LIMIT", "value": str(cu_budget_limit)},
            {"name": "MAX_WALL_S", "value": str(max_wall_s)},
            {"name": "SCRIPT_PATH", "value": script_path},
            {"name": "SLOT_ID", "value": slot_id},
            {"name": "EXTRA_ARGS_JSON", "value": json.dumps(extra_args or {})},
            {"name": "WAIT_FOR_WAVE0_CI", "value": "true" if wait_for_wave0_ci else "false"},
            {"name": "CI_WAIT_TIMEOUT_S", "value": str(int(ci_wait_timeout_s))},
            {"name": "GITHUB_OWNER", "value": self.config.github_owner},
            {"name": "GITHUB_REPO", "value": self.config.github_repo},
            {"name": "GCP_PROJECT", "value": self.config.gcp_project},
            {"name": "DRIVE_ROOT_FOLDER", "value": self.config.drive_root_folder},
        ]
        extra_wait = int(ci_wait_timeout_s) if wait_for_wave0_ci else 0
        body = {
            "overrides": {
                "containerOverrides": [{"env": env_overrides}],
                "taskCount": 1,
                "timeout": f"{min(int(max_wall_s) + extra_wait + 600, 21600)}s",
            }
        }
        url = f"{RUN_API_V2}/{self._job_resource()}:run"
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                url,
                headers={"Authorization": f"Bearer {token}"},
                json=body,
            )
            resp.raise_for_status()
            op = resp.json()
        meta = op.get("metadata") or {}
        exec_name = str(meta.get("name") or op.get("name") or "")
        return {
            "dispatched": True,
            "operation_name": op.get("name"),
            "execution_name": exec_name,
        }

    async def get_execution_status(self, execution_name: str) -> Dict[str, Any]:
        if not execution_name:
            return {"status": "unknown"}
        token = self._get_gcp_token()
        url = (
            f"{RUN_API_V2}/{execution_name}"
            if execution_name.startswith("projects/")
            else f"{RUN_API_V2}/{self._job_resource()}/executions/{execution_name}"
        )
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers={"Authorization": f"Bearer {token}"})
            if resp.status_code == 404:
                return {"status": "not_found"}
            resp.raise_for_status()
            data = resp.json()
        return {
            "name": data.get("name"),
            "running_count": data.get("runningCount", 0),
            "succeeded_count": data.get("succeededCount", 0),
            "failed_count": data.get("failedCount", 0),
            "cancelled_count": data.get("cancelledCount", 0),
            "completion_time": data.get("completionTime"),
            "log_uri": data.get("logUri"),
        }

    async def cancel_execution(self, execution_name: str) -> Dict[str, Any]:
        if not execution_name:
            return {"cancelled": False, "reason": "no_execution_name"}
        token = self._get_gcp_token()
        url = (
            f"{RUN_API_V2}/{execution_name}:cancel"
            if execution_name.startswith("projects/")
            else f"{RUN_API_V2}/{self._job_resource()}/executions/{execution_name}:cancel"
        )
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, headers={"Authorization": f"Bearer {token}"}, json={})
            if resp.status_code in {200, 202}:
                return {"cancelled": True, "execution_name": execution_name}
            return {
                "cancelled": False,
                "status_code": resp.status_code,
                "detail": resp.text[:300],
            }

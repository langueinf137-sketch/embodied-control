"""Dual-path Streamable HTTP MCP JSON-RPC 2.0 server (/mcp/exec and /mcp/audit).

Enforces strict separation of execution (@EmbodiedExec) and independent audit
(@EmbodiedAudit) over a shared Firestore + GitHub + Drive + Colab Mode A control plane,
with sharded multi-slot GPU concurrency pools (2xA100 + 2xL4) and 65 CU heavy templates.
"""

from __future__ import annotations

import json
import re
import secrets
import time
from typing import Any, Dict, List, Optional, Tuple

from .colab_dispatcher import ColabJobDispatcher
from .config import (
    ALLOWED_TEMPLATES,
    FROZEN_SAFETY_FSM_SHA256,
    SCRIPT_ENTRYPOINT_TEMPLATES,
    GatewayConfig,
    gpu_tier_to_pool,
    scan_public_hygiene,
)
from .drive_client import DriveClient
from .github_client import GitHubClient
from .store import BaseStateStore

SUPPORTED_PROTOCOL_VERSIONS = {"2025-11-25", "2025-06-18", "2025-03-26"}
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
SCRIPT_PATH_RE = re.compile(r"^(?:stacks|scripts)/[A-Za-z0-9_./-]+\.py$")


def _mint_run_id() -> str:
    ts = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    return f"run-{ts}-{secrets.token_hex(3)}"


def _tool_def(
    name: str,
    description: str,
    properties: Dict[str, Any],
    required: Optional[List[str]] = None,
    *,
    read_only: bool = True,
    destructive: bool = False,
) -> Dict[str, Any]:
    schema: Dict[str, Any] = {
        "type": "object",
        "properties": properties,
    }
    if required:
        schema["required"] = required
    return {
        "name": name,
        "description": description,
        "inputSchema": schema,
        "annotations": {
            "readOnlyHint": read_only,
            "destructiveHint": destructive,
            "idempotentHint": read_only,
            "openWorldHint": False,
        },
    }


READ_ONLY_TOOLS: List[Dict[str, Any]] = [
    _tool_def(
        "list_runs_and_quota",
        "List recent embodied runs, sharded multi-slot GPU lock status (2xA100 + 2xL4), allowed Colab templates, and latest Colab CU balance snapshot.",
        {
            "limit": {
                "type": "integer",
                "description": "Max recent runs to return (1-30, default 10).",
            }
        },
        read_only=True,
    ),
    _tool_def(
        "read_repo_context",
        "Read a file, directory listing, or PR diff summary from the public embodied-control GitHub repository.",
        {
            "path": {
                "type": "string",
                "description": "Relative file or directory path (omit if querying pr_number).",
            },
            "ref": {
                "type": "string",
                "description": "Branch, tag, or commit SHA (default: main).",
            },
            "pr_number": {
                "type": "integer",
                "description": "Pull Request number to inspect metadata and changed file diffs.",
            },
        },
        read_only=True,
    ),
    _tool_def(
        "get_run_status",
        "Inspect a run's state machine stage, Wave 0 GitHub Actions CI status, Cloud Run Job execution state, and latest log tail.",
        {
            "run_id": {
                "type": "string",
                "description": "Run ID returned by submit_wave0_patchset or dispatch_colab_wave.",
            }
        },
        required=["run_id"],
        read_only=True,
    ),
    _tool_def(
        "get_drive_artifacts",
        "List private Google Drive artifacts under Embodied_AI_Cloud (returns authenticated view/download links and parsed JSON reports).",
        {
            "run_id": {
                "type": "string",
                "description": "Optional run ID (maps to runs/<run_id> when subpath is omitted).",
            },
            "subpath": {
                "type": "string",
                "description": "Optional subpath under Embodied_AI_Cloud (e.g. 'runs/<run_id>' or 'env_packs/noble').",
            },
            "include_json_reports": {
                "type": "boolean",
                "description": "If true, parse *_report.json and *_manifest.sha256.json files inline (default true).",
            },
        },
        read_only=True,
    ),
    _tool_def(
        "get_deterministic_audit",
        "Run deterministic zero-trust checks on a PR and/or run: frozen safety_fsm.py SHA-256, Wave 0 CI status, Drive manifest SHA verification, and recorded Supervisor verdict.",
        {
            "run_id": {
                "type": "string",
                "description": "Optional run ID to inspect.",
            },
            "pr_number": {
                "type": "integer",
                "description": "Optional PR number to verify directly.",
            },
        },
        read_only=True,
    ),
]

EXEC_WRITE_TOOLS: List[Dict[str, Any]] = [
    _tool_def(
        "submit_wave0_patchset",
        "Validate files against frozen-file and public-hygiene firewalls, commit atomically to a new branch via GitHub Trees API, open a Draft PR, and trigger free Wave 0 CPU CI.",
        {
            "title": {"type": "string", "description": "Commit and Draft PR title."},
            "summary": {
                "type": "string",
                "description": "Clean public summary (zero private emails, Drive IDs, or secrets).",
            },
            "branch_name": {
                "type": "string",
                "description": "Optional branch name (default auto-generated phase20/run-<id>).",
            },
            "files": {
                "type": "array",
                "description": "List of {path, content} files to create/update atomically.",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        required=["title", "summary", "files"],
        read_only=False,
        destructive=False,
    ),
    _tool_def(
        "dispatch_colab_wave",
        "Acquire atomic sharded GPU slot lock (2xA100 + 2xL4 concurrent pools) and dispatch an asynchronous Mode A headless Colab Ultra run via Cloud Run Job (<2s return).",
        {
            "template_id": {
                "type": "string",
                "enum": list(ALLOWED_TEMPLATES.keys()),
                "description": "Whitelisted experiment template (use 'a100_foundry' for up to 65 CU / 18000s heavy runs).",
            },
            "gpu_tier": {
                "type": "string",
                "enum": ["CPU", "T4", "L4", "A100"],
                "description": "Colab accelerator tier (default from template).",
            },
            "run_id": {
                "type": "string",
                "description": "Optional existing run_id from submit_wave0_patchset (auto-created if omitted).",
            },
            "pr_head_sha": {
                "type": "string",
                "description": "Optional commit SHA to run (defaults to run's PR head or main HEAD).",
            },
            "cu_budget_limit": {
                "type": "number",
                "description": "Hard Colab Compute Unit cap for this run (bounded by template ceiling, up to 65.0 CU).",
            },
            "max_wall_s": {
                "type": "integer",
                "description": "Hard wall-clock timeout in seconds (bounded by template ceiling, up to 18000s).",
            },
            "script_path": {
                "type": "string",
                "description": "Required when template_id is 'pr_script' or 'a100_foundry' (strictly stacks/**/*.py or scripts/**/*.py).",
            },
            "extra_args_json": {
                "type": "string",
                "description": "Optional JSON object string of scalar template parameters.",
            },
        },
        required=["template_id"],
        read_only=False,
        destructive=False,
    ),
    _tool_def(
        "run_experiment_pipeline",
        "One-tap full Wave 0 -> Colab GPU pipeline: validates files against frozen/hygiene firewalls, opens Draft PR, reserves a sharded GPU slot (2xA100 + 2xL4), and launches an autonomous cloud job that waits for Wave 0 CI green before running Colab (<2s async return).",
        {
            "title": {"type": "string", "description": "Commit and Draft PR title."},
            "summary": {
                "type": "string",
                "description": "Clean public summary (zero private emails, Drive IDs, or secrets).",
            },
            "files": {
                "type": "array",
                "description": "List of {path, content} files to commit atomically before CI & Colab.",
                "items": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
            "template_id": {
                "type": "string",
                "enum": list(ALLOWED_TEMPLATES.keys()),
                "description": "Whitelisted Colab experiment template to run once Wave 0 CI turns green.",
            },
            "gpu_tier": {
                "type": "string",
                "enum": ["CPU", "T4", "L4", "A100"],
                "description": "Colab accelerator tier (default from template).",
            },
            "branch_name": {
                "type": "string",
                "description": "Optional branch name (default auto-generated phase20/run-<id>).",
            },
            "cu_budget_limit": {
                "type": "number",
                "description": "Hard Colab Compute Unit cap (bounded by template ceiling, up to 65.0 CU).",
            },
            "max_wall_s": {
                "type": "integer",
                "description": "Hard Colab wall-clock timeout in seconds (bounded by template ceiling).",
            },
            "script_path": {
                "type": "string",
                "description": "Required when template_id is 'pr_script' or 'a100_foundry' (strictly stacks/**/*.py or scripts/**/*.py).",
            },
            "extra_args_json": {
                "type": "string",
                "description": "Optional JSON object string of scalar template parameters.",
            },
            "ci_wait_timeout_s": {
                "type": "integer",
                "description": "Max seconds to wait for Wave 0 CI before aborting (60-900, default 600).",
            },
        },
        required=["title", "summary", "files", "template_id"],
        read_only=False,
        destructive=False,
    ),
    _tool_def(
        "approve_merge_and_tag",
        "Squash-merge a Draft PR into main and optionally tag it. Server strictly requires green Wave 0 CI, intact safety_fsm.py SHA-256, and an independent @EmbodiedAudit PASS verdict pinned to pr_head_sha.",
        {
            "run_id": {"type": "string", "description": "Run ID associated with the PR."},
            "pr_number": {"type": "integer", "description": "PR number to merge."},
            "expected_head_sha": {
                "type": "string",
                "description": "Exact audited PR head SHA to pin during merge.",
            },
            "tag_name": {
                "type": "string",
                "description": "Optional release tag name (e.g. v0.20.1).",
            },
        },
        required=["run_id", "pr_number", "expected_head_sha"],
        read_only=False,
        destructive=True,
    ),
    _tool_def(
        "abort_run",
        "Cancel an active Cloud Run Colab execution, mark the run ABORTED, and release its sharded Firestore GPU concurrency slot.",
        {
            "run_id": {"type": "string", "description": "Run ID to abort."},
            "force_release_lock": {
                "type": "boolean",
                "description": "Force-release the run's assigned GPU slot even if run_id mismatches (default false).",
            },
        },
        required=["run_id"],
        read_only=False,
        destructive=True,
    ),
]

AUDIT_WRITE_TOOLS: List[Dict[str, Any]] = [
    _tool_def(
        "record_supervisor_verdict",
        "Record an independent Wave 3 Supervisor PASS or REJECT verdict pinned to pr_head_sha. Server re-verifies Wave 0 CI green and safety_fsm.py SHA-256 before accepting PASS.",
        {
            "run_id": {"type": "string", "description": "Run ID being audited."},
            "pr_number": {"type": "integer", "description": "Optional PR number being audited."},
            "pr_head_sha": {
                "type": "string",
                "description": "Exact 40-char commit SHA this verdict applies to.",
            },
            "verdict": {
                "type": "string",
                "enum": ["PASS", "REJECT"],
                "description": "Independent audit verdict.",
            },
            "notes": {
                "type": "string",
                "description": "Concise evidence-backed audit findings.",
            },
            "post_clean_pr_summary": {
                "type": "boolean",
                "description": "If true and pr_number is set, post a 3-line zero-private-info summary on the Draft PR (triggers GitHub email/App alert).",
            },
        },
        required=["run_id", "pr_head_sha", "verdict", "notes"],
        read_only=False,
        destructive=False,
    )
]


class EmbodiedMCPServer:
    """Handles MCP JSON-RPC 2.0 requests for role='exec' or role='audit'."""

    def __init__(
        self,
        config: GatewayConfig,
        store: BaseStateStore,
        github: GitHubClient,
        drive: DriveClient,
        dispatcher: ColabJobDispatcher,
    ) -> None:
        self.config = config
        self.store = store
        self.github = github
        self.drive = drive
        self.dispatcher = dispatcher

    def tools_for_role(self, role: str) -> List[Dict[str, Any]]:
        if role == "exec":
            return READ_ONLY_TOOLS + EXEC_WRITE_TOOLS
        if role == "audit":
            return READ_ONLY_TOOLS + AUDIT_WRITE_TOOLS
        raise ValueError(f"Unknown MCP role: {role}")

    async def handle_jsonrpc(self, role: str, payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process a single JSON-RPC 2.0 request. Returns None for notifications."""
        jsonrpc = payload.get("jsonrpc")
        method = payload.get("method")
        req_id = payload.get("id")
        params = payload.get("params") or {}

        if jsonrpc != "2.0" or not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request"},
            }

        if req_id is None and str(method).startswith("notifications/"):
            return None

        if method == "initialize":
            client_ver = str(params.get("protocolVersion") or DEFAULT_PROTOCOL_VERSION)
            chosen_ver = (
                client_ver if client_ver in SUPPORTED_PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
            )
            server_name = "embodied-exec-mcp" if role == "exec" else "embodied-audit-mcp"
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": chosen_ver,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": server_name, "version": "0.23.0"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.tools_for_role(role)},
            }

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            args = params.get("arguments") or {}
            allowed_names = {t["name"] for t in self.tools_for_role(role)}
            if tool_name not in allowed_names:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32601,
                        "message": f"Tool '{tool_name}' is not available on /mcp/{role}",
                    },
                }
            try:
                result_obj = await self._dispatch_tool(tool_name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(result_obj, ensure_ascii=False, indent=2),
                            }
                        ],
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {"error": type(exc).__name__, "detail": str(exc)},
                                    ensure_ascii=False,
                                ),
                            }
                        ],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    async def _dispatch_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "list_runs_and_quota":
            return await self._tool_list_runs_and_quota(args)
        if name == "read_repo_context":
            return await self._tool_read_repo_context(args)
        if name == "get_run_status":
            return await self._tool_get_run_status(args)
        if name == "get_drive_artifacts":
            return await self._tool_get_drive_artifacts(args)
        if name == "get_deterministic_audit":
            return await self._tool_get_deterministic_audit(args)
        if name == "submit_wave0_patchset":
            return await self._tool_submit_wave0_patchset(args)
        if name == "dispatch_colab_wave":
            return await self._tool_dispatch_colab_wave(args)
        if name == "run_experiment_pipeline":
            return await self._tool_run_experiment_pipeline(args)
        if name == "approve_merge_and_tag":
            return await self._tool_approve_merge_and_tag(args)
        if name == "abort_run":
            return await self._tool_abort_run(args)
        if name == "record_supervisor_verdict":
            return await self._tool_record_supervisor_verdict(args)
        raise ValueError(f"Unhandled tool: {name}")

    async def _tool_list_runs_and_quota(self, args: Dict[str, Any]) -> Dict[str, Any]:
        limit = max(1, min(int(args.get("limit", 10)), 30))
        runs = self.store.list_docs("runs", limit=limit, order_by="updated_at", descending=True)
        gpu_lock = self.store.get_gpu_lock()
        colab_meta = self.store.get_doc("meta", "colab_quota") or {}
        return {
            "repo": f"{self.config.github_owner}/{self.config.github_repo}",
            "github_write_enabled": self.config.github_write_enabled,
            "drive_connected": self.drive.configured,
            "gpu_lock": gpu_lock,
            "gpu_pool_capacities": self.config.gpu_pool_capacities(),
            "hard_cu_budget_ceiling": self.config.hard_cu_budget_ceiling,
            "colab_quota_snapshot": colab_meta,
            "allowed_templates": {
                k: {
                    "description": v["description"],
                    "default_gpu": v["default_gpu"],
                    "allowed_gpus": v["allowed_gpus"],
                    "max_cu_budget": v["max_cu_budget"],
                    "max_wall_s": v["max_wall_s"],
                }
                for k, v in ALLOWED_TEMPLATES.items()
            },
            "recent_runs": [
                {
                    "run_id": r.get("run_id"),
                    "status": r.get("status"),
                    "template_id": r.get("template_id"),
                    "gpu_tier": r.get("gpu_tier"),
                    "slot_id": r.get("slot_id"),
                    "pr_number": r.get("pr_number"),
                    "pr_head_sha": r.get("pr_head_sha"),
                    "updated_at": r.get("updated_at"),
                }
                for r in runs
            ],
        }

    async def _tool_read_repo_context(self, args: Dict[str, Any]) -> Dict[str, Any]:
        pr_number = args.get("pr_number")
        if pr_number is not None:
            pr_info = await self.github.get_pr_summary(int(pr_number))
            ci_info = await self.github.get_ci_status(pr_info["head_sha"])
            return {"pr": pr_info, "wave0_ci": ci_info}
        path = str(args.get("path", "")).strip()
        ref = str(args.get("ref", "main")).strip() or "main"
        return await self.github.read_file(path, ref=ref)

    async def _tool_get_run_status(self, args: Dict[str, Any]) -> Dict[str, Any]:
        run_id = str(args["run_id"]).strip()
        doc = self.store.get_doc("runs", run_id)
        if not doc:
            raise KeyError(f"Run not found: {run_id}")
        out = dict(doc)
        if doc.get("pr_head_sha"):
            try:
                out["wave0_ci"] = await self.github.get_ci_status(str(doc["pr_head_sha"]))
            except Exception as exc:
                out["wave0_ci_error"] = str(exc)
        if doc.get("execution_name"):
            try:
                out["cloud_run_execution"] = await self.dispatcher.get_execution_status(
                    str(doc["execution_name"])
                )
            except Exception as exc:
                out["cloud_run_execution_error"] = str(exc)
        return out

    async def _tool_get_drive_artifacts(self, args: Dict[str, Any]) -> Dict[str, Any]:
        subpath = str(args.get("subpath", "")).strip()
        run_id = str(args.get("run_id", "")).strip()
        if not subpath and run_id:
            subpath = f"runs/{run_id}"
        include_json = bool(args.get("include_json_reports", True))
        listing = await self.drive.list_artifacts(subpath)
        parsed_reports: Dict[str, Any] = {}
        if include_json and listing.get("found"):
            for f in listing.get("files", []):
                fname = str(f.get("name", ""))
                if not f.get("is_folder") and (
                    fname.endswith("_report.json")
                    or fname.endswith("_manifest.sha256.json")
                    or fname.endswith("_runtime_meta.json")
                ):
                    try:
                        parsed_reports[fname] = await self.drive.read_json_file(f["id"])
                    except Exception as exc:
                        parsed_reports[fname] = {"parse_error": str(exc)}
        listing["parsed_reports"] = parsed_reports
        return listing

    async def _tool_get_deterministic_audit(self, args: Dict[str, Any]) -> Dict[str, Any]:
        run_id = str(args.get("run_id") or "").strip()
        pr_number_arg = args.get("pr_number")
        pr_number: Optional[int] = int(pr_number_arg) if pr_number_arg is not None else None

        run_doc = self.store.get_doc("runs", run_id) if run_id else None
        if run_doc and pr_number is None and run_doc.get("pr_number") is not None:
            pr_number = int(run_doc["pr_number"])

        commit_sha = ""
        changed_files_count: Optional[int] = None
        if pr_number is not None:
            pr_info = await self.github.get_pr_summary(pr_number)
            commit_sha = str(pr_info["head_sha"])
            changed_files_count = len(pr_info.get("changed_files", []))
        elif run_doc and run_doc.get("pr_head_sha"):
            commit_sha = str(run_doc["pr_head_sha"])
        else:
            commit_sha = await self.github.get_branch_head_sha("main")

        fsm_info = await self.github.verify_safety_fsm_sha(ref=commit_sha)
        ci_info = await self.github.get_ci_status(commit_sha)

        drive_manifest: Optional[Dict[str, Any]] = None
        manifest_ok = True
        if run_id and self.drive.configured:
            try:
                listing = await self.drive.list_artifacts(f"runs/{run_id}")
                if listing.get("found"):
                    for f in listing.get("files", []):
                        fname = str(f.get("name", ""))
                        if not f.get("is_folder") and fname.endswith("_manifest.sha256.json"):
                            drive_manifest = await self.drive.read_json_file(f["id"])
                            manifest_ok = bool(
                                drive_manifest.get("all_verified") is True
                                and drive_manifest.get("safety_fsm_sha256")
                                == FROZEN_SAFETY_FSM_SHA256
                            )
                            break
            except Exception as exc:
                drive_manifest = {"error": str(exc)}
                manifest_ok = False

        supervisor_audit: Optional[Dict[str, Any]] = None
        if run_id and commit_sha:
            supervisor_audit = self.store.get_doc("audits", f"{run_id}_{commit_sha}")

        return {
            "run_id": run_id or None,
            "pr_number": pr_number,
            "commit_sha": commit_sha,
            "safety_fsm": fsm_info,
            "wave0_ci": ci_info,
            "deterministic_gate_pass": bool(
                fsm_info.get("intact") and ci_info.get("all_green") and manifest_ok
            ),
            "drive_manifest": drive_manifest,
            "supervisor_audit": supervisor_audit,
            "changed_files_count": changed_files_count,
        }

    async def _tool_submit_wave0_patchset(self, args: Dict[str, Any]) -> Dict[str, Any]:
        title = str(args.get("title") or "").strip()
        summary = str(args.get("summary") or "").strip()
        files = list(args.get("files") or [])
        if not title or not summary or not files:
            raise ValueError("title, summary, and non-empty files are required")

        run_id = _mint_run_id()
        branch_name = str(args.get("branch_name") or "").strip() or f"phase20/{run_id}"

        pr_res = await self.github.submit_wave0_patchset(
            branch_name=branch_name,
            title=title,
            summary=summary,
            files=files,
        )
        now = time.time()
        run_doc = {
            "run_id": run_id,
            "status": "WAVE0_CI_RUNNING",
            "branch": pr_res["branch"],
            "pr_number": pr_res["pr_number"],
            "pr_url": pr_res["pr_url"],
            "pr_head_sha": pr_res["pr_head_sha"],
            "files_count": pr_res["files_count"],
            "created_at": now,
            "updated_at": now,
        }
        self.store.put_doc("runs", run_id, run_doc)
        return {
            "run_id": run_id,
            "status": "WAVE0_CI_RUNNING",
            **pr_res,
        }

    def _validate_and_normalize_colab_spec(
        self, args: Dict[str, Any]
    ) -> Tuple[str, str, float, int, str, Dict[str, Any]]:
        template_id = str(args.get("template_id") or "").strip()
        if template_id not in ALLOWED_TEMPLATES:
            raise ValueError(f"Template not whitelisted: {template_id}")
        tpl = ALLOWED_TEMPLATES[template_id]

        gpu_tier = str(args.get("gpu_tier") or tpl["default_gpu"]).strip().upper()
        if gpu_tier not in tpl["allowed_gpus"]:
            raise ValueError(
                f"GPU tier '{gpu_tier}' is not allowed for template '{template_id}' "
                f"(allowed: {tpl['allowed_gpus']})"
            )

        max_cu = min(float(tpl["max_cu_budget"]), float(self.config.hard_cu_budget_ceiling))
        req_cu = float(args.get("cu_budget_limit") or tpl.get("default_cu_budget", 3.5))
        if req_cu <= 0 or req_cu > max_cu:
            raise ValueError(
                f"cu_budget_limit={req_cu} exceeds allowed range (0, {max_cu}] for '{template_id}'"
            )

        max_wall_ceiling = int(tpl["max_wall_s"])
        req_wall = int(args.get("max_wall_s") or tpl.get("default_max_wall_s", 3600))
        effective_wall_s = max(60, min(req_wall, max_wall_ceiling))

        script_path = str(args.get("script_path") or "").strip()
        if template_id in SCRIPT_ENTRYPOINT_TEMPLATES:
            if not script_path or not SCRIPT_PATH_RE.match(script_path) or ".." in script_path:
                raise ValueError(
                    f"Template '{template_id}' requires script_path matching stacks/**/*.py or scripts/**/*.py"
                )
        else:
            script_path = ""

        raw_extra = args.get("extra_args")
        if raw_extra is None and args.get("extra_args_json"):
            raw_extra = json.loads(str(args["extra_args_json"]))
        extra_args = raw_extra if isinstance(raw_extra, dict) else {}

        return template_id, gpu_tier, req_cu, effective_wall_s, script_path, extra_args

    async def _tool_dispatch_colab_wave(self, args: Dict[str, Any]) -> Dict[str, Any]:
        template_id, gpu_tier, cu_limit, max_wall_s, script_path, extra_args = (
            self._validate_and_normalize_colab_spec(args)
        )

        run_id = str(args.get("run_id") or "").strip()
        existing_doc = self.store.get_doc("runs", run_id) if run_id else None
        if run_id and not existing_doc:
            raise KeyError(f"Run not found: {run_id}")
        if not run_id:
            run_id = _mint_run_id()

        pr_head_sha = str(args.get("pr_head_sha") or "").strip()
        if not pr_head_sha:
            if existing_doc and existing_doc.get("pr_head_sha"):
                pr_head_sha = str(existing_doc["pr_head_sha"])
            else:
                pr_head_sha = await self.github.get_branch_head_sha("main")

        fsm_check = await self.github.verify_safety_fsm_sha(ref=pr_head_sha)
        if not fsm_check.get("intact"):
            raise RuntimeError("Refusing Colab dispatch: frozen safety_fsm.py SHA-256 mismatch.")

        if existing_doc and existing_doc.get("pr_number"):
            ci_info = await self.github.get_ci_status(pr_head_sha)
            if not ci_info.get("all_green"):
                raise RuntimeError(
                    f"Refusing Colab dispatch: Wave 0 CI is not all green on {pr_head_sha[:10]}."
                )

        acquired, lock_info = self.store.acquire_gpu_lock(
            run_id,
            gpu_tier=gpu_tier,
            cu_budget_limit=cu_limit,
            max_wall_s=max_wall_s,
        )
        if not acquired:
            pool = gpu_tier_to_pool(gpu_tier)
            raise RuntimeError(
                f"GPU concurrency lock busy for pool '{pool}': {json.dumps(lock_info)}"
            )

        slot_id = str(lock_info.get("slot_id") or "")
        now = time.time()
        self.store.update_doc(
            "runs",
            run_id,
            {
                "run_id": run_id,
                "pr_head_sha": pr_head_sha,
                "template_id": template_id,
                "gpu_tier": gpu_tier,
                "gpu_pool": lock_info.get("pool") or gpu_tier_to_pool(gpu_tier),
                "slot_id": slot_id,
                "cu_budget_limit": cu_limit,
                "max_wall_s": max_wall_s,
                "script_path": script_path or None,
                "status": "COLAB_DISPATCHING",
                "created_at": (existing_doc or {}).get("created_at", now),
                "updated_at": now,
            },
        )
        try:
            disp = await self.dispatcher.dispatch_run(
                run_id=run_id,
                pr_head_sha=pr_head_sha,
                gpu_tier=gpu_tier,
                template_id=template_id,
                cu_budget_limit=cu_limit,
                max_wall_s=max_wall_s,
                script_path=script_path,
                slot_id=slot_id,
                extra_args=extra_args,
            )
        except Exception:
            self.store.release_gpu_lock(run_id, slot_id=slot_id or None)
            raise

        self.store.update_doc(
            "runs",
            run_id,
            {
                "status": "COLAB_DISPATCHED",
                "execution_name": disp.get("execution_name"),
                "updated_at": time.time(),
            },
        )
        return {
            "run_id": run_id,
            "status": "COLAB_DISPATCHED",
            "pr_head_sha": pr_head_sha,
            "template_id": template_id,
            "gpu_tier": gpu_tier,
            "slot_id": slot_id,
            "gpu_lock": lock_info,
            "cu_budget_limit": cu_limit,
            "max_wall_s": max_wall_s,
            **disp,
        }

    async def _tool_run_experiment_pipeline(self, args: Dict[str, Any]) -> Dict[str, Any]:
        template_id, gpu_tier, cu_limit, max_wall_s, script_path, extra_args = (
            self._validate_and_normalize_colab_spec(args)
        )
        ci_wait_timeout_s = max(60, min(int(args.get("ci_wait_timeout_s") or 600), 900))

        # Pre-check pool capacity before opening PR so we fail fast if all slots in pool are saturated.
        pool = gpu_tier_to_pool(gpu_tier)
        lock_snap = self.store.get_gpu_lock()
        pool_info = (lock_snap.get("pools") or {}).get(pool) or {}
        if pool_info.get("saturated"):
            raise RuntimeError(
                f"GPU concurrency lock busy for pool '{pool}': {json.dumps(pool_info)}"
            )

        pr_out = await self._tool_submit_wave0_patchset(args)
        run_id = str(pr_out["run_id"])
        pr_head_sha = str(pr_out["pr_head_sha"])

        acquired, lock_info = self.store.acquire_gpu_lock(
            run_id,
            gpu_tier=gpu_tier,
            cu_budget_limit=cu_limit,
            max_wall_s=max_wall_s + ci_wait_timeout_s,
        )
        if not acquired:
            raise RuntimeError(
                f"GPU concurrency lock busy for pool '{pool}': {json.dumps(lock_info)}"
            )

        slot_id = str(lock_info.get("slot_id") or "")
        try:
            disp = await self.dispatcher.dispatch_run(
                run_id=run_id,
                pr_head_sha=pr_head_sha,
                gpu_tier=gpu_tier,
                template_id=template_id,
                cu_budget_limit=cu_limit,
                max_wall_s=max_wall_s,
                script_path=script_path,
                slot_id=slot_id,
                extra_args=extra_args,
                wait_for_wave0_ci=True,
                ci_wait_timeout_s=ci_wait_timeout_s,
            )
        except Exception:
            self.store.release_gpu_lock(run_id, slot_id=slot_id or None)
            raise

        self.store.update_doc(
            "runs",
            run_id,
            {
                "status": "PIPELINE_DISPATCHED",
                "template_id": template_id,
                "gpu_tier": gpu_tier,
                "gpu_pool": pool,
                "slot_id": slot_id,
                "cu_budget_limit": cu_limit,
                "max_wall_s": max_wall_s,
                "script_path": script_path or None,
                "execution_name": disp.get("execution_name"),
                "updated_at": time.time(),
            },
        )
        return {
            **pr_out,
            "status": "PIPELINE_DISPATCHED",
            "template_id": template_id,
            "gpu_tier": gpu_tier,
            "slot_id": slot_id,
            "gpu_lock": lock_info,
            "cu_budget_limit": cu_limit,
            "max_wall_s": max_wall_s,
            **disp,
        }

    async def _tool_approve_merge_and_tag(self, args: Dict[str, Any]) -> Dict[str, Any]:
        run_id = str(args["run_id"]).strip()
        pr_number = int(args["pr_number"])
        expected_head_sha = str(args["expected_head_sha"]).strip()
        tag_name = str(args.get("tag_name") or "").strip() or None

        audit_id = f"{run_id}_{expected_head_sha}"
        audit_doc = self.store.get_doc("audits", audit_id)
        if not audit_doc or audit_doc.get("verdict") != "PASS":
            raise PermissionError(
                f"Merge blocked: independent @EmbodiedAudit PASS verdict required for {audit_id}."
            )
        if audit_doc.get("pr_head_sha") != expected_head_sha:
            raise PermissionError("Merge blocked: audited SHA does not match expected_head_sha.")

        fsm = await self.github.verify_safety_fsm_sha(ref=expected_head_sha)
        if not fsm.get("intact"):
            raise RuntimeError("Merge blocked: frozen safety_fsm.py SHA-256 mismatch.")

        ci = await self.github.get_ci_status(expected_head_sha)
        if not ci.get("all_green"):
            raise RuntimeError("Merge blocked: Wave 0 CI is not all green.")

        merge_res = await self.github.merge_and_tag(
            pr_number=pr_number,
            expected_head_sha=expected_head_sha,
            tag_name=tag_name,
        )
        self.store.update_doc(
            "runs",
            run_id,
            {
                "status": "MERGED_AND_TAGGED" if tag_name else "MERGED",
                "merged_sha": merge_res.get("merged_sha"),
                "tag_name": merge_res.get("tag_name"),
                "updated_at": time.time(),
            },
        )
        return merge_res

    async def _tool_abort_run(self, args: Dict[str, Any]) -> Dict[str, Any]:
        run_id = str(args["run_id"]).strip()
        force_release = bool(args.get("force_release_lock", False))
        doc = self.store.get_doc("runs", run_id) or {}
        exec_name = str(doc.get("execution_name") or "")
        slot_id = str(doc.get("slot_id") or "") or None

        cancel_res: Dict[str, Any] = {"cancelled": False, "reason": "no_execution_name"}
        if exec_name:
            cancel_res = await self.dispatcher.cancel_execution(exec_name)

        lock_res = self.store.release_gpu_lock(
            run_id,
            force=force_release,
            slot_id=slot_id,
        )
        if doc:
            self.store.update_doc(
                "runs",
                run_id,
                {
                    "status": "ABORTED",
                    "updated_at": time.time(),
                },
            )
        return {
            "run_id": run_id,
            "status": "ABORTED",
            "cancel_result": cancel_res,
            "gpu_lock": lock_res,
        }

    async def _tool_record_supervisor_verdict(self, args: Dict[str, Any]) -> Dict[str, Any]:
        run_id = str(args["run_id"]).strip()
        pr_head_sha = str(args["pr_head_sha"]).strip()
        verdict = str(args["verdict"]).strip().upper()
        notes = str(args["notes"]).strip()
        pr_number_arg = args.get("pr_number")
        pr_number = int(pr_number_arg) if pr_number_arg is not None else None
        post_summary = bool(args.get("post_clean_pr_summary", False))

        if verdict not in {"PASS", "REJECT"}:
            raise ValueError("verdict must be 'PASS' or 'REJECT'")
        if len(pr_head_sha) != 40:
            raise ValueError("pr_head_sha must be an exact 40-char commit SHA")

        hygiene_err = scan_public_hygiene("AUDIT_NOTES.md", notes)
        if hygiene_err:
            raise ValueError(f"Audit notes blocked by hygiene gate: {hygiene_err}")

        fsm = await self.github.verify_safety_fsm_sha(ref=pr_head_sha)
        ci = await self.github.get_ci_status(pr_head_sha)

        if verdict == "PASS":
            if not fsm.get("intact"):
                raise RuntimeError("Cannot record PASS: frozen safety_fsm.py SHA-256 mismatch.")
            if not ci.get("all_green"):
                raise RuntimeError("Cannot record PASS: Wave 0 CI is not all green.")

        audit_id = f"{run_id}_{pr_head_sha}"
        now = time.time()
        audit_doc = {
            "audit_id": audit_id,
            "run_id": run_id,
            "pr_number": pr_number,
            "pr_head_sha": pr_head_sha,
            "verdict": verdict,
            "notes": notes,
            "safety_fsm_intact": bool(fsm.get("intact")),
            "wave0_ci_green": bool(ci.get("all_green")),
            "recorded_at": now,
        }
        self.store.put_doc("audits", audit_id, audit_doc)

        if self.store.get_doc("runs", run_id):
            self.store.update_doc(
                "runs",
                run_id,
                {
                    "audit_verdict": verdict,
                    "audited_sha": pr_head_sha,
                    "updated_at": now,
                },
            )

        comment_res: Optional[Dict[str, Any]] = None
        if post_summary and pr_number is not None:
            summary_lines = [
                f"**`@EmbodiedAudit` Verdict**: `{verdict}` on `{pr_head_sha[:10]}`",
                f"- Frozen `safety_fsm.py` SHA-256 intact: `{bool(fsm.get('intact'))}` | Wave 0 CI green: `{bool(ci.get('all_green'))}`",
                f"- Findings: {notes[:280]}",
            ]
            comment_res = await self.github.post_clean_pr_summary(pr_number, summary_lines)

        return {
            **audit_doc,
            "pr_comment": comment_res,
        }

"""Dual-path Streamable HTTP MCP JSON-RPC 2.0 server (/mcp/exec and /mcp/audit).

Enforces strict separation of execution (@EmbodiedExec) and independent audit
(@EmbodiedAudit) over a shared Firestore + GitHub + Drive + Colab Mode A control plane.
"""

from __future__ import annotations

import json
import re
import secrets
import time
from typing import Any, Dict, List, Optional

from .colab_dispatcher import ColabJobDispatcher
from .config import (
    ALLOWED_TEMPLATES,
    FROZEN_SAFETY_FSM_SHA256,
    GatewayConfig,
    scan_public_hygiene,
)
from .drive_client import DriveClient
from .github_client import GitHubClient
from .store import BaseStateStore

SUPPORTED_PROTOCOL_VERSIONS = {"2025-11-25", "2025-06-18", "2025-03-26"}
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
SCRIPT_PATH_RE = re.compile(r"^(?:stacks|scripts)/[A-Za-z0-9_./-]+\.py$")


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
        "List recent Phase 20 embodied runs, active GPU lock status, allowed Colab templates, and latest Colab CU balance snapshot.",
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
        "Acquire atomic GPU lock (max 1 concurrent) and dispatch an asynchronous Mode A headless Colab Ultra run via Cloud Run Job (<2s return).",
        {
            "template_id": {
                "type": "string",
                "enum": list(ALLOWED_TEMPLATES.keys()),
                "description": "Whitelisted experiment template.",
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
                "description": "Hard Colab Compute Unit cap for this run (bounded by template ceiling).",
            },
            "max_wall_s": {
                "type": "integer",
                "description": "Hard wall-clock timeout in seconds (bounded by template ceiling).",
            },
            "script_path": {
                "type": "string",
                "description": "Required only when template_id='pr_script' (must match stacks/**/*.py or scripts/**/*.py).",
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
        "One-tap full Wave 0 -> Colab GPU pipeline: validates files against frozen/hygiene firewalls, opens Draft PR, and launches an autonomous cloud job that waits for Wave 0 CI green, then automatically runs Colab and uploads Drive reports (<2s async return).",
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
            "cu_budget_limit": {
                "type": "number",
                "description": "Hard Colab Compute Unit cap (bounded by template ceiling).",
            },
            "max_wall_s": {
                "type": "integer",
                "description": "Hard Colab wall-clock timeout in seconds (bounded by template ceiling).",
            },
            "script_path": {
                "type": "string",
                "description": "Required when template_id='pr_script' (must match stacks/**/*.py or scripts/**/*.py).",
            },
            "extra_args_json": {
                "type": "string",
                "description": "Optional JSON object string of scalar template parameters.",
            },
            "branch_name": {
                "type": "string",
                "description": "Optional branch name (default auto-generated phase20/run-<id>).",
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
        "Cancel an active Cloud Run Colab execution, mark the run ABORTED, and release the Firestore GPU concurrency lock.",
        {
            "run_id": {"type": "string", "description": "Run ID to abort."},
            "force_release_lock": {
                "type": "boolean",
                "description": "Force-release the GPU lock even if run_id mismatches (default false).",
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

        # Notifications have no id and expect no JSON-RPC response body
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
                    "serverInfo": {"name": server_name, "version": "0.20.0"},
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
        run_id = str(args.get("run_id", "")).strip()
        pr_number = args.get("pr_number")
        run_doc = self.store.get_doc("runs", run_id) if run_id else None
        if pr_number is None and run_doc:
            pr_number = run_doc.get("pr_number")

        ref = "main"
        pr_summary = None
        if pr_number is not None:
            pr_summary = await self.github.get_pr_summary(int(pr_number))
            ref = str(pr_summary["head_sha"])
        elif run_doc and run_doc.get("pr_head_sha"):
            ref = str(run_doc["pr_head_sha"])
        else:
            ref = await self.github.get_branch_head_sha("main")

        fsm = await self.github.verify_safety_fsm_sha(ref=ref)
        ci = await self.github.get_ci_status(ref)

        drive_manifest = None
        if run_id and self.drive.configured:
            try:
                arts = await self._tool_get_drive_artifacts(
                    {"run_id": run_id, "include_json_reports": True}
                )
                for k, v in (arts.get("parsed_reports") or {}).items():
                    if k.endswith("_manifest.sha256.json"):
                        drive_manifest = v
                        break
            except Exception as exc:
                drive_manifest = {"error": str(exc)}

        audit_doc = (
            self.store.get_doc("audits", f"{run_id}_{ref}") if run_id else None
        )
        deterministic_pass = bool(fsm.get("intact")) and bool(ci.get("all_green"))
        return {
            "run_id": run_id or None,
            "pr_number": pr_number,
            "commit_sha": ref,
            "safety_fsm": fsm,
            "wave0_ci": ci,
            "deterministic_gate_pass": deterministic_pass,
            "drive_manifest": drive_manifest,
            "supervisor_audit": audit_doc,
            "changed_files_count": len((pr_summary or {}).get("changed_files", [])),
        }

    async def _tool_submit_wave0_patchset(self, args: Dict[str, Any]) -> Dict[str, Any]:
        run_id = f"run-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{secrets.token_hex(3)}"
        branch = str(args.get("branch_name") or f"phase20/{run_id}").strip()
        if not re.match(r"^[A-Za-z0-9._/-]{3,80}$", branch) or branch in {"main", "master"}:
            raise ValueError(f"Invalid branch name: {branch}")
        res = await self.github.submit_wave0_patchset(
            branch_name=branch,
            title=str(args["title"]).strip(),
            summary=str(args["summary"]).strip(),
            files=list(args["files"]),
        )
        now = time.time()
        self.store.put_doc(
            "runs",
            run_id,
            {
                "run_id": run_id,
                "status": "WAVE0_CI_RUNNING",
                "branch": res["branch"],
                "pr_number": res["pr_number"],
                "pr_url": res["pr_url"],
                "pr_head_sha": res["pr_head_sha"],
                "files_count": res["files_count"],
                "created_at": now,
                "updated_at": now,
            },
        )
        return {"run_id": run_id, **res}

    async def _tool_dispatch_colab_wave(self, args: Dict[str, Any]) -> Dict[str, Any]:
        template_id = str(args["template_id"]).strip()
        if template_id not in ALLOWED_TEMPLATES:
            raise ValueError(f"Unknown template_id: {template_id}")
        tpl = ALLOWED_TEMPLATES[template_id]

        gpu_tier = str(args.get("gpu_tier") or tpl["default_gpu"]).strip().upper()
        if gpu_tier not in tpl["allowed_gpus"]:
            raise ValueError(
                f"gpu_tier '{gpu_tier}' not allowed for '{template_id}' (allowed: {tpl['allowed_gpus']})"
            )

        cu_limit = float(args.get("cu_budget_limit") or tpl["default_cu_budget"])
        cu_ceiling = min(float(tpl["max_cu_budget"]), self.config.hard_cu_budget_ceiling)
        if cu_limit <= 0 or cu_limit > cu_ceiling:
            raise ValueError(f"cu_budget_limit must be in (0, {cu_ceiling}]")

        max_wall_s = int(args.get("max_wall_s") or tpl["default_max_wall_s"])
        if max_wall_s < 60 or max_wall_s > int(tpl["max_wall_s"]):
            raise ValueError(f"max_wall_s must be in [60, {tpl['max_wall_s']}]")

        script_path = str(args.get("script_path") or "").strip()
        if template_id == "pr_script":
            if not SCRIPT_PATH_RE.match(script_path) or ".." in script_path:
                raise ValueError(
                    "pr_script requires script_path matching ^(stacks|scripts)/[A-Za-z0-9_./-]+\\.py$"
                )

        run_id = str(args.get("run_id") or "").strip()
        existing = self.store.get_doc("runs", run_id) if run_id else None
        if not run_id:
            run_id = f"run-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{secrets.token_hex(3)}"

        pr_head_sha = str(
            args.get("pr_head_sha") or (existing or {}).get("pr_head_sha") or ""
        ).strip()
        if not pr_head_sha:
            pr_head_sha = await self.github.get_branch_head_sha("main")

        # Require Wave 0 CI GREEN on target commit before burning any GPU CU
        ci = await self.github.get_ci_status(pr_head_sha)
        if not ci.get("all_green"):
            raise RuntimeError(
                f"Blocked Colab dispatch: Wave 0 CI is not green on commit {pr_head_sha} "
                f"(status={ci.get('check_runs')}). Wait for Wave 0 CI success first."
            )

        locked, lock_state = self.store.acquire_gpu_lock(
            run_id,
            gpu_tier=gpu_tier,
            cu_budget_limit=cu_limit,
            max_wall_s=max_wall_s,
        )
        if not locked:
            raise RuntimeError(
                f"GPU concurrency lock busy (held by run_id={lock_state.get('run_id')}, "
                f"gpu_tier={lock_state.get('gpu_tier')}). Wait or abort_run first."
            )

        now = time.time()
        self.store.update_doc(
            "runs",
            run_id,
            {
                "run_id": run_id,
                "status": "COLAB_DISPATCHED",
                "template_id": template_id,
                "gpu_tier": gpu_tier,
                "pr_head_sha": pr_head_sha,
                "cu_budget_limit": cu_limit,
                "max_wall_s": max_wall_s,
                "script_path": script_path,
                "created_at": (existing or {}).get("created_at", now),
                "updated_at": now,
            },
        )
        raw_extra = args.get("extra_args")
        if raw_extra is None and args.get("extra_args_json"):
            raw_extra = json.loads(str(args["extra_args_json"]))
        try:
            disp = await self.dispatcher.dispatch_run(
                run_id=run_id,
                pr_head_sha=pr_head_sha,
                gpu_tier=gpu_tier,
                template_id=template_id,
                cu_budget_limit=cu_limit,
                max_wall_s=max_wall_s,
                script_path=script_path,
                extra_args=raw_extra if isinstance(raw_extra, dict) else {},
            )
        except Exception:
            self.store.release_gpu_lock(run_id)
            self.store.update_doc("runs", run_id, {"status": "DISPATCH_FAILED", "updated_at": time.time()})
            raise

        self.store.update_doc(
            "runs",
            run_id,
            {
                "execution_name": disp.get("execution_name"),
                "updated_at": time.time(),
            },
        )
        return {
            "run_id": run_id,
            "status": "COLAB_DISPATCHED",
            "template_id": template_id,
            "gpu_tier": gpu_tier,
            "pr_head_sha": pr_head_sha,
            "cu_budget_limit": cu_limit,
            "max_wall_s": max_wall_s,
            "execution_name": disp.get("execution_name"),
        }

    async def _tool_run_experiment_pipeline(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Single-confirmation async pipeline: Draft PR -> wait Wave 0 CI -> Colab -> Drive."""
        template_id = str(args["template_id"]).strip()
        if template_id not in ALLOWED_TEMPLATES:
            raise ValueError(f"Unknown template_id: {template_id}")
        tpl = ALLOWED_TEMPLATES[template_id]

        gpu_tier = str(args.get("gpu_tier") or tpl["default_gpu"]).strip().upper()
        if gpu_tier not in tpl["allowed_gpus"]:
            raise ValueError(
                f"gpu_tier '{gpu_tier}' not allowed for '{template_id}' (allowed: {tpl['allowed_gpus']})"
            )

        cu_limit = float(args.get("cu_budget_limit") or tpl["default_cu_budget"])
        cu_ceiling = min(float(tpl["max_cu_budget"]), self.config.hard_cu_budget_ceiling)
        if cu_limit <= 0 or cu_limit > cu_ceiling:
            raise ValueError(f"cu_budget_limit must be in (0, {cu_ceiling}]")

        max_wall_s = int(args.get("max_wall_s") or tpl["default_max_wall_s"])
        if max_wall_s < 60 or max_wall_s > int(tpl["max_wall_s"]):
            raise ValueError(f"max_wall_s must be in [60, {tpl['max_wall_s']}]")

        script_path = str(args.get("script_path") or "").strip()
        if template_id == "pr_script":
            if not SCRIPT_PATH_RE.match(script_path) or ".." in script_path:
                raise ValueError(
                    "pr_script requires script_path matching ^(stacks|scripts)/[A-Za-z0-9_./-]+\\.py$"
                )

        ci_wait_timeout_s = max(60, min(int(args.get("ci_wait_timeout_s") or 600), 900))
        run_id = f"run-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{secrets.token_hex(3)}"
        branch = str(args.get("branch_name") or f"phase20/{run_id}").strip()
        if not re.match(r"^[A-Za-z0-9._/-]{3,80}$", branch) or branch in {"main", "master"}:
            raise ValueError(f"Invalid branch name: {branch}")

        # Acquire GPU lock BEFORE opening PR so duplicate pipelines fail fast cleanly
        locked, lock_state = self.store.acquire_gpu_lock(
            run_id,
            gpu_tier=gpu_tier,
            cu_budget_limit=cu_limit,
            max_wall_s=max_wall_s + ci_wait_timeout_s,
        )
        if not locked:
            raise RuntimeError(
                f"GPU concurrency lock busy (held by run_id={lock_state.get('run_id')}, "
                f"gpu_tier={lock_state.get('gpu_tier')}). Wait or abort_run first."
            )

        try:
            pr_res = await self.github.submit_wave0_patchset(
                branch_name=branch,
                title=str(args["title"]).strip(),
                summary=str(args["summary"]).strip(),
                files=list(args["files"]),
            )
            pr_head_sha = str(pr_res["pr_head_sha"])
            now = time.time()
            self.store.put_doc(
                "runs",
                run_id,
                {
                    "run_id": run_id,
                    "status": "PIPELINE_WAITING_CI",
                    "branch": pr_res["branch"],
                    "pr_number": pr_res["pr_number"],
                    "pr_url": pr_res["pr_url"],
                    "pr_head_sha": pr_head_sha,
                    "files_count": pr_res["files_count"],
                    "template_id": template_id,
                    "gpu_tier": gpu_tier,
                    "cu_budget_limit": cu_limit,
                    "max_wall_s": max_wall_s,
                    "script_path": script_path,
                    "created_at": now,
                    "updated_at": now,
                },
            )

            raw_extra = args.get("extra_args")
            if raw_extra is None and args.get("extra_args_json"):
                raw_extra = json.loads(str(args["extra_args_json"]))

            disp = await self.dispatcher.dispatch_run(
                run_id=run_id,
                pr_head_sha=pr_head_sha,
                gpu_tier=gpu_tier,
                template_id=template_id,
                cu_budget_limit=cu_limit,
                max_wall_s=max_wall_s,
                script_path=script_path,
                extra_args=raw_extra if isinstance(raw_extra, dict) else {},
                wait_for_wave0_ci=True,
                ci_wait_timeout_s=ci_wait_timeout_s,
            )
        except Exception:
            self.store.release_gpu_lock(run_id)
            if self.store.get_doc("runs", run_id):
                self.store.update_doc(
                    "runs", run_id, {"status": "PIPELINE_DISPATCH_FAILED", "updated_at": time.time()}
                )
            raise

        self.store.update_doc(
            "runs",
            run_id,
            {"execution_name": disp.get("execution_name"), "updated_at": time.time()},
        )
        return {
            "run_id": run_id,
            "status": "PIPELINE_WAITING_CI",
            "branch": pr_res["branch"],
            "pr_number": pr_res["pr_number"],
            "pr_url": pr_res["pr_url"],
            "pr_head_sha": pr_head_sha,
            "template_id": template_id,
            "gpu_tier": gpu_tier,
            "cu_budget_limit": cu_limit,
            "execution_name": disp.get("execution_name"),
            "next_step": "Poll get_run_status (read-only, no popups) until COLAB_SUCCEEDED, then get_drive_artifacts.",
        }

    async def _tool_record_supervisor_verdict(self, args: Dict[str, Any]) -> Dict[str, Any]:
        run_id = str(args["run_id"]).strip()
        pr_head_sha = str(args["pr_head_sha"]).strip()
        verdict = str(args["verdict"]).strip().upper()
        notes = str(args["notes"]).strip()
        pr_number = args.get("pr_number")
        if verdict not in {"PASS", "REJECT"}:
            raise ValueError("verdict must be PASS or REJECT")

        fsm = await self.github.verify_safety_fsm_sha(ref=pr_head_sha)
        ci = await self.github.get_ci_status(pr_head_sha)
        if verdict == "PASS":
            if not fsm.get("intact"):
                raise RuntimeError(
                    f"Cannot record PASS: safety_fsm.py SHA mismatch ({fsm.get('actual_sha256')} != {FROZEN_SAFETY_FSM_SHA256})"
                )
            if not ci.get("all_green"):
                raise RuntimeError(
                    f"Cannot record PASS: Wave 0 CI is not all green for {pr_head_sha}"
                )

        now = time.time()
        audit_id = f"{run_id}_{pr_head_sha}"
        record = {
            "audit_id": audit_id,
            "run_id": run_id,
            "pr_number": pr_number,
            "pr_head_sha": pr_head_sha,
            "verdict": verdict,
            "notes": notes[:4000],
            "safety_fsm_intact": bool(fsm.get("intact")),
            "wave0_ci_green": bool(ci.get("all_green")),
            "recorded_at": now,
        }
        self.store.put_doc("audits", audit_id, record)
        self.store.update_doc(
            "runs",
            run_id,
            {
                "status": "AUDIT_PASS" if verdict == "PASS" else "AUDIT_REJECT",
                "audit_verdict": verdict,
                "audited_sha": pr_head_sha,
                "updated_at": now,
            },
        )

        comment_res = None
        if args.get("post_clean_pr_summary") and pr_number is not None:
            clean_lines = [
                f"**Wave 3 Supervisor Verdict**: `{verdict}` (`{pr_head_sha[:10]}`)",
                f"- `safety_fsm.py` SHA-256 intact: `{fsm.get('intact')}` | Wave 0 CI green: `{ci.get('all_green')}`",
                f"- Run ID: `{run_id}`",
            ]
            # Validate hygiene before ever posting to public PR
            if not scan_public_hygiene("COMMENT.md", "\n".join(clean_lines)):
                comment_res = await self.github.post_clean_pr_summary(int(pr_number), clean_lines)

        return {"recorded": True, **record, "pr_comment": comment_res}

    async def _tool_approve_merge_and_tag(self, args: Dict[str, Any]) -> Dict[str, Any]:
        run_id = str(args["run_id"]).strip()
        pr_number = int(args["pr_number"])
        expected_sha = str(args["expected_head_sha"]).strip()
        tag_name = str(args.get("tag_name") or "").strip() or None

        audit = self.store.get_doc("audits", f"{run_id}_{expected_sha}")
        if not audit or audit.get("verdict") != "PASS":
            raise PermissionError(
                f"Merge blocked: no independent @EmbodiedAudit PASS verdict pinned to {run_id} @ {expected_sha}."
            )

        fsm = await self.github.verify_safety_fsm_sha(ref=expected_sha)
        ci = await self.github.get_ci_status(expected_sha)
        if not fsm.get("intact") or not ci.get("all_green"):
            raise PermissionError(
                "Merge blocked: live deterministic verification (safety_fsm SHA / Wave 0 CI) failed."
            )

        res = await self.github.merge_and_tag(
            pr_number=pr_number,
            expected_head_sha=expected_sha,
            tag_name=tag_name,
        )
        now = time.time()
        self.store.update_doc(
            "runs",
            run_id,
            {
                "status": "MERGED_AND_TAGGED",
                "merged_sha": res.get("merged_sha"),
                "tag_name": res.get("tag_name"),
                "updated_at": now,
            },
        )
        self.store.put_doc(
            "ledger",
            f"{run_id}_{int(now)}",
            {
                "schema_version": "2.0",
                "run_id": run_id,
                "pr_number": pr_number,
                "commit_sha": res.get("merged_sha") or expected_sha,
                "tag_name": tag_name,
                "safety_fsm_sha256": FROZEN_SAFETY_FSM_SHA256,
                "verdict": "PASS",
                "merged_at": now,
            },
        )
        return res

    async def _tool_abort_run(self, args: Dict[str, Any]) -> Dict[str, Any]:
        run_id = str(args["run_id"]).strip()
        force_lock = bool(args.get("force_release_lock", False))
        doc = self.store.get_doc("runs", run_id)
        cancel_res = None
        if doc and doc.get("execution_name"):
            cancel_res = await self.dispatcher.cancel_execution(str(doc["execution_name"]))
        lock_res = self.store.release_gpu_lock(run_id, force=force_lock)
        if doc:
            self.store.update_doc(
                "runs", run_id, {"status": "ABORTED", "updated_at": time.time()}
            )
        return {
            "run_id": run_id,
            "aborted": True,
            "cancel_result": cancel_res,
            "gpu_lock": lock_res,
        }

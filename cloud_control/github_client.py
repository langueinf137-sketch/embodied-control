"""Async GitHub REST API client for public repo Wave 0 CI, atomic Draft PRs, and gated merges."""

from __future__ import annotations

import base64
import hashlib
from typing import Any, Dict, List, Optional

import httpx

from .config import (
    FROZEN_SAFETY_FSM_PATH,
    FROZEN_SAFETY_FSM_SHA256,
    GatewayConfig,
    scan_public_hygiene,
)

GITHUB_API = "https://api.github.com"
BOT_AUTHOR = {
    "name": "Embodied Control Contributors",
    "email": "noreply@users.noreply.github.com",
}


class GitHubClient:
    """Bounded HTTPS client for the single configured public repository."""

    def __init__(self, config: GatewayConfig) -> None:
        self.config = config
        self.owner = config.github_owner
        self.repo = config.github_repo

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "embodied-control-mcp-gateway/0.20",
        }
        if self.config.github_token:
            headers["Authorization"] = f"Bearer {self.config.github_token}"
        return headers

    def _repo_url(self, suffix: str) -> str:
        return f"{GITHUB_API}/repos/{self.owner}/{self.repo}{suffix}"

    async def get_branch_head_sha(self, branch: str = "main") -> str:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(
                self._repo_url(f"/git/ref/heads/{branch}"), headers=self._headers()
            )
            resp.raise_for_status()
            return str(resp.json()["object"]["sha"])

    async def read_file(
        self, path: str, *, ref: str = "main", max_chars: int = 20000
    ) -> Dict[str, Any]:
        clean = path.lstrip("/")
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(
                self._repo_url(f"/contents/{clean}"),
                params={"ref": ref},
                headers=self._headers(),
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, list):
                return {
                    "type": "dir",
                    "path": clean or ".",
                    "ref": ref,
                    "entries": [
                        {"name": e["name"], "path": e["path"], "type": e["type"], "size": e.get("size", 0)}
                        for e in data[:200]
                    ],
                }
            raw_bytes = base64.b64decode(data.get("content", ""))
            text = raw_bytes.decode("utf-8", errors="replace")
            truncated = len(text) > max_chars
            return {
                "type": "file",
                "path": data.get("path", clean),
                "ref": ref,
                "sha": data.get("sha"),
                "size": len(raw_bytes),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "truncated": truncated,
                "content": text[:max_chars],
            }

    async def verify_safety_fsm_sha(self, ref: str = "main") -> Dict[str, Any]:
        info = await self.read_file(FROZEN_SAFETY_FSM_PATH, ref=ref, max_chars=0)
        actual = str(info.get("sha256", ""))
        return {
            "path": FROZEN_SAFETY_FSM_PATH,
            "ref": ref,
            "expected_sha256": FROZEN_SAFETY_FSM_SHA256,
            "actual_sha256": actual,
            "intact": actual == FROZEN_SAFETY_FSM_SHA256,
        }

    async def get_pr_summary(self, pr_number: int) -> Dict[str, Any]:
        async with httpx.AsyncClient(timeout=20.0) as client:
            pr_resp = await client.get(
                self._repo_url(f"/pulls/{pr_number}"), headers=self._headers()
            )
            pr_resp.raise_for_status()
            pr = pr_resp.json()

            files_resp = await client.get(
                self._repo_url(f"/pulls/{pr_number}/files"),
                params={"per_page": 100},
                headers=self._headers(),
            )
            files_resp.raise_for_status()
            files = files_resp.json()

        return {
            "pr_number": pr["number"],
            "title": pr["title"],
            "state": pr["state"],
            "draft": bool(pr.get("draft")),
            "html_url": pr["html_url"],
            "head_ref": pr["head"]["ref"],
            "head_sha": pr["head"]["sha"],
            "base_ref": pr["base"]["ref"],
            "mergeable": pr.get("mergeable"),
            "changed_files": [
                {
                    "filename": f["filename"],
                    "status": f["status"],
                    "additions": f["additions"],
                    "deletions": f["deletions"],
                    "patch": (f.get("patch") or "")[:3000],
                }
                for f in files[:40]
            ],
        }

    async def get_ci_status(self, commit_sha: str) -> Dict[str, Any]:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.get(
                self._repo_url(f"/commits/{commit_sha}/check-runs"),
                headers=self._headers(),
            )
            resp.raise_for_status()
            data = resp.json()
        runs = data.get("check_runs", [])
        simplified = [
            {
                "name": r.get("name"),
                "status": r.get("status"),
                "conclusion": r.get("conclusion"),
                "html_url": r.get("html_url"),
            }
            for r in runs
        ]
        all_green = bool(runs) and all(
            r.get("status") == "completed" and r.get("conclusion") == "success"
            for r in runs
        )
        any_failed = any(
            r.get("conclusion") in {"failure", "cancelled", "timed_out", "action_required"}
            for r in runs
        )
        return {
            "commit_sha": commit_sha,
            "total_count": int(data.get("total_count", len(runs))),
            "all_green": all_green,
            "any_failed": any_failed,
            "check_runs": simplified,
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
        """Validate hygiene + frozen files, commit atomically via Git Trees API, open Draft PR."""
        if not self.config.github_write_enabled:
            raise PermissionError(
                "GitHub write token not configured in gateway Secret Manager "
                "(read-only mode active; add a repo-scoped fine-grained PAT to enable PR writes)."
            )
        if not files:
            raise ValueError("files must contain at least one {path, content} entry")

        # Hard pre-commit hygiene & frozen-file firewall
        hygiene_violation = scan_public_hygiene("PR_SUMMARY.md", f"{title}\n{summary}")
        if hygiene_violation:
            raise ValueError(f"PR metadata blocked by public hygiene gate: {hygiene_violation}")

        for item in files:
            rel_path = str(item.get("path", "")).strip()
            content = str(item.get("content", ""))
            if not rel_path:
                raise ValueError("Empty file path in patchset")
            violation = scan_public_hygiene(rel_path, content)
            if violation:
                raise ValueError(violation)

        async with httpx.AsyncClient(timeout=30.0) as client:
            headers = self._headers()
            # 1. Get base commit & tree
            ref_resp = await client.get(
                self._repo_url(f"/git/ref/heads/{base_branch}"), headers=headers
            )
            ref_resp.raise_for_status()
            base_sha = ref_resp.json()["object"]["sha"]

            commit_resp = await client.get(
                self._repo_url(f"/git/commits/{base_sha}"), headers=headers
            )
            commit_resp.raise_for_status()
            base_tree_sha = commit_resp.json()["tree"]["sha"]

            # 2. Create blobs + new tree atomically
            tree_entries = []
            for item in files:
                blob_resp = await client.post(
                    self._repo_url("/git/blobs"),
                    headers=headers,
                    json={"content": item["content"], "encoding": "utf-8"},
                )
                blob_resp.raise_for_status()
                tree_entries.append(
                    {
                        "path": item["path"].lstrip("/"),
                        "mode": "100644",
                        "type": "blob",
                        "sha": blob_resp.json()["sha"],
                    }
                )

            tree_resp = await client.post(
                self._repo_url("/git/trees"),
                headers=headers,
                json={"base_tree": base_tree_sha, "tree": tree_entries},
            )
            tree_resp.raise_for_status()
            new_tree_sha = tree_resp.json()["sha"]

            # 3. Create commit with anonymous committer
            new_commit_resp = await client.post(
                self._repo_url("/git/commits"),
                headers=headers,
                json={
                    "message": title,
                    "tree": new_tree_sha,
                    "parents": [base_sha],
                    "author": BOT_AUTHOR,
                    "committer": BOT_AUTHOR,
                },
            )
            new_commit_resp.raise_for_status()
            new_commit_sha = new_commit_resp.json()["sha"]

            # 4. Create or fast-forward branch
            branch_create = await client.post(
                self._repo_url("/git/refs"),
                headers=headers,
                json={"ref": f"refs/heads/{branch_name}", "sha": new_commit_sha},
            )
            if branch_create.status_code == 422:
                upd = await client.patch(
                    self._repo_url(f"/git/refs/heads/{branch_name}"),
                    headers=headers,
                    json={"sha": new_commit_sha, "force": False},
                )
                upd.raise_for_status()
            else:
                branch_create.raise_for_status()

            # 5. Open Draft PR (zero private metadata)
            pr_body = (
                f"## Summary\n\n{summary}\n\n"
                "---\n"
                "*Automated Phase 20 Draft PR created via `@EmbodiedExec`. "
                "Requires green Wave 0 CPU Firewall CI and independent `@EmbodiedAudit` PASS.*\n"
            )
            pr_resp = await client.post(
                self._repo_url("/pulls"),
                headers=headers,
                json={
                    "title": title,
                    "head": branch_name,
                    "base": base_branch,
                    "body": pr_body,
                    "draft": True,
                },
            )
            pr_resp.raise_for_status()
            pr = pr_resp.json()

        return {
            "branch": branch_name,
            "pr_number": pr["number"],
            "pr_url": pr["html_url"],
            "pr_head_sha": new_commit_sha,
            "files_count": len(files),
        }

    async def merge_and_tag(
        self,
        *,
        pr_number: int,
        expected_head_sha: str,
        tag_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not self.config.github_write_enabled:
            raise PermissionError("GitHub write token not configured in gateway Secret Manager.")

        async with httpx.AsyncClient(timeout=30.0) as client:
            headers = self._headers()
            pr_resp = await client.get(
                self._repo_url(f"/pulls/{pr_number}"), headers=headers
            )
            pr_resp.raise_for_status()
            pr = pr_resp.json()
            if pr["head"]["sha"] != expected_head_sha:
                raise ValueError(
                    f"PR head SHA changed ({pr['head']['sha']} != audited {expected_head_sha}); re-audit required."
                )

            if pr.get("draft"):
                # Mark draft PR ready for review via GitHub GraphQL API
                node_id = pr["node_id"]
                gql_resp = await client.post(
                    f"{GITHUB_API}/graphql",
                    headers=headers,
                    json={
                        "query": (
                            "mutation($id: ID!) { "
                            "markPullRequestReadyForReview(input: {pullRequestId: $id}) { "
                            "pullRequest { isDraft } } }"
                        ),
                        "variables": {"id": node_id},
                    },
                )
                gql_resp.raise_for_status()

            merge_resp = await client.put(
                self._repo_url(f"/pulls/{pr_number}/merge"),
                headers=headers,
                json={
                    "sha": expected_head_sha,
                    "merge_method": "squash",
                },
            )
            merge_resp.raise_for_status()
            merge_data = merge_resp.json()
            merged_sha = str(merge_data.get("sha", ""))

            tag_created = None
            if tag_name and merged_sha:
                tag_resp = await client.post(
                    self._repo_url("/git/refs"),
                    headers=headers,
                    json={"ref": f"refs/tags/{tag_name}", "sha": merged_sha},
                )
                tag_resp.raise_for_status()
                tag_created = tag_name

        return {
            "merged": True,
            "pr_number": pr_number,
            "merged_sha": merged_sha,
            "tag_name": tag_created,
        }

    async def post_clean_pr_summary(self, pr_number: int, summary_lines: List[str]) -> Dict[str, Any]:
        """Post a short <=3-line zero-private-info summary comment on a Draft PR."""
        if not self.config.github_write_enabled:
            return {"posted": False, "reason": "github_write_disabled"}
        body = "\n".join(summary_lines[:5])
        violation = scan_public_hygiene("PR_COMMENT.md", body)
        if violation:
            raise ValueError(f"Blocked PR comment due to public hygiene gate: {violation}")
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                self._repo_url(f"/issues/{pr_number}/comments"),
                headers=self._headers(),
                json={"body": body},
            )
            resp.raise_for_status()
            return {"posted": True, "comment_url": resp.json().get("html_url")}

"""Runtime configuration & immutable safety constants for Phase 20-23 control plane.

All secrets and account identifiers are loaded strictly from runtime environment
variables or a Secret Manager mounted JSON file (never hardcoded in source).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Tuple

FROZEN_SAFETY_FSM_PATH = "stacks/stack_b/safety_fsm.py"
FROZEN_SAFETY_FSM_SHA256 = (
    "019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1"
)

# Paths that submit_wave0_patchset MUST refuse to modify or delete.
FROZEN_PROTECTED_PATHS: FrozenSet[str] = frozenset(
    {
        FROZEN_SAFETY_FSM_PATH,
        "AGENTS.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "configs/cloud_contract.yaml",
    }
)
FROZEN_PROTECTED_PREFIXES: Tuple[str, ...] = (".github/workflows/",)

# Colab Ultra 20x nominal burn rates (CU/hr) matching configs/cloud_contract.yaml.
GPU_TIER_CU_RATE_PER_HR: Dict[str, float] = {
    "A100": 13.08,
    "L4": 2.33,
    "T4": 1.17,
    "CPU": 0.07,
}

# Sharded multi-slot GPU concurrency pool defaults: 2x A100 + 2x L4(/T4) (+ 2x CPU).
DEFAULT_GPU_POOL_CAPACITIES: Dict[str, int] = {
    "a100": 2,
    "l4": 2,
    "cpu": 2,
}

# Templates that execute an audited repository Python script entrypoint.
SCRIPT_ENTRYPOINT_TEMPLATES: FrozenSet[str] = frozenset(
    {
        "pr_script",
        "a100_foundry",
    }
)


def gpu_tier_to_pool(gpu_tier: str) -> str:
    """Map requested Colab accelerator tier to its sharded concurrency pool."""
    tier = (gpu_tier or "T4").strip().upper()
    if tier == "A100":
        return "a100"
    if tier == "CPU":
        return "cpu"
    return "l4"


# Whitelisted parameterized Colab execution templates (zero arbitrary shell).
ALLOWED_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "gpu_vulkan_egl_smoke": {
        "description": (
            "Allocate requested Colab tier (CPU/T4/L4), verify CUDA + Vulkan/EGL + "
            "safety_fsm SHA-256 + private Drive upload, and auto-unassign cleanly."
        ),
        "default_gpu": "T4",
        "allowed_gpus": ["CPU", "T4", "L4"],
        "default_cu_budget": 1.0,
        "max_cu_budget": 3.0,
        "default_max_wall_s": 900,
        "max_wall_s": 1800,
    },
    "phase19a_eval": {
        "description": (
            "Track A (ManiSkill 3 / SAPIEN Vulkan) Phase 19A evaluation/training "
            "template on Colab L4/T4 with Drive artifact sync & SHA-256 manifest."
        ),
        "default_gpu": "L4",
        "allowed_gpus": ["T4", "L4"],
        "default_cu_budget": 4.0,
        "max_cu_budget": 12.0,
        "default_max_wall_s": 7200,
        "max_wall_s": 17100,
    },
    "phase19b_eval": {
        "description": (
            "Track B (MuJoCo / MJWarp EGL) Phase 19B evaluation/training template "
            "on Colab L4/T4 with CPU float64 zero-assist gate & Drive manifest."
        ),
        "default_gpu": "L4",
        "allowed_gpus": ["T4", "L4"],
        "default_cu_budget": 3.5,
        "max_cu_budget": 10.0,
        "default_max_wall_s": 4200,
        "max_wall_s": 14400,
    },
    "pr_script": {
        "description": (
            "Execute a whitelisted Python entrypoint inside the audited PR commit "
            "(strictly stacks/**/*.py or scripts/**/*.py; zero raw shell)."
        ),
        "default_gpu": "T4",
        "allowed_gpus": ["CPU", "T4", "L4", "A100"],
        "default_cu_budget": 3.5,
        "max_cu_budget": 12.0,
        "default_max_wall_s": 3600,
        "max_wall_s": 17100,
    },
    "a100_foundry": {
        "description": (
            "Heavy A100-80GB / L4 vectorized physics contact harvesting, population-based "
            "world-model/guardrail tournament, and VLA/V-JEPA 2-AC training template "
            "(strictly whitelisted stacks/**/*.py or scripts/**/*.py; up to 65.0 CU / 18000s)."
        ),
        "default_gpu": "A100",
        "allowed_gpus": ["A100", "L4"],
        "default_cu_budget": 32.0,
        "max_cu_budget": 65.0,
        "default_max_wall_s": 9000,
        "max_wall_s": 18000,
    },
}

# Strict hygiene rules matching .github/workflows/wave0_ci.yml plus email/Drive ID guards.
PUBLIC_HYGIENE_RULES: Dict[str, re.Pattern[str]] = {
    "private_key_header": re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    "google_api_key": re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    "github_token": re.compile(
        r"\b(?:ghp_[0-9A-Za-z]{36}|gho_[0-9A-Za-z]{36}|github_pat_[0-9A-Za-z_]{22,})\b"
    ),
    "openai_like_key": re.compile(r"\bsk-[A-Za-z0-9]{24,}\b"),
    "local_user_home_path": re.compile(
        r"(?:/Us" r"ers/[A-Za-z0-9._-]+/|/ho" r"me/[A-Za-z0-9._-]+/)"
    ),
    "local_agent_state_path": re.compile(r"(?:\.gem" r"ini/|conver" r"sation://)"),
    "private_lan_ip": re.compile(r"\b(?:10\.\d{1,3}|192\.168)\.\d{1,3}\.\d{1,3}\b"),
    "drive_direct_link": re.compile(r"https?://drive\.google\.com/(?:file/d/|drive/folders/)"),
}


@dataclass(frozen=True)
class DriveOAuthConfig:
    client_id: str = ""
    client_secret: str = ""
    refresh_token: str = ""
    token_uri: str = "https://oauth2.googleapis.com/token"

    @property
    def configured(self) -> bool:
        return bool(self.client_id and self.client_secret and self.refresh_token)


@dataclass(frozen=True)
class GatewayConfig:
    public_base_url: str
    owner_email: str
    mcp_client_id: str
    mcp_client_secret: str
    audit_mcp_client_id: str = ""
    audit_mcp_client_secret: str = ""
    owner_passkey: str = ""
    google_oauth_client_id: str = ""
    google_oauth_client_secret: str = ""
    github_owner: str = "langueinf137-sketch"
    github_repo: str = "embodied-control"
    github_token: str = ""
    gcp_project: str = "embodied-control-mcp"
    gcp_region: str = "us-central1"
    colab_job_name: str = "embodied-colab-runner"
    drive_root_folder: str = "Embodied_AI_Cloud"
    drive_oauth: DriveOAuthConfig = field(default_factory=DriveOAuthConfig)
    allow_localhost_redirects: bool = False
    store_backend: str = "firestore"  # "firestore" | "memory"
    max_concurrent_a100_slots: int = 2
    max_concurrent_l4_slots: int = 2
    max_concurrent_cpu_slots: int = 2
    max_concurrent_gpu_jobs: int = 4
    default_cu_budget_limit: float = 4.0
    hard_cu_budget_ceiling: float = 65.0
    access_token_ttl_s: int = 86400  # 24h
    refresh_token_ttl_s: int = 7776000  # 90d rolling

    @property
    def google_oidc_enabled(self) -> bool:
        return bool(self.google_oauth_client_id and self.google_oauth_client_secret)

    @property
    def github_write_enabled(self) -> bool:
        return bool(self.github_token)

    def gpu_pool_capacities(self) -> Dict[str, int]:
        return {
            "a100": max(1, int(self.max_concurrent_a100_slots)),
            "l4": max(1, int(self.max_concurrent_l4_slots)),
            "cpu": max(1, int(self.max_concurrent_cpu_slots)),
        }

    def normalized_base_url(self) -> str:
        return self.public_base_url.rstrip("/")


def load_gateway_config() -> GatewayConfig:
    """Load GatewayConfig from GATEWAY_CONFIG_PATH or GATEWAY_CONFIG_JSON + env overrides."""
    raw: Dict[str, Any] = {}
    cfg_path = os.environ.get("GATEWAY_CONFIG_PATH", "").strip()
    cfg_json = os.environ.get("GATEWAY_CONFIG_JSON", "").strip()

    if cfg_path and Path(cfg_path).is_file():
        raw = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    elif cfg_json:
        raw = json.loads(cfg_json)

    def _get(key: str, env_key: str, default: Any = "") -> Any:
        env_val = os.environ.get(env_key)
        if env_val is not None and env_val != "":
            return env_val
        return raw.get(key, default)

    drive_raw = raw.get("drive_oauth") or {}
    drive_cfg = DriveOAuthConfig(
        client_id=str(
            os.environ.get("DRIVE_OAUTH_CLIENT_ID") or drive_raw.get("client_id") or ""
        ).strip(),
        client_secret=str(
            os.environ.get("DRIVE_OAUTH_CLIENT_SECRET")
            or drive_raw.get("client_secret")
            or ""
        ).strip(),
        refresh_token=str(
            os.environ.get("DRIVE_OAUTH_REFRESH_TOKEN")
            or drive_raw.get("refresh_token")
            or ""
        ).strip(),
        token_uri=str(
            drive_raw.get("token_uri") or "https://oauth2.googleapis.com/token"
        ).strip(),
    )

    allow_local = str(
        _get("allow_localhost_redirects", "ALLOW_LOCALHOST_REDIRECTS", "false")
    ).lower() in {
        "1",
        "true",
        "yes",
    }
    a100_slots = max(1, int(_get("max_concurrent_a100_slots", "MAX_CONCURRENT_A100_SLOTS", 2)))
    l4_slots = max(1, int(_get("max_concurrent_l4_slots", "MAX_CONCURRENT_L4_SLOTS", 2)))
    cpu_slots = max(1, int(_get("max_concurrent_cpu_slots", "MAX_CONCURRENT_CPU_SLOTS", 2)))
    hard_cu = float(_get("hard_cu_budget_ceiling", "HARD_CU_BUDGET_CEILING", 65.0))

    return GatewayConfig(
        public_base_url=str(_get("public_base_url", "PUBLIC_BASE_URL", "")).strip(),
        owner_email=str(_get("owner_email", "OWNER_EMAIL", "")).strip().lower(),
        mcp_client_id=str(_get("mcp_client_id", "MCP_CLIENT_ID", "")).strip(),
        mcp_client_secret=str(_get("mcp_client_secret", "MCP_CLIENT_SECRET", "")).strip(),
        audit_mcp_client_id=str(_get("audit_mcp_client_id", "AUDIT_MCP_CLIENT_ID", "")).strip(),
        audit_mcp_client_secret=str(
            _get("audit_mcp_client_secret", "AUDIT_MCP_CLIENT_SECRET", "")
        ).strip(),
        owner_passkey=str(_get("owner_passkey", "OWNER_PASSKEY", "")).strip(),
        google_oauth_client_id=str(
            _get("google_oauth_client_id", "GOOGLE_OAUTH_CLIENT_ID", "")
        ).strip(),
        google_oauth_client_secret=str(
            _get("google_oauth_client_secret", "GOOGLE_OAUTH_CLIENT_SECRET", "")
        ).strip(),
        github_owner=str(_get("github_owner", "GITHUB_OWNER", "langueinf137-sketch")).strip(),
        github_repo=str(_get("github_repo", "GITHUB_REPO", "embodied-control")).strip(),
        github_token=str(_get("github_token", "GITHUB_TOKEN", "")).strip(),
        gcp_project=str(_get("gcp_project", "GCP_PROJECT", "embodied-control-mcp")).strip(),
        gcp_region=str(_get("gcp_region", "GCP_REGION", "us-central1")).strip(),
        colab_job_name=str(
            _get("colab_job_name", "COLAB_JOB_NAME", "embodied-colab-runner")
        ).strip(),
        drive_root_folder=str(
            _get("drive_root_folder", "DRIVE_ROOT_FOLDER", "Embodied_AI_Cloud")
        ).strip(),
        drive_oauth=drive_cfg,
        allow_localhost_redirects=allow_local,
        store_backend=str(_get("store_backend", "STORE_BACKEND", "firestore")).strip().lower(),
        max_concurrent_a100_slots=a100_slots,
        max_concurrent_l4_slots=l4_slots,
        max_concurrent_cpu_slots=cpu_slots,
        max_concurrent_gpu_jobs=a100_slots + l4_slots,
        hard_cu_budget_ceiling=hard_cu,
    )


def scan_public_hygiene(rel_path: str, content: str) -> Optional[str]:
    """Return a violation description if content breaks public repo hygiene rules."""
    norm = rel_path.lstrip("/")
    if norm in FROZEN_PROTECTED_PATHS:
        return f"Protected immutable file cannot be modified: {norm}"
    for prefix in FROZEN_PROTECTED_PREFIXES:
        if norm.startswith(prefix):
            return f"Protected path prefix cannot be modified: {norm}"
    if ".." in Path(norm).parts or rel_path.startswith("/"):
        return f"Invalid relative path: {rel_path}"
    for line_no, line in enumerate(content.splitlines(), 1):
        for rule_name, pat in PUBLIC_HYGIENE_RULES.items():
            if pat.search(line):
                return f"Public hygiene violation in {norm}:L{line_no} [{rule_name}]"
    return None

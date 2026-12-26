# Phase 20 Cloud Charter — Pure-Cloud Control Plane, Remote MCP Orchestration & Zero-Trust Verification

- **Baseline Tag**: `v0.20-cloud-base` (clean Apache-2.0 open-source baseline)
- **Immutable Safety Anchor**: `stacks/stack_b/safety_fsm.py` (`SHA-256: 019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1`)
- **Governance Model**: Strict separation of execution and independent zero-trust verification across Waves 0–3.

---

## 1. Mission & Architectural Scope

Phase 20 migrates the entire embodied engineering and verification loop off local workstations onto an always-available, auditable, low-cost cloud control plane accessible from any thin client via Model Context Protocol (MCP):

1. **GitHub Public Repository + Wave 0 CPU CI (`.github/workflows/wave0_ci.yml`)**:
   - Single canonical open-source repository under Apache-2.0 (`0` vendored binaries/weights/meshes).
   - Every PR and push to `main` executes a zero-secret, read-only (`permissions: contents: read`) Wave 0 CPU firewall verifying:
     - `safety_fsm.py` SHA-256 immutability;
     - Public-hygiene regex gate (zero secrets, private keys, or local path leaks);
     - Full Python syntax compilation;
     - Offline security, template, and cloud contract tests (`scripts/test_colab_security.py`, `scripts/test_colab_template.py`, `scripts/test_stage_m2.py`);
     - Phase 19 Track A & Track B pure-CPU `pytest` suites (AST zero-proprio vision firewall, AST local/lazy import check, multi-way disjoint seed firewall, lever-arm decoupling, and feather ratchet controller invariants).

2. **Cloud Run MCP Control Plane (Stateless Coordinator)**:
   - Exposes a bounded, authenticated MCP tool surface for remote job submission, status polling, artifact manifest inspection, and Wave 3 audit reporting.
   - Enforces strict per-run cost/budget caps, single-active-job concurrency locks, and zero-trust secret injection via Cloud Secret Manager (never persisted in Git, container layers, or logs).
   - Stores run metadata and immutable job state in cloud-managed storage (Firestore / GCS) with automatic idle cleanup.

3. **Cloud GPU Execution Workers (Wave 1 Smoke & Wave 2 Full)**:
   - Unified container images built from official upstream registries (`ubuntu:22.04` / `ubuntu:24.04`, PyPI, Hugging Face Hub) with optional build-arg registry overrides.
   - Mounts ephemeral high-speed scratch at `/scratch/embodied` so all Track A and Track B workloads execute identically across cloud providers (GCP Cloud Batch / Google Colab GPU workers).
   - Emits deterministic artifacts for every run:
     - Structured JSON reports (`*_report.json`, `*_runtime_meta.json`, `*_vram*.json`);
     - Headless 4-panel diagnostic PNGs (`MPLBACKEND=Agg`);
     - Optional offline H.264 (`yuv420p`) `.mp4` rollout clips for selected blind seeds (uploaded strictly to object storage, never committed to Git);
     - Verified SHA-256 manifests (`*_manifest.sha256.json`, `all_verified == true`).

4. **Wave 3 Independent Supervisor Audit & Notification**:
   - Independently downloads and re-verifies artifact SHA-256 digests, blind seed isolation (`>= 8000`), Track B CPU `float64` zero-assist assertion (`xfrc_applied == 0.0`), and `safety_fsm.py` hash before granting gate sign-off.
   - Appends verified records via `bin/log_audit_run.py` (strict canonical v2 JSONL schema) and emits optional webhook summaries configured solely via runtime secrets.

---

## 2. Hard Acceptance Gates

| Gate / Wave | Compute Tier | Mandatory Acceptance Criteria |
| :--- | :--- | :--- |
| **Gate 0 (Public Repo & Wave 0 CI)** | CPU only (`$0.00`) | Clean Apache-2.0 repo, `0` leak hits across all forbidden/secret patterns, `safety_fsm.py` SHA-256 intact, `100%` Wave 0 GitHub Actions CI green with zero secrets and `permissions: contents: read`. |
| **Wave 1 (Cloud GPU Smoke)** | Cloud L4 / T4 | Reproducible container/env-pack bootstrap, hardware EGL/Vulkan verified, Track A/B smoke reports + 4-panel PNG + MP4 + `manifest.sha256.json` (`all_verified == true`), zero orphan VMs. |
| **Wave 2 (Cloud GPU Full)** | Cloud L4 / A100 | Full blind evaluation (`seed >= 8000`), paired non-parametric statistics (McNemar / Wilcoxon + 95% Wilson CI), artifact upload with SHA-256 verification. |
| **Wave 3 (Zero-Trust Audit)** | CPU only | Independent SHA-256 & metric re-computation, strict v2 audit ledger append (`bin/log_audit_run.py validate`), `0 P0 / 0 P1` findings. |

---

## 3. Security & Confidentiality Invariants

- **Zero Secrets in Git or Public CI**: All credentials (GCP service accounts, OAuth tokens, webhook URLs) reside exclusively in Cloud Secret Manager or operator-local private configs outside the repo.
- **No `pull_request_target` Exploits**: Public repository GitHub Actions workflows never execute untrusted PR code with privileged tokens or secrets.
- **Commercial License Firewall (`HC-6`)**: Retain `THIRD_PARTY_NOTICES.md` attribution, exclude all `CC BY-NC` 3D mesh packs from commercial pipelines, and keep `teee000/Roll-JEPA` hard-banned.

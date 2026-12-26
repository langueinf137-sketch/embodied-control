# AGENTS.md — Embodied Control Engineering & Safety Rules

This repository is the **Single Source of Truth (SSOT)** for pure-software embodied AI workflows across Track A (ManiSkill 3 / SAPIEN + JEPA/IBVS/VLA) and Track B (Unitree G1 29-DoF MuJoCo / MuJoCo-Warp + frozen deterministic safety FSM), targeting cloud GPU execution (`L4_22GB`, `T4_15GB`, `A100_H100_80GB`) and zero-trust CI verification.

## Non-Negotiable Engineering Guardrails

1. **Pure-Additive Phase Immutability**:
   - New research phases MUST be strictly additive (`git diff --name-status <base_tag>..HEAD` contains only newly added `A` phase files, tests, and charters unless explicitly approved for shared infrastructure fixes).
   - Never retroactively mutate historical phase evaluation logic or benchmark seeds.

2. **Immutable Deterministic Safety Core (`stacks/stack_b/safety_fsm.py`)**:
   - `stacks/stack_b/safety_fsm.py` is **STRICTLY FROZEN** across all phases.
   - Its SHA-256 digest MUST remain exactly:
     `019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1`
   - Probabilistic neural policies and VLM outputs can NEVER bypass physical STO, force/torque limits, blackout detection, or geometric clearance vetoes (`Interlock = PhysSafe AND VLM_OK`).

3. **Static AST Vision & Multi-Way Disjoint Seed Firewalls**:
   - All pure-vision localizer / IBVS networks MUST declare `USES_PROPRIO = USES_QVEL = USES_TCP_POS = False` and pass static AST verification confirming zero `qpos`/`qvel`/`tcp_pos`/`tcp_quat`/`proprio`/`joint_pos`/`joint_vel` shortcut arguments or attribute reads (`stacks/jepa_lewm/test_phase19a.py`).
   - All new phase modules MUST pass static AST local & lazy import resolution checks before any GPU job is dispatched.
   - Blind evaluation seeds (`>= 8000`) MUST remain 100% disjoint from vision training, demonstration/IBVS harvesting, online RL training, calibration banks, and held-out validation pools.
   - Track B blind stand-up evaluation MUST run in CPU `float64` with hard per-step `assert xfrc_applied == 0.0`.

4. **Data, Interface & Commercial License Firewalls (`HC-5`, `HC-6`)**:
   - All new manipulation datasets MUST pass **`G1-0` Replay Sanity Gate** (`>= 95%` replay success through `LeRobotDataset v3.0` export -> `q01/q99` quantile normalization -> `joint_name_to_idx` mapping -> denormalize -> sim replay).
   - Commercial-safe runtime assets live under `/scratch/embodied/`. Non-commercial (`CC BY-NC*`) assets MUST be physically isolated under `/scratch/embodied/research_nc_only/` and never mixed into commercial training runs.
   - Unlicensed `teee000/Roll-JEPA` (`license: None`) is **HARD-BANNED** from cloning, downloading, or copying; only clean-room implementations derived from public mathematical principles are permitted. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
   - Log every benchmark/training run via `bin/log_audit_run.py` (strict canonical v2 schema; rejects `"unknown"` commit SHAs, empty metrics, or invalid 64-hex SHA-256 digests).

5. **CUDA Compatibility & Container Build Hygiene (`HC-4`)**:
   - Pin PyTorch wheels to `<= cu128` (`torch==2.6.0+cu124` default); never install `cu129` or `cu13` PyTorch wheels.
   - Default all Dockerfiles to official upstream registries (`ubuntu:22.04` / `ubuntu:24.04`, `https://pypi.org/simple/`, `https://huggingface.co`) with optional `ARG` overrides (`BASE_IMAGE`, `PIP_INDEX_URL`, `HF_ENDPOINT`, `APT_MIRROR`).
   - Use `umask 0022` during virtualenv installation (never run cross-layer `chmod -R /opt/venv` which triggers OverlayFS copy-up bloat).

6. **Cloud Compute Routing, Hardware Vulkan/EGL & Credential Security (`HC-1`, `HC-2`)**:
   - **Multi-Tier Cloud Routing**: Use **`L4_22GB`** (`22.03 GiB`) as default for MuJoCo 29-DoF, ManiSkill 3 / SAPIEN, and JEPA/IBVS/VLM workloads; **`T4_15GB`** for lightweight verification/caching; **`A100_H100_80GB`** (assert `total_memory >= 75 GiB` before installing dependencies, else fail fast with `runtime.unassign()`) for 3B+ VLA & `V-JEPA 2-AC` fine-tuning.
   - **Hardware Vulkan & EGL Bootstrap on Ubuntu 24.04 Cloud VMs**: Register `/usr/share/glvnd/egl_vendor.d/10_nvidia.json -> /usr/lib64-nvidia/libEGL_nvidia.so.0` and `/usr/share/vulkan/icd.d/nvidia_icd.json -> /usr/lib64-nvidia/libGLX_nvidia.so.0` before launching MuJoCo or SAPIEN/ManiSkill 3.
   - **Reusable Cloud Env Packs**: Restore verified `env_packs/noble/emb-mujoco-cu124.tar.zst` or `env_packs/noble/emb-ms3-cu124.tar.zst` into local NVMe scratch (`/content/scratch/` or `/scratch/embodied/`).
   - **Drive Isolation, Backoff & Secret Shredding**: Never invoke the `rclone` binary inside Colab runtimes and never write checkpoints or `uv` cache directly to Drive FUSE. Enforce `validate_drive_target` (strict allowlist + env-configurable `EMBODIED_FORBIDDEN_DRIVE_PREFIXES`), `>= 65 s` per-attempt HTTP 403/429 backoff, RAM-only `/dev/shm/.rclone_refresh.json` minimal `access_token`-only refresh (zero `refresh_token`/`client_secret`), and **unconditional zero-overwrite (`0x00`) + `os.fsync` + `unlink`** of all temporary secret files in `finally:`.
   - Never run RT-Core raytraced simulators on non-RT cloud GPUs (e.g., A100/H100).

7. **Public Repository Hygiene & GitHub CI Security**:
   - **NEVER** commit API keys, OAuth tokens, private keys, service-account JSONs, private Google Drive IDs/URLs, personal email addresses, internal hostnames, corporate domains, or local absolute filesystem paths.
   - **NEVER** commit binary weights (`.pt`, `.pth`, `.safetensors`, `.onnx`), datasets (`.h5`, `.parquet`), or media archives (`.mp4`, `.tar.zst`).
   - GitHub Actions workflows on public repositories MUST use `permissions: contents: read`, ZERO secrets on PR triggers, and NEVER use `pull_request_target` with untrusted PR checkout.

## Common Commands

```bash
# 1. Verify frozen safety_fsm.py SHA-256
shasum -a 256 stacks/stack_b/safety_fsm.py

# 2. Run offline security, template, and cloud contract unit tests
python3 scripts/test_colab_security.py
python3 scripts/test_colab_template.py
python3 scripts/test_stage_m2.py

# 3. Run Phase 19 Wave 0 CPU pytest suite
pytest -v stacks/jepa_lewm/test_phase19a.py stacks/stack_b/test_phase19b.py

# 4. Validate an audit ledger JSONL file
python3 bin/log_audit_run.py validate --ledger /path/to/embodied_runs.jsonl
```

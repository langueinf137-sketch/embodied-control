# embodied-control

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Pure-software embodied AI research, verification, and safety-control platform spanning **dual-view visual manipulation (ManiSkill 3 / SAPIEN)**, **29-DoF whole-body humanoid recovery & deterministic safety (Unitree G1 on MuJoCo / MuJoCo-Warp)**, and a **zero-trust cloud verification control plane**.

> **Source-Only Repository**: This repository contains **100% pure text source code** — zero committed pretrained model weights, zero binary datasets, and zero vendored third-party meshes/URDFs/MJCFs. All external simulators and pretrained models are fetched at runtime under their respective open-source licenses (see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)).

---

## Architecture Overview

`embodied-control` implements a decoupled **three-tier embodied control stack** across two independent simulation tracks:

### Track A — Tabletop Visual Manipulation (`stacks/jepa_lewm/`, `stacks/stack_a/`)
- **Simulator**: ManiSkill 3 (`SAPIEN` GPU physics & hardware Vulkan rendering) on procedural commercial-safe tasks (`PickCube-v1`, `PushCube-v1`, `PullCube-v1`, `StackCube-v1`, `PegInsertionSide-v1`) and 7-axis OOD perturbation suites (3D background randomization, lighting, language paraphrase/conflict, occlusion, camera extrinsic jitter, initial state jitter, 3D distractors).
- **System 2 (Async VLM Planner & Verifier)**: Open-weights `Qwen/Qwen3-VL-8B-Instruct` (Apache-2.0) generating structured non-privileged 2D subgoals and semantic stage verification.
- **System 1 (High-Frequency World Model & Visual Servoing)**:
  - Frozen `DINOv2-Small` backbone + offline 1.32B `V-JEPA 2-AC` (MIT) `S2 -> S1` distillation (zero test-time 1.32B overhead).
  - `MotionJEPA` frame-difference (`Δφ`) + `16×16` `SpatialSoftmax` + `CALI` cross-background prediction equivalence & pure-difference `Δz` inverse dynamics.
  - Closed-loop post-grasp dual-view `LivePegToHoleIBVS19A` (statically verified zero `qpos`/`qvel`/`tcp_pos` shortcuts via AST firewall) + `1.8 mm` feather freeze-`phi` ratchet spiral + strictly disjoint online residual RL.
- **System 0 (Deterministic Recoverable FSM)**: Contact-force envelope guarding, slip/stall detection, deterministic retract/re-observe/retry transitions.

### Track B — Humanoid Whole-Body Safety & Recovery (`stacks/stack_b/`)
- **Simulator**: Unitree G1 29-DoF on `MuJoCo` (CPU `float64` blind verification with hard per-step `assert xfrc_applied == 0.0`) and `mujoco-warp` / `mjlab` (GPU-accelerated vectorized RL).
- **Immutable Deterministic Safety Core (`stacks/stack_b/safety_fsm.py`)**:
  - Physically decoupled from probabilistic neural policies and frozen across all phases (`SHA-256: 019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1`).
  - Enforces honest unbraked QDD Safe Torque Off (`kp=0, kd=2.80, brake=False`, full `>= 4.34 s` post-STO horizon), four-point low-energy seated deceleration, and symmetric MEMS IMU saturation / encoder glitch fault injection.
- **Fast Visual Anomaly Detection & `Tri-Gate` Clearance Interlock**:
  - Non-privileged `Stereo-B4` fast visual popup detector + `Subspace-CALI` latent surprise.
  - Hard `AND` clearance interlock (`PhysSafe AND VLM_OK`) — VLM semantic approval can never override physical geometry, blackout, or torque safety vetoes.
- **Closed-Loop Autonomous Stand-Up RL**: Trained in GPU `mujoco-warp` and evaluated strictly blind in CPU `float64` (`0.0 N` external assist) across supine and prone fallen postures.

### Phase 20 — Cloud Control Plane & Zero-Trust Verification (`docs/charters/phase20_cloud_charter.md`)
- **Wave 0 (GitHub Actions CPU Firewall)**: Runs on every push/PR with `permissions: contents: read` and zero secrets — verifies `safety_fsm.py` SHA-256 immutability, public-hygiene regex rules, AST zero-proprio & lazy-import resolution, disjoint seed firewalls, and offline security unit tests.
- **Wave 1 / Wave 2 (Cloud GPU Smoke & Full Runs)**: Reproducible cloud GPU execution (Google Colab / GCP Cloud Batch) emitting structured JSON reports, 4-panel PNG previews, offline H.264 MP4 rollouts, and SHA-256 artifact manifests.
- **Wave 3 (Independent Supervisor Audit & Canonical Ledger)**: Strict v2 JSONL audit logging (`bin/log_audit_run.py`) rejecting `"unknown"` SHAs or unverified digests.

---

## Repository Layout

```text
.
├── .github/workflows/wave0_ci.yml   # Public-safe Wave 0 CPU CI gate (zero secrets)
├── AGENTS.md                        # Engineering guardrails & safety invariants
├── LICENSE                          # Apache License 2.0
├── THIRD_PARTY_NOTICES.md           # Runtime OSS attribution & HC-6 NC firewall
├── bin/
│   ├── cloud_sync.py                # SHA-256 verified HF Hub & rclone relay wrapper
│   ├── colab_detached_exec.py       # WebSocket-immune detached cloud execution helper
│   ├── colab_embodied_runner.py     # Cloud GPU runner + pure-Python Drive v3 REST client
│   ├── embodied_colab_ctl.py        # Headless Colab CLI control plane & quota lock
│   └── log_audit_run.py             # Strict canonical v2 JSONL audit ledger CLI
├── colab/                           # Cloud notebook templates & Stage M2 env-pack runners
├── configs/
│   ├── cloud_contract.yaml          # Cloud compute tiers, CUDA parity, & HC-5/HC-6 contract
│   └── rclone_relay.example.conf    # Zero-secret rclone relay configuration template
├── docs/charters/
│   └── phase20_cloud_charter.md     # Phase 20 Cloud Control Plane & MCP charter
├── scripts/                         # Offline security, template, contract & smoke tests
└── stacks/
    ├── jepa_lewm/                   # Track A: JEPA, V-JEPA 2-AC distillation, IBVS & residual RL
    ├── stack_a/                     # Track A: ManiSkill 3, LeRobot v3.0, G1-0 replay & VLA RPC
    └── stack_b/                     # Track B: Unitree G1 29-DoF RL, frozen safety_fsm.py & STO
```

---

## Quick Start (Local CPU Verification — 0 GPU Required)

```bash
# 1. Verify frozen deterministic safety core SHA-256
shasum -a 256 stacks/stack_b/safety_fsm.py
# Expected: 019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1

# 2. Run stdlib-only offline security, template, and Stage M2 contract tests
python3 scripts/test_colab_security.py
python3 scripts/test_colab_template.py
python3 scripts/test_stage_m2.py

# 3. Install CPU-only test dependencies and run Phase 19 Wave 0 pytest gates
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install numpy scipy matplotlib pytest
pytest -v stacks/jepa_lewm/test_phase19a.py stacks/stack_b/test_phase19b.py
```

### Building Container Images

All Dockerfiles default to official upstream registries (`ubuntu:22.04` / `ubuntu:24.04`, `https://pypi.org/simple/`, `https://huggingface.co`) and support optional mirror overrides via build arguments:

```bash
docker build \
  --build-arg BASE_IMAGE=ubuntu:24.04 \
  --build-arg PIP_INDEX_URL=https://pypi.org/simple/ \
  --build-arg HF_ENDPOINT=https://huggingface.co \
  -f stacks/stack_b/Dockerfile \
  -t emb-sim-mjlab:cu124 \
  stacks/stack_b
```

---

## License & Third-Party Assets

- **Source Code**: Licensed under the [Apache License, Version 2.0](LICENSE).
- **Third-Party Runtime Dependencies & Pretrained Weights**: Not distributed in this repository. Review [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for upstream licenses (`Apache-2.0`, `MIT`, `BSD-3-Clause`), `HC-6` non-commercial asset isolation rules, and runtime media tool notices before commercial deployment.

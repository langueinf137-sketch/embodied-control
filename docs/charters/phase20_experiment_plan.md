# Phase 20 Pure-Cloud Experiment Plan (Wave 1 -> Wave 2)

- **Single Cloud Authority**: GitHub (`langueinf137-sketch/embodied-control`), Google Colab GPU Workers, and Google Drive (`Embodied_AI_Cloud/runs/`).
- **Immutable Safety Kernel**: `stacks/stack_b/safety_fsm.py` (`SHA-256: 019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1`).
- **Inherited Hygiene Invariants**:
  - Zero `dataclasses.replace` metric-patching hooks.
  - `PRE_UNASSIGN_DRAIN_S >= 35.0` seconds before Colab unassignment.
  - Strict seed firewall: training/validation strictly `seed < 8000` (`6000..6063` train, `7000..7015` val); blind evaluation strictly `seed >= 9000` (`9000..9023`).

## Wave Gate & Compute Budget Schedule

| Wave | Track | Accelerator | CU Cap | Mandatory Verification Gates |
| :--- | :--- | :--- | :--- | :--- |
| **Wave 0** | CPU CI | GitHub Actions CPU | `0.0 CU` | Frozen `safety_fsm.py`, hygiene regex firewall, `compileall`, offline security/unit tests + `pytest`. |
| **Wave 1A** | Hardware Smoke | Colab T4 | `<= 3.0 CU` | Real `libvulkan.so.1` C-API enumeration + CUDA matmul + MuJoCo EGL 20-step zero-force render (Completed in PR #5). |
| **Wave 1B** | Track B Blind Pilot | Colab T4 | `<= 3.0 CU` | 24-seed paired blind eval (`9000..9023`), CPU `float64` `xfrc_applied == 0.0` at every step, EGL offscreen render, paired McNemar + Wilcoxon + 95% Wilson CI, Drive SHA-256 manifest (`all_verified == true`). |
| **Wave 2B** | Track B Full Eval | Colab L4 | `<= 10.0 CU` | Full Track B standup/compliant control evaluation across blind seeds `>= 9000` with Drive manifest & Wave 3 independent audit. |
| **Wave 2A** | Track A Full Eval | Colab L4 | `<= 12.0 CU` | Full Track A ManiSkill3 / SAPIEN Vulkan vision-only evaluation across blind seeds `>= 9000` with Drive manifest & Wave 3 independent audit. |

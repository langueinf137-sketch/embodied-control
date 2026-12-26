# Third-Party Notices & License Firewall (`HC-6`)

This repository contains **pure source code only** (zero vendored third-party code, zero committed pretrained weights, and zero committed 3D mesh/URDF/MJCF binaries). All upstream libraries, simulators, and pretrained models listed below are fetched at runtime under their respective open-source licenses.

This project enforces a strict separation between **commercial-safe** open-source components (stored under `/scratch/embodied/` at runtime) and **non-commercial research-only** assets (physically isolated under `/scratch/embodied/research_nc_only/`).

---

## 1. Commercial-Safe Runtime Whitelist (`/scratch/embodied/`)

### 1.1 Active Verified Runtime Dependencies & Pretrained Models

All components below have been verified against their upstream `LICENSE` files and Hugging Face model cards and are permitted in the main commercial pipeline subject to their attribution and upstream provenance notes:

| Component | Upstream Repository / Package | License | Compliance & Provenance Notes |
| :--- | :--- | :--- | :--- |
| **`Qwen/Qwen3-VL-8B-Instruct`** | `https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct` | **Apache-2.0** | Asynchronous System-2 vision-language planner & semantic verification backbone used in Phases 13–19. Runtime download only (zero weights committed). Retain Apache-2.0 notice. |
| **`Qwen/Qwen2.5-VL-7B-Instruct`** | `https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct` | **Apache-2.0** | Alternative open-weights VLM evaluator; runtime download only. Retain Apache-2.0 notice. |
| **`accelerate`** | `huggingface/accelerate` | **Apache-2.0** | Device placement and low-memory inference loader for VLM/VLA runtime pipelines. |
| **`bitsandbytes`** | `bitsandbytes-foundation/bitsandbytes` | **MIT** | 4-bit/8-bit quantization backend used for VRAM-efficient VLM inference on 22 GiB L4 GPUs. |
| **`lerobot/smolvla_base`** | `https://huggingface.co/lerobot/smolvla_base` (SHA `5e8d12a6...`, ~450M) | **Apache-2.0** | Commercial-safe weights & code; retain Apache-2.0 notice. **Dataset provenance note**: fine-tuned on community robotics datasets (LeRobot SO-100/OXE subsets); downstream commercial deployment should document fine-tuning data lineage. |
| **`HuggingFaceTB/SmolVLM2-500M-Video-Instruct`** | `https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (SHA `4cde9d20...`) | **Apache-2.0** | VLM backbone & tokenizer used by `smolvla_base`. Retain Apache-2.0 attribution and review upstream pretraining corpus lineage before external product release. |
| **LeRobot (`lerobot 0.4.4`)** | `huggingface/lerobot` | **Apache-2.0** | Standard Parquet + H.264 MP4 v3.0 data bus. |
| **ManiSkill 3 (`mani-skill 3.0.1`)** | `haosulab/ManiSkill` | **Apache-2.0** | **CRITICAL (`HC-6`)**: Code is Apache-2.0, but optional downloadable 3D object packs carry **CC BY-NC** licenses. Commercial pipelines MUST stay restricted to procedural / Apache-2.0 / BSD tasks (`PickCube-v1`, `PushCube-v1`, `PullCube-v1`, `StackCube-v1`, `PegInsertionSide-v1`, Panda URDF; runtime source-verified zero YCB/NC mesh assets) and exclude all `CC BY-NC` 3D meshes. |
| **SAPIEN (`sapien 3.0.3`)** | `haosulab/SAPIEN` | **Apache-2.0 / MIT** | Physics & Vulkan rendering backend for ManiSkill 3. |
| **LeWorldModel (`le-wm`)** | `lucas-maes/le-wm` (SHA `8edfeb33...`) | **MIT** | JEPA world-model track (`jepa.py` / `module.py`). |
| **`mujocolab/mjlab` (`mjlab 1.6.0`)** | `mujocolab/mjlab` (SHA `447b0edb...`) | **Apache-2.0** | Stack B humanoid RL environment wrapper. |
| **`unitreerobotics/unitree_rl_mjlab`** | `unitreerobotics/unitree_rl_mjlab` (SHA `9a8e1313...`) | **Apache-2.0** | Unitree G1 29-DoF MJCF & task assets (fetched at runtime; zero meshes committed). |
| **MuJoCo (`mujoco 3.11.0` / `3.17.0`) & `mujoco-warp`** | `google-deepmind/mujoco`, `google-deepmind/mujoco_warp` | **Apache-2.0** | CPU `float64` Sim2Sim & GPU Warp physics engines. |
| **NVIDIA Warp (`warp-lang`)** | `NVIDIA/warp` | **Apache-2.0** | GPU simulation kernel compiler used by `mjlab` / `mujoco-warp`. Enforce CUDA 12.x compatibility ceiling against host drivers. |
| **`rsl-rl-lib` (`5.4.2`)** | `leggedrobotics/rsl_rl` | **BSD-3-Clause** | On-policy PPO RL library used for Unitree G1 S0 training. |
| **ONNX Runtime (`onnxruntime`)** | `microsoft/onnxruntime` | **MIT** | Sim2Sim cross-solver policy export & CPU inference runtime. |
| **HuggingFace `transformers` (`4.57.6`) & `peft` (`0.21.3`)** | `huggingface/transformers`, `huggingface/peft` | **Apache-2.0** | VLM/VLA model & LoRA adapter layers. |
| **`RLinf/RLinf`** | `RLinf/RLinf` (SHA `0e679a3d...`) | **Apache-2.0** | Reference repository for online VLA RL design; retain Apache-2.0 notice. |
| **`rclone` (`v1.76.1`)** | `rclone/rclone` | **MIT** | Optional user-space CLI binary for `HC-2` object-storage relay. |
| **`facebook/dinov2-small`** (`dinov2-small`, ~22M) | `https://huggingface.co/facebook/dinov2-small` (`model.safetensors`, `88,249,960 B`, SHA-256 `ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1`; `config.json` SHA-256 `1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d`) | **Apache-2.0** | Strictly frozen pretrained visual backbone for tabletop JEPA/IBVS and dual-camera Unitree G1 pipelines. Upstream model card verified `license: apache-2.0`. |
| **`facebookresearch/vjepa2`** (`vjepa2_ac_vit_giant`, ~1.317B) | `https://github.com/facebookresearch/vjepa2` (commit `204698b45b3712590f06245fbfba32d3be539812`) + official Meta CDN `https://dl.fbaipublicfiles.com/vjepa2/vjepa2-ac-vitg.pt` (`11,760,743,310 B`, SHA-256 `0b5e3c4bf77a473cd8c61d32fbd87b28cdbba043fb3b8267f3b8bcfb1d5b9e6b`) | **MIT** | Upstream repo `LICENSE` verified MIT (Meta Platforms, Inc., 2025). Strictly frozen 1.01B ViT-g encoder + 305M DROID action-conditioned predictor used for offline `S2->S1` distillation (zero test-time 1.32B overhead). |
| **`timm` (`1.0.32`)** | `huggingface/pytorch-image-models` | **Apache-2.0** | Lightweight `drop_path` dependency required by upstream `facebookresearch/vjepa2`. |
| **`torchvision` `ResNet-18` (`resnet18_tv_in1k`)** | `pytorch/vision` / `timm/resnet18.tv_in1k` (`resnet18_tv_in1k.pth`, SHA-256 `19b09237bf0e4694f5807b91b082bd026d9c932ae21174b39583b6aaf2c80901`) | **BSD-3-Clause (`torchvision`) / Apache-2.0 (`timm`)** | ImageNet-1K pretrained visual backbone used in Clean-Room spatial BPTT (`cleanroom_spatial_bptt.py`) and frozen JEPA-v3 (`pretrained_jepa_v3.py`). |
| **PyTorch (`2.6.0+cu124` / `2.8.0+cu128`), NumPy, SciPy, Gymnasium, Safetensors** | Upstream OSS | **BSD-3-Clause / MIT / Apache-2.0** | Core deep learning, numerical, RL interface, and safe weight serialization stack. |
| **Runtime Media Tools (`ffmpeg`, `imageio-ffmpeg`, `num2words`)** | Upstream OS / PyPI packages | **LGPL-2.1+ / GPL-2.0+ (system apt/pip only)** | Runtime-only dependencies installed dynamically inside containers (`0` binaries committed in Git). Do not bundle GPL `ffmpeg`/`libx264` binaries into publicly redistributed container images without complying with GPL source-offer obligations. |
| **Colab Stage M1 Reusable Env Pack (`emb-mujoco-cu124.tar.zst`) & OSS Runtime Deps** | `gdrive:Embodied_AI_Cloud/env_packs/noble/emb-mujoco-cu124.tar.zst` (`2,528,137,033 B`, SHA-256 `046121074b8ecb242668c6e10e3aad3146cad2e8537cac239cdd343b31e2396d`) | **Apache-2.0 / MIT / BSD-3-Clause / PSF / MIT-CMU** | Relocatable Python 3.12 virtualenv for Ubuntu 24.04 (`noble`) GPU workers (`torch==2.6.0+cu124`, `mujoco==3.11.0`, `pyzmq`, `scipy`, `onnxruntime`, `safetensors`, etc.). Zero `CC BY-NC` assets and zero `cu129`/`cu13` wheels. |
| **Colab Stage M2 Reusable Env Pack (`emb-ms3-cu124.tar.zst`) & OSS Runtime Deps** | `gdrive:Embodied_AI_Cloud/env_packs/noble/emb-ms3-cu124.tar.zst` (`2,889,814,132 B`, SHA-256 `db94fd89453ad4cb24ebc8c9fada0b9e3dcc22873f9c3bbe22c75607a57ec72a`) | **Apache-2.0 / MIT / BSD-3-Clause / PSF / MIT-CMU** | Relocatable Python 3.12 virtualenv for Ubuntu 24.04 (`noble`) GPU workers (`torch==2.6.0+cu124`, `mani-skill==3.0.1`, `sapien==3.0.3`, `transformers==4.57.6`, `timm==1.0.32`, pinned `le-wm@8edfeb33` & `vjepa2@204698b4`). Zero `CC BY-NC` 3D assets. |

### 1.2 Optional / Special-Terms External Integrations

| Component | Upstream Repository / Source | License | Compliance Notes |
| :--- | :--- | :--- | :--- |
| **Isaac Lab 3.0 / Newton** | `isaac-sim/IsaacLab` | Apache-2.0 / BSD-3-Clause | Base `nvcr.io/nvidia/isaac-sim:5.1.0` container is governed by NVIDIA Omniverse / Isaac Sim License (`ACCEPT_EULA=Y`). |
| **RoboTwin 2.0 / VLA-Arena / FALCON / DISCOVERSE** | Upstream GitHub | MIT / Apache-2.0 | Verify individual 3D mesh asset licenses before commercial export. |
| **openpi ($\pi_0 / \pi_{0.5}$)** | `Physical-Intelligence/openpi` | Apache-2.0 (code) + Gemma Terms of Use (PaliGemma) | Derivatives using PaliGemma / Gemma weights MUST comply with [Gemma Terms of Use](https://ai.google.dev/gemma/terms). |
| **NVIDIA GR00T N1.7-3B, Cosmos-Reason2-2B, SONIC** | `nvidia/GR00T-N1.7-3B`, `nvidia/Cosmos-Reason2-2B` | Apache-2.0 (code) + **NVIDIA Open Model License** (weights) | Permits commercial use & derivative fine-tuning; retain NVIDIA attribution and comply with NVIDIA Open Model License terms. |
| **Spirit-v1.5** | `Spirit-AI-Team/spirit-v1.5` | Apache-2.0 | Lock PyTorch wheels to `<= cu128` for CUDA 12.x driver parity. |

---

## 2. Physically Isolated Non-Commercial Zone (`/scratch/embodied/research_nc_only/`)

The following projects/weights carry **Non-Commercial (`CC BY-NC*`)** restrictions or lack open-source licenses. They are **STRICTLY FORBIDDEN** in `/scratch/embodied/{datasets,runs,stacks}` and MUST NEVER flow into commercial training datasets, LoRA adapters, or production checkpoints:

| Component | Upstream | License / Restriction | Isolation Rule |
| :--- | :--- | :--- | :--- |
| **RoboJEPA** | `facebookresearch/robo_jepa` | **CC BY-NC-SA 4.0** | Must remain inside `/scratch/embodied/research_nc_only/` only. |
| **Agibot-World (GO-1)** | `OpenDriveLab/Agibot-World` | **CC BY-NC-SA 4.0** | Must remain inside `/scratch/embodied/research_nc_only/` only. |
| **I-JEPA / legacy JEPA** | `facebookresearch/ijepa`, `jepa` | **CC-BY-NC-4.0** | Must remain inside `/scratch/embodied/research_nc_only/` only. |
| **Early GR00T NC Snapshots (< N1.7)** | Legacy checkpoints | Non-Commercial Research | Use GR00T N1.7+ under NVIDIA Open Model License instead. |
| **DreamZero 14B** | `dreamzero0/dreamzero` | Non-Commercial + CUDA 12.9+/H100 incompatible | Excluded from commercial pipeline. |
| **ManiSkill 3 CC BY-NC Asset Packs** | Third-party 3D datasets | **CC BY-NC** | Excluded from commercial exports; isolate under `research_nc_only/` if inspected for benchmarks. |
| **`Roll-JEPA`** | `teee000/Roll-JEPA` | **`license: None` (All Rights Reserved / Unlicensed)** | **STRICTLY FORBIDDEN to clone, download, or copy any source code** anywhere in `embodied-control`; only 100% Clean-Room implementations derived from public mathematical principles (e.g., `stacks/jepa_lewm/cleanroom_spatial_bptt.py`) are permitted. |

---

## 3. Audit Trail Requirement

Every evaluation/training record written via `bin/log_audit_run.py` MUST pass strict canonical v2 validation:
- `license_tier`: `"commercial_safe"` or `"research_nc_only"`
- `commit_sha`: real 7–40 hex Git commit SHA (resolved from `.git`, `.embodied_commit_sha`, or `EMBODIED_COMMIT_SHA`; `"unknown"` is hard-rejected)
- `upstream_commits`: non-empty JSON mapping of exact Git SHAs / package versions
- `ckpt_sha256`: non-empty 64-char hex SHA-256 digest(s)
- `metrics`: non-empty quantitative telemetry object
- Commercial export scripts MUST reject any artifact tagged `research_nc_only` or referencing `/scratch/embodied/research_nc_only/`.

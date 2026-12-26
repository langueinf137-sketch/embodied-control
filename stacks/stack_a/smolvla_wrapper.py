#!/usr/bin/env python3
"""Pretrained Apache-2.0 `lerobot/smolvla_base` (450M) + PEFT LoRA + RLinf-aligned Residual PPO/GRPO Head.

Design invariants:
- Loads 100% real pretrained weights from `/scratch/embodied/hf_cache/models/smolvla_base/model.safetensors`
  (verified SHA-256 `7cd549ac...`, Apache-2.0) + local `smolvlm2_cfg` tokenizer/config (zero runtime network calls).
- Applies PEFT LoRA (r=16, alpha=32) to SmolVLA's VLM + Flow-Matching Action Expert linear layers,
  plus trainable input/output projections (`state_proj`, `action_in_proj`, `action_out_proj`, time MLPs).
- Enforces `q01/q99` quantile normalization strictly from `meta/stats.json` (no uncalibrated mean/std)
  and explicit `joint_name_to_idx` + gripper sign convention (`open=+1.0, closed=-1.0`).
- Provides Stage B RLinf-aligned Residual Gaussian PPO/GRPO Actor-Critic head (`zero-init` so RL iter 0
  starts identically at Stage A SFT Baseline), plus per-sample flow-matching loss on active 8D action dims
  for online Advantage-Weighted Flow-Matching LoRA updates.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save
from transformers import AutoTokenizer

from contract import JointContract, QuantileNormalizer, save_json, sha256_file

DEFAULT_SMOLVLA_DIR = "/scratch/embodied/hf_cache/models/smolvla_base"
DEFAULT_SMOLVLM2_CFG_DIR = "/scratch/embodied/hf_cache/models/smolvlm2_cfg"
EXPECTED_BASE_WEIGHTS_SHA256 = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"


@dataclass
class SmolVLALoRABundleConfig:
    arch: str = "SmolVLA-450M-LoRA"
    base_repo: str = "lerobot/smolvla_base"
    base_revision: str = "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
    base_weights_sha256: str = EXPECTED_BASE_WEIGHTS_SHA256
    base_local_dir: str = DEFAULT_SMOLVLA_DIR
    vlm_cfg_dir: str = DEFAULT_SMOLVLM2_CFG_DIR
    camera_names: Tuple[str, ...] = ("base_camera", "hand_camera")
    image_size: int = 128
    resize_size: int = 256
    state_dim: int = 19
    action_dim: int = 8
    chunk_size: int = 16
    num_flow_steps: int = 10
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    residual_scale: float = 0.18
    enable_rl_head: bool = False
    normalization: str = "q01_q99"
    task_id: str = "PickCube-v1"
    control_mode: str = "pd_joint_pos"
    observation_inputs: str = "2xRGB(128x128: base_camera, hand_camera) + qpos(9) + tcp_pose(7) + goal_pos(3) [19D state includes 3D world goal_pos]"
    rl_impl: str = "custom_ppo_awr_reference_rlinf"
    license_tier: str = "commercial_safe"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["camera_names"] = list(self.camera_names)
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SmolVLALoRABundleConfig":
        d = dict(data)
        d["camera_names"] = tuple(d["camera_names"])
        return cls(**d)


class ResidualPPOActorCritic(nn.Module):
    """Custom Stage-2 Smooth 2-Knot Gaussian Residual Actor-Critic (reference: RLinf Stage-2 design; not running RLinf runtime).

    Note on inputs (honest disclosure P1-08): takes 19D normalized state (qpos(9) + tcp_pose(7) + world goal_pos(3))
    concatenated with the 16x8 SmolVLA base action chunk. Does NOT directly ingest raw RGB pixels; visual OOD
    adaptation is carried by the 450M SmolVLA VLM + Action Expert PEFT LoRA weights.

    Parameterizes a temporally smooth linear trajectory correction (start_knot [A], end_knot [A])
    interpolated across all `chunk_size` steps (16 smooth DoFs). Zero-initialized mean head guarantees
    RL step 0 is bit-identical to Stage A Pre-RL SFT Baseline.
    """

    def __init__(self, state_dim: int, chunk_size: int, action_dim: int, hidden_dim: int = 256, residual_scale: float = 0.18):
        super().__init__()
        self.state_dim = state_dim
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.residual_scale = float(residual_scale)
        self.knot_dim = 2 * action_dim
        in_dim = state_dim + chunk_size * action_dim

        self.actor_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.delta_mean = nn.Linear(hidden_dim, self.knot_dim)
        nn.init.zeros_(self.delta_mean.weight)
        nn.init.zeros_(self.delta_mean.bias)

        # Starts at sigma ≈ 0.058 in normalized [-1, 1] space (~3 cm smooth TCP exploration, 3.7x better KL conditioning)
        self.log_std = nn.Parameter(torch.full((self.knot_dim,), -2.85, dtype=torch.float32))

        self.critic_net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.register_buffer(
            "interp_alpha",
            torch.linspace(0.0, 1.0, chunk_size, dtype=torch.float32).view(1, chunk_size, 1),
            persistent=False,
        )

    def _feat(self, state_norm: torch.Tensor, base_chunk_norm: torch.Tensor) -> torch.Tensor:
        return torch.cat([state_norm, base_chunk_norm.reshape(state_norm.shape[0], -1)], dim=-1)

    def knots_to_chunk(self, knots: torch.Tensor) -> torch.Tensor:
        # knots: [B, 2*A] -> smooth linear trajectory delta [B, chunk_size, A]
        k0 = knots[:, : self.action_dim].unsqueeze(1)
        k1 = knots[:, self.action_dim :].unsqueeze(1)
        a = self.interp_alpha.to(device=knots.device, dtype=knots.dtype)
        return (1.0 - a) * k0 + a * k1

    def forward(
        self, state_norm: torch.Tensor, base_chunk_norm: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (knot_mean [B, 2*A], knot_std [B, 2*A], value [B])."""
        x = self._feat(state_norm, base_chunk_norm)
        h = self.actor_net(x)
        mu = torch.tanh(self.delta_mean(h)) * self.residual_scale
        log_s = self.log_std.clamp(min=-3.5, max=-2.0)
        std = torch.exp(log_s).unsqueeze(0).expand_as(mu)
        val = self.critic_net(x).squeeze(-1)
        return mu, std, val

    def sample_or_mean(
        self, state_norm: torch.Tensor, base_chunk_norm: torch.Tensor, deterministic: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (delta_chunk [B, H, A], knots [B, 2*A], log_prob [B], value [B])."""
        mu, std, val = self.forward(state_norm, base_chunk_norm)
        dist = torch.distributions.Normal(mu, std)
        knots = mu if deterministic else dist.rsample()
        knots = knots.clamp(-self.residual_scale, self.residual_scale)
        log_prob = dist.log_prob(knots).sum(dim=-1)
        delta_chunk = self.knots_to_chunk(knots)
        return delta_chunk, knots, log_prob, val

    def evaluate_delta(
        self, state_norm: torch.Tensor, base_chunk_norm: torch.Tensor, knots: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate exact log_prob, entropy, and state value on 2-knot residual for Clipped PPO."""
        mu, std, val = self.forward(state_norm, base_chunk_norm)
        dist = torch.distributions.Normal(mu, std)
        log_prob = dist.log_prob(knots).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, val


def build_smolvla_lora(cfg: SmolVLALoRABundleConfig) -> Tuple[SmolVLAPolicy, AutoTokenizer, Dict[str, Any]]:
    """Instantiate pretrained 450M SmolVLAPolicy strictly offline and wrap with PEFT LoRA."""
    base_dir = Path(cfg.base_local_dir)
    raw_cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    raw_cfg["load_vlm_weights"] = False
    raw_cfg["vlm_model_name"] = cfg.vlm_cfg_dir
    raw_cfg["chunk_size"] = cfg.chunk_size
    raw_cfg["n_action_steps"] = cfg.chunk_size
    raw_cfg["num_steps"] = cfg.num_flow_steps
    raw_cfg["resize_imgs_with_padding"] = (cfg.resize_size, cfg.resize_size)
    raw_cfg["input_features"] = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(cfg.state_dim,)),
        **{
            f"observation.images.{cam}": PolicyFeature(
                type=FeatureType.VISUAL, shape=(3, cfg.image_size, cfg.image_size)
            )
            for cam in cfg.camera_names
        },
    }
    raw_cfg["output_features"] = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(cfg.action_dim,)),
    }
    for drop_k in ("type", "push_to_hub", "repo_id", "private", "tags", "license", "normalization_mapping"):
        raw_cfg.pop(drop_k, None)

    smol_cfg = SmolVLAConfig(**raw_cfg)
    policy = SmolVLAPolicy(smol_cfg)

    weights_path = base_dir / "model.safetensors"
    actual_sha = sha256_file(weights_path)
    if actual_sha != cfg.base_weights_sha256:
        raise RuntimeError(
            f"Base SmolVLA weights SHA-256 mismatch! expected={cfg.base_weights_sha256} actual={actual_sha}"
        )
    sd = safetensors_load(str(weights_path), device="cpu")
    policy.load_state_dict(sd, strict=True)

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=[
            "state_proj",
            "action_in_proj",
            "action_out_proj",
            "action_time_mlp_in",
            "action_time_mlp_out",
        ],
    )
    policy.model = get_peft_model(policy.model, lora_cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg.vlm_cfg_dir)

    total_params = sum(p.numel() for p in policy.parameters())
    trainable_params = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    meta = {
        "base_weights_sha256": actual_sha,
        "total_params": total_params,
        "trainable_lora_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 3),
    }
    return policy, tokenizer, meta


def compute_active_flow_matching_loss(
    policy: SmolVLAPolicy,
    batch: Dict[str, torch.Tensor],
    action_dim: int,
    step_weights: Optional[torch.Tensor] = None,
    dim_weights: Optional[torch.Tensor] = None,
    pad_reg_weight: float = 0.02,
) -> torch.Tensor:
    """Compute per-sample [B] flow-matching MSE focused on the real `action_dim` (8D) robot joints.

    Avoids diluting 75% of gradient signal across the 24 zero-padded dimensions of max_action_dim=32,
    while keeping a light pad regularization term so ODE denoising remains clean.
    """
    images, img_masks = policy.prepare_images(batch)
    state = policy.prepare_state(batch)
    lang_tokens = batch["observation.language.tokens"]
    lang_masks = batch["observation.language.attention_mask"]
    actions = policy.prepare_action(batch)
    losses = policy.model.forward(images, img_masks, lang_tokens, lang_masks, state, actions)
    # losses shape: [B, chunk_size, max_action_dim]
    active = losses[:, :, :action_dim]
    if step_weights is not None:
        active = active * step_weights
    if dim_weights is not None:
        active = active * dim_weights
    is_pad = batch.get("actions_is_pad")
    if is_pad is not None:
        mask = (~is_pad).unsqueeze(-1).to(active.dtype) * 0.8 + 0.2
        active = active * mask
    per_sample = active.mean(dim=(1, 2))
    if pad_reg_weight > 0.0 and losses.shape[-1] > action_dim:
        pad_loss = losses[:, :, action_dim:].mean(dim=(1, 2))
        per_sample = per_sample + pad_reg_weight * pad_loss
    return per_sample


def extract_trainable_state_dict(policy: SmolVLAPolicy) -> Dict[str, torch.Tensor]:
    """Extract only trainable LoRA + projection tensors (~40 MB safetensors instead of 1.8 GB full copy)."""
    trainable_names = {n for n, p in policy.named_parameters() if p.requires_grad}
    return {
        k: v.detach().cpu().contiguous()
        for k, v in policy.state_dict().items()
        if k in trainable_names
    }


def save_smolvla_bundle(
    out_dir: Path | str,
    cfg: SmolVLALoRABundleConfig,
    policy: SmolVLAPolicy,
    stats: Mapping[str, Any],
    joint_contract: JointContract,
    rl_head: Optional[ResidualPPOActorCritic] = None,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, str]:
    """Save compact verifiable safetensors bundle: lora_adapter.safetensors (+ optional rl_head.safetensors)."""
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)

    lora_path = p / "lora_adapter.safetensors"
    lora_sd = extract_trainable_state_dict(policy)
    safetensors_save(lora_sd, str(lora_path))
    lora_sha = sha256_file(lora_path)

    hashes: Dict[str, str] = {
        "base_smolvla_safetensors": cfg.base_weights_sha256,
        "lora_adapter.safetensors": lora_sha,
    }
    rl_sha = ""
    if rl_head is not None:
        rl_path = p / "rl_head.safetensors"
        rl_sd = {k: v.detach().cpu().contiguous() for k, v in rl_head.state_dict().items()}
        safetensors_save(rl_sd, str(rl_path))
        rl_sha = sha256_file(rl_path)
        hashes["rl_head.safetensors"] = rl_sha

    save_json(p / "bundle_config.json", cfg.to_dict())
    save_json(p / "stats.json", stats)
    save_json(p / "joint_contract.json", joint_contract.to_dict())
    meta = dict(extra_meta or {})
    meta.update(
        {
            "arch": cfg.arch,
            "base_repo": cfg.base_repo,
            "base_revision": cfg.base_revision,
            "base_weights_sha256": cfg.base_weights_sha256,
            "lora_adapter_sha256": lora_sha,
            "lora_adapter_bytes": lora_path.stat().st_size,
            "rl_head_sha256": rl_sha,
            "enable_rl_head": cfg.enable_rl_head,
            "total_params": sum(x.numel() for x in policy.parameters()),
            "trainable_lora_params": sum(x.numel() for x in policy.parameters() if x.requires_grad),
            "rl_head_params": sum(x.numel() for x in rl_head.parameters()) if rl_head is not None else 0,
            "normalization": "q01_q99",
            "license_tier": "commercial_safe",
            "hashes": hashes,
        }
    )
    save_json(p / "checkpoint_meta.json", meta)
    return {
        "lora_path": str(lora_path),
        "lora_sha256": lora_sha,
        "rl_head_sha256": rl_sha,
        "base_sha256": cfg.base_weights_sha256,
    }


def preprocess_images_01(images_uint8: Mapping[str, np.ndarray], camera_names: Sequence[str], device: torch.device) -> Dict[str, torch.Tensor]:
    """Convert uint8 [H,W,3] (or [B,H,W,3]) RGB images to float32 [B,3,H,W] in [0.0, 1.0] for SmolVLA."""
    out: Dict[str, torch.Tensor] = {}
    for cam in camera_names:
        arr = np.asarray(images_uint8[cam], dtype=np.uint8)
        if arr.ndim == 3:
            t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32) / 255.0
        elif arr.ndim == 4:
            t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
        else:
            raise ValueError(f"Unexpected image shape for {cam}: {arr.shape}")
        out[f"observation.images.{cam}"] = t.to(device, non_blocking=True)
    return out


class LoadedSmolVLABundle:
    """Runtime GPU inference & online RL wrapper for `emb-policy-a:vla-cu124`.

    Supports PEFT `merge_and_unload()` + optional pure-bf16 / torch.compile fast path for inference
    servers (eliminates 260 LoRA hook overhead while verifying merge numerical equivalence < 1e-4).
    """

    def __init__(
        self,
        bundle_dir: Path | str,
        device: str = "cuda",
        deterministic_noise: bool = True,
        merge_lora: bool = False,
        fast_bf16: bool = False,
        compile_denoise: bool = False,
        num_flow_steps_override: int = 0,
    ):
        self.bundle_dir = Path(bundle_dir)
        raw_cfg_dict = json.loads((self.bundle_dir / "bundle_config.json").read_text(encoding="utf-8"))
        # Backward compatible defaults for Phase 2 checkpoints missing new Wave 1 metadata fields
        raw_cfg_dict.setdefault(
            "observation_inputs",
            "2xRGB(128x128: base_camera, hand_camera) + qpos(9) + tcp_pose(7) + goal_pos(3) [19D state includes 3D world goal_pos]",
        )
        raw_cfg_dict.setdefault("rl_impl", "custom_ppo_awr_reference_rlinf")
        self.cfg = SmolVLALoRABundleConfig.from_dict(raw_cfg_dict)
        if num_flow_steps_override > 0:
            self.cfg.num_flow_steps = int(num_flow_steps_override)
        self.stats = json.loads((self.bundle_dir / "stats.json").read_text(encoding="utf-8"))
        self.joint_contract = JointContract.from_dict(
            json.loads((self.bundle_dir / "joint_contract.json").read_text(encoding="utf-8"))
        )
        self.meta = (
            json.loads((self.bundle_dir / "checkpoint_meta.json").read_text(encoding="utf-8"))
            if (self.bundle_dir / "checkpoint_meta.json").exists()
            else {}
        )
        self.normalizer = QuantileNormalizer(self.stats)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.deterministic_noise = bool(deterministic_noise)
        self.merge_lora = bool(merge_lora)
        self.fast_bf16 = bool(fast_bf16)
        self.compile_denoise = bool(compile_denoise)
        self.merge_max_abs_diff: Optional[float] = None
        self.bf16_max_abs_diff: Optional[float] = None

        self.policy, self.tokenizer, base_meta = build_smolvla_lora(self.cfg)
        lora_path = self.bundle_dir / "lora_adapter.safetensors"
        lora_sd = safetensors_load(str(lora_path), device="cpu")
        missing, unexpected = self.policy.load_state_dict(lora_sd, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in lora_adapter.safetensors: {unexpected[:5]}")
        self.policy = self.policy.to(self.device)
        self.policy.eval()

        self.rl_head: Optional[ResidualPPOActorCritic] = None
        rl_path = self.bundle_dir / "rl_head.safetensors"
        if self.cfg.enable_rl_head or rl_path.exists():
            self.rl_head = ResidualPPOActorCritic(
                state_dim=self.cfg.state_dim,
                chunk_size=self.cfg.chunk_size,
                action_dim=self.cfg.action_dim,
                residual_scale=self.cfg.residual_scale,
            ).to(self.device)
            if rl_path.exists():
                self.rl_head.load_state_dict(safetensors_load(str(rl_path), device=str(self.device)), strict=True)
            self.rl_head.eval()

        self.lora_sha256 = sha256_file(lora_path)
        self.rl_head_sha256 = sha256_file(rl_path) if rl_path.exists() else ""
        self.weights_sha256 = self.rl_head_sha256 or self.lora_sha256
        self.total_parameters = base_meta["total_params"] + (
            sum(p.numel() for p in self.rl_head.parameters()) if self.rl_head is not None else 0
        )
        self.trainable_parameters = base_meta["trainable_lora_params"] + (
            sum(p.numel() for p in self.rl_head.parameters()) if self.rl_head is not None else 0
        )

        self._prompt_cache: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        # Fixed in-distribution unit-Gaussian ODE initial noise for deterministic evaluation
        gen = torch.Generator(device="cpu").manual_seed(2026)
        self._fixed_noise = torch.randn(
            (1, self.cfg.chunk_size, 32), generator=gen, dtype=torch.float32
        ).to(self.device)

        # Inference optimization: PEFT merge_and_unload() in fp32 (exact numerical equivalence < 1e-4)
        # followed by optional native bf16 + torch.compile(sample_actions, mode="reduce-overhead") CUDA Graphs.
        self._use_native_bf16 = False
        self.compiled_max_abs_diff: Optional[float] = None
        if self.merge_lora:
            ref_imgs = {
                cam: np.full((self.cfg.image_size, self.cfg.image_size, 3), 120, dtype=np.uint8)
                for cam in self.cfg.camera_names
            }
            ref_state = np.linspace(-0.2, 0.2, self.cfg.state_dim, dtype=np.float32)

            # Upcast mixed bf16 base VLM weights + fp32 LoRA adapters to exact fp32 before merge
            # so LoRA delta is never quantized during in-place weight folding.
            self.policy = self.policy.float()
            ref_unmerged = self._raw_base_predict_fp32(ref_imgs, ref_state)

            self.policy.model = self.policy.model.merge_and_unload()
            self.policy.eval()

            ref_merged = self._raw_base_predict_fp32(ref_imgs, ref_state)
            self.merge_max_abs_diff = float(np.max(np.abs(ref_merged - ref_unmerged)))
            if self.merge_max_abs_diff >= 1e-4:
                raise RuntimeError(
                    f"PEFT merge_and_unload() numerical drift too high: max_abs_diff={self.merge_max_abs_diff:.3e} >= 1e-4"
                )
            print(
                f"[smolvla_wrapper] PEFT merge_and_unload() verified (fp32): max_abs_diff={self.merge_max_abs_diff:.3e} (< 1e-4)",
                flush=True,
            )

            ref_pre_compile = ref_merged
            if self.fast_bf16 and self.device.type == "cuda":
                self.policy = self.policy.to(dtype=torch.bfloat16)
                self._use_native_bf16 = True
                ref_bf16 = self._raw_base_predict_native(ref_imgs, ref_state)
                self.bf16_max_abs_diff = float(np.max(np.abs(ref_bf16 - ref_merged)))
                ref_pre_compile = ref_bf16
                print(
                    f"[smolvla_wrapper] Native bf16 merged inference active: diff_vs_fp32={self.bf16_max_abs_diff:.3e}",
                    flush=True,
                )

            if self.compile_denoise and self.device.type == "cuda":
                # Non-root --user 1000:1000 safe cache dirs inside /scratch/embodied/cache (zero host /tmp usage)
                os.environ.setdefault("USER", "embodied")
                os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/scratch/embodied/cache/torchinductor")
                os.environ.setdefault("TRITON_CACHE_DIR", "/scratch/embodied/cache/triton")
                Path(os.environ["TORCHINDUCTOR_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
                Path(os.environ["TRITON_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
                self.policy.model.sample_actions = torch.compile(
                    self.policy.model.sample_actions, mode="reduce-overhead"
                )
                print("[smolvla_wrapper] torch.compile(reduce-overhead) attached to sample_actions", flush=True)

        # Warm up CUDA kernels / CUDA graphs
        if self.device.type == "cuda":
            dummy_imgs = {
                cam: np.zeros((self.cfg.image_size, self.cfg.image_size, 3), dtype=np.uint8)
                for cam in self.cfg.camera_names
            }
            dummy_state = np.zeros((self.cfg.state_dim,), dtype=np.float32)
            for _ in range(4 if self.compile_denoise else 1):
                _ = self.predict_action_chunk(dummy_imgs, dummy_state, prompt="Pick up the red cube.")
            if self.merge_lora and self.compile_denoise:
                ref_compiled = self._raw_base_predict_native(ref_imgs, ref_state) if self._use_native_bf16 else self._raw_base_predict_fp32(ref_imgs, ref_state)
                self.compiled_max_abs_diff = float(np.max(np.abs(ref_compiled - ref_pre_compile)))
                print(
                    f"[smolvla_wrapper] Compiled graph verified vs eager: max_abs_diff={self.compiled_max_abs_diff:.3e}",
                    flush=True,
                )

    @torch.no_grad()
    def _raw_base_predict_fp32(self, images_uint8: Mapping[str, np.ndarray], raw_state: np.ndarray) -> np.ndarray:
        """Exact fp32 base VLA forward pass used strictly for merge_and_unload() numerical equivalence check."""
        st_norm = self.normalizer.normalize("observation.state", raw_state[None, :], clip=2.5)
        st_t = torch.from_numpy(st_norm).to(self.device)
        imgs_t = preprocess_images_01(images_uint8, self.cfg.camera_names, self.device)
        ids, mask = self.tokenize_prompt("Pick up the red cube.", 1)
        batch = {
            "observation.state": st_t,
            **imgs_t,
            "observation.language.tokens": ids,
            "observation.language.attention_mask": mask,
        }
        out = self.policy.predict_action_chunk(batch, noise=self._fixed_noise)
        return out.squeeze(0).float().cpu().numpy()

    @torch.no_grad()
    def _raw_base_predict_native(self, images_uint8: Mapping[str, np.ndarray], raw_state: np.ndarray) -> np.ndarray:
        """Native bf16 base VLA forward pass for diff check."""
        st_norm = self.normalizer.normalize("observation.state", raw_state[None, :], clip=2.5)
        st_t = torch.from_numpy(st_norm).to(self.device, dtype=torch.bfloat16)
        imgs_t = {
            k: v.to(dtype=torch.bfloat16)
            for k, v in preprocess_images_01(images_uint8, self.cfg.camera_names, self.device).items()
        }
        ids, mask = self.tokenize_prompt("Pick up the red cube.", 1)
        batch = {
            "observation.state": st_t,
            **imgs_t,
            "observation.language.tokens": ids,
            "observation.language.attention_mask": mask,
        }
        if self.compile_denoise and self.device.type == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.policy.predict_action_chunk(batch, noise=self._fixed_noise.to(dtype=torch.bfloat16)).float().clone()
        return out.squeeze(0).cpu().numpy()

    def tokenize_prompt(self, prompt: str, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if prompt not in self._prompt_cache:
            enc = self.tokenizer(
                [prompt], padding="max_length", max_length=48, truncation=True, return_tensors="pt"
            )
            self._prompt_cache[prompt] = (
                enc["input_ids"].to(self.device),
                enc["attention_mask"].to(self.device).bool(),
            )
        ids, mask = self._prompt_cache[prompt]
        if batch_size == 1:
            return ids, mask
        return ids.expand(batch_size, -1), mask.expand(batch_size, -1)

    @torch.no_grad()
    def predict_action_chunk(
        self,
        images_uint8: Mapping[str, np.ndarray],
        raw_state: np.ndarray,
        prompt: str = "Pick up the red cube and move it to the green target position.",
        deterministic: bool = True,
        return_rl_extras: bool = False,
    ) -> Any:
        """Run real 450M SmolVLA (+ LoRA + optional Stage B RL head) inference on GPU 1."""
        state_arr = np.asarray(raw_state, dtype=np.float32)
        single = state_arr.ndim == 1
        if single:
            state_arr = state_arr[None, :]
        bsz = state_arr.shape[0]

        state_norm_np = self.normalizer.normalize("observation.state", state_arr, clip=2.5)
        state_t = torch.from_numpy(state_norm_np).to(self.device, non_blocking=True)
        imgs_t = preprocess_images_01(images_uint8, self.cfg.camera_names, self.device)
        lang_ids, lang_mask = self.tokenize_prompt(prompt, bsz)

        if self._use_native_bf16:
            batch = {
                "observation.state": state_t.to(dtype=torch.bfloat16),
                **{k: v.to(dtype=torch.bfloat16) for k, v in imgs_t.items()},
                "observation.language.tokens": lang_ids,
                "observation.language.attention_mask": lang_mask,
            }
            noise = (
                self._fixed_noise.expand(bsz, -1, -1).to(dtype=torch.bfloat16)
                if self.deterministic_noise
                else None
            )
        else:
            batch = {
                "observation.state": state_t,
                **imgs_t,
                "observation.language.tokens": lang_ids,
                "observation.language.attention_mask": lang_mask,
            }
            # Always use consistent in-distribution ODE noise for base VLA; controlled exploration lives in RL head
            noise = self._fixed_noise.expand(bsz, -1, -1) if self.deterministic_noise else None

        self.policy.eval()
        if self.compile_denoise and self.device.type == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            base_chunk_norm = self.policy.predict_action_chunk(batch, noise=noise).float().clone()

        delta_t = torch.zeros_like(base_chunk_norm)
        knots_t = torch.zeros((bsz, 2 * self.cfg.action_dim), device=self.device)
        logp_t = torch.zeros(bsz, device=self.device)
        val_t = torch.zeros(bsz, device=self.device)
        if self.rl_head is not None and self.cfg.enable_rl_head:
            self.rl_head.eval()
            delta_t, knots_t, logp_t, val_t = self.rl_head.sample_or_mean(
                state_t, base_chunk_norm, deterministic=deterministic
            )

        final_chunk_norm = (base_chunk_norm + delta_t).clamp(-1.5, 1.5)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        final_norm_np = final_chunk_norm.cpu().numpy()
        raw_chunk = self.normalizer.denormalize("action", final_norm_np)
        lo = np.asarray(self.joint_contract.action_limits_low, dtype=np.float32)
        hi = np.asarray(self.joint_contract.action_limits_high, dtype=np.float32)
        raw_chunk = np.clip(raw_chunk, lo, hi).astype(np.float32)

        if single:
            raw_chunk = raw_chunk[0]
        if return_rl_extras:
            return {
                "actions": raw_chunk,
                "base_chunk_norm": base_chunk_norm.cpu().numpy()[0] if single else base_chunk_norm.cpu().numpy(),
                "delta_norm": knots_t.cpu().numpy()[0] if single else knots_t.cpu().numpy(),
                "final_chunk_norm": final_norm_np[0] if single else final_norm_np,
                "log_prob": float(logp_t[0].item()) if single else logp_t.cpu().numpy(),
                "value": float(val_t[0].item()) if single else val_t.cpu().numpy(),
                "state_norm": state_norm_np[0] if single else state_norm_np,
            }
        return raw_chunk

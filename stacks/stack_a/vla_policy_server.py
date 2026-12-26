#!/usr/bin/env python3
"""Dual-Protocol SmolVLA-450M LoRA + RLinf-Aligned Online RL Policy Server (`emb-policy-a:vla-cu124` on GPU 1).

Serves pretrained `lerobot/smolvla_base` (450M Apache-2.0) + PEFT LoRA (+ optional Stage B PPO/GRPO RL head)
over Docker bridge `emb-net` speaking BOTH Phase 2 standard contracts:
  1. openpi-compatible WebSocket binary msgpack RPC: ws://0.0.0.0:8000 (alias ws://policy:8000)
  2. GR00T N1.7-compatible ZMQ REQ/REP msgpack RPC:  tcp://0.0.0.0:5555 (alias tcp://policy:5555)

Also supports decoupled online RL RPC operations (`infer_rl_step`, `rl_update`, `save_checkpoint`)
so GPU 2 (ManiSkill 3 rollout worker) and GPU 1 (SmolVLA LoRA + PPO/GRPO learner) run strictly isolated
across containers over `emb-net`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import websockets
import zmq

from contract import save_json
from rpc_protocol import PROTOCOL_GROOT_ZMQ, PROTOCOL_OPENPI_WS, pack_msg, unpack_msg
from smolvla_wrapper import (
    LoadedSmolVLABundle,
    ResidualPPOActorCritic,
    compute_active_flow_matching_loss,
    preprocess_images_01,
    save_smolvla_bundle,
)


class OnlineRLLearner:
    """Custom Dual-Update Online RL Optimizer on GPU 1 (design reference: RLinf Stage-2; RLinf code NOT executed):
    1. Exact Clipped PPO/GRPO Policy Gradient + Value Critic update on ResidualPPOActorCritic (fixed KL conditioning).
    2. Advantage-Weighted Flow-Matching LoRA update (RA-BC / RECAP-Flow) on SmolVLA PEFT LoRA weights,
       mixing 55% self-discovered successful online OOD trajectories + 45% Stage-A SFT anchor regularization
       (confound isolated via matched-step Stage A+ Pure-SFT Anchor Control).
    """

    def __init__(
        self,
        bundle: LoadedSmolVLABundle,
        ppo_lr: float = 3e-5,
        lora_rl_lr: float = 1e-4,
        ppo_clip_eps: float = 0.2,
        ppo_epochs: int = 4,
        target_kl: float = 0.035,
        awr_lora_steps: int = 20,
        awr_beta: float = 1.0,
        max_elite_buffer: int = 3000,
        sft_anchor_dataset: Optional[str] = None,
        sft_anchor_episodes: int = 40,
    ):
        self.bundle = bundle
        if self.bundle.rl_head is None:
            self.bundle.rl_head = ResidualPPOActorCritic(
                state_dim=bundle.cfg.state_dim,
                chunk_size=bundle.cfg.chunk_size,
                action_dim=bundle.cfg.action_dim,
                residual_scale=bundle.cfg.residual_scale,
            ).to(bundle.device)
        self.bundle.cfg.enable_rl_head = True
        self.ppo_clip_eps = float(ppo_clip_eps)
        self.ppo_epochs = int(ppo_epochs)
        self.target_kl = float(target_kl)
        self.awr_lora_steps = int(awr_lora_steps)
        self.awr_beta = float(awr_beta)
        self.max_elite_buffer = int(max_elite_buffer)
        self.elite_buf_states: List[np.ndarray] = []
        self.elite_buf_actions: List[np.ndarray] = []
        self.elite_buf_advs: List[float] = []
        self.elite_buf_imgs: Dict[str, List[np.ndarray]] = {c: [] for c in bundle.cfg.camera_names}

        self.ppo_opt = torch.optim.AdamW(self.bundle.rl_head.parameters(), lr=ppo_lr, weight_decay=1e-4)
        lora_params = [p for p in self.bundle.policy.parameters() if p.requires_grad]
        self.lora_opt = torch.optim.AdamW(lora_params, lr=lora_rl_lr, weight_decay=1e-4, betas=(0.9, 0.95))

        self.step_weights = torch.linspace(
            1.4, 0.7, bundle.cfg.chunk_size, device=bundle.device
        ).view(1, bundle.cfg.chunk_size, 1)
        self.dim_weights = torch.ones((1, 1, bundle.cfg.action_dim), device=bundle.device)
        self.dim_weights[0, 0, -1] = 1.5

        # Optional small clean SFT anchor buffer (prevents LoRA drift during online AWR updates)
        self.anchor_states = None
        self.anchor_actions = None
        self.anchor_imgs = None
        if sft_anchor_dataset and Path(sft_anchor_dataset).exists():
            from train_policy import load_lerobot_v3_arrays

            st, act, ep_idx, cams, _st_json, _jc = load_lerobot_v3_arrays(
                Path(sft_anchor_dataset), bundle.cfg.camera_names
            )
            keep = np.isin(ep_idx, np.unique(ep_idx)[:sft_anchor_episodes])
            self.anchor_states = bundle.normalizer.normalize("observation.state", st[keep], clip=2.5)
            self.anchor_actions = bundle.normalizer.normalize("action", act[keep], clip=1.5)
            self.anchor_imgs = {k: v[keep] for k, v in cams.items()}
            # Precompute valid indices that have a full chunk ahead within same episode
            kept_eps = ep_idx[keep]
            self.anchor_valid = []
            for ep in np.unique(kept_eps):
                idxs = np.where(kept_eps == ep)[0]
                e_end = int(idxs[-1]) + 1
                for g in idxs:
                    self.anchor_valid.append((int(g), e_end))
            print(f"[rl_learner] Loaded SFT anchor buffer: {len(self.anchor_valid)} chunks from {sft_anchor_episodes} eps", flush=True)

        self.round_idx = 0
        self.history: List[Dict[str, Any]] = []

    def _sample_anchor_batch(self, bsz: int, prompt: str) -> Optional[Dict[str, torch.Tensor]]:
        if self.anchor_states is None or not self.anchor_valid:
            return None
        rng = np.random.default_rng()
        pick = rng.integers(0, len(self.anchor_valid), size=bsz)
        h = self.bundle.cfg.chunk_size
        st_list, act_list = [], []
        cam_lists = {c: [] for c in self.bundle.cfg.camera_names}
        for p_i in pick:
            g, e_end = self.anchor_valid[int(p_i)]
            st_list.append(self.anchor_states[g])
            ch = self.anchor_actions[g : min(g + h, e_end)]
            if ch.shape[0] < h:
                ch = np.concatenate([ch, np.repeat(ch[-1:], h - ch.shape[0], axis=0)], axis=0)
            act_list.append(ch)
            for c in self.bundle.cfg.camera_names:
                cam_lists[c].append(self.anchor_imgs[c][g])
        imgs_t = preprocess_images_01(
            {c: np.stack(v, axis=0) for c, v in cam_lists.items()},
            self.bundle.cfg.camera_names,
            self.bundle.device,
        )
        ids, mask = self.bundle.tokenize_prompt(prompt, bsz)
        return {
            "observation.state": torch.from_numpy(np.stack(st_list, axis=0)).to(self.bundle.device),
            "action": torch.from_numpy(np.stack(act_list, axis=0)).to(self.bundle.device),
            **imgs_t,
            "observation.language.tokens": ids,
            "observation.language.attention_mask": mask,
        }

    def update(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run 1 complete RLinf-aligned Online RL round (PPO/GRPO on RL head + AWR Flow-Matching on LoRA)."""
        self.round_idx += 1
        t0 = time.perf_counter()

        states_norm = torch.from_numpy(np.asarray(payload["states_norm"], dtype=np.float32)).to(self.bundle.device)
        base_chunks = torch.from_numpy(np.asarray(payload["base_chunks_norm"], dtype=np.float32)).to(self.bundle.device)
        deltas = torch.from_numpy(np.asarray(payload["deltas_norm"], dtype=np.float32)).to(self.bundle.device)
        old_logp = torch.from_numpy(np.asarray(payload["old_log_probs"], dtype=np.float32)).to(self.bundle.device)
        advantages = torch.from_numpy(np.asarray(payload["advantages"], dtype=np.float32)).to(self.bundle.device)
        returns = torch.from_numpy(np.asarray(payload["returns"], dtype=np.float32)).to(self.bundle.device)
        prompt = str(payload.get("prompt", "Pick up the red cube and move it to the green target position."))

        n_samples = int(states_norm.shape[0])
        adv_norm = (advantages - advantages.mean()) / (advantages.std() + 1e-6)

        # 1. KL-guarded Clipped PPO/GRPO update on ResidualPPOActorCritic (fixed step size & minibatch=128)
        self.bundle.rl_head.train()
        ppo_losses, vf_losses, clip_fracs, kls, ents = [], [], [], [], []
        mb_size = min(128, n_samples)
        kl_early_stopped = False
        epochs_completed = 0
        for _ep in range(self.ppo_epochs):
            ep_kls = []
            perm = torch.randperm(n_samples, device=self.bundle.device)
            for start in range(0, n_samples, mb_size):
                idx = perm[start : start + mb_size]
                new_logp, entropy, new_val = self.bundle.rl_head.evaluate_delta(
                    states_norm[idx], base_chunks[idx], deltas[idx]
                )
                log_ratio = (new_logp - old_logp[idx]).clamp(-4.0, 4.0)
                ratio = torch.exp(log_ratio)
                adv_b = adv_norm[idx]
                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - self.ppo_clip_eps, 1.0 + self.ppo_clip_eps) * adv_b
                policy_loss = -torch.min(surr1, surr2).mean()
                vf_loss = 0.5 * F.smooth_l1_loss(new_val, returns[idx])
                ent_loss = -0.0005 * entropy.mean()
                total_loss = policy_loss + vf_loss + ent_loss

                self.ppo_opt.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.bundle.rl_head.parameters(), 0.5)
                self.ppo_opt.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                    clip_frac = ((ratio - 1.0).abs() > self.ppo_clip_eps).float().mean().item()
                ppo_losses.append(float(policy_loss.item()))
                vf_losses.append(float(vf_loss.item()))
                clip_fracs.append(float(clip_frac))
                kls.append(float(approx_kl))
                ep_kls.append(float(approx_kl))
                ents.append(float(entropy.mean().item()))
            epochs_completed += 1
            if ep_kls and float(np.mean(ep_kls)) > self.target_kl:
                kl_early_stopped = True
                break
        self.bundle.rl_head.eval()
        with torch.no_grad():
            det_mu, _det_std, _det_v = self.bundle.rl_head.forward(states_norm[: min(128, n_samples)], base_chunks[: min(128, n_samples)])
            rl_head_mean_abs_delta = float(det_mu.abs().mean().item())
            rl_head_max_abs_delta = float(det_mu.abs().max().item())

        # 2. Advantage-Weighted Flow-Matching LoRA Update (RLinf RA-BC / RECAP-Flow) on SmolVLA LoRA weights
        # Accumulates self-discovered successful/high-advantage OOD rollouts in a growing online replay buffer.
        lora_losses: List[float] = []
        new_elite_n = 0
        if "elite_states_norm" in payload and len(payload["elite_states_norm"]) > 0:
            e_st = np.asarray(payload["elite_states_norm"], dtype=np.float32)
            e_ac = np.asarray(payload["elite_actions_norm"], dtype=np.float32)
            e_ad = np.asarray(payload["elite_advantages"], dtype=np.float32)
            e_im = payload["elite_images"]
            new_elite_n = int(e_st.shape[0])
            for j in range(new_elite_n):
                self.elite_buf_states.append(e_st[j])
                self.elite_buf_actions.append(e_ac[j])
                self.elite_buf_advs.append(float(e_ad[j]))
                for c in self.bundle.cfg.camera_names:
                    self.elite_buf_imgs[c].append(np.asarray(e_im[c][j], dtype=np.uint8))
            if len(self.elite_buf_states) > self.max_elite_buffer:
                drop = len(self.elite_buf_states) - self.max_elite_buffer
                self.elite_buf_states = self.elite_buf_states[drop:]
                self.elite_buf_actions = self.elite_buf_actions[drop:]
                self.elite_buf_advs = self.elite_buf_advs[drop:]
                for c in self.bundle.cfg.camera_names:
                    self.elite_buf_imgs[c] = self.elite_buf_imgs[c][drop:]

        elite_n = len(self.elite_buf_states)
        if elite_n > 0 and self.awr_lora_steps > 0:
            e_states = np.stack(self.elite_buf_states, axis=0)
            e_actions = np.stack(self.elite_buf_actions, axis=0)
            e_advs = np.asarray(self.elite_buf_advs, dtype=np.float32)
            e_weights = np.exp(self.awr_beta * np.clip(e_advs, 0.0, 2.5)).astype(np.float32)
            e_weights = e_weights / (np.mean(e_weights) + 1e-6)
            e_bsz = min(24, elite_n)

            self.bundle.policy.train()
            rng = np.random.default_rng()
            for _step in range(self.awr_lora_steps):
                sel = rng.choice(elite_n, size=e_bsz, replace=(elite_n < e_bsz))
                st_t = torch.from_numpy(e_states[sel]).to(self.bundle.device)
                act_t = torch.from_numpy(e_actions[sel]).to(self.bundle.device)
                w_t = torch.from_numpy(e_weights[sel]).to(self.bundle.device)
                imgs_t = preprocess_images_01(
                    {c: np.stack([self.elite_buf_imgs[c][int(i)] for i in sel], axis=0) for c in self.bundle.cfg.camera_names},
                    self.bundle.cfg.camera_names,
                    self.bundle.device,
                )
                ids, mask = self.bundle.tokenize_prompt(prompt, e_bsz)
                rl_batch = {
                    "observation.state": st_t,
                    "action": act_t,
                    **imgs_t,
                    "observation.language.tokens": ids,
                    "observation.language.attention_mask": mask,
                }
                self.lora_opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    per_s = compute_active_flow_matching_loss(
                        self.bundle.policy,
                        rl_batch,
                        action_dim=self.bundle.cfg.action_dim,
                        step_weights=self.step_weights,
                        dim_weights=self.dim_weights,
                    )
                    loss_lora = (per_s * w_t).mean()
                    # 50/50 SFT anchor + self-discovered OOD success balance prevents forgetting while adapting to OOD
                    anchor_batch = self._sample_anchor_batch(min(16, e_bsz), prompt)
                    if anchor_batch is not None:
                        anchor_loss = compute_active_flow_matching_loss(
                            self.bundle.policy,
                            anchor_batch,
                            action_dim=self.bundle.cfg.action_dim,
                            step_weights=self.step_weights,
                            dim_weights=self.dim_weights,
                        ).mean()
                        loss_lora = 0.55 * loss_lora + 0.45 * anchor_loss
                loss_lora.backward()
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.bundle.policy.parameters() if p.requires_grad], max_norm=1.5
                )
                self.lora_opt.step()
                lora_losses.append(float(loss_lora.item()))
            self.bundle.policy.eval()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        rec = {
            "round": self.round_idx,
            "n_transitions": n_samples,
            "n_new_elite_chunks": new_elite_n,
            "n_elite_chunks": elite_n,
            "ppo_policy_loss": round(float(np.mean(ppo_losses)), 5) if ppo_losses else 0.0,
            "ppo_vf_loss": round(float(np.mean(vf_losses)), 5) if vf_losses else 0.0,
            "ppo_clip_frac": round(float(np.mean(clip_fracs)), 4) if clip_fracs else 0.0,
            "ppo_approx_kl": round(float(np.mean(kls)), 5) if kls else 0.0,
            "ppo_kl_early_stopped": kl_early_stopped,
            "ppo_epochs_completed": epochs_completed,
            "ppo_entropy": round(float(np.mean(ents)), 3) if ents else 0.0,
            "rl_head_mean_abs_delta": round(rl_head_mean_abs_delta, 5),
            "rl_head_max_abs_delta": round(rl_head_max_abs_delta, 5),
            "lora_steps_this_round": len(lora_losses),
            "lora_awr_loss": round(float(np.mean(lora_losses)), 5) if lora_losses else 0.0,
            "rl_log_std_mean": round(float(self.bundle.rl_head.log_std.detach().mean().item()), 4),
            "update_ms": round(elapsed_ms, 1),
        }
        self.history.append(rec)
        print(f"[rl_learner] Round {self.round_idx:02d} updated: {json.dumps(rec)}", flush=True)
        return rec


class VLAPolicyServerRuntime:
    def __init__(
        self,
        bundle: LoadedSmolVLABundle,
        host: str,
        ws_port: int,
        zmq_port: int,
        rl_learner: Optional[OnlineRLLearner] = None,
    ):
        self.bundle = bundle
        self.host = host
        self.ws_port = ws_port
        self.zmq_port = zmq_port
        self.rl_learner = rl_learner
        self.infer_lock = threading.Lock()
        self.ws_infer_ms: List[float] = []
        self.zmq_infer_ms: List[float] = []
        self.ws_sessions = 0
        self.started_at = time.time()
        self.stop_event = threading.Event()

    def metadata(self, protocol: str) -> Dict[str, Any]:
        return {
            "status": "ok",
            "protocol": protocol,
            "arch": self.bundle.cfg.arch,
            "base_repo": self.bundle.cfg.base_repo,
            "base_revision": self.bundle.cfg.base_revision,
            "base_weights_sha256": self.bundle.cfg.base_weights_sha256,
            "lora_adapter_sha256": self.bundle.lora_sha256,
            "rl_head_sha256": self.bundle.rl_head_sha256,
            "weights_sha256": self.bundle.weights_sha256,
            "enable_rl_head": self.bundle.cfg.enable_rl_head,
            "rl_impl": "custom_ppo_awr_reference_rlinf",
            "rlinf_executed": False,
            "observation_inputs": self.bundle.cfg.observation_inputs,
            "merge_lora": self.bundle.merge_lora,
            "merge_max_abs_diff": self.bundle.merge_max_abs_diff,
            "fast_bf16": self.bundle.fast_bf16,
            "bf16_max_abs_diff": self.bundle.bf16_max_abs_diff,
            "compile_denoise": self.bundle.compile_denoise,
            "compiled_max_abs_diff": self.bundle.compiled_max_abs_diff,
            "task_id": self.bundle.cfg.task_id,
            "control_mode": self.bundle.cfg.control_mode,
            "normalization": self.bundle.cfg.normalization,
            "license_tier": self.bundle.cfg.license_tier,
            "num_parameters": self.bundle.total_parameters,
            "trainable_parameters": self.bundle.trainable_parameters,
            "camera_names": list(self.bundle.cfg.camera_names),
            "image_size": self.bundle.cfg.image_size,
            "state_dim": self.bundle.cfg.state_dim,
            "action_dim": self.bundle.cfg.action_dim,
            "chunk_size": self.bundle.cfg.chunk_size,
            "action_joint_names": list(self.bundle.joint_contract.action_names),
            "state_joint_names": list(self.bundle.joint_contract.state_joint_names),
            "gripper_convention": dict(self.bundle.joint_contract.gripper_convention),
            "device": str(self.bundle.device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
        }

    def run_infer(
        self,
        obs: Dict[str, Any],
        channel: str,
        deterministic: bool = True,
        return_rl_extras: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        images = obs["images"]
        state = np.asarray(obs["state"], dtype=np.float32)
        prompt = str(obs.get("prompt", "Pick up the red cube and move it to the green target position."))
        with self.infer_lock:
            t_inf0 = time.perf_counter()
            out = self.bundle.predict_action_chunk(
                images,
                state,
                prompt=prompt,
                deterministic=deterministic,
                return_rl_extras=return_rl_extras,
            )
            infer_ms = (time.perf_counter() - t_inf0) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0
        if channel == "ws":
            self.ws_infer_ms.append(infer_ms)
        else:
            self.zmq_infer_ms.append(infer_ms)

        protocol = PROTOCOL_OPENPI_WS if channel == "ws" else PROTOCOL_GROOT_ZMQ
        resp: Dict[str, Any] = {
            "status": "ok",
            "protocol": protocol,
            "actions": out["actions"] if return_rl_extras else out,
            "action_joint_names": list(self.bundle.joint_contract.action_names),
            "action_space": self.bundle.cfg.control_mode,
            "gripper_convention": dict(self.bundle.joint_contract.gripper_convention),
            "server_timing": {"infer_ms": round(infer_ms, 3), "total_ms": round(total_ms, 3)},
            "policy_info": {
                "arch": self.bundle.cfg.arch,
                "base_weights_sha256": self.bundle.cfg.base_weights_sha256,
                "lora_adapter_sha256": self.bundle.lora_sha256,
                "rl_head_sha256": self.bundle.rl_head_sha256,
                "weights_sha256": self.bundle.weights_sha256,
                "num_parameters": self.bundle.total_parameters,
                "device": str(self.bundle.device),
            },
        }
        if return_rl_extras:
            resp["rl_extras"] = {
                "base_chunk_norm": out["base_chunk_norm"],
                "delta_norm": out["delta_norm"],
                "final_chunk_norm": out["final_chunk_norm"],
                "log_prob": out["log_prob"],
                "value": out["value"],
                "state_norm": out["state_norm"],
            }
        return resp

    def run_rl_update(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.rl_learner is None:
            return {"status": "error", "error": "RL learner is not enabled on this server instance."}
        with self.infer_lock:
            metrics = self.rl_learner.update(payload)
        return {"status": "ok", "rl_metrics": metrics}

    def save_rl_checkpoint(self, out_dir: str, extra_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self.infer_lock:
            self.bundle.cfg.enable_rl_head = self.bundle.rl_head is not None
            saved = save_smolvla_bundle(
                out_dir=out_dir,
                cfg=self.bundle.cfg,
                policy=self.bundle.policy,
                stats=self.bundle.stats,
                joint_contract=self.bundle.joint_contract,
                rl_head=self.bundle.rl_head,
                extra_meta=extra_meta,
            )
            self.bundle.lora_sha256 = saved["lora_sha256"]
            self.bundle.rl_head_sha256 = saved["rl_head_sha256"]
            self.bundle.weights_sha256 = saved["rl_head_sha256"] or saved["lora_sha256"]
        return {"status": "ok", "saved": saved}

    def summary(self) -> Dict[str, Any]:
        all_ms = self.ws_infer_ms + self.zmq_infer_ms
        return {
            "arch": self.bundle.cfg.arch,
            "base_weights_sha256": self.bundle.cfg.base_weights_sha256,
            "lora_adapter_sha256": self.bundle.lora_sha256,
            "rl_head_sha256": self.bundle.rl_head_sha256,
            "total_parameters": self.bundle.total_parameters,
            "trainable_parameters": self.bundle.trainable_parameters,
            "host_gpu_indices": os.environ.get("GPU_EXEC_HOST_INDICES", "unknown"),
            "ws_requests": len(self.ws_infer_ms),
            "zmq_requests": len(self.zmq_infer_ms),
            "total_infer_requests": len(all_ms),
            "ws_sessions": self.ws_sessions,
            "avg_server_infer_ms": round(float(np.mean(all_ms)), 3) if all_ms else 0.0,
            "p95_server_infer_ms": round(float(np.percentile(all_ms, 95)), 3) if all_ms else 0.0,
            "peak_torch_vram_mib": round(torch.cuda.max_memory_allocated() / (1024.0 ** 2), 2)
            if torch.cuda.is_available()
            else 0.0,
            "rl_rounds_completed": self.rl_learner.round_idx if self.rl_learner else 0,
            "rl_history": self.rl_learner.history if self.rl_learner else [],
            "uptime_s": round(time.time() - self.started_at, 2),
        }


def run_zmq_loop(rt: VLAPolicyServerRuntime) -> None:
    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(f"tcp://{rt.host}:{rt.zmq_port}")
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    print(f"[vla_policy_server] GR00T N1.7 ZMQ RPC listening on tcp://{rt.host}:{rt.zmq_port}", flush=True)
    try:
        while not rt.stop_event.is_set():
            events = dict(poller.poll(timeout=100))
            if sock not in events:
                continue
            raw = sock.recv()
            try:
                req = unpack_msg(raw)
                ep = req.get("endpoint", "get_action")
                if ep == "ping":
                    resp = {
                        "status": "ok",
                        "pong": True,
                        "protocol": PROTOCOL_GROOT_ZMQ,
                        "weights_sha256": rt.bundle.weights_sha256,
                        "base_weights_sha256": rt.bundle.cfg.base_weights_sha256,
                    }
                elif ep == "get_modality_config":
                    resp = rt.metadata(PROTOCOL_GROOT_ZMQ)
                elif ep == "reset":
                    resp = {"status": "ok", "reset": True, "protocol": PROTOCOL_GROOT_ZMQ}
                elif ep == "get_action":
                    obs = req.get("data", req.get("observation", {}))
                    resp = rt.run_infer(obs, channel="zmq", deterministic=True, return_rl_extras=False)
                else:
                    resp = {"status": "error", "error": f"Unknown GR00T endpoint: {ep}"}
            except Exception as exc:
                resp = {"status": "error", "error": repr(exc)}
            sock.send(pack_msg(resp))
    finally:
        sock.close()


async def serve_ws(rt: VLAPolicyServerRuntime, ready_file: str, summary_file: str) -> None:
    async def handler(ws):
        rt.ws_sessions += 1
        await ws.send(pack_msg(rt.metadata(PROTOCOL_OPENPI_WS)))
        async for raw_msg in ws:
            try:
                req = unpack_msg(raw_msg)
                req_type = req.get("type", "infer")
                if req_type == "ping":
                    resp = {"status": "ok", "pong": True, "protocol": PROTOCOL_OPENPI_WS}
                elif req_type == "reset":
                    resp = {"status": "ok", "reset": True, "protocol": PROTOCOL_OPENPI_WS}
                elif req_type == "infer":
                    resp = rt.run_infer(
                        req["observation"],
                        channel="ws",
                        deterministic=bool(req.get("deterministic", True)),
                        return_rl_extras=bool(req.get("return_rl_extras", False)),
                    )
                elif req_type == "rl_update":
                    resp = rt.run_rl_update(req["payload"])
                elif req_type == "save_checkpoint":
                    resp = rt.save_rl_checkpoint(req["out_dir"], extra_meta=req.get("extra_meta"))
                else:
                    resp = {"status": "error", "error": f"Unknown request type: {req_type}"}
            except Exception as exc:
                resp = {"status": "error", "error": repr(exc)}
            await ws.send(pack_msg(resp))

    stop_future = asyncio.get_running_loop().create_future()

    def _on_signal(_sig, _frame):
        rt.stop_event.set()
        if not stop_future.done():
            stop_future.get_loop().call_soon_threadsafe(stop_future.set_result, True)

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    async with websockets.serve(
        handler, rt.host, rt.ws_port, max_size=128 * 1024 * 1024, ping_interval=30, ping_timeout=60
    ):
        print(f"[vla_policy_server] openpi WebSocket RPC listening on ws://{rt.host}:{rt.ws_port}", flush=True)
        if ready_file:
            save_json(
                ready_file,
                {
                    "ready": True,
                    "ws_url": f"ws://policy:{rt.ws_port}",
                    "zmq_url": f"tcp://policy:{rt.zmq_port}",
                    "metadata": rt.metadata(PROTOCOL_OPENPI_WS),
                    "ts": time.time(),
                },
            )
        await stop_future

    if summary_file:
        save_json(summary_file, rt.summary())
    print(f"[vla_policy_server] Shutdown cleanly: {json.dumps(rt.summary())}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Stack A SmolVLA-450M LoRA + RLinf Online RL RPC Server")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--ws-port", type=int, default=8000)
    parser.add_argument("--zmq-port", type=int, default=5555)
    parser.add_argument("--ready-file", default="")
    parser.add_argument("--summary-file", default="")
    parser.add_argument("--enable-rl-learner", action="store_true")
    parser.add_argument("--sft-anchor-dataset", default="")
    parser.add_argument("--sft-anchor-episodes", type=int, default=36)
    parser.add_argument("--ppo-lr", type=float, default=3e-5)
    parser.add_argument("--lora-rl-lr", type=float, default=1e-4)
    parser.add_argument("--awr-lora-steps", type=int, default=20)
    parser.add_argument("--num-flow-steps", type=int, default=0, help="Optional override of ODE denoising steps")
    parser.add_argument("--merge-lora", action="store_true", help="Call PEFT merge_and_unload() for fast inference")
    parser.add_argument("--fast-bf16", action="store_true", help="Run merged model natively in bfloat16")
    parser.add_argument("--compile-denoise", action="store_true", help="Attach torch.compile to denoise_step")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if args.enable_rl_learner and args.merge_lora:
        raise ValueError("Cannot enable --merge-lora together with --enable-rl-learner (LoRA weights must remain trainable).")

    bundle = LoadedSmolVLABundle(
        args.checkpoint_dir,
        device=args.device,
        merge_lora=args.merge_lora,
        fast_bf16=args.fast_bf16,
        compile_denoise=args.compile_denoise,
        num_flow_steps_override=args.num_flow_steps,
    )
    rl_learner = None
    if args.enable_rl_learner:
        rl_learner = OnlineRLLearner(
            bundle,
            ppo_lr=args.ppo_lr,
            lora_rl_lr=args.lora_rl_lr,
            awr_lora_steps=args.awr_lora_steps,
            sft_anchor_dataset=args.sft_anchor_dataset or None,
            sft_anchor_episodes=args.sft_anchor_episodes,
        )
    print(
        f"[vla_policy_server] Loaded {bundle.cfg.arch} (total={bundle.total_parameters:,}, "
        f"trainable={bundle.trainable_parameters:,}, base_sha={bundle.cfg.base_weights_sha256[:12]}..., "
        f"lora_sha={bundle.lora_sha256[:12]}..., rl_enabled={args.enable_rl_learner}) on {bundle.device} "
        f"(host GPU {os.environ.get('GPU_EXEC_HOST_INDICES', 'unknown')})",
        flush=True,
    )

    rt = VLAPolicyServerRuntime(bundle, args.host, args.ws_port, args.zmq_port, rl_learner=rl_learner)
    zmq_thread = threading.Thread(target=run_zmq_loop, args=(rt,), daemon=True)
    zmq_thread.start()
    try:
        asyncio.run(serve_ws(rt, args.ready_file, args.summary_file))
    finally:
        rt.stop_event.set()
        zmq_thread.join(timeout=3.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

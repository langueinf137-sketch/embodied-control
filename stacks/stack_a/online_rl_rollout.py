#!/usr/bin/env python3
"""Stage B: Dual-GPU Online Simulation RL Rollout Worker (`emb-sim-ms3:cu124` on GPU 2 <-> `emb-net` <-> GPU 1).

Custom decoupled online RL loop (`rl_impl="custom_ppo_awr_reference_rlinf"`; design inspired by RLinf Stage-2,
RLinf runtime code is NOT executed):
- Runs ONLY on disjoint RL training seeds (`2000..2999`, NEVER touching SFT seeds `1000..1137` or held-out
  eval seeds `7000..7099`) inside OOD-lit ManiSkill 3 `PickCube-v1`.
- No expert oracle is queried during online rollouts (strictly uses ManiSkill 3 native dense reward + terminal
  success bonus); on GPU 1, LoRA AWR mixes 55% self-discovered online successes with 45% Stage-A SFT anchor
  regularization (confound explicitly controlled via matched-step Stage A+ Pure-SFT Anchor Control).
- Observation inputs (honest disclosure): `2xRGB(128x128) + qpos(9) + tcp_pose(7) + goal_pos(3)`.
- Best checkpoint selected strictly lexicographically by `(rollout_sr, rollout_mean_return)` on training seeds.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import websockets

from contract import assert_commercial_safe_task, map_vector_by_joint_names, save_json
from g10_expert_replay import _to_np, extract_joint_contract
from ood_env import OODPickCubeEnv
from rpc_protocol import PROTOCOL_OPENPI_WS, pack_msg, unpack_msg


def compute_gae_and_returns(
    rewards: List[float], values: List[float], gamma: float = 0.96, gae_lambda: float = 0.95
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute GAE advantages and discounted returns for a single chunk-level trajectory."""
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    ret = np.zeros(n, dtype=np.float32)
    last_gae = 0.0
    last_ret = 0.0
    for t in reversed(range(n)):
        next_v = values[t + 1] if (t + 1) < n else 0.0
        delta = rewards[t] + gamma * next_v - values[t]
        last_gae = delta + gamma * gae_lambda * last_gae
        adv[t] = last_gae
        last_ret = rewards[t] + gamma * last_ret
        ret[t] = last_ret
    return adv, ret


async def run_online_rl(args: argparse.Namespace) -> Dict[str, Any]:
    license_info = assert_commercial_safe_task(args.task_id, [args.out_ckpt_dir, args.out_log_json])
    # Hard guardrail: assert RL training seed pool is 100% disjoint from held-out eval seeds [7000..7099]
    if not (args.rl_seed_end < 7000 or args.rl_seed_start > 7099):
        raise ValueError("SEED LEAKAGE GUARD: RL training seeds must be strictly disjoint from eval seeds 7000..7099!")

    envs = [
        OODPickCubeEnv(
            task_id=args.task_id,
            robot_uid=args.robot_uid,
            control_mode=args.control_mode,
            ood_visual=True,
            image_size=128,
            reward_mode="normalized_dense",
        )
        for _ in range(args.num_envs)
    ]
    sim_contract = extract_joint_contract(envs[0].env, args.control_mode)
    prompt = license_info["default_prompt"]
    rng = np.random.default_rng(args.seed)

    round_logs: List[Dict[str, Any]] = []
    best_key = (-1.0, -1e9)  # Lexicographic (rollout_sr, mean_ret): a 0% SR round can NEVER beat a positive-SR round!
    best_round = 0
    saved_best_info: Dict[str, Any] = {}
    t_all = time.time()

    try:
        async with websockets.connect(
            args.ws_url,
            max_size=128 * 1024 * 1024,
            ping_interval=30,
            ping_timeout=120,
        ) as ws:
            handshake = unpack_msg(await ws.recv())
            if handshake.get("protocol") != PROTOCOL_OPENPI_WS:
                raise RuntimeError(f"Unexpected handshake: {handshake}")
            print(
                f"[online_rl] Connected to GPU 1 learner ({args.ws_url}) | "
                f"rounds={args.rounds} waves_per_round={args.waves_per_round} "
                f"envs={args.num_envs} ({args.waves_per_round * args.num_envs} eps/round) | "
                f"RL seeds=[{args.rl_seed_start}, {args.rl_seed_end}]",
                flush=True,
            )

            async def _collect_rollout_trajs() -> List[Dict[str, Any]]:
                assert args.num_envs % args.group_size == 0
                seeds_per_wave = args.num_envs // args.group_size
                trajs: List[Dict[str, Any]] = []
                for _wave in range(args.waves_per_round):
                    unique_seeds = rng.integers(args.rl_seed_start, args.rl_seed_end + 1, size=seeds_per_wave)
                    wave_seeds = [int(s) for s in unique_seeds for _ in range(args.group_size)]

                    states, imgs_list = [], []
                    for i, env in enumerate(envs):
                        st, im, _inf = env.reset(seed=wave_seeds[i])
                        states.append(st)
                        imgs_list.append(im)

                    active = [True] * args.num_envs
                    traj_rec = [
                        {
                            "seed": wave_seeds[i],
                            "states_norm": [],
                            "base_chunks": [],
                            "deltas": [],
                            "exec_chunks_norm": [],
                            "log_probs": [],
                            "values": [],
                            "rewards": [],
                            "images_base": [],
                            "images_hand": [],
                            "step_states": [],
                            "step_actions": [],
                            "step_base_imgs": [],
                            "step_hand_imgs": [],
                            "success": False,
                            "ever_grasped": False,
                            "total_return": 0.0,
                        }
                        for i in range(args.num_envs)
                    ]

                    max_chunks = args.max_steps // args.replan_every
                    for _ck in range(max_chunks):
                        act_indices = [i for i in range(args.num_envs) if active[i]]
                        if not act_indices:
                            break

                        batch_states = np.stack([states[i] for i in act_indices], axis=0)
                        batch_imgs = {
                            cam: np.stack([imgs_list[i][cam] for i in act_indices], axis=0)
                            for cam in ("base_camera", "hand_camera")
                        }
                        req = {
                            "type": "infer",
                            "protocol": PROTOCOL_OPENPI_WS,
                            "deterministic": False,
                            "return_rl_extras": True,
                            "observation": {
                                "images": batch_imgs,
                                "state": batch_states,
                                "joint_names": sim_contract.state_joint_names,
                                "prompt": prompt,
                            },
                        }
                        await ws.send(pack_msg(req))
                        resp = unpack_msg(await ws.recv())
                        if resp.get("status") != "ok":
                            raise RuntimeError(f"Online RL batched infer failed: {resp}")

                        raw_chunks = np.asarray(resp["actions"], dtype=np.float32)
                        if raw_chunks.ndim == 2:
                            raw_chunks = raw_chunks[None, :, :]
                        rl_ex = resp["rl_extras"]
                        base_ch = np.asarray(rl_ex["base_chunk_norm"], dtype=np.float32)
                        delta_knots = np.asarray(rl_ex["delta_norm"], dtype=np.float32)
                        final_ch = np.asarray(rl_ex["final_chunk_norm"], dtype=np.float32)
                        logp_arr = np.atleast_1d(np.asarray(rl_ex["log_prob"], dtype=np.float32))
                        val_arr = np.atleast_1d(np.asarray(rl_ex["value"], dtype=np.float32))
                        st_norm_arr = np.asarray(rl_ex["state_norm"], dtype=np.float32)
                        if base_ch.ndim == 2:
                            base_ch = base_ch[None, :, :]
                            final_ch = final_ch[None, :, :]
                            delta_knots = delta_knots[None, :]
                            st_norm_arr = st_norm_arr[None, :]

                        for b_i, env_i in enumerate(act_indices):
                            mapped = map_vector_by_joint_names(
                                raw_chunks[b_i],
                                source_names=resp["action_joint_names"],
                                target_name_to_idx=sim_contract.action_name_to_idx,
                                limits_low=sim_contract.action_limits_low,
                                limits_high=sim_contract.action_limits_high,
                                clip_to_limits=True,
                            )
                            tr = traj_rec[env_i]
                            tr["states_norm"].append(st_norm_arr[b_i])
                            tr["base_chunks"].append(base_ch[b_i])
                            tr["deltas"].append(delta_knots[b_i])
                            tr["exec_chunks_norm"].append(final_ch[b_i])
                            tr["log_probs"].append(float(logp_arr[b_i]))
                            tr["values"].append(float(val_arr[b_i]))
                            tr["images_base"].append(imgs_list[env_i]["base_camera"].copy())
                            tr["images_hand"].append(imgs_list[env_i]["hand_camera"].copy())

                            chunk_rew = 0.0
                            for sub in range(args.replan_every):
                                tr["step_states"].append(states[env_i].copy())
                                tr["step_actions"].append(mapped[sub].copy())
                                tr["step_base_imgs"].append(imgs_list[env_i]["base_camera"].copy())
                                tr["step_hand_imgs"].append(imgs_list[env_i]["hand_camera"].copy())
                                st_n, im_n, r_val, is_succ, inf_n = envs[env_i].step(mapped[sub])
                                states[env_i] = st_n
                                imgs_list[env_i] = im_n
                                chunk_rew += r_val
                                if bool(_to_np(inf_n.get("is_grasped", False))):
                                    tr["ever_grasped"] = True
                                if is_succ:
                                    chunk_rew += 4.0  # terminal task completion bonus
                                    tr["success"] = True
                                    active[env_i] = False
                                    break
                            tr["rewards"].append(chunk_rew)
                            tr["total_return"] += chunk_rew

                    trajs.extend(traj_rec)
                return trajs

            async def _maybe_save_current_weights(
                ckpt_round: int, sr_val: float, ret_val: float, lora_steps_so_far: int, eps_so_far: int
            ) -> None:
                nonlocal best_key, best_round, saved_best_info
                cand_key = (sr_val, ret_val)
                if cand_key >= best_key or not saved_best_info:
                    if cand_key >= best_key:
                        best_key = cand_key
                    best_round = ckpt_round
                    await ws.send(
                        pack_msg(
                            {
                                "type": "save_checkpoint",
                                "out_dir": args.out_ckpt_dir,
                                "extra_meta": {
                                    "stage": "stage_b_online_rl_post_trained",
                                    "rl_impl": "custom_ppo_awr_reference_rlinf",
                                    "rlinf_executed": False,
                                    "rlinf_reference_only_sha": "0e679a3d574d45d3a4b9d0eef0c1a382f3e5e0f7",
                                    "observation_inputs": "2xRGB(128x128: base_camera, hand_camera) + qpos(9) + tcp_pose(7) + goal_pos(3) [19D state includes 3D world goal_pos]",
                                    "uses_sft_anchor_regularization": True,
                                    "best_round": best_round,
                                    "best_round_train_sr": round(sr_val, 4),
                                    "best_round_train_return": round(ret_val, 4),
                                    "total_online_episodes_at_save": eps_so_far,
                                    "total_lora_steps_at_save": lora_steps_so_far,
                                    "rl_train_seed_range": [args.rl_seed_start, args.rl_seed_end],
                                },
                            }
                        )
                    )
                    save_resp = unpack_msg(await ws.recv())
                    if save_resp.get("status") != "ok":
                        raise RuntimeError(f"save_checkpoint failed: {save_resp}")
                    saved_best_info = save_resp["saved"]
                    print(
                        f"[online_rl] Saved causal best checkpoint W_{best_round}: "
                        f"measured train_sr={sr_val:.1%}, mean_ret={ret_val:.2f}, lora_steps={lora_steps_so_far}",
                        flush=True,
                    )

            for r_idx in range(1, args.rounds + 1):
                t_r = time.time()
                all_trajs = await _collect_rollout_trajs()

                # Compute GRPO group-relative episode advantages + GAE chunk advantages
                by_seed: Dict[int, List[Dict[str, Any]]] = {}
                for tr in all_trajs:
                    by_seed.setdefault(tr["seed"], []).append(tr)

                flat_states, flat_base, flat_deltas, flat_logp, flat_adv, flat_ret = [], [], [], [], [], []
                elite_states, elite_actions, elite_advs, elite_base_imgs, elite_hand_imgs = [], [], [], [], []

                all_rets = [tr["total_return"] for tr in all_trajs]

                # Load q01/q99 normalizer from dataset stats so stitched executed trajectories are exact
                from contract import QuantileNormalizer
                stats_doc = json.loads(Path("/scratch/embodied/datasets/stack_a_pickcube_v1/meta/stats.json").read_text(encoding="utf-8"))
                q_norm = QuantileNormalizer(stats_doc)
                chunk_h = int(handshake.get("chunk_size", 16))

                for seed_k, grp in by_seed.items():
                    grp_rets = np.asarray([g["total_return"] for g in grp], dtype=np.float32)
                    mu = float(np.mean(grp_rets))
                    sd = float(np.std(grp_rets)) + 0.15
                    for tr in grp:
                        gae_adv, disc_ret = compute_gae_and_returns(tr["rewards"], tr["values"])
                        grpo_ep_adv = (tr["total_return"] - mu) / sd
                        if tr["success"]:
                            grpo_ep_adv += 0.8
                        comb_adv = 0.5 * gae_adv + 0.5 * grpo_ep_adv

                        for t_k in range(len(tr["rewards"])):
                            flat_states.append(tr["states_norm"][t_k])
                            flat_base.append(tr["base_chunks"][t_k])
                            flat_deltas.append(tr["deltas"][t_k])
                            flat_logp.append(tr["log_probs"][t_k])
                            flat_adv.append(float(comb_adv[t_k]))
                            flat_ret.append(float(disc_ret[t_k]))

                        # STRICT SUCCESS-ONLY ELITE FILTER (NEVER imitate failed trajectories!)
                        if tr["success"] and len(tr["step_actions"]) > 0:
                            ep_st = q_norm.normalize("observation.state", np.stack(tr["step_states"], axis=0), clip=2.5)
                            ep_ac = q_norm.normalize("action", np.stack(tr["step_actions"], axis=0), clip=1.5)
                            n_st = ep_st.shape[0]
                            w_adv = max(0.5, float(grpo_ep_adv) + 1.0)
                            for s_t in range(0, n_st, 2):
                                ch = ep_ac[s_t : min(s_t + chunk_h, n_st)]
                                if ch.shape[0] < chunk_h:
                                    ch = np.concatenate([ch, np.repeat(ch[-1:], chunk_h - ch.shape[0], axis=0)], axis=0)
                                elite_states.append(ep_st[s_t])
                                elite_actions.append(ch)
                                elite_advs.append(w_adv)
                                elite_base_imgs.append(tr["step_base_imgs"][s_t])
                                elite_hand_imgs.append(tr["step_hand_imgs"][s_t])

                n_eps = len(all_trajs)
                n_succ = sum(1 for tr in all_trajs if tr["success"])
                n_grasp = sum(1 for tr in all_trajs if tr["ever_grasped"])
                rollout_sr = n_succ / max(1, n_eps)
                mean_ret = float(np.mean(all_rets))

                # Causal best-checkpoint check: this rollout measured W_{r_idx - 1}!
                # Save W_{r_idx - 1} BEFORE running rl_update so the saved weights strictly match the measured SR.
                if r_idx >= 2:
                    lora_steps_prev = sum(int(x.get("lora_steps_this_round", 0)) for x in round_logs)
                    await _maybe_save_current_weights(
                        ckpt_round=r_idx - 1,
                        sr_val=rollout_sr,
                        ret_val=mean_ret,
                        lora_steps_so_far=lora_steps_prev,
                        eps_so_far=(r_idx - 1) * n_eps,
                    )

                # Send RL update batch over emb-net to GPU 1 learner -> produces W_{r_idx}
                update_payload: Dict[str, Any] = {
                    "prompt": prompt,
                    "states_norm": np.stack(flat_states, axis=0),
                    "base_chunks_norm": np.stack(flat_base, axis=0),
                    "deltas_norm": np.stack(flat_deltas, axis=0),
                    "old_log_probs": np.asarray(flat_logp, dtype=np.float32),
                    "advantages": np.asarray(flat_adv, dtype=np.float32),
                    "returns": np.asarray(flat_ret, dtype=np.float32),
                }
                if elite_states:
                    if len(elite_states) > 200:
                        sel = rng.choice(len(elite_states), size=200, replace=False)
                        elite_states = [elite_states[i] for i in sel]
                        elite_actions = [elite_actions[i] for i in sel]
                        elite_advs = [elite_advs[i] for i in sel]
                        elite_base_imgs = [elite_base_imgs[i] for i in sel]
                        elite_hand_imgs = [elite_hand_imgs[i] for i in sel]
                    update_payload["elite_states_norm"] = np.stack(elite_states, axis=0)
                    update_payload["elite_actions_norm"] = np.stack(elite_actions, axis=0)
                    update_payload["elite_advantages"] = np.asarray(elite_advs, dtype=np.float32)
                    update_payload["elite_images"] = {
                        "base_camera": np.stack(elite_base_imgs, axis=0),
                        "hand_camera": np.stack(elite_hand_imgs, axis=0),
                    }

                await ws.send(pack_msg({"type": "rl_update", "payload": update_payload}))
                upd_resp = unpack_msg(await ws.recv())
                if upd_resp.get("status") != "ok":
                    raise RuntimeError(f"GPU 1 rl_update failed at round {r_idx}: {upd_resp}")

                rl_m = upd_resp["rl_metrics"]
                round_entry = {
                    "round": r_idx,
                    "evaluated_weights_round": r_idx - 1,
                    "rollout_episodes": n_eps,
                    "rollout_successes": n_succ,
                    "rollout_sr": round(rollout_sr, 4),
                    "rollout_grasp_rate": round(n_grasp / max(1, n_eps), 4),
                    "rollout_mean_return": round(mean_ret, 4),
                    "round_elapsed_s": round(time.time() - t_r, 2),
                    **rl_m,
                }
                round_logs.append(round_entry)

                print(
                    f"[online_rl] round {r_idx:02d}/{args.rounds} (W_{r_idx-1}) | train_sr={n_succ:02d}/{n_eps} ({rollout_sr:.1%}) | "
                    f"grasp={n_grasp:02d}/{n_eps} | ret={mean_ret:.2f} | ppo_ep={rl_m['ppo_epochs_completed']} "
                    f"kl={rl_m['ppo_approx_kl']:.4f} delta={rl_m['rl_head_mean_abs_delta']:.4f} | "
                    f"lora_awr={rl_m['lora_awr_loss']:.4f} | elite={rl_m['n_elite_chunks']} | {round_entry['round_elapsed_s']:.1f}s",
                    flush=True,
                )

            # Final causal check wave for W_{args.rounds} (no further weight update)
            t_fin = time.time()
            fin_trajs = await _collect_rollout_trajs()
            fin_eps = len(fin_trajs)
            fin_succ = sum(1 for tr in fin_trajs if tr["success"])
            fin_grasp = sum(1 for tr in fin_trajs if tr["ever_grasped"])
            fin_sr = fin_succ / max(1, fin_eps)
            fin_ret = float(np.mean([tr["total_return"] for tr in fin_trajs]))
            lora_steps_all = sum(int(x.get("lora_steps_this_round", 0)) for x in round_logs)
            await _maybe_save_current_weights(
                ckpt_round=args.rounds,
                sr_val=fin_sr,
                ret_val=fin_ret,
                lora_steps_so_far=lora_steps_all,
                eps_so_far=args.rounds * fin_eps,
            )
            round_logs.append(
                {
                    "round": args.rounds + 1,
                    "evaluated_weights_round": args.rounds,
                    "is_final_check_wave": True,
                    "rollout_episodes": fin_eps,
                    "rollout_successes": fin_succ,
                    "rollout_sr": round(fin_sr, 4),
                    "rollout_grasp_rate": round(fin_grasp / max(1, fin_eps), 4),
                    "rollout_mean_return": round(fin_ret, 4),
                    "round_elapsed_s": round(time.time() - t_fin, 2),
                    "ppo_approx_kl": 0.0,
                    "ppo_kl_early_stopped": False,
                    "ppo_epochs_completed": 0,
                    "lora_steps_this_round": 0,
                    "lora_awr_loss": 0.0,
                    "rl_head_mean_abs_delta": round_logs[-1]["rl_head_mean_abs_delta"] if round_logs else 0.0,
                }
            )
            print(
                f"[online_rl] final check (W_{args.rounds}) | train_sr={fin_succ:02d}/{fin_eps} ({fin_sr:.1%}) | "
                f"grasp={fin_grasp:02d}/{fin_eps} | ret={fin_ret:.2f} | best=W_{best_round} ({best_key[0]:.1%})",
                flush=True,
            )
    finally:
        for env in envs:
            env.close()

    total_lora_steps = sum(int(r.get("lora_steps_this_round", 0)) for r in round_logs)
    early_stop_rounds = sum(1 for r in round_logs if r.get("ppo_kl_early_stopped"))
    total_eps_actual = sum(int(r.get("rollout_episodes", 0)) for r in round_logs)
    best_lora_steps = sum(
        int(r.get("lora_steps_this_round", 0))
        for r in round_logs
        if not r.get("is_final_check_wave") and int(r.get("round", 0)) <= best_round
    )
    summary = {
        "status": "PASS",
        "task_id": args.task_id,
        "rl_impl": "custom_ppo_awr_reference_rlinf",
        "rlinf_executed": False,
        "rlinf_reference_only_sha": "0e679a3d574d45d3a4b9d0eef0c1a382f3e5e0f7",
        "observation_inputs": "2xRGB(128x128: base_camera, hand_camera) + qpos(9) + tcp_pose(7) + goal_pos(3) [19D state includes 3D world goal_pos]",
        "uses_sft_anchor_regularization": True,
        "rl_train_seed_range": [args.rl_seed_start, args.rl_seed_end],
        "rounds": args.rounds,
        "episodes_per_round": args.waves_per_round * args.num_envs,
        "total_online_episodes": total_eps_actual,
        "total_lora_steps_executed": total_lora_steps,
        "best_lora_steps_at_save": best_lora_steps,
        "ppo_kl_early_stopped_rounds": early_stop_rounds,
        "initial_train_sr": round_logs[0]["rollout_sr"] if round_logs else 0.0,
        "final_train_sr": round_logs[-1]["rollout_sr"] if round_logs else 0.0,
        "best_train_sr": max((r["rollout_sr"] for r in round_logs), default=0.0),
        "initial_train_return": round_logs[0]["rollout_mean_return"] if round_logs else 0.0,
        "final_train_return": round_logs[-1]["rollout_mean_return"] if round_logs else 0.0,
        "best_round": best_round,
        "best_round_train_sr": round(best_key[0], 4),
        "best_round_train_return": round(best_key[1], 4),
        "elapsed_s": round(time.time() - t_all, 2),
        "saved_checkpoint": saved_best_info,
        "history": round_logs,
    }
    save_json(args.out_log_json, summary)
    print(
        f"[online_rl] DONE in {summary['elapsed_s']:.1f}s | total_eps={summary['total_online_episodes']} | "
        f"train_sr: {summary['initial_train_sr']:.1%} -> {summary['final_train_sr']:.1%} (best={summary['best_train_sr']:.1%}) | "
        f"saved={json.dumps(saved_best_info)}",
        flush=True,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage B Dual-GPU Online Simulation RL Rollout Worker")
    parser.add_argument("--ws-url", default="ws://policy:8000")
    parser.add_argument("--task-id", default="PickCube-v1")
    parser.add_argument("--robot-uid", default="panda_wristcam")
    parser.add_argument("--control-mode", default="pd_joint_pos")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--waves-per-round", type=int, default=3)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=96)
    parser.add_argument("--replan-every", type=int, default=8)
    parser.add_argument("--rl-seed-start", type=int, default=2000)
    parser.add_argument("--rl-seed-end", type=int, default=2999)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out-ckpt-dir", default="/scratch/embodied/runs/stack_a/phase2_rl_ckpt")
    parser.add_argument("--out-log-json", default="/scratch/embodied/runs/stack_a/phase2_online_rl_log.json")
    args = parser.parse_args()

    res = asyncio.run(run_online_rl(args))
    return 0 if res["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

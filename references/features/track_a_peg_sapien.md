# Feature Verification Slice: `track_a_peg_sapien`（SAPIEN 零本体视觉精密插孔与力护栏）

## 1. 模块行为
在 ManiSkill3 / SAPIEN Vulkan `PegInsertionSide-v1` 6-DoF 接触密集场景中，仅凭双目 RGB（`base_rgb` + `wrist_rgb`，严格 `USES_PROPRIO=False`、`USES_PRIVILEGED_BORE_POSE=False`）与带噪 6D 腕部力/力矩传感器，完成抓持、抗下垂 Z-sag 积分视觉伺服对准、双环贴壁螺旋与触觉倒角驻留搜孔、孔道 6-DoF 抗饱和导纳（RCC）及非饥饿尾力护栏压入。

## 2. 外部 / Harness 触发入口
- 云端评测入口：`scripts/phase20_wave2a_peg_blind_eval.py`、`scripts/phase21a_d3b_diff_force_eval.py`、`scripts/phase23a_mc100_a3_runner.py`；
- 核心控制器与护栏：`stacks/jepa_lewm/phase19a_live_peg_ibvs.py`、`stacks/jepa_lewm/phase21a_diff_force_critic.py`、`stacks/jepa_lewm/phase23a_tracka_pr_a3.py`。

## 3. 验证驱动方式
- Wave 0 离线单测：校验 `USES_PROPRIO == False`、`USES_PRIVILEGED_BORE_POSE == False`、`train_p21a (20000..20071)` 与 `val_a (7800..7899)` 隔离及非饥饿尾力护栏（`tests/test_phase23a_tracka_pr_a3.py`）；
- Colab GPU 闭环实测：在 `val_a (7800..7899, N=100)` 逐种子重置物理随机化（`_apply_peg_physics_dr`）与力传感器噪声，采集 `sr_wilson95`、`p95/max_peak_force_n`、`fin_z_mm` 及护栏介入计数，并生成 SHA-256 校验清单。

## 4. What Usually Lies（假绿黑名单）
- **合成刚度张量假绿**：用 `rng.uniform` 或线性弹簧公式伪造接触力转移训练 Critic（必须 `synthetic_transitions == 0`，仅限真实引擎步进或已校验云端接触库）；
- **空挂钩（No-op Hook）假绿**：包装了视觉重扫或力护栏，但实测 `total_hover_frames_fused == 0` 或 `critic_calls_evaluated == 0`；
- **空气假锁存与过度回退假绿**：销轴滑落箱底空气中使 `adv_ax` 虚增触发假 `DROP_IN_INSERT`，或护栏在 `<15 N` 正常滑擦力区间限幅/回退导致峰值力虽低但成功率暴跌；
- **特权孔位/未重置种子假绿**：将 `snap.hole_pos` 真值喂给控制器（仅允许用于事后诊断统计），或跨回合未调用 `env.reset(seed=s)`。

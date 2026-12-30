# Feature Verification Slice: `track_b_g1_mujoco`（Unitree G1 29-DoF 零外力起身与生命周期）

## 1. 模块行为
在 MuJoCo 3.11 CPU `float64`（基准真值）与 MJWarp GPU `float32` 下，控制 29-DoF Unitree G1 从任意仰卧/俯卧随机倒地姿态自主翻身脱困、起身并通过连续软切换 CBF + TD-JEPA Soft-MoE 平滑退权交接至 `S0` 站立稳态保持满 `6.5s`，且在走廊生命周期测试中完成 `0.35 m/s` 前向行走与 `Tier-3 QDD STO` 安全停机。

## 2. 外部 / Harness 触发入口
- 云端评测入口：`scripts/phase20_wave3b_g1_standup_s0_handoff.py`、`scripts/phase21b_d2b_tdjepa_softmoe_eval.py`、`scripts/phase23b_mc100_v3_runner.py`；
- 核心算法模块：`stacks/stack_b/phase21b_soft_handoff_cbf.py`、`stacks/stack_b/phase21b_tdjepa_softmoe.py`、`stacks/stack_b/phase23b_prone_recovery_v3.py`。

## 3. 验证驱动方式
- Wave 0 离线单测：`PYTHONPATH=. pytest stacks/stack_b/test_phase19b.py stacks/stack_b/test_phase21b_soft_handoff_cbf.py stacks/stack_b/test_phase23b_prone_recovery_v3.py`，校验关节契约、零外力断言与 CBF 权重单调性；
- Colab 闭环实测：在 `val_b (7900..7999, N=100)` CPU `float64` 全程强制 `data.xfrc_applied[:, :] = 0.0` 评测 `6.5s` 终态站稳率，并在 `7900..7907` 跑完 `8/8` 行走转 `Tier-3 QDD STO` 生命周期。

## 4. What Usually Lies（假绿黑名单）
- **隐式外力辅助假绿**：残留躯干虚拟扶正力矩或 `xfrc_applied != 0`（必须每步归零并记录 `xfrc_zero == true`）；
- **瞬时站起冒充稳态假绿**：起身瞬间高度达标即提前判赢截断，掩盖 `S0` 交接后第 `4–6.5s` 俯卧二次倾覆；
- **改物理阻尼/摩擦糊弄假绿**：擅自调大地面摩擦系数、关节阻尼或放宽最小平面行走位移门禁（`< 0.12 m`）骗取通过；
- **仅跑 GPU float32 假绿**：未过 MuJoCo CPU `float64` 确定性门禁便直接宣称 Track B 收敛。

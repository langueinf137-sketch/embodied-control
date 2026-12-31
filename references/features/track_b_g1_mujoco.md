# Feature Verification Slice: `track_b_g1_mujoco`（Unitree G1 29-DoF 零外力起身与生命周期）

## 1. 模块行为
在 MuJoCo 3.11 CPU `float64`（基准真值）与 MJWarp GPU `float32` 下，控制 29-DoF Unitree G1 从任意仰卧/俯卧随机倒地姿态自主翻身脱困（严格卡死门控 `0.28 rad/s, 14 ticks` + Pulse-1 44-tick 非对称仰卧滚翻 + 仰卧锁闭免二次脉冲打断）、起身并通过连续软切换 CBF（锁存前 `32°/2 ticks` 双拍确认退权，`0.52m/3 ticks` 稳态锁存）+ TD-JEPA Soft-MoE 平滑交接至 `S0` 站立稳态保持满 `6.5s`，且在保留走廊全部原生圆柱障碍（`contype=1, conaffinity=1`）的前提下完成 `0.35 m/s` 前向绕障行走、稳态 `0.28 m/s` 纠偏微步质心居中、全进度下蹲 CoM 守护与 `Tier-3 QDD STO` 安全停机。

## 2. 外部 / Harness 触发入口
- 云端评测入口：`scripts/phase20_wave3b_g1_standup_s0_handoff.py`、`scripts/phase21b_d2b_tdjepa_softmoe_eval.py`、`scripts/phase23b_mc100_b6_runner.py`；
- 核心算法模块：`stacks/stack_b/phase21b_soft_handoff_cbf.py`、`stacks/stack_b/phase21b_tdjepa_softmoe.py`、`stacks/stack_b/phase23b_squat_sto_guard.py`。

## 3. 验证驱动方式
- Wave 0 离线单测：`PYTHONPATH=. pytest stacks/stack_b/test_phase19b.py stacks/stack_b/test_phase21b_soft_handoff_cbf.py stacks/stack_b/test_phase23b_squat_sto_guard.py`，校验关节契约、零外力断言、非特权走廊绕障、全进度下蹲 CoM 多边形守护、44-tick 仰卧翻身脉冲锁闭与双拍确认交接；
- Colab 闭环实测：在 `val_b (7900..7999, N=100)` CPU `float64` 全程强制 `data.xfrc_applied[:, :] = 0.0` 评测 `6.5s` 终态站稳率，并在原生圆柱障碍完好条件下于 `7900..7907` 跑完 `8/8` 行走转 `Tier-3 QDD STO` 生命周期。

## 4. What Usually Lies（假绿黑名单）
- **隐式外力辅助或挪移障碍假绿**：残留 `xfrc_applied != 0`，或关闭/移走走廊原生圆柱障碍（必须核验 `pillars_intact == true` 且 `xfrc_zero == true`）；
- **世界系/体坐标系速度混用与瞬时截断假绿**：向 `safety_fsm` 传入世界系线速度导致翻身后 `cos(yaw) < 0` 正反馈倾覆，或未满 `6.5s` 提前判赢截断；
- **改物理阻尼/摩擦糊弄假绿**：擅自调大地面摩擦系数、关节阻尼或放宽最小平面行走位移门禁（`< 0.12 m`）骗取通过；
- **仅跑 GPU float32 假绿**：未过 MuJoCo CPU `float64` 确定性门禁便直接宣称 Track B 收敛。

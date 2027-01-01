# Feature Verification Slice: `track_b_g1_mujoco`（Unitree G1 29-DoF 零外力起身与生命周期）

## 1. 模块行为
在 MuJoCo 3.11 CPU `float64`（基准真值）与 MJWarp GPU `float32` 下，控制 29-DoF Unitree G1 从任意仰卧/俯卧随机倒地姿态自主翻身脱困（`48-tick` 顺重力滚翻 + 二拍强化与三拍反向破卡死滚翻直达真仰卧 `gx <= -0.56, |gx| > |gy|`）、起身并通过低蹲直立锁存连续软切换 CBF（`0.38m/2 ticks` 稳态与 `44°/7 ticks` 抗早退守护）交接至 `S0` 零速双支撑契约（`tot_cmd <= 0.1 -> phase=[0,0]`）与稳态低速门控（`upright_established & qd_rms <= 0.35 & tilt <= 14°`）零俯仰伸膝抬升保持满 `6.5s`，且在走廊原生圆柱障碍完好（`contype=1, conaffinity=1`）下完成 `0.35 m/s` 绕障行走、STO 前踝腰前倾质心纠偏、踝限位补偿下蹲与 `8/8 Tier-3 QDD STO` 安全停机。

## 2. 外部 / Harness 触发入口
- 云端评测入口：`scripts/phase20_wave3b_g1_standup_s0_handoff.py`、`scripts/phase21b_d2b_tdjepa_softmoe_eval.py`、`scripts/phase23b_mc100_b11_runner.py`；
- 核心算法模块：`stacks/stack_b/phase21b_soft_handoff_cbf.py`、`stacks/stack_b/phase21b_tdjepa_softmoe.py`、`stacks/stack_b/phase23b_squat_sto_guard.py`。

## 3. 验证驱动方式
- Wave 0 离线单测：`PYTHONPATH=. pytest stacks/stack_b/test_phase19b.py stacks/stack_b/test_phase21b_soft_handoff_cbf.py stacks/stack_b/test_phase23b_squat_sto_guard.py`，校验关节契约、零外力断言、三拍反向强化滚翻、`14°` 稳态低速门控伸膝微调、后倾质心伸膝前移守护与 `Tier-3` 透传；
- Colab 闭环实测：在 `val_b (7900..7999, N=100)` CPU `float64` 全程强制 `data.xfrc_applied[:, :] = 0.0` 评测 `6.5s` 终态站稳率，并在原生圆柱障碍完好条件下于 `7900..7907` 跑完 `8/8` 行走转 `Tier-3 QDD STO` 生命周期。

## 4. What Usually Lies（假绿黑名单）
- **隐式外力辅助或挪移障碍假绿**：残留 `xfrc_applied != 0`，或关闭/移走走廊原生圆柱障碍（必须核验 `pillars_intact == true` 且 `xfrc_zero == true`）；
- **零速步态时钟踏步与侧卧误判仰卧假绿**：`cmd_vel == 0` 时仍喂周期步态相位诱发单腿踏步失稳，或仅按 `gx <= -0.28` 将 `|gy| > |gx|` 侧卧误判为仰卧提前切断滚翻；
- **改物理阻尼/摩擦糊弄假绿**：擅自调大地面摩擦系数、关节阻尼或放宽最小平面行走位移门禁（`< 0.12 m`）骗取通过；
- **仅跑 GPU float32 假绿**：未过 MuJoCo CPU `float64` 确定性门禁便直接宣称 Track B 收敛。

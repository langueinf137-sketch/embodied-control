# Feature Verification Slice: `track_b_g1_mujoco`（Unitree G1 29-DoF 零外力起身与生命周期）

## 1. 模块行为
在 MuJoCo 3.11 CPU `float64`（基准真值）与 MJWarp GPU `float32` 下，控制 29-DoF Unitree G1 从任意仰卧/俯卧随机倒地姿态自主翻身脱困（`48-tick` 滚翻 + `Pulse-3` 反侧强制解卡 + 不相交 `train_p21b` 零外力 `MJWarp` Prone 专家 KL 信任域 PPO 微调，仰卧专家参数 100% 冻结）、起身并通过连续软切换 CBF 交接至 `S0` 零速双支撑契约与 `fk_both < 0.746 m` / 6 腿关节 `leg_qd_rms <= 1.05` 直立深蹲伸膝微调保持满 `6.5s`，且在走廊原生圆柱障碍完好（`contype=1, conaffinity=1`）下完成 `0.35 m/s` 绕障行走、STO 前双支撑质心前移居中（`com_rel_x < 0.008 m`）及 `Tier-2/Tier-3 QDD STO` 安全停机。

## 2. 外部 / Harness 触发入口
- 云端评测入口：`scripts/phase20_wave3b_g1_standup_s0_handoff.py`、`scripts/phase21b_d2b_tdjepa_softmoe_eval.py`、`scripts/phase23b_mc100_b13_runner.py`；
- 核心算法模块：`stacks/stack_b/phase21b_soft_handoff_cbf.py`、`stacks/stack_b/phase21b_tdjepa_softmoe.py`、`stacks/stack_b/phase23b_squat_sto_guard.py`。

## 3. 验证驱动方式
- Wave 0 离线单测：`PYTHONPATH=. pytest stacks/stack_b/test_phase19b.py stacks/stack_b/test_phase21b_soft_handoff_cbf.py stacks/stack_b/test_phase23b_squat_sto_guard.py`，校验 `train_p21b` 种子金库隔离、非特权 `fk_both` 直立深蹲伸膝微调、STO 前质心前移居中、`ex < -0.045` 屈髋防后仰与 `Pulse-3` 反侧解卡；
- Colab 闭环实测：先输出 `7962` 与 `7902` 修复前后遥测对比，再在不相交 `train_p21b (24000..24159)` 上执行 `0.0 N` Prone PPO 微调，最终在 `val_b (7900..7999, N=100)` CPU `float64` 全程强制 `data.xfrc_applied[:, :] = 0.0` 评测 `6.5s` 终态站稳率与 `7900..7907` `8/8` `Walk -> Tier-3 QDD STO`。

## 4. What Usually Lies（假绿黑名单）
- **隐式外力辅助或验证集泄漏假绿**：残留 `xfrc_applied != 0`、关闭走廊原生圆柱障碍，或将 `val_b (7900..7999)` 混入 RL 训练/选模（必须核验 `max_assist_n == 0.0`、`supine_max_param_diff == 0.0`、`pillars_intact == true`）；
- **瞬时站起冒充稳态假绿**：起身瞬间高度达标即提前判赢截断，掩盖 `S0` 交接后第 `4–6.5s` 俯卧二次倾覆；
- **改物理阻尼/摩擦糊弄假绿**：擅自调大地面摩擦系数、关节阻尼或放宽最小平面行走位移门禁（`< 0.12 m`）骗取通过；
- **仅跑 GPU float32 假绿**：未过 MuJoCo CPU `float64` 确定性门禁便直接宣称 Track B 收敛。

# Feature Verification Slice: `safety_fsm`（冻结安全状态机与 Tier-3 STO 护栏）

## 1. 模块行为
`stacks/stack_b/safety_fsm.py` 实现不可变多层安全状态机与 Tier-3 准直驱安全转矩关断（QDD STO）仲裁：在双足行走、倒地恢复及异常冲击下实时监控倾角、接触力矩与通信超时，一旦触发安全边界立即接管并切入最小风险状态（MRC / Tier-3 STO），其文件 SHA-256 永久锁定为 `019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1`。

## 2. 外部 / Harness 触发入口
- Wave 0 CI 静态门禁：`.github/workflows/wave0_ci.yml` 首步 `sha256sum` 校验与 `scripts/test_colab_security.py` 只读锁棘轮；
- 控制面网关防火墙：`cloud_control/config.py` 中 `FROZEN_PROTECTED_PATHS` 拒绝任何修改该路径的补丁提交；
- Track B 闭环评测入口：`scripts/phase20_wave3b_g1_standup_s0_handoff.py`、`scripts/phase21b_d2b_tdjepa_softmoe_eval.py`、`scripts/phase23b_trackb_100pct_mc_eval.py`。

## 3. 验证驱动方式
- 离线零信任门禁：运行 `python3 scripts/test_colab_security.py` 与 `pytest stacks/stack_b/test_phase19b.py`，校验 SHA-256 一致性与状态转移确定性；
- 云端生命周期实测：在 MuJoCo CPU `float64` 零外力环境下驱动 `Walk -> 故障/障碍触发 -> Tier-3 QDD STO` 全链路，核验 `safety_violations == 0` 且转矩关断锁存生效。

## 4. What Usually Lies（假绿黑名单）
- **哈希绕过假绿**：在外部 Wrapper 中猴子补丁（monkey-patch）覆盖 `SafetyFSM` 方法却保留原文件不动以骗过 SHA-256 校验——严禁对 `SafetyFSM` 实例方法做运行时篡改；
- **未进 Tier-3 假绿**：机器人因提前摔倒或超时停止而零力矩，但状态机并未真正进入 `Tier-3 QDD STO` 锁存态；
- **特权捷径假绿**：向护栏喂入仿真器内部特权质心/地面真值接触力而非非特权 IMU + 关节本体测量。

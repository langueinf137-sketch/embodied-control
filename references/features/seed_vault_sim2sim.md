# Feature Verification Slice: `seed_vault_sim2sim`（七段种子防火墙与跨引擎 Sim2Sim 门禁）

## 1. 模块行为
`stacks/jepa_lewm/phase21_seed_vault.py` 与 `phase21_sim2sim_gate.py` 强制执行七段互斥种子分区隔离与跨求解器（SAPIEN <-> MuJoCo Box-Bore Twin；MuJoCo CPU `float64` <-> MJWarp CUDA `float32`）迁移保持率审计，杜绝验证集过拟合、退役种子冒用与盲测金库早泄。

## 2. 外部 / Harness 触发入口
- 种子门禁 API：`assert_phase21_seed_vault_integrity()`、`guard_phase21_eval_seeds(seeds, mode=...)`；
- 跨引擎评测与机检棘轮：`scripts/phase21_d1b_sim2sim_eval.py`、`scripts/audit_redline_ratchets.py`（只读锁与报告 Schema 校验）。

## 3. 验证驱动方式
- Wave 0 机检：`scripts/test_colab_security.py` 校验 `phase21_seed_vault.py` 与 `phase21_sim2sim_gate.py` 基线哈希未遭未授权篡改，且报告校验器拦截任何 `LOCKED` 期 `10000..10199` 种子范围；
- Sim2Sim 闭环：在 `Active` 与未触碰 `Holdout` 双切片同时核验跨引擎绝对与相对保持率回撤 `<= 10.0%` 及尾力 `P95 <= 11.0 N`。

## 4. What Usually Lies（假绿黑名单）
- **退役校准集冒充盲测假绿**：将已多次迭代曝光的 `8000..9023`（含 `9000..9023`）结果算作盲测突破；
- **金库早泄假绿**：在双轨预金库未达 `100%` 且无人工签字时，偷偷在调试脚本或边界采样池中混入 `10000..10199`；
- **活跃集过拟合假绿**：仅在 `7800..7823` / `7900..7915` 调参刷高分，而在未触碰 `Holdout`（`7824..7847` / `7916..7931`）发生悬崖式暴跌（`> 18.75%`）；
- **伪有效样本量假绿**：忽略时间序列一阶自相关系数 `rho1`，未按 `N_eff` 膨胀标准误便声称统计显著。

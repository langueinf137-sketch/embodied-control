# PLAN_LEDGER — 唯一全局站位账本（SSOT）

> 铁律：每次汇报与自动巡检前必读本账本；每次实质推进后必更新底部心跳锚点；严禁仅凭对话上下文回忆站位。

## 1. 全局锚点
- **项目与主线基线**：`langueinf137-sketch/embodied-control` | `main @ v0.21.9-gov-redline-ratchets` (`dc9b20a777`)
- **当前全局坐标**：Phase 23 双轨预金库蒙特卡洛 100% 收敛（MC100） -> Wave III 单次盲测金库终审门禁
- **当前激活节点**：`[ACTIVE] P23-MC100 / PR-B12`（`PR #81` 已签发 `REJECT`，无进展计数 `1/2`；`PR-B12` 回退至 `PR #80` `93/100` 最优基线，叠加平滑 `qd_rms<=1.10` 伸膝微调攻克 `7962` 并恢复 `PR #78` 精确 `8/8` STO 稳态门禁）
- **当前运行模式**：`仿真评测 + 治理硬棘轮封板`（盲测金库锁库期）
- **算力水位与降级报备**：余额 `2911.94 CU` | `PR-B12` 规避 `L4/A100` `503` 显式报备 `YELLOW/降级=是` 派发 `T4` 评测（上限 `4.0 CU / 5400s`）
- **汇报双频首屏纪律**：编码/修 CI 期强制用 **A 档 7 行首屏雷达**；Colab GPU 长跑期强制用 **B 档 6 行探活哨兵**（配 20 分钟接力探活）。

## 2. 全局进度树
- `[DONE]` Phase 0–20：双轨零本体视觉 IBVS 羽量螺旋（Track A）与 G1 起身交接 S0/Tier-3 STO（Track B）纯云端闭环基线。
- `[DONE]` Phase 21–22 Wave I/II：`v0.21.0` 七段种子防火墙、`v0.21.4` 跨引擎 Sim2Sim、`v0.21.5` `H=4` FP16 双护栏 AC-JEPA、`v0.21.8` `2xA100+2xL4` 多槽与 `65 CU` 熔炉。
- `[DONE]` Phase 23 Step 0：双引擎真实物理接触库（`1882` 主滑窗 + `10844` Critic 转移，`0` 合成数据）持久化至云端 `datasets/phase23_sapien_contact_bank`。
- `[ACTIVE] <-- HERE` **Node P23-MC100（双轨验证集 `N=100` 蒙特卡洛 100% 收敛）**
  - **Exit Gate（出关硬指标）**：
    1. Track A `val_a (7800..7899, N=100)` SAPIEN 成功率 `100.0%` 且 `max_peak_force <= 25.0 N`；
    2. Track B `val_b (7900..7999, N=100)` MuJoCo CPU `float64` 零外力 `6.5s` 站稳率 `100.0%` 且 `8/8` `Walk -> Tier-3 QDD STO` 通过；
    3. 独立审计官校验云端 SHA-256 清单后签发 `PASS` 并合入 `main` 打标。
  - **允许改动范围（Scope）**：
    - `stacks/jepa_lewm/phase23a_*.py`、`stacks/stack_b/phase23b_*.py`、`scripts/phase23*.py`；
    - 配套单测、`scripts/emit_heartbeat.py`、`scripts/audit_redline_ratchets.py` 及 `references/features/*.md` 验证切片。
  - **禁止触碰区（Non-Goals）**：
    - 严禁修改 `stacks/stack_b/safety_fsm.py`、`AGENTS.md`、`configs/cloud_contract.yaml`、`.github/workflows/*`；
    - 严禁篡改 `phase21_seed_vault.py` 种子边界、放宽物理阻尼/间隙/力阈值或使用特权观测与 `xfrc_applied` 外力；
    - 严禁在未获人工签字前解锁或触碰 `10000..10199` 单次盲测金库及解封 `8000..9023` 封存校准集；
    - 严禁跨模块无关重构或未输出零代码 `/plan` 直接提交 `> 300` 行大 PR。
- `[NEXT]` Phase 23 Wave III：双轨预金库 `100%` 合入 `main` 后，申请人工签字开启 `10000..10199` 单次盲测金库终局评测。
- `[PENDING]` Phase 24：多任务泛化与真机部署对齐包导出。

## 3. 盲测金库锁与最新心跳锚点
- **盲测金库状态**：`LOCKED`（`10000..10099` Track B / `10100..10199` Track A 零触碰；`8000..9023` 永久封存）
- **上次心跳时间**：`2027-01-01T14:06:00Z`
- **基线 Commit / Active Run**：`main @ dc9b20a77768337571273fc3adc8227de7763317` | Track B 最优 `PR #80` (`93/100`) & `PR #78` (`8/8 STO`) | Track A 最优 `PR #60` (`69/100`) -> `PR #81` (`REJECT`, `92/100 + 7/8 STO`) -> 推进 `PR-B12`
- **连续无实质推进计数**：`1 / 2`（`PR #81` 回退至 `92/100` 记 `1/2`，未达 `2/2 RED` 硬熔断，派发 `PR-B12` 冲击 `94+/100 + 8/8 STO` 清零计数）

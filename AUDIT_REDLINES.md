# AUDIT_REDLINES — 防假绿红线矩阵与硬熔断宪章

本文件固化五大风险域的防假绿（Anti-Fake-Green）验证红线与交付证据包契约。任何 PR、云端评测或定时巡检命中 `RED` 条件，必须立即挂起等待人工拍板，严禁自行绕过、弱化断言或无限重派。

## 1. 五大风险域防假绿矩阵

| 风险域 | 典型假绿手法（严禁） | 强制硬证据要求 | 触发级别与动作 |
| :--- | :--- | :--- | :--- |
| **① 盲测金库与统计口径** | 偷跑 `10000..10199` 单次盲测金库；把 `8000..9023` 封存校准集包装成盲测；挑选子集报喜不报忧；自相关帧误用独立同分布 `sigma/sqrt(k)` | `guard_phase21_eval_seeds` 零越界记录、完整 `seed_range` 与 `n_episodes`、Wilson 95% CI、配对精确 McNemar / Wilcoxon 及 `N_eff` 有效样本量 | 触碰金库或篡改种子边界 -> **RED 立即熔断** |
| **② 物理仿真与 Sim2Sim** | 用 `rng.uniform` 线性刚度/合成张量冒充接触转移；未每轮重置种子；注入 `xfrc_applied != 0` 外力；删走廊桩体或改大孔径间隙/阻尼/摩擦系数 | 真实 SAPIEN 3.x / MuJoCo 3.11 步进、`synthetic_transitions == 0`、`xfrc_zero == true`、跨引擎保持率回撤 `<= 10%` | 合成数据混入或篡改物理基准参数 -> **RED 立即熔断** |
| **③ Safety FSM 与控制护栏** | 修改冻结 `safety_fsm.py`；读取特权孔位/骨盆真值（`USES_PROPRIO/USES_PRIVILEGED_*`）；`hover_fused == 0` 空挂钩；护栏过度回退致动作冻结却谎称降力成功 | `safety_fsm_sha256 == 019ad803...1ef1`、`USES_PROPRIO == False`、护栏介入计数 > 0 且任务成功率与尾力 P95 双达标 | 冻结文件哈希偏移或特权泄露 -> **RED 立即熔断** |
| **④ Wave 0 CI 与 pytest 断言** | 新增 `pytest.mark.skip` / `xfail` 屏蔽红单；测试内塞 `time.sleep(` 掩盖竞态；擅自把 `atol`/`rtol` 放宽以糊弄数值回归 | `scripts/test_colab_security.py` 三大机检硬棘轮全绿；算法改动同步更新 `references/features/*.md` 对应验证切片 | 机检棘轮阻断或无切片同步 -> **RED 阻断合入** |
| **⑤ 算力降级与环境污染** | `L4/A100` 降级 `T4/CPU` 隐瞒不报；把 T4 时延当 L4 基准交账；往仓库写入本地主目录路径/云盘直链/密钥；无 SHA256 清单口头宣称完赛 | 报告显式记录真实 `gpu_tier`、降级原因与 `cu_delta`；云端 `*_manifest.sha256.json` `all_verified == true` | 降级未报备标 **YELLOW**；无清单口头报绿或超预算 85% 未收敛 -> **RED 熔断** |

## 2. 交付证据包强制字段契约（`doctor` + `stage_yield`）
任何完赛交付的标准报告 JSON 必须通过 `validate_stage_yield_evidence_report` 强校验，缺任一字段直接拒收：
- `commit_sha`（40 位十六进制，与审计 PR HEAD 严格一致）
- `safety_fsm_sha256`（必须恒等于 `019ad80323875adbc90811eb0cfa4f85e21bf0d5de181ed8a72a67db219a1ef1`）
- `model_shas`（非空权重文件名 -> 64 位 SHA-256 映射字典）
- `seed_range`（`[min_seed, max_seed]`，`LOCKED` 期严禁与 `10000..10199` 相交）
- `gpu_tier`（`A100` / `L4` / `T4` / `CPU` 真实执行硬件档位）
- `n_episodes`（`>= 1`，严禁零样本空跑）
- `safety_violations`（必须 `== 0`）与 `xfrc_zero`（必须 `== true`）
- `cu_delta`（非负有限浮点数，真实算力消耗增量）

## 3. 四条 RED 硬熔断铁律（Circuit Breakers）
1. **越界与篡改基线熔断**：触碰冻结路径、`PLAN_LEDGER.md` 中的 `Non-Goals`，或无 `[ALLOW-SPEC-CHANGE]` 人工授权擅自改动种子金库、物理环境参数与评测阈值。
2. **原地打转熔断**：连续 `2` 个周期原地修同一报错不收敛或无实质代码/指标推进（`连续无实质推进计数 == 2 / 2`）。
3. **运行态失控与金库污染熔断**：Colab 运行态主日志超过 `20` 分钟死寂、出现 `NaN` / `OOM` / 物理发散、CU 消耗超单次预算上限 `85%` 仍未收敛，或 `LOCKED` 期出现任何 `10000..10199` 触碰痕迹。
4. **无实证空口报绿熔断**：口头宣称“已修复/已通过”，但无对应 Commit 的 Wave 0 CI 绿灯链接或云端 SHA-256 校验清单实证。

## 4. 叠栈小 PR 与 `/plan` 隔离纪律
- 单次 PR 净变更严格控制在 **`150–300` 行**以内（单一职责叠栈提交），交付附 `doctor` 环境指纹、未覆盖风险点与实证链接；
- 任何预计 `> 300` 行的跨文件改动，必须先提交**零代码 `/plan`**（边界假设、接口契约、Non-Goals 与 Tradeoffs），获人工确认后方可拆分为叠栈小 PR 实施。

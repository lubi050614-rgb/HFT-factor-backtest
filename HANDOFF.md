# ETF 高频回测与申赎套利研究交接

更新于 2026-12-15，工作区根目录为 `D:\Project\ETF`。**申赎回测 P0–P2 的代码及反例回归已落地。当前收益只用于研究，未结退补、渠道条款和隔离日仍需独立核准。** 详见[分阶段验收和复现](backtest_review/STAGES.md)。

## 1. 当前目标

为 ETF 申赎套利建立可验证的执行和资金回测基准。优先验证 159915.SZ 单市场申赎、159919.SZ 跨市场申赎的溢价和折价两个方向，兼顾空底仓与有底仓。最终用同条件下的整轮账户净增量评估 Predictive、Taker、Maker 因子。

近期目标是让行情、委托、申赎、交收和风险使用一致的时间与资产口径。当前净盈亏只供研究诊断。建议暂缓扩大因子搜索、调低生产门槛或批准策略上线。原研究进展见 [路线图](research-plan/ROADMAP.md)、[阶段状态](research-plan/STATUS.md)和[多日实验](arbbench/PANEL.md)。

## 2. 第一轮审计文件与版本

| 文件 | 状态及用途 |
|---|---|
| [backtest_review/REVIEW.md](backtest_review/REVIEW.md) | 新增，主审计报告。含官方条款、源码行号、P0–P2 发现、验收标准和完整复现命令。 |
| [backtest_review/audit.py](backtest_review/audit.py) | 新增，合成反例及历史日账户核算。探针记录旧行为，修复时应另写预期行为断言。 |
| [backtest_review/results.json](backtest_review/results.json) | 新增，审计基线。保留原件，修复后另存对照结果。 |
| [backtest_review/manifest.csv](backtest_review/manifest.csv) | 新增，审计时源码、配置、测试及关键派生表的 SHA-256 清单。 |
| [arbbench/results/access.jsonl](arbbench/results/access.jsonl) | 按项目协议追加开发样本访问记录。 |
| [HANDOFF.md](HANDOFF.md) | 新增，本交接文档。 |

第一轮审计未改引擎、策略、生产配置或因子库。后续已修复引擎和策略，未提交 Git。子仓库 ETFbacktest 的 HEAD 为 `6cc56beffd09125c15796f135bb264ac1642e753`。审计前已有 `src/hft_platform/cli.py` 和 `engine.py` 的本地修改，`src/hft_platform/arb/`、两份申赎 YAML、四份套利测试和 `tools/prepare_arb_basket.py` 等尚未跟踪。仅检出 HEAD 无法复现实验。保留现有工作树，修改前先读 [ETFbacktest/AGENTS.md](ETFbacktest/AGENTS.md)。

## 3. 已验证的基线

159915 每日初始现金 1,000 万元、空底仓、每篮 100 万份。原面板有 31 个可用日，含不同实验共 159 个账户。本轮选择有后续公告的 30 天、5 种固定规则，重算 150 个历史日账户。**以下是独立日损益之和，仅按原订单路径事后重估，未完成跨日逐笔重跑和实际退补核销。**

| 规则 | 原账面 | 仅按当日预估 | 按公告归属日对齐 | 对齐后剔除最好日 |
|---|---:|---:|---:|---:|
| 原策略 1 bp | +28,592.88 | +364,896.88 | −505,241.84 | −683,967.29 |
| 原策略 10 bp | +201,533.84 | +376,512.34 | +85,595.68 | −1,105.70 |

- 用同一个 T 日篮子收盘价值和每篮净值核对，原清单同一行的实际差额命中 0/30，按后续清单的 `pre_date` 匹配后命中 30/30。1 bp 日期错配影响 −533,834.72 元，预估到公告偏差 −870,138.72 元，两者不能相加。见[逐日匹配表](arbbench/panel-results/cash_alignment.csv)和[现金风险分析](arbbench/CASH_RISK.md)。
- 1 bp 下 548 次申赎成功，363 次仅计现金偏差就令入场估算由正转负。314 次折价触发中 311 次在当时限价内缺少部分买盘深度，最终成交和残仓须另计。
- 159919 在 9 月 1 日的 182 只异地允许替代证券按前收盘价加保证金合计 2,931,506.60 元，与 159900 申购汇总行一致。现有限额为 1,763,676.30 元，模型阻断所有满足该诊断深度条件的溢价更新。不能据此断言真实业务必然拒绝。见[跨市场诊断](arbbench/results/159919.SZ_terms.json)。
- 原有 ETFbacktest 测试 188 项、arbbench 测试 28 项均通过。9 月 1 日 159915 CLI 回放最优价匹配 2,400/2,400，成交 73,566 笔、754,597,692 份均一致。新增反例仍能复现午休成交、指定 L3 却回退 L2、超限开仓及待代买风险显示为零。

## 4. 核心设计决策

以下是下一轮实现约束与建议，业务实现进度以第 5、6 节为准。

1. **严格隔离事前与事后。** T 日决策只能看到当时已发布的预估值与历史信息。下一份公告通过事件更新义务，按经济归属日另做事后归因。严禁将未来实际值回填到策略可读的 PCF。
2. **按义务分别建账。** 区分申购与赎回、固定替代与允许替代、保证金预收、实际代买卖、现金差额和退补。分别记录可见、清算、交收和资金可用时点。先按产品、渠道和生效日核准规则，再配置参数。
3. **交易前检查整篮最坏风险。** 纳入在途单、单边部分成交、残仓、底仓可卖量、待代买卖与现金压力。报价不足的残量单列估值与退出风险。指定逐笔的标的缺数据时显式失败，允许混合模式的腿单列实际模型。
4. **两级执行研究。** 搜索阶段复用离线探针，分开衡量触达、正量成交、完全成交及成交后价格变化。候选再跑带库存、撤单、资金和交收的全路径对照。固定订单重估与改变决策后的重跑分别报告。

## 5. 当前卡点

| 卡点 | 影响和可继续工作 |
|---|---|
| 行情完整性 | Windows 的 44 天损坏原件保留。已从 NAS 检查并提取 159915，32 天满足全篮基础检查，4 天只作停牌归档，8 天在两版 NAS 均缺逐笔引用。详见[逐日核验](backtest_review/arb_recover_1215/recover/summary.json)。 |
| 样本隔离 | 9 月 14 日所需后续公告落在锁定区，继续留空。真实输入及缓存沿用 [guard / record](arbbench/protocol.py)，不读取封存样本或日频数据。 |
| 产品条款 | 159919 异地替代计入上限的范围、比例公式、赎回折价及适用版本待核准。保留敏感性对照，不直接取消限额。 |
| 实盘校准 | 缺订单与成交实测延迟、申赎确认及退补拒绝流水、账户协议费率和返佣。当前行情/报单/回报 1/2/2 ms、申赎 5 ms 和样例费率仅作情景假设。 |

## 6. 修复与验收

编号沿用[主审计报告](backtest_review/REVIEW.md)。第 3 节保留修复前的历史基线。固定订单重估、重新决策后的跨日净变动以及实际交收是三种不同的结果。

1. **P0-1 日级公告**　后续 PCF 按 `pre_date` 更新原义务，未公告不结清。可核日期净值恒等式 30/30，固定路径 150 个账户、2,080 笔现金差额核对通过。[公告修复记录](backtest_review/CASH_FIX.md)
2. **P0-2/3 资金和跨市场**　固定替代、替代预收、退补和现金差额分账。已确认补款扣减购买力，支持纯交收日。6 月 15 日旧第 15 轮用前收盘价重定价后仍缺 127,922.82 元。159919 双向金额和限额边界已复核，赎回折价 30% 仅为核平情景。[检查结果](backtest_review/controls.json)
3. **P0-4/5/6 成交与硬风险**　指定 L3 缺数据或引用不完整时拒绝，申赎和整篮检查在途、仓位、消息及现金。未确认代买卖计入敞口。严格全量为默认退出条件，原估值与残量折价须显式选择。[反例复测](backtest_review/results_after_stages.json)
4. **P1/P2 执行与统计**　按交易所到达时刻校验，分开申赎到达和确认时钟。ARR 快慢核区分触达、正量和全成。另报日、回合和数量口径，短样本不展示年化。9 月 1 日同源 474 组挂单的 FIFO、严格 L2、保守 L2 数量成交率分别为 41.67%、10.83%、20.35%。[分组结果](backtest_review/paired.json)
5. **跨日检查**　6 月 15–17 日与 9 月 9–14 日两个窗口分开重置，同条件比较原估值、严格全量、残量折价和加入执行因子。8 个账户的回合损益合计均与权益变动核平。相对残量折价组，执行因子在 6 月少 16,545.05 元，在 9 月多 5,843.51 元。若截至 9 月 11 日则少 11,669.19 元。每组均有残仓和未结款项，暂不据此提高因子评级。见[逐日结果与复现](backtest_review/STAGES.md)。

## 7. 接手入口

项目现行 [AGENTS.md](AGENTS.md) 要求重计算使用 etf-srv 及限额入口。按[验收命令](backtest_review/STAGES.md)设置环境并通过 [remote_acceptance.ps1](backtest_review/remote_acceptance.ps1) 派发。服务器只读取已登记开发日，Windows 只保留轻量报告和原有文件。

ETFbacktest 209 项、arbbench 28 项和跨日预筛 2 项测试全部通过。9 月 1 日 159915 CLI 最优价 2,400/2,400，成交 73,566 笔、754,597,692 份一致。接下来应优先取得券商实际退补、渠道条款、实测延迟与费用，并为隔离的 8 天补齐独立来源的委托记录。9 月 14 日之后的封存样本继续保持关闭。未修改生产 YAML 和因子库。

---

## 8. 因子挖掘侧交接：AlphaPROBE 多角色高频 DAG 检索（Phase 1–3 全部落地并已提交）与 202606 数据就绪

更新于 2026-12-15 17:55，对应子仓库 `hft-autofactor`（`main` 分支，**Phase 1 `82f7e4a` / Phase 2 `48922b5` / Phase 3 `def1cec` 已按 `DracoMeowa` 规范提交并通过全量 617 项单测与真实 L3 FIFO A/B 实证**）及 `ETFbacktest/202606` 全量原始行情。

### 8.1 任务目标
1. **AlphaPROBE 高频多角色改造（Phase 1–3）**：基于 *AlphaPROBE*（arXiv:2602.11917）的 DAG 谱系图 + 贝叶斯父节点检索思想，结合 `hft-autofactor` 现有架构与 `research-plan/ROADMAP.md`、`microbench`、`taskbench` 的多角色需求，在 3 秒高频 ETF 场景下落地**统一公式 DAG 谱系图 + 角色条件化 Softmax 贝叶斯父节点检索器 + Typed GP / PySR 深度协同 + 真实 L3 FIFO 探针适配器 + 等预算三臂 A/B 对照实证**，同时服务 `predictive`、`taker`、`maker_filter`、`maker_fill_pred`、`maker_toxicity`、`arb_risk` 六类因子角色。
2. **202606 全量逐笔行情补齐**：将 NAS 上 `/mnt/nas/tickparquet/2026/202606` 的 21 个交易日（63 个 ZSTD Parquet）无损拉取并校验落盘至 `ETFbacktest/202606`。

### 8.2 已修改 / 新增文件与验证基线

| 文件 / 目录 | 状态及用途 |
|---|---|
| `hft-autofactor/python/hft_autofactor/explore/gp/dag_retriever.py` | **Phase 1–2**。实现 `FactorDAG`、`FactorNode`/`FactorEdge`、6 角色 `RoleEvaluator`（纯 `inner_train`，含 `maker_fill_pred` 反向队列深度符号对称 AUC 评分）、`HFTBayesianRetriever`（Softmax 默认 + `top1_cross_pair` 对照）、`action_jaccard` / `value_corr` / `residual_corr` + AST 语法多样性、`train_metrics_only` 防泄露清洗与谱系 Prompt 格式化，并重导出 `ExternalProbeAdapter`。 |
| `hft-autofactor/python/hft_autofactor/explore/gp/probe_adapter.py` | **Phase 2 新增**。`ExternalProbeAdapter` 直接读取 `microbench`（`.bench-cache/execution`）与 `taskbench`（`.bench-cache/taskbench`）真实 L3 FIFO 训练期探针，强制校验 `allowed_train_dates` / `forbidden_dates` / `holdout_locks.jsonl` 防泄露门禁，支持全部 5 类非预测角色。 |
| `hft-autofactor/python/hft_autofactor/explore/gp/ast_node.py` | **Phase 1–2**。`FactorRole` 与 `allowed_root_types_for_role`（`predictive`/`taker` 强制 `DIR` 根；`maker_*`/`arb_risk` 放行 `DIR \| MAG` 根，仍禁 `PX`），并扩展 `random_tree`、`mutate_tree`、`crossover_trees` 支持多角色根类型（严格保持单 `DIR` 根 RNG 序列零偏移）。 |
| `hft-autofactor/python/hft_autofactor/explore/gp/engine.py` | **Phase 2**。`SearchBrief` 扩展 `target_role`、`parent_seeds`、`failed_tombstones`；`run_gp_search` 支持谱系父节点定向注入与变异/交叉血缘传递、初始种子与 `Relay` 失败墓碑/archive 去重、可选 `role_evaluator` 角色适应度与代理验证隔离（永不向训练锁定的 `ExternalProbeAdapter` 传入 `inner_val`）。 |
| `hft-autofactor/python/hft_autofactor/explore/gp/pysr_macros.py` / `pysr_search.py` / `pysr_ts.py` | **Phase 2**。新增纯训练期父节点短板诊断 `diagnose_parent_weaknesses`、短板驱动宏算子合成 Prompt、Python 与 Julia `HftTsCtx` 双向 `allow_mag_root` 角色根类型守卫。 |
| `hft-autofactor/python/hft_autofactor/explore/gp/memory.py` | **Phase 1**。`ResearchMemory` 升至 `version: 2`，新增 `dag` 持久化字段与 `get_dag()`/`set_dag()`，平滑自动迁移旧版 `v1` JSON。 |
| `hft-autofactor/python/hft_autofactor/explore/gp/orchestrator.py` | **Phase 1–2**。`CampaignConfig` 接入 DAG 检索、`enable_role_gp_fitness`、`pysr_search_mode`、`enable_dag_macro_synthesis`；`run_campaign()` 透传 `role_evaluator`、父节点 `parent_seeds`、失败墓碑与定向宏算子合成，并在 `TrialLedger` 诚实记账。 |
| `hft-autofactor/python/hft_autofactor/explore/gp/dag_ab_benchmark.py` | **Phase 3 新增**。可复现确定性三臂等预算对照框架（`flat` vs `dag_softmax` vs `dag_top1_cross_pair`），独立隔离 `TrialLedger`/`DevTestAuditLog`、强制 Holdout 锁校验，自动输出 `ab_results.json` 与 `AB_REPORT.md`。 |
| `hft-autofactor/python/tests/test_dag_{retriever,phase2,ab_benchmark}.py` | **Phase 1–3 新增**。共 **71 个单测**（Phase 1: 34 + Phase 2: 24 + Phase 3: 13），覆盖防泄露、Softmax/配对采样、谱系注入与 Relay 墓碑去重、宏算子短板合成、L3 FIFO 探针适配与三臂等预算基准。 |
| `output/alphaprobe_phase3_ab/SUMMARY.md` | **Phase 3 实证报告**。深市 5 只核心 ETF（`20260902`–`20260914`，未触碰 Holdout `20260915`–`20261020`）上 `predictive`、`maker_fill_pred`（真实 L3 FIFO `taskbench`）、`maker_filter`（真实 L3 FIFO `taskbench`）三场景完整对照结果。 |
| `ETFbacktest/202606/` | **已就绪**。21 个交易日（`20260601`–`20260630`），`63/63` 个 `.parquet`、`0` 个 `.part` 残留、总计 `134.25 GB`（`14,164,971,325` 行），全部通过字节对齐 + `PAR1` 魔数 + `pyarrow.parquet.read_metadata` 校验，`0` 损坏。 |

- **全量回归测试基线**：`hft-autofactor` 全量 **`617 passed, 0 failed`**（非 PySR 591 passed + PySR/Julia 26 passed，其中新增 AlphaPROBE 单测 71 项全绿；原有 `legacy`/`map` predictive 报告与 `82f7e4a` 逐字节一致）。
- **真实 L3 FIFO 探针验证**（`20260902`–`20260907` 训练日，深市 5 ETF，`microbench` 37,810 探针 / `taskbench` 18,899 探针）：防泄露门禁准确拦截 `TEST(20260909)` 与 `HOLDOUT(20260915)`；`taker` 自动拦截 `MAG` 根，`maker_*` 放行 `MAG` 根；`maker_fill_pred` 真实 FIFO 成交预测中 `depth_bid5`（`AUC=0.7315/0.7481`）与 `rv_60s`（`AUC=0.5836/0.6362`）自然主导后验。
- **Phase 3 等预算三臂实证结论**（均 `4 rounds × 28 × 4 gens = 448 raw evals`，`inner_train=20260902..20260907` → `dev_test=20260911,20260914`，**严守未触碰 Holdout**）：
  - **`predictive_3s_sz5_60s`**：`dag_softmax` 池谱熵最高（`0.8574` vs `flat 0.8371`）、有效秩最高（`7.81` vs `7.44`）、均值相关性降低 30%（`0.1903` vs `0.2710`）、每百次有效试验产出率最高（`26.11` vs `21.62`）；`dag_top1_cross_pair` 的开发期综合质量分最高（均值 `0.7792` / 最优 `1.1050` vs `flat 0.5837 / 0.9938`）。
  - **`maker_fill_pred_l3_taskbench`（真实 L3 FIFO 成交概率）**：两个 DAG 臂全面超越 `flat`——`dag_softmax` 开发期均值 Fill AUC 达 **`0.6148`**（`dag_top1_cross_pair 0.6092` > `flat 0.5895`，**+2.53 pp**），最优 AUC 达 `0.7325`（vs `flat 0.7155`），每百次有效试验产出率提升 **+29.7%**（`17.51` vs `13.50`）。
  - **`maker_filter_l3_taskbench`（真实 L3 FIFO 挂单过滤 vs 立即 IOC）**：仅 `dag_top1_cross_pair` 在严格扣费与超时惩罚下发现 1 个新入库有效因子（动作 Jaccard 重合度从 `0.2493` 降至 `0.2167`，开发期 `quality_gain_bps` 由 `-0.00031 bp` 转正至 `+0.000074 bp`，最优质量分翻倍 `0.00124` vs `0.00060`）。

### 8.3 核心设计决策
1. **单一公式 DAG + 多角色独立视图**：不按方向复制公式库；节点共享 AST 谱系与 `depth`，但按 `role` 独立维护 `role_scores`、检索次数 $k_r(F)$ 与失败子节点墓碑，支持同一因子跨角色复用。
2. **严格 `inner_train` 防泄露**：检索器、短板诊断与谱系 Prompt 仅消费 `inner_train` 统计量；`_NON_TRAIN` 正则自动清洗验证/留出字段；`ExternalProbeAdapter` 与 `dag_ab_benchmark` 硬锁 `holdout_locks.jsonl`，且 `run_gp_search` 绝不向训练锁定的探针适配器传入 `inner_val`。
3. **默认论文风格 Softmax 采样 + `top1_cross_pair` 对照**：实证表明 `dag_softmax` 在池多样性与 `maker_fill_pred` 产出效率最优，`dag_top1_cross_pair` 在高难度定向精修（`maker_filter`、高 composite `predictive`）上更有优势，两者均已作为可切换开关保留。
4. **物理类型守卫全链路一致**：`predictive`/`taker` 强制 `DIR` 根；`maker_*`/`arb_risk` 放行 `DIR | MAG` 根且仍硬拦截 `PX` 根——已打通 `ast_node.py`、`engine.py`、`pysr_search.py`、`pysr_ts.py`（Julia）与 `orchestrator.py` 全链路。

### 8.4 当前卡点与开放风险
1. **与全项目共用的上游阻塞**。第 5–7 节已更新 159915 篮子修复、停牌及逐笔缺口清单。其他标的仍需各自做输入核验，实测延迟、费率、申赎渠道和实际退补尚待校准。
2. **Phase 3 实证仅覆盖开发样本与确定性控制 LLM**：当前 `SUMMARY.md` 在开发集 `20260902`–`20260914` 上完成了严格无 API 噪声的算法对照；待实测延迟、费率与 8 天独立委托补齐后，再结合真实 LLM + 大规模多日面板开展完整研究与（按项目协议冻结后的）独立验证。

### 8.5 下一步计划
1. **结合主线补齐实盘参数与隔离日委托记录**（见第 7 节），保持 9 月 14 日之后的封存样本继续关闭。
2. **接入真实 LLM + 多日真实 L3 探针挖掘**：直接复用 `run_campaign(..., enable_dag_retriever=True, enable_role_gp_fitness=True, role_evaluator=ExternalProbeAdapter(...))` 针对 `maker_fill_pred` / `maker_filter` / `maker_toxicity` / `arb_risk` 启动正式多角色挖掘。

### 8.6 快速复现命令
```powershell
$env:PYTHONPATH = "D:\Project\ETF\hft-autofactor\python;D:\Project\ETF\hft-autofactor\python\tests"
$py = "D:\Project\ETF\hft-autofactor\.venv_pysr\Scripts\python.exe"

# 运行 AlphaPROBE Phase 1-3 全部新增单测（71 passed）
& $py -m pytest -q "D:\Project\ETF\hft-autofactor\python\tests\test_dag_retriever.py" "D:\Project\ETF\hft-autofactor\python\tests\test_dag_phase2.py" "D:\Project\ETF\hft-autofactor\python\tests\test_dag_ab_benchmark.py"

# 运行 hft-autofactor 全量回归测试（617 passed）
& $py -m pytest -q "D:\Project\ETF\hft-autofactor\python\tests"
```

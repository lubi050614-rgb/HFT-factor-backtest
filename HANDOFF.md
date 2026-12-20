# ETF 高频回测与申赎套利研究交接

## 2026-12-20 · 开仓研究第三阶段完成

[研究结论](backtest_review/ACCOUNT.md) · [交互对照](backtest_review/account_1220/index.html) · [实验方案](research-plan/ACCOUNT_PROTOCOL.md) · [逐日差额](backtest_review/account_1220/paired_days.csv)

159915 的 7–8 月 32 天、8 段、6 组账户全量对平。任务 `acct_59c92ba5dfe7`。只等 1 ms 少 184 元，等后重算把模拟代买超预计从 9/81 降至 0/83，但较原规则少 15.78 万元。折价高缺量过滤在原时序少 8.11 万元，重算时序多 2,608 元，去最佳段后少 2.55 万元。没有新规则通过。保留原策略作研究基准，不上组合。

原规则分段扣费权益变化合计 +77.78 万元，533 项代买尚未最终确认。改按参考金额重估后为 −3.69 万元，无法判定真实盈利。下轮先追 7 月 17 日重算组申购后 ETF 卖出受限和 8 月 5 日序号 585786 的 300 秒残仓，核对逐笔拒单与代买确认。保持风险上限，9 月未读、10 月封存。离线复验用 `python -m backtest_review.account_report`。

## 2026-12-19 · 开仓研究第二阶段记录

[研究结论与复现](backtest_review/DIRECTION.md) · [交互报告](backtest_review/direction_1219/index.html) · [冻结口径](research-plan/DIRECTION_PROTOCOL.md) · [下一步](research-plan/DECISION_PLAN.md)

原规则与动态组 32 个研究日共 543 轮，542 轮受理。原规则 8 月折价高缺量组 7/53 轮赎回后 5 秒没卖完，低组 0/30。配对后 3 对 0，仅 4 个可比日，且 83 轮都在 9 秒内完成。仅列为短时执行风险候选。溢价预计代买比例未通过复核。828 项代买仍为估值，最终损益未判定。

事后复算发现，原规则 9 轮代买超预期均在同一时间戳的股票报价尚未处理完时触发。用原限价和更新后盘口复现全部 138 处股数差异。下一步先对照逐条决策、等时延迟和等候报价更新后重算三种回放。必须计入等待与下单延迟，禁止回填事后盘口。再单独测试折价缺量，暂不组合。策略未改，9 月未用，10 月封存。

## 2026-12-19 · 开仓研究第一阶段记录

[三阶段计划](research-plan/DECISION_PLAN.md) · [风险接口与交易标签](backtest_review/DECISION.md) · [开仓前特征](backtest_review/decision_1219/features.csv) · [事后标签](backtest_review/decision_1219/labels.csv) · [月度覆盖](backtest_review/decision_1219/coverage.csv)

旧的账务、机会和历史数据验收三步已完成。新一轮先统一风险和标签，再分方向验证，最后做组合与账户对照。原规则与动态组 543 轮中段末闭合 228 轮。原规则 79 轮和动态组 46 轮预计有新增代买的交易均未闭合，共 828 个代买项仍为估值。禁止用它们训练最终损益。原规则 175 轮折价新增代买字段恒为零，171 轮有卖出缺量。折价优先看变现，溢价先查股数偏差。

运行 `python -m backtest_review.decision_report` 复核本地表。[限额回放](backtest_review/decision_1219/replay.json) `riskqa_d94d5c516bdb` 已通过 32 天全量复验，64 份文件哈希、543 轮开仓、214,998 个订单事件、75,344 笔成交和 54 条日结均一致。第一阶段工程验收完成。未取得真实券商代买确认。保留现有训练和封存边界。

## 2026-12-18 交接 · 上一轮进度

**前三阶段已完成。下一步检验开仓前待代买卖金额占篮子金额的比例，能否帮助识别大额损耗。** 在同方向、相近净价差下比较，沿用 2026 年 7–8 月 32 个研究日。7 月定规则，8 月内部复核。已有敞口与预计新增敞口分开，未结估值单列。真实结清样本不足时记为未判定。

[第三阶段报告](backtest_review/HISTORICAL_QA.md) · [逐日验收](backtest_review/history_1218/days.csv) · [连续区间](backtest_review/history_1218/blocks.csv) · [异常回放时点](backtest_review/history_1218/diagnostics.csv)

159915 的 600 个历史候选日中，2026 年上半年通过 103/116 天，2025 年 200/242 天，2024 年 230/242 天。共 533 天、33 段。另 67 天隔离，其中 26 天成分股停牌缺快照，8 天上午回放遇到空值，33 天有其他数据异常。2025-09-30 仅有压缩包，另列。运行 `python -m backtest_review.history_report` 可离线校验。历史日仅完成输入验收，未加入训练。9 月仅验证，10 月继续封存。

[第一阶段报告](backtest_review/TRACE.md) · [逐轮账](backtest_review/trace_1218/rounds.csv) · [7 月 21 日明细](backtest_review/trace_1218/case_subs.csv) · [下一步](research-plan/NEXT.md)

8 个训练区间的原规则和其中 6 段的动态组共 543 轮，1,370 个结算项全部追到原交易。7 月 21 日动态组 −287,698.50 元来自 9 轮申购的 66 笔待代买重估，次日同批回升 194,946.50 元。均未取得最终确认。

原规则 256 轮仅 120 轮在各段末无残仓且已结清，溢价仅 2/81，折价 118/175。不要将未闭合账面损益填为真实标签，也不要只用闭合子集评价两方向。复核命令为 `python -m backtest_review.trace_verify`。NAS 轻量报告编号为 `trace_9d4151078cd3` 与 `casequote_3aba2f9ad6ea`。沿用下文远程流程和日期锁。

[第二阶段报告](backtest_review/OPPORTUNITIES.md) · [机会明细](backtest_review/opportunities_1218/episodes.csv) · [开仓前](backtest_review/opportunities_1218/triggers.csv) · [事后结果](backtest_review/opportunities_1218/outcomes.csv)

32 日共 5,703 次截止前达标机会，原规则参与 254 次、开仓 256 轮。未参与的 5,449 次中 4,390 次首次受阻于资金。原规则 175 轮折价有 171 轮开仓时股票腿缺量。81 轮溢价有 9 轮实际替代股数高于预计。保留已有敞口和预计新增量，成交后字段只能事后复核。机会跨度及是否曾开仓同样不能用作事前特征。

原规则和动态组 543 轮全部追溯到行情序号，订单、成交、日结对照一致。运行 `python -m backtest_review.opportunity_report` 离线复核。NAS 用户工作区 outputs 下 `opps_dee32a0b7a67` 保存 32 日双向更新及账户决策共 64 份 Parquet，`oppcheck_5f61eb109d9e` 保存独立回读摘要。两份报告的恢复方法见第二阶段报告。

继续核实代买确认资料，禁止将未开仓机会直接赋予真实损益。

## 2026-12-17 交接 · 上一轮计划

**先查清每笔申赎最后赚了多少，再筛开仓因子。** 现行对照为 159915.SZ 单市场、空底仓、串行申赎。溢价买股票篮子、申购、卖 ETF，折价买 ETF、赎回、卖股票篮子。比较两组同条件下的账户净权益变化，单列仍靠估值的部分。本轮未批准更换策略、放行新因子或实盘交易。

[研究顺序](research-plan/NEXT.md) · [数据盘点](research-plan/NAS.md) · [训练日对账](research-plan/coverage.csv) · [历史因子索引](research-plan/factor-pool.csv) · [项目导览](PROJECT_GUIDE_CN.md)

### 今天完成了什么

| 工作 | 已验证的结果 | 交接时注意 |
|---|---|---|
| 计算与数据 | 通过 SSH 别名 `etf-srv` 读 NAS，限额派发、SSD 计算与轻量结果回传已跑通。[逐日索引](research-plan/nas_days.csv)按交易日去重 | 新版部分 2023 日期在 2024 父目录。读取真实路径，勿用年份硬拼。账号、地址和私钥保留在各机 SSH 配置 |
| 历史扩样 | 2024 年初至 2026-08-31，645 个交易日中 644 天有新版三表且有 159915 和 159919 两份 PCF。既有 44 日清单外另有 600 个候选日 | 这是文件结构及清单检查。仅抽读 13 日的两只 ETF 和一只股票。2025-09-30 仅发现压缩包，尚未恢复 |
| 数据质量 | [逐标的抽查](research-plan/nas_samples.csv)确认 NAS 有成分股逐笔。六个抽样日新版每个标的有两条空时间戳记录。仅在核对时排除后，54 组三表关键字段摘要与旧版一致 | 不能据此批量删行或混拼两版。2024-01-02 两版 159915 均缺 2,652 个委托引用。现有股票腿仍按快照撮合 |
| 引擎与复验 | [跨日复验与 ARR](backtest_review/CROSSDAY.md)核对 8 个历史账户和 28 条日结。修复延迟撤单后漏重挂、探针定量前视和校准缓存隔离 | 未用 ARR 硬淘汰 ETF。原 `replay_etf.py` 仅核上午。10 ms 为抽样逐笔时间粒度，同时间戳排序及毫秒级延迟属于模拟假设 |
| 因子系统 | [审查](backtest_review/MINING_REVIEW.md)发现旧评估可用评估标签重选方向或动作。新 [taskbench 入口](taskbench/MINING.md)增加时间门禁、冻结、逐任务核对与共享账本。[逐笔搜索](taskbench/FIFO_SELECTION.md)按角色得到 9 个成交预测及 6 个挂单过滤候选 | 479 个历史编号含 466 个原式、3 个复原、10 个参照。新候选另记。旧入口和跨机器锁未完全统一，历史 AUC 不用于交易放行 |

### 哪些结果可以相信

- **账户样本**。7–8 月 44 日中 32 日通过输入验收，8 日缺委托引用，4 日成分股停牌。两批基准分别是 [10 日 residual](backtest_review/BUDGET.md) 和 [22 日 base](backtest_review/PHASES.md)。共 8 段独立起账，每段 1,000 万元、每轮 100 万份、双向 1 bp 门槛。仅合计计数，14 天发生 256 轮开仓，其中 81 轮溢价、175 轮折价，255 次申赎受理。7 月 31 日和 8 月 4 日合计占 99 轮。受理后仍可能有未卖完的库存或未结款。
- **账户结果**。22 天六段原规则合计 +618,919.14 元，其中 12 个无新增开仓日贡献 +527,248.61 元。动态组相对原规则多 64,296.26 元，新增回合少 104,409.78 元，旧库存多 218,500 元，其余为公告及替代款差异。去掉最佳段后少 57,447.26 元，最差日也恶化。分段账面损益包含估值，不能年化或据此晋级。详见[核对汇总](research-plan/reconciled.json)。
- **执行研究**。[百万份卖出](taskbench/EXECUTION_VALUE.md)在 10 bp 额外库存成本假设下，基础模型比立即卖出改善 0.0846 bp，约 88% 来自等待。未完成任务次数下降，独立任务合计剩余份额却增加 1,312,269 份。保留纯等待对照，不接入正式交易。
- **预测研究**。30–300 秒是用户的交易频率尺度。历史两批 8 月同一时段相邻开仓中位间隔为 87 秒和 168 秒，不能直接当成持仓期。[32 日实验](taskbench/PREMIUM.md)中，8 月 6,171 个有效 60 秒网格样本并非独立开仓机会。相对价格基准，完整模型均方误差下降 2.47%，跳过前 6 秒重新拟合后反而上升 0.93%。7–8 月已反复研究，未取得独立账户收益证据。

### 下一位接手者按此顺序做

1. **首项交付为逐轮损益明细**。先用 [7 月 21 日动态组](backtest_review/phase_1217/daily.csv)作核对样例。新回合 +31,327.95 元、旧库存 +430.50 元、旧现金差额公告 −17,154.20 元、旧替代款 −287,698.50 元，合计 −273,094.25 元。沿 [每日归因](backtest_review/crossday.py) 和 [账户回放](backtest_review/phase_run.py) 追到原交易，按区间、账户、开仓日、arb_id、cr_id、settlement_id 关联。现有日表不足时从 NAS 原报告取明细或用原参数限额重跑，不凭日合计倒推。先复核该日，再覆盖 8 段。逐日和逐段无未解释差额，不能唯一归属或仍待公告的金额单列，不能回填训练。
2. **补齐机会及拒绝原因**。复用 [monitor](arbbench/monitor.py) 与 [Signals](backtest_review/phase_policy.py)。在账户忙闲、资金和风控筛选前记录双方向可执行净价差、可见深度、替代敞口、缺口和报价年龄。合并持续超阈值事件，保留原始更新。加记录后基准成交和日结应不变。未交易机会仅能另做反事实模拟。
3. **扩充经过验收的样本**。先验 2026 年 1–6 月的 116 个结构候选日，再处理 2025、2024 年。逐日核对交易时钟、订单引用、数量守恒、当日 PCF、全篮快照和停牌。按连续区间登记，确认样本角色后再使用。现有研究入口只允许 7–8 月训练，不能直接把历史日期塞进既有实验或跨越封存边界。9 月仅作验证，核查历史接触及现有锁。10 月继续封存。预热、标签、缓存与退补尾部同样受限。
4. **只检验一个开仓假设**。在方向和开仓净价差相近的机会里，检验事前可见的待代买卖敞口比例能否识别后续大额损耗。先冻结规则，再全路径重跑，报告交易成本、未结估值、最差日、回撤和剔除最佳段后的增量。若改善依赖单日或未结估值，保留观察。暂缓大规模 GP、159919 跨市场和有底仓并行。

### 如何验证交接

从仓库根目录执行。离线核对使用项目内的 CSV 和三份 [NAS 轻量凭据](research-plan/receipts/)，无需 NAS 权限。Windows 研究环境为 Python 3.12，单测使用已安装的 ETFbacktest 与 hft-autofactor 依赖。

```powershell
$py = '.venv/Scripts/python.exe'
& $py -B -X utf8 research-plan/reconcile.py
& $py -B -X utf8 research-plan/nas_report.py
$env:PYTHONPATH="$PWD;$PWD\ETFbacktest\src;$PWD\ETFbacktest;$PWD\ETFbacktest\tools;$PWD\ETFbacktest\tests;$PWD\hft-autofactor\python;$PWD\hft-autofactor\python\tests"
$env:NUMBA_NUM_THREADS='1'
$env:POLARS_MAX_THREADS='2'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$cases = Get-Content research-plan/regression_1217.txt
& $py -B -X utf8 -m pytest -p no:cacheprovider -q -rs --tb=short @cases
```

本机与干净检出各通过 502 项和 43 个子测试，另有 2 项分别因缺少真实深市日样本、单标的拆分行情而跳过。[测试清单](research-plan/regression_1217.txt)覆盖此批研究、ARR、申赎和 GP。在两种 Git 换行设置下离线重建的三张 CSV 与原表字节一致，两份 JSON 内容一致。交接时未重跑全量行情。

**复核完整实验须恢复对应报告。** 原始行情、密钥、环境、编译缓存、独立访问日志与本机 `outputs/` 不入库。以下编号位于 NAS 用户工作区 `outputs/<编号>/`。按 [远程流程](ETFbacktest/docs/REMOTE_WORKFLOW.md) 用 `pull-report` 恢复至本机同名目录，不要替换报告内路径或重写其字节。原工作树基线为 `819462b`，本次提交包含后续改动。旧报告按各自运行清单核对。

| 范围 | 归档编号 |
|---|---|
| 数据准入、预算与扣量 | `admit_7d8c26774b8a`、`budget_4fbc79d9636a`、`debit_caf6b9cbf57d` |
| 六段账户、复核与股票拆单 | `phase_f129592f0d5a`、`recheck_8f59fed85942`、`sizing_cc10957e3406` |
| 冻结、选拔与后续复核 | `mining_1295a8be1b01`、`select_bbc53afb9eb9`、`confirm_bc642a8c1979` |
| 双规模执行、纯等待对照 | `pairedexec_15391a66444a`、`waitaudit_2f156720fe0e` |
| 溢价预测、跳过最初 6 秒 | `premflow_56312c85a280`、`premdelay_c34816f8d5c5` |

重实验沿用 [AGENTS.md](AGENTS.md)。Windows 仅开发与小表复核，派发使用 `ETFbacktest/tools/remote_run.ps1` 的 sync 和 run，独立运行目录，3/4 GiB、400% CPU、nice 19、ionice 3。原始 NAS 只读，环境与缓存留服务器 SSD，不向内存盘写大文件。

---

## 历史交接 · 2026-12-15

下文保留历史上下文。旧机器路径、任务顺序和旧成绩不覆盖上面的当前状态。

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

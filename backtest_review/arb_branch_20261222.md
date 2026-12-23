# ETF 套利研究分支审阅与复验建议

2026-12-22 ｜ [研究分支固定版本][research] · [同仓库 main][main] · [24 行资金情景对账表](arb_branch_20261222.csv)

**保留历史研究，另建正式复验结果。** 如果任务是解释旧图表，现有源码和汇总已够追溯。如果任务是判断能否按相同规则交易、能承载多少资金，应从可见信息重新生成候选，用主线的订单和交收账本验证，再按全组合资金竞争重放。直接跑示例策略无法回答这个问题。

## 一、先确定比较对象

| 版本 | 核对结果 | 对复验的含义 |
|---|---|---|
| YSZN-Ainvest/ETFbacktest 的 main，`a3ef826b`，12 月 18 日 | 已有 `hft-bt arb`、ETF 及股票撮合、现金替代、跨日账本和合成测试 | 可用作逐单、逐笔、逐项交收的基线 |
| 同仓库 research/etf-arbitrage-20261222，`a91e1e77`，12 月 22 日 | 从上述 main 直接增加 1 个提交，449 个文件变动。新增沪市逐笔归一化、场内时段处理、文档、19 组实验和回放测试 | 两端 `src/hft_platform/arb` 的 Git 树均为 `e21603b6bc6ce7601494ecdcb94f6e074635b59a`。单标的公共依赖有变化 |
| 本工作区 HFT-factor-backtest 的 main，`645a6a0`，12 月 21 日 | 相对上述公开主线，套利包增设 [settlement_rules.py](../ETFbacktest/src/hft_platform/arb/settlement_rules.py)，runner 提取开盘确认入口。另有 [rules_benchmark.py](rules_benchmark.py) 和 [exposure_gate.py](exposure_gate.py) | 可复用单市场代买模拟、FIFO 分配、精度诊断及风控试验。标准 runner 不自动生成这些确认，跨市场实际退补仍需独立输入 |

分支晚提交不能证明实验跑过主线。12 月 19 日 [tick_arb.py][tick] 第 98–100 行把 bundle 放在模块搜索路径首位，只取其 `exchanges` 和 `fast_engine` 的盘口函数。该包内没有 `arb/`，快照里的 `fast_engine` 与研究分支根目录有差异，差异集中在做市策略循环，未改上述取用的盘口函数。12 月 20 日 [portfolio.py][capital] 直接读窗口并做资金模拟。改变根目录的引擎、切换分支、重新渲染 HTML 都不会把这条路径改为主线撮合。

## 二、19 组实验与产物链

下表目录均相对 [experiments/][exp]，日期表示研发日。脚本、配置、模板随 Git 发布。原生成件位于 NAS 的 `/mnt/nas/bdeng/hft/experiments/<目录>/`。核对了各组目录和关键小表，未复制原始行情。表中“沿用”限于原口径的描述和排错。

| 目录 | 核心入口与工作 | 主要产物及处置 |
|---|---|---|
| 20261215_pcf_cash | `bundle/pcf_exp.py` 将 T 日预估与下一有效 PCF 披露的 T 日实际现金对齐，校验单位、价格、除权 | `out/etf_day.parquet`、价格缓存、`summary.json`。沿用核对，保留披露时间 |
| 20261216_arb_cost | `arb_exp.py`、`arb_exp2.py` 和汇总脚本，以 3 秒快照比较整篮、逐股替代和成本 | `arb_etf_day*.parquet`、`out/v2/`。早期次日开盘定价仅作情景 |
| 20261216_tick_arb | `tick_arb.py` 从 512100.SH、159845.SZ 两只起步，以订单和成交重建簿、快照核验 | `audit/rows/series/timing`。用于回放回归 |
| 20261217_tick_arb_all | 同类引擎扩到全市场，共享股票簿、按 ETF 聚合 | 每日审计、明细、时序。避开已淘汰的负价结果 |
| 20261217_arb_windows | `tick_arb.py`、`analysis/windows.py` 将连续正值聚成窗口 | `episodes/traj/hist`、HTML。含事后 dC 的窗口只作参照 |
| 20261217_depth_exp | `depth_exp.py` 估计一篮子要吃几档及价格笼子覆盖 | `etf_*.parquet`、`stock_*.parquet`。可用于深度测试 |
| 20261217_arb_windows_v2 | `tick_arb.py`、`windows2.py` 分离盘中与结算，修正费用、净值单位、缺量处理 | `episodes/traj/hist`、HTML。保留为旧口径分界 |
| 20261217_broker_1s | `broker.py` 读取 v2 盘中信号，比较 1 秒延迟、重试和串行 | `out/rows`、`analysis/out/summary.csv`、HTML。成交结论需复验 |
| 20261218_dc_offsets | 由 broker、PCF、v2 合并，分析日内相反方向能否抵消 | `panel.parquet`、`events.parquet`、`daily.csv`。保留描述 |
| 20261218_dc_products | `attrib.py/basket.py/funds.py` 归因篮子偏离与产品差异 | `basket_day.parquet`、`category.csv`。两段分组不用于历史开仓 |
| 20261218_dc_peers | `features.py/peers.py` 做同指数产品比较 | `pairs.csv`、`controls.csv`、HTML。保留描述 |
| 20261218_nav_index | `load/panel/clean/dividend` 等脚本对齐 NAV、指数、分红 | `bars.parquet`、`final.parquet`。历史标签与决策特征分开 |
| 20261218_implied_dc | `minute.py`、`exp3_build.py`、`exp3_stats.py` 比较指数与篮子时差 | `idx1m`、`exp3_lag_by_index.csv`、`exp3_points.parquet`。重建训练参数和可见样本 |
| 20261218_arb_implied | `tick_arb.py → summary.py → analysis/report.py` 引入分钟 implied dC | `rows/eps/impm/summary`。保留机制对照 |
| 20261219_arb_classes | 以过去现金偏差分组，implied 仅否决已有信号 | 同类产物。真实 dC 触发组是前视参照 |
| 20261219_arb_latency | 加入行情与下单延迟，对比最优档与逐档 | `summary`、HTML。按相同延迟重新验证 |
| 20261219_arb_cells | 逐档信号按阈值、历史偏差、开窗净收益和事后时长分格 | `rows/eps` 供下游使用，`summary/events.parquet`、`cells.csv`、`by_thr.csv` 作统计 |
| 20261220_arb_capital | `portfolio.py` 跨 ETF 抢资金，`cross_check.py` 固定成交敏感性，`redemption_t0.py` 重新选单 | `net10/net20/net100/net20_sh_t0` 下的逐笔、日表、策略表。正式收益与容量优先重验 |
| 20261221_etf_recovery | `events.py/recovery.py` 回到原始事件，研究真实吃尽及策略时点模拟清空，另有 120 秒样本 | `out/days/`、`out/probes.parquet`、`curves.csv`。保留真实事件统计，策略探针随新成交重取 |

**直接依赖与实验沿革要分开。** 最终资金脚本读取 cells 的每日 `rows/day_*.parquet` 和 `eps/ep_*.parquet`，再连接 PCF、价格、历史偏差和 implied 的样本键。它不从 `cells.csv` 或已筛选的 `summary/events.parquet` 选单。改资金规则可在固定候选上做差分，无须先跑完 19 组。改行情、时钟或候选资格时，旧窗口已经丢失部分机会，需要从上游重建。

## 三、实际回测口径

1. 令 V 为上一日每申赎单位净值，N 为最小份数。实际 dC 为（实际现金差额 − 预估现金差额）÷ V × 10,000，单位 bp。分钟 implied dC 用调整指数变动和除息后的 V，减固定替代、对齐时点的篮子市值与预估现金，再除以 V 转 bp。
2. [ECI 配置][eci] 实际为股票 15 档、ETF 20 档，脚本裸用的股票默认值是 10。50 ms 一格，决策 g 看 g−50 ms 的盘口，第一腿取 g+50 ms，第二腿从首腿后 1 秒起依次尝试 2、3、5、10、30、60 秒，不跨午休。费用用 `inst_mid`，包括股票、ETF、申赎、基金端和部分资金成本。
3. 当逐档净收益 x 大于零，同时申购满足 x−implied > 阈值或赎回满足 x+implied > 阈值，取连续窗口首点。历史绝对 dC 每天封顶 30 bp，先移一日，滚动 20 个有效观测、最少 10 个。资金实验只取均值低于 5 bp 的两类，阈值 +5/+10 各配五个开窗大小区间及不限，共 12 个独立账户。窗口长度和峰值不可作开仓输入。
4. 每个账户起始 1,000 万，按开盘权益限制总占用 90%、单单位 50%，net20 限制单 ETF 当日申赎净额绝对值 20%。PCF 额度和同 ETF 在途互斥另算。同一格按开窗净收益降序选单。脚本裸跑的 `NET_MAX` 默认 1.0，作业显式设置 0.2 才是 net20。
5. 资金收益按 V ×（成交净 bp ∓ 真实 dC）÷ 10,000 计。到末次尝试仍无法定价的记录以 −50 bp 再调 dC。净额、在途和滞留状态按日重置，权益逐日滚动。[沪市修正][t0]把符合条件的跨市赎回替代款按逐股折价率留存，模拟第二腿完成时释放其余部分。其时点属于假设。原 `report/arb_capital.html` 仍是旧场景。

## 四、NAS 汇总交叉核对

原研究的资金样本为 2026-01-12 至 10-30，排除 07-01 至 07-10 共 8 个交易日后计 185 天。以下只核对已发布研究及存量汇总，不将其视为当前工作区独立验证。没有打开 10 月逐日原始数据或单独计算留出期指标。

| implied +10、开窗大小不限 | net20 | net20_sh_t0 |
|---|---:|---:|
| 进入资金分配的候选 | 170,834 | 170,834 |
| 接受轮次 / 赎回轮次 | 8,188 / 1,903 | 8,769 / 2,051 |
| 资金不足跳过 / 单 ETF 净额跳过 | 25,120 / 129,227 | 14,165 / 139,812 |
| 未定价轮次 | 50 | 54 |
| 日均收盘滞留 | 511.59 万 | 393.84 万 |
| 交易金额加权净收益 | 8.3124 bp | 8.2792 bp |
| 模拟净利润 | 548.51 万 | 593.19 万 |
| 最大回撤 / Sharpe | −2.52% / 9.02 | −2.89% / 8.81 |

两套情景分别有 12 行。逐行核对 `strategies.csv` 与 `net20_sh_t0/comparison.csv` 的轮次、净利润及 bp，并核验候选数等于接受数加五类跳过数。24 行均对平。旧成交清单静态改规则后日均滞留为 355.38 万，重新竞争资金后为 393.84 万。重新回放多 581 轮、多 44.68 万元，单位收益略降，回撤扩大。不能把释放的现金直接计成利润。CSV 的 `trades` 为模拟轮次，`pnl_wan` 为万元，`max_dd` 为小数比例，`daily_resid_yuan` 为元。

另有三项交叉证据。

- **全市场机会与资金组合差别很大。** cells 的 `summary/by_thr.csv` 中 +10 组有 182,308 轮已完成记录，每轮等权平均 +2.34 bp，按各自 V 换算后的合计却是 −1,349.60 万。资金组另有低偏差筛选、申赎限额、资金竞争和失败计价。三个数字对应不同分母，不能串成同一条收益曲线。
- **真实 dC 不能替代基金实际代买卖价格。** [原交收复核][cash]给出的旧 net20 固定成交敏感性中，跨市名义额占 41.89%，若仅该部分额外损失 10 bp，548.51 万变为 272.06 万。此数不能直接套到修正版或新引擎。
- **重复吃单有约束。** [恢复实验][recovery]从 8,769 轮扣除 54 轮未定价、10 轮窗口不足和 4 轮引用异常，匹配 8,701 个探针。首笔 0.2 个单位足以清空最优档的 1,992 例中，100 ms 后同价或更优新增量足够第二笔的仅 18 例。该条件统计不能直接充当所有订单的成交概率。

## 五、主线能复用什么，还缺什么

两套方法都使用 PCF、可见盘口和深度、申购与赎回双方向、成本、延迟、资金限制。关键差异是每次成交如何形成，以及多笔交易如何共享资源。

| 环节 | cells + capital | 同库 main 的标准 `hft-bt arb` |
|---|---|---|
| 输入与回放 | 每日 INFO/COMPONENT、沪深逐笔、指数与分红，按时点采样 | [准备工具][prepare]用年表 PCF、篮子快照和可选逐笔；[feed][feed] 对指定标的启用 L3，其余用 L2。L3 报价视图取十档，需对齐研究的 15/20 档 |
| 决策 | 50 ms 网格首个正点，纳入 implied 否决和历史偏差过滤 | [InstantArbStrategy][strategy] 随行情更新可执行估值，默认双向 10 bp、滑移上限参数 2 跳。没有同款 implied 否决和开窗状态机 |
| 订单与时间 | 直接查到达格和之后多个时点的整腿可成交金额 | [ArbSession][engine] 分订单到达、成交回报和申赎回报，支持部分成交、失败退出和追单。默认行情、入场、回报、申赎延迟分别为 1、2、2、5 ms，不能直接对比 |
| 流动性 | 不持久扣减己方成交对后续历史快照的影响 | [HybridMatcher][matcher] 有 L2 扫单、排队、L3 FIFO 和冲击参数。默认冲击半衰期为零，仍要专测同 ID、同价反复吃单 |
| 费用与替代 | 默认研究情景含 ETF 佣金 0.5 bp、ETF 经手 0.4 bp、申赎 1 bp 等。申购可选替代分子看本市场缺量转替代，分母用 N × ETF 前收或回退值 | [FeeSchedule][fees] 默认 ETF 佣金 0.6 bp、申赎费率为零。[CR][cr] 默认范围 all、分母 NAV，支持 local 与 basket_reference。产品前收分母、逐股折价率和代买费用须另对 |
| 共享资金 | 多 ETF 共用权益、单产品净额、四种 PCF 数量上限及账户上限 | [runner][runner] 一次一个 ETF 及其篮子，可多日。单独跑多只再求和会重复使用本金；需补组合级资金、交易排序、额度和共享股票深度 |
| 交收与输出 | 当日实际 dC 计损益，残余资金次日重置 | 跟踪冻结、公告、确认、支付、残仓与待结算。跨市默认 2 个交易日，预付在日终结算路径入账。仅改为 0 天也无法表达第二腿成交后立即可用 |

**沪市路径已复现不兼容。** 在研究分支上，用 [test_sse.py][sse] 的 `raw_day()`，经 `normalize_sse` 和 `history` 得到同一组 600000.SH 合成事件。调用 `build_l3_market_events(h, exchange="SSE", session=sess)` 返回 8 个事件，调用 `list(_l3_events(h,"600000.SH",lambda *x:0,False,True,[],None))` 抛出 `ValueError: Invalid execution 2`。沪市连续撮合归一化后允许只引用被动单，篮子 [feed 第 322 行][feed] 和 [matcher 第 292 行][matcher] 构造历史簿时沿用深市默认值。原始加载还会校验重复序号与订单引用。应同时处理证券代码别名、归一化、同时间戳次序、时段、行情簿及撮合簿。这个失败限定在所测沪市 L3 路径，不能外推到所有 L2 订单，也不代表原实验的独立重建失败。

## 六、最影响复验的四处信息边界

1. **校准跨期。** [exp3_stats.py][lag] 第 11–26 行汇总目录内所有日期，按指数选取分钟变化均方最小的 lag。上游说明覆盖至 12 月 11 日，脚本没有训练截止日。该映射会影响早期信号，不能直接用于当前时间锁。需只用当时可得的训练数据估计，训练期内若报告模拟成绩则滚动或分段前推。
2. **事后样本选择。** [exp3_build.py][clean] 第 15、58 行用实际 dC、收盘缺失及分钟完整性构造样本。[tick_arb.py][tick] 第 1094–1106、1193–1213、1237–1239 行还依赖全天盘口审计、下一日净值异常、末分钟与日收盘一致性。[portfolio.py][capital] 第 145–152、193 行把这些样本键用于准入。历史均值虽然做了 shift，仍不能抵消当日筛选。应盘前建池，盘中按当时可见数据暂停，事后质量标志保留作分层分析。
3. **首腿失败与资金排序。** 第 169 行先按 `room > 0 & efill` 去掉到达时不可完整买入的候选，第 209 行才按决策时间分配资金。这会遗漏失败尝试、部分成交及期间被占用的资金。第二腿按时间顺序取最早可定价点，并未从未来挑最高收益，但没有模拟多次部分成交的库存路径。cells 汇总又排除了未完成轮次，资金脚本则给惩罚价。三个分母要分别保留。
4. **资金可见时间。** 第 104、107、222 行用实际 dC 算当日损益并滚入次日权益。真实公告和资金可用需按时间落账。第 1000–1008、1108–1121 行中，分钟 implied 以 bar 结束点更新，盘口另延迟一格。应单测分钟发布延迟、首分钟和午休。快照审计允许 ±3 秒内五档匹配，只能说明重建质量，不能证明 50 ms 时点完全准确。

## 七、建议的验证顺序

| 顺序 | 做法 | 验收与产物 |
|---|---|---|
| 1　冻结与对齐 | 原始汇总只读，固定版本、PCF 可见时间、标的映射、费率、档位、延迟、资金规则。沪深各取有覆盖的交易日，先做合成回归，再核对逐笔 | 对齐 BBO、成交笔数和量、可执行深度、同时间戳顺序和申赎单位。沪市问题未闭合前分市场报告 |
| 2　固定旧候选诊断 | 只用允许日期的原窗口首点作对照，复刻阈值、1 秒退出与后续重试，逐步替换订单、费用、交收。旧样本只用来归因 | 按交易日、ETF、方向、信号、决策时间配对。列出未到达、拒单、部分成交、申赎拒绝、未平仓及成本差异。不要只喂旧成交清单 |
| 3　全时段重生候选 | 在 7–8 月训练范围内重建可见池和 lag，去掉事后准入。先跑单 ETF，加入逐笔成交和库存、现金占用，再将同一批机会放入共享资金账户 | 对比新增与消失的机会，逐日核对 `orders/trades/cr_events/round_trips/cash_ledger/cash_attribution/equity_curve`，核查残仓、退补、不可用资金，逐项解释差额 |
| 4　冻结后验证 | 9 月只作基准；10 月继续封存。已有研究用过 10 月和更晚信息，沿用其筛选与参数时不能再宣称 10 月是完全独立的样本外检验 | 输出新版本净值、回撤、收益构成、拒单、容量、已确认与估值部分。若需严格独立证据，另预留未参与研究的新时期 |

主线的 `research_checks_passed` 会检查未结清、资金缺口、未归因、条款异常和估值问题等。标准年化还要求连续、至少 252 个交易日等条件。无法确认的替代款应单列估值和敏感性；旧报告按 185 日、244 天年化得到的 Sharpe 不应直接当作主线验收指标。

**资源约束。** NAS 存量 `20261219_arb_cells/out/timing/20260803.json` 显示 4,530 只股票，读入后 RSS 50.3 GB，共享数组 314.3 GB。原脚本使用匿名共享映射、按机器核数派工，且 `--days` 仍会加载跨期全局表。直接减少 worker 无法解决内存和日期隔离。后续先裁剪输入与日期，流式分块处理，在独立输出目录通过 `tools/remote_run.ps1 -Action sync` 和 `-Action run` 限额执行。遵守 3G/4G、400% CPU、SSD 临时目录和缓存。原 ECI YAML 只作参数档案。

## 八、审阅证据与范围

- 使用 `git ls-remote`、`git merge-base`、`git diff`、`git rev-parse` 和 `git show` 核对远端、继承关系及关键代码。只读核对 NAS 目录、汇总 CSV 和一份训练日计时 JSON。cells 的 `tick_arb.py`、`fast_engine.py`、`exchanges.py` 及 capital 的 `portfolio.py`、`redemption_t0.py` 的 SHA-256 均与 Git 文件一致。这证明当前留存源码一致，无法单独证明历史运行环境或全部输出可复现。
- 通过 `git archive` 隔离源码，Python 3.11、hftbacktest 2.4.4、NumPy 2.x（低于 2.3），执行 `python -m pytest -q tests/test_arb*.py`，研究分支追加 `tests/test_sse.py`。同仓 main 82 通过，研究分支 92 通过，本地 main 97 通过、1 个需本地 PCF 数据的用例跳过。独立沪市复现见第五节。
- 本次没有做真实行情回放、批量回测或真实交收确认。未修改引擎、旧报告或远端目录。所有业绩数字只表示模型输出。

[research]: https://github.com/YSZN-Ainvest/ETFbacktest/tree/a91e1e777f9a69a8e940d60b870846bc3fd31e52
[main]: https://github.com/YSZN-Ainvest/ETFbacktest/tree/a3ef826bb362a1eb695cb47572d27c3fd30657d4
[exp]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a91e1e777f9a69a8e940d60b870846bc3fd31e52/experiments/README.md
[tick]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a91e1e777f9a69a8e940d60b870846bc3fd31e52/experiments/20261219_arb_cells/bundle/tick_arb.py#L98
[eci]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a91e1e777f9a69a8e940d60b870846bc3fd31e52/experiments/20261219_arb_cells/eci/job_a.yaml#L16-L23
[capital]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a91e1e777f9a69a8e940d60b870846bc3fd31e52/experiments/20261220_arb_capital/bundle/portfolio.py#L142-L225
[t0]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a91e1e777f9a69a8e940d60b870846bc3fd31e52/experiments/20261220_arb_capital/analysis/redemption_t0.py#L20-L41
[cash]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a91e1e777f9a69a8e940d60b870846bc3fd31e52/docs/09-ETF申赎补券与交收.md
[recovery]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a91e1e777f9a69a8e940d60b870846bc3fd31e52/experiments/20261221_etf_recovery/README.md
[lag]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a91e1e777f9a69a8e940d60b870846bc3fd31e52/experiments/20261218_implied_dc/analysis/exp3_stats.py#L11-L26
[clean]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a91e1e777f9a69a8e940d60b870846bc3fd31e52/experiments/20261218_implied_dc/analysis/exp3_build.py#L15-L58
[prepare]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a3ef826bb362a1eb695cb47572d27c3fd30657d4/tools/prepare_arb_basket.py#L63
[feed]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a3ef826bb362a1eb695cb47572d27c3fd30657d4/src/hft_platform/arb/feed.py#L278-L345
[matcher]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a3ef826bb362a1eb695cb47572d27c3fd30657d4/src/hft_platform/arb/matcher.py#L286-L307
[runner]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a3ef826bb362a1eb695cb47572d27c3fd30657d4/src/hft_platform/arb/runner.py#L342
[strategy]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a3ef826bb362a1eb695cb47572d27c3fd30657d4/src/hft_platform/arb/strategy.py#L57
[fees]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a3ef826bb362a1eb695cb47572d27c3fd30657d4/src/hft_platform/arb/portfolio.py#L14-L23
[cr]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a3ef826bb362a1eb695cb47572d27c3fd30657d4/src/hft_platform/arb/cr_engine.py#L92-L153
[engine]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a3ef826bb362a1eb695cb47572d27c3fd30657d4/src/hft_platform/arb/engine.py#L427
[sse]: https://github.com/YSZN-Ainvest/ETFbacktest/blob/a91e1e777f9a69a8e940d60b870846bc3fd31e52/tests/test_sse.py#L19

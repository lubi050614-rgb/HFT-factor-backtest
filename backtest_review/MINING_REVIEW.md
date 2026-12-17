# ETF 因子挖掘基建审查

2026-12-17 · 基线 `819462b` 加本机已有工作树 · [复核程序](mining_review.py) · [实测输出](mining_review.json) · [上轮执行实验](PHASES.md)

**建议保留公式生成、订单回放和账户回测，暂缓扩大搜索与因子晋级。** 优先修正评估器在开发测试集上重新选交易方向的问题。其次统一日期权限、样本完整性与因子版本。历史记录支持继续研究哪些公式有区分度，尚不能证明照训练时定好的规则交易有效。没有发现能证明本轮或历史实验实际读取锁定行情的证据。

本次审查沿 [HANDOFF 第 8 节](../HANDOFF.md) 的 AlphaPROBE 路线，对照 [执行研究方案](../research-plan/EXECUTION_MINING.md)、旧池、单腿任务和 159915 账户回放。只读取代码、已有汇总和公式，运行本地合成检查。没有重新挖掘、打开原始行情、触碰日频或锁定样本、运行 Julia、改变策略或修改历史成绩。

## 一、会改变研究结论的问题

下文 GP 文件均在 [explore/gp](../hft-autofactor/python/hft_autofactor/explore/gp/) 下。P0 表示在下一轮真实搜索前应解决，P1 表示在使用结果做筛选和晋级前应解决。优先级是本次审查的判断。

### P0　开发集可以把失效信号重新翻正

[dag_ab_benchmark.py L249–293、414–449](../hft-autofactor/python/hft_autofactor/explore/gp/dag_ab_benchmark.py#L249) 在开发测试面板上重新调用同一个评分接口。传入公式值与当期标签，没有传入训练阶段确定的交易规则。报表用 OOS 描述了部分重新拟合的分数。

- **预测挂单能否成交**。[dag_retriever.py L336–355](../hft-autofactor/python/hft_autofactor/explore/gp/dag_retriever.py#L336) 取 `max(AUC, 1−AUC)`，同时用该批成交标签决定方向和校准概率。适合找正反两个方向的关联。若目标是前推，必须保留原方向，让错向的得分落到 0.5 以下。这里的成交是挂单数量大于零，部分成交也算。
- **何时挂单**。[probe_adapter.py L36–44、291–331](../hft-autofactor/python/hft_autofactor/explore/gp/probe_adapter.py#L291) 重新取每只 ETF 的 5% 和 95% 分位，利用被评估期间的结果在四个动作中挑最好。taskbench 按入选任务的平均 `delta_bp` 选规则，最终评分却按匹配后的成交质量再扣未完成惩罚。还需报告全任务平均增量，未切换动作按相对基准增量零计，避免极少数高值任务主导结论。
- **主动成交与风险**。[同文件 L224–289](../hft-autofactor/python/hft_autofactor/explore/gp/probe_adapter.py#L224) 的主动成交方向也从当前结果推断。风险按整批样本排序取前 10%，成交毒性还先限定已成交样本。可用于事后诊断，不能据此确定盘中报警线。后者需要训练阈值或预先约定的纯历史更新函数。

在临时目录生成两天、每天 100 个任务。第二天保持因子值不变，成交与收益关系完全反转。真实适配器读取合成 Parquet，走正式 A/B 聚合，替换了行情读取和公式文件加载。另做 256 次独立随机排列，固定种子 42，成交正负各半。

| 合成检验 | 现有开发集口径 | 沿用训练规则 |
|---|---:|---:|
| 关系反转，成交概率 AUC | 1.000 | 0.000 |
| 关系反转，所选挂单任务平均增量 | +4.75 bp | −4.75 bp |
| 随机信号，平均 AUC | 0.5487 | 0.4967 |
| 随机信号，所选任务平均增量 | +0.9306 bp | −0.0295 bp |

反转时训练选第 95–99 行，开发集重新选第 0–4 行。表内 bp 均为合成任务条件均值，不代表实盘收益，也不能从历史 AUC 直接扣除上述偏差。验收时固定特征和训练产物，只替换开发标签，要求决策序列的哈希保持不变，允许评分变化。

### P0　日期保护依赖调用入口，缓存不会察觉后加的锁

[普通 campaign L427–451](../hft-autofactor/python/hft_autofactor/explore/gp/orchestrator.py#L427) 先访问 schema 和训练面板。[GP 搜索 L192–212](../hft-autofactor/python/hft_autofactor/explore/gp/engine.py#L192) 核对已读日期，[load_panel L441–499](../hft-autofactor/python/hft_autofactor/ingest.py#L441) 没有统一的读取前权限检查。[A/B 入口 L223–240、345–349](../hft-autofactor/python/hft_autofactor/explore/gp/dag_ab_benchmark.py#L223) 有默认目录锁、可选附加锁和固定禁区，但固定范围只到 10 月 20 日，未实现全月封存和 7–8 月训练白名单。[适配器 L62–83、163–175](../hft-autofactor/python/hft_autofactor/explore/gp/probe_adapter.py#L62) 只在构造时读取显式传入的锁。

合成日期测试中，A/B 和显式传锁的新适配器均阻止访问。普通 campaign 到达请求被锁日期 schema 的位置，测试在实际 I/O 前拦截。锁写入前已缓存的适配器仍返回成绩。[holdout.py L69–90、118–121](../hft-autofactor/python/hft_autofactor/explore/holdout.py#L69) 的重复预约判断依赖同一评估编号和完全相同的日期列表，不能单独承担全项目防重复使用职责。以上是接口风险，不能据此认定真实行情泄漏。

**修复建议**　在列发现、数据读取、缓存命中、预热和标签尾部统一校验用途、日期与锁版本。锁变化后立即复核。跨评估编号按日期交集控制预约。7–8 月仅训练与内部筛选，9 月仅获准的基准比较，已有更严日期锁优先，10 月全封存。列在日历里也要核对实验角色。[microbench 的旧 TRAIN](../microbench/protocol.py#L10) 属于历史 9 月实验，[taskbench](../taskbench/tasks.py#L147) 调用 legacy 日历，[arbbench.panel](../arbbench/protocol.py#L13) 又覆盖多个月份。不能直接沿用这些默认值开始新搜索。

### P1　内部选拔用盘口变化近似成交，正式打分又换回逐笔任务

[engine.py L158–181、369–397](../hft-autofactor/python/hft_autofactor/explore/gp/engine.py#L158) 遇到训练专用探针时，内部验证主动改用代理指标。这样保护了训练接口的权限。代价是 [买一或卖一数量减半](../hft-autofactor/python/hft_autofactor/explore/gp/dag_retriever.py#L319) 也可代表成交，撤单、方向、排队位置和订单大小均可能改变真实结果。角色分支不要求原 IC 保留率和参数平台检验。合成反例中代理 AUC 为 0.838，方向一致性通过，冻结方向的逐笔任务标签 AUC 为 0。

建议内部验证单独拿获准分区和相同执行配置，只支持对冻结规则打分。缺逐笔探针时标记为代理研究，单独列榜。不要为消除此问题把验证日加进训练白名单。

### P1　通过研究评审、通过因果检查和通过交易验证被混在一起

[orchestrator.py L216–310、577–589](../hft-autofactor/python/hft_autofactor/explore/gp/orchestrator.py#L216) 默认关闭自动筛查。开启后，筛查失败的公式仍会返回给后续轮次。[memory.py L194–216](../hft-autofactor/python/hft_autofactor/explore/gp/memory.py#L194) 继续登记。模拟因果失败后，实际返回 1 个 admitted、1 个可复用原型、0 个 veto。该状态代表研究收录，不能解释成可交易。

还有一条独立路径。普通评审可以把公式简化成另一个合法表达式，程序保留原式字段，但仍把旧验证分数挂到新条目。实测将 `oir` 换成 `wdi`，令二者在合成样本上完全相反，保存的旧 IC 仍为 +1，新公式与目标相关为 −1。确定性 A/B 评审未提出这种替换，不能把此问题归因给全部历史结果。

建议让每条成绩绑定最终表达式、编译源码、输入与配置版本。表达式改变就清空旧成绩并重验。因果失败直接隔离，禁止成为下一轮父节点。不要简单打开 `auto_screen`，因为 [L251–261](../hft-autofactor/python/hft_autofactor/explore/gp/orchestrator.py#L251) 会处理除末尾留出外的开发日期，可能提前接触本应最后才打开的开发测试段。

### P1　缺分区、重复任务和过期缓存可能静默改变样本

[probe_adapter.py L95–156](../hft-autofactor/python/hft_autofactor/explore/gp/probe_adapter.py#L95) 缺文件时跳过，多对一连接只保护右侧唯一性，数量下限是全局的。两天合成数据缺一天、另一日重复一条任务，仍得到 101 行评分，只有 100 个唯一任务。[runner.py L165–199](../hft-autofactor/python/hft_autofactor/explore/runner.py#L165) 默认按名称和日期复用分区，放入同名但完全不同列的文件会直接返回 skipped。自动筛查显式覆盖写，不受该跳过分支影响。

建议逐日逐标的检查计划与实到清单。taskbench 使用日期、标的、任务、执行配置唯一键，microbench 另含方向。保留无效、未成交、无法定价和因子缺失的分母及原因。复用前核验公式、分区哈希、费用、延迟、数量和时间约定。跨机器存仓库相对路径加摘要，拒绝悄悄换源。

## 二、哪些基础值得保留

| 环节 | 已有能力 | 实际边界 |
|---|---|---|
| [标签](../hft-autofactor/cpp/src/labels.cpp#L61)与[面板](../hft-autofactor/python/hft_autofactor/explore/gp/fitness.py#L42) | 按标的取达到目标时长的首个快照，预判午休与收盘；按日和标的分组，保留格点再排除坏行 | 预测中间价、排队能否成交、账户能否赚钱是三个不同问题。缺报后实际标签结束时间还需检查 |
| [公式搜索](../hft-autofactor/python/hft_autofactor/explore/gp/engine.py#L146) | 有类型、复杂度、重复度、候选档案和训练评分 | [CLI](../hft-autofactor/python/hft_autofactor/explore/gp/cli.py#L124) 默认预测型。角色 GP、DAG 和外部探针需明确配置。[PySR](../hft-autofactor/python/hft_autofactor/explore/gp/pysr_search.py#L142) 默认用收益目标，后续按 IC 选拔，未接入相同 FIFO 目标 |
| [DAG 检索](../hft-autofactor/python/hft_autofactor/explore/gp/dag_retriever.py#L490) | 用训练质量、谱系深度、检索次数、表达式和动作相似度、后代改进选择父公式。换分区[清空当前角色旧分数再算](../hft-autofactor/python/hft_autofactor/explore/gp/orchestrator.py#L338) | 后验权重用于抽取父公式。它不表示未来盈利概率。旧池、单次研究记忆和已上线策略各自独立 |
| [试验账本](../hft-autofactor/python/hft_autofactor/eval/gating.py#L387)与[筛查](../hft-autofactor/python/hft_autofactor/explore/screen.py#L679) | 有多重比较控制与开发集访问记录。A/B 每臂独立落盘，三臂搜索完成后才读开发测试集 | [有效试验数](../hft-autofactor/python/hft_autofactor/explore/gp/fitness.py#L314) 每轮至多抽 128 个向量和 2,048 个位置再估相关维度，各轮相加。用途是描述多样性；角色 A/B 的收录数不等价于通过显著性门槛的数目 |
| [microbench](../microbench/evaluate.py#L142) 与 [taskbench](../taskbench/scores.py#L93) | 前者从训练期冻结方向和阈值，后者从训练期选择挂单策略与简单对照，已有可复用实现 | 单腿费用、部分成交、等候和补单口径各不相同。不能将适配器的问题推断为所有单腿实验都有同样缺陷 |
| [账户层](phase_policy.py#L101) | 按本地行情事件生成机会，叠加可见深度、费用、资金和账户约束 | 挂单得分没有自动接入套利账户。3 秒快照与至少间隔 15 秒的[探针](../microbench/execution.py#L137)不能直接按相等时间戳套到每个套利事件上 |

### 历史池和新搜索究竟提供了什么

- [历史池审计](factor_audit.py) 的 479 条历史记录含 466 条原库、3 条复原、10 条参照。469 个非参照候选里，408 个相对匹配对照的挂单增量大于零，只有 2 个挂单得分本身大于零，主动成交得分大于零的有 0 个。统计为旧版每请求的分数符号，没有显著性含义。改善亏损也可能产生正增量。
- [观察名单](../microbench/diagnostics.py#L116) 同时使用前后两段的成交质量与笔数。剔除参照后 167 个，再按[训练期相似度](../validation/freeze.py#L65)选出普通组 120 个、IOPV 组 10 个。130 个中有 63 个用盘口不平衡 `oir`，52 个用五档买盘深度，37 个用 15 秒订单流，类别可交叠。[换标的复核](../validation/REPORT.md) 也明确披露共用日期。旧名单不宜用作纯 7–8 月训练中未经选择的候选全集。
- [Phase 3 历史报告](../output/alphaprobe_phase3_ab/SUMMARY.md) 是 5 只 ETF、4 天训练、1 天内部验证、2 天开发测试、2 天间隔、单种子 42、确定性评审。每臂 448 个搜索位置，不能当成 448 次独立试验。成交预测三臂新增均为 8，均达到收录上限。Softmax 的 0.614841 与 flat 的 0.589493 使用前述对称 AUC，尚不能认定 Softmax 的冻结规则有优势。
- 挂单过滤三臂新增为 0、0、1。前两臂只评了三个相同的初始公式。由第三臂四项均值乘 4 再减去初始三项之和，反推唯一[新增表达式](../output/alphaprobe_phase3_ab/maker_filter_l3_taskbench/dag_top1_cross_pair/specs/gp_maker_filter_pos_part_0.py)的条件增量约 +0.11091 bp，匹配后质量增量仅 +0.00124 bp。两项定义不同，均沿用开发期重选口径。没有对历史行情重新打分。
- 9 份记忆中共 49 条新增记录，筛查状态均为空，路径均硬编码原 Windows 盘符。按每臂归档目录定位文件，分别用 512 行连续输入、512 行带重复值与缺口的输入比对搜索树和导出的 Polars 公式。98 次计算一致，截到第 317 行的前缀也全部一致。此检查覆盖已归档的 49 份实现，未覆盖所有历史公式、全部时钟和真实行情。

## 三、与 159915 的研究接点

[22 日训练回放](PHASES.md)的六组策略共 1,280 条回合，按日期、开仓时间和方向去重只有 452 个键。不同账户状态仍可导致同键不同结果，452 也不能当作独立样本量。基准实际为 61 次溢价、99 次折价。旧 taskbench 主场景为 1 万份、1 秒挂单、2 毫秒报单，另有 159915 百万份容量场景。账户每轮 100 万份，ETF 有逐笔，成分股只有快照。当前 [arb_risk](../hft-autofactor/python/hft_autofactor/explore/gp/probe_adapter.py#L228) 主要用成交后 30 秒不利变动和未完成惩罚，未覆盖现金替代、退补、次日库存或最坏资金敞口。

**建议先做一个可证伪的小问题**。在折价赎回确认、本地已看到股票可卖的时点，能否提前识别整篮股票 5 秒内卖不完的情形？动态组 239 个任务里有 25 个超时，集中在 8 天，其中 14 个集中在 7 月 20–22 日。与拆单组有 236 个相同入场键。它们仅供设计训练诊断，不能当作全新样本或两个独立证据。暂不拿这 25 个事件调几百条公式。

1. **固定任务与基准**。原追单方式不动，先测风险排序。固定股数、可见行情、费用和超时定义。预先记录所有符合条件的任务及失效原因。若将来研究开仓，应额外记录所有被拒机会，成交回合表无法还原未参与的反事实。
2. **只预设少量有解释的特征**。先看限价内可见买盘覆盖不了的金额占比、最薄弱一只股票的缺口占比、陈旧报价的篮子权重。只关联本地到达时间不晚于决策的最新值，记录行情年龄。未来真实成交、申赎结果和公告只进标签。用简单深度规则作对照。
3. **内部检验先看稳定性**。按连续训练块顺序前推，剔除跨边界未结束的标签。给出逐日命中、漏报、误报、风险最高组超时率、概率校准及去掉最集中几天的敏感性。小样本如无法区分，结论保留为未知。不要随机打散逐笔样本。
4. **出现稳定增量后再评价动作**。对相同任务配对比较原动作与一个预先确定的调整，保留失败和未成交。再做完整账户回放，比较净权益、最差日、隔夜残仓、退补尾部与额外费用。单腿标签与账户收益不得相加。9 月仅做获准基准比较，独立检验另行签封。

## 四、修复验收与复现

| 顺序 | 最小交付 | 验收用例 |
|---|---|---|
| 1 | 全入口用途检查和动态锁检查 | 合成锁在列发现前、缓存后、不同编号预约重叠区间时均生效。禁止用真实锁定日期做测试 |
| 2 | 分开训练拟合、盲算动作和事后评分，固化方向、阈值、校准、标的、任务配置与版本 | 翻转标签不改变动作。反例的冻结 AUC 为 0，挂单条件均值 −4.75 bp。训练内方向无关得分单列 |
| 3 | 逐分区覆盖、唯一键、版本化缓存和因果拒绝状态 | 缺日、重复任务、旧源码、简化替换和前缀失败都不能静默晋级 |
| 4 | 统一角色验证、试验账本与增量报表 | 内部代理单列。初始池、新增池、合并池分开。新增为零时新增成绩为空。按角色、场景、日期块、种子保留全部尝试和失败 |
| 5 | 本地事件时钟下的任务与账户关联 | 无未来数据，拒单和残仓可追溯，复算旧基准一致后再评新动作 |

从工作区根目录在 PowerShell 运行。默认只创建临时合成数据。加 `--reports` 需本机已有的 `outputs/factor-audit/pool.csv` 和上轮轻量报告，会执行日期检查并登记汇总访问。脚本记录当前行为，正常退出代表复现完成，不能作为所有防护通过的证明。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 backtest_review/mining_review.py
.\.venv\Scripts\python.exe -B -X utf8 backtest_review/mining_review.py --reports
```

本机 `pytest -q -p no:cacheprovider` 在 `hft-autofactor/python/tests` 分两组执行。第一组为 test_dag_ab_benchmark、test_dag_phase2、test_dag_retriever、test_explore_orchestrator、test_explore_holdout、test_explore_gp，第二组为 test_explore_causality、test_explore_screen_cli、test_explore_v3_gates、test_trial_ledger_and_dev_audit、test_ic_splits_gating。实际输出末行如下，共 274 项，未复跑全套或重型实验。

```text
163 passed in 8.51s
111 passed in 15.31s
```

# ETF 高频回测、因子池与实验入口

2026-12-16 · 对照 GitHub `819462b` · [交接](HANDOFF.md) · [实验规范](AGENTS.md) · [修复验收](backtest_review/STAGES.md) · [研究路线](research-plan/ROADMAP.md)

## 1. 在这台 Windows 上继续

从本工作树根目录运行。旧工作树和旧分支都没有完整的实验模块。使用本地 Python 3.12 的 `.venv`，计算节点复用 Python 3.11 的既有环境。真实地址、用户和密钥留在用户目录下的 SSH 配置，不放到仓库。

```powershell
ssh -o BatchMode=yes etf-srv 'id -un; mountpoint /mnt/nas'
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\ETFbacktest\tools\remote_run.ps1 -Action health
.\.venv\Scripts\python.exe -B -X utf8 -m backtest_review.nas_check
```

最后一条是单日验收。每次生成独立编号，经 [派发器](ETFbacktest/tools/remote_run.ps1) 同步到服务器 SSD 的 `~/projects/ETFbacktest/.tmp_disk/<编号>/ETFbacktest`。附包补上原 sync 不含的因子 Python 模块、日期门禁和审计程序。原服务器代码、虚拟环境和历史产出不被覆盖。只有测试用单标的文件和面板会在任务结束时从临时目录清理，隔离代码目录保留。

| 环节 | 验收内容 |
|---|---|
| 连接 | 检查已知主机指纹、非交互登录、挂载点、工作目录、用户级 systemd 和虚拟环境。公开版 `etfuser` 是占位符。派发器默认按 SSH 用户解析路径，仍可传 `-RemoteRepo` 和 `-NasWorkspace`。 |
| 输入 | [验收程序](backtest_review/nas_check.py) 固定 20260901、159915.SZ。校验日期登记和可用的高频锁，调用 `arbbench.protocol.guard/record`，从 `/mnt/nas/tickparquet2/2026/20260901` 流式提取三表，保留完整列。原始湖只读。 |
| 核对 | 校验标的、日期、上海时区、委托引用、数量守恒和日终累计。用 [replay_etf.py](ETFbacktest/replay_etf.py) 比对上午快照与成交，再用 [面板转换器](hft-autofactor/python/hft_autofactor/etfbacktest_ingest.py) 检查主键、中价、盘口不平衡。 |
| 输出 | NAS 的 `/mnt/nas/<用户>/etf_workspace/outputs/<编号>/` 留存 access.jsonl、summary.json 和 report.md。Windows 仅拉回后两项至 `outputs/<编号>/`。 |

本次 [nas_889844377a4b](outputs/nas_889844377a4b/summary.json) 读取全天 415,991 条委托、393,344 条成交及撤单消息、4,837 条快照。129,330 笔成交与 264,014 笔撤单分开，全日成交量 1,208,862,590 份与末快照一致。上午 BBO 2,400/2,400，73,566 笔、754,597,692 份与交接基线一致。连续时段生成 4,742 行特征。此入口验证了数据转换和上午回放，完整 FIFO 策略、整篮 PCF、跨日交收另有独立验收。

**重实验使用限额入口。** Windows 端按 [流程](ETFbacktest/docs/REMOTE_WORKFLOW.md) 使用 sync → run → status/logs → pull-report。普通 sync 直接覆盖目标目录里的同名代码，应给新研究单独的 `-RemoteRepo` 并明确复用环境。服务器端直接派发使用实际项目下的 `tools/capped_run.sh`，先核对脚本中的 `ETF_REPO_ROOT`。本次实测 cgroup 的 memory.high / memory.max 为 3 / 4 GiB，cpu.max 为 400000 / 100000。最多 4 worker，禁 GPU，BLAS 单线程，nice 19、ionice 3。临时文件、编译缓存和环境放服务器 SSD，禁用内存盘承载大文件。NAS 的 derived 归档 etf_split、arb_baskets、l3_labels，outputs 和 logs 保存结果与日志。不要把全市场数据拉回 Windows。

**完整跨日复验有额外依赖。** [remote_acceptance.ps1](backtest_review/remote_acceptance.ps1) 和 [打包逻辑](backtest_review/stage_remote.py) 仍使用原环境路径和专用输入，包括本地 `.venv_pysr`、checked.json、p0_1 哈希基准、日历、PCF 与元数据。公开版另有写死的示例账号。重跑前需在授权的服务器环境对齐这些输入和路径，不能用本次单日结果替代。原交接中的 134 GB 六月文件属于旧机记录。本机未复制。

## 2. 从行情到回测

| 层次 | 输入、执行和证据 |
|---|---|
| 原始事件 | [数据定义](ETFbacktest/docs/DATA.md) 中 order 为委托，trade 的 0 为成交、C 为撤单，quote 为十档快照。价格除 10000，数量按份。内部使用纳秒，交易时段按北京时间。 |
| 单标的 | [etl](ETFbacktest/src/hft_platform/etl.py) 拆表并核对委托余额和累计量，实际完成标记为 manifest.json。普通拆表只留回测列，做因子面板还需 iopv、total_bid_volume、total_ask_volume 等列，故此次复用 [按标的流式提取](ETFbacktest/tools/prepare_arb_basket.py)。 |
| 事件驱动 | `hft-bt run --config …` → [runner](ETFbacktest/src/hft_platform/runner.py) → [Session](ETFbacktest/src/hft_platform/engine.py)。历史交易所事件更新 [FIFO](ETFbacktest/src/hft_platform/fifo.py)，处理深圳 U/1 定价。策略只看已送达本地的行情和回报。委托、撤单另有到达时钟，在途量计入风控，费用与仓位进账。 |
| 执行研究 | [Numba fast_engine](ETFbacktest/src/hft_platform/fast_engine.py) 用于预编码逐笔快速复验，需与 Python 路径逐笔对齐。[ARR 审计](backtest_review/ARR_REVIEW.md) 指出时钟、基准少报单和行情源差异，暂停用 ARR 硬淘汰 ETF。触达、正量、全成与数量比例要分别统计。 |
| 申赎整篮 | `hft-bt arb --config …` → [跨日 runner](ETFbacktest/src/hft_platform/arb/runner.py) → [逐日 ArbSession](ETFbacktest/src/hft_platform/arb/engine.py)。feed 合并 ETF 与股票，matcher 处理混合执行，strategy 产生腿和申赎意图，risk 检查最坏单边成交，cr_engine 处理受理与清算，portfolio 跨日保留库存和义务，analytics 归因。指定 L3 且引用不完整时拒绝。 |

**四条路径。** A 溢价买篮子、申购、卖 ETF。B 折价买 ETF、赎回、卖篮子。C/D 分别用可售 ETF 或股票底仓提前并行卖出，再申赎恢复库存。[并行原型](arbbench/parallel.py) 仍需验证多轮、失败修复和资本占用。159915 是单市场基准。159919 涉及异地替代，比例范围、折价和渠道尚待核准。

**账户判断。** 盘中仅用当时可见预估。后续 PCF 以 pre_date 匹配原义务，公告可见、应付、实际支付和资金可用分开。逐项处理固定替代、预收、实际代买卖、退补和现金差额。核对日结净变动之和、按期末估值的回合贡献之和与期末减期初权益。固定订单的事后重估、重新决策的跨日回放、券商实际交收分别报告。

## 3. 因子从哪来，怎么查

1. **基础面板**。旧链路走 [C++ 逐流引擎](hft-autofactor/cpp/src/engine.cpp) → CSV → ingest → 因果截断测试与评估。NAS 的 Parquet 可直接走 `build_day_parquet`。显式给定标的或按前一可用日选池，按交易日、标的、时间排序。盘口、委托流、成交、跨 ETF 及可选的事前 PCF 合成 IOPV 进入特征。默认 15/30/60/300/900 秒中价与末价标签不跨午休。单 ETF 验收不证明跨标的或合成 IOPV 有效。
2. **公式与门禁**。[原型规范](hft-autofactor/python/hft_autofactor/explore/registry.py) 要求名称、机制、输入、灵感和 compute。先移除未来标签，分标的日回看，检查前缀一致性。看 [筛选](hft-autofactor/python/hft_autofactor/explore/screen.py) 的 IC、交易成本、残差与相关性，再按对应配置查 [多重检验和 TrialLedger](hft-autofactor/python/hft_autofactor/eval/gating.py)、开发集访问日志和锁。成本回测通过 [信号桥](hft-autofactor/python/hft_autofactor/backtest/etfbacktest_bridge.py) 导出带因果发布时间的信号，与 FIFO 的 GTX/IOC 策略连接。
3. **历史库存**。[candidates.json](hft-autofactor/library/candidates.json) 经 [microbench/factors.py](microbench/factors.py) 恢复 6 个早期入选项及 18 轮新增 463 项。469 项中 466 个有原代码，wdi_mom_90s、rv_asym_300s、dd_flow_300s 为复原。再加 4 个普通和 6 个合成 IOPV 的 v3 参照。源码目录中的尝试数不能代替入选数。
4. **三套历史评分**。[注册表](arbbench/results/factor_registry.csv) 的 479 个唯一 factor_id 与 predictive、taker、maker 三表按 ID 和版本对应。[合并索引](research-plan/factor-pool.csv) 另含来源、输入、机制、代表项和哈希核对。466 项原字节匹配，3 项按 LF 匹配，10 项按正文 LF、最后一行 CRLF 匹配。历史校验脚本仍按字节严格比较，本机重建注册表前须保留原始版本。未修改历史文件。
5. **解释历史分数**。主组 332 项用深市五只 ETF，补充组 147 项只用 159845 合成 IOPV。历史主情景 60 秒、50 ms、1,000 份、单边 0.9 bp。Maker 每次请求包含未成交，正相对改善也可能仍为净亏。剔除参照后 167 个挂单质量观察项，去重保留 130 个代表。全部为 historical_only。[跨标的验证](validation/REPORT.md) 仍复用开发日期。

## 4. 挖掘和执行如何衔接

[AlphaPROBE 编排](hft-autofactor/python/hft_autofactor/explore/gp/orchestrator.py) 通过 CampaignConfig 显式开启 DAG 检索及角色适应度，再向 run_campaign 传入 role_evaluator。默认开关关闭。Typed GP 用类型约束变异和交叉，PySR 是可选搜索后端。ResearchMemory v2 保存共享公式 DAG、分角色评价、检索历史和失败谱系。父节点诊断和检索只用 inner_train。三臂对照为 flat、dag_softmax、dag_top1_cross_pair。

| 角色 | 评价对象 |
|---|---|
| predictive | 方向和后续价格，根类型 DIR |
| taker | 立即吃单的扣费表现或相对执行增量，根类型 DIR |
| maker_fill_pred | 是否取得正量成交，关注 AUC |
| maker_filter | 相对匹配对照的条件成交质量，扣除额外未完成惩罚 |
| maker_toxicity | 成交后不利价格变化 |
| arb_risk | 不利尾部与未完成敞口代理，仍要在真实账户路径检查 |

后四类允许 DIR 或 MAG，六类都禁 PX 根。[ExternalProbeAdapter](hft-autofactor/python/hft_autofactor/explore/gp/probe_adapter.py) 需要显式传入训练白名单、禁用日和锁文件。microbench 使用 execution 探针，taskbench 使用日和标的分区的 pairs.parquet。搜索库、三张历史评分表、[三臂实验的入选公式](output/alphaprobe_phase3_ab/SUMMARY.md) 是不同集合。交接报告中 maker_fill_pred 平均 AUC 由 0.5895 到 0.6148，只是开发期成交预测结果。

## 5. 下一个实验按什么顺序做

- **日期先行**。按 [实验协议](research-plan/EXPERIMENTS.md) 登记输入、缓存、预热、标签尾部和公告，使用更严格的白名单和锁。通用计划 7–8 月训练、9 月验证、10 月封存。项目已从 9 月 15 日起封存，不能把 9 月整月放开。6 月已用于开发。旧 microbench 于 9 月 1 日选池，2/3/4/7 日训练，8 日隔离，9/10/11/14 日比较。这是历史实验，禁止将重用日期当独立 OOS。日频隔离，因子 evaluate_holdout 不自动授权整篮套利。
- **数据准入**。核 PCF 时点、成分、日历、交易时区、逐笔引用和哈希。7–8 月 44 日里 32 日仅通过全篮基础检查，4 日停牌归档，8 日缺委托引用继续隔离。9 月 14 日未公告项继续未结。
- **冻结对照**。先由 [microbench](microbench/README.md) 比较预测、吃单、挂单，再做 [validation](validation/README.md) 去重与跨标的迁移。[taskbench](taskbench/README.md) 固定方向、量、截止时间与补单规则，比较立即 IOC、等待和挂单。检查部分成交、撤单在途、超时未完成、先前流动性消耗与连续回放差异。
- **整轮决策**。进入 [arbbench](arbbench/README.md) 的机会表、资金和全路径对照，保留零机会日、拒绝、残仓和未结项。固定资本、费用、延迟和压力情景，比较加因子前后的净增量、最差日、占用峰值。最后核对真实费率、延迟、渠道和退补，冻结后另取独立样本。
- **当前结论**。重验归档中执行因子相对残量折价组，6 月少 16,545.05 元，9 月多 5,843.51 元。9 月截至 11 日仍少 11,669.19 元。各组有未结或残仓，暂不升级因子。后续优先补齐隔离日数据和业务流水。

## 6. 本机轻量复验记录

在项目根目录使用下列环境。测试分组依次为 3 项、30 项、46 项、83 项中通过 82 项且缺本地 PCF 跳过 1 项、71 项、19 项。最后一条复核历史摘要，不会重跑多日交易。

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONPATH = "$PWD;$PWD\ETFbacktest\src;$PWD\ETFbacktest;$PWD\ETFbacktest\tools;$PWD\ETFbacktest\tests;$PWD\hft-autofactor\python;$PWD\hft-autofactor\python\tests"
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMBA_NUM_THREADS = '1'
$env:POLARS_MAX_THREADS = '2'
& $py -B -X utf8 -m unittest -q backtest_review.test_nas_check
& $py -B -X utf8 -m unittest -q arbbench.tests arbbench.panel_tests backtest_review.test_stages
& $py -B -X utf8 -m unittest -q microbench.tests validation.tests taskbench.tests taskbench.split_tests taskbench.recovery_tests
& $py -B -X utf8 -m unittest discover -s ETFbacktest/tests -p 'test_arb*.py' -q
& $py -B -X utf8 -m pytest -q hft-autofactor/python/tests/test_dag_retriever.py hft-autofactor/python/tests/test_dag_phase2.py hft-autofactor/python/tests/test_dag_ab_benchmark.py
& $py -B -X utf8 -m pytest -q hft-autofactor/python/tests/test_etfbacktest_ingest.py
& $py -B -X utf8 -m backtest_review.verify_results
```

服务器在隔离目录执行 `python -B replay_etf.py <单标的目录> --date 20260901 --symbol 159915.SZ`。保留 hftbacktest 的 constant_latency 弃用提示。未编译 C++、部署 Julia/PySR、调用真实 LLM、扩大搜索或读取封存行情。

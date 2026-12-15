# ETF 微观结构因子基准

[复评报告](REPORT.md) · [因子清单](results/review.csv) · [开发实验设计](DESIGN.md) · [对照统计](results/comparison.json)

这一模块位于两个仓库旁，使用相对路径导入原始因子规格、行情适配器和深市 FIFO 内核。保留原仓库的默认筛选方式和因子库。整个基准只读项目开发数据。工作目录下的 `.bench-cache` 保存行情子集、因子值、执行结果和统计中间量，须按行情授权范围保管。

## 复现

在 D 盘项目根目录运行。使用现有 CPython 3.11 环境和 ETFbacktest 的本地运行库，不需要安装依赖。完整重跑会更新基准自己的缓存和汇总结果。

```powershell
.\hft-autofactor\.venv_pysr\Scripts\python.exe -B -m microbench test
.\hft-autofactor\.venv_pysr\Scripts\python.exe -B -m microbench all
.\hft-autofactor\.venv_pysr\Scripts\python.exe -B -m microbench evaluate
```

`test` 仅做单测。`all` 从本地原行情开始。`evaluate` 复用当前版本的缓存重算收益、对照及策略。若源文件、因子、采样方式或执行参数变了，须用 `all`。日期由 [protocol.py](protocol.py) 显式限定，读取前排查高频留出锁。日频分支不参与。开发访问写入独立日志，不改变原库试验计数，也不授予新样本外资格。

## 数据与时钟

1. [prepare.py](prepare.py) 取 9 月 1 日筛选后的深市前五，固定为 159915、159352、159338、159516、159845。另取原库标的 588000。供应商为后者标注了 .SZ 后缀，按代码路由为沪市，排除在深市 FIFO 外。所有入选标的参与同一时刻的跨品种计算，v3 市场均值的同伴池因而与旧 Top25 有别。
2. [factors.py](factors.py) 按标的日载入本地可信公式，屏蔽未来收益列，首日两只标的做截断一致性抽查。缺原文件的三个复原式单独标识。部分公式会把无效 IOPV 转成非空门控值，凡源码提及 iopv_ 的历史规格一律移到 [supplement.py](supplement.py)。补充组仅用 159845 的原合成面板四列，先核对时间戳和中价。该组沿用历史篮子，未独立重建成分股，首日也做前缀抽查。
3. [execution.py](execution.py) 采用至少间隔 15 秒的首个有效快照。每笔决策在信号后给定延迟到达，交换所同时间戳事件先处理。固定终点为信号时间加预测期再加相同报单延迟，因而 Maker 等待消耗信号寿命。每段结束前不跨午休或尾盘，统一截到 14 时 57 分。原版全频评估按原标签自己的交易时段。
4. Taker 按到达和退出两次实际十档深度逐档取量，价格为数量加权均价。Maker 以决策快照同侧一档价挂单，到达若交叉则拒绝，进入队尾后复用原 _allocate_print，按成交先后和可分配数量累加。TTL 为从到达到撤单生效共 5 秒。独立订单不互相改变历史。退出数量不足的探针单独计数，不按全额成交填补。逐笔部分成交记录分别计算成交后 1、5、30 秒 Markout 和同期中价变化，先在母单内按数量加权，再在有成交的母单间等权。正的 move5 表示价格对成交方向有利。
5. [check_engine.py](check_engine.py) 将同样的挂单送入原 run_fast_strategy，比较实际提交部分的总成交量和首次成交时间。两条路径共享订单簿和分配内核，只能证明接线和时钟的一致性。原引擎的有效行情与风控约束会跳过少量定时回调。

## 怎么读结果

- [review.csv](results/review.csv) 为 60 秒、50 ms、1000 份的主清单。sz 和 iopv 的标的广度不同，分别看待。sh 仅是 sz 同批非 IOPV 公式在 588000 的快照复评，见 [sh_test.csv](results/sh_test.csv)。name 为因子标识，origin 为 library、reconstructed 或 v3。n 为双侧有效信号探针数，symbols 和 days 为有信号的标的数和日期数。
- [legacy.py](legacy.py) 用前缀计数树复刻原 non_overlapping_head_edge，分别维护两个方向的交易时钟，分位边界含相等值。训练期全快照 IC 固定方向，原版 best 指每期较好的一侧，combined 为按次数合并。全频结果见各组 legacy.csv。它复核原收益计算，没有重跑整套历史搜索、残差和准入门控。
- [evaluate.py](evaluate.py) 对同一探针重新按训练期平均时序 RankIC 定方向，按标的训练分位严格越界。各期 train/test 表内 ic 指探针 IC，review 的 train_rank_ic 和 test_rank_ic 指全频 60 秒 IC。两套方向可能不同。原始均值、延迟、上下侧及逐日结果均保留。old 为同探针 Mid 减 6 bp，mid_fee 减 1.8 bp。snap 为信号快照一档跨价差，lag 为下一快照进场再持有相同期限。两者不模拟排队。
- taker 和 maker 是双边按成交金额收费后，每个等权报单机会的 bp。收益率分母是单笔进场价乘请求量，部分成交按份额缩放，未成交和拒单贡献零。cash_edge 为 Maker 已成交部分实际退出收益率，mark5 为成交后中价估值，二者不能相加。收益包含价差和机械滑点，不重复扣除逆向选择。费率后缀为替代的单边费率。fill 是有成交母单比例，qty 是数量成交率，gtx_reject 含无效到达状态。未成交计零不代表没有机会成本。
- matched 对每标的日、买卖侧、半小时时段及价差档位（1、2、至少 3 tick）计算等数量均匀随机抽样的精确期望。maker_gain 是相对该期望的差，衡量过滤价值；不等同于绝对盈利。对照只用于事后比较，未作为特征。
- [report.py](report.py) 先按因子汇总，再等权比较。主表要求训练和验证各 4 天都有信号且各至少 100 次。筛选标签属于描述性分类。两期绝对均值均正且验证至少三天为正列为候选，优先 Maker。仅相对改善满足相同条件时列为过滤线索。其他标记为样本不足或未显示稳定正边际。各情景 n 单独检查验证覆盖，paired 再要求训练覆盖。top10 仅按训练选取。按日配对、整日有放回重采样 5000 次的区间只描述这四天的敏感性。
- [strategy.py](strategy.py) 用训练期至少 500 个探针的四类排名第一名做独立时序回放，统一使用训练探针方向和阈值。每次最多一个方向，1000 份，至少间隔 75 秒，5 秒申请撤销，60 秒用带 10 tick 保护的 IOC 平掉整手增量仓位。原风控可阻止回调，残余仓位按引擎日终价格估值。固定 5 万份底仓，排除底仓自身涨跌。随机侧安慰剂与因子有相同计划时点和固定随机种子。对照组、实际成交、日终剩余数量见 strategy.csv。该压力实验不等同于实盘做市。
- [audit.json](results/audit.json) 记录代码、输出哈希和依赖版本，inputs.json 保存行情大小、修改时间和面板哈希。指标只用于历史研究，未校准真实券商延迟、报撤单费用、冲击、底仓资金成本和可售约束。

## 补充诊断

[maker_attribution.csv](results/maker_attribution.csv) 用全报单 EV 除以有成交的母单比例，得到有成交条件下每笔请求金额的净收益，部分成交的未成交份额仍计零。若因子成交率为 p，对照为 p0，条件净收益分别为 u 和 u0，则改善等于 (p-p0)×u0 加 p×(u-u0)。前项 frequency 表示成交频率贡献，后项 quality 表示条件收益贡献。quality_watch 在原过滤标签之上要求训练和验证各至少 30 笔有成交的母单且条件收益均优于对照。这是事后诊断，无法分离成交数量差异的全部影响。

[watch900.csv](results/watch900.csv) 是事后探索，列出主参数下训练和验证均为正的 900 秒 Maker 条目。worst_drop_day 和 worst_drop_symbol 分别按验证期逐次剔除一个交易日或一个标的后取最低 EV。worst_profile 是三种执行情景中的最小值。spaced 在同一标的日内统一两个方向，每次触发后至少间隔 901 秒，未成交也进入冷却。该表需要独立新数据确认。

## 研究依据

- [Lehalle 和 Mounjid](https://arxiv.org/abs/1610.00261) 讨论延迟与逆向选择，据此分别保存成交条件和全报单口径。
- [Moallemi 和 Yuan](https://business.columbia.edu/faculty/research/model-queue-position-valuation-limit-order-book) 讨论排队位置与逆向选择，支持显式跟踪队前数量和部分成交。
- [HftBacktest 成交模型](https://hftbacktest.readthedocs.io/en/latest/order_fill.html) 说明不可变历史行情的冲击局限。项目复用本地深市逐笔内核，不将报价触及直接当作成交。
- [Harvey、Liu 和 Zhu](https://www.nber.org/system/files/working_papers/w20592/w20592.pdf) 讨论多次试验下的误发现风险。这里没有把四个验证日内选出的赢家视为通过多重检验的发现。

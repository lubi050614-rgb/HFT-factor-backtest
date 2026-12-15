# ETF 逐笔成交质量复核

[结论](REPORT.md) · [去重映射](results/groups.csv) · [组合与压力测试](results/summary.csv) · [增量](results/increments.csv) · [检验](results/comparisons.csv)

## 复现与前推

从项目根目录运行。沿用两个相邻仓库的本地运行库、行情、原始公式及 [microbench](../microbench/README.md) 的训练缓存。若缺少 .bench-cache 下的原训练分数，先运行 microbench all。完整重算只更新 validation 的缓存与汇总文件。单测不打开验证行情。

```powershell
$py = '.\hft-autofactor\.venv_pysr\Scripts\python.exe'
& $py -B -m validation test
& $py -B -m validation all
& $py -B -m validation evaluate
& $py -B -m validation audit
```

all 依次测试、拟合、重建、对齐原引擎、评估和审计。evaluate 从已生成的探针、执行和拟合缓存开始。stats 仅用 blocks.parquet 重新汇总。verify 生成下方命令所用的单标的行情。独立调用原回放程序时需要本地运行库。

```powershell
$env:PYTHONPATH="$PWD\ETFbacktest\.hft-runtime;$PWD\ETFbacktest\src;$PWD\hft-autofactor\python"
& $py -B ETFbacktest/replay_etf.py .bench-cache/validation/replay/159363.SZ --date 20260902 --symbol 159363.SZ
```

### 独立日期入口

下方仅示范命令格式。数据根目录下每个 YYYYMMDD 子目录必须含与原项目同格式的 order.parquet、trade.parquet、quote.parquet。日期需在 20261020 以后且不在锁中。文件内容和日期将核对。使用前应确认日期未被其他实验消费，先确定完整区间，再一次性传入，避免根据结果伸缩验证期。

```powershell
& $py -B -m validation forward --src D:\Market\202611 --dates 20261102 20261103 20261104
```

forward 保持原 5 只深市标的及逐标的旧训练分位，验证三项指定信号和 155 项普通盘口组合。合成 IOPV 无法仅由三张逐笔表恢复，故前推不含 12 项外部输入。运行计划和汇总进入按日期哈希区分的 results/forward_*，同一组日期已有结果时退出。日期间有交集的多次运行仍会重复消费样本。代码不能判定其他研究是否用过它们。仓库锁定行情保持封存。

## 实验做法

- 候选取自原 [成交质量归因](../microbench/results/maker_attribution.csv) 的 quality_watch 且 origin 非 v3。候选名单曾同时使用旧训练和比较期。排名、方向、分位与去重仅拟合 9 月 2、3、4、7 日的旧样本。个别复原公式沿用原报告版本。脚本核对原始因子清单，训练输入与原型均在本地。
- [冻结配置](results/frozen.json) 记录样本、顺序、阈值、哈希。主检验采用原五只 ETF 的合并训练分位迁移到新标的。严格超过 95% 或低于 5% 才交易。稀疏因子上下阈值均为零，零值不触发。三个优先项按预设方向。其余方向按原 60 秒训练 RankIC。无目标期再标定。
- 去重先处理 155 项，再处理 12 项。普通项使用原五只训练探针，涉及 IOPV 的比较只用 159845。训练经验分布采用并列中秩，按共同非空行计算映射后相关，至少 500 行。绝对相关达到 0.80，或双方共同样本中各自至少有 30 次触发且绝对有符号触发余弦达到 0.75，即可合并。两池内按训练期 quality 从高到低贪心保留，重合时选超过标准比例最高的已留代表。每个合并项都和代表直接比较，反向也视作冗余。组数依赖阈值。
- 每因子中秩映射到 [−1,1] 后乘方向，缺失贡献零。组合等票加总，各版本仅用旧训练分数标定两端 5% 分位。raw155 与 core 对比所有普通项和普通代表。raw167 与 extended 对比全部候选和全部代表。aux 组的各组合分位都在旧 159845 的同批时间点标定，普通项的秩变换沿用五只合并分布。单因子始终保持其原训练池阈值。
- side_core 和 side_extended 只在 conc 原触发时点用代表票数定方向，平票保留原方向。confirm 系列只在组合与 conc 同向时保留。固定时点能排除交易次数变化，仍可能改变方向敞口。组合含 conc 自身。增量表另行去掉该因子。所有增量为含该项减去不含该项，保留项用逐一移除，合并项逐一加回。每种变体都按训练数据重定分位，目标期次数不强求一致。增量检验不覆盖任意子集或交互项。
- 每标的日约 15 秒一次有效快照。主情景信号后 50 ms 到达，同侧一档排队，5 秒后撤，1000 份，单边 0.9 bp，退出按实际成交量主动吃十档。同时间戳历史事件先处理。收盘截到 14:57，不跨午休。三种情景共用最长 500 ms 延迟对应的交易时段。cool 为同一标的双向共用持有期加一秒冷却，未成交也冷却。探针彼此不冲击历史，不约束组合资金、底仓和整体风险。
- 每笔请求净收益 maker 以入场价乘请求量为分母，部分成交按份额折算，未成交和拒单为零。conditional 是有成交母单的平均请求净收益。对照按同日、同标的、同方向、半小时和价差 1、2、至少 3 跳精确分组。gain 为 maker 减对照。quality 为实际有成交比例乘以 conditional 减对照条件均值的差。该分解是描述性归因，无法消除所有状态差异。adverse5 是已成交部分之后 5 秒方向调整中价变动，负值不利。未完整定价的 Maker 退出会终止汇总。
- 组合比较与增量主指标 delta 以两臂总净收益分别除各自总请求数再相减。delta_per_probe 以共同可用时点为分母，包含零请求。delta_quality 比较质量部分。按日期整块重采样 5000 次给出百分位区间，保留同日标的共振。检验为日等权差的单侧符号翻转，假设独立且对称，至多 13 日全部枚举，更长时用固定种子模拟。日等权统计与请求加权点估计的权重不同。无定义日不贡献符号统计。按样本池和指标分别做 Holm 校正。8 日单侧最小 p 为 1/256，无法通过 155 或 167 项的首个 5% Holm 门槛。区间与排名供诊断，不能据此肯定或排除微小增量。
- [逐日](results/date.csv)、[逐标的](results/code.csv)、[单项](results/singles.csv) 与 [可重算分组总量](results/blocks.parquet) 保留细分。汇总中 ev、reference、ref_fill、qty、move5、taker、fee_load 是加总量，maker、fill、gain、quality、conditional、matched_cond、adverse5、taker_ev、fee1.4、fee2.9 是比例或均值。n 是请求数，fills 是发生过成交的母单数。价格类指标单位均为 bp。不得把各探针收益连乘为资产曲线。

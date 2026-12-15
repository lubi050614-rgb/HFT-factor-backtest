# Arbbench 首轮工程交付

最新[多日回放](PANEL.md) · [逐日账户对照](panel-results/index.html) · [现金差额日期修正与复现方法](PANEL_METHODS.md)

[申购后 ETF 拆单的整轮回放](../taskbench/RECOVERY.md) 已核对基准和股票深度七折两个情景，提供 [账户归因](sell-results/accounts.csv) 和 [逐笔路径](sell-results/sales.csv)。

2026-12-15 · [路线图](../research-plan/ROADMAP.md) · [阶段状态](../research-plan/STATUS.md) · [核心结果](results/price_sensitivity.csv) · [账户与事件核对](results/comparison.json)

## 结论与使用边界

新增[159915 净门槛网格与现金替代归因](GRID.md)，独立保存于 grid-results。下文保留原 10 bp 基准的结论。

在 2026-09-01 开发样例上，159915、159919 原配置一单位、双侧 10 bp 均未产生委托。未调整门槛。该日仅支持验证流水线、报价条件及阻断原因，不能比较策略盈利或推断应降低门槛。159915 的 ETF 使用历史逐笔，159919 使用快照，股票均使用快照。没有读取新到 6 月行情的因子或收益，未使用锁定行情。

| 标的与方向 | 可完整估值且通过原比例检查的更新数 | 原 ETF 费率 0.6 bp 的峰值 | 规则样例 1 bp 的峰值 |
|---|---:|---:|---:|
| 159915 溢价 | 676442 | 4.384 | 3.983 |
| 159915 折价 | 20905 | −0.515 | −0.915 |
| 159919 溢价 | 0 | 无 | 无 |
| 159919 折价 | 560475 | 7.260 | 6.860 |
| 159919 溢价，仅本地替代比例敏感性 | 1295941 | 5.238 | 4.837 |

峰值以 bp 表示，沿用原策略触发分母，即含股票侧费税的方向篮子估值。这里是开仓截止前、ETF 足量、盘口未过期、完整可估的报价更新；一次持续偏离可包含大量更新。检查现金比例前的数量和重算见 [price_sensitivity.csv](results/price_sensitivity.csv)。未计入真实在途滑点、后续现金退补或机会成本。价格敏感性只替换 ETF 佣金与最低收费，不修改库存资格，未进行第二次账户策略调优。

**159919 的现金比例是优先核对项。** 该日样例 PCF 有 182 只跨市场 ALLOW 股票。原引擎使用强制跨市场现金处理，计入可替代比例，在全部 1295941 次可估的溢价更新中，异地部分已单独超过 40% 上限。[嘉实沪深300 ETF 2026-05-18 招募说明书第 62–64 页](https://pdf.dfcfw.com/pdf/H2_AN202605171822383713_1.pdf#page=62)分别描述深市可选替代和沪市现金处理。敏感性分支仅在资格判断中将深市缺股量按行情前收估值，仍保留异地现金的经济成本，分母沿用 PCF 单位 NAV。未核定当日通道、除权调整及实际结算，不改原策略和清算器，不把这个分支当作已确认的生产规则。即便放宽该项，本日仍无 10 bp 信号。

**159915 的折价出口是另一个瓶颈。** 截止前有 679902 次更新出现本地股票在价限内未覆盖，原策略允许对不足部分估值并日后追单。观察器将其标为 unquoted_exit，完整可执行价差列留空。各类原因按先后顺序互斥记录，不代表独立的因果效应或券商真实拒单。详见[原因统计](results/counts.csv)。

## 工程交付

- [日期清单](results/dates.csv) 汇入历史开发审计元数据，锁优先。只检查未锁定目录中的文件名。未分配的日期即使文件齐全也不自动准入。新入口限制为原评估日期、9 月 1 日篮子、9 月 2 日候选对齐，访问登记在 [access.jsonl](results/access.jsonl)。历史程序未全部接管，日期表中零次记录不证明未被使用。
- [注册表](results/factor_registry.csv) 采用名称 ID、源文件 SHA-256 版本、声明信息集、机制及复原标记。469 项中原型 466、复原 3，另有 10 项参照。导入的[预测](results/predictive_scores.csv)、[主动](results/taker_scores.csv)、[被动](results/maker_scores.csv)视图都是原开发成绩。尚未解析全部动态依赖与精确预热长度。来源见 [registry_sources.json](results/registry_sources.json)。
- 两个原配置均重放原策略和带观察器策略。逐表比较委托、成交、申赎、整轮和权益曲线，排除随机结算 ID。每日账户差额为零。实际触发才会生成按 arb_id 关联的追踪记录，空列表表示该日无真实触发。事件表保留状态切换、触发及每 30 秒对照记录，峰值请取独立全量扫描结果。原始事件与派生行情需留在授权环境。
- [候选核验](results/candidate_parity.csv) 在 9 月 2 日旧跨标的开发缓存的 10 只 ETF 上，固定 conc 及 4 个探索候选。按原方向和训练阈值，每次只发信号侧，固定 5 秒 TTL。三种情景合计 13623 次计划，13560 次实际提交，818 笔有成交，成交量与首次成交时间不一致为 0。63 个未提交时点保留在 [明细](results/candidate_orders.parquet) 中，不纳入一致性分母。共享底层撮合逻辑，不代表实盘成交率准确。
- [并行原型](parallel.py) 通过策略入口 arbbench.parallel:ParallelArbStrategy 加载，使用已有引擎预留现金及可卖库存。一日一单位、一轮、双腿 IOC，等两边终态回报后按实际持仓决定申赎，缺量或拒绝只尝试一次合规修复，剩余持仓保留。现金替代股不当作实物补仓。库存恢复和退补结清分别判断。该原型只做合成回归，未验证实盘可用性、重启、跨日恢复、多轮并发、融券或真实在途撤单。
- [合成四路径](results/synthetic.json) 使用人为设置的第二腿不利变价，对应 A/B/C/D。测试验证同开局库存下两种调度的成交时钟、整轮归因及净权益恒等式。这些金额仅供回归，不能当行情绩效。

## T04 参数与证据

| 证据 | 采用方式 |
|---|---|
| [159915 运行配置](../ETFbacktest/configs/runs/arb_159915.yaml)、[159919 运行配置](../ETFbacktest/configs/runs/arb_159919.yaml) | 保留原始账户风险与执行设置。默认 ETF 0.6 bp，股票佣金 1 bp，过户费 0.1 bp，卖出印花税 5 bp，申赎费、报单费默认零，均为模型假设 |
| [instruments.yaml](../ETFbacktest/configs/rules/instruments.yaml) | 159915 样例 1 bp，最低 5 元，T+1 |
| [rules_sz4.yaml](../hft-autofactor/.local_etfbt_runs/rules_sz4.yaml) | 159919 机构底仓情景 1 bp，最低 0 元。T+0 仅作样例元数据，未放宽基准账户 |
| [default.yaml](../ETFbacktest/configs/risk/default.yaml) | 核对单资产风控，单独保留，未把单资产持仓限制套给跨资产套利 |
| ETFbacktest/data/pcf 的 2026 年两表及证券元数据 | 按样例日、标的读取，重建后与两份 PCF 快照逐项相等。份额 100 万、90 万。实际现金差额不用于盘中信号 |
| 延迟 | 行情 1、下单 2、回报 2、申赎 5 ms，全部为模型配置 |

按你的说明，**实盘延迟分布、实盘申赎耗时及退补滑点、账户协议费率与返佣/流量费**均未校准。模型使用的参数、规则哈希、各方向样本量见 [159915](results/159915.SZ_terms.json) 与 [159919](results/159919.SZ_terms.json)。

## 复现

项目根目录运行，依赖两个同级仓库和原 validation 缓存。stage-inputs 仅在缓存缺失时使用，需要原样例目录读取权限。

```powershell
$py = '.\hft-autofactor\.venv_pysr\Scripts\python.exe'
& $py -B -m arbbench tests
& $py -B -m arbbench stage-inputs
& $py -B -m arbbench all
& $py -B -m arbbench verify
```

all 依次运行 tests、registry、original、monitor、terms、parity、audit。各步可单独调用。verify 复用已生成的缓存和结果复测、校验并更新摘要。工作区 .bench-cache/arbbench 保存完整运行目录；results 中的汇总和当前 trace 是最新一次运行。不要将历史结果和新版本代码混用。

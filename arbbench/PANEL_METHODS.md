# 159915.SZ 多日申赎回放方法

[逐日输入检查](panel-results/audit.csv) · [补拉清单](panel-results/repair.csv) · [篮子覆盖](panel-results/coverage.csv) · [回放核对](panel-results/replay.csv) · [现金差额核验](panel-results/cash_alignment.csv)

## 日期与输入

- 2026 年 6 月用于固定规则的回溯开发，7、8 月用于既有开发期复核，9 月 1 至 14 日也属于开发数据。清单在 [protocol.py](protocol.py) 单独定义。所有入口检查高频锁，不访问日频数据。原有单日样例和单腿训练清单保持不变。
- 75 个日期的 PCF 均可读。6 月 21 天和 9 月 10 天具备可读的三表。7 月 23 天和 8 月 21 天的 132 个原始 Parquet 文件均缺少有效文件尾。没有拿空表、相邻行情或零收益代填。补拉清单包含工作区相对路径和旧文件大小。只需修复该清单涉及的行情，已有的年度 PCF 单独保留。
- 逐日调用 ETFbacktest 的 prepare_basket_day。按当日 PCF 抽取 159915.SZ 的逐笔委托、逐笔成交和全篮子报价。检查日期、代码、时区、行数、成分覆盖和文件哈希。独立回放另用早盘 ETF 快照与成交做最优报价、笔数及成交量核对，首日走 replay_etf.py 命令行。不能据此推断实盘队列位置或冲击。
- 逐笔预测沿用 9 月 2、3、4、7 日训练好的模型，8 日留作间隔。只有 9 月 9、10、11、14 日进入模型对照。申购回报与行情到达同一时刻时，回报先处理。特征只取严格早于决策的本地可见行情，逐笔重建的买卖一与策略上下文逐次核对。没有用后来追加的分组模型选择动作。

## 执行与对账

每日每种规则独立从 1,000 万元无底仓账户开始。日内两方向共享资金、库存、冷却和单轮状态，最多 50 轮。保留未申赎成功、追单、未完成和零触发日。每日重置不代表跨日可连续复投。原策略 10 bp 单独报告，执行规则均按双向 1 bp 做配对比较，门槛沿用此前诊断设置。

| 代码 | 申购确认后如何卖出 100 万份 ETF |
|---|---|
| original10 | 原始 10 bp 触发策略，保留原追单逻辑 |
| original | 1 bp 触发，原始卖出及追单逻辑 |
| retry | 整笔 IOC，按余量最多补两次 |
| half_post | 先卖一半，余量挂卖一，撤单确认后再补 |
| gated_post | 买一量大于卖一量时选择 half_post，否则 retry |
| flow | 已冻结的逐笔概率模型在 half_post、retry 之间切换 |

后四种规则锁定首次决策买一价下两跳的最低售价。1,000 ms 请求撤单，1,004 ms 后确认剩余量再补，5,900 ms 最后补单。6 秒未卖完的部分留在账户并阻止后续开仓，按收盘标记。原逻辑允许更新价格继续追单。因此评估拆分本身优先与 retry 比较，同时报告与 original 的差异。6 秒期限和阻断均为研究设置。

保留项目样例费用、ETF L3 FIFO 与成分股 L2 模型，行情、报单、回报、申赎时延分别 1、2、2、5 ms。未校准实盘延迟、实际退补滑点、协议费率和返佣。历史回放不会模拟自身委托改变后续市场路径。未重新优化参数。风险控制沿用引擎现有实现。

每一轮分别按损益归因与实际模拟现金流核对，逐日再同账户权益核对。回放从低门槛筛出潜在触发事件，实际开仓仍需实时检查状态和资金。部分批次在创建回调上下文之前跳过冷却、已达上限或明显资金不足的事件。[同日复核](panel-results/callback_check.json) 比较优化前后各规则的完整账户、逐轮与子单记录。

## 现金差额时点

[159915 基金招募说明书](https://pdf.dfcfw.com/pdf/H2_AN202504061652311551_1.pdf#page=42) 说明 T 日交易使用下一交易日公布的 T 日现金差额。原表同时含交易日、pre_date、预估和现金差额字段，字段定义可参考 [RiceQuant 文档](https://pypi.ricequant.com/doc/rqdata/python/fund-mod)。原加载器把当前 PCF 行的 cash_component 直接传入当日 actual_cash_component。通过以下步骤进行事后复核。

1. 保留引擎原账。对每个已确认的赎回加上预估与原现金差额的差，对已确认的申购取相反方向，得到仅保留当日预估的 at_est。拒单没有对应现金差额。
2. 在允许读取的 PCF 中按 pre_date 精确查找对应行，禁止按文件行号平移。6 月 30 日使用 7 月 1 日的 PCF，无需读取 7 月 1 日行情。9 月 14 日的公告在锁定期内，所有公告对齐统计均排除该日。
3. 用 T 日成分数量和收盘价计算篮子市值，必须替代项按固定现金计价。市值加上匹配行的现金差额，须与该行每篮子资产净值完全相等。30 个可配对日均通过，同日原始行 0 个通过。
4. 公告对齐损益等于 at_est 加上（成功赎回单位数 − 成功申购单位数）乘（T 日公告对应的现金差额 − T 日预估现金）。逐轮、逐日和原账差异交叉核对。该计算只在回放完成后执行，无数据返回开仓、撮合、风控或模型。

这一步仅重估现金差额。成分股现金替代和日终余仓仍依赖引擎估值。没有实盘最终退补或跨日资金滚动。原引擎和 YAML 保持原样，其他直接读取引擎原账的旧报告不会自动获得这一修正。

## 输出与统计

- [aligned_summary.csv](panel-results/aligned_summary.csv) 是公告对齐子集的主比较。pnl 为日度独立权益变化之和，delta 是相对 vs 栏的合计变化。pending、rejects、positions 等数量沿用原执行日志，未因事后重估重写。flow_dates 为其中 3 日。
- [estimated_summary.csv](panel-results/estimated_summary.csv) 使用预估现金，包含全部可回放日及完整四日模型对照。[summary.csv](panel-results/summary.csv) 覆盖相同日期，pnl、delta 按引擎原账，at_est、delta_at_est 按预估。不能把三个口径加总。
- [accounts.csv](panel-results/accounts.csv) 和 [rounds.csv](panel-results/rounds.csv) 的 aligned_pnl 对应公告重估。持仓市值和待结算净值都是存量。新旧轮次用相同决策时刻与方向配对，触发稍有变化也会记作未匹配。
- [attribution.csv](panel-results/attribution.csv) 按触发配对，把净变化分为双方完成的申购、至少一侧未卖完的申购、其他共同触发轮次和未匹配轮次。匹配轮次也可能受先前资金与仓位影响。未匹配差额不能解释为纯粹避免的损失。
- [sales.csv](panel-results/sales.csv) 保存首发、被动成交、两次补单和残量。[flow.csv](panel-results/flow.csv) 记录概率、切换决策和时间截断。
- 平均变化以交易日等权，含零触发日。对逐日配对差做 10,000 次有放回重抽样，取日均差的 2.5% 与 97.5% 分位。少于 10 天不报区间。仅供描述，未校正日期依赖和多次尝试。tail10_delta 为最差 10% 天数向上取整后的均值，drop_best_total 为去掉最好一天后的合计差。

## 复现

在工作区根目录使用原有 Python 环境。首次完整运行可用 panel，以下为分阶段命令。各账户在 .bench-cache/arbbench/panel/accounts 下逐日落盘，成功写入后才替换结果文件，重复执行 panel-run 跳过已有账户。更换已使用的输入、模型或策略版本时应使用独立缓存，避免混入旧实验。

```powershell
$py = '.\hft-autofactor\.venv_pysr\Scripts\python.exe'
& $py -B -m arbbench panel-tests
& $py -B -m arbbench panel-prepare
& $py -B -m arbbench panel-run
& $py -B -m arbbench panel-replay
& $py -B -m arbbench panel-report
```

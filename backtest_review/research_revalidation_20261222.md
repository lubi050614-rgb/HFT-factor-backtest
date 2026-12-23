# ETF 套利策略接入与复验记录

2026-12-22 · 研究源 [YSZN-Ainvest/ETFbacktest 的 a91e1e77](https://github.com/YSZN-Ainvest/ETFbacktest/tree/a91e1e777f9a69a8e940d60b870846bc3fd31e52) · 目标为当前工作区 HFT-factor-backtest 的 main，基线 `645a6a0`。本次只接入 12 月 19 日 cells 和 20 日 capital 最终策略链。早期实验沿革见[分支审阅](arb_branch_20261222.md)。

**11:30 更新**　服务器已恢复。已完成 512200.SH 在 8 月 3 日的全篮子真实逐笔回放、混合行情对照和至 8 月 5 日的模拟交收。全逐笔一轮申购模拟净收益 257.35 元，对账差额为零。严格同时点 BBO 仍有差异，跨市场条款未取得汇总确认，正式验收未通过。详见[真实逐笔报告](research_tick_20260803.md)。下文保留首次排障记录和原计划，P1–P3 已执行单日样本，尚未扩展到多日或组合。旧 185 天报告含留出期和后验条件，只用于历史归因。

## 一、首批证据（服务器恢复前）

[训练日准入表](research_admission_20260803.json)使用本地已有的两份年表，按代码和 2026-07-01 至 08-03 的日期谓词提取。先按后续公告的 pre_date 匹配原日 E 和原日可知的 V，剔除单位变化、缺失及非正分母。每只均取最近 20 个有效观测。两遍输出 SHA-256 相同，均为 `1fe15cc0e28061dae8f21b90ce17da73b721a8603a8e6b908377cb316d768785`。

| ETF | 申赎份数 | 成分数 / 异地数 | 一单位 V（元） | 历史绝对偏差均值 bp | 首笔判断 |
|---|---:|---:|---:|---:|---|
| 159915.SZ | 1,000,000 | 100 / 0 | 3,366,509.17 | 4.1469 | 历史通过，超过净额上限 |
| 159919.SZ | 900,000 | 300 / 189 | 4,364,394.24 | 7.9426 | 历史与净额均不通过 |
| 512200.SH | 250,000 | 69 / 33 | 295,919.74 | 3.0885 | 两项通过，待查 PCF 额度和可成交性 |

按旧 net20，初始现金 1,000 万元、当日无历史申赎时，第一笔净额上限是 200 万元。选 512200 作沪市链路样本，保留另两只作拒绝对照。不能据此推断 512200 一定有交易。对照测试可改变账户规模，必须独立标注，禁止为增加成交放宽基准。

| 已跑检查 | 结果和边界 |
|---|---|
| 主线套利及 FIFO 测试 | 122 通过，另有 8 个子测试通过。包括原有交收、沪市 A/D/S 归一化路径中的被动引用及撤单、别名、同戳次序、历史可见性、两向订单、拒单、首腿落空、二次退出、时差校准和日期锁。编译与 git diff --check 通过 |
| 合成 159915 单日 CLI | `python -m hft_platform.cli arb --config outputs/research_smoke_1222/run.yaml` 得到 2 单、2 笔、1 次申购、1 轮，reconciliation_diff 为 0。1 笔现金差额待结，research_checks_passed 为 false。另测三日模拟代买，在公告和付款后结清，含每股 0.10 元除息 |
| 独立合成行情核验 | `python replay_etf.py outputs/research_smoke_1222 --date 20260803 --symbol 159915.SZ` 得到 BBO 2/2、成交 2/2、成交量 300/300。这里的成交是历史成交回放，与策略成交分开统计 |
| 真实行情 | `python replay_etf.py 202608 --date 20260803 --symbol 159915.SZ` 在 quote.parquet 报 Parquet footer 缺失。检查本地 202607、202608 下已有 Parquet 文件尾，未找到完整样本。保持原文件不变 |
| 远端 | `tools/remote_run.ps1 -Action health` 及两次独立目录 sync 均在 SSH banner 阶段超时，最长单次连接等待 45 秒仍超时。最后一次 `tools/research_pilot.ps1 -RunId cells_20261222_0803_b` 止于 sync，未启动 run，未生成远端报告 |

本地回归在 ETFbacktest 下用 Python 3.11 和仓库现有 .hft-runtime，pytest 由 uv 离线加载。合成样本可用 [test_arb_research.py](../ETFbacktest/tests/test_arb_research.py) 的 fixture 和 write 重建。真实表检查命令如下，报告文件使用独占创建。

```powershell
$env:PYTHONPATH="..;src;.hft-runtime"
uv run --offline --no-project --python 3.11 --with pytest python -m pytest -q (Get-ChildItem tests/test_arb*.py,tests/test_fifo*.py).FullName
uv run --offline --no-project --python 3.11 python tools/research_admission.py --pcf data/pcf --out outputs/admission_repeat.json
```

## 二、规则冻结

依据 12 月 21 日《A 股股票型 ETF 运作机制、结算交收与估值核算技术手册》第 2、3、7 章（本地文件 etf_operating_mechanisms_guide.md，SHA-256 前缀 b0c9d3a363b8）和研究分支[第 09 篇](https://github.com/YSZN-Ainvest/ETFbacktest/blob/a91e1e777f9a69a8e940d60b870846bc3fd31e52/docs/09-ETF申赎补券与交收.md)。以下为实验假设，具体产品以当期 PCF、条款和券商回报核实。

1. **盘前**。仅沪深纯 A 股场内常规申赎，PCF 代码、日期、单位、公告生效时间、申赎开关、四类总额度和账户额度均须核对。未知额度禁止自行写为不限。清单汇总 159900 不重复计价。历史 |dC| 每日截到 30 bp，近 20 个有效日、至少 10 个，均值严格小于 5 bp。可使用 T 日开盘前已经披露的前日数据。
2. **时钟和信号**。50 ms 整格决策，盘口延迟 50 ms，首腿下单延迟 50 ms。分钟指数以实际可见时点为准，取 bar 结束减训练 lag 对应的篮子。按 PCF 取整后的数量、固定替代、预估现金 E 和除息调整计算 `implied_bp = 10000 × [V(1+R+div_bp/10000)−固定替代−篮子市值−E]/V`。不使用当日真实 C、全天审计或事后窗口长度。开盘等待首个可用分钟，午休清空信号，超过 120 秒失效。盘口有效期暂取 10 秒，未发布不补未来值。
3. **策略组**。费用后逐档机会 x 按 V 折 bp。x 必须大于 0，申购 x−implied、赎回 x+implied 严格超过 5 或 10 bp。连续窗口只取首点，失败也不在同窗重发。按原始 x 分 [0,1)、[1,2)、[2,5)、[5,10)、[10,+∞) 和 all，2×6 个独立账户，预注册主组 +10/all。核对每档候选数之和等于 all，资金竞争后的成交数没有此恒等式。
4. **执行**。一轮一单位，股票 L3 可见 15 档、ETF L3 20 档。L2 最多十档，示例先用 ETF L3、成分 L2，不能宣称完成全 L3 复刻。示例限价偏移 10 跳，回报 2 ms、申赎 5 ms 为主线情景。第一腿失败和部分成交保留在 orders/trades。第二腿在确认可卖后，按首腿目标到达后 1、2、3、5、10、30、60 秒尝试，跳过已错过的时点，不跨午休。有余量按库存留账，旧 −50 bp 罚价只作旁路敏感性。
5. **成本和资金**。示例 ETF 佣金加经手 0.9 bp、股票佣金 1 bp 加规费 0.641 bp、卖出印花税 5 bp、申赎 1 bp。基金端买卖估计另按 1.141 / 6.141 bp。实际退补使用含费确认金额。旧年化 2% × 3 天的融资近似未叠加，资金时间成本另做逐日测算。总占用上限 90%，单单位 50%，单 ETF 当日申赎净额绝对值 20%，按开盘权益计。交易前取 V 与实际预计预付需求较大者，考虑已冻结资金与已知补款。同 ETF 在途互斥，净额以确认更新。
6. **替代比例**。仅计本市场申购实际可选替代参考额，赎回本地股按实物交付。159919 使用 NAV 分母，512200 使用份数乘除权调整后 ETF 前收，缺参考价拦截。前收调整和条款生效日须由输入核验。逐笔对比现金比例分子、分母和拒单边界。
7. **交收**。区分初始替代款、完整现金差额 C 和按股退补。已按 E 估值只追加 C−E，申购减、赎回加。T+1 披露、T+2 支付现金差额按交易日历处理。默认 broker 模式读每日 substitution_confirmations.json，未确认挂账。scenario 模式单独跑，禁止与真实回单混用。
   - 本市场可选替代在 T+1 正常日按 VWAP 和 0.00015 费用模拟代买，T+2 正常日收盘兜底，停牌到第 20 个交易所交易日取最近有效收盘。补券前现金分红冲减退款。送转、配股未自动处理，遇到此类事件复核后再结论。
   - 异地退补按成分和方向分别排队，确认后至少 60 秒取首个有效更新，按确认序号 FIFO 分配当批深度，不轧差。下个交易日才将完整分配作为模型确认，未足量继续列估值。该情景未模拟全市场基金订单和部分余量跨日继续成交。未使用 60 秒价格预支现金。
   - 沪市跨市赎回深市替代款当日可用须另设情景。按股票参考额乘 (1−折价率)，在第二腿完成时模拟放款，单列可用与交收日期，后续尾款只冲差。主线本次仍用保守到账路径，尚未接入逐股日内放款。不得推广到深市产品或实际退补款。

## 三、复验顺序与验收

| 阶段 | 输入和动作 | 验收、复盘和停点 |
|---|---|---|
| P0 已做 | 冻结版本、手册、训练 PCF 和合成订单；核对两方向、同戳顺序、申赎权限、历史、分钟、T+1 限制及跨日结清 | 表一留证。合成不计入业绩。保存配置、源码及输入哈希，缺失数据单列 |
| P1 待服务器 | 08-03 先跑旧窗口普查和 159915 上午逐笔 CLI，再抽 512200.SH、600000.SH 和深市成分。分别核对原始行、归一化、历史簿和撮合簿；抽开盘、午间、收盘及扫单时刻 | CLI 的 BBO、成交笔数、成交量逐项相等且非零；逐笔顺序、被动单扣量、撤单和 15/20 档逐价比对。错码、重复引用、负量或对不上时暂停该市场，保存首个差异时刻 |
| P2 固定旧候选 | 仅训练日 eps/ep_YYYYMMDD.parquet 中 sig 22、23，先计全部，再分 room 和 efill。以日期、代码、方向、sig、st 配对，逐步替换行情、延迟、费用、成交、交收，每次只改一项 | 记录旧独有、新独有、共同窗口。平衡候选、拒绝、已提交、部分、取消、CR 失败、未平仓和已完成。首腿不可成交不能事前删除。旧窗口含后验条件，仅用于归因 |
| P3 训练期重生 | 7 月先积累历史，逐日前推估计 lag。以 08-03 为首个样本，扩至 7–8 月合格日，报告 7 月 1–10 日历史剔除与缺数影响。先混合 L2/L3，再按体量增加成分 L3；单只先跑 +10/all，再跑全部 12 组 | 每日核对 orders、trades、cr_events、round_trips、cash_ledger、cash_attribution、equity_curve。净值变化减轮次损益及初始持仓损益等于零。缺真实回单保留估值。不存在资金透支、未归因、异常条款和未解释残仓才可进入后续 |
| P4 资金竞争和压力 | 另建共享账户和共享股票深度，按时间、同格 x 降序、代码稳定排序，在同一笔本金上重新竞争。对 net10/20/100、沪市当日可用、异地额外不利 0/5/10/20 bp、深度复用、补券延迟、资金费作单因素差分 | 同一股票同一订单深度只消耗一次，现金释放不计入利润。固定成交静态敏感性与重选单结果分表。输出峰值占用、滞留、吞吐、拒绝分解、持仓和已确认/估值 PnL。当前单 ETF runner 不能相加代替此步 |
| P5 冻结后验证 | 锁定参数、代码、交易池规则和 lag 后只跑 9 月 benchmark。日内输入继续按实际可见时间滚动。10 月交易和交收文件均禁止读取，月末未结保留 | 分市场、方向、产品、费用和可信程度报告净收益、回撤、加权 bp、失败率和未结金额。不用 9 月反选，不对短样本年化。旧研究已用过 10 月，严格独立 OOS 还需另留新时期 |

## 四、复跑入口与输入契约

工作目录为 ETFbacktest。`powershell -NoProfile -ExecutionPolicy Bypass -File tools/research_pilot.ps1 -FullBasket` 用新运行号，先 sync 到 SSD 隔离目录，再按 3G/4G、400%、nice 19、ionice 3 运行两个账户和对账，成功后仅回传 summary.json 和 report.md。省略 -FullBasket 仅跑 P1 首步。任一步失败检查日志，不能把已打包视为已派发。禁止在本地运行真实多日回测。后续所有重任务沿用该脚本的 sync/run 方式，临时文件和缓存留在 SSD。

- 用 tools/prepare_arb_basket.py 生成 `data/arb_baskets/{symbol}/{ymd}`，原始训练行情目录为 `/mnt/nas/tickparquet2/2026`。首轮只提取单日单 ETF，按 manifest 验证覆盖。遇到双重代码别名立即停查。原研究全市场共享数组超过限额，不运行旧整包。每次扩容前记录峰值 RSS，逼近 3G 时先拆分行情提取和重放，保持订单、在途、库存和现金跨段连续。
- tools/research_admission.py 的 --pcf 参数指向 PCF 年表目录。--cells 只允许训练期目录，统计旧候选与事后过滤，不将其喂给新策略。输入缺少实际公告时刻时，T 日 PCF 盘前可见属于待核假设。
- [prepare_research_day.py](../ETFbacktest/tools/prepare_research_day.py) 按 `--folder <单日篮子> --admission <准入表> --market <当日可见数据.json> --calibration <历史路径.json>` 生成独占的 research.json。上游须另从当期 PCF INFO、指数分钟线、分红和可见篮子生成这两份输入，禁用旧跨期 lag、clean、efill 和事后收益。
- market 文件含 trade_date、etf_symbol、index、pcf_limits、bars。pcf_limits 需有 allow_creation、allow_redemption 及 creation_limit、redemption_limit、net_creation_limit、net_redemption_limit 和四个同名 _per_account 值，按份数，确认不限才用 null。每根 bar 的 end_ns 和 visible_ns 为 Unix 纳秒，index_return 为相对前收的小数，dividend_bp 为盘前可知的除息修正。仅送连续时段分钟，14:57 后不送。
- calibration 为同指数、严格早于当日、仅限 7–8 月的数组，每条给 trade_date、etf_symbol、index、implied_bp_by_lag_ns。最后一项以纳秒数字字符串为键，每个 lag 对应 240 个分钟槽，缺失写 null。按共同分钟差分的均方先等权到 ETF 日、再等权到指数，跳过午休，平局取较短 lag。9 月用固定训练文件。手册的静态偏离由取整 PCF 与指数收益差进入估算，精确权重归因另用 pcf_rounding_drift，不能重复加回。
- [首轮配置](../ETFbacktest/configs/research_cells.yaml)对应 `python -m hft_platform.cli arb --config configs/research_cells.yaml`。正式跨日需补交易日历、连续交易日和必要的 settlement_dates。scenario 设 strategy.params.settlement_mode，逐日提供 buyback.json 数组，字段为 symbol、上一交易日 trade_date、close、vwap、volume、suspended、dividend_per_share。无停牌信息不能用缺行代替。broker 模式按原主线确认格式。模拟确认单独列在 modeled_confirmations。
- 首点记录在主线 summary.json 的 daily[].research.candidates，含 ts、direction、xnet0、implied_bp、result、arb_id。先检查 counts、剩余仓位、pending_settlements 和 reconciliation_diff。research_checks_passed 只代表程序检查，仍须核对数据覆盖和模型假设。单日复验读取旧实验的指数分钟、7 月篮子时差表和归因对照。真实交收回单和共享组合重放尚待完成。

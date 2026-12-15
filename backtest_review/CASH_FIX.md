# P0-1 现金差额归属与可用资金

2026-12-15 · [审计基线](results.json) · [修复后诊断](results_after_cash.json) · [新账本核验](cash_results.json) · [核验脚本](verify_cash.py)

## 结论

159915 的 30 个开发日按后续清单的 `pre_date` 匹配，收盘篮子加现金差额等于同一经济日每篮净值，命中 30/30。同一净值下沿用旧清单行命中 0/30。按原成功申赎次数在新账本逐笔建立 2,080 条差额义务，150 个独立日账户的公告修正额均与原审计对齐。这里沿用了原收盘篮子表和原成交路径，仅重放现金差额。9 月 14 日未读取后续公告。

另对 159915 两日各用 1 bp、10 bp 回放完整交易事件，沿用面板加速适配器，每日重置 1,000 万、零底仓。三张原始行情提取表和 manifest 的 SHA-256 均与各日 checked.json 相符。四组回合起点、方向、申赎状态及原因、首腿和 ETF 成交量与旧账户相符，勾稽差额均为零。

| 日期 | 门槛 | 旧账面（元） | 新日终账面（元） | 事后公告对齐（元） | 成功 / 拒绝 |
|---|---:|---:|---:|---:|---:|
| 6 月 15 日 | 1 bp | −499,701.65 | −147,185.15 | −186,924.29 | 14 / 1 |
| 6 月 15 日 | 10 bp | −430,532.32 | −52,836.07 | −95,413.72 | 15 / 1 |
| 9 月 1 日 | 1 bp | −10,232.48 | −10,232.48 | −7,979.56 | 12 / 0 |
| 9 月 1 日 | 10 bp | 0 | 0 | 0 | 0 / 0 |

新日终账面与原订单仅按预估重算一致。事后列按各日净赎回篮数乘公告相对预估的差额调整。两者都含未结替代和残仓估值。6 月 15 日 1 bp 第 15 轮仍因资金不足被拒，沿用原冻结口径的缺口为 298,113.30 元。

## 账本与输出

- [PCF](../ETFbacktest/src/hft_platform/arb/pcf.py) 保留发布日期、前一经济日、渠道和可空实际差额。旧 JSON 没有 `pre_date` 时，策略看不到未核实的实际金额，账本也不会推断归属。跨日验证请重新提取 PCF，保留旧缓存及其校验清单。
- [申赎](../ETFbacktest/src/hft_platform/arb/cr_engine.py) 每笔成功申请都建账。以投资者为视角，申购取负、赎回取正。预估应付从可用现金转为冻结，预估应收只进入权益。公告按基金、渠道、归属日匹配，核验单位份额，重发同值不重复计入，冲突时报错。
- [会话](../ETFbacktest/src/hft_platform/arb/engine.py) 在当天首个策略回调前应用当天清单。数据只有日期，假设日初可见、当日清算、到期日末释放冻结并划付。公告前为 ESTIMATED，已公告为 CLEARED，划付后为 SETTLED。到期缺公告仍挂账。计划日和实际处理日分别为 `settle_date`、`settled_on`。配置 `execution.cash_component_settlement_days` 默认 2，适用回测情景，未按产品渠道逐一核准。日历缺省只跳过周末。
- [账户](../ETFbacktest/src/hft_platform/arb/portfolio.py) 总现金包含差额冻结额，未结净值包含带符号的整笔预估或公告值。交收时可用现金增加冻结额和带符号的公告值之和。公告日已确认的损益在交收时不会再次增加权益。
- [报告](../ETFbacktest/src/hft_platform/arb/runner.py) 的 daily 保留各日可见口径，`cash_attribution.parquet` 从当日损益扣除当日公告影响、加回该经济日已知偏差。缺公告时重述留空。回合按期末状态归因，`cash_component_pnl` 已包含于 `cash_sub_pnl`。新面板按 `cash_component_basis` 区分老账与新账，避免重复剔除旧实际差额。

## 验证与限制

本文保留 P0-1 时点的证据。后续账本、成交、风控、回放结果及当前限额执行命令见[分阶段验收](STAGES.md)。下方多日命令仅记录历史运行方式。

新测试在修复前出现 3 项失败和 1 项错误。[现金测试](../ETFbacktest/tests/test_arb_cash.py) 覆盖零值、负差额、公告缺失或晚到、跨节假日、重复和冲突公告、单位变化及极端未来值扰动。后者比较策略输入、挂撤单、申赎回报（忽略随机 ID）、权益和可用余额。最终引擎 195 项、面板 28 项通过。9 月 1 日 CLI 最优价 2,400/2,400，成交 73,566 笔、754,597,692 份全部一致，保留原 constant_latency 弃用警告。

原审计的 `cash_after_settlement` 从 −1 变为 0，该探针没有后续公告，尚未付款。资金不足时的授信或违约问题仍待 P0-2 处理。runner 仍只遍历配置中的会话，跳过公告日可能留下未定义务。尚未重跑全部跨日交易、核销实际退补、验证 159919 双向条款或修复撮合及硬风控问题。

## 复现

从工作区根目录运行。部分旧篮子缓存受本机文件权限限制。审计的 `--raw-quotes` 仅用登记开发日原始报价复核收盘持仓，完整历史面板结果与原件相同。新回放使用 `.bench-cache/arbbench/panel/p0_1` 独立目录。

```powershell
$py = "$PWD\hft-autofactor\.venv_pysr\Scripts\python.exe"
$env:PYTHONPATH = "$PWD\ETFbacktest\.hft-runtime;$PWD\ETFbacktest\src;$PWD\hft-autofactor\python;$PWD\ETFbacktest;$PWD\ETFbacktest\tools;$PWD\ETFbacktest\tests"
$env:NUMBA_CACHE_DIR = "$PWD\.bench-cache\numba"
$env:NUMBA_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:POLARS_MAX_THREADS = "1"
& $py -B -X utf8 -c "from arbbench.protocol import record,REF;record('p0_1_final_tests','basket',[REF])"
if ($LASTEXITCODE -ne 0) { throw "Sample admission failed" }
& $py -B -X utf8 -m unittest discover -s ETFbacktest/tests
& $py -B -X utf8 -m unittest arbbench.panel_tests arbbench.tests
& $py -B -X utf8 ETFbacktest/replay_etf.py .bench-cache/arbbench/panel/replay --date 20260901 --symbol 159915.SZ
& $py -B -X utf8 -m backtest_review.audit --panel --raw-quotes
& $py -B -X utf8 -m backtest_review.verify_cash
```

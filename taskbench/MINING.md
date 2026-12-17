# 冻结交易规则的因子研究入口

**逐笔选拔更新**　[18 日搜索与后续复核](FIFO_SELECTION.md) 已接入 GP 内部逐笔验证和跨任务登记。下文的六日检查记录第一版，原有封存包用当时的代码摘要核对。

2026-12-17 · [代码审查](../backtest_review/MINING_REVIEW.md) · [入口](mining.py) · [日期和任务校验](mining_inputs.py) · [规则与指标](frozen.py) · [六日验收结果](../backtest_review/mining_verified.json)

**本轮判断**　159915 的 1 万份卖出任务已经跑通训练、封存规则、盲算动作和逐日对账。保留原套利策略。两天内部评估只够确认流程能工作，未证明交易优势。因子研究使用 `python -m taskbench.mining`。旧版 `run_campaign`、`run_ab_comparison` 和旧 CLI 没有全局替换，直接调用仍有上轮审查列出的风险。

## 真实数据验收

在查看结果前固定使用 159915、买卖一档数量差占比 OIR 和指数加权五档数量差占比 WDI。7 月 16、17、20、21 日训练，8 月 10、11 日内部评估，全部属于已用训练区。两种角色的规则都在构造 8 月任务之前写盘。沿用 [taskbench 主场景](tasks.py)，每笔目标 10,000 份，行情延迟 1 ms，报单和撤单延迟 2 ms，回报延迟 2 ms，卖一挂 1 秒后按撤单终态补量。比较基准为立即 IOC。成交预测的正例为挂单至少成交一部分。

| 预先指定的因子 | 成交预测方向 | 8 月 10 日 AUC | 8 月 11 日 AUC | 合并 AUC | 触发挂单 | 触发时均值 | 全任务均值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| OIR | −1 | 0.5004 | 0.4461 | 0.4900 | 54 / 1,892 | +0.5478 bp | +0.01563 bp |
| WDI | −1 | 0.5355 | 0.5346 | 0.5693 | 13 / 1,892 | +0.4199 bp | +0.00289 bp |

- 两个角色分别拟合。成交预测冻结方向和概率校准。挂单过滤沿用原先的训练期条件均值标准，在四个动作中选一个。OIR ≤ −0.989242 和 WDI ≤ −0.751260 分别触发各自规则。两个因子分别与相同基准比较，不叠加收益。触发挂单的次数和实际成交次数含义不同。
- 合并 AUC 用两日所有正负样本配对，含跨日比较。WDI 逐日约 0.535，合并升至 0.569，不能把合并数当作典型单日效果。1,892 个任务中有 293 个挂单可部分或全部成交。
- 每个任务都有对应的立即成交对照，未切换的任务增量记零。OIR 两日按全任务平均分别为 +0.03386 和 −0.00259 bp。WDI 两日分别触发 12 次和 1 次。两项相对基准的未完成率差均为 0。结果不覆盖 100 万份申赎、资金占用、跨日残仓和退补款。
- 输入来自 SSD 上的 `arb_recover_1215`，逐日对照 `admit_7d8c26774b8a` 的哈希与已验收回放。6 天各 946 个任务，训练 3,784 个，内部评估 1,892 个。逐日运行 `replay_etf.py`，合计最优买卖价一致 14,400 / 14,400 次，成交 818,999 笔、数量 9,971,672,997 份与回放一致。这里的核对以该命令覆盖的时段为限。
- 使用 [限额派发](../backtest_review/nas_check.py#L118) 完成 sync、run、pull-report，任务号 `mining_1295a8be1b01`，内存 3/4 GiB、CPU 400%。服务器 SSD 保留分区。NAS 实验输出目录存放轻量汇总、两份冻结规则和访问记录。未读取 9 月或 10 月行情。

## 已修复的路径与边界

1. **日期先于读取**。显式列出日期，7–8 月限定搜索和内部测试，9 月仅限项目日历内且早于 15 日的获准 benchmark，10 月不开放。入口检查既有盘中锁、面板根目录锁和另行声明的锁文件。在 GP 列发现、分区读取、内存复用和评分前复核。列出的锁文件缺失会报错。服务器用派发时的本机锁快照加服务器锁文件，派发后新写的 Windows 锁不会实时同步到服务器。
2. **分区和任务**。使用 microbench 的逐日 `panel_sha256` 和 taskbench 逐日逐标的的 `valid`、`hashes.features`、`hashes.pairs`。筛选唯一报单延迟、挂单时长与数量后检查任务唯一性、完整性和时间匹配。缺日、重复、无法定价、数据版本不符会停止。要求输入面板的标的全集等于计划，限定于单个卖出任务场景。首版不混入 microbench 双边交易。
3. **训练和前推**。方向、校准参考分位、每个标的的交易阈值和动作在训练时冻结。预测函数只接受日期、标的、任务 ID、时间和信号。AUC 保留反向分数，单一类别记为空。缺失因子值的挂单任务执行基准。式子替换、已知筛查失败、导出值或抽样前缀不一致的条目不进入最终冻结池。报告分别列初始、新增、合并三组，零新增时新增分数为空。
4. **复用限制**。新入口使用独立实验目录，不复用同名历史因子分区。校验训练包、代码、计划、导出公式摘要。评分前登记尝试，本目录不能再次评分。共用同一登记文件的研究禁止重复预约有日期交集的 benchmark，训练区的重复使用会累计。独立留出没有开放。
5. **可选 GP**。沿用已有确定性三臂 typed GP。当前在去重和选拔之前用另一段获准的逐笔任务检验冻结规则，结果标记为 `frozen_fifo`。内层失败不会改用盘口代理，新增表达式进入最终评分时复核训练规则摘要。详见[筛选条件及限制](FIFO_SELECTION.md)。

## 复现

从项目根目录运行本机秒级测试。项目虚拟环境已具备依赖。

```powershell
$env:PYTHONPATH="$PWD;$PWD\ETFbacktest\src;$PWD\ETFbacktest;$PWD\ETFbacktest\tools;$PWD\hft-autofactor\python"
$env:POLARS_MAX_THREADS='2'
$env:OPENBLAS_NUM_THREADS='1'
$py='.venv/Scripts/python.exe'
& $py -B -X utf8 -m pytest -p no:cacheprovider -q taskbench/test_mining.py taskbench/tests.py
& $py -B -X utf8 -m backtest_review.verify_mining
```

[本机验证](../backtest_review/verify_mining.py) 使用 `outputs/mining_1295a8be1b01` 中的 summary.json、maker_fill_pred_frozen.json、maker_filter_frozen.json 和上轮验收文件。轻量规则文件另从同一 NAS 任务目录取回。核对模型摘要、输入摘要、逐日分母、Brier 和增量收益加权，输出 [mining_verified.json](../backtest_review/mining_verified.json)。不会重开行情或从汇总重算逐笔 AUC。需要重做这项六日训练实验时，可从 Windows 运行 `& $py -B -X utf8 -m backtest_review.mining_pilot`，通过指定限额工具派发到新的 SSD 目录。它会增加训练区使用次数。

通用入口供服务器限额任务调用。先准备已验收的分区与清单。相对路径按启动目录解释。下例为这次固定公式实验的配置结构，另行给出工作区之外的锁文件路径时应列在 `locks` 中。

```json
{
  "panel_root": "features",
  "probe_root": "probes",
  "panel_manifest": "panels.json",
  "task_manifest": "tasks.json",
  "codes": ["159915"],
  "execution": {"entry_ms": 2, "ttl_s": 1, "target_qty": 10000},
  "role": "maker_filter",
  "initial": {"touch": "oir", "depth": "wdi"},
  "search_days": ["20260716", "20260717", "20260720", "20260721"],
  "test_days": ["20260810", "20260811"],
  "purpose": "internal"
}
```

```bash
python -m taskbench.mining freeze plan.json fresh_run
python -m taskbench.mining score plan.json fresh_run
```

训练后生成 plan.json、frozen.json，评分后生成 attempt.json、report.json。可将角色改成 `maker_fill_pred` 单独运行。可选的 `gp` 需要 rounds、population_size、generations 和足够长的训练日历，至少要能容纳内部三段及两段间隔。外部 test_days 必须晚于整个搜索日历。上述四日固定公式示例不启用 GP。

## 验收记录

新加 23 项测试。对上一轮相同的反转任务，冻结 AUC 为 0，触发时增量 −4.75 bp，计入全部任务为 −0.2375 bp。256 次随机排列的平均 AUC 为 0.49674，触发时增量 −0.02952 bp。翻转标签不改变决策哈希。覆盖了晚到锁、读取前拦截、损坏分区、重复任务、不匹配时钟、登记规则变更及两个角色的三臂小型联调。

本机连同原任务测试及[审查时的 11 组回归](../backtest_review/MINING_REVIEW.md)运行的末行如下。

```text
306 passed in 22.88s
mining_1295a8be1b01 verified 5676 tasks 4 scores
```

若开展赎回后整篮完成风险研究，需要单独建股票篮子任务和时间标签，不能把这里的 ETF 卖出分数直接套用。

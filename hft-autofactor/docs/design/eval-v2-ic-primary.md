# 评估机制 v2：IC 为主 + 固定成本头部统计（2026-08-05，用户指令）

状态：**生效**。取代 #86 矩阵的 gate 地位（docs/design/eval-redesign-86.md）。
#86 条件矩阵代码保留，降级为**描述性**工件，不再作为任何准入依据。

## 规格（用户原话要点）

1. **准入 gate = IC**。因子在各 horizon 的 RankIC 显著性为准入主判据
   （沿用探索通道 screen：IS/OOS purged split，Newey-West t，retention，
   去重——这些不变）。
2. **交易成本固定单边 3bp**（round-trip 6bp）。fee_table_v1 的分场景
   费用栈、价差穿越+滑点执行模型、融券成本模型**全部不再参与 gate**。
   此前的 26-29bp/往返估计（含 taker 穿价差 + 每边 1tick 滑点）作废，
   按用户判断该套成本假设有误；本备忘不重新辩论。
3. **附带统计**：每个 horizon 输出头部做多/做空收益统计——
   因子值 top τ 分位做多、bottom τ 分位做空（τ ∈ 1%, 5%, 10%），
   报告 gross 与 net（net = gross − 6bp 往返）。描述性，不参与 gate。
4. **horizon 全开**：15s / 30s / 60s / 300s / 900s 一律评估，
   不因成本理由预先剔除任何 horizon（明确推翻 iter-001 后
   "避开 15s" 的记忆导向；该教训中 15s+taker 的结构性成本结论
   在本规格下不再适用，因成本假设已换）。
5. **资源纪律**：共享服务器 workers ≤ 4，内存受控（单标的面板很小，
   批量候选评估走 Python 探索通道，不做无谓 replay）。

## 实现落点

- `explore/screen.py`：ScreenConfig 增加 `cost_bps_per_side=3.0`、
  `head_taus=(0.01,0.05,0.10)`；新增 `head_long_short_stats()`
  （日内分位数切头尾，OOS 面板上计算）；screen 报告每个 horizon
  行附 `head_stats`。gate 判据仍为 IC（未变）。
- 台账照旧：screen 的每个 (factor, horizon) 先记账再看线。

## 与旧机制的关系

- #86 24 格矩阵、三佣金场景、融券成本：保留代码与历史工件
  （/data/factor_lzt/prod/matrix/），仅作描述性参考。
- iter-001 五因子的历史结论（taker 成本吞没）是**旧成本假设下**的
  结论，在 v2 下不作为否决依据；其 IC 层面的结论仍然有效。

## 收紧（2026-08-10，用户指令）

背景：278 入库因子中 41 个仅靠 |OOS IC| < 0.03 的 horizon 格过筛
（门控/极端类因子在无信号日退出行后只剩 2-3 个 OOS 日，n 小、
t ≥ 2 形同虚设）。用户指令两条：

1. **OOS 块 5 天 → 10 天**：`ScreenConfig.n_test_days = 10`、
   `hftaf-explore screen --n-test-days` 默认 10。66 交易日下
   canonical fold = IS 55 天（embargo 1）/ OOS 10 天。
   `purged_day_splits` 函数自身默认不动（生产管线 stage2 独立）。
2. **效应量地板**：`ScreenConfig.min_abs_ic = 0.03`（CLI `--min-abs-ic`）。
   每个 horizon 的过筛条件在原有 IS/OOS NW |t| ≥ 2.0、retention ≥ 0.5
   同号之外，新增 **|IS mean IC| ≥ 0.03 且 |OOS mean IC| ≥ 0.03**。
   horizon 行新增 `is_ic_ok` / `oos_ic_ok` 审计字段。

生效点：round 12 起（round 12 旧 gate 已跑完第一轮，按新 gate
回退重跑 screen→archive；panel 不重算）。round 11 及以前的
入库因子不追溯（append-only 账本），后续轮次的 dedup 替换机制
会自然淘汰弱因子。

# 统计口径与公式说明

本文档严格定义 `ETFbacktest` 中做市绩效、ARR 模型与漏斗评测的全部统计公式。

## 1. 做市日内重置 PnL 与 Sharpe

高频做市默认以固定底仓（`base = cap = 5 * qty`）运行 T+0 策略，每日净盈亏剥离底仓隔夜市值波动：

$$\text{GrossPnL}_d = (\text{Cash}_d - \text{Cash}_0) + (\text{Pos}_d - \text{base}) \cdot \text{Mark}_{\text{close}, d} + \text{Fees}_d$$

$$\text{NetPnL}_d = \text{GrossPnL}_d - \text{Turnover}_d \cdot f$$

其中 `Turnover_d` 为当日双边成交额之和，费率 `f` 默认取 A 股机构 ETF 全包佣金 `0.00006`（0.6 bps，无最低收费）；同时报告 `0.2 bps`（优惠做市档）与 `0 bps`（毛收益）。

跨 `D` 个交易日的年化 Sharpe 使用样本日标准差（`ddof = 1`）与 252 交易日年化：

$$\text{Sharpe} = \frac{\overline{\text{NetPnL}}}{\text{SD}_{\text{sample}}(\text{NetPnL})} \sqrt{252}$$

- **最大日内回撤（`intraday_dd`）**：在 15 秒网格权益曲线上计算最大峰谷差 $\max_t (\max_{s \le t} E_s - E_t)$。
- **最大累计回撤（`cumulative_dd`）**：在逐日收盘累计 PnL 序列上计算最大峰谷差。
- **等价满单成交次数（`real_full_fills`）**：$\frac{\sum_i q_i}{\text{qty}}$，即总成交股数除以单笔标准报价股数 `qty = max(100, floor(20000 / (mid * 100)) * 100)`。

## 2. ARR（`legacy` vs `v2`）模型口径

在零前视 `L3+U1` 订单簿上，每隔 `probe_interval_s = 15s` 在买卖双边偏移 `offsets = (0, 1, 2, 3, 4)` ticks 处投放生命周期 `ttl_s = 15s` 的影子探针，严格按 FIFO 队头先成交原则统计：

- **半价差捕获（`half_edge`）**：$\text{sign} \cdot (\text{mid}_0 - \text{limit})$，买单 $\text{sign} = +1$、卖单 $\text{sign} = -1$。
- **前瞻逆向选择（`as_px[h]`）**：成交后 `h ∈ {1, 5, 30}` 秒的逆向价格变动 $\text{sign} \cdot (\text{mid}_0 - \text{mid}_{t+h})$。
- **`ARR legacy`**：以 1 秒为步长、按独立泊松强度 $\lambda_b, \lambda_s$ 与 1 秒中间价标准差 $\sigma_{\text{px}}$ 运行向量化蒙特卡洛（`simulate_vectorized_mc`）。
- **`ARR v2`**：以 15 秒报价窗口为步长，引入四时段日内分布（`open / am_mid / pm_mid / close`）、每窗口实际成交率 `fill_prob`、一阶 Markov 成交持续性 `(p_stay_fill, p_enter_fill)` 与 Garman-Klass 分钟波动率 `sigma_gk_px`。

### 队列微结构状态（`queue_regimes`）

每个探针按挂单瞬间的本方盘口不平衡度 $\text{imb}_{\text{side}} = \text{sign} \cdot \frac{V_{\text{bid},1} - V_{\text{ask},1}}{V_{\text{bid},1} + V_{\text{ask},1}}$ 划分为三态：
- **`thin`**：$\text{imb}_{\text{side}} < -\frac{1}{3}$（本方队列明显薄于对手方，逆向选择高发区）
- **`balanced`**：$-\frac{1}{3} \le \text{imb}_{\text{side}} \le \frac{1}{3}$
- **`thick`**：$\text{imb}_{\text{side}} > \frac{1}{3}$（本方队列明显厚于对手方）

单因子归因中的关键队列边际差定义为：

$$\text{queue\_net\_edge\_gap} = \bigl(\text{edge}_{\text{thin}} - \text{AS}_{5\text{s},\,\text{thin}}\bigr) - \bigl(\text{edge}_{\text{thick}} - \text{AS}_{5\text{s},\,\text{thick}}\bigr)$$

该值越负，说明 `thick` 队列相对 `thin` 队列的净边际优势越大，越适合通过 OBI/OFI/L5 在 `thin` 时主动撤单的 `ASOFIMM` 策略。

## 3. 稳健档 vs ARR 档评测指标

### 对照 A（物理对齐）
- **Spearman ρ**：跨标的池的秩相关系数（平局采用平均秩）。
- **`MC / real SD`**：MC 模拟日 PnL 总体标准差与稳健档样本外真实日 PnL 总体标准差之比（报告中位数与均值）。
- **`MC / real full-fills`**：MC 日均成交单数与稳健档样本外日均 `real_full_fills` 之比。
- **`Coverage (P5–P95)` & `Below P5`**：在全部 $N_{\text{symbols}} \times D_{\text{test}}$ 个样本外标的-日上，真实日 PnL 落入 $[\text{MC}_{P5}, \text{MC}_{P95}]$ 与低于 $\text{MC}_{P5}$ 的比例。

### 对照 B（实战漏斗效力）
- **Top-K 召回率**：$\frac{|\text{ARR\_Top}_M \cap \text{Robust\_Top}_K|}{K}$，其中 $M \in \{5, 10\}$、$K \in \{3, 5\}$。
- **淘汰误杀率（FNR）**：设稳健档样本外 Sharpe 前 30% 标的集合为 $T_{30}$（数量 $\lceil 0.3 N \rceil$），被 ARR 判为 `rejected` 的集合为 $R$：
  - `fnr_of_rejected` $= \frac{|R \cap T_{30}|}{|R|}$（被淘汰品种中实际进入前 30% 的比例）
  - `fnr_of_top30` $= \frac{|R \cap T_{30}|}{|T_{30}|}$（真实前 30% 好品种被误杀的比例，漏斗理想目标为 `0%`）

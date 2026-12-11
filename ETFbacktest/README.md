# ETFbacktest v1.0

ETFbacktest 是面向 A 股（深交所）ETF L3 逐笔行情的高频做市回测与研究基础设施。你提供逐笔委托、逐笔成交、十档快照、策略逻辑和运行配置，ETFbacktest 在零前视因果时钟下重构全档订单簿，完成精确 FIFO 排队撮合、费用与持仓核算、压力测试和统计归档，将过程与结果保存为可追溯的文件。

- **输入**：深交所 L3 逐笔行情 Parquet（`order`、`trade`、`quote`），经流式 ETL 按 `(标的 × 交易日)` 拆分并通过订单守恒与日终对账校验。
- **重构**：零前视 `L3+U1` 全档订单簿，支持深交所 `U`（本方最优）与 `1`（对手方最优）特殊市价单实时定价还原（425 标的-日 1,969,378 / 1,969,378 = **100.00%** 十档匹配）。
- **回测**：两级研究架构 + 双引擎——Step-0 ARR v2 队列微结构诊断（Numba 加速 **0.045 s/日**，与 Python 逐字段误差 `< 1e-12`），直连稳健档 Numba 精确 L3 FIFO 主引擎（专用核 **0.092 s/日**，通用 `@njit` 核 **0.09–0.25 s/日**），并以 Python `Session` 作为 C9 真值基准与复杂原型沙箱。
- **验证**：订单守恒与十档回放对账、零前视因果检查、Numba vs Python 逐笔成交等价性（C9 100% 一致）、严格时间切分样本外验证。
- **输出**：Parquet 委托/成交/权益曲线明细、含配置哈希与对账结果的 JSON 汇总、以及 Markdown 评审与比对报告。

ETFbacktest 执行研究者给定的做市与风控逻辑，不负责自动发现信号或保证实盘收益。回测、对账与一致性检查通过，不代表策略具备样本外预测能力或可以实盘盈利。

![ETFbacktest — Research & Backtesting Workflow](docs/assets/workflow.svg)

纯净版的文件范围、目录职责和可复现入口见 [目录与封包说明](docs/DIRECTORY_MAP.md)。

## 目录

- [安装与首次运行](#安装与首次运行)
- [完整配置示例](#完整配置示例)
- [策略如何进入回测](#策略如何进入回测)
- [两级架构与双引擎选择](#两级架构与双引擎选择)
- [按需要运行](#按需要运行)
- [查看结果与实测基准](#查看结果与实测基准)
- [一致性与防泄漏检查](#一致性与防泄漏检查)
- [当前边界](#当前边界)

详细说明：[运行指南](docs/USAGE.md) · [配置字典](docs/CONFIGURATION.md) · [输入数据规范](docs/DATA.md) · [输出与排错](docs/OUTPUTS.md) · [统计口径](STATS.md)。

---

## 安装与首次运行

### 1. 安装依赖

使用 **Python 3.11+**（已在 Windows 与 Linux 验证；CI 使用 Python 3.11）。核心依赖为 `hftbacktest==2.4.4`、`numpy>=2,<2.3`、`pyarrow`、`pandas`、`PyYAML`、`numba`、`pydantic>=2,<3`，版本声明见 [pyproject.toml](pyproject.toml)。

克隆仓库并安装为可编辑包；建议将原始行情目录、拆分目录与缓存目录独立存放，不混入源码：

```bash
git clone https://github.com/YSZN-Ainvest/ETFbacktest.git
cd ETFbacktest

python -m venv .venv
# Linux / macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

安装完成后提供 `hft-bt` 命令行入口（等价于 `python -m hft_platform.cli`）。运行全套单元测试确认环境正常：

```bash
python -m unittest discover -s tests -q
```

### 2. 数据准备与单日回放核对

如果原始数据为按交易日存放的全市场 Parquet（如 `<raw_root>/20260901/{order,trade,quote}.parquet`），先使用流式 ETL 按 `(标的 × 交易日)` 拆分并执行订单守恒校验：

```bash
python tools/split_etf_data.py \
  --raw-root /path/to/raw_202609 \
  --out-root data/etf_split \
  --symbols 159915.SZ,159967.SZ,159792.SZ
```

拆分完成后，用 [replay_etf.py](replay_etf.py) 核对最优买卖价、成交笔数与总成交量是否与源数据 100% 一致：

```bash
python replay_etf.py data/etf_split/159915.SZ --date 20260901 --symbol 159915.SZ
```

### 3. 运行首次回测

复制 [configs/runs/fifo_comparison.yaml](configs/runs/fifo_comparison.yaml)，将 `data.raw_path_template` 指向拆分后的数据目录，执行单标的多模型对照回测：

```bash
hft-bt run --config configs/runs/fifo_comparison.yaml
```

若要在多标的、多交易日上运行高速稳健档做市回测或 ARR vs 稳健档样本外比对，参见下方[按需要运行](#按需要运行)。

---

## 完整配置示例

YAML 运行配置清晰区分数据、策略、风控、撮合规则与输出。以下是可直接运行的 `fifo_comparison.yaml` 全文（未省略任何配置块）；其中相对路径以该 YAML 文件所在目录为基准，日期、路径与费率需按实际环境调整：

| 配置段 | 先决定什么 | 详细说明 |
|---|---|---|
| `data` | 标的、交易所、日期、原始目录、行情延迟与事件缓存 | [数据参数](docs/CONFIGURATION.md#data) |
| `strategy` | 策略入口 `module:ClassName`、执行模式与策略参数 | [策略参数](docs/CONFIGURATION.md#strategy) |
| `risk_guard` | 价差/深度熔断、持仓上限、陈旧行情与冷却时间 | [风控参数](docs/CONFIGURATION.md#risk_guard) |
| `execution` | 规则文件、初始资金、延迟模型、排队模型与采样网格 | [撮合参数](docs/CONFIGURATION.md#execution) |
| `output` | 结果落盘目录 | [输出参数](docs/CONFIGURATION.md#output) |

```yaml
seed: 42
data:
  adapter: nas_tick_parquet_v1
  instrument: 159915.SZ
  exchange: SZSE
  dates: ['2026-09-01']
  raw_path_template: '../../data/etf_split/159915.SZ/{ymd}'
  feed_latency_ns: 1000000
  cache_dir: '../../.cache/hft_events'
strategy:
  entry_point: 'hft_platform.strategy:JoinAndCancel'
  mode: python
  params:
    order_qty: 100
risk_guard:
  config_path: ../risk/default.yaml
execution:
  rules_path: ../rules/instruments.yaml
  initial_cash: 1000000
  entry_latency_ns: 2000000
  resp_latency_ns: 2000000
  queue_models: [historical_fifo, conservative, power_prob_3]
  equity_grid_ns: 1000000000
output:
  dir: ../../outputs
```

所有公共字段的类型、默认值、校验规则见 [配置字典](docs/CONFIGURATION.md)。`configs/rules/instruments.yaml` 定义品种乘数、最小变动价位、手续费率、最低佣金与 T+0/T+1 制度；`configs/risk/default.yaml` 定义默认风控阈值。

---

## 策略如何进入回测

### 1. Python 四回调接口（`BaseStrategy`）

自定义策略继承 [BaseStrategy](src/hft_platform/strategy.py)，将 `module:ClassName` 填入 `strategy.entry_point`，构造函数按关键字接收 `params`。`on_start`、`on_market`、`on_timer`、`on_order_event` 四个回调均可返回指令序列：

```python
from hft_platform.strategy import BaseStrategy, OrderIntent, Cancel

class JoinBid(BaseStrategy):
    def __init__(self, order_qty=100):
        self.order_qty = order_qty

    def on_market(self, ctx, depth, trades):
        bids, asks = depth
        if bids and not ctx.position and not ctx.working:
            return [OrderIntent("BUY", bids[0][0], self.order_qty, "GTX")]
        return []
```

- **上下文 `ctx`**：只读暴露本地纳秒时钟 `now`、现金 `cash`、净持仓 `position`、在途委托编号 `working` 与可用资金。
- **行情 `depth` / `trades`**：`depth` 为买档与卖档只读价量元组；`trades` 为主动方向、价格与成交量元组。
- **指令类型**：支持 `LIMIT`、`GTX`（只做 Maker，触及对手盘自动撤单）、`IOC`；`Cancel(order_id)` 撤销指定委托；`ReferencePrice(price)` 向风控上报参考价。

### 2. 内置高频做市策略（`ASOFIMM` 与 `SymmetricMM`）

- **`SymmetricMM`**（[arr_mc.py](src/hft_platform/arr_mc.py)）：固定 15 秒周期挂撤的对称做市基准，用于物理对齐与 ARR 模型校准。
- **`ASOFIMM`**（[mm_strategy.py](src/hft_platform/mm_strategy.py)）：库存偏斜（Avellaneda-Stoikov）+ 订单流不平衡（OBI / OFI）+ 可选五档深度不平衡（`v2_l5`）与主动成交不平衡（`v2_tfi`）防逆向选择做市策略，支持 Python `Session` 与 Numba `fast_engine.py` 双引擎零差异运行。

### 3. Numba 加速路径（全链路 L3 FIFO 编译引擎）

[fast_engine.py](src/hft_platform/fast_engine.py) 提供两条全编译 `@njit` 入口（均配合 `.npz` 预编码缓存，彻底取代早期仅编译行情回调的 `strategy.mode: numba` 包装层）：

- **通用可插拔 `@njit` 引擎（`run_fast_strategy`）**：直接将用户编写的 `@njit` 策略函数内联进 L3 FIFO 撮合循环，默认支持同时管理 **64 笔**在途/挂单委托，完整覆盖 **`GTX`（只做 Maker）、`LIMIT`（先吃单后挂单）、`IOC`（立即成交其余撤单）与按单号 `CANCEL`**，并在 `159915.SZ` 真实行情上与 Python `Session` 实现 **3,028 / 3,028 笔（`jit_join_and_cancel`）与 820 / 820 笔（`jit_multi_level_grid`）100% 逐笔一致**，热核耗时 **~0.25–0.26 秒/日**。内置 4 个 `@njit` 策略范例：`jit_smoke_taker`、`jit_join_and_cancel`、`jit_multi_level_grid`、`jit_limit_cross_and_rest`。
- **专用做市编译核（`run_fast_day`）**：针对 `ASOFIMM` 全变体与 `SymmetricMM` 做极致特化优化，单标的单日热启动中位耗时 **0.092 秒**（6 核并行 **0.030 秒/日**），与 Python `Session` 逐笔成交 **100% 一致**。

---

## 两级架构与双引擎选择

随着 Numba 精确 L3 FIFO 引擎将单日耗时压缩至 **0.092 s**（6 核并行 **0.030 s/日**），原本有近似误差的“快速档”已不再需要。平台精简为清晰的两级架构：**Step-0 仅做微结构诊断与淘汰，所有实盘候选结论均由 Numba 精确 L3 FIFO 主引擎直接精测，并以 Python `Session` 作为 C9 真值对拍基准与复杂规则沙箱**。

![ETFbacktest — Two-Tier Architecture](docs/assets/tiers_order.svg)

| 维度 | Step-0 ARR (`arr_mc / arr_screen`) | 稳健档 Numba 主引擎 (`fast_engine`) | Python `Session` 真值基准与沙箱 (`engine / fifo`) |
|---|---|---|---|
| 定位 | 标的池微结构诊断与第 0 步淘汰 | 生产级大规模精确回测主力 | C9 逐笔对拍真值基准 + 复杂原型/审计沙箱 |
| 订单簿来源 | 零前视 `L3+U1` + 15s 影子探针 | 零前视 `L3+U1` 全档精确 FIFO | 零前视 `L3+U1` 全档精确 FIFO（或概率队列对照） |
| 延迟模型 | 0 延迟探针（微结构诊断） | `1/2/2 ms` 恒定延迟 | `1/2/2 ms` 或实测 NPZ 延迟分布（`latency_path`） |
| 支持策略 | 对称 15s 探针 + `thin/thick` 队列统计 | 任意 `@njit` 策略（64 单 `GTX/LIMIT/IOC/CANCEL`）& 内置 `ASOFIMM`/`SymmetricMM` | 任意纯 Python `BaseStrategy`（支持外部 ML 库与期货规则） |
| 单标的-日耗时 | **0.045 s（Numba `fast_arr` 核）** / 3–6 s（Python） | **0.092 s（专用核）/ 0.09–0.25 s（通用 `@njit` 核）** | ~3–8 s |
| 适用问题 | 哪些 ETF 的 `thick - thin` 队列微结构值得做市？ | 25+ 标的跨月全量严谨 OOS 评估与参数优化 | C9 逐笔验收、非标风控/期货规则、ML 策略原型 |

### 为什么必须使用零前视 `L3+U1` 订单簿？

深交所原始 `quote.parquet` 快照时间戳普遍领先同毫秒 `order/trade` 逐笔流数百毫秒，直接以快照驱动策略会引入隐性未来信息泄漏。稳健档默认通过 `fifo.build_l3_market_events(..., price_special_orders=True)` 仅根据已到达的逐笔委托与逐笔成交因果重构盘口，并对深交所 `U`（本方最优）与 `1`（对手方最优）特殊市价单实时还原成交价位，彻底消除快照前视偏差。

---

## 按需要运行

| 场景 | 命令 |
|---|---|
| 运行全套单元测试（125 项） | `python -m unittest discover -s tests -q` |
| 原始全市场数据流式拆分与对账 | `python tools/split_etf_data.py --raw-root <raw> --out-root data/etf_split` |
| 单日逐笔回放与十档/成交核对 | `python replay_etf.py data/etf_split/159131.SZ --date 20260901 --symbol 159131.SZ` |
| YAML 单标的完整回测与对账报告 | `hft-bt run --config configs/runs/fifo_comparison.yaml` |
| Step-0 ARR v2 标的池筛查 | `python tools/run_arr_screen.py --split-root data/etf_split --workers 6` |
| 稳健档 vs ARR 档样本外比对（25 ETF） | `python tools/compare_arr_vs_robust.py --split-root data/etf_split --workers 6` |
| Numba 引擎速度与 C9 一致性压测 | `python tools/benchmark_numba_engine.py --workers 6` |
| 稳健档多延迟/费率压力测试 | `python tools/run_mm_stress.py --split-root data/etf_split` |
| 生成阶段汇总评审包 | `python tools/build_review_pack.py` |

### 数值精度与账本一致性

- **Python 稳健档账本（[ledger.py](src/hft_platform/ledger.py)）**：现金、成交金额与佣金全程采用 Python `Decimal` 精确十进制计算，`trades.parquet` 同时保留 `value_exact` 精确文本列；日终强制撤单并完成今昨仓结转与现金勾稽断言。
- **Numba 编译引擎（[fast_engine.py](src/hft_platform/fast_engine.py)）**：价格统一转为整数毫（`× 10000`），现金与佣金以精确整数分子/分母有理数运算（`Decimal.as_integer_ratio()`），消除浮点舍入漂移，保证与 Python `Session` 在全量 2,164 笔成交上 **价、量、时、单号、净盈亏 100% 一致**。
- **指标与统计计算**：波动率、Spearman 秩相关、MC 模拟与 Sharpe 使用 `float64` 双精度。

---

## 查看结果与实测基准

以下所有基准数据均来自 **2026 年 9 月深交所 25 只高活跃 ETF × 17 个干净交易日**（已剔除 4 个原始行情丢包异常日 `20260915 / 20260917 / 20260921 / 20260923`，共 **425 个已校验标的-日**）的真实回测记录。

### 1. Numba L3 FIFO 稳健档性能与等价性基准

在 8 只核心 ETF × 17 天（共 136 标的-日，`v1_as_ofi` 策略、`1/2/2 ms` 延迟、零前视 `L3+U1`）上实测：

| 指标 | 实测结果 | 说明 |
|---|---|---|
| 专用核 C9 逐笔一致性（`ASOFIMM` vs Python `Session`） | **2,164 / 2,164 (100.00%)** | `159915 / 159967 / 159792` 逐笔价格、数量、时间戳全一致 |
| 通用核 C9 逐笔一致性（`run_fast_strategy` vs `Session`） | **3,028 + 820 (100.00%)** | `159915.SZ` `jit_join_and_cancel` (0.26 s) 与 `jit_multi_level_grid` (0.25 s) 逐笔全一致 |
| 136 标的-日净盈亏误差 | **0.00 CNY (136/136 精确一致)** | 与 Python `Decimal` 账本逐日完全对齐 |
| 单进程热启动中位耗时 | **0.092 s / 标的-日** | 136/136 全部 ≤ 0.50 s |
| 6 进程并行总耗时（136 标的-日） | **4.12 s（0.030 s / 标的-日）** | 等效每秒处理 33 个完整 L3 交易日 |

### 2. 稳健档 vs ARR 档（`legacy` vs `v2`）严格样本外比对

**实验设定**：25 只 ETF，前 9 个交易日（`20260901–20260911`）仅用于 ARR 校准，后 8 个交易日（`20260914–20260930`）在稳健档运行样本外验证（`1/2/2 ms` 延迟、`0.6 bps` 双边费率、`20,000 CNY` 单笔报价、`5×` 库存上限，共 800 策略-日）。

**对照 A：同策略物理对齐（ARR vs 稳健档 `baseline_sym` OOS，200 标的-日）**

| 指标 | ARR legacy | ARR v2 | 解读 |
|---|---:|---:|---|
| Spearman ρ（MC PnL vs 实际 PnL） | 0.4385 | 0.4277 | 同策略物理排序均在 0.43–0.49 |
| Spearman ρ（MC Sharpe vs 实际 Sharpe） | 0.4923 | 0.4531 | 同策略排序能力接近 |
| `MC / real SD`（中位数 / 均值） | 1.657 / 2.000 | **0.856 / 1.055** | v2 显著修复了 legacy 2× 的波动率高估 |
| `MC / real full-fills`（中位数 / 均值） | 7.825 / 7.871 | **5.409 / 5.741** | 无库存阻断探针仍高估实际成交约 5.4× |
| `Coverage (P5–P95)` | 76.0% | 54.0% | 因成交高估导致负期望分布左移，实盘多高于 P95 |
| `Below P5` | 0.5% | **5.0%** | v2 左尾 5% 风险校准完全精准 |

**对照 B：实战漏斗效力（ARR vs 稳健档 `ASOFIMM` OOS）**

| 因子 / 漏斗规则（校准期 9 天计算） | `asofi_medium` OOS Sharpe ρ | `asofi_strong_skew` OOS Sharpe ρ | `asofi_v2_l5` OOS Sharpe ρ | 漏掉真实前 30% (`FNR of top30`) |
|---|---:|---:|---:|---:|
| 现行 ARR `mc_sharpe` / `classify()` (v2) | `+0.0777` | `+0.0492` | `-0.0592` | **87.5% (7/8 误杀)** |
| 现行 ARR `formula_pnl_5s` (v2) | `-0.2692` | `-0.2608` | `-0.3692` | 反向相关 |
| **`-queue_net_edge_gap` (`thick - thin` 净边际差)** | **`+0.7092`** | **`+0.6569`** | **`+0.7200`** | **12.5%（淘汰后 40% 仅漏 1/8）** |

> **关键研究结论**：朴素对称做市（`baseline_sym`）在 `thin` 队列时承受剧烈逆向选择，导致基于无过滤探针的 `formula_pnl_5s` 与 `ASOFIMM` 实战表现呈负相关；而 `ASOFIMM` 的核心收益恰恰来自在 `thin` 队列撤单、在 `thick` 队列吃价差。因此 **`thick - thin` 队列净边际差（`-queue_net_edge_gap`）** 是唯一经样本外验证的强有效第 0 步选品因子（`ρ = 0.66–0.72`）。

### 3. 输出目录结构

单次 `hft-bt run` 生成独立时间戳运行目录，所有明细通过 `(model, date, order_id)` 关联：

```text
outputs/<run_id>/
├── orders.parquet           # 委托流水（含到达/撤单/拒绝/状态变迁）
├── trades.parquet           # 成交明细（含精确十进制 value_exact 与费用）
├── equity_curve.parquet     # 按配置网格采样的权益与持仓曲线
├── summary.json             # 输入指纹、配置哈希、熔断统计、收益与勾稽差额
└── report.md                # 可读摘要报告（如启用评审包）
```

批量比对与研究脚本输出至 `outputs/`（如 `arr_vs_robust_report.json` / `arr_vs_robust_report.md`），详细字段定义与排错见 [输出与排错](docs/OUTPUTS.md)。

---

## 一致性与防泄漏检查

平台内置四类强制性工程校验，对应单元测试全部纳入 `tests/`：

| 检查项 | 要回答的问题 | 验证方式 | 核心入口 |
|---|---|---|---|
| **订单守恒与十档回放** | 逐笔委托与成交能否 100% 还原盘口与全日成交？ | 逐单追踪剩余量，核对每张快照 BBO 与全日成交笔数/总量 | `replay_etf.py` · `fifo_audit.py` |
| **零前视因果与 U1 定价** | 策略是否偷看了未来快照或未发生的价格？ | 仅从因果逐笔流重构盘口并实时还原深交所 `U/1` 市价单 | `test_l3_feed.py` · `test_u1_pricing.py` |
| **双引擎 C9 等价性** | Numba 专用核与通用核是否与 Python 精确引擎完全一致？ | 同日同配置对比逐笔成交价、量、时、订单号与最终净盈亏 | `test_fast_engine.py` · `test_fast_strategy.py` |
| **时间切分防泄漏** | 校准参数与筛查特征是否泄漏留出期信息？ | 强制校验校准日与留出日严格无交集（`max(train) < min(test)`） | `test_arr_vs_robust.py` · `test_mm_stress.py` |

```bash
# 运行全部 125 项一致性、账本、撮合、频率合规与防泄漏测试
python -m unittest discover -s tests -v
```

---

## 当前边界

1. **市场与品种覆盖**：当前真实 L3 逐笔数据与特殊市价单（`U/1`）完整核验范围为 **深交所 ETF（`159xxx.SZ`）**；上交所 ETF 逐笔与期货仅在账本/规则单元测试层验证，尚未经实盘逐笔全量核对。
2. **源数据物理时间戳粒度**：深交所原始 `order/trade` 表时间戳为 **10 ms** 物理粒度（`ts % 10 == 0`），因此总往返延迟小于 10 ms 的档位（如 `1/2/2 ms`）在同 10 ms 窗内撮合结果相近，跨过 10 ms 边界（如 `5/10/10 ms`）后延迟敏感度才显著显现；同毫秒跨表排序仍是建模假设。
3. **异常交易日**：原始数据中若存在盘中丢包导致订单不守恒的交易日（如 `202609` 中的 `BAD_DATES`），ETL 与校验层会显式标记为未通过并排除，严禁带病回测。
4. **净值与持仓口径**：高频做市回测默认采用 **日内重置 + 固定底仓 T+0 净盈亏口径**（剥离底仓隔夜涨跌），默认费率为机构全包 `0.6 bps`（并提供 `0.2 bps` 优惠档与 `0 bps` 毛收益对照），不模拟跨日复利加仓或融资融券约束。
5. **研究责任边界**：回测与对账通过仅证明历史撮合与统计计算无误，不构成实盘盈利保证；实盘需额外评估交易所限频、柜台延迟抖动与冲击成本。

---

[开发与验收规范](CONTRIBUTING.md) · [版本记录](CHANGELOG.md) · [目录与封包说明](docs/DIRECTORY_MAP.md) · [统计口径](STATS.md)

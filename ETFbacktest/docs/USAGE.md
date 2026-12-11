# 运行指南

本文档覆盖从原始数据准备到全套研究实验与验证的完整操作流程。

## 1. 环境准备

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

python -m pip install -e .
python -m unittest discover -s tests -q
```

如果使用本地独立运行时目录（未安装到系统 site-packages），请显式设置 `PYTHONPATH` 包含 `src` 与 `tools`。

## 2. 流式 ETL 与数据校验

原始全市场 Parquet 按交易日存放于 `<raw_root>/<YYYYMMDD>/{order,trade,quote}.parquet`。使用流式拆分工具提取目标 ETF 并执行逐单订单守恒校验：

```bash
python tools/split_etf_data.py \
  --raw-root /path/to/raw_202609 \
  --out-root data/etf_split \
  --symbols 159915.SZ,159967.SZ,159792.SZ
```

每个通过校验的 `(symbol, ymd)` 目录会生成校验清单（`verified.json`）。对任意标的-日可执行独立回放核对：

```bash
python replay_etf.py data/etf_split/159915.SZ --date 20260901 --symbol 159915.SZ
```

正常输出示例（最优买卖价、成交笔数、成交量三项均须精确相等）：

```json
{"symbol": "159131.SZ", "snapshots": 2398, "events": 31752, "bbo_checked": 2398, "bbo_matched": 2398, "trades": 16415, "engine_trades": 16415, "source_volume": 616029000, "engine_volume": 616029000}
```

## 3. 单标的多模型回测（`hft-bt`）

修改 [configs/runs/fifo_comparison.yaml](../configs/runs/fifo_comparison.yaml) 中的 `data.raw_path_template` 与 `data.dates`，运行：

```bash
hft-bt run --config configs/runs/fifo_comparison.yaml
```

该命令会在 `outputs/<timestamp>_<hash>/` 下依次运行配置的 `queue_models`（如 `historical_fifo`、`conservative`、`power_prob_3`），并输出委托、成交、权益曲线 Parquet 表与 `summary.json`。

## 4. 高速 Numba 稳健档与一致性核验

`src/hft_platform/fast_engine.py` 首次运行时会自动将每个 `(symbol, ymd)` 预编码为紧凑的 `.npz` 文件存入 `.cache/fast_days/`，并缓存 Numba 编译产物：

```bash
# 运行速度基准与 C9 逐笔一致性核验（vs Python Session）
python tools/benchmark_numba_engine.py --workers 6
```

在自定义 Python 脚本中调用单日高速回测：

```python
from pathlib import Path
from hft_platform import fast_engine
from hft_platform.mm_strategy import ASOFIMM
from hft_platform.arr_mc import order_qty

day = fast_engine.load_fast_day(Path("data/etf_split/159915.SZ/20260901"), cache_dir=".cache/fast_days")
qty = order_qty(day.first_mid)
strat = ASOFIMM(qty, 5 * qty, 5 * qty, 0.001, skew_ticks=1.0, imb_threshold=0.50, ofi_threshold=0.35, l5_enabled=True)
res = fast_engine.run_fast_day(
    day,
    strategy=strat,
    feed_latency_ns=1_000_000,
    execution={"model": "historical_fifo", "entry_latency_ns": 2_000_000, "resp_latency_ns": 2_000_000, "equity_grid_ns": 15 * 10**9},
    price_special_orders=True,
    aligned_timer=True,
    commission=0.00006,
)
print(res["net_pnl"], res["fills"])
```

### 运行自定义通用 `@njit` 策略（`run_fast_strategy`）

支持任意 `@njit` 回调、默认 64 笔同时在途委托及 `GTX / LIMIT / IOC / CANCEL` 全部指令类型：

```python
from pathlib import Path
import numpy as np
from hft_platform import fast_engine

day = fast_engine.load_fast_day(Path("data/etf_split/159915.SZ/20260901"), cache_dir=".cache/fast_days")
res = fast_engine.run_fast_strategy(
    day,
    fast_engine.jit_multi_level_grid,
    params=np.array([100.0, 10.0], dtype=np.float64),  # [qty, tick_int]
    base_inventory=1000,
    feed_latency_ns=1_000_000,
    execution={"model": "historical_fifo", "entry_latency_ns": 2_000_000, "resp_latency_ns": 2_000_000, "equity_grid_ns": 15 * 10**9},
    commission=0.00006,
)
print(res["net_pnl"], res["fills"])
```

## 5. 稳健档 vs ARR 档样本外比对

严格按时间切分（默认前 9 个干净交易日校准 ARR `legacy` & `v2`，后 8 个干净交易日在稳健档运行 `baseline_sym` 与三组 `ASOFIMM` 样本外验证）：

```bash
python tools/compare_arr_vs_robust.py \
  --split-root data/etf_split \
  --arr-engine numba \
  --train-days 9 \
  --n-paths 2000 \
  --fee-rate 0.00006 \
  --workers 6
```

默认 `--arr-engine numba` 直接复用 `--fast-cache-dir` 的 `FastDay` `.npz` 缓存（单日热核 **0.045 s**，与 `--arr-engine python` 逐字段一致），结果默认写入 `outputs/arr_vs_robust_report.json` 与 `outputs/arr_vs_robust_report.md`。

## 6. 压力测试与评审包

```bash
# 延迟、费率与时间切分压力测试
python tools/run_mm_stress.py --split-root data/etf_split --workers 6

# 生成阶段汇总评审包
python tools/build_review_pack.py
```

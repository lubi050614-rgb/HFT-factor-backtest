# 输出与排错

本文档说明 `hft-bt run`、Numba 稳健档以及 `tools/compare_arr_vs_robust.py` 的输出结构与常见排查方法。

## 1. `hft-bt run` 运行目录结构

每次执行 `hft-bt run --config <yaml>` 在 `output.dir` 下创建独立子目录：

```text
outputs/<run_id>/
├── orders.parquet           # 全部委托记录
├── trades.parquet           # 全部成交明细（含精确十进制 value_exact）
├── equity_curve.parquet     # 按 equity_grid_ns 采样的权益与持仓轨迹
└── summary.json             # 配置哈希、数据质量、熔断计数、各模型绩效与账本勾稽
```

### 关键字段说明

- **`orders.parquet`**：`model`、`date`、`order_id`、`side`、`price`、`qty`、`tif`、`status`、`submit_ts`、`exchange_ts`、`resp_ts`。
- **`trades.parquet`**：`model`、`date`、`order_id`、`side`、`price`、`qty`、`fee`、`value_exact`（精确十进制成交额文本）、`source_order_id`、`source_trade_id`。
- **`equity_curve.parquet`**：`model`、`date`、`ts`、`cash`、`position`、`mark`、`equity`。
- **`summary.json`**：
  - `config_hash` / `input_fingerprint`：确保实验可追溯；
  - `robust_results_eligible`：盘中快照与逐笔累计量完全对齐时为 `true`，否则仅用于诊断；
  - `reconciliation_diff`：账本期末现金与逐笔成交/费用勾稽差额（正常严格为 `0`）。

## 2. `compare_arr_vs_robust.py` 产物

默认写出：
- `outputs/arr_vs_robust_report.json`：包含 `config`、`dates`、`train_dates`、`test_dates`、`arr.{legacy,v2}`、`robust.{baseline_sym,asofi_medium,asofi_strong_skew,asofi_v2_l5}`、`comparison_a`、`comparison_b`。
- `outputs/arr_vs_robust_report.md`：包含对照 A 物理对齐表、对照 B（三个 `ASOFIMM` 策略）Top-K 召回率、淘汰误杀率与误杀标的明细、单因子归因表，以及逐标的汇总表。

## 3. 常见问题排查

| 现象 / 报错 | 原因 | 处理方式 |
|---|---|---|
| `ValueError: Expected verified split for ...` | 目标 `(symbol, ymd)` 目录缺少 `verified.json` 或未通过订单守恒校验 | 使用 `tools/split_etf_data.py` 重新拆分，或确认该日是否属于 `BAD_DATES` |
| `ValueError: both train and holdout must contain verified common dates` | 标的池共同干净日期数量不足以按 `--train-days` 切分 | 调小 `--train-days` 或检查各标的在 `data/etf_split/` 下是否完整 |
| `robust_results_eligible: false` | 原始 `quote.parquet` 与 `order/trade` 盘中累计量存在错位或丢包 | 检查 `replay_etf.py` 核对结果，剔除异常日并优先使用零前视 `L3+U1` 订单簿 |
| Numba 首次运行耗时数秒 | `@njit(cache=True)` 首次编译与 `.cache/fast_days/*.npz` 首次生成 | 属正常冷启动行为，后续热启动中位耗时为 `0.092 s/日` |
| `ModuleNotFoundError: No module named 'hft_platform'` | 未执行 `pip install -e .` 或未将 `src` 加入 `PYTHONPATH` | 激活虚拟环境执行 `python -m pip install -e .` |

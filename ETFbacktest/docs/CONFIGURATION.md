# 配置字典

ETFbacktest 的主回测入口 `hft-bt run --config <path.yaml>` 通过 Pydantic（[config.py](../src/hft_platform/config.py)）进行强类型校验；相对路径以 YAML 文件所在目录为基准。

## `data`

| 字段 | 类型 | 默认值 / 要求 | 说明 |
|---|---|---|---|
| `adapter` | `str` | `nas_tick_parquet_v1` | 数据适配器名称或 `module:function` 自定义入口 |
| `instrument` | `str` | 必填 | 标的代码，如 `159915.SZ` |
| `exchange` | `str` | 必填 | 交易所代码，如 `SZSE` |
| `dates` | `list[str]` | 必填 | ISO 日期列表，如 `['2026-09-01']` |
| `raw_path_template` | `str` | 必填 | 行情目录模板，支持 `{year}`、`{ym}`、`{ymd}` 占位符 |
| `feed_latency_ns` | `int` | 必填（无 `local_ts` 时） | 行情单向接收延迟（纳秒），稳健档标准为 `1000000`（1 ms） |
| `cache_dir` | `str` | 可选 | 预处理事件缓存目录 |

## `strategy`

| 字段 | 类型 | 默认值 / 要求 | 说明 |
|---|---|---|---|
| `entry_point` | `str` | 必填 | `module:ClassName`（Python `BaseStrategy` 入口） |
| `mode` | `str` | `python` | 固定为 `python`（高速 Numba 策略请直接调用 `fast_engine.run_fast_strategy` 或 `run_fast_day`） |
| `params` | `dict` | `{}` | 透传给策略构造函数的关键字参数 |

### 内置 `ASOFIMM` 常用参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `skew_ticks` | `1.0` | 满仓时的报价偏斜 tick 数（`medium=1.0`, `strong_skew=2.0`） |
| `imb_threshold` | `0.50` | 一档盘口量不平衡度（OBI）撤单阈值 |
| `ofi_threshold` | `0.35` | 订单流不平衡度（OFI）撤单阈值 |
| `ofi_enabled` | `true` | 是否开启 OBI/OFI 逆向选择防护 |
| `l5_enabled` / `l5_threshold` | `false` / `0.55` | 是否开启五档深度不平衡（`v2_l5`）撤单防护 |
| `tfi_enabled` / `tfi_threshold` | `false` / `0.60` | 是否开启主动成交不平衡（`v2_tfi`）撤单防护 |

## `risk_guard`

配置文件见 [configs/risk/default.yaml](../configs/risk/default.yaml)：

| 字段 | 默认值 | 说明 |
|---|---:|---|
| `spread_warn_ticks` | `3` | 盘口价差告警阈值（ticks），触发降级风控（只允许减仓） |
| `spread_burst_ticks` | `8` | 盘口价差熔断阈值（ticks），触发全撤与冷却 |
| `depth_crit_ratio` | `0.2` | 买/卖一档深度跌破 EMA 基线比例的熔断阈值 |
| `max_position` | `100000` | 硬持仓上限（股），超出拒绝新单 |
| `stale_ns` | `10000000000` | 行情超时熔断阈值（10 秒） |
| `cooldown_ns` | `1000000000` | 熔断后冷却恢复时间（1 秒） |
| `max_msgs_per_sec` | `null`（关闭） | 可选：1 秒滑动窗口内最大报+撤单笔数（如 `300`），仅拦截非减仓新单，不拦撤单 |
| `max_daily_msgs` | `null`（关闭） | 可选：单日累计最大报+撤单笔数（如 `20000`），仅拦截非减仓新单，不拦撤单 |
| `max_cancel_ratio` | `null`（关闭） | 可选：撤单率上限 `cancels_sent / orders_sent`（如 `0.80`） |
| `min_orders_for_cancel_ratio` | `200` | 撤单率门控生效所需的最小累计报单数 |
| `msg_fee` | `0.0` | 可选：每笔报/撤单的固定流量费（元/笔，如 `0.1`），计入 `msg_fee_total` 并从 `net_pnl` 扣除 |

## `execution`

| 字段 | 类型 / 默认值 | 说明 |
|---|---|---|
| `rules_path` | 必填 | 品种规则 YAML（见 [configs/rules/instruments.yaml](../configs/rules/instruments.yaml)） |
| `initial_cash` | `float` | 初始资金（元），稳健档做市默认 `5_000_000` |
| `entry_latency_ns` | `int` | 下单/撤单到达交易所的单向延迟（纳秒），默认 `2000000`（2 ms） |
| `resp_latency_ns` | `int` | 交易所回报返回策略的单向延迟（纳秒），默认 `2000000`（2 ms） |
| `latency_path` | 可选 | 实测延迟分布 NPZ 文件路径（含 `req_ts/exch_ts/resp_ts`） |
| `queue_models` | `list[str]` | 可选 `historical_fifo`、`conservative`、`power_prob_3` |
| `equity_grid_ns` | `int` | 权益曲线采样与定时器间隔（纳秒，如 `1000000000` 或 `15000000000`） |
| `price_special_orders` | `bool` (`true`) | 是否启用深交所 `U/1` 特殊市价单实时价格还原 |

## `output`

| 字段 | 说明 |
|---|---|
| `dir` | 回测产物根目录，每次运行自动创建独立子目录 |

## `compare_arr_vs_robust.py` 常用命令行参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--split-root` | `data/etf_split` | 已校验的单标的拆分数据目录 |
| `--train-days` | `9` | 前段 ARR 校准交易日数（其余干净日自动作为稳健档留出期） |
| `--n-paths` | `2000` | ARR 蒙特卡洛路径数 |
| `--seed` | `42` | 随机种子 |
| `--fee-rate` | `0.00006` | 双边佣金率（0.6 bps，无最低收费） |
| `--min-stability-ratio` | `0.5` | ARR `top30_day_ratio` 稳定性门槛 |
| `--arr-engine` | `numba` | ARR 校准引擎：`numba`（默认，复用 `--fast-cache-dir`，热核 0.045 s/日）或 `python`（参考真值） |
| `--workers` | `6` | 多进程并发数 |
| `--symbols` | 全部已校验标的 | 可选逗号分隔标的子集 |

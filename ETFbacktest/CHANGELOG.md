# 版本记录（Changelog）

本项目版本演进均基于仓库真实提交记录与已验证的测试基线。

## v1.0.0（2026-12）

- **文档体系升级**：按生产级研究平台标准重构 `README.md`，新增 SVG 架构与漏斗示意图、`STATS.md`、`CONTRIBUTING.md` 及 `docs/` 完整文档集。
- **Numba L3 FIFO 高速引擎（专用核 + 通用可插拔核）**（`src/hft_platform/fast_engine.py`）：
  - 专用核 `run_fast_day`：8 标的 × 17 天（136 标的-日）热启动中位耗时 **0.092 s/日**，6 核并行 **4.12 s（0.030 s/日）**，与 Python `Session` 在 2,164 笔成交上 **100.00% C9 一致**；
  - 通用可插拔核 `run_fast_strategy`：支持任意 `@njit` 策略回调、默认 64 笔并发委托与 `GTX / LIMIT / IOC / CANCEL` 完整指令集，`159915.SZ` 真实行情上与 Python `Session` 在 `jit_join_and_cancel`（3,028 笔，0.26 s）与 `jit_multi_level_grid`（820 笔，0.25 s）上 **100.00% C9 一致**；
  - 退役早期仅编译行情回调的 `strategy.mode: numba` 包装层及近似快速档（`fast_tier.py`），收口为「Step-0 微结构诊断 → Numba 精确 L3 FIFO 主引擎（Python `Session` 作为 C9 真值基准与原型沙箱）」清晰架构。
- **ARR v2 校准与稳健档样本外比对**（`arr_mc.py`、`arr_screen.py`、`tools/compare_arr_vs_robust.py`）：
  - 引入 15s 窗口成交率、日内四时段、一阶 Markov 持续性、Garman-Klass 波动率与 `thin/balanced/thick` 队列微结构统计；
  - 完成 25 只深交所 ETF × 17 个干净日（9 天校准 / 8 天留出）严格样本外比对，发现 `queue_net_edge_gap` 与 `ASOFIMM` 样本外 Sharpe 的强秩相关性（`ρ = -0.66 ~ -0.72`）。
- **Numba 加速版 ARR 校准引擎**（`src/hft_platform/fast_arr.py`）：
  - 直接复用稳健档 `FastDay` `.npz` 缓存，将 15s 影子探针、FIFO 队头判定、`thin/balanced/thick` 队列状态、日内四时段、1/5/30s 前瞻逆向选择及 `eta / sign_ac1 / sigma_gk_px` 整体编译至 `@njit(cache=True)`；
  - `159915.SZ 20260901` 实测热核 **0.045 s/日**（完整估算 **0.061 s/日**），跨 5 档偏移所有整数计数完全一致、浮点误差 `< 1e-12`，并已设为 `compare_arr_vs_robust.py` 默认引擎（`--arr-engine numba`）。
- **报撤单频率合规审计、硬门控与可选流量费**（`config.py`、`risk.py`、`engine.py`、`runner.py`、`fast_engine.py`）：
  - 在 Python `Session`、`run_fast_day` 与 `run_fast_strategy` 中统一提供 8 项合规审计指标（`orders_sent / cancels_sent / total_msgs / peak_1s_msgs / cancel_ratio / fill_to_order_ratio / rate_limit_rejects / msg_fee_total`）及组合级跨标的聚合函数 `aggregate_portfolio_compliance`；
  - `RiskConfig` 新增可选 `max_msgs_per_sec`（1s 滑动窗）、`max_daily_msgs`、`max_cancel_ratio`（含 `min_orders_for_cancel_ratio`）与 `msg_fee`；门控只拦截非减仓新单，绝不阻断撤单与风控减仓，并与 Numba 引擎 100% C9 一致。
- **测试套件扩充**：单元测试为 **125 / 125 全部通过**（新增 `test_rate_limit.py` 8 项频率合规、门控、流量费与双引擎 C9 一致性测试）。

## v0.2.0（2026-11）

- **流式 ETL 与全市场 L3+U1 还原**：新增 `etl.py`、`tools/split_etf_data.py` 与 `fifo.py` 的 `price_special_orders`（深交所 `U/1` 特殊市价单实时还原，425 标的-日十档还原率 100.00%）和零前视 `build_l3_market_events`。
- **高频做市策略与多档位框架**：新增 `ASOFIMM`（`v1_as_ofi / v2_l5 / v2_tfi / v2_full`）、快速档 `fast_tier.py`、压力测试 `tools/run_mm_stress.py` 与评审包 `review_pack.py`。
- **仓库净化**：分离研究阶段临时产出，保持 `main` 分支仅包含引擎本体、工具、配置与测试。

## v0.1.0（2026-10）

- **一期引擎基线**：完成 `engine.py`、`ledger.py`、`risk.py`、`latency.py`、`strategy.py`、`replay_etf.py` 与 `hft-bt` CLI，支持 HftBacktest 队列模型与 `historical_fifo` 单日回放对账。

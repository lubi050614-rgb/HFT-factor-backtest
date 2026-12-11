# 目录与封包说明

本文档说明 `ETFbacktest` 纯净版仓库的目录结构、核心模块职责以及可复现入口。仓库仅保留回测引擎本体、配置模板、工具脚本、单元测试与说明文档，不包含原始行情数据、缓存文件或研究阶段产出报告。

## 顶层目录树

```text
ETFbacktest/
├── README.md                       # 项目首页、架构说明与实测基准
├── STATS.md                        # 统计指标、ARR 公式与漏斗评测口径
├── CHANGELOG.md                    # 版本演进记录
├── CONTRIBUTING.md                 # 开发规范与验收清单
├── pyproject.toml                  # 包声明、依赖版本与 hft-bt 入口
├── replay_etf.py                   # 单日逐笔回放与十档/成交核对 CLI
├── ETF逐笔行情数据字典.md            # 深交所逐笔原始字段字典
├── 高频回测平台_AI搭建计划_v2.md      # 架构设计与阶段验收基线
├── configs/
│   ├── risk/default.yaml           # 默认风控阈值（价差/深度/持仓/熔断）
│   ├── rules/instruments.yaml      # 品种规则（乘数、tick、佣金、T+0/T+1）
│   └── runs/                       # 单标的回测示例配置
├── docs/
│   ├── assets/                     # SVG 架构与漏斗示意图
│   ├── DIRECTORY_MAP.md            # 本文件
│   ├── USAGE.md                    # 详细运行指南
│   ├── CONFIGURATION.md            # 完整配置字典
│   ├── DATA.md                     # 输入数据规范与 ETL 说明
│   └── OUTPUTS.md                  # 输出表结构与排错指南
├── src/hft_platform/               # 核心引擎源码
├── tools/                          # 批量研究、压测与评审脚本
└── tests/                          # 125 项单元测试与样例夹具
```

## 核心源码模块（`src/hft_platform/`）

| 模块 | 职责 |
|---|---|
| `etl.py` | 流式按 `(标的 × 交易日)` 拆分全市场 Parquet，并执行订单守恒与日终对账 |
| `data.py` | 行情适配器、字段标准化、质量统计与本地事件缓存 |
| `fifo.py` | `HistoricalBook` 全档精确 FIFO、`price_special_orders`（深交所 `U/1` 还原）与零前视 `build_l3_market_events` |
| `fifo_audit.py` | 盘中快照与逐笔累计成交量对账审计 |
| `engine.py` | Python 精确撮合引擎（`Session`），支持历史 FIFO 与 HftBacktest 队列模型 |
| `fast_engine.py` | Numba `@njit(cache=True)` 编译 L3 FIFO 引擎（专用核 `run_fast_day` 0.092 s/日 + 通用可插拔核 `run_fast_strategy` 0.25 s/日，支持多单 `GTX/LIMIT/IOC/CANCEL`）与 `.npz` 预编码缓存 |
| `ledger.py` | `Decimal` 精确十进制账本，支持 T+0/T+1 今昨仓结转、冻结资金与费用核算 |
| `risk.py` | 价差/深度/波动率/陈旧行情熔断与冷却控制 |
| `latency.py` | 恒定延迟与实测 NPZ 延迟分布采样器 |
| `strategy.py` | `BaseStrategy` 四回调抽象基类与指令原语（`OrderIntent / Cancel / ReferencePrice`） |
| `mm_strategy.py` | `ASOFIMM` 高频做市策略（支持 `v1_as_ofi / v2_l5 / v2_tfi / v2_full / as_only`） |
| `arr_mc.py` | Step-0 ARR 校准（`legacy` 与 `v2`）、`SymmetricMM`、队列状态（`thin/balanced/thick`）与向量化 MC |
| `fast_arr.py` | Numba `@njit(cache=True)` 加速版 ARR 校准引擎（复用 `FastDay` `.npz` 缓存，热核 **0.045 s/日**，与 `arr_mc.py` 误差 `< 1e-12`） |
| `arr_screen.py` | 标的池粗筛、泊松到达曲线拟合、稳定性评估与分层判定 |
| `review_pack.py` | 阶段实验结果聚合与标准化评审包生成 |
| `config.py` / `runner.py` / `cli.py` | Pydantic 配置校验、多模型调度与 `hft-bt` 命令行入口 |

## 工具脚本入口（`tools/`）

| 脚本 | 用途 |
|---|---|
| `split_etf_data.py` | 将原始全市场按日 Parquet 流式拆分为 `data/etf_split/<symbol>/<ymd>/` |
| `compare_arr_vs_robust.py` | 稳健档 vs ARR 档（`legacy` & `v2`）严格样本外比对（对照 A + 对照 B + 单因子归因） |
| `benchmark_numba_engine.py` | Numba `fast_engine.py` 速度基准与 Python `Session` C9 逐笔一致性验证 |
| `run_arr_screen.py` | 运行全市场 Step-0 ARR 标的池筛查 |
| `run_mm_robust.py` | 稳健档配对做市回测（含时间切分参数冻结） |
| `run_mm_v2_eval.py` | `ASOFIMM` v2 特征消融评估（`v1_as_ofi / v2_l5 / v2_tfi / v2_full`） |
| `run_mm_stress.py` | 延迟、费率与时间切分压力测试 |
| `scan_l3_universe.py` | 全市场 L3+U1 订单簿还原率扫描 |
| `accept_fifo.py` / `benchmark_tiers.py` | FIFO 验收与跨档位基准脚本 |
| `build_review_pack.py` | 汇总各阶段产物生成标准化评审报告 |

## 本地运行与忽略目录（不入库）

以下目录已在 `.gitignore` 中排除，建议放在本地高速 SSD 或共享 NAS：

- `data/etf_split/`：ETL 拆分后的单标的单日数据与校验标记（`verified.json`）
- `.cache/`：事件缓存与 Numba `.npz` 预编码缓存（如 `.cache/fast_days/`、`.cache/arr_vs_robust_cal/`）
- `outputs/`：回测运行目录、JSON 与 Markdown 研究报告

# HFT-factor-backtest

[当前交接与复现](HANDOFF.md) · [研究计划](research-plan/NEXT.md) · [NAS 数据盘点](research-plan/NAS.md) · [479 项历史因子](research-plan/factor-pool.csv)

End-to-end Chinese A-share ETF high-frequency factor mining & L3 FIFO backtesting workspace combining two clean, decoupled subsystems:

- **`hft-autofactor/`**: Automated HFT/daily ETF factor mining platform (3s L2 microstructure + strictly causal PCF/index-weight Synthetic IOPV + v3 5-layer target gating + Harvey-Liu/DSR/Locked Holdout + Typed GP & Quant-Adapted Julia PySR + LLM Orchestrator).
- **`ETFbacktest/`**: Zero-lookahead `L3+U1` full-depth SZSE ETF FIFO orderbook replay and Numba `@njit` market-making backtest engine (`0.092s/day` dedicated kernel, `0.25s/day` pluggable strategy kernel, 100% C9 fill parity with Python `Session`).

> Raw L2/L3 Parquet market data, local feature panels (`.local_*`), caches, and Python virtual environments are excluded via `.gitignore`.

## Research workspace

- [Handoff](HANDOFF.md) and [research plan](research-plan/ROADMAP.md)
- [Microstructure](microbench/README.md), [validation](validation/README.md), [execution](taskbench/README.md) and [ETF arbitrage](arbbench/README.md)
- [Arbitrage regression checks](backtest_review/STAGES.md) and [ARR review](backtest_review/ARR_REVIEW.md)

The public copy uses example server settings (192.0.2.10 and etfuser).
Configure your own SSH alias and storage paths before running remote jobs.
Historical checksums refer to the original experiment environment.

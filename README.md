# HFT-factor-backtest

End-to-end Chinese A-share ETF high-frequency factor mining & L3 FIFO backtesting workspace combining two clean, decoupled subsystems:

- **`hft-autofactor/`**: Automated HFT/daily ETF factor mining platform (3s L2 microstructure + strictly causal PCF/index-weight Synthetic IOPV + v3 5-layer target gating + Harvey-Liu/DSR/Locked Holdout + Typed GP & Quant-Adapted Julia PySR + LLM Orchestrator).
- **`ETFbacktest/`**: Zero-lookahead `L3+U1` full-depth SZSE ETF FIFO orderbook replay and Numba `@njit` market-making backtest engine (`0.092s/day` dedicated kernel, `0.25s/day` pluggable strategy kernel, 100% C9 fill parity with Python `Session`).

> Raw L2/L3 Parquet market data, local feature panels (`.local_*`), caches, and Python virtual environments are excluded via `.gitignore`.

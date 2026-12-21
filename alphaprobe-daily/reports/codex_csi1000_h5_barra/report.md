# Daily AlphaPROBE

Training determines direction. Validation uses that fixed sign.
Neutralization mode `barra_ind`.

## Round 1 · Five-day liquidity-conditioned reversal, intraday price pressure and valuation-supported momentum

Evaluated 73 expressions, with 14.09 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 3 |
| retention_pass | 14 |
| mono_pass | 4 |
| net_pass | 16 |
| plateau_pass | 6 |

- `ts_rank(avg_trade_amt, 40)` with sign -1, validation IC 0.0160, annualized net excess 0.29%, max absolute style correlation 0.0123

## Round 2 · Five-day volatility compression breakouts, volume-confirmed trend persistence and overnight versus intraday return divergence

Evaluated 71 expressions, with 9.80 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 3 |
| retention_pass | 18 |
| mono_pass | 1 |
| net_pass | 23 |
| plateau_pass | 9 |

No candidate passed all validation gates.

## Round 3 · Five-day liquidity recovery, downside volatility exhaustion and short-term price reversal conditioned on trade-size participation

Evaluated 73 expressions, with 13.41 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 3 |
| retention_pass | 8 |
| mono_pass | 4 |
| net_pass | 23 |
| plateau_pass | 4 |

- `sub_cs(ts_rank(avg_trade_amt, 20), ts_rank(num_trades, 20))` with sign -1, validation IC 0.0065, annualized net excess 6.60%, max absolute style correlation 0.0075

## Round 4 · Five-day turnover efficiency, declining price impact, range contraction and cash-flow-supported liquidity resilience

Evaluated 65 expressions, with 14.83 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 4 |
| retention_pass | 7 |
| mono_pass | 9 |
| net_pass | 20 |
| plateau_pass | 12 |

No candidate passed all validation gates.

## Round 5 · Five-day accumulation through asymmetric volume participation, stable turnover, and upside-biased volatility expansion

Evaluated 72 expressions, with 17.43 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 0 |
| retention_pass | 9 |
| mono_pass | 10 |
| net_pass | 21 |
| plateau_pass | 3 |

- `ts_corr(hl_range, close_pos, 20)` with sign -1, validation IC 0.0068, annualized net excess 6.19%, max absolute style correlation 0.0169

## Round 6 · Five-day trend continuation after low-volume pullbacks, volatility compression and persistent large-trade participation

Evaluated 73 expressions, with 12.43 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 2 |
| retention_pass | 16 |
| mono_pass | 5 |
| net_pass | 20 |
| plateau_pass | 10 |

- `ts_mean(mul_mag(cs_zscore(ret_20d), num_trades), 120)` with sign +1, validation IC 0.0172, annualized net excess 0.23%, max absolute style correlation 0.3036

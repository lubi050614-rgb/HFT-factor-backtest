# Daily AlphaPROBE

Training determines direction. Validation uses that fixed sign.
Neutralization mode `barra_ind`.

## Round 1 · Five-day reversal after abnormal trading activity, conditioned on intraday selling pressure, liquidity shocks and medium-term trend resilience

Evaluated 68 expressions, with 12.11 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 1 |
| retention_pass | 3 |
| mono_pass | 4 |
| net_pass | 22 |
| plateau_pass | 1 |

No candidate passed all validation gates.

## Round 2 · Five-day continuation in cash-flow-rich stocks with improving liquidity, contracting volatility and persistent short-term price strength

Evaluated 67 expressions, with 12.46 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 1 |
| retention_pass | 6 |
| mono_pass | 2 |
| net_pass | 16 |
| plateau_pass | 3 |

- `add_cs(cfp_ratio_ttm, ts_corr(ts_pos_frac(ret_1d, 10), turnover_rate, 20))` with sign -1, validation IC 0.0066, annualized net excess 0.93%, max absolute style correlation 0.0182
- `sub_cs(cfp_ratio_ttm, ts_rank(hl_range, 60))` with sign +1, validation IC 0.0215, annualized net excess 5.96%, max absolute style correlation 0.0129
- `add_cs(cs_rank(ts_log_ret(adj_vwap, 5)), ts_ema_diff(adj_close, 3, 20))` with sign -1, validation IC 0.0168, annualized net excess 1.79%, max absolute style correlation 0.0421

## Round 3 · Five-day rebound after downside range expansion, with short-term selling exhaustion, improving close position and fading downside volatility

Evaluated 76 expressions, with 17.34 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 0 |
| retention_pass | 1 |
| mono_pass | 2 |
| net_pass | 20 |
| plateau_pass | 1 |

- `ts_corr(hl_range, div_mag(ret_1d, pos_part(overnight_ret)), 40)` with sign -1, validation IC 0.0129, annualized net excess 6.34%, max absolute style correlation 0.0309
- `ts_corr(hl_range, div_mag(ret_1d, pos_part(overnight_ret)), 60)` with sign -1, validation IC 0.0119, annualized net excess 6.52%, max absolute style correlation 0.0409
- `ts_corr(num_trades, div_mag(ret_1d, pos_part(overnight_ret)), 60)` with sign -1, validation IC 0.0124, annualized net excess 2.39%, max absolute style correlation 0.0300

## Round 4 · Five-day value revaluation driven by persistent intraday accumulation, rising average trade size and subdued overnight speculation

Evaluated 73 expressions, with 17.91 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 0 |
| retention_pass | 2 |
| mono_pass | 4 |
| net_pass | 20 |
| plateau_pass | 1 |

- `add_cs(ep_ratio_ttm, ts_corr(intraday_ret, avg_trade_amt, 20))` with sign -1, validation IC 0.0095, annualized net excess 2.86%, max absolute style correlation 0.0273

## Round 5 · Five-day upside drift from sustained turnover expansion with muted price impact, compressed trading ranges and asymmetric liquidity on advancing days

Evaluated 70 expressions, with 18.95 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 0 |
| retention_pass | 2 |
| mono_pass | 1 |
| net_pass | 19 |
| plateau_pass | 2 |

- `ep_ratio_ttm` with sign -1, validation IC 0.0130, annualized net excess 8.42%, max absolute style correlation 0.1748
- `gate_high(ep_ratio_ttm, total_turnover, 10)` with sign -1, validation IC 0.0112, annualized net excess 1.61%, max absolute style correlation 0.1590
- `ts_pos_frac(ep_ratio_ttm, 10)` with sign -1, validation IC 0.0140, annualized net excess 3.50%, max absolute style correlation 0.1241
- `ts_corr(total_turnover, close_pos, 40)` with sign -1, validation IC 0.0041, annualized net excess 5.01%, max absolute style correlation 0.0110

## Round 6 · Five-day upside continuation from asymmetric range expansion, rising price floors and persistent closes above VWAP, reinforced by attractive cash flow yields

Evaluated 71 expressions, with 9.56 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 0 |
| retention_pass | 1 |
| mono_pass | 0 |
| net_pass | 23 |
| plateau_pass | 0 |

- `add_cs(cfp_ratio_ttm, ts_pos_frac(vwap_dev, 5))` with sign -1, validation IC 0.0067, annualized net excess 2.56%, max absolute style correlation 0.0178

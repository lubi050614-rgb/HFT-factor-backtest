# Daily AlphaPROBE

Training determines direction. Validation uses that fixed sign.

## Round 1 · price_trend + intraday_structure

Evaluated 59 expressions, with 9.42 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 0 |
| retention_pass | 0 |
| mono_pass | 5 |
| net_pass | 0 |
| plateau_pass | 1 |

- `cs_ind_neutral(ts_log_ret(adj_close, 20))` with sign -1, validation IC 0.0586, annualized net excess 18.16%
- `ret_20d` with sign -1, validation IC 0.0675, annualized net excess 21.79%
- `cs_ind_neutral(ts_log_ret(adj_close, 60))` with sign -1, validation IC 0.0628, annualized net excess 28.35%
- `ts_log_ret(adj_close, 120)` with sign -1, validation IC 0.0759, annualized net excess 28.61%
- `cs_ind_neutral(ts_log_ret(adj_close, 120))` with sign -1, validation IC 0.0684, annualized net excess 24.25%
## Round 2 · volume_liquidity + volatility_range

Evaluated 63 expressions, with 12.73 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 1 |
| retention_pass | 2 |
| mono_pass | 6 |
| net_pass | 0 |
| plateau_pass | 0 |

- `cs_ind_neutral(log_turnover)` with sign -1, validation IC 0.0635, annualized net excess 21.30%
- `cs_ind_neutral(ts_std(gate_low(intraday_ret, amihud_1d, 5), 10))` with sign -1, validation IC 0.0462, annualized net excess -12.63%
- `cs_ind_neutral(ts_std(intraday_ret, 5))` with sign -1, validation IC 0.0624, annualized net excess -7.86%
- `cs_ind_neutral(ts_std(gate_low(intraday_ret, amihud_1d, 5), 40))` with sign -1, validation IC 0.0528, annualized net excess -0.18%
- `neg(cs_rank(hl_range))` with sign +1, validation IC 0.0809, annualized net excess -2.56%

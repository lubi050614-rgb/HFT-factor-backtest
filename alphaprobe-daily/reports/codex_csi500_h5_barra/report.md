# Daily AlphaPROBE

Training determines direction. Validation uses that fixed sign.
Neutralization mode `barra_ind`.

## Round 1 · Five-day reversal after intraday selling pressure, conditioned on liquidity, trading activity, volatility and medium-term trend

Evaluated 70 expressions, with 9.92 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 17 |
| retention_pass | 23 |
| mono_pass | 11 |
| net_pass | 22 |
| plateau_pass | 14 |

No candidate passed all validation gates.

## Round 2 · Five-day continuation following short-term range compression, rising average trade size and resilient VWAP momentum, with valuation support

Evaluated 69 expressions, with 23.32 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 7 |
| retention_pass | 15 |
| mono_pass | 10 |
| net_pass | 21 |
| plateau_pass | 13 |

- `ts_decay_lin(cfp_ratio_ttm, 20)` with sign -1, validation IC 0.0078, annualized net excess 3.27%, max absolute style correlation 0.0807

## Round 3 · Five-day recovery from overnight selling absorbed during regular trading, supported by declining downside illiquidity, resilient closing strength and long-term cash-flow valuation

Evaluated 75 expressions, with 18.05 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 12 |
| retention_pass | 21 |
| mono_pass | 10 |
| net_pass | 21 |
| plateau_pass | 18 |

- `book_to_market_ratio_lf` with sign -1, validation IC 0.0044, annualized net excess 6.21%, max absolute style correlation 0.1990

## Round 4 · Five-day upside continuation in attractively valued stocks with persistent large-trade participation on advances, asymmetric return volatility and subdued downside range expansion

Evaluated 68 expressions, with 18.27 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 3 |
| retention_pass | 9 |
| mono_pass | 9 |
| net_pass | 16 |
| plateau_pass | 8 |

- `ts_mean(ep_ratio_ttm, 60)` with sign -1, validation IC 0.0066, annualized net excess 1.54%, max absolute style correlation 0.1198
- `add_cs(ep_ratio_ttm, book_to_market_ratio_lf)` with sign -1, validation IC 0.0045, annualized net excess 2.42%, max absolute style correlation 0.0770
- `log_ratio(dividend_yield_ttm, neg_part(div_mag(ep_ratio_ttm, dividend_yield_ttm)))` with sign -1, validation IC 0.0276, annualized net excess 1.39%, max absolute style correlation 0.3826

## Round 5 · Five-day reversal after turnover-heavy pullbacks, with fading price impact, narrowing trading ranges and improving intraday closing strength

Evaluated 67 expressions, with 16.68 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 11 |
| retention_pass | 18 |
| mono_pass | 7 |
| net_pass | 21 |
| plateau_pass | 19 |

No candidate passed all validation gates.

## Round 6 · Five-day upside continuation from rising price floors, efficient VWAP advances and increasing trade size relative to realized volatility, supported by stable trading ranges

Evaluated 70 expressions, with 16.28 effective trials.

Checked 24 unique candidates on validation.

| Gate | Failures |
| --- | ---: |
| quality_pass | 0 |
| sign_consistent | 13 |
| retention_pass | 18 |
| mono_pass | 12 |
| net_pass | 24 |
| plateau_pass | 15 |

No candidate passed all validation gates.


# AlphaPROBE Daily

A standalone Python 3.11 package for daily stock factor mining. NumPy handles dense trading-date × stock arrays and Polars handles CSV and Parquet. The default planner runs offline. The only runtime dependencies are NumPy and Polars.

## Quick start

Run the synthetic suite locally from the project directory with a Python environment that has NumPy, Polars and pytest.

```powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m pytest tests -v
python -m alphaprobe_daily.cli --help
```

Use the capped runner for real datasets. It resolves the SSH account from the host alias, syncs only source, tests, tools and package documentation, and installs an editable copy in an isolated SSD virtual environment. The default host is `etf-srv`. These examples assume the existing RiceQuant layout and a writable NAS workspace for the SSH account.

```powershell
.\tools\remote_run.ps1 -Action health
.\tools\remote_run.ps1 -Action sync
.\tools\remote_run.ps1 -Action setup
.\tools\remote_run.ps1 -Action run -JobName build -Cmd 'alphaprobe-daily build-panel --ricequant-root /mnt/nas/data/riceQuant --output-dir $NAS_WORKSPACE/derived/daily'
.\tools\remote_run.ps1 -Action run -JobName smoke -Cmd 'alphaprobe-daily smoke --panel-dir $NAS_WORKSPACE/derived/daily --output-dir $NAS_WORKSPACE/outputs/alphaprobe-daily --universe all_a --horizon 5 --rounds 2 --population 24 --generations 4'
.\tools\remote_run.ps1 -Action pull-report
```

For a longer run, give each concurrent job a unique name.

```powershell
.\tools\remote_run.ps1 -Action run -Detached -JobName csi500 -Cmd 'alphaprobe-daily campaign --planner heuristic --panel-dir $NAS_WORKSPACE/derived/daily --output-dir $NAS_WORKSPACE/outputs/csi500 --universe csi500 --horizon 5 --rounds 5 --population 32 --generations 5'
.\tools\remote_run.ps1 -Action status
.\tools\remote_run.ps1 -Action logs -JobName csi500
```

The runner uses a systemd user scope with MemoryHigh 3G, MemoryMax 4G, CPUQuota 400%, nice 19, idle I/O priority, four Polars threads and one OMP/OpenBLAS thread. Scratch files go to `.tmp_disk` on the project SSD. Provision space for projected source tables and intermediate feature and label Parquets. MemoryHigh is a throttling threshold. Check actual peak usage on the target dataset.

## Calendar and information boundaries

| Partition | Evaluation dates | Loader behavior |
| --- | --- | --- |
| Train | 2020-01-02 through 2023-12-31 | Search, direction fitting, behavior samples, memory and DAG |
| Validation | 2024-01-01 through 2024-12-31 | Last 140 available 2023 dates by default for warm-up, frozen signs |
| Locked holdout | 2025-01-01 through 2026-12-31 | Explicit Python access only, excluded from every search |

Calendar discovery omits locked dates by default. Direct panel access on or after 2025-01-01 requires both `allow_holdout=True` and the exact `splits.UNLOCK_TOKEN`. Even unlocked panels with those dates are rejected by the search. The ETL may construct all seven years. Training and validation loaders never open the locked files. They mask the last `h + 1` labels for each loaded horizon and disable final-day entry to keep outcomes inside each split. Validation warm-up rows participate in rolling history only. For deeper nested windows, increase the Python loader's `warmup_days` within the available prior year.

`DailyPanel.from_dataframe` uses the supplied labels as-is. Callers supplying their own frames must ensure realized outcomes are within their split. Pass `trade_date`, `order_book_id`, `is_tradable`, `can_buy_t1_open`, optional `industry_code`, base columns and forward returns. Missing entry flags default to false. Arrays are treated as immutable after loading because the panel memoizes intermediate results in a byte-bounded LRU (256 MiB per panel by default).

## Building a panel

`build-panel` reads `whole_history/<table>/<year>.csv` and `daily/<table>/<year>.csv`. It prefers daily rows on overlap, filters to CS instruments, and keeps zero-padded identifiers. Each year is projected onto disk and processed in monthly blocks. Corporate-action state carries forward by instrument. The adjustment multiplier at each observation is previous observed close divided by reported previous close when both are positive. Prices are multiplied and volume is divided by the cumulative factor.

Labels use the global bar calendar and adjusted opens at offsets 1 and 1+h. Missing or suspended endpoints, zero volume and limit-up entries invalidate the label. Limit-down exits keep their realized mark. Supported default horizons are 1, 5, 10 and 20 trading days. A partial build such as `--years 2023 2024` uses just those source years. Use consecutive years for continuous histories and include the required forward dates. A partial build starts adjustment state afresh.

Each `panel_YEAR.parquet` is compressed with Zstandard. `manifest.json` records schema, date ranges, row and stock counts, build time and daily tradable universe counts. Daily flags missing from status tables default to false. Index membership requires a matching day and stock in the weight table. The catalog's static industry snapshot can introduce historical classification bias if industries have changed. Missing codes share group -1.

Optional `risk_factor_exposure` files are filtered to model `v1` before staging. The ten CNE5 exposures are stored separately in `DailyPanel.barra_exposures` as float32, ordered by `barra_names`. They are excluded from planner terminals. Optional `factor_eod_indicator` files add five valuation terminals, total and circulating market caps, log circulating cap and turnover rate. Missing source years produce nulls. Rebuild older panels to include these fields.

Universes are `all_a`, `all_a_no_bjs`, `all_a_liquid`, `csi300`, `csi500`, `csi1000` and `csi2000`. The liquid universe requires CNY 30 million average turnover over the trailing 20 trading sessions with at least 14 observations. Where circulating market cap is available it must reach CNY 3 billion. The daily tradable mask excludes ST, suspensions, one-price limits, listings younger than 60 calendar days, nonpositive opens or closes, and nonpositive turnover.

## Expressions and evaluation

```python
from alphaprobe_daily.ast_node import parse_expression, validate
from alphaprobe_daily.metrics import evaluate_daily_factor
from alphaprobe_daily.panel import DailyPanel

train = DailyPanel.load_dir("panel", split="train", horizon_d=5)
val = DailyPanel.load_dir("panel", split="val", horizon_d=5)
node = parse_expression("cs_ind_neutral(ts_log_ret(adj_close, 20))")
validate(node)
fit = evaluate_daily_factor(train.evaluate(node), train)
check = evaluate_daily_factor(val.evaluate(node), val, direction=fit["direction"])
```

The grammar permits registered identifiers, integer windows and typed calls. Default search limits are depth 4 including leaves, 12 nodes and 4 distinct columns. Root signals must be directional. The grammar excludes forward labels and trading flags. All generated modules define `PROTOTYPE` and `compute(panel)`. They import this package's evaluator and return the raw expression. When scoring a prototype, pass its recorded `direction`, `horizon_d` and `neutralize_mode` to `evaluate_daily_factor`.

`--neutralize none` leaves expressions unchanged. `ind` demeans by industry. `barra_ind` applies `cs_barra_neutral` before scoring, including direction fitting. Each date needs at least three valid names. Missing exposures are replaced with zero, then both signal and exposures are demeaned by industry. The regression uses a ridge of 0.0001. Dates with no exposures or at most B + 2 names for B exposures use only industry demeaning. Ridge shrinkage can leave a small linear residual. Rank correlations may remain after regression.

`style_corr_size` and `style_corr_liquidity` are daily Spearman correlations averaged over evaluation dates using finite tradable pairs after neutralization and before applying the fitted direction. `max_abs_style_corr` takes the largest absolute mean across all available styles. Missing diagnostics are null in JSON.

- Rolling statistics require the current value and at least max(2, ceil(0.7w)) finite observations for w ≥ 3. Window 1 requires one value. Correlation counts paired values. Linear decay keeps calendar weights and renormalizes them over valid observations. Calendar lags require both endpoints. EMA skips missing updates and returns NaN on a missing day.
- Same-day cross-sectional operations use only finite, tradable cells. Ranks use average ties. Industry singletons use the day's overall mean. Tomorrow's entry flag participates only in scoring.
- IC and quantiles use valid realized horizon labels. The default minimum breadth is 20. Active fraction counts finite tradable cells on nonconstant cross-sections. Quantiles use equal-count groups in stable instrument order. RankIC uses midranks. Yearly and low/high volatility summaries use the cross-sectional dispersion of the horizon return for diagnostics.
- The portfolio starts in cash. Each day replaces one of h equal sleeves with equal weights on the top K eligible signals. Daily gross excess is the marked portfolio return less the equal-weight eligible return. Missing marks on held stocks contribute zero. Days with no eligible marks age the sleeves and are excluded from performance averages. With no one-day return column, the approximation is the new sleeve's horizon excess divided by h.
- One-way turnover is `0.5 * sum(abs(W[t] - W[t-1]))`. Total cost is `2 * cost_bps_oneway / 10000 * turnover`, accounting for both traded sides. The default is 15 bps per side. Arithmetic annualization uses 242 days. Drawdown is the minimum relative decline of compounded net excess from its running peak.

## Search and outputs

Run the nine fixed baselines on the capped host after building the panel.

```powershell
.\tools\remote_run.ps1 -Action run -JobName baseline -Cmd 'alphaprobe-daily benchmark --panel-dir $NAS_WORKSPACE/derived/daily --output-dir $NAS_WORKSPACE/outputs/daily-baseline --universes csi500 csi1000 all_a_liquid --horizon 5'
```

`benchmark_summary.json` records both splits for each universe, expression and mode. `benchmark_report.md` compares raw and Barra plus industry results on Validation. Each mode fits its own Train direction. A missing Train fit leaves Validation unscored.

The heuristic planner prioritizes less represented daily domains. The retriever combines train quality, a Beta posterior for child improvements, retrieval counts and expression/behavior diversity. Evolution scores absolute train ICIR plus 0.25 times positive net Sharpe, less library correlation and complexity penalties. Effective trials use the participation ratio of the sampled train behavior spectrum. Only train leaders, train diagnostic failures and training coverage feed later rounds.

Each round validates up to 25 unique train candidates, capped at population size. Checks include coverage, activity, positive signed IC, retention, five-bucket monotonicity and the same frozen sign at every legal adjacent window. `--require-positive-net-excess` raises the Train weight on positive net Sharpe to 0.35, subtracts 0.10 for nonpositive Train net excess and requires positive Validation net excess. Validation Spearman deduplication requires absolute correlation below 0.80. A round can emit zero prototypes.

- `summary.json` contains campaign settings, candidates, metrics, gates and emitted paths.
- `report.md` summarizes effective trials, gate failures and admitted signals.
- `memory.json` stores the training graph and research notes atomically. Use a fresh output directory when changing the dataset, GP settings or universe. Resuming appends rounds to the cumulative summary and report.
- `prototypes/` contains importable Python specifications for validated champions.

## Local Codex and remote search

With the remote SSD environment set up, the panel in `/mnt/nas/etfuser/etf_workspace/derived/daily`, and a signed-in local `codex.exe` on PATH, run the bridge from Windows.

```powershell
.\tools\run_codex_campaign.ps1 -Universe csi500 -OutputName csi500_h5_barra -Rounds 6
```

The bridge syncs this package and runs one capped round at a time on `etf-srv`. Its defaults are 30 individuals, 5 generations, horizon 5, Top 50, `barra_ind` and positive net excess required. To disable the net gate use `-RequirePositiveNetExcess:$false`. The bridge treats `-Rounds` as the total target (1–10). Rerun the same command to resume. The Python CLI treats `--rounds` as additional rounds. The bridge downloads `report.md` and `summary.json` into `reports/<OutputName>` and keeps planner files under `relay`.

The bridge and `campaign --planner codex` use read-only Codex with `gpt-6.3-astra`, high reasoning effort and `OPENAI_API_KEY` removed from the child environment. `--planner openai` uses `OPENAI_MODEL`, `OPENAI_API_KEY` and optional `OPENAI_BASE_URL` ending in /v1. External planners receive column names, operator signatures and training summaries.

`--planner file --relay-dir PATH --step-file-relay` writes `prompt_1.json` and reads `response_1.json`, continuing with matching round numbers. If a response is missing, the CLI prints `PENDING_RELAY_PROMPT` and `PENDING_RELAY_RESPONSE` paths and exits with code 10. The bridge retries malformed JSON once before stopping. A response can be as small as the following object.

```json
{"theme":"reversal","allowed_columns":["ret_5d"],"seed_expressions":["cs_rank(neg(ret_5d))"]}
```

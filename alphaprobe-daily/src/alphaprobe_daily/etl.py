"""Bounded-memory RiceQuant ingestion. Stage projected columns on local disk."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from .panel import DATE, ID, UNIVERSES, universe_expr
from .types import BARRA_COLUMNS

C = pl.col
KEY = [DATE, ID]
BARRA_COLS = BARRA_COLUMNS
OPTIONAL_TABLES = {
    "risk_factor_exposure": {c: c.removeprefix("barra_") for c in BARRA_COLS},
    "factor_eod_indicator": {
        **{c: c for c in ("ep_ratio_ttm", "cfp_ratio_ttm", "book_to_market_ratio_lf",
                          "dividend_yield_ttm", "sp_ratio_ttm", "market_cap")},
        "circ_mkt_cap": "a_share_market_val_in_circulation",
    },
}
INDEXES = {"000300": "in_csi300", "000905": "in_csi500",
           "000852": "in_csi1000", "932000": "in_csi2000"}
NUMERIC = ("open high low close volume total_turnover num_trades prev_close "
           "limit_up limit_down").split()


def _date(col):
    text = C(col).str.slice(0, 10).str.replace_all("/", "-")
    return pl.coalesce(text.str.strptime(pl.Date, "%Y-%m-%d", strict=False),
                       text.str.strptime(pl.Date, "%Y%m%d", strict=False))


def _csv(path):
    # All identifiers enter as strings, including leading-zero index and security codes.
    return pl.scan_csv(path, infer_schema=False, low_memory=True,
                       null_values=["", "None", "null", "NaN", "nan"])


def _instruments(root, years):
    sources = []
    fields = [ID, "type", "listed_date", "industry_code"]
    for kind in ("whole_history", "daily"):
        folder = root / kind / "instrument_stock"
        for year in sorted(set(years) | {2026}):
            path = folder / f"{year}.csv"
            if path.is_file():
                frame = _csv(path)
                names = frame.collect_schema().names()
                sources.append(frame.select([C(c) if c in names else pl.lit(None, dtype=pl.String).alias(c)
                                             for c in fields]).collect())
    if not sources:
        raise FileNotFoundError("Missing instrument_stock metadata")
    return (pl.concat(sources).group_by(ID)
            .agg([C(c).drop_nulls().last() for c in fields[1:]])
            .filter(C("type") == "CS").drop("type")
            .with_columns(_date("listed_date").alias("listed_date")))


def _project(root, year, dataset, path):
    sources = []
    for priority, kind in enumerate(("whole_history", "daily")):
        source = root / kind / dataset / f"{year}.csv"
        if not source.is_file():
            continue
        df = _csv(source)
        date_col = DATE
        if dataset == "stock_bar_1d":
            exprs = [C(ID)] + [C(c).cast(pl.Float64, strict=False).fill_nan(None) for c in NUMERIC]
        elif dataset in OPTIONAL_TABLES:
            if dataset == "risk_factor_exposure":
                df = df.filter(C("model") == "v1")
            date_col = "date"
            names = df.collect_schema().names()
            exprs = [C(ID)]
            for dst, src in OPTIONAL_TABLES[dataset].items():
                value = C(src) if src in names else pl.lit(None)
                exprs.append(value.cast(pl.Float64, strict=False).fill_nan(None).alias(dst))
        else:
            exprs = [pl.concat_str(["security_code", "market"], separator=".").alias(ID)]
            if dataset == "index_weight":
                df = df.filter(C("index_code").is_in(list(INDEXES)))
                exprs.append(C("index_code"))
            else:
                src, dst = ("st_flag", "is_st") if dataset == "st_status" else ("suspended", "is_suspended")
                flag = C(src).str.strip_chars().str.to_lowercase()
                exprs.append((flag.is_in(["1", "1.0", "true", "t", "y", "yes", "st", "*st"]))
                             .fill_null(False).alias(dst))
        sources.append(df.select(_date(date_col).alias(DATE), *exprs, pl.lit(priority).alias("_source"))
                       .filter(C(DATE).dt.year() == year))
    if not sources:
        return None
    pl.concat(sources).sink_parquet(path, row_group_size=65536, engine="streaming")
    return pl.scan_parquet(path)


def _month(scans, meta, cal):
    first, last = cal[DATE].min(), cal[DATE].max()

    def read(name):
        return (scans[name].filter(C(DATE).is_between(first, last)).collect()
                .sort("_source", maintain_order=True).drop("_source"))

    bars = (read("stock_bar_1d").join(meta.select(ID), on=ID, how="semi")
            .unique(KEY, keep="last", maintain_order=True)
            .join(meta, on=ID).join(cal, on=DATE))
    for name, fields in OPTIONAL_TABLES.items():
        if scans[name] is None:
            bars = bars.with_columns([pl.lit(None, dtype=pl.Float64).alias(c) for c in fields])
        else:
            bars = bars.join(read(name).unique(KEY, keep="last"), on=KEY, how="left")
    for name, dst in (("st_status", "is_st"), ("trading_status", "is_suspended")):
        if scans[name] is None:
            bars = bars.with_columns(pl.lit(False).alias(dst))
        else:
            flags = read(name).unique(KEY, keep="last")
            bars = bars.join(flags, on=KEY, how="left").with_columns(C(dst).fill_null(False))
    if scans["index_weight"] is None:
        bars = bars.with_columns([pl.lit(False).alias(c) for c in INDEXES.values()])
    else:
        members = read("index_weight").group_by(KEY).agg(
            [(C("index_code") == code).any().alias(col) for code, col in INDEXES.items()])
        bars = bars.join(members, on=KEY, how="left").with_columns(C(list(INDEXES.values())).fill_null(False))
    return bars.sort(ID, DATE)


def _ratio(a, b):
    return pl.when(b > 0).then(a / b)


def _features(bars, state, history):
    if state is None:
        bars = bars.with_columns(pl.lit(None, dtype=pl.Float64).alias("_prior"),
                                 pl.lit(1.).alias("_scale"))
    else:
        bars = bars.join(state, on=ID, how="left", maintain_order="left")
    lag = pl.when(C("cal_idx") == C("cal_idx").first().over(ID)).then(C("_prior")).otherwise(
        C("close").shift(1).over(ID))
    step = pl.when((lag > 0) & (C("prev_close") > 0)).then(lag / C("prev_close")).otherwise(1.)
    bars = bars.with_columns(step.alias("_step")).with_columns(
        (C("_scale").fill_null(1.) * C("_step").cum_prod().over(ID)).alias("adj_factor"),
        _ratio(C("total_turnover"), C("volume")).alias("vwap"),
        (C(DATE) - C("listed_date")).dt.total_days().alias("listed_cal_days"))
    fresh = bars.group_by(ID).agg(C("close").last().alias("_prior"), C("adj_factor").last().alias("_scale"))
    state = fresh if state is None else pl.concat([state.join(fresh, on=ID, how="anti"), fresh])
    one_word = (C("high") <= C("low") + 1e-6) & (
        ((C("limit_up") > 0) & (C("close") >= C("limit_up") - 1e-6)) |
        ((C("limit_down") > 0) & (C("close") <= C("limit_down") + 1e-6)))
    bars = bars.drop("_prior", "_scale", "_step", "listed_date").with_columns(
        [(C(c) * C("adj_factor")).alias("adj_" + c)
         for c in ("open", "high", "low", "close", "prev_close", "vwap")] +
        [(C("volume") / C("adj_factor")).alias("adj_volume"),
         one_word.fill_null(False).alias("is_one_word_limit")])
    tradable = (~C("is_st") & ~C("is_suspended") & ~C("is_one_word_limit") &
                (C("listed_cal_days") >= 60) & (C("open") > 0) & (C("close") > 0) &
                (C("total_turnover") > 0))
    o, hi, lo, c, prev = map(C, ("adj_open", "adj_high", "adj_low", "adj_close", "adj_prev_close"))
    span = hi - lo
    bars = bars.with_columns(
        tradable.fill_null(False).alias("is_tradable"),
        (_ratio(c, prev) - 1).alias("ret_1d"), (_ratio(o, prev) - 1).alias("overnight_ret"),
        (_ratio(c, o) - 1).alias("intraday_ret"),
        (_ratio(c - lo, span) - .5).alias("close_pos"),
        (_ratio(c, C("adj_vwap")) - 1).alias("vwap_dev"),
        _ratio(o + c - hi - lo, span).alias("shadow_imb"),
        _ratio(span, prev).alias("hl_range"),
        C("total_turnover").clip(lower_bound=0).log1p().alias("log_turnover"),
        pl.when(C("circ_mkt_cap") > 0).then(C("circ_mkt_cap").log1p()).alias("log_circ_mkt_cap"),
        _ratio(C("total_turnover"), C("circ_mkt_cap")).alias("turnover_rate"),
        _ratio(C("total_turnover"), C("num_trades")).alias("avg_trade_amt"),
    ).with_columns(C("ret_1d").abs().alias("abs_ret_1d"),
                   _ratio(C("ret_1d").abs(), C("total_turnover")).alias("amihud_1d"))
    block = bars.select(ID, "cal_idx", "adj_close", "total_turnover")
    if history is not None:
        block = pl.concat([history, block]).sort(ID, "cal_idx")
    for w in (5, 20):
        lagged = block.select(ID, (C("cal_idx")+w).alias("cal_idx"), c.alias("_lag"))
        bars = (bars.join(lagged, on=[ID, "cal_idx"], how="left")
                .with_columns((_ratio(c, C("_lag")) - 1).alias(f"ret_{w}d")).drop("_lag"))
    mean = C("total_turnover").rolling_mean_by("cal_idx", "20i", min_samples=14).over(ID)
    # A missing turnover contributes no observation.
    turnover = (block.filter(C("total_turnover").is_not_null())
                .select(ID, "cal_idx", mean.alias("turnover_20d_mean")))
    history = block.filter(C("cal_idx") > block["cal_idx"].max() - 20)
    return bars.join(turnover, on=[ID, "cal_idx"], how="left"), state, history


def _label(bars, future, horizons):
    keys = [ID, "cal_idx"]
    valid = (C("adj_open") > 0) & (C("volume") > 0) & ~C("is_suspended")
    ceiling = ((C("limit_up") > 0) & (C("open") >= C("limit_up") - 1e-6)).fill_null(False)
    lookup = future.select(ID, "cal_idx", pl.when(valid).then(C("adj_open")).alias("_mark"),
                           (valid & ~ceiling).alias("can_buy_t1_open"))
    entry = lookup.select(ID, (C("cal_idx")-1).alias("cal_idx"), C("_mark").alias("_buy"), "can_buy_t1_open")
    bars = bars.join(entry, on=keys, how="left").with_columns(C("can_buy_t1_open").fill_null(False))
    for h in horizons:
        exit_marks = lookup.select(ID, (C("cal_idx")-1-h).alias("cal_idx"), "_mark")
        bars = (bars.join(exit_marks, on=keys, how="left")
                .with_columns(pl.when(C("can_buy_t1_open")).then(C("_mark") / C("_buy") - 1.)
                              .alias(f"fwd_open_ret_{h}d")).drop("_mark"))
    return bars.drop("_buy").sort(DATE, ID).with_columns(C(DATE).cast(pl.String))


def build_daily_panel_parquet(ricequant_root: Path, output_dir: Path, *,
                              years=range(2020, 2027), horizons=(1, 5, 10, 20)) -> dict:
    root, output = Path(ricequant_root), Path(output_dir)
    years, horizons = sorted(set(years)), sorted(set(horizons))
    if not horizons or min(horizons) <= 0:
        raise ValueError("Positive horizons required")
    meta = _instruments(root, years)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"years": {}, "horizons": horizons}
    # The remote launcher sets TMPDIR to the repository SSD.
    scratch = os.environ.get("TMPDIR") or Path.cwd()
    with TemporaryDirectory(dir=scratch, prefix="daily-") as directory:
        temp = Path(directory)
        state = history = None
        offset, chunks = 0, []
        for year in years:
            scans = {k: _project(root, year, k, temp / f"{k}-{year}.parquet")
                     for k in ("stock_bar_1d", "st_status", "trading_status", "index_weight",
                               *OPTIONAL_TABLES)}
            if scans["stock_bar_1d"] is None:
                continue
            cal = (scans["stock_bar_1d"].select(DATE).unique().sort(DATE).collect()
                   .with_row_index("cal_idx", offset=offset).with_columns(C("cal_idx").cast(pl.Int64)))
            offset += cal.height
            for month in range(1, 13):
                days = cal.filter(C(DATE).dt.month() == month)
                if days.is_empty():
                    continue
                bars = _month(scans, meta, days)
                if bars.is_empty():
                    continue
                bars, state, history = _features(bars, state, history)
                path = temp / f"features-{year}-{month}.parquet"
                bars.write_parquet(path)
                chunks.append((year, days["cal_idx"].min(), days["cal_idx"].max(), path))
                del bars
        if not chunks:
            raise ValueError("No matching common-stock bars")
        for year in sorted({c[0] for c in chunks}):
            files, counts, stocks = [], {}, set()
            rows = 0
            for y, start, end, path in chunks:
                if y != year:
                    continue
                stop = end + 1 + max(horizons)
                # Include the current file for its schema even when no future row exists.
                needed = [p for _, a, b, p in chunks if a <= stop and b >= start]
                future = (pl.scan_parquet(needed).filter(C("cal_idx").is_between(start+1, stop))
                          .select(ID, "cal_idx", "adj_open", "open", "limit_up", "volume", "is_suspended")
                          .collect())
                df = _label(pl.read_parquet(path), future, horizons)
                rows += df.height
                stocks.update(df[ID].unique().to_list())
                stats = df.group_by(DATE).agg(
                    [(C("is_tradable") & universe_expr(u, df.columns)).sum().alias(u) for u in UNIVERSES])
                for row in stats.iter_rows(named=True):
                    counts[row.pop(DATE)] = row
                dest = temp / ("labeled-" + path.name)
                df.write_parquet(dest)
                files.append(dest)
                manifest["schema"] = {k: str(v) for k, v in df.schema.items()}
                del df, future
            final = output / f"panel_{year}.parquet"
            pl.scan_parquet(files).sink_parquet(final, compression="zstd", engine="streaming")
            manifest["years"][str(year)] = dict(start=min(counts), end=max(counts), rows=rows,
                                                stocks=len(stocks), universe_daily_counts=counts)
    manifest["built_at"] = datetime.now(timezone.utc).isoformat()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

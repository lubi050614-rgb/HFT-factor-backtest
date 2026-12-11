import json
from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from hft_autofactor.etfbacktest_ingest import (
    AM_END, PM_START, _cross_etf_factors, build_day_parquet, discover_liquid_etfs,
    discover_liquid_etfs_ex_ante, ingest_range, is_t0_etf, load_etf_weights_for_date,
    load_pcf_baskets_for_date, main,
)
from hft_autofactor.validation.ingest_mask_test import (
    _compare_prefix_bit_exact, run_ingest_prefix_mask_test,
)
from hft_autofactor.ingest import (
    BASE_COLUMNS, DEFAULT_FACTORS, WISHLIST_FACTORS, convert_meta_path, load_panel,
)


CROSS = ("mkt_ret_60s", "mkt_ret_300s", "rel_ret_60s", "rel_ret_300s", "mkt_ofi_60s")
TICK = ("signed_cancel_imb_60s", "sweep_vol_ratio_60s", "signed_sweep_imb_60s")
T0 = ("iopv_velocity", "book_avg_px_imb", "session_progress", "vwap_dev_60s",
      "order_vol_imbalance_60s", "large_order_net_share_60s")


def write_table(day, name, rows):
    frame = pl.DataFrame(rows).with_columns(
        pl.col("ts").cast(pl.Datetime("ms")).dt.replace_time_zone("Asia/Shanghai"))
    frame.write_parquet(day / (name + ".parquet"))


@pytest.fixture
def day(tmp_path):
    day = tmp_path / "source" / "202609" / "20260901"
    day.mkdir(parents=True)
    start = datetime(2026, 9, 1, 9, 30)
    quotes, orders, trades = [], [], []
    for code in ("588000.SZ", "159915.SZ"):
        def event(s, **cols):
            return dict(wind_code=code, ts=start + timedelta(seconds=s), **cols)

        for s in [-1, 0, 16, 60, 61, 7200, 7201, 12600, 19620, 19621, 19800, 19801]:
            p = 20000 + s
            q = event(s, price=p, iopv=0, acc_volume=123, acc_amount=500,
                      total_bid_volume=55, total_ask_volume=44, open=p, high=p, low=p, pre_close=p)
            for k in range(1, 6):
                q.update({f"bid_price_{k}": p - 10 * k, f"ask_price_{k}": p + 10 * k,
                          f"bid_volume_{k}": 30, f"ask_volume_{k}": 10})
            if s == 61:
                q["ask_price_1"] = 0
                q["price"] = 0
            quotes.append(q)
        for time, typ, side in [(0, "A", "B"), (1, "0", "S"), (2, "D", "S"),
                                (3, "S", "B"), (4, "U", "B")]:
            orders.append(event(time, order_type=typ, order_code=side))
        for time, typ, side, size in [(-1, "0", "B", 999), (0, "0", "B", 10),
                                     (10, "C", "", 1), (16, "0", "S", 30),
                                     (17, "0", "B", 0), (61, "0", "B", 200)]:
            trades.append(event(time, trade_code=typ, bs_flag=side, price=20000, volume=size,
                                bid_order_id=1, ask_order_id=0))
    for name, rows in [("quote", quotes), ("order", orders), ("trade", trades)]:
        write_table(day, name, rows[::-1])
    return day


def test_cli_partition_and_causal_factors(day, small_cfg):
    codes = ["588000", "159915"]
    args = ["--src-root", str(day.parent.parent), "--out-root", str(small_cfg.out_root),
            "--instruments", ",".join(codes), "--dates", day.name, "--horizons", "1,15"]
    assert main(args) == 0
    panel = load_panel(small_cfg, [day.name], instruments=codes)
    assert set(BASE_COLUMNS + DEFAULT_FACTORS) <= set(panel.columns)
    assert set(CROSS + TICK) <= set(WISHLIST_FACTORS) & set(panel.columns)
    assert set(T0) <= set(WISHLIST_FACTORS) & set(panel.columns)
    assert np.isnan(panel.select(T0[0], T0[1], T0[4], T0[5]).to_numpy()).all()
    assert panel.schema["flags"] == pl.UInt32 and panel.schema["channel"] == pl.Int32
    assert all(panel.schema[c] == pl.Float64 for c in set(panel.columns) - set(BASE_COLUMNS) - {"channel"})
    expected = {"588000": ("sse", 54000000, 1, .5), "159915": ("szse", 53820000, 0, 1/3)}
    for code, (exchange, end, arrival, cancels) in expected.items():
        part = panel.filter(pl.col("instrument") == code)
        assert part["exchange"].unique().to_list() == [exchange]
        assert part["snap_seq"].to_list() == list(range(len(part)))
        assert part["ts_ms"][0] == 34200000 and part["ts_ms"][-1] == end
        first, second, minute, invalid = part.head(4).to_dicts()
        assert first["flags"] == 4 and invalid["flags"] == 12
        assert first["mid_px"] == 2 and first["quoted_spread_ticks"] == pytest.approx(2)
        assert first["oir"] == pytest.approx(.5) and first["wdi"] == pytest.approx(.5)
        assert first["depth_bid5"] == 150 and first["microprice_dev"] == pytest.approx(2.5)
        assert first["fwd_mid_ret_15s"] == pytest.approx(16 / 20000)
        assert second["fwd_last_ret_15s"] == pytest.approx(20060 / 20016 - 1)
        assert np.isnan(invalid["mid_px"]) and np.isnan(invalid["last_px"])
        assert np.isnan(part.filter(pl.col("ts_ms") == 41400000)["fwd_mid_ret_15s"][0])
        assert np.isnan(part["fwd_last_ret_15s"][-1])
        assert second["trade_imbalance_15s"] == -1
        assert np.isnan(minute["fwd_mid_ret_1s"]) and np.isnan(minute["fwd_last_ret_1s"])
        assert minute["ofi_60s"] == pytest.approx(2)
        assert minute["mkt_ofi_60s"] == pytest.approx(2)
        assert minute["mkt_ret_60s"] == pytest.approx(np.log(20060 / 20000))
        assert minute["rel_ret_60s"] == pytest.approx(0)
        assert minute["ofi_15s"] == pytest.approx(1)
        log_returns = np.diff(np.log([20000, 20016, 20060]))
        assert minute["rv_60s"] == pytest.approx(np.linalg.norm(log_returns))
        assert minute["buy_vol_60s"] == 10 and minute["sell_vol_60s"] == 30
        assert minute["avg_trade_size_60s"] == 20 and minute["trade_gap_ms"] == 44000
        assert minute["large_trade_share_60s"] == .75 and minute["large_trade_net_share_60s"] == -.75
        assert minute["order_arrival_60s"] == arrival
        assert minute["cancel_ratio_60s"] == pytest.approx(cancels)
        assert minute["book_event_intensity_60s"] == pytest.approx((4 if exchange == "sse" else 5) / 60)
    path = small_cfg.parquet_path(day.name)
    meta = json.loads(convert_meta_path(path).read_text())
    assert meta["source"] == "etfbacktest_parquet" and meta["n_rows"] == len(panel)
    assert meta["instruments"] == sorted(codes)
    assert meta["schema_version"] == 2
    assert meta["universe"] == "all" and meta["t0_instruments"] == []
    mtime = path.stat().st_mtime_ns
    assert main(args) == 0 and path.stat().st_mtime_ns == mtime
    del meta["schema_version"]
    convert_meta_path(path).write_text(json.dumps(meta))
    assert main(args) == 0
    assert json.loads(convert_meta_path(path).read_text())["schema_version"] == 2
    build_day_parquet(day, small_cfg.out_root, instruments=codes[:1], overwrite=True)
    assert pl.read_parquet(path)["instrument"].unique().to_list() == codes[:1]
    assert np.isnan(pl.read_parquet(path, columns=CROSS).to_numpy()).all()


def test_t0_quote_and_flow_values(day, small_cfg):
    quotes = pl.read_parquet(day / "quote.parquet").with_columns(
        pl.col("open").alias("iopv"), (pl.col("open") - 10).alias("avg_bid_price"),
        (pl.col("open") + 30).alias("avg_ask_price"))
    quotes.write_parquet(day / "quote.parquet")
    trades = pl.read_parquet(day / "trade.parquet").with_columns(
        pl.when(pl.col("bs_flag") == "S").then(21000).otherwise(pl.col("price")).alias("price"))
    trades.write_parquet(day / "trade.parquet")
    orders = []
    for code, add in [("588000.SZ", "A"), ("159915.SZ", "0")]:
        for sec, kind, side, vol in [(0, add, "B", 10), (16, add, "S", 30),
                                     (16, add, "?", 999), (16, "D", "B", 888),
                                     (16, add, "S", -1), (61, add, "B", 70)]:
            orders.append(dict(wind_code=code, ts=datetime(2026, 9, 1, 9, 30) + timedelta(seconds=sec),
                               order_type=kind, order_code=side, volume=vol))
    write_table(day, "order", orders)
    codes = ["588000", "159915"]

    def build():
        path = build_day_parquet(day, small_cfg.out_root, instruments=codes, overwrite=True)
        return pl.read_parquet(path).sort("instrument", "ts_ms")

    panel = build()
    start = 34_200_000
    for code in codes:
        rows = {r["ts_ms"]: r for r in panel.filter(pl.col("instrument") == code).to_dicts()}
        end = max(rows)
        assert np.isnan(rows[start]["iopv_velocity"])
        assert rows[start]["session_progress"] == 0
        expected = [(20060 / 20000 - 1) * 1e4 / 60, 10 / 20060 * 1e4, .5 * 60 / 7200,
                    (20750 / 20060 - 1) * 1e4, -.5, -.75]
        np.testing.assert_allclose([rows[start + 60_000][c] for c in T0], expected)
        assert np.isnan(rows[start + 61_000]["book_avg_px_imb"])
        assert np.isnan(rows[start + 61_000]["vwap_dev_60s"])
        assert rows[start + 61_000]["order_vol_imbalance_60s"] == pytest.approx(.4)
        assert rows[start + 61_000]["large_order_net_share_60s"] == pytest.approx(.7)
        assert rows[AM_END]["session_progress"] == rows[PM_START]["session_progress"] == .5
        assert rows[end]["session_progress"] == 1
        assert np.isnan([rows[PM_START][c] for c in (T0[0], *T0[3:])]).all()
        late = start + 19_620_000
        assert rows[late]["iopv_velocity"] == pytest.approx((39620 / 32600 - 1) * 1e4 / 7020)

    for table in ("quote", "trade", "order"):
        path = day / f"{table}.parquet"
        pl.read_parquet(path).filter(pl.col("ts").dt.hour() < 12).write_parquet(path)
    np.testing.assert_allclose(build().select(T0).to_numpy(),
                               panel.filter(pl.col("ts_ms") <= AM_END).select(T0).to_numpy())


def test_discovery_filters_and_ranks(tmp_path):
    rows = [("588000", 20), ("159915", 30), ("511123", 100), ("519001", 200), ("512000", 40)]
    codes = [code for code, _ in rows] + [code for code, _ in rows[:-1]]
    amounts = dict(rows)
    pl.DataFrame({"wind_code": [c + ".SZ" for c in codes], "acc_amount": [amounts[c] for c in codes]}
                 ).write_parquet(tmp_path / "quote.parquet")
    assert discover_liquid_etfs(tmp_path, min_rows=2) == ["159915", "588000"]
    assert discover_liquid_etfs(tmp_path, min_rows=1, top_n=1) == ["512000"]


def test_universe_classification_and_discovery(tmp_path):
    t0 = ("513999", "518000", "159501", "159511", "159521", "159571", "159601", "159611",
          "159631", "159651", "159741", "159751", "159791", "159891", "159920", "159934",
          "159937", "159941", "159980", "159981", "159985")
    t1 = ("588000", "510300", "159919", "159935", "159982", "159986")
    assert all(map(is_t0_etf, t0)) and not any(map(is_t0_etf, t1))
    codes = ["588000", "513999", "159985", "159915"]
    pl.DataFrame({"wind_code": codes, "acc_amount": [4, 3, 2, 1]}).write_parquet(
        tmp_path / "quote.parquet")
    assert discover_liquid_etfs(tmp_path, min_rows=1, top_n=2, universe="t0") == codes[1:3]
    assert discover_liquid_etfs(tmp_path, min_rows=1, top_n=2, universe="t1") == codes[::3]
    with pytest.raises(ValueError, match="universe"):
        discover_liquid_etfs(tmp_path, universe="other")


def test_cli_universe_filters_panel_and_metadata(day, small_cfg):
    for table in ("quote", "order", "trade"):
        path = day / f"{table}.parquet"
        frame = pl.read_parquet(path).with_columns(
            pl.col("wind_code").str.replace("588000.SZ", "513000.SH", literal=True))
        frame.write_parquet(path)
    args = ["--src-root", str(day.parent.parent), "--out-root", str(small_cfg.out_root),
            "--instruments", "513000,159915"]
    path = small_cfg.parquet_path(day.name)
    for universe, codes in [("all", ["159915", "513000"]), ("t0", ["513000"]), ("t1", ["159915"])]:
        assert main(args + ["--universe", universe]) == 0
        assert sorted(pl.read_parquet(path)["instrument"].unique()) == codes
        meta = json.loads(convert_meta_path(path).read_text())
        assert meta["universe"] == universe and meta["instruments"] == codes
        assert meta["t0_instruments"] == (["513000"] if "513000" in codes else [])


def test_signed_cancels_and_sweeps(day, small_cfg):
    start = datetime(2026, 9, 1, 9, 30)
    orders, trades = [], []
    for code in ("588000.SZ", "159915.SZ"):
        def event(sec, **cols):
            return dict(wind_code=code, ts=start + timedelta(seconds=sec), **cols)

        for sec, side in [(0, "B"), (16, "S"), (16, "S"), (16, "?")]:
            orders.append(event(sec, order_type="D", order_code=side))
        for sec, bid, ask in [(0, 0, 3), (16, 2, 0), (16, 2, 0), (16, 1, 1), (16, 0, 0)]:
            trades.append(event(sec, trade_code="C", bs_flag="", price=999, volume=999,
                                bid_order_id=bid, ask_order_id=ask))
        for sec, px, qty, side in [(0, 10, 10, "B"), (0, 11, 30, "S"), (0, 11, 5, "?"),
                                   (16, 12, 50, "B"), (16, 12, 5, "S"), (16, 13, 0, "B"),
                                   (16, 0, 10, "S"), (16.001, 14, 25, "S")]:
            if code == "159915.SZ" and sec == 0:
                px = 9  # Same-time prints on the other ETF cannot create a sweep.
            trades.append(event(sec, trade_code="0", bs_flag=side, price=px, volume=qty,
                                bid_order_id=1, ask_order_id=1))
    write_table(day, "order", orders[::-1])
    write_table(day, "trade", trades[::-1])
    path = build_day_parquet(day, small_cfg.out_root, instruments=["588000", "159915"])
    for code, direction, swept in [("588000", 1, 1), ("159915", -1, 0)]:
        rows = pl.read_parquet(path).filter(pl.col("instrument") == code).select(TICK).to_numpy()
        expected = [[direction, swept, -20/45 * swept], [-direction/3, .45 * swept, -.2 * swept],
                    [-direction/3, 45/125 * swept, -20/125 * swept], [-direction, 0, 0]]
        np.testing.assert_allclose(rows[:4], expected)
        assert np.isnan(rows[4:]).all()


def test_asynchronous_leave_one_out_matches_causal_reference():
    # The third ETF has no afternoon quotes. Invalid latest observations and
    # sparse historical anchors exercise independent finite counts per feature.
    frames = []
    for j, offsets in enumerate(([0, 60, 70, 301, 362], [2, 59, 70, 305], [5, 69, 303])):
        t = [AM_END - 400_000 + s * 1000 for s in offsets]
        if j < 2:
            t += [PM_START + (s + j) * 1000 for s in (0, 62, 310)]
        mid = np.arange(len(t), dtype=float) * (j + 1) + 10
        ofi = np.arange(len(t), dtype=float) + j
        if j == 1:
            mid[2] = np.nan
            ofi[1] = np.nan
        frames.append(pl.DataFrame(dict(ts_ms=t, mid_px=mid, ofi_60s=ofi)))

    def returns(history):
        last = history[-1]
        result = []
        for delay in (60_000, 300_000):
            anchor = next((r for r in reversed(history) if r[0] <= last[0] - delay), None)
            result.append(np.log(last[1] / anchor[1]) if anchor else np.nan)
        return [*result, last[2]]

    histories = [frame.rows() for frame in frames]
    for j, result in enumerate(_cross_etf_factors(frames)):
        for row in result.iter_rows(named=True):
            now = row["ts_ms"]
            peers = []
            for k, history in enumerate(histories):
                past = [r for r in history if r[0] <= now and (r[0] < PM_START) == (now < PM_START)]
                if k == j:
                    own = returns(past)
                elif past:
                    peers.append(returns(past))
            market = []
            for i in range(3):
                valid = [p[i] for p in peers if np.isfinite(p[i])]
                market.append(np.mean(valid) if valid else np.nan)
            expected = [*market[:2], own[0] - market[0], own[1] - market[1], market[2]]
            np.testing.assert_allclose([row[name] for name in CROSS], expected, atol=1e-14)


SYNTHETIC = ("syn_iopv_px", "iopv_velocity", "basket_ret_60s", "basket_ret_300s",
             "iopv_lead_60s", "iopv_lead_300s")


@pytest.fixture
def basket_day(day):
    weights, instruments = day.parent / "weights.csv", day.parent / "etfs.csv"
    instruments.write_text("trading_code,underlying_order_book_id\n588000,000300.XSHG\n159915,000905.XSHG\n")
    weights.write_text("index_code,security_code,trade_date,weight\n"
                       "000300,000001,2026-08-28,1\n000300,000001,2026-08-31,3\n"
                       "000300,600519,2026-08-31,1\n000300,600519,2026-09-02,1\n"
                       "000905,000001,2026-09-02,1\n")
    quotes = pl.read_parquet(day / "quote.parquet")
    ticks_ms = quotes.with_columns(pl.col("ts").cast(pl.Int64))
    template = ticks_ms.filter(pl.col("wind_code") == "588000.SZ").sort("ts").row(1, named=True)
    rows = [dict(template, ts=template["ts"] + 300_000,
                 bid_price_1=20190, ask_price_1=20210)]
    for code, ticks in [("000001.SZ", [(0, 10000), (59, 10400), (299, 10800), (19621, 10300)]),
                        ("600519.SH", [(0, 10000), (60, 9800), (12600, 10100)])]:
        for sec, px in ticks:
            rows.append(dict(template, wind_code=code, ts=template["ts"] + sec * 1000,
                             pre_close=10000, bid_price_1=px-10, ask_price_1=px+10 if sec != 60 else 0,
                             price=px if sec == 60 else 99999))
    extra = pl.DataFrame(rows, schema=ticks_ms.schema).cast(quotes.schema)
    pl.concat([quotes, extra]).write_parquet(day / "quote.parquet")
    return weights, instruments


def test_synthetic_iopv_math_and_sessions(day, small_cfg, basket_day):
    weights, instruments = basket_day
    args = ["--src-root", str(day.parent.parent), "--out-root", str(small_cfg.out_root),
            "--instruments", "588000,159915", "--index-weight-csv", str(weights),
            "--instrument-etf-csv", str(instruments)]
    assert main(args) == 0
    panel = pl.read_parquet(small_cfg.parquet_path(day.name))
    assert np.isnan(panel.filter(pl.col("instrument") == "159915").select(SYNTHETIC).to_numpy()).all()
    rows = {r["ts_ms"] - 34_200_000: r for r in
            panel.filter(pl.col("instrument") == "588000").iter_rows(named=True)}
    minute = rows[60_000]
    basket = .75 * .04 - .25 * .02
    syn = 2.006 * (1 + basket)
    assert minute["syn_iopv_px"] == pytest.approx(syn)
    assert minute["flags"] == 0 and rows[61_000]["flags"] == 8
    assert minute["iopv_premium"] == pytest.approx((2.006 - syn) / syn * 1e4)
    assert minute["iopv_velocity"] == pytest.approx(basket / 60 * 1e4)
    assert minute["basket_ret_60s"] == pytest.approx(np.log1p(basket))
    assert minute["iopv_lead_60s"] == pytest.approx((np.log1p(basket) - np.log(2.006 / 2)) * 1e4)
    five_min = np.log1p(.75 * .08 - .25 * .02)
    assert rows[300_000]["basket_ret_300s"] == pytest.approx(five_min)
    assert rows[300_000]["iopv_lead_300s"] == pytest.approx((five_min - np.log(2.02 / 2)) * 1e4)
    assert np.isnan(rows[PM_START - 34_200_000]["syn_iopv_px"])
    assert rows[12_600_000]["flags"] == 4
    assert rows[19_621_000]["syn_iopv_px"] == pytest.approx(3.9621 * (1 + .75 * .03 + .25 * .01))
    assert np.isnan(rows[19_621_000]["basket_ret_300s"])


@pytest.mark.parametrize("truncate", [False, True])
def test_synthetic_iopv_future_invariance(day, small_cfg, basket_day, truncate):
    def early_rows():
        path = build_day_parquet(day, small_cfg.out_root, instruments=["588000"], overwrite=True,
                                 index_weight_csv=basket_day[0], instrument_etf_csv=basket_day[1])
        return pl.read_parquet(path).filter(pl.col("ts_ms") <= 34_261_000).select(SYNTHETIC).to_numpy()

    expected = early_rows()
    path = day / "quote.parquet"
    quotes = pl.read_parquet(path)
    future = (pl.col("ts").dt.hour() >= 10) | (pl.col("ts").dt.minute() > 31)
    if truncate:
        quotes = quotes.filter(~future)
    else:
        quotes = quotes.with_columns(pl.when(future & (pl.col("wind_code") == "000001.SZ"))
                                     .then(12000).otherwise(pl.col(c)).alias(c)
                                     for c in ("bid_price_1", "ask_price_1"))
    quotes.write_parquet(path)
    np.testing.assert_allclose(early_rows(), expected)


@pytest.mark.parametrize("provided", [None, "index_weight_csv", "instrument_etf_csv"])
def test_synthetic_iopv_missing_inputs(day, small_cfg, provided):
    options = {provided: day / "unused.csv"} if provided else {}
    path = build_day_parquet(day, small_cfg.out_root, instruments=["588000"], **options)
    panel = pl.read_parquet(path)
    assert np.isnan(panel.select(SYNTHETIC).to_numpy()).all()
    assert (panel["flags"] & 4).eq(4).all()


def test_ex_ante_t1_discovery_blocks_same_day_lookahead(day, small_cfg):
    src_root = day.parent.parent
    # Only 20260901 exists -> automatic discovery without T-1 must fail unless explicitly allowed
    with pytest.raises(ValueError, match="T-1"):
        build_day_parquet(day, small_cfg.out_root, instruments=None, top_n=1, overwrite=True)

    # Create Day T=20260902 where acc_amount ranking is REVERSED vs T-1=20260901!
    day2 = day.parent / "20260902"
    day2.mkdir(parents=True)
    # On T-1 (20260901): make 588000 higher turnover (9000) than 159915 (100)
    q1 = pl.read_parquet(day / "quote.parquet").with_columns(
        pl.when(pl.col("wind_code") == "588000.SZ").then(9000).otherwise(100).alias("acc_amount")
    )
    q1.write_parquet(day / "quote.parquet")
    # On T (20260902): reverse turnover so 159915 is 99999 and 588000 is 10
    q2 = q1.with_columns(
        (pl.col("ts") + timedelta(days=1)).alias("ts"),
        pl.when(pl.col("wind_code") == "159915.SZ").then(99999).otherwise(10).alias("acc_amount"),
    )
    q2.write_parquet(day2 / "quote.parquet")
    for tbl in ("order", "trade"):
        pl.read_parquet(day / f"{tbl}.parquet").with_columns(
            (pl.col("ts") + timedelta(days=1)).alias("ts")
        ).write_parquet(day2 / f"{tbl}.parquet")

    # discover_liquid_etfs_ex_ante(20260902) must pick 588000 from T-1 (20260901), NOT 159915 from T!
    ref_date, codes = discover_liquid_etfs_ex_ante(src_root, "20260902", top_n=1, min_rows=1)
    assert ref_date == "20260901"
    assert codes == ["588000"]

    # Reference day >= target date must be rejected
    with pytest.raises(ValueError, match="strictly earlier"):
        build_day_parquet(day2, small_cfg.out_root, instruments=None, reference_day_dir=day2, overwrite=True)

    # ingest_range on 20260902 automatically resolves T-1=20260901 (with min_rows patched via discover)
    out_paths = ingest_range(src_root, small_cfg.out_root, dates=["20260902"],
                             instruments=None, top_n=1, min_rows=1, overwrite=True)
    assert len(out_paths) == 1
    meta = json.loads(convert_meta_path(out_paths[0]).read_text(encoding="utf-8"))
    assert meta["universe_selection_mode"] == "ex_ante_prev_day"
    assert meta["universe_reference_date"] == "20260901"
    assert meta["instruments"] == ["588000"]


def test_ex_ante_weights_exclude_same_day_post_close(tmp_path):
    weights_csv = tmp_path / "weights.csv"
    etfs_csv = tmp_path / "etfs.csv"
    etfs_csv.write_text("trading_code,underlying_order_book_id\n588000,000300.XSHG\n")
    # 2026-09-01 is same-day T (must be excluded when ingesting 20260901!); 2026-08-31 is T-1!
    weights_csv.write_text(
        "index_code,security_code,trade_date,weight\n"
        "000300,000001,2026-08-31,1.0\n"
        "000300,600519,2026-09-01,1.0\n"
    )
    _, baskets = load_etf_weights_for_date("20260901", ["588000"], weights_csv, etfs_csv)
    assert baskets == {"000300": {"000001": pytest.approx(1.0)}}


@pytest.fixture
def pcf(tmp_path):
    components, cash = tmp_path / "components.parquet", tmp_path / "cash.parquet"
    single, cross = "588000.XSHG", "159915.XSHE"
    allowed, mandatory = "允许", "必须"
    prior, today, future = "2026-08-31", "2026-09-01", "2026-09-02"
    pl.DataFrame([
        (prior, single, "600519.XSHG", 400, allowed),
        (today, single, "000001.XSHE", 200, None),
        (future, single, "600519.XSHG", 400, allowed),
        (prior, cross, "000001.XSHE", 50, allowed),
        (prior, cross, "600519.XSHG", 50, "禁止"),
        (prior, cross, "159900", 1000, mandatory),
        (prior, cross, "688001.XSHG", 1000, mandatory),
        (prior, cross, "00700.XHKG", 1000, allowed),
        (prior, cross, "300001.XSHE", 0, allowed),
    ], schema=["trade_date", "order_book_id", "stock_code", "stock_amount", "cash_substitute"],
       orient="row").write_parquet(components)
    pl.DataFrame([(prior, single, 800, 100), (today, single, 202, 100),
                  (future, single, 900, 100), (prior, cross, 200, 100)],
                 schema=["trade_date", "order_book_id", "nav_per_basket", "unit_subscribe_redeem"],
                 orient="row").with_columns(pl.col("trade_date").str.to_date()).write_parquet(cash)
    return components, cash


def test_pcf_exact_weights_and_dates(pcf):
    closes = dict.fromkeys(["000001", "600519", "159900", "688001", "00700", "300001"], 1.)
    closes["600519"] = 2.
    mapping, baskets, anchors = load_pcf_baskets_for_date(
        "20260901", ["588000", "159915"], *pcf, closes)
    assert mapping == {"588000": "588000", "159915": "159915"}
    assert anchors == {"588000": 2.02, "159915": 2.}
    assert baskets["588000"] == {"000001": 1.}
    assert baskets["159915"] == pytest.approx({"000001": 1/3, "600519": 2/3})


def test_pcf_nav_and_cache(day, basket_day, pcf, small_cfg):
    quotes = day / "quote.parquet"
    pl.read_parquet(quotes).with_columns(
        pl.when(pl.col("wind_code") == "588000.SZ").then(20000).otherwise(pl.col("pre_close"))
        .alias("pre_close")).write_parquet(quotes)
    args = dict(instruments=["588000", "159915"])

    def read():
        path = build_day_parquet(day, small_cfg.out_root, **args)
        return pl.read_parquet(path).filter(pl.col("instrument") == "588000")

    assert read()["syn_iopv_px"].is_nan().all()
    args.update(pcf_components_parquet=pcf[0], pcf_cash_parquet=pcf[1])
    rows = {row["ts_ms"] - 34_200_000: row for row in read().iter_rows(named=True)}
    for seconds, change, mid in [(60, .04, 2.006), (300, .08, 2.02)]:
        row = rows[seconds * 1000]
        syn = 2.02 * (1 + change)
        assert row["syn_iopv_px"] == pytest.approx(syn)
        assert row["iopv_premium"] == pytest.approx((mid / syn - 1) * 1e4)
        assert row["flags"] & 4 == 0
        assert row[f"basket_ret_{seconds}s"] == pytest.approx(np.log1p(change))
        assert row[f"iopv_lead_{seconds}s"] == pytest.approx((np.log1p(change) - np.log(mid / 2)) * 1e4)
    terms = pl.read_parquet(pcf[1])
    terms.with_columns(pl.lit(1000).alias("nav_per_basket")).write_parquet(pcf[1])
    invalid = read()
    assert invalid.height > 0
    assert np.isnan(invalid.select(SYNTHETIC).to_numpy()).all()
    assert (invalid["flags"] & 4).eq(4).all()
    alternate = pcf[1].with_name("alternative.parquet")
    terms.with_columns(pl.lit(10).alias("unit_subscribe_redeem")).write_parquet(alternate)
    args.update(pcf_cash_parquet=alternate)
    minute = read().filter(pl.col("ts_ms") == 34_260_000).row(0, named=True)
    assert minute["syn_iopv_px"] == pytest.approx(2 * 1.04)


def test_hybrid_pcf_csv_cli(day, small_cfg, basket_day, pcf):
    pl.read_parquet(pcf[0]).filter(pl.col("order_book_id") == "159915.XSHE").write_parquet(pcf[0])
    weights, etfs = basket_day
    etfs.write_text("trading_code,underlying_order_book_id\n588000,000300.XSHG\n159915,000300.XSHG\n")
    assert main(["--src-root", str(day.parent.parent), "--out-root", str(small_cfg.out_root),
                 "--instruments", "588000,159915", "--pcf-components-parquet", str(pcf[0]),
                 "--pcf-cash-parquet", str(pcf[1]), "--index-weight-csv", str(weights),
                 "--instrument-etf-csv", str(etfs)]) == 0
    minute = pl.read_parquet(small_cfg.parquet_path(day.name)).filter(pl.col("ts_ms") == 34_260_000)
    assert dict(minute.select("instrument", "syn_iopv_px").iter_rows()) == pytest.approx(
        {"159915": 2 * 1.01, "588000": 2.006 * 1.025})


def test_ingest_prefix_mask_bit_exact_with_synthetic_iopv(day, basket_day):
    weights, instruments = basket_day
    # Multi-cutoff AM + PM bit-exact prefix invariance across ALL non-label columns including synthetic IOPV
    cutoffs = [34_261_000, 34_500_000, AM_END, PM_START + 60_000]
    report = run_ingest_prefix_mask_test(
        day,
        instruments=["588000", "159915"],
        cutoffs_ms=cutoffs,
        horizons=(15, 60),
        index_weight_csv=weights,
        instrument_etf_csv=instruments,
    )
    assert report.passed, f"prefix mask mismatches: {report.mismatches}"
    for col in (*SYNTHETIC, "iopv_premium", "flags", *CROSS):
        assert col in report.checked_columns

    # Positive control: a 1-row perturbation in syn_iopv_px before cutoff MUST be caught!
    df_a = pl.DataFrame({"instrument": ["588000"], "ts_ms": [34_260_000], "syn_iopv_px": [2.05]})
    df_b = pl.DataFrame({"instrument": ["588000"], "ts_ms": [34_260_000], "syn_iopv_px": [2.06]})
    bad = _compare_prefix_bit_exact(df_a, df_b, 34_261_000, ["syn_iopv_px"])
    assert len(bad) == 1 and bad[0]["column"] == "syn_iopv_px"


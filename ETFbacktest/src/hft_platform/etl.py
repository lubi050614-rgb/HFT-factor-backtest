"""Stream full-market Parquet row groups into per-symbol daily files."""
import argparse
from bisect import bisect_left
from contextlib import ExitStack
from datetime import date
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


REQUIRED = {
    "order": ["wind_code", "ts", "exchange_order_id", "order_code", "order_type",
              "price", "volume"],
    "trade": ["wind_code", "ts", "trade_id", "trade_code", "bs_flag", "price",
              "volume", "ask_order_id", "bid_order_id"],
    "quote": ["wind_code", "ts", "price", "volume", "amount", "trade_count",
              "acc_volume", "acc_amount", "open", "high", "low", "pre_close"] + [
                  f"{side}_{field}_{i}" for side in ("ask", "bid")
                  for field in ("price", "volume") for i in range(1, 11)],
}
OPTIONAL = ["local_ts", "seq", "channel", "halted", "limit_up", "limit_down"]
UNIT_NOTE = "inferred_shares_and_cny"


def _ymd(value):
    if not re.fullmatch(r"[0-9]{8}|[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError(f"Invalid date: {value}")
    return date.fromisoformat(value).strftime("%Y%m%d")


def _source(directory, ymd, kind):
    legacy = directory / f"{ymd}-{kind}"
    return legacy if legacy.is_file() else directory / f"{kind}.parquet"


def discover_days(input_root: Path, dates: list[str] | None = None) -> list[tuple[str, Path]]:
    root = Path(input_root)
    wanted = {_ymd(d) for d in dates} if dates is not None else None
    found = {}
    def register(ymd, directory):
        if wanted is not None and ymd not in wanted:
            return
        _ymd(ymd)
        if not all(_source(directory, ymd, k).is_file() for k in REQUIRED):
            raise ValueError(f"Incomplete Parquet day {ymd} in {directory}")
        if ymd in found and found[ymd] != directory:
            raise ValueError(f"Ambiguous source for {ymd}")
        found[ymd] = directory

    for path in root.iterdir():
        if path.is_dir() and re.fullmatch(r"[0-9]{8}", path.name):
            register(path.name, path)
        elif path.is_file() and re.fullmatch(r"[0-9]{8}-(order|trade|quote)", path.name):
            register(path.name[:8], root)
    if (root / "quote.parquet").is_file():
        if re.fullmatch(r"[0-9]{8}", root.name):
            ymd = root.name
        else:
            with pq.ParquetFile(root / "quote.parquet") as pf:
                batch = next(pf.iter_batches(columns=["ts"], batch_size=1), None)
            if batch is None:
                raise ValueError(f"Cannot infer date from empty quotes in {root}")
            ymd = batch.column(0)[0].as_py().strftime("%Y%m%d")
        register(ymd, root)
    if wanted and wanted - found.keys():
        raise ValueError(f"Missing requested dates: {sorted(wanted - found.keys())}")
    return sorted(found.items())


def discover_top_sz_etfs(day_dir: Path, ymd: str, top_n: int) -> list[dict]:
    if top_n < 0:
        raise ValueError("top_n must be nonnegative")
    metrics = ["acc_amount", "acc_volume", "trade_count"]
    totals = {}
    with pq.ParquetFile(_source(day_dir, ymd, "quote")) as pf:
        for batch in pf.iter_batches(columns=["wind_code", *metrics]):
            table = pa.Table.from_batches([batch])
            etfs = table.filter(pc.match_substring_regex(table["wind_code"], r"^159[0-9]{3}\.SZ$"))
            grouped = etfs.group_by("wind_code").aggregate(
                [("wind_code", "count"), *((m, "max") for m in metrics)])
            for row in grouped.to_pylist():
                code = row["wind_code"]
                total = totals.setdefault(code, dict(wind_code=code, rows=0, **dict.fromkeys(metrics)))
                total["rows"] += row["wind_code_count"]
                for m in metrics:
                    value = row[m + "_max"]
                    if value is not None and (total[m] is None or value > total[m]):
                        total[m] = value
    def rank(record):
        return tuple(record[m] if record[m] is not None else float("-inf")
                     for m in ("trade_count", "acc_amount", "wind_code"))
    return sorted(totals.values(), key=rank, reverse=True)[:top_n]


def _completed(directory):
    if not all((directory / f"{kind}.parquet").is_file() for kind in REQUIRED):
        return False
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
    except (FileNotFoundError, UnicodeError, ValueError):
        return False
    return isinstance(manifest, dict) and manifest.get("status") == "ok"


def _split_table(path, ymd, kind, stages, compression):
    symbols = sorted(stages)
    writers = {}
    with ExitStack() as stack:
        pf = stack.enter_context(pq.ParquetFile(path))
        schema = pf.schema_arrow
        missing = set(REQUIRED[kind]) - set(schema.names)
        if missing:
            raise ValueError(f"{path} missing columns: {sorted(missing)}")
        columns = REQUIRED[kind] + [c for c in OPTIONAL if c in schema.names]
        wind_index = pf.schema.names.index("wind_code")
        targets = pa.array(symbols, type=schema.field("wind_code").type)
        for rg in range(pf.num_row_groups):
            stats = pf.metadata.row_group(rg).column(wind_index).statistics
            if stats is not None and stats.has_min_max:
                lo, hi = stats.min, stats.max
                if isinstance(lo, bytes):
                    lo, hi = lo.decode(), hi.decode()
                index = bisect_left(symbols, lo)
                if index == len(symbols) or symbols[index] > hi:
                    continue
            table = pf.read_row_group(rg, columns=columns)
            matches = table.filter(pc.is_in(table["wind_code"], value_set=targets))
            for symbol in pc.unique(matches["wind_code"]).to_pylist():
                rows = matches.filter(pc.equal(matches["wind_code"], symbol))
                if symbol not in writers:
                    metadata = {b"price_scale": b"10000", b"unit_note": UNIT_NOTE.encode(),
                                b"source_date": ymd.encode(), b"symbol": symbol.encode(),
                                b"table": kind.encode()}
                    writer = pq.ParquetWriter(stages[symbol] / f"{kind}.parquet.part",
                                              rows.schema.with_metadata(metadata),
                                              compression=compression)
                    writers[symbol] = stack.enter_context(writer)
                writers[symbol].write_table(rows)
    missing = set(symbols) - writers.keys()
    if missing:
        raise ValueError(f"No {kind} rows for {sorted(missing)} on {ymd}")


def _manifest(stage, symbol, ymd, verify):
    files = {}
    balances = {}
    prints = cancels = trade_volume = cancel_volume = 0
    with pq.ParquetFile(stage / "order.parquet.part") as pf:
        orders = pf.metadata.num_rows
        if verify:
            for batch in pf.iter_batches(columns=["exchange_order_id", "volume"]):
                for oid, qty in zip(*(col.to_pylist() for col in batch.columns)):
                    if oid in balances:
                        raise ValueError(f"{symbol} {ymd}: duplicate order {oid}")
                    balances[oid] = qty
    with pq.ParquetFile(stage / "trade.parquet.part") as pf:
        trade_rows = pf.metadata.num_rows
        columns = ["trade_code", "volume", "bid_order_id", "ask_order_id"]
        for batch in pf.iter_batches(columns=columns):
            for code, qty, bid, ask in zip(*(col.to_pylist() for col in batch.columns)):
                if code == "C":
                    cancels += 1
                    cancel_volume += qty
                elif code == "0":
                    prints += 1
                    trade_volume += qty
                elif verify:
                    raise ValueError(f"{symbol} {ymd}: unknown trade code {code}")
                if verify:
                    if qty < 0:
                        raise ValueError(f"{symbol} {ymd}: negative trade quantity")
                    for oid in (bid, ask):
                        if oid:
                            if oid not in balances or qty > balances[oid]:
                                raise ValueError(f"{symbol} {ymd}: order balance violation for {oid}")
                            balances[oid] -= qty
    with pq.ParquetFile(stage / "quote.parquet.part") as pf:
        quotes = pf.metadata.num_rows
        last = pf.read_row_group(pf.num_row_groups - 1, columns=["acc_volume", "trade_count"])
        acc_volume, trade_count = (col[-1].as_py() for col in last.columns)
    if verify and ((acc_volume is not None and acc_volume != trade_volume)
                   or (trade_count is not None and trade_count != prints)):
        raise ValueError(f"{symbol} {ymd}: end-of-day volume/count mismatch "
                         f"(prints {prints}, volume {trade_volume}, quote {trade_count}, {acc_volume})")
    for kind, rows in (("order", orders), ("trade", trade_rows), ("quote", quotes)):
        files[kind] = dict(rows=rows, bytes=(stage / f"{kind}.parquet.part").stat().st_size)
    return dict(symbol=symbol, date=ymd, status="ok", price_scale=10000, unit_note=UNIT_NOTE,
                files=files, reconciliation=dict(orders=orders, prints=prints, cancels=cancels,
                trade_volume=trade_volume, cancel_volume=cancel_volume, last_quote_acc_volume=acc_volume,
                last_quote_trade_count=trade_count, verified=verify))


def split_day(day_dir: Path, ymd: str, symbols, output_root: Path, *, skip_existing=True,
              verify=True, compression="snappy"):
    """Return newly published manifests. A completed day needs no source reads."""
    ymd = _ymd(ymd)
    destinations = {}
    for symbol in dict.fromkeys(symbols):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", symbol) or symbol.endswith("."):
            raise ValueError(f"Invalid symbol: {symbol!r}")
        dest = Path(output_root) / symbol / ymd
        if not skip_existing or not _completed(dest):
            destinations[symbol] = dest
    if not destinations:
        return []
    manifests = []
    with ExitStack() as stack:
        stages = {}
        for symbol, dest in destinations.items():
            dest.mkdir(parents=True, exist_ok=True)
            stages[symbol] = Path(stack.enter_context(TemporaryDirectory(dir=dest)))
        for kind in REQUIRED:
            _split_table(_source(day_dir, ymd, kind), ymd, kind, stages, compression)
        for symbol, stage in stages.items():
            manifest = _manifest(stage, symbol, ymd, verify)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
            manifests.append(manifest)
        for symbol, stage in stages.items():
            dest = destinations[symbol]
            # Publish the completion marker last, including on an interrupted overwrite.
            (dest / "manifest.json").unlink(missing_ok=True)
            for kind in REQUIRED:
                (stage / f"{kind}.parquet.part").replace(dest / f"{kind}.parquet")
            (stage / "manifest.json").replace(dest / "manifest.json")
    return manifests


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--symbols")
    parser.add_argument("--top-sz-etf", type=int)
    parser.add_argument("--dates")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="Report failed symbol-days and continue splitting the remaining data")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--compression", default="snappy")
    args = parser.parse_args(argv)
    def items(value):
        return [s.strip() for s in value.split(",") if s.strip()] if value else []
    days = discover_days(args.input, items(args.dates) or None)
    if not days:
        parser.error("no trading days found")
    symbols = items(args.symbols)
    if args.top_sz_etf is not None:
        ymd, directory = days[0]
        symbols.extend(row["wind_code"] for row in discover_top_sz_etfs(directory, ymd, args.top_sz_etf))
    if not symbols:
        parser.error("select symbols with --symbols or --top-sz-etf")
    symbols = list(dict.fromkeys(symbols))
    options = dict(skip_existing=not args.overwrite, verify=not args.no_verify, compression=args.compression)
    failures = 0
    for ymd, directory in days:
        failed = 0
        try:
            manifests = split_day(directory, ymd, symbols, args.output, **options)
        except ValueError as error:
            if not args.continue_on_error:
                raise
            manifests = []
            if len(symbols) == 1:
                print(f"FAILED {ymd} {symbols[0]}: {error}")
                failed = 1
            else:
                for symbol in symbols:
                    try:
                        manifests.extend(split_day(directory, ymd, [symbol], args.output, **options))
                    except ValueError as symbol_error:
                        print(f"FAILED {ymd} {symbol}: {symbol_error}")
                        failed += 1
        failures += failed
        print(f"{ymd}: wrote {len(manifests)}, skipped {len(symbols) - len(manifests) - failed}")
    if args.continue_on_error:
        print(f"Total failures: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

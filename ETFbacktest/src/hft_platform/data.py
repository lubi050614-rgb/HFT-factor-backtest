from dataclasses import dataclass
from bisect import bisect_right
from itertools import accumulate, repeat
from hashlib import sha256
from pathlib import Path

import pickle
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


CACHE_VERSION = 1
ORDER = ("exchange_order_id", "order_code", "order_type", "price", "volume")
TRADE = ("trade_id", "bid_order_id", "ask_order_id", "trade_code", "bs_flag", "price", "volume")
DEPTH = tuple(f"{side}_{field}_{i}" for side in ("bid", "ask")
              for field in ("price", "volume") for i in range(1, 11))
QUOTE_OPTIONAL = ("acc_volume", "trade_count", "halted", "limit_up", "limit_down")


def _hash_table(digest, kind, table):
    def field(data):
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)

    def bitmap(buffer, length):
        bits = length % 8
        data = memoryview(buffer).cast("B")
        if bits:
            field(data[:-1])
            digest.update(bytes([data[-1] & ((1 << bits) - 1)]))
        else:
            field(data)

    field(kind.encode())
    for name in sorted(table.column_names):
        column = table[name]
        field(name.encode())
        field(str(column.type).encode())
        digest.update(len(column).to_bytes(8, "little"))
        # Normalize row groups, offsets and dictionary encodings before hashing.
        if pa.types.is_dictionary(column.type):
            column = pc.cast(column, column.type.value_type)
        array = column.combine_chunks()
        if pa.types.is_null(array.type):
            digest.update(b"\x00")
            continue
        if array.null_count:
            digest.update(b"\x01")
            bitmap(array.is_valid().buffers()[1], len(array))
            # Physical payloads at null positions are unspecified by Arrow.
            typ = array.type
            zero = "" if pa.types.is_string(typ) or pa.types.is_large_string(typ) else (
                False if pa.types.is_boolean(typ) else 0)
            array = pc.fill_null(array, pa.scalar(zero, type=typ))
        else:
            digest.update(b"\x00")
        for buf in array.buffers()[1:]:
            if buf is None:
                digest.update(b"\x00")
            elif pa.types.is_boolean(array.type):
                bitmap(buf, len(array))
            else:
                field(memoryview(buf))


def _store_day(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(tmp.name)
    try:
        with tmp:
            pickle.dump(result, tmp, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class Market:
    exch: int
    local: int
    kind: str
    value: tuple
    invalid: bool = False
    source_id: int | None = None


def load_day(cfg, base, date, *, fifo=False):
    price_special_orders = bool(cfg.get("price_special_orders", False))
    same_ms_order = cfg.get("same_ms_order", "natural")
    if same_ms_order not in ("natural", "order_first", "trade_first"):
        raise ValueError(f"Unsupported same_ms_order: {same_ms_order}")
    order_type_counts = {}
    special_orders = 0
    ymd = date.replace("-", "")
    root = base / cfg["raw_path_template"].format(year=ymd[:4], ym=ymd[:6], ymd=ymd)
    events, stats = [], {}
    digest = sha256()
    prev_seq = {}
    history, quotes = [], []
    order_balances = {}
    refs = {}
    volume = prints = 0
    tape = []
    snapshots = []
    excluded = 0
    cumulative = None
    tables = {}
    for kind, required in (("order", ORDER), ("trade", TRADE), ("quote", DEPTH)):
        path = root / f"{ymd}-{kind}"
        if not path.exists():
            path = root / f"{kind}.parquet"
        schema = pq.read_schema(path)
        # Snapshot-only adapters can provide order balances without FIFO metadata.
        if not fifo and kind == "order":
            required = tuple(n for n in ORDER if n in ("exchange_order_id", "volume") or n in schema.names)
        elif not fifo and kind == "trade":
            required = tuple(n for n in TRADE if n not in ("trade_id", "bid_order_id", "ask_order_id")
                             or n in schema.names)
        optional = ("local_ts", "seq", "channel") + (QUOTE_OPTIONAL if kind == "quote" else ())
        selected = ["ts", *required, *(name for name in optional if name in schema.names)]
        table = pq.read_table(path, columns=selected, filters=[("wind_code", "=", cfg["instrument"])])
        if not table.num_rows:
            raise ValueError(f"No {kind} rows for {cfg['instrument']} in {path}")
        stats[kind] = table.num_rows
        _hash_table(digest, kind, table)
        tables[kind] = table

    cache_path = None
    if cfg.get("cache_dir"):
        identity = (CACHE_VERSION, cfg["instrument"], ymd, cfg["exchange"], cfg.get("feed_latency_ns"),
                    same_ms_order, fifo, price_special_orders, digest.hexdigest())
        key = sha256(repr(identity).encode()).hexdigest()
        cache_path = base / cfg["cache_dir"] / f"day_{key}.pkl"
        if cache_path.exists():
            with cache_path.open("rb") as stream:
                return pickle.load(stream)

    close = 15*3600 if cfg["exchange"] == "CFFEX" else 14*3600+57*60
    for kind, table in tables.items():
        previous = previous_local = -1
        # Arrow stores timestamps as integers in the declared unit, independent of timezone.
        def timestamps(name):
            col = table[name]
            scale = {"s": 10**9, "ms": 10**6, "us": 1000, "ns": 1}[col.type.unit]
            return [v * scale for v in col.cast("int64").to_pylist()]
        exchange = timestamps("ts")
        local = timestamps("local_ts") if "local_ts" in table.column_names else [
            t + cfg["feed_latency_ns"] for t in exchange]
        stats[kind + "_clock"] = "recorded" if "local_ts" in table.column_names else "simulated"
        def values(name, default=None):
            return table[name].to_pylist() if name in table.column_names else repeat(default)

        has_order_type = "order_type" in table.column_names
        has_sequence = "seq" in table.column_names
        names = ORDER if kind == "order" else TRADE if kind == "trade" else DEPTH + QUOTE_OPTIONAL
        columns = (values(n, 0 if n in ("halted", "limit_up", "limit_down") else None) for n in names)
        for ex, loc, seq, channel, row in zip(exchange, local, values("seq"), values("channel", 0),
                                               zip(*columns)):
            seconds = (ex//10**9 + 8*3600) % 86400
            continuous = (34200 <= seconds < 41400 or 46800 <= seconds < close)
            if loc < ex:
                raise ValueError("local timestamp precedes exchange timestamp")
            invalid = ex < previous or loc < previous_local
            previous = ex
            previous_local = loc
            if has_sequence:
                key = kind, channel
                invalid |= key in prev_seq and seq != prev_seq[key] + 1
                prev_seq[key] = seq
            if invalid:
                events.append(Market(ex, loc, "invalid", (), True))
            if kind == "order":
                oid, _, order_type, price, qty = row
                label = str(order_type)
                order_type_counts[label] = order_type_counts.get(label, 0) + 1
                special_orders += (has_order_type and order_type != "0") or price == 0
                if fifo:
                    record = dict(zip(ORDER, row))
                    record["local_ts"] = loc
                    history.append((ex, oid, kind, record))
                if oid in order_balances:
                    raise ValueError("duplicate market order id")
                order_balances[oid] = qty
            elif kind == "trade":
                tid, bid, ask, code, flag, price, qty = row
                if fifo:
                    record = dict(zip(TRADE, row))
                    record["local_ts"] = loc
                    history.append((ex, tid, kind, record))
                for oid in (bid, ask):
                    if oid:
                        refs[oid] = refs.get(oid, 0) + qty
                if code == "C":
                    continue
                if code != "0" or qty <= 0 or flag not in ("B", "S"):
                    raise ValueError("unsupported trade record")
                volume += qty
                prints += 1
                tape.append((ex,qty))
                if not continuous:
                    excluded += 1
                    continue
                events.append(Market(ex, loc, "trade", (flag, price/10000, qty), invalid,tid))
            else:
                bids = tuple((p/10000, q) for p, q in zip(row[:10], row[10:20]) if p > 0 and q > 0)
                asks = tuple((p/10000, q) for p, q in zip(row[20:30], row[30:40]) if p > 0 and q > 0)
                acc_volume, trade_count, halted, limit_up, limit_down = row[40:]
                invalid |= not bids or not asks or bids[0][0] >= asks[0][0]
                invalid |= bool(halted)
                if bids and asks:
                    invalid |= limit_up > 0 and bids[0][0]*10000 >= limit_up
                    invalid |= limit_down > 0 and asks[0][0]*10000 <= limit_down
                events.append(Market(ex, loc, "quote", (bids, asks), invalid or not continuous))
                cumulative = acc_volume, trade_count
                if fifo:
                    quotes.append((ex,tuple([(round(p*10000),q) for p,q in side] for side in (bids,asks)),cumulative[0],continuous and not invalid))
                if cumulative[0] is not None:
                    snapshots.append((ex,cumulative[0]))
    if any(q > order_balances.get(i, -1) for i, q in refs.items()):
        raise ValueError("market order reconciliation failed")
    if cumulative and any(a is not None and a != b for a,b in zip(cumulative,(volume, prints))):
        raise ValueError("end-of-day volume/count reconciliation failed")
    stats.update(volume=volume, prints=prints, data_hash=digest.hexdigest())
    stats.update(price_special_orders=price_special_orders, same_ms_order=same_ms_order, order_type_counts=order_type_counts,
                 special_orders=special_orders)
    tape.sort()
    times = [t for t,_ in tape]
    volumes = [0,*accumulate(q for _,q in tape)]
    stats.update(intraday_checked=len(snapshots),excluded_auction_prints=excluded,
                 intraday_matched=sum(volumes[bisect_right(times,t)]==q for t,q in snapshots))
    if fifo:
        from .fifo_audit import audit
        if same_ms_order == "natural":
            history.sort(key=lambda h: h[:3])
        else:
            first = "order" if same_ms_order == "order_first" else "trade"
            history.sort(key=lambda h: (h[0], h[2] != first, h[1]))
        checks,diffs,special,summary = audit(history, sorted(quotes, key=lambda q:q[0]),
                                            price_special_orders=price_special_orders)
        stats["fifo_audit"] = summary
        stats["_fifo"] = (history,checks,diffs,special)
    if same_ms_order == "trade_first":
        events.sort(key=lambda e: (e.exch, e.kind != "trade"))
    else:
        events.sort(key=lambda e: (e.exch, e.kind == "trade"))
    result = events, stats
    if cache_path is not None:
        _store_day(cache_path, result)
    return result

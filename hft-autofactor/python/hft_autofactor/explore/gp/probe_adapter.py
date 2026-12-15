"""Train-locked FIFO outcomes on a deterministic, factor-independent probe grid."""
from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from ...eval.ic import spearman
from .ast_node import FactorRole
from .fitness import _sample

if TYPE_CHECKING:
    from .dag_retriever import RoleEvalResult


def _dates(days):
    if isinstance(days, str):
        raise ValueError("expected a sequence of dates")
    result = frozenset(map(str, days))
    if any(not re.fullmatch(r"[0-9]{8}", day) for day in result):
        raise ValueError("expected YYYYMMDD dates")
    return result


def _net(entry, exit_px, side, fee):
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = exit_px / entry
        return (ratio - 1.) * side * 1e4 - fee * (1. + ratio)


def _tails(x, valid, symbols):
    low = np.zeros(len(x), dtype=bool)
    high = low.copy()
    for rows in symbols:
        idx = rows[valid[rows]]
        if len(idx):
            a, b = np.quantile(x[idx], [.05, .95])
            low[idx], high[idx] = x[idx] <= a, x[idx] >= b
    return low, high


def _action(role, x, score, metrics, mask):
    from .dag_retriever import RoleEvalResult, _behavior
    return RoleEvalResult(role, float(score), metrics, "action_jaccard",
                          _behavior(x), _sample(mask, 8192))


class ExternalProbeAdapter:
    """Read only explicitly authorized partitions. Select one execution configuration.

    A selector can be omitted when the corresponding column has a single value.
    Cache the last exact join, never the factor, its finite mask or its scores.
    Matched half-hour baselines use 1 bp spread buckets for microbench and
    spread ticks with 0.2-wide imbalance buckets for taskbench.
    """

    def __init__(self, probe_dir: Path | str, role: str, *, allowed_train_dates: Sequence[str],
                 source: str = "microbench", forbidden_dates: Sequence[str] = (),
                 holdout_lock_paths: Sequence[Path | str] = (), min_probes: int = 20,
                 fee_bps: float = 0., delay_ms: int | None = None, size: int | None = None,
                 entry_ms: int | None = None, ttl_s: int | None = None, target_qty: int | None = None,
                 incomplete_penalty_bps: float = 1.):
        self.role = FactorRole(role).value
        if self.role == "predictive" or source not in ("microbench", "taskbench"):
            raise ValueError("expected a non-predictive role and microbench or taskbench source")
        self.allowed_train_dates = _dates(allowed_train_dates)
        forbidden = set(_dates(forbidden_dates))
        for path in holdout_lock_paths:
            with Path(path).open(encoding="utf-8-sig") as stream:
                for line in stream:
                    if line.strip():
                        lock = json.loads(line)
                        if not isinstance(lock, dict) or not isinstance(lock.get("holdout_dates"), list):
                            raise ValueError("invalid holdout_dates lock")
                        forbidden.update(_dates(lock["holdout_dates"]))
        self.forbidden_dates = frozenset(forbidden)
        if not self.allowed_train_dates or self.allowed_train_dates & self.forbidden_dates:
            raise ValueError("allowed_train_dates must be nonempty and disjoint from forbidden dates")
        if min_probes < 1 or not np.isfinite([fee_bps, incomplete_penalty_bps]).all() or incomplete_penalty_bps < 0:
            raise ValueError("invalid probe count or costs")
        self.probe_dir = Path(probe_dir)
        self.source = source
        self.min_probes = min_probes
        self.fee_bps = fee_bps
        self.incomplete_penalty_bps = incomplete_penalty_bps
        self.selectors = (dict(delay_ms=delay_ms, size=size) if source == "microbench" else
                          dict(entry_ms=entry_ms, ttl_s=ttl_s, target_qty=target_qty))
        self._keys = None

    def _read(self, date, code):
        if not re.fullmatch(r"[A-Za-z0-9_-]+", code):
            raise ValueError("invalid probe code")
        if self.source == "microbench":
            path = self.probe_dir / f"{date}_{code}.parquet"
        else:
            folder = self.probe_dir / date / code
            path = folder / "pairs.parquet"
        if not path.is_file():
            return None
        rows = pl.scan_parquet(path)
        for key, value in self.selectors.items():
            if value is not None:
                rows = rows.filter(pl.col(key) == value)
        if self.source == "taskbench":
            fields = ["task_id", *self.selectors, "maker_qty", "delta_bp", "policy_left",
                      "base_left", "marked", "move5", "move30", "passive_vs_wait_bp"]
            schema = rows.collect_schema()
            fields = [k for k in fields if k in schema]
            features = pl.scan_parquet(folder / "features.parquet").select(
                "task_id", "ts_ms", "l3_spread_ticks", "l3_imb")
            rows = rows.select(fields).join(features, on="task_id", validate="m:1")
        else:
            fields = ["ts_ms", "side", *self.selectors, "filled", "entry_qty", "entry_px",
                      "limit_px", "move5", "move30", "spread_bps"]
            rows = rows.select(k for k in rows.collect_schema()
                               if k in fields or k.startswith(("mk_exit", "tk_exit")))
        return rows.with_columns(pl.lit(date).alias("date"), pl.lit(code).alias("code"),
                                 pl.col("ts_ms").cast(pl.Int64)).collect()

    def _align(self, keys):
        panel = keys.with_row_index("_row").with_columns(
            pl.col("date").cast(pl.String), pl.col("ts_ms").cast(pl.Int64),
            pl.col("instrument").cast(pl.String).str.replace(r"(?i)\.(SH|SZ)$", "").alias("code"))
        parts = []
        for day, code in panel.select("date", "code").unique().sort("date", "code").iter_rows():
            rows = self._read(day, code)
            if rows is not None and rows.height:
                parts.append(rows)
        if not parts:
            raise ValueError("no aligned probes for training panel")
        probes = pl.concat(parts, how="vertical_relaxed")
        for key, value in self.selectors.items():
            if value is None and probes[key].n_unique() != 1:
                raise ValueError(f"specify {key} to select one probe configuration")
        on = ["date", "code", "ts_ms"]
        order = [*on, "side" if self.source == "microbench" else "task_id"]
        grid = probes.join(panel, on=on, validate="m:1").sort(order, maintain_order=True)
        if grid.height < self.min_probes:
            raise ValueError(f"fewer than min_probes={self.min_probes} aligned probes")
        symbols = grid.with_row_index("_index").group_by("code", maintain_order=True).agg("_index")
        self._symbols = [idx.to_numpy() for idx in symbols["_index"]]
        if self.role == "maker_filter":
            strata = ["date", "code", pl.col("ts_ms") // 1800000]
            if self.source == "microbench":
                strata.append("side")
                if "spread_bps" in grid:
                    strata.append(pl.col("spread_bps").floor())
            else:
                strata.extend(["l3_spread_ticks", (pl.col("l3_imb") * 5).floor()])
            grid = grid.with_columns(pl.struct(strata).rank("dense").alias("_stratum"))
        self._grid = grid
        self._keys = keys

    def evaluate(self, values: np.ndarray, panel: pl.DataFrame, label_col: str,
                 horizon_s: int) -> RoleEvalResult:
        from .dag_retriever import _fill_result

        dates = _dates(panel["date"].unique().to_list())
        if not dates or dates - self.allowed_train_dates or dates & self.forbidden_dates:
            raise ValueError("panel date outside allowed_train_dates or forbidden")
        values = np.asarray(values, dtype=float)
        if values.shape != (panel.height,):
            raise ValueError("factor must align with panel")
        cols = ["date", "instrument", "ts_ms"]
        if "spread_bps" in panel:
            cols.append("spread_bps")
        keys = panel.select(cols)
        if self._keys is None or not keys.equals(self._keys):
            self._align(keys)
        grid = self._grid
        rows = grid["_row"].to_numpy()
        x = values[rows]
        if "flags" in panel:
            flags = panel["flags"].cast(pl.Int64).fill_null(1).to_numpy()
            x = np.where((flags[rows] & 0b1011) == 0, x, np.nan)
        micro = self.source == "microbench"

        def col(name):
            return grid[name].cast(pl.Float64).to_numpy()

        def check(valid):
            if valid.sum() < self.min_probes:
                raise ValueError(f"fewer than min_probes={self.min_probes} aligned finite probes")

        valid = np.isfinite(x)
        if self.role == "taker":
            if micro:
                side = col("side")
                edge = _net(col("entry_px"), col(f"tk_exit{horizon_s}"), side, self.fee_bps)
                edge = edge * col("entry_qty") / col("size")
                valid &= np.isin(side, [-1, 1])
            else:
                edge, side = -col("delta_bp"), None
            valid &= np.isfinite(edge)
            check(valid)
            return self._taker(x, edge, side, valid, panel, label_col)

        qty = col("filled" if micro else "maker_qty")
        valid &= np.isfinite(qty)
        fill = qty > 0
        if self.role == "maker_fill_pred":
            check(valid)
            return _fill_result(x, np.where(valid, fill, np.nan))

        if self.role == "maker_filter":
            if micro:
                net = _net(col("limit_px"), col(f"mk_exit{horizon_s}"), col("side"), self.fee_bps)
                edge = np.where(fill, net * qty / col("size"), 0.)
                incomplete = (qty < col("size")).astype(float)
                delta = edge
            else:
                delta = col("delta_bp")
                edge = np.where(fill, col("passive_vs_wait_bp") if "passive_vs_wait_bp" in grid else delta, 0.)
                incomplete = (col("policy_left") > 0).astype(float) - (col("base_left") > 0)
            valid &= np.isfinite(edge) & np.isfinite(delta)
            check(valid)
            return self._filter(x, valid, edge, delta, fill, incomplete)

        if self.role == "maker_toxicity":
            loss = -col("move30" if horizon_s >= 300 else "move5")
            valid &= fill & np.isfinite(loss)
        else:
            adverse = np.maximum(0., -col("move30"))
            if micro:
                loss = np.where(fill, adverse, 0.)
                valid &= np.isfinite(loss)
                check(valid)
                loss = loss + np.maximum(0., loss - np.quantile(loss[valid], .9))
                incomplete = (col("entry_qty") < col("size")) | ~fill
            else:
                loss = np.where(~fill & ~np.isfinite(adverse), 0., adverse)
                incomplete = (col("policy_left") > 0) | (col("marked") > 0)
            loss = loss + self.incomplete_penalty_bps * incomplete
            valid &= np.isfinite(loss)
        check(valid)
        idx = np.flatnonzero(valid)
        risk = np.abs(x[idx])
        top = np.argsort(-risk, kind="stable")[:max(1, round(.1 * len(idx)))]
        alert = np.zeros(len(x), dtype=bool)
        alert[idx[top]] = True
        baseline = float(loss[valid].mean())
        gain = float(loss[alert].mean() - baseline) if np.ptp(risk) else 0.
        metrics = dict(avoidance_gain_bps=gain, random_loss_bps=baseline, alert_rate=len(top) / len(idx))
        return _action(self.role, x, gain, metrics, alert)

    def _taker(self, x, edge, side, valid, panel, label_col):
        grid = self._grid
        if side is None:
            corr = spearman(x[valid], edge[valid])
            oriented = -x if corr < 0 else x
            mask = np.zeros(len(x), dtype=bool)
            for rows in self._symbols:
                idx = rows[valid[rows]]
                if len(idx):
                    mask[idx] = oriented[idx] >= np.quantile(oriented[idx], .9)
            opportunities = valid.sum()
        else:
            rows = grid["_row"].to_numpy()
            buy, sell = (np.full(panel.height, np.nan) for _ in range(2))
            for dest, direction in ((buy, 1), (sell, -1)):
                take = valid & (side == direction)
                dest[rows[take]] = edge[take]
            paired = valid & (side == 1)
            corr = spearman(x[paired], (buy - sell)[rows[paired]])
            if not np.isfinite(corr) and label_col in panel:
                corr = spearman(x[valid], panel[label_col].to_numpy()[rows[valid]])
            oriented = -x if corr < 0 else x
            low, high = _tails(oriented, valid, self._symbols)
            mask = (((side == 1) & high) | ((side == -1) & low)) & ~(low & high)
            opportunities = np.count_nonzero(np.isfinite(buy) | np.isfinite(sell))
        days = grid["date"].to_numpy()[mask]
        selected = edge[mask]
        # The aligned grid is sorted by date, including after masking.
        starts = np.r_[0, np.flatnonzero(days[1:] != days[:-1]) + 1]
        means = np.add.reduceat(selected, starts) / np.diff(np.r_[starts, len(days)]) if len(days) else selected
        net = float(means.mean()) if len(means) else 0.
        std = float(means.std(ddof=1)) if len(means) > 1 else 0.
        t_stat = net * np.sqrt(len(means)) / std if std > 1e-12 else 0.
        positive = float((means > 0).mean()) if len(means) else 0.
        coverage = float(mask.sum() / opportunities)
        penalty = min(1., coverage / .1, .1 / max(coverage, 1e-8))
        metrics = dict(net_edge_bps=net, t_stat=t_stat, daily_positive_rate=positive,
                       coverage=coverage, coverage_penalty=penalty, sign=-1 if corr < 0 else 1)
        return _action(self.role, x, t_stat * penalty * positive, metrics, mask)

    def _filter(self, x, valid, edge, delta, fill, incomplete):
        low, high = _tails(x, valid, self._symbols)
        rules = {"only_low": low, "only_high": high, "avoid_low": valid & ~low,
                 "avoid_high": valid & ~high}
        group = self._grid["_stratum"].to_numpy().astype(np.int64)
        # Reweight each baseline stratum by its selected posting count. Divide
        # matched edge by matched fill probability to isolate conditional quality.
        count = np.bincount(group[valid])

        def matched(values):
            sums = np.bincount(group[valid], weights=values[valid])
            return sums / np.maximum(1, count)

        edge0, fill0 = matched(edge), matched(fill)
        task = self.source == "taskbench"

        def attribution(mask):
            p = float(fill[mask].mean())
            u = float(edge[mask].mean() / p) if p else 0.
            groups = group[mask]
            n = fill0[groups].sum()
            u0 = float(edge0[groups].sum() / n) if n else 0.
            gain = p * (u - u0)
            extra = float(incomplete[mask].mean())
            score = gain - self.incomplete_penalty_bps * max(0., extra)
            metrics = dict(quality_gain_bps=gain, fill_rate=p, filled_edge_bps=u,
                           matched_filled_edge_bps=u0, admission_rate=float(mask.sum() / valid.sum()),
                           incomplete_rate=float((self._grid["policy_left"].to_numpy()[mask] > 0).mean())
                           if task else extra, extra_incomplete_rate=extra, delta_bp=float(delta[mask].mean()))
            return score, metrics

        selected = np.zeros(len(x), dtype=bool)
        for rows in self._symbols:
            idx = rows[valid[rows]]
            if not len(idx):
                continue
            options = [idx[mask[idx]] for mask in rules.values() if mask[idx].any()]
            best = max(options, key=lambda i: delta[i].mean() if task else attribution(i)[0])
            selected[best] = True
        score, metrics = attribution(selected)
        return _action(self.role, x, score, metrics, selected)

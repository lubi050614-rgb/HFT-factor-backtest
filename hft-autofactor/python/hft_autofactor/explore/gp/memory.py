"""Persistent research history shared by successive campaign rounds."""
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Sequence

import numpy as np
import polars as pl

from ...eval.ic import spearman
from ..layout import sanitize_for_json
from .fitness import _sample, _unit_vector

if TYPE_CHECKING:
    from .dag_retriever import FactorDAG


MAP_REWARD_DIMS: tuple[str, ...] = ("r_pred", "r_stab", "r_pfs", "r_div", "r_health")
MICROSTRUCTURE_DOMAINS: tuple[str, ...] = (
    "book_imbalance", "trade_flow", "cancel_sweep", "iopv_cross", "vol_liq", "price_range")


def classify_column_domain(col: str) -> str:
    if "cancel" in col or "sweep" in col or col.startswith("order_arrival"):
        return "cancel_sweep"
    if "iopv" in col or col.startswith(("mkt_ret", "rel_ret", "basket_ret")):
        return "iopv_cross"
    if col.endswith("_px"):
        return "price_range"
    if col in {"wdi", "oir", "microprice_dev", "book_slope", "book_avg_px_imb", "bid1_qty",
               "ask1_qty", "depth_bid5", "depth_ask5", "total_bid_vol", "total_ask_vol",
               "bid_orders5", "ask_orders5"}:
        return "book_imbalance"
    if col == "cum_trade_vol" or col.startswith((
            "ofi_", "trade_imbalance_", "mkt_ofi_", "large_trade_", "avg_trade_size_", "buy_vol_",
            "sell_vol_", "vwap_dev_", "order_vol_imbalance_", "large_order_")):
        return "trade_flow"
    return "vol_liq"


def compute_pool_spectral_health(vectors: Sequence[np.ndarray], *, max_rows: int = 50000) -> dict:
    if max_rows < 1:
        raise ValueError("max_rows must be positive")
    n = len(vectors[0]) if len(vectors) else 0
    rows = np.linspace(0, n - 1, max_rows, dtype=int) if n > max_rows else slice(None)
    columns = []
    for values in vectors:
        values = np.asarray(values, dtype=float)
        if values.shape != (n,):
            raise ValueError("pool vectors must be aligned one-dimensional arrays")
        unit = _unit_vector(values[rows])
        if unit is not None:
            columns.append(unit)
    k = len(columns)
    if k < 2:
        return dict(n_factors=k, spectral_entropy=None, cond_number=None)
    x = np.column_stack(columns)
    gram = x.T @ x
    np.fill_diagonal(gram, 1.0)
    eig = np.maximum(np.linalg.eigvalsh((gram + gram.T) / 2), 0.0)
    p = eig / eig.sum()
    positive = p[p > 1e-12]
    entropy = float(np.clip(-np.sum(positive * np.log(positive)) / np.log(k), 0, 1))
    condition = float(eig[-1] / max(eig[0], 1e-12))
    return dict(n_factors=k, spectral_entropy=round(entropy, 4),
                cond_number=round(min(condition, 1e12), 2))


def compute_slice_ic_blindspots(panel: pl.DataFrame, vectors: Sequence[np.ndarray], label_col: str) -> dict | None:
    """Summarize session ICs of a sign-aligned pool on the sorted inner-training panel."""
    if panel.is_empty() or not vectors:
        return None
    y = panel[label_col].cast(pl.Float64).to_numpy()
    lengths = panel.group_by("date", "instrument", maintain_order=True).len()["len"]
    ends = np.cumsum(lengths.to_numpy(), dtype=np.int64)
    groups = [slice(int(b - n), int(b)) for b, n in zip(ends, lengths)]
    sign_groups = [groups[i] for i in _sample(np.arange(len(groups)), 60)]
    comp = np.zeros(len(y))
    count = 0
    for vector in vectors:
        v = np.asarray(vector, dtype=float)
        if v.shape != y.shape:
            raise ValueError("pool vectors must align with the panel")
        finite = np.isfinite(v)
        ics = [spearman(v[s], y[s]) for s in sign_groups]
        valid_ics = [c for c in ics if np.isfinite(c)]
        corr = float(np.mean(valid_ics)) if valid_ics else np.nan
        if not np.isfinite(corr) or corr == 0:
            continue
        values = v[finite]
        std = values.std()
        if std > 1e-12:
            comp[finite] += np.sign(corr) * np.clip((values - values.mean()) / std, -5, 5)
            count += 1
    if not count:
        return None

    data = panel.select("date", "instrument", pl.Series("y", y), pl.Series("comp", comp / count))
    vols = (data.filter(pl.col("y").is_finite()).group_by("date")
            .agg(pl.col("y").std(ddof=0).alias("vol")))
    median = vols["vol"].median()
    regimes = {day: "low_vol" if vol <= median else "high_vol"
               for day, vol in vols.iter_rows()} if len(vols) >= 2 else {}
    prefixes = {str(inst)[:1] for inst in data["instrument"].unique()}
    exchanges = {"5": "sse", "1": "szse"} if {"5", "1"} <= prefixes else {}
    exchange, volatility, intraday = {}, {}, {}
    for (day, inst), session in data.partition_by(["date", "instrument"], as_dict=True).items():
        x, target = session["comp"].to_numpy(), session["y"].to_numpy()
        ic = spearman(x, target)
        if np.isfinite(ic):
            for bucket, key in ((exchange, exchanges.get(str(inst)[:1])), (volatility, regimes.get(day))):
                if key:
                    bucket.setdefault(key, []).append(ic)
        if len(session) >= 9:
            thirds = zip(("open", "mid", "close"), np.array_split(x, 3), np.array_split(target, 3))
            for key, xs, ys in thirds:
                ic = spearman(xs, ys)
                if np.isfinite(ic):
                    intraday.setdefault(key, []).append(ic)

    def means(bucket):
        return {key: round(float(np.mean(values)), 4) for key, values in bucket.items()}

    slices = dict(exchange_ic=means(exchange), volatility_regime_ic=means(volatility),
                  intraday_session_ic=means(intraday))
    scores = {key: value for group in slices.values() for key, value in group.items()}
    return dict(**slices, weakest_slice=min(scores, key=scores.get) if scores else None)


def _failure(row):
    if row.get("rejected"):
        return str(row["rejected"]).replace(" ", "_")
    for flag, reason in (("quality_pass", "quality_fail"), ("sign_consistent", "sign_flip"),
                         ("retention_pass", "low_retention"), ("plateau_pass", "plateau_fail"),
                         ("library_pass", "library_corr")):
        if row.get(flag) is False:
            return reason
    if "fitness" in row and row["fitness"] is None:
        return "quality_fail"
    return None


def _write_json_atomic(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(sanitize_for_json(data), allow_nan=False, indent=2)
    tmp = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False)
    try:
        with tmp:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


@dataclass
class ResearchMemory:
    version: int = 2
    total_effective_trials: float = 0.0
    total_raw_evals: int = 0
    rounds: list[dict] = field(default_factory=list)
    admitted_factors: list[dict] = field(default_factory=list)
    rejected_patterns: list[dict] = field(default_factory=list)
    column_stats: dict[str, dict] = field(default_factory=dict)
    dag: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path):
        if not path.exists():
            return cls()
        memory = cls(**json.loads(path.read_text(encoding="utf-8")))
        if memory.version == 1:
            memory.set_dag(memory.get_dag())
        return memory

    def get_dag(self) -> "FactorDAG":
        from .dag_retriever import FactorDAG

        if not self.dag:
            return FactorDAG.from_admitted_factors(self.admitted_factors)
        return FactorDAG.from_dict(self.dag)

    def set_dag(self, dag: "FactorDAG") -> None:
        self.version = 2
        self.dag = dag.to_dict()

    def save(self, path: Path) -> None:
        _write_json_atomic(path, asdict(self))

    def record_round(self, *, round_id, backend, theme, allowed_columns, search_report,
                     admitted_items, vetoed_items, lessons=""):
        effective = search_report.get("gp_effective_trials", search_report.get("pysr_effective_trials", 0))
        raw = search_report.get("gp_raw_evals", search_report.get("pysr_raw_evals", 0))
        self.total_effective_trials += effective
        self.total_raw_evals += raw

        def count(columns, key):
            for col in set(columns):
                stats = self.column_stats.setdefault(col, dict(explored=0, admitted=0, rejected=0))
                stats[key] += 1

        def reject(item, reason):
            expr = item["expression"]
            cols = item.get("columns", sorted(set(re.findall(r"\b\w+\b", expr)) & set(allowed_columns)))
            self.rejected_patterns.append(dict(round_id=round_id, backend=backend, expression=expr,
                                               columns=cols, reason=reason))
            count(cols, "rejected")

        count(allowed_columns, "explored")
        for item in admitted_items:
            self.admitted_factors.append(dict(item, round_id=round_id, backend=backend))
            count(item["columns"], "admitted")
        for item in vetoed_items:
            reason = item.get("reason") or item.get("veto_reason") or "unspecified"
            reject(item, reason if reason.startswith("audit_fail:") else f"llm_veto: {reason}")
        failures = 0
        for row in search_report.get("validation_candidates", []):
            reason = _failure(row)
            if reason:
                reject(row, reason)
                failures += 1
                if failures == 8:
                    break
        self.rounds.append(dict(round_id=round_id, theme=theme, backend=backend, lessons=lessons,
                                effective_trials=effective, raw_evals=raw, allowed_columns=allowed_columns,
                                admitted=len(admitted_items), vetoed=len(vetoed_items)))

        weights = search_report.get("final_lambda_star")
        if isinstance(weights, (Sequence, np.ndarray)) and not isinstance(weights, (str, bytes)):
            try:
                lam = np.asarray(weights, dtype=float)
            except (TypeError, ValueError, OverflowError):
                return
            if lam.shape == (5,) and np.isfinite(lam).all():
                self.rounds[-1].update(lambda_star=lam.tolist(),
                                       bottleneck_dim=MAP_REWARD_DIMS[int(np.argmax(lam))])

    def summarize_for_prompt(self, available_columns: Sequence[str], *, max_admitted=10, max_rejected=15,
                             pool_spectral_health: dict | None = None, slice_ic_blindspots: dict | None = None):
        def recent(items, limit, keys):
            return [{k: row.get(k) for k in keys} for row in items[-limit:]] if limit > 0 else []

        domains = dict.fromkeys(MICROSTRUCTURE_DOMAINS, 0)
        windows = dict(short=0, medium=0, long=0)
        for item in self.admitted_factors:
            for domain in {classify_column_domain(col) for col in item["columns"]}:
                domains[domain] += 1
            for window in map(int, re.findall(r",\s*(\d+)\s*[,)]", item["expression"])):
                bucket = "short" if window <= 20 else "medium" if window <= 100 else "long"
                windows[bucket] += 1
        diagnostics = dict(domain_coverage=domains, window_coverage=windows,
                           pool_spectral_health=pool_spectral_health, slice_ic_blindspots=slice_ic_blindspots,
                           last_round_bottleneck=self.rounds[-1].get("bottleneck_dim") if self.rounds else None)
        return dict(pool_diagnostics=diagnostics, n_rounds=len(self.rounds), total_effective_trials=self.total_effective_trials,
                    total_raw_evals=self.total_raw_evals,
                    underexplored_columns=sorted(available_columns, key=lambda c:
                                                 self.column_stats.get(c, {}).get("explored", 0)),
                    recent_admitted=recent(self.admitted_factors, max_admitted,
                        ("name", "backend", "expression", "columns", "val_ic", "screen_passed")),
                    recent_rejected=recent(self.rejected_patterns, max_rejected,
                        ("expression", "columns", "backend", "reason")),
                    recent_lessons=[r["lessons"] for r in self.rounds if r.get("lessons")][-5:])

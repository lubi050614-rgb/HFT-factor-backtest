"""Chronological partitions, per-group evaluation and validation diagnostics."""
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import polars as pl

from ...eval.ic import label_column, spearman
from ..complexity import series_quality_metrics
from .ast_node import canonical_key, substitute, walk, window_neighbors
from .operators import OPERATORS


@dataclass(frozen=True)
class GPSplit:
    inner_train: tuple
    embargo_train_val: tuple
    inner_val: tuple
    embargo_val_test: tuple
    dev_test: tuple
    holdout: tuple


def split_gp_dates(dates, *, holdout_days=0, embargo_days=1, inner_train_frac=0.6,
                   inner_val_frac=0.2):
    ordered = tuple(sorted(set(dates)))
    if min(holdout_days, embargo_days) < 0 or not (
            0 < inner_train_frac < 1 and 0 < inner_val_frac < 1 - inner_train_frac):
        raise ValueError("invalid GP split settings")
    dev = ordered[:-holdout_days] if holdout_days else ordered
    usable = len(dev) - 2 * embargo_days
    if usable < 3:
        raise ValueError("insufficient days for train, validation, test and embargoes")
    a = min(usable - 2, max(1, int(usable * inner_train_frac)))
    b = a + embargo_days
    c = b + min(usable - a - 1, max(1, int(usable * inner_val_frac)))
    d = c + embargo_days
    return GPSplit(dev[:a], dev[a:b], dev[b:c], dev[c:d], dev[d:], ordered[len(dev):])


class PanelCache:
    """Keep snapshot spacing intact. Apply flag exclusions after time-series evaluation."""

    def __init__(self, panel, allowed_columns, library_factors, horizon_s, *,
                 extra_library_arrays: Mapping[str, np.ndarray] | None = None):
        self.horizon_s = horizon_s
        self.label = label_column(horizon_s)
        self.library_factors = tuple(library_factors)
        self.allowed_columns = frozenset(allowed_columns)
        panel = panel.sort("date", "instrument", "ts_ms")
        if panel.is_empty():
            raise ValueError("empty GP partition")
        self.dates = tuple(panel["date"].unique(maintain_order=True).to_list())
        lengths = panel.group_by("date", "instrument", maintain_order=True).len()["len"]
        ends = np.cumsum(lengths.to_numpy(), dtype=np.int64)
        self.groups = [slice(int(b - n), int(b)) for b, n in zip(ends, lengths)]
        self.data = {}
        for col in {*allowed_columns, *library_factors, self.label}:
            values = np.ascontiguousarray(panel[col].cast(pl.Float64).to_numpy())
            if np.isinf(values).any():
                values = np.where(np.isfinite(values), values, np.nan)
            self.data[col] = values
        # Exclude book_unsynced (bit0), seq_gap (bit1), and one_sided_book (bit3);
        # keep iopv_invalid (bit2 = 4) rows since non-IOPV factors remain valid.
        self.good = ((panel["flags"].cast(pl.Int64).fill_null(1).to_numpy() & 0b1011) == 0
                     if "flags" in panel else np.ones(panel.height, dtype=bool))
        good_rows = np.flatnonzero(self.good)
        self.n_instruments = panel["instrument"].n_unique()
        self.corr_rows = _sample(good_rows, 50000)
        self.pfs_rows = _sample(good_rows, 4096)
        self.lag_groups = [self.groups[i] for i in _sample(np.arange(len(self.groups)), 120)]
        self.extra_library_arrays: dict[str, np.ndarray] = {}
        for name, values in (extra_library_arrays or {}).items():
            arr = np.ascontiguousarray(values, dtype=np.float64)
            if arr.shape != (panel.height,):
                raise ValueError(f"library factor {name} must have shape ({panel.height},)")
            self.extra_library_arrays[name] = np.where(np.isfinite(arr), arr, np.nan)
        columns = [_unit_vector(arr[self.corr_rows]) for arr in self._library_vectors()]
        columns = [col for col in columns if col is not None]
        self.library_basis = np.zeros((len(self.corr_rows), 0))
        if columns:
            u, s, _ = np.linalg.svd(np.column_stack(columns), full_matrices=False)
            self.library_basis = u[:, s > 1e-6 * s[0]]
        self.cs_idx = None
        if self.n_instruments >= 5:
            rows = panel.select("date", "ts_ms", "instrument").with_row_index("idx").with_columns(
                (pl.col("instrument").rank("dense") - 1).alias("col")
            ).filter(pl.Series(self.good)).unique(["date", "ts_ms", "instrument"], keep="first")
            times = (rows.group_by("date", "ts_ms").len().filter(pl.col("len") >= 5)
                     .sort("date", "ts_ms"))
            times = times[_sample(np.arange(times.height), 512)].with_row_index("row")
            selected = rows.join(times, on=["date", "ts_ms"])
            self.cs_idx = np.full((times.height, self.n_instruments), -1, dtype=np.int64)
            self.cs_idx[selected["row"].to_numpy(), selected["col"].to_numpy()] = selected["idx"].to_numpy()
        self.memo = OrderedDict()
        # Bound retained expression arrays on large panels (at least one entry).
        self.capacity = max(1, min(512, (128 << 20) // (8 * panel.height)))

    def _library_vectors(self):
        for name in self.library_factors:
            yield self.data[name]
        yield from self.extra_library_arrays.values()

    def evaluate(self, node):
        if node.col:
            if node.col not in self.allowed_columns:
                raise ValueError(f"unavailable GP terminal {node.col}")
            return self.data[node.col]
        if node.window is not None:
            return node.window
        key = canonical_key(node)
        if key in self.memo:
            self.memo.move_to_end(key)
            return self.memo[key]
        args = [self.evaluate(c) for c in node.children]
        fn = OPERATORS[node.op].eval_np
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            value = np.concatenate([fn(*(a[s] if isinstance(a, np.ndarray) else a for a in args))
                                    for s in self.groups])
        value[~np.isfinite(value)] = np.nan
        self.memo[key] = value
        if len(self.memo) > self.capacity:
            self.memo.popitem(last=False)
        return value

    def ic_metrics(self, node):
        value = self.evaluate(node)
        label = self.data[self.label]
        ics = [spearman(value[s][self.good[s]], label[s][self.good[s]]) for s in self.groups]
        valid = np.asarray(ics)[np.isfinite(ics)]
        mean = float(valid.mean()) if valid.size else np.nan
        std = valid.std(ddof=1) if valid.size > 1 else 0
        return dict(mean_ic=mean, icir=float(mean / std) if std > 0 else np.nan,
                    day_sign_winrate=float(np.mean(np.sign(valid) == np.sign(mean))) if valid.size else 0.0,
                    n_obs=int(valid.size))

    def library_r2(self, values):
        v = _unit_vector(values[self.corr_rows])
        if v is None or not self.library_basis.shape[1]:
            return 0.0
        proj = self.library_basis.T @ v
        return float(np.clip(proj @ proj, 0.0, 1.0))

    def lag1_retention(self, values, base_ic):
        if not np.isfinite(base_ic) or base_ic == 0:
            return 0.0
        ics = []
        for s in self.lag_groups:
            m = self.good[s][:-1] & self.good[s][1:]
            ic = spearman(values[s][:-1][m], self.data[self.label][s][1:][m])
            if np.isfinite(ic):
                ics.append(ic)
        return float(np.clip(np.mean(ics) / base_ic, 0, 1)) if ics else 0.0

    def rre_stability(self, values):
        if self.cs_idx is None or len(self.cs_idx) < 2:
            return 0.0
        mat = np.where(self.cs_idx >= 0, values[self.cs_idx], np.nan)
        finite = np.isfinite(mat)
        ranks = mat.argsort(axis=1, kind="stable").argsort(axis=1) + 1
        ranks = np.where(finite, ranks, 0)
        probs = ranks / np.maximum(ranks.sum(axis=1, keepdims=True), 1)
        prev, curr = probs[:-1], probs[1:]
        common = finite[:-1] & finite[1:]
        kl = np.where(common, curr * np.log((curr + 1e-8) / (prev + 1e-8)), 0).sum(axis=1)
        return float(np.mean(1 / (1 + np.maximum(kl, 0))))

    def noise_pfs(self, values, seed):
        x = values[self.pfs_rows]
        x = x[np.isfinite(x)]
        if len(x) < 10 or x.std() <= 1e-12:
            return 0.0
        z = (x - x.mean()) / x.std()
        rng = np.random.default_rng(seed)
        gaussian = rng.normal(0, 0.20, len(z))
        student = rng.standard_t(3, len(z)) * (0.20 / np.sqrt(3.0))
        pfs = 0.5 * (spearman(z, z + gaussian) + spearman(z, z + student))
        return float(np.clip(pfs, 0, 1)) if np.isfinite(pfs) else 0.0

    def quality(self, node):
        return series_quality_metrics(pl.DataFrame({"x": self.evaluate(node)[self.good]}), "x")


def _unit_vector(x):
    finite = np.isfinite(x)
    if not finite.any():
        return None
    v = np.zeros_like(x, dtype=float)
    v[finite] = x[finite] - x[finite].mean()
    norm = np.linalg.norm(v)
    return v / norm if norm > 1e-12 else None


def _sample(x, limit):
    if len(x) <= limit:
        return x
    return x[np.linspace(0, len(x) - 1, limit, dtype=int)]


def _max_lib_corr(values, cache):
    x = values[cache.good]
    corrs = []
    for arr in cache._library_vectors():
        lib = arr[cache.good]
        idx = _sample(np.flatnonzero(np.isfinite(lib) & np.isfinite(x)), 50000)
        corr = spearman(x[idx], lib[idx])
        if np.isfinite(corr):
            corrs.append(abs(corr))
    return max(corrs, default=0.0)


def _diagnostics(node, cache, *, include_lib_corr=True):
    values = cache.evaluate(node)
    metrics = cache.ic_metrics(node)
    metrics.update(cache.quality(node))
    acs = []
    for s in cache.groups:
        a, b = values[s][1:], values[s][:-1]
        mask = cache.good[s][1:] & cache.good[s][:-1] & np.isfinite(a) & np.isfinite(b)
        a, b = a[mask], b[mask]
        if len(a) >= 2 and a.std() > 0 and b.std() > 0:
            acs.append(float(np.corrcoef(a, b)[0, 1]))
    ac1 = float(np.mean(acs)) if acs else 0.0
    corr = _max_lib_corr(values, cache) if include_lib_corr else float("nan")
    metrics.update(ac1=ac1, max_lib_corr=corr, n_nodes=node.size)
    return metrics


def score(node, cache, cfg):
    metrics = _diagnostics(node, cache, include_lib_corr=True)
    ac1, corr = metrics["ac1"], metrics["max_lib_corr"]
    fitness = (abs(metrics["icir"]) - cfg.lambda_corr * max(0, corr - cfg.corr_threshold)
               - cfg.lambda_to * max(0, 1 - max(0, ac1))
               - cfg.lambda_conc * metrics["top1_var_share"] - cfg.lambda_comp * node.size)
    valid = metrics["finite_frac"] >= 0.2 and metrics["active_frac"] >= 0.05
    metrics["fitness"] = float(fitness) if valid and np.isfinite(fitness) else None
    return metrics


def score_vector(node, cache, cfg):
    m = _diagnostics(node, cache, include_lib_corr=False)
    values = cache.evaluate(node)
    r2 = cache.library_r2(values)
    lag = cache.lag1_retention(values, m["mean_ic"])
    noise = cache.noise_pfs(values, cfg.seed)
    stab = (cache.rre_stability(values) if cache.cs_idx is not None and len(cache.cs_idx) >= 2
            else 0.5 * (m["day_sign_winrate"] + max(0, m["ac1"])))
    valid = m["finite_frac"] >= 0.2 and m["active_frac"] >= 0.05 and np.isfinite(m["icir"])
    reward = None
    if valid:
        health = 0.5 * (1 - np.clip(m["top1_var_share"], 0, 1)
                        + np.clip(1 - node.size / max(1, cfg.max_nodes), 0, 1))
        reward = [float(np.tanh(abs(m["icir"]) / 2)), stab, 0.5 * (lag + noise), 1 - r2, float(health)]
    m.update(reward_vec=reward, library_r2=r2, lag1_retention=lag, noise_pfs=noise,
             r_stab=stab, max_lib_corr=float(np.sqrt(r2)),
             fitness=float(np.mean(reward)) if valid else None)
    return m


def solve_map_lambda(rewards: np.ndarray, palette: np.ndarray, *, lr: float = 0.05,
                     steps: int = 120) -> np.ndarray:
    rewards = np.asarray(rewards, dtype=float)
    palette = np.asarray(palette, dtype=float)
    uniform = np.ones(len(palette)) / len(palette)
    if rewards.ndim != 2 or len(rewards) < 2:
        return uniform
    tau = np.zeros_like(palette)
    m = np.zeros_like(tau)
    v = np.zeros_like(tau)
    for t in range(1, steps + 1):
        scores = rewards @ np.logaddexp(0, tau)
        w = np.exp(scores - scores.max())
        w /= w.sum()
        grad = (palette - w @ rewards) / (1 + np.exp(-np.clip(tau, -30, 30)))
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad**2
        tau += lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    lam = np.logaddexp(0, tau)
    return lam if np.isfinite(lam).all() and lam.sum() > 1e-12 else uniform


def plateau_check(node, val_cache, horizon_s):
    if horizon_s != val_cache.horizon_s:
        raise ValueError("validation horizon mismatch")
    base = val_cache.ic_metrics(node)["mean_ic"]
    for path, leaf in walk(node):
        if leaf.window is None:
            continue
        for neighbor in window_neighbors(leaf):
            try:
                perturbed = substitute(node, path, neighbor)
            except ValueError:  # perturbation would invert or equalize EMA spans
                continue
            ic = val_cache.ic_metrics(perturbed)["mean_ic"]
            if not (ic * base > 0 and abs(ic) >= 0.6 * abs(base)):
                return False
    return True


def cluster_dedup(candidates, val_cache, corr_threshold=0.80, top_k=5):
    kept, vectors = [], []
    for candidate in sorted(candidates, key=lambda c: -c["fitness"]):
        x = val_cache.evaluate(candidate["node"])[val_cache.good]
        if any(abs(spearman(x, y)) >= corr_threshold for y in vectors):
            continue
        kept.append(candidate)
        vectors.append(x)
        if len(kept) == top_k:
            break
    return kept


def estimate_effective_trials(evaluated_vectors):
    """Accept (expression, vector) pairs, a mapping, or an iterable of vectors."""
    unique = {}
    raw = 0
    items = (evaluated_vectors.items() if hasattr(evaluated_vectors, "items")
             else evaluated_vectors)
    for item in items:
        raw += 1
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
            key, vector = item
        else:
            vector = np.asarray(item, dtype=float)
            key = vector.tobytes()
        unique.setdefault(key, vector)
    # Center/normalize finite observations and put missing entries at their mean.
    # The resulting Gram matrix is PSD even with different warm-up masks.
    rows = []
    keys = list(unique)
    for i in _sample(np.arange(len(keys)), 128):
        x = np.array(_sample(unique[keys[i]], 2048), dtype=float)
        good = np.isfinite(x)
        if not good.any():
            continue
        x[good] -= x[good].mean()
        x[~good] = 0
        norm = np.linalg.norm(x)
        if norm > 0:
            rows.append(x / norm)
    effective = 1.0 if unique else 0.0
    if rows:
        matrix = np.stack(rows)
        corr = matrix @ matrix.T
        # trace(C^2) = sum(lambda^2) for a symmetric correlation matrix.
        effective = float(np.clip(np.trace(corr)**2 / np.square(corr).sum(), 1, len(unique)))
    return dict(gp_raw_evals=raw, gp_unique_evals=len(unique), gp_effective_trials=effective)

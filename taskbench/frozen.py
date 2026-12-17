"""Fit once on training tasks, predict without outcomes, then score the blind decisions."""
from dataclasses import asdict, dataclass
from hashlib import sha256
import json

import numpy as np
import polars as pl
from hft_autofactor.eval.ic import _rankdata

FILL = "maker_fill_pred"
FILTER = "maker_filter"
RULES = ("only_low", "only_high", "avoid_low", "avoid_high")
KEY = ["date", "code", "task_id", "ts_ms"]


def digest(value):
    return sha256(json.dumps(value, allow_nan=False, sort_keys=True,
                             separators=(",", ":")).encode()).hexdigest()


def auc(x, y):
    """Pairwise AUC including half credit for ties. Never flip the evaluated score."""
    pos = int(y.sum())
    neg = len(y) - pos
    if not (pos and neg):
        return None
    ranks = _rankdata(x)
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def gates(x, lo, hi):
    valid = np.isfinite(x)
    return (valid & (x <= lo), valid & (x >= hi), valid & (x > lo), valid & (x < hi))


@dataclass(frozen=True)
class Cut:
    code: str
    low: float
    high: float
    rule: str


@dataclass(frozen=True)
class Frozen:
    role: str
    sign: int = 1
    cuts: tuple[Cut, ...] = ()
    # Empirical training quantiles for a fixed, compressed rank calibration.
    knots: tuple[float, ...] = ()
    intercept: float = 0.
    slope: float = 0.

    @classmethod
    def restore(cls, obj):
        return cls(**{**obj, "cuts": tuple(Cut(**x) for x in obj["cuts"]), "knots": tuple(obj["knots"])})

    def predict(self, features):
        """This method receives only the keys and causal signal, never execution columns."""
        if features.columns != [*KEY, "signal"]:
            raise ValueError("unexpected decision inputs")
        x = features["signal"].to_numpy().astype(float)
        keys = features.select(KEY)
        if self.role == FILL:
            oriented = self.sign * x
            prob = np.clip(self.intercept + self.slope * _percentile(oriented, self.knots), 0., 1.)
            return keys.with_columns(score=np.where(np.isfinite(x), oriented, np.nan),
                                     probability=np.where(np.isfinite(x), prob, np.nan))
        if self.role != FILTER:
            raise ValueError("unsupported role")
        codes = features["code"].to_numpy()
        if set(codes) != {c.code for c in self.cuts}:
            raise ValueError("different evaluation universe")
        post = np.zeros(len(x), dtype=bool)
        for c in self.cuts:
            use = codes == c.code
            post[use] = gates(x[use], c.low, c.high)[RULES.index(c.rule)]
        return keys.with_columns(post=post, available=np.isfinite(x))


def _percentile(values, knots):
    # The entire reference distribution is frozen, including treatment of ties.
    return (np.searchsorted(knots, values, side="left") +
            np.searchsorted(knots, values, side="right")) / (2 * len(knots))


def fit(role, train, min_rows=20):
    x = train["signal"].to_numpy().astype(float)
    good = np.isfinite(x)
    if good.sum() < min_rows:
        raise ValueError("insufficient finite training observations")
    if role == FILL:
        y = train["maker_qty"].to_numpy()[good] > 0
        raw = auc(x[good], y)
        if raw is None or np.ptp(x[good]) == 0:
            raise ValueError("unidentified fill direction")
        sign = 1 if raw >= .5 else -1
        z = sign * x[good]
        knots = tuple(np.quantile(z, np.linspace(0, 1, 101)).tolist())
        rank = _percentile(z, knots)
        center = rank - rank.mean()
        slope = float(center @ y / max(center @ center, 1e-12))
        return Frozen(role, sign=sign, knots=knots, slope=slope,
                      intercept=float(y.mean() - slope * rank.mean()))
    if role != FILTER:
        raise ValueError("unsupported role")
    cuts = []
    for code in sorted(train["code"].unique()):
        use = good & (train["code"].to_numpy() == code)
        if use.sum() < min_rows:
            raise ValueError(f"insufficient finite training observations for {code}")
        lo, hi = np.quantile(x[use], [.05, .95]).tolist()
        if not lo < hi:
            raise ValueError(f"indistinguishable training tails for {code}")
        delta = train["delta_bp"].to_numpy()[use]
        # Keep the original conditional-mean criterion for a controlled comparison.
        gains = [delta[g].mean() if g.any() else -np.inf for g in gates(x[use], lo, hi)]
        cuts.append(Cut(code, lo, hi, RULES[int(np.argmax(gains))]))
    return Frozen(role, cuts=tuple(cuts))


def measure(rule, decisions, outcomes):
    if not decisions.select(KEY).equals(outcomes.select(KEY)) or decisions.height == 0:
        raise ValueError("decision/outcome task mismatch")
    # Stable across machines, independent of the values of execution labels.
    summary = dict(tasks=decisions.height, decision_sha256=sha256(decisions.write_csv().encode()).hexdigest(),
                   rule_sha256=digest(asdict(rule)))
    if rule.role == FILL:
        x = decisions["score"].to_numpy()
        ok = np.isfinite(x)
        y = outcomes["maker_qty"].to_numpy()[ok] > 0
        pred = decisions["probability"].to_numpy()[ok]
        return dict(**summary, finite=int(ok.sum()), positives=int(y.sum()), auc=auc(x[ok], y),
                    brier=float(np.mean((pred-y)**2)) if len(y) else None)
    post = decisions["post"].to_numpy()
    delta = outcomes["delta_bp"].to_numpy()
    extra = ((outcomes["policy_left"].to_numpy() > 0).astype(int) -
             (outcomes["base_left"].to_numpy() > 0).astype(int))
    return dict(**summary, finite=decisions["available"].sum(), posted=int(post.sum()),
                selected_delta_bp=float(delta[post].mean()) if post.any() else None,
                all_task_delta_bp=float(np.mean(np.where(post, delta, 0.))),
                extra_incomplete_rate=float(np.mean(np.where(post, extra, 0.))))


def evaluate(rule, table):
    decisions = rule.predict(table.select(*KEY, "signal"))
    return measure(rule, decisions, table.drop("signal"))

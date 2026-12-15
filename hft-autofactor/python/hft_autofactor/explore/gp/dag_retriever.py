"""Role-conditioned factor lineage and retrieval on the sorted inner-training panel."""
from collections.abc import Mapping, Sequence
import ast
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, replace
from functools import lru_cache
from itertools import combinations
import math
import re
from statistics import NormalDist
from typing import Literal, Protocol

import numpy as np
import polars as pl

from ...eval.ic import _rankdata, spearman
from .ast_node import (FactorRole, accepts, allowed_root_types_for_role, canonical_key,
                       parse_expression)
from .fitness import _sample, _unit_vector
from .memory import classify_column_domain
from .probe_adapter import ExternalProbeAdapter
from .types import ColType


DivMode = Literal["value_corr", "action_jaccard", "residual_corr"]
Vectors = Mapping[str, np.ndarray]
Scores = dict[str, float]
_NON_TRAIN = re.compile(r"(?:^|[^a-z])(?:val|validation|inner_val|oos|screen|dev_test|holdout)(?:[^a-z]|$)", re.I)


def train_metrics_only(metrics: dict) -> Scores:
    """Accept only finite scalar training diagnostics, including on JSON reload."""
    return {k: float(v) for k, v in metrics.items()
            if not _NON_TRAIN.search(k) and isinstance(v, (int, float, np.number)) and np.isfinite(v)}


def _slice_bonus(value: float | None) -> float:
    return float(np.clip(value, 0, 1)) if value is not None and np.isfinite(value) else 0.5


@dataclass
class RoleEvalResult:
    role: str
    qual_score: float
    train_metrics: Scores
    div_mode: DivMode
    behavior_vector: np.ndarray | None = None
    trigger_mask: np.ndarray | None = None
    slice_bonus: float = 0.5

    def score_dict(self) -> dict:
        return dict(qual_score=float(self.qual_score), train_metrics=train_metrics_only(self.train_metrics),
                    div_mode=self.div_mode, slice_bonus=_slice_bonus(self.slice_bonus))


@dataclass
class FactorNode:
    node_id: str
    expression: str
    canonical_key: str
    root_type: str
    columns: list[str]
    domains: list[str]
    depth: int = 0
    origin_role: str = "predictive"
    parent_ids: list[str] = field(default_factory=list)
    role_scores: dict[str, dict] = field(default_factory=dict)
    role_retrieval_counts: dict[str, int] = field(default_factory=dict)
    role_failed_children: dict[str, list[dict]] = field(default_factory=dict)

    @classmethod
    def from_admitted(cls, item: dict) -> "FactorNode":
        expression = item["expression"]
        columns = item.get("columns", [])
        # Historical typed GP expressions may exceed today's default search budget.
        try:
            tree = parse_expression(expression, target_type=frozenset(ColType),
                                    max_depth=100, max_nodes=1000)
        except ValueError:
            # Legacy PySR expressions use atom aliases and infix arithmetic.
            key = re.sub(r"\s+", "", expression)
            root = item.get("root_type", ColType.DIR.value)
        else:
            key, root = canonical_key(tree), tree.out_type.value
            columns = sorted(tree.columns)
        return cls(item.get("name") or key, expression, key, root, list(columns),
                   sorted({classify_column_domain(c) for c in columns}),
                   origin_role=item.get("origin_role", "predictive"))


@dataclass
class FactorEdge:
    parent_id: str
    child_id: str
    role: str
    round_id: str
    op_summary: str = ""
    delta_qual: float = 0.0


@dataclass
class RetrievalSelection:
    role: str
    strategy: str
    selected_node_ids: list[str]
    partner_node_id: str | None
    posterior_probs: Scores
    prior_scores: Scores
    likelihood_scores: Scores


def _failure_record(expression: str, reason: str, round_id: str = "") -> dict:
    return dict(expression=expression, reason="veto" if _NON_TRAIN.search(reason) else reason,
                round_id=round_id)


def _clean_node(node: FactorNode) -> FactorNode:
    scores = {}
    for role, score in node.role_scores.items():
        q = score.get("qual_score")
        if q is not None and np.isfinite(q):
            scores[role] = RoleEvalResult(role, q, score.get("train_metrics", {}),
                                          score.get("div_mode", "value_corr"),
                                          slice_bonus=score.get("slice_bonus", 0.5)).score_dict()
    node.role_scores = scores
    node.role_failed_children = {
        role: [_failure_record(f["expression"], f["reason"], f.get("round_id", "")) for f in failures[-20:]]
        for role, failures in node.role_failed_children.items()}
    return node


@dataclass
class FactorDAG:
    nodes: dict[str, FactorNode] = field(default_factory=dict)
    edges: list[FactorEdge] = field(default_factory=list)

    def add_node(self, node: FactorNode, *, parent_ids: Sequence[str] | None = None,
                 role: str | None = None, round_id: str = "", op_summary: str = "") -> FactorNode:
        role = FactorRole(role or node.origin_role).value
        for existing in self.nodes.values():
            if existing.canonical_key == node.canonical_key:
                existing.role_scores.update(_clean_node(node).role_scores)
                return existing
        if node.node_id in self.nodes:
            raise ValueError(f"duplicate node id {node.node_id}")
        node.parent_ids = list(dict.fromkeys(node.parent_ids if parent_ids is None else parent_ids))
        parents = [self.nodes[k] for k in node.parent_ids]
        node.depth = 1 + max((p.depth for p in parents), default=-1)
        node.origin_role = role
        self.nodes[node.node_id] = _clean_node(node)
        for parent in parents:
            q = node.role_scores.get(role, {}).get("qual_score")
            base = parent.role_scores.get(role, {}).get("qual_score")
            delta = q - base if q is not None and base is not None else 0.0
            self.edges.append(FactorEdge(parent.node_id, node.node_id, role, round_id, op_summary, delta))
        return node

    def record_failure(self, parent_id: str, role: str, expression: str, reason: str,
                       round_id: str = "") -> None:
        failures = self.nodes[parent_id].role_failed_children.setdefault(FactorRole(role).value, [])
        failures.append(_failure_record(expression, reason, round_id))
        del failures[:-20]

    def increment_retrieval(self, node_id: str, role: str) -> None:
        counts = self.nodes[node_id].role_retrieval_counts
        role = FactorRole(role).value
        counts[role] = counts.get(role, 0) + 1

    def children_for_role(self, node_id: str, role: str) -> list[FactorNode]:
        return [self.nodes[e.child_id] for e in self.edges if e.parent_id == node_id and e.role == role]

    def failed_children_for_role(self, node_id: str, role: str) -> list[dict]:
        return self.nodes[node_id].role_failed_children.get(role, [])

    def ancestral_trace(self, node_id: str, max_hops: int = 16) -> list[dict]:
        trace, seen = [], set()

        def visit(key, left):
            if left < 0 or key in seen:
                return
            seen.add(key)
            node = self.nodes[key]
            for parent in node.parent_ids:
                visit(parent, left - 1)
            trace.append(dict(node_id=key, expression=node.expression, depth=node.depth))

        visit(node_id, max_hops)
        return trace

    def to_dict(self) -> dict:
        return dict(nodes={k: asdict(_clean_node(replace(n))) for k, n in self.nodes.items()},
                    edges=[asdict(e) for e in self.edges])

    @classmethod
    def from_dict(cls, data: dict) -> "FactorDAG":
        def restore(model, row):
            return model(**{f.name: deepcopy(row[f.name]) for f in fields(model) if f.name in row})

        return cls({k: _clean_node(restore(FactorNode, n)) for k, n in data.get("nodes", {}).items()},
                   [restore(FactorEdge, e) for e in data.get("edges", [])])

    @classmethod
    def from_admitted_factors(cls, admitted_factors: Sequence[dict]) -> "FactorDAG":
        dag = cls()
        for item in admitted_factors:
            dag.add_node(FactorNode.from_admitted(item))
        return dag


class RoleEvaluator(Protocol):
    def evaluate(self, values: np.ndarray, panel: pl.DataFrame, label_col: str,
                 horizon_s: int) -> RoleEvalResult: ...


def _inputs(values: np.ndarray, panel: pl.DataFrame, label_col: str
            ) -> tuple[np.ndarray, np.ndarray, list[slice]]:
    """Respect GP flag exclusions without closing gaps in the 3s grid."""
    x = np.asarray(values, dtype=float)
    if x.shape != (panel.height,):
        raise ValueError("factor must align with the sorted training panel")
    y = panel[label_col].cast(pl.Float64).to_numpy()
    good = np.ones(len(x), dtype=bool)
    if "flags" in panel:
        good = (panel["flags"].cast(pl.Int64).fill_null(1).to_numpy() & 0b1011) == 0
    lengths = panel.group_by("date", "instrument", maintain_order=True).len()["len"].to_numpy()
    ends = np.cumsum(lengths, dtype=np.int64)
    groups = [slice(int(b - n), int(b)) for b, n in zip(ends, lengths)]
    return np.where(good & np.isfinite(x), x, np.nan), np.where(good & np.isfinite(y), y, np.nan), groups


def _spread(panel: pl.DataFrame) -> np.ndarray:
    if "spread_bps" not in panel:
        return np.full(panel.height, 2.0)
    spread = panel["spread_bps"].cast(pl.Float64).to_numpy()
    return np.where(np.isfinite(spread) & (spread >= 0), spread, 2.0)


def _corr(x: np.ndarray, y: np.ndarray) -> float | None:
    valid = np.isfinite(x) & np.isfinite(y)
    a, b = _unit_vector(x[valid]), _unit_vector(y[valid])
    return float(np.clip(a @ b, -1, 1)) if a is not None and b is not None else None


def _behavior(values: np.ndarray) -> np.ndarray | None:
    return _unit_vector(_sample(values, 8192))


class PredictiveEvaluator:
    def evaluate(self, values: np.ndarray, panel: pl.DataFrame, label_col: str,
                 horizon_s: int) -> RoleEvalResult:
        x, y, groups = _inputs(values, panel, label_col)
        ics, lags, acs = [], [], []
        by_etf = {}
        for s in groups:
            ic = spearman(x[s], y[s])
            if np.isfinite(ic):
                ics.append(ic)
                by_etf.setdefault(panel["instrument"][s.start], []).append(ic)
            lag = spearman(x[s][:-1], y[s][1:])
            if np.isfinite(lag):
                lags.append(lag)
            ac = _corr(x[s][:-1], x[s][1:])
            if ac is not None:
                acs.append(ac)
        mean = float(np.mean(ics)) if ics else 0.0
        std = float(np.std(ics, ddof=1)) if len(ics) > 1 else 0.0
        icir = mean / std if std > 1e-12 else 0.0
        lag1 = float(np.mean(lags)) if lags else 0.0
        retention = min(1.0, abs(lag1) / (abs(mean) + 1e-8))
        ac1 = float(np.mean(acs)) if acs else 0.0
        # A persistence half-life of one horizon is the turnover target.
        turn = max(0.0, 1 - abs(ac1 - 0.5 ** (3 / horizon_s)))
        agree = float(np.mean([mean * np.mean(v) > 0 for v in by_etf.values()])) if by_etf else 0.0
        metrics = dict(mean_ic=mean, icir=icir, ic_lag1=lag1, lag1_ret=retention, ac1=ac1,
                       turn_match=turn, sign_agree=agree)
        return RoleEvalResult("predictive", abs(icir) * retention * turn * agree, metrics,
                              "value_corr", _behavior(x))


class TakerTailEvaluator:
    def evaluate(self, values: np.ndarray, panel: pl.DataFrame, label_col: str,
                 horizon_s: int) -> RoleEvalResult:
        x, y, groups = _inputs(values, panel, label_col)
        spread = _spread(panel)
        mask = np.zeros(len(x), dtype=bool)
        daily = {}
        strict, fallback = (NormalDist().inv_cdf(1 - tau / 2) for tau in (0.01, 0.02))
        for s in groups:
            # Estimate mean/scale from the prefix before the decision. Relax the
            # cutoff only when preceding strict triggers cover less than 0.5%.
            a = x[s]
            finite = np.isfinite(a)
            v = np.where(finite, a, 0.0)
            n = finite.cumsum() - finite
            mean = np.r_[0., v[:-1].cumsum()] / np.maximum(n, 1)
            var = np.r_[0., (v[:-1] ** 2).cumsum()] / np.maximum(n, 1) - mean**2
            z = np.divide(a - mean, np.sqrt(np.maximum(var, 0)), out=np.zeros_like(a),
                          where=finite & (n >= 20) & (var > 1e-16))
            hit = np.abs(z) >= strict
            sparse = (n >= 100) & ((hit.cumsum() - hit) < 0.005 * (n - 20))
            mask[s] = hit | (sparse & (np.abs(z) >= fallback))
            take = mask[s] & np.isfinite(y[s])
            if take.any():
                edge = np.sign(z[take]) * y[s][take] * 1e4 - spread[s][take]
                daily.setdefault(panel["date"][s.start], []).append(edge)
        means = [np.concatenate(chunks).mean() for chunks in daily.values()]
        std = float(np.std(means, ddof=1)) if len(means) > 1 else 0.0
        net = float(np.mean(means)) if means else 0.0
        t_stat = net * math.sqrt(len(means)) / std if std > 1e-12 else 0.0
        positive = float(np.mean(np.asarray(means) > 0)) if means else 0.0
        coverage = float((mask & np.isfinite(y)).sum() / max(1, np.isfinite(y).sum()))
        penalty = min(1.0, coverage / 0.01, 0.02 / max(coverage, 1e-8))
        metrics = dict(net_edge_bps=net, t_stat=t_stat, coverage=coverage, coverage_penalty=penalty,
                       daily_positive_rate=positive)
        return RoleEvalResult("taker", t_stat * penalty * positive, metrics, "action_jaccard",
                              _behavior(x), _sample(mask, 8192))


def _fill_proxy(panel: pl.DataFrame, y: np.ndarray, groups: list[slice]) -> np.ndarray:
    """Next-snapshot depletion of either best queue, or a half-spread move without depth."""
    pairs = (("bid1_qty", "ask1_qty"), ("depth_bid5", "depth_ask5"))
    queues = next((pair for pair in pairs if all(k in panel for k in pair)), None)
    if queues is None:
        return np.where(np.isfinite(y), np.abs(y) * 1e4 >= _spread(panel) / 2, np.nan)
    bid, ask = (panel[c].cast(pl.Float64).to_numpy() for c in queues)
    event = np.full(len(y), np.nan)
    for s in groups:
        b, a = bid[s], ask[s]
        usable = np.isfinite(b) & np.isfinite(a) & (b >= 0) & (a >= 0)
        valid = usable[:-1] & usable[1:] & (b[:-1] > 0) & (a[:-1] > 0)
        depleted = (b[1:] <= b[:-1] / 2) | (a[1:] <= a[:-1] / 2)
        event[s][:-1] = np.where(valid, depleted, np.nan)
    return event


def _fill_result(x, fill):
    valid = np.isfinite(x) & np.isfinite(fill)
    events = fill[valid]
    pos = int(events.sum())
    neg = len(events) - pos
    raw_auc, skill = 0.5, 0.0
    residual = np.full(len(x), np.nan)
    if pos and neg:
        ranks = _rankdata(x[valid])
        raw_auc = float((ranks[events == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))
        # Calibrate a linear probability on ranks before comparing residuals.
        centered = ranks - ranks.mean()
        slope = (centered @ events) / max(float(centered @ centered), 1e-12)
        prob = np.clip(events.mean() + slope * centered, 0, 1)
        residual[valid] = events - prob
        skill = float(1 - np.mean(residual[valid]**2) / events.var())
    auc = max(raw_auc, 1.0 - raw_auc)
    sign = -1.0 if raw_auc < 0.5 else 1.0
    metrics = dict(auc=auc, raw_auc=raw_auc, sign=sign, brier_skill=skill, fill_rate=pos / max(1, pos + neg))
    return RoleEvalResult("maker_fill_pred", abs(raw_auc - 0.5), metrics, "residual_corr", _behavior(residual))


class MakerProxyEvaluator:
    def __init__(self, role: str = "maker_filter"):
        self.role = FactorRole(role).value
        if self.role not in ("maker_filter", "maker_fill_pred"):
            raise ValueError("expected maker_filter or maker_fill_pred")

    def evaluate(self, values: np.ndarray, panel: pl.DataFrame, label_col: str,
                 horizon_s: int) -> RoleEvalResult:
        x, y, groups = _inputs(values, panel, label_col)
        fill = _fill_proxy(panel, y, groups)
        if self.role == "maker_fill_pred":
            return _fill_result(x, fill)

        quality = _spread(panel) / 2 - np.abs(y) * 1e4
        admit = np.zeros(len(x), dtype=bool)
        gain, count = 0.0, 0
        for s in groups:
            finite = np.isfinite(x[s])
            if not finite.any():
                continue
            # Quote in the lower-risk half. Match the baseline by ETF and date.
            admit[s] = np.abs(x[s]) <= np.median(np.abs(x[s][finite]))
            valid = finite & np.isfinite(quality[s]) & np.isfinite(fill[s])
            selected = admit[s] & valid
            if selected.any():
                gain += float((quality[s][selected] - quality[s][valid].mean()).sum())
                count += int(selected.sum())
        gain /= max(1, count)
        rate = float(admit.sum() / max(1, np.isfinite(x).sum()))
        incomplete = 1 - float(np.nansum(fill[admit])) / max(1, admit.sum())
        penalty = max(0.0, 2 * rate - 1) + incomplete
        metrics = dict(quality_gain_bps=gain, admission_rate=rate, incomplete_rate=incomplete)
        return RoleEvalResult(self.role, gain - penalty, metrics, "action_jaccard",
                              _behavior(x), _sample(admit, 8192))


class ToxicityProxyEvaluator:
    def __init__(self, role: str = "maker_toxicity"):
        self.role = FactorRole(role).value
        if self.role not in ("maker_toxicity", "arb_risk"):
            raise ValueError("expected maker_toxicity or arb_risk")

    def evaluate(self, values: np.ndarray, panel: pl.DataFrame, label_col: str,
                 horizon_s: int) -> RoleEvalResult:
        x, y, _ = _inputs(values, panel, label_col)
        rows = np.flatnonzero(np.isfinite(x) & np.isfinite(y))
        alerts = np.zeros(len(x), dtype=bool)
        gain = baseline = 0.0
        if rows.size:
            risk = np.abs(x[rows])
            k = max(1, round(0.1 * len(rows)))
            top = np.argpartition(risk, -k)[-k:]
            alerts[rows[top]] = True
            loss = np.abs(y[rows]) * 1e4
            if self.role == "arb_risk":
                loss = np.maximum(0, loss - np.quantile(loss, 0.9))
            baseline = float(loss.mean())
            if risk.max() > risk.min():
                gain = float(loss[top].mean()) - baseline
        metrics = dict(avoidance_gain_bps=gain, random_loss_bps=baseline,
                       alert_rate=float(alerts.sum() / max(1, len(rows))))
        return RoleEvalResult(self.role, gain, metrics, "action_jaccard",
                              _behavior(x), _sample(alerts, 8192))


def get_role_evaluator(role: str | FactorRole) -> RoleEvaluator:
    role = FactorRole(role)
    if role == FactorRole.PREDICTIVE:
        return PredictiveEvaluator()
    if role == FactorRole.TAKER:
        return TakerTailEvaluator()
    if role in (FactorRole.MAKER_FILTER, FactorRole.MAKER_FILL_PRED):
        return MakerProxyEvaluator(role)
    return ToxicityProxyEvaluator(role)


@lru_cache(maxsize=4096)
def ast_token_set(expression: str) -> frozenset[str]:
    """Operator and column identities only, ignoring numeric constants and windows."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError:
        return frozenset(re.findall(r"\b[A-Za-z_]\w*", expression))
    return frozenset(n.id if isinstance(n, ast.Name) else type(n).__name__
                     for n in ast.walk(tree) if isinstance(n, (ast.Name, ast.operator, ast.unaryop)))


def ast_jaccard_distance(expr_a: str, expr_b: str) -> float:
    a, b = ast_token_set(expr_a), ast_token_set(expr_b)
    return 1 - len(a & b) / len(a | b) if a or b else 0.0


def _pair_corr(vectors: Vectors, a: str, b: str) -> float | None:
    x, y = vectors.get(a), vectors.get(b)
    if x is None or y is None or x.shape != y.shape:
        return None
    return _corr(x, y)


def _behavior_distance(a: str, b: str, mode: str, vectors: Vectors, masks: Vectors, units: Vectors) -> float:
    if mode == "action_jaccard":
        x, y = masks.get(a), masks.get(b)
        if x is not None and y is not None and x.shape == y.shape:
            union = np.count_nonzero(x | y)
            return 1 - np.count_nonzero(x & y) / union if union else 0.0
    if a in units and b in units and units[a].shape == units[b].shape:
        return max(0., 1 - abs(float(units[a] @ units[b])))
    return 1 - abs(_pair_corr(vectors, a, b) or 0.0)


@dataclass
class HFTBayesianRetriever:
    gamma: float = 0.25
    omega: float = 0.20
    alpha_0: float = 2.0
    temperature: float = 1.0
    sampling_strategy: str = "softmax"
    cross_corr_cap: float = 0.25

    def __post_init__(self):
        if self.sampling_strategy not in ("softmax", "top1_cross_pair"):
            raise ValueError("invalid DAG sampling strategy")
        for name in ("gamma", "omega", "alpha_0", "temperature", "cross_corr_cap"):
            v = getattr(self, name)
            if type(v) not in (float, int) or not math.isfinite(v):
                raise ValueError(f"invalid {name}")
            if name in ("alpha_0", "temperature"):
                if v <= 0:
                    raise ValueError(f"{name} must be positive")
            elif not 0 <= v <= 1:
                raise ValueError(f"{name} must be in [0, 1]")

    def score_nodes(self, dag: FactorDAG, role: str | FactorRole, *,
                    behavior_vectors: Vectors | None = None, trigger_masks: Vectors | None = None,
                    weakest_slice_scores: Scores | None = None) -> tuple[Scores, Scores, Scores]:
        """Return prior, likelihood, and normalized posterior keyed by eligible node id."""
        role = FactorRole(role).value
        allowed = allowed_root_types_for_role(role)
        q = {}
        for key, node in dag.nodes.items():
            score = node.role_scores.get(role, {}).get("qual_score")
            if (node.root_type in ("directional", "magnitude") and accepts(allowed, ColType(node.root_type))
                    and score is not None and np.isfinite(score)):
                q[key] = float(score)
        if not q:
            return {}, {}, {}

        vectors, masks = behavior_vectors or {}, trigger_masks or {}
        # Normalize complete vectors once. Missing values require pairwise-complete correlation.
        units = {}
        for key in q:
            v = vectors.get(key)
            if v is not None and np.isfinite(v).all():
                unit = _unit_vector(v)
                if unit is not None:
                    units[key] = unit
        behavior, syntax = dict.fromkeys(q, 1.0), dict.fromkeys(q, 1.0)
        modes = {k: dag.nodes[k].role_scores[role].get("div_mode", "value_corr") for k in q}
        for a, b in combinations(q, 2):
            syn = ast_jaccard_distance(dag.nodes[a].expression, dag.nodes[b].expression)
            syntax[a], syntax[b] = min(syntax[a], syn), min(syntax[b], syn)
            distance = _behavior_distance(a, b, modes[a], vectors, masks, units)
            behavior[a] = min(behavior[a], distance)
            if modes[b] != modes[a]:
                distance = _behavior_distance(a, b, modes[b], vectors, masks, units)
            behavior[b] = min(behavior[b], distance)

        pool = list(q.values())
        mu, sigma = np.mean(pool), np.std(pool)
        diversity = {k: behavior[k] * syntax[k] for k in q}
        prior, likelihood = {}, {}
        for key, quality in q.items():
            node = dag.nodes[key]
            z = (quality - mu) / (sigma + 1e-8)
            count = node.role_retrieval_counts.get(role, 0)
            prior[key] = (1 - self.gamma)**node.depth * (1 - self.omega)**count / (1 + math.exp(-z))
            bonus = (weakest_slice_scores or {}).get(key, node.role_scores[role].get("slice_bonus", 0.5))
            leaf = diversity[key] * (0.5 + 0.5 * _slice_bonus(bonus))
            children = dag.children_for_role(key, role)
            total = len(children) + len(dag.failed_children_for_role(key, role))
            gain = sum(max(0, q[c.node_id] - quality) * diversity[c.node_id]
                       for c in children if c.node_id in q)
            likelihood[key] = float((self.alpha_0 * leaf + gain) / (self.alpha_0 + total))
        logits = np.log([prior[k] * likelihood[k] + 1e-12 for k in q])
        weights = np.exp((logits - logits.max()) / self.temperature)
        return prior, likelihood, dict(zip(q, (weights / weights.sum()).tolist()))

    def select(self, dag: FactorDAG, role: str | FactorRole, *, seed: int = 42,
               behavior_vectors: Vectors | None = None,
               trigger_masks: Vectors | None = None) -> RetrievalSelection | None:
        role = FactorRole(role).value
        prior, likelihood, posterior = self.score_nodes(
            dag, role, behavior_vectors=behavior_vectors, trigger_masks=trigger_masks)
        if not posterior:
            return None
        partner = None
        if self.sampling_strategy == "softmax":
            first = str(np.random.default_rng(seed).choice(list(posterior), p=list(posterior.values())))
        else:
            first, *rest = sorted(posterior, key=posterior.get, reverse=True)
            domains = set(dag.nodes[first].domains)
            for other in rest:
                candidate = dag.nodes[other]
                if not domains or not candidate.domains or not domains.isdisjoint(candidate.domains):
                    continue
                corr = _pair_corr(behavior_vectors or {}, first, other)
                if corr is not None and abs(corr) < self.cross_corr_cap:
                    partner = other
                    break
        return RetrievalSelection(role, self.sampling_strategy, [first], partner, posterior, prior, likelihood)

    @staticmethod
    def format_lineage_context(dag: FactorDAG, selection: RetrievalSelection) -> dict:
        return format_lineage_context(dag, selection)


def format_lineage_context(dag: FactorDAG, selection: RetrievalSelection) -> dict:
    role = selection.role

    def describe(key):
        node = dag.nodes[key]
        failures = dag.failed_children_for_role(key, role)
        return dict(node_id=key, expression=node.expression, depth=node.depth,
                    retrieval_count=node.role_retrieval_counts.get(role, 0),
                    posterior_prob=selection.posterior_probs[key],
                    train_metrics=train_metrics_only(node.role_scores[role].get("train_metrics", {})),
                    ancestral_trace=dag.ancestral_trace(key),
                    failed_siblings=[_failure_record(f["expression"], f["reason"], f.get("round_id", ""))
                                     for f in failures[-5:]])

    context = dict(target_role=role, sampling_strategy=selection.strategy,
                   selected_parents=[describe(key) for key in selection.selected_node_ids])
    if selection.partner_node_id is not None:
        context["suggested_cross_partner"] = describe(selection.partner_node_id)
    return context

"""Train-only daily factor graph and Bayesian parent selection."""
from dataclasses import asdict, dataclass, field
import re
import numpy as np

from .ast_node import parse_expression, walk
from .metrics import spearman


def train_metrics_only(metrics):
    if isinstance(metrics, dict):
        return {k: train_metrics_only(v) for k, v in metrics.items()
                if not re.search(r"val|oos|holdout", k, re.I)}
    if isinstance(metrics, (tuple, list)):
        return [train_metrics_only(v) for v in metrics]
    return metrics


@dataclass
class FactorNode:
    node_id: str
    expression: str
    canonical_key: str
    columns: tuple[str, ...]
    domains: tuple[str, ...]
    depth: int
    parent_ids: tuple[str, ...] = ()
    train_qual_score: float = 0.
    train_direction: float = 1.
    train_metrics: dict = field(default_factory=dict)
    retrieval_count: int = 0
    failed_children: int = 0

    def __post_init__(self):
        self.train_metrics = train_metrics_only(self.train_metrics)
        for key in ("columns", "domains", "parent_ids"):
            setattr(self, key, tuple(getattr(self, key)))


@dataclass(frozen=True)
class FactorEdge:
    parent_id: str
    child_id: str
    round_id: int
    op_summary: str
    delta_qual: float


class FactorDAG:
    def __init__(self):
        self.nodes = {}
        self.edges = []
        self.by_key = {}

    def add_node(self, node, round_id=0, op_summary=""):
        if node.canonical_key in self.by_key:
            return self.by_key[node.canonical_key]
        if node.node_id in self.nodes or any(p not in self.nodes for p in node.parent_ids):
            raise ValueError("Duplicate id or unknown parent")
        self.nodes[node.node_id] = node
        self.by_key[node.canonical_key] = node.node_id
        for p in node.parent_ids:
            self.edges.append(FactorEdge(p, node.node_id, round_id, op_summary,
                                         node.train_qual_score - self.nodes[p].train_qual_score))
        return node.node_id

    def record_failure(self, node_id):
        self.nodes[node_id].failed_children += 1

    def increment_retrieval(self, node_id):
        self.nodes[node_id].retrieval_count += 1

    def children(self, node_id):
        return [self.nodes[e.child_id] for e in self.edges if e.parent_id == node_id]

    def ancestral_trace(self, node_id):
        trace, seen = [], set()
        def visit(key):
            if key not in seen:
                seen.add(key)
                for parent in self.nodes[key].parent_ids:
                    visit(parent)
                trace.append(self.nodes[key])
        visit(node_id)
        return trace

    def to_dict(self):
        return {"nodes": [asdict(n) for n in self.nodes.values()],
                "edges": [asdict(e) for e in self.edges]}

    @classmethod
    def from_dict(cls, data):
        dag = cls()
        for node in data.get("nodes", []):
            dag.add_node(FactorNode(**node))
        dag.edges = [FactorEdge(**e) for e in data.get("edges", [])]
        return dag


@dataclass(frozen=True)
class RetrievalSelection:
    parent_ids: tuple[str, ...]
    scores: dict
    diversity: float = 0.


def ast_jaccard_distance(a, b):
    def tokens(expr):
        return {n.op or n.col or n.window for n in walk(parse_expression(expr))}
    x, y = tokens(a), tokens(b)
    return 1 - len(x & y) / len(x | y)


class DailyBayesianRetriever:
    def __init__(self, gamma=.25, omega=.20, alpha_0=2., temperature=1.,
                 sampling_strategy="softmax", cross_corr_cap=.25, seed=42):
        if sampling_strategy not in ("softmax", "top1_cross_pair") or min(temperature, alpha_0) <= 0:
            raise ValueError("Invalid retrieval settings")
        self.gamma, self.omega, self.alpha_0 = gamma, omega, alpha_0
        self.temperature, self.strategy = temperature, sampling_strategy
        self.cross_corr_cap, self.rng = cross_corr_cap, np.random.default_rng(seed)

    def retrieve(self, dag, behavior_vectors=None):
        vectors = behavior_vectors or {}
        scores = {}
        for key, node in dag.nodes.items():
            children = dag.children(key)
            wins = sum(c.train_qual_score > node.train_qual_score for c in children)
            posterior = (self.alpha_0 + wins) / (2 * self.alpha_0 + len(children) + node.failed_children)
            scores[key] = float(node.train_qual_score + self.gamma * posterior +
                                self.omega / np.sqrt(1 + node.retrieval_count))
        if not scores:
            return RetrievalSelection((), {})

        def pick(options):
            if self.strategy == "top1_cross_pair":
                return max(options, key=options.get)
            a = np.array(list(options.values()))
            weights = np.exp((a - a.max()) / self.temperature)
            return str(self.rng.choice(list(options), p=weights / weights.sum()))

        first = pick(scores)
        pair, diversities = {}, {}
        for key, score in scores.items():
            if key == first:
                continue
            rho = abs(spearman(vectors[first], vectors[key])) if first in vectors and key in vectors else 0.
            rho = rho if np.isfinite(rho) else 1.
            if self.strategy == "top1_cross_pair" and rho > self.cross_corr_cap:
                continue
            distance = ast_jaccard_distance(dag.nodes[first].expression, dag.nodes[key].expression)
            diversities[key] = distance * (1 - rho)
            pair[key] = score + self.gamma * diversities[key]
        parents = (first, pick(pair)) if pair else (first,)
        for key in parents:
            dag.increment_retrieval(key)
        return RetrievalSelection(parents, scores, diversities.get(parents[-1], 0.))

    select = retrieve


def format_lineage_context(dag, selection):
    return "\n".join(" -> ".join(f"{n.node_id} {n.expression} (train={n.train_qual_score:.4g})"
                                for n in dag.ancestral_trace(key)) for key in selection.parent_ids)

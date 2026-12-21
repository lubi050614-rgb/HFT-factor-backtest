"""Persistent, train-only research notes and sampled behavior diagnostics."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .ast_node import parse_expression, walk
from .dag_retriever import FactorDAG, train_metrics_only
from .types import DAILY_DOMAINS


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.generic):
        return clean_json(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(clean_json(payload), f, indent=2, allow_nan=False, ensure_ascii=False)
    Path(f.name).replace(path)


def compute_pool_spectral_health(vectors):
    if isinstance(vectors, dict):
        vectors = list(vectors.values())
    if not len(vectors):
        return {"effective_trials": 0., "leading_share": 0.}
    matrix = np.array(vectors, dtype=float)
    good = np.isfinite(matrix)
    means = np.where(good, matrix, 0.).sum(1) / np.maximum(good.sum(1), 1)
    matrix = np.where(good, matrix - means[:, None], 0.)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-15)
    spectrum = np.linalg.eigvalsh(matrix @ matrix.T).clip(min=0)
    trace = spectrum.sum()
    return {"effective_trials": float(trace**2 / max(spectrum @ spectrum, 1e-15)),
            "leading_share": float(spectrum[-1] / max(trace, 1e-15))}


class ResearchMemory:
    def __init__(self, path):
        self.path = Path(path)
        self.data = (json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists()
                     else {"rounds": [], "dag": {}, "tombstones": []})

    def save(self):
        atomic_json(self.path, self.data)

    def get_dag(self):
        return FactorDAG.from_dict(self.data["dag"])

    def set_dag(self, dag):
        self.data["dag"] = dag.to_dict()
        self.save()

    @property
    def tombstones(self):
        return self.data["tombstones"]

    def record_round(self, record, failed_tombstones=()):
        self.data["rounds"].append(train_metrics_only(record))
        self.data["tombstones"] = sorted(set(self.tombstones).union(failed_tombstones))
        self.save()

    def summarize_for_prompt(self):
        domains = Counter(dict.fromkeys(DAILY_DOMAINS, 0))
        windows = Counter(short=0, medium=0, long=0)
        regimes = defaultdict(list)
        for node in self.get_dag().nodes.values():
            domains.update(node.domains)
            for n in walk(parse_expression(node.expression)):
                if n.window:
                    windows["short" if n.window <= 5 else "medium" if n.window <= 20 else "long"] += 1
            for key in ("yearly_ic", "regime_ic"):
                for regime, ic in node.train_metrics.get(key, {}).items():
                    if ic is not None and np.isfinite(ic):
                        regimes[regime].append(ic)
        return {"domain_coverage": dict(domains), "window_coverage": dict(windows),
                "regime_blindspots": sorted(k for k, v in regimes.items() if np.mean(v) <= 0),
                "rounds": len(self.data["rounds"]), "recent": self.data["rounds"][-3:]}

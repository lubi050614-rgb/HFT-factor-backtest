"""Offline, equal-budget comparisons of flat and DAG campaign memory."""
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import combinations, zip_longest
import json
from pathlib import Path

import numpy as np

from ...eval.gating import TrialLedger
from ...eval.ic import label_column
from ...ingest import load_panel
from ..dev_audit import DevTestAuditLog
from ..layout import explore_root
from ..registry import load_prototype_spec
from .ast_node import allowed_root_types_for_role, canonical_key, parse_expression, to_expr_str
from .dag_retriever import RoleEvaluator, get_role_evaluator, train_metrics_only
from .engine import _formula_key, _parse_seed
from .fitness import PanelCache, _sample, _unit_vector, split_gp_dates
from .memory import ResearchMemory, classify_column_domain, compute_pool_spectral_health
from .operators import OPERATORS
from .orchestrator import CampaignConfig, _eval_proto_on_panel, run_campaign
from .probe_adapter import _dates
from .types import COLUMN_TYPES, ColType


def _factor_tree(expr):
    # A common starting pool may contain magnitude features even for a DIR search.
    return parse_expression(expr, target_type={ColType.DIR, ColType.MAG}, max_depth=100, max_nodes=1000)


def _cross(left, right, window):
    if left.out_type == ColType.MAG and right.out_type == ColType.DIR:
        left, right = right, left
    a, b = to_expr_str(left), to_expr_str(right)
    if left.out_type == right.out_type == ColType.DIR:
        yield f"add_z({a}, {b}, {window})"
        yield f"sub_z({a}, {b}, {window})"
        yield f"agree_gate({a}, {b})"
    elif left.out_type == right.out_type == ColType.MAG:
        yield f"imbalance({a}, {b})"
        yield f"sub_mag({a}, {b})"
        yield f"log_ratio({a}, {b})"
    else:
        yield f"gate_high({a}, {b}, {window})"
        yield f"mul_mag({a}, {b})"
        yield f"gate_low({a}, {b}, {window})"


def _candidates(trees, columns, offset):
    window = (5, 10, 20)[offset % 3]
    if len(trees) >= 2:
        yield from _cross(trees[0], trees[1], window)
        # Deep parents can exceed the tree budget together. Try their inputs.
        inputs = [next((c for c in columns if c in tree.columns), None) for tree in trees[:2]]
        if all(inputs) and any(t.op for t in trees[:2]):
            pair = [_factor_tree(f"ts_log_ret({c}, {window})" if COLUMN_TYPES[c] == ColType.PX else c)
                    for c in inputs]
            yield from _cross(*pair, window)
    for tree in trees:
        expr = to_expr_str(tree)
        yield f"ts_mean({expr}, {window})"
        yield f"ts_rank({expr}, {window})"
        yield f"tanh_clip({expr})"
        yield expr
    yield from columns
    for w in dict.fromkeys((window, 5, 10, 20, 40)):
        for col in columns:
            if COLUMN_TYPES[col] == ColType.PX:
                yield f"ts_log_ret({col}, {w})"
                yield f"ts_range_pos({col}, {w})"
            else:
                yield f"ts_delta({col}, {w})"
                yield f"ts_rank({col}, {w})"
            if COLUMN_TYPES[col] == ColType.DIR:
                yield f"ts_mean({col}, {w})"
                if w == window:
                    for op in ("tanh_clip", "signed_log1p", "pos_part", "neg_part"):
                        yield f"{op}({col})"


def _typed(expr, brief, role):
    cols = {c: COLUMN_TYPES[c] for c in brief.get("allowed_columns", COLUMN_TYPES)}
    gp = brief.get("gp_config", {})
    limits = {k: gp[k] for k in ("max_depth", "max_nodes", "max_cols") if k in gp}
    ops = brief.get("allowed_ops")
    return _parse_seed(expr, cols, OPERATORS if ops is None else ops, limits,
                       allowed_root_types_for_role(role))


def _seeds(brief, role, trees, offset, excluded):
    seen = {_formula_key(e) for e in excluded}
    result = []
    for expr in _candidates(trees, brief["allowed_columns"], offset):
        try:
            node = _typed(expr, brief, role)
        except ValueError:
            continue
        key = canonical_key(node)
        if key not in seen:
            seen.add(key)
            result.append(to_expr_str(node))
            if len(result) == 3:
                break
    return result


class DeterministicCampaignLLM:
    """One offline backend per campaign. Keep admissions even beyond prompt truncation."""

    def __init__(self, seed: int = 42, max_admit_per_round: int = 2, *,
                 initial_admitted: Sequence[dict] = ()):
        if max_admit_per_round < 0:
            raise ValueError("max_admit_per_round must be nonnegative")
        self.seed = seed
        self.max_admit_per_round = max_admit_per_round
        self.admitted = {_formula_key(row["expression"]) for row in initial_admitted}

    def complete_json(self, system_prompt: str, user_prompt: str, *, tag: str) -> dict:
        data = json.loads(user_prompt.split("\n", 1)[1])
        brief = data.get("brief", {})
        lineage = data.get("lineage_context") or {}
        role = data.get("target_role", brief.get("target_role", lineage.get("target_role", "predictive")))
        if tag.endswith("_plan"):
            return self._plan(data, lineage, role)
        if "_relay_" in tag:
            summary = data["epoch_summary"]
            excluded = [e for source in (data, brief, summary) for e in source.get("failed_tombstones", [])]
            excluded.extend(brief.get("seed_expressions", []))
            excluded.extend(row["expression"] for row in summary.get("top_expressions", []))
            seeds = _seeds(brief, role, [], self.seed + summary.get("epoch", 0), excluded)
            return dict(seed_expressions=seeds, rationale="Explore unused terminals and short windows.")
        if tag.endswith("_distill"):
            return self._distill(data["champions"], brief, role)
        raise ValueError(f"unknown campaign tag {tag}")

    def _plan(self, data, lineage, role):
        memory = data["memory"]
        available = data["available_columns"]
        limit = data["max_cols_per_brief"]
        index = data.get("round_id", "").split("_")[-1]
        offset = self.seed + (int(index) if index.isdecimal() else memory.get("n_rounds", 0) + 1)
        parents = list(lineage.get("selected_parents", []))
        excluded = []
        if parents:
            if lineage.get("suggested_cross_partner"):
                parents.insert(1, lineage["suggested_cross_partner"])
            excluded = [f["expression"] if isinstance(f, dict) else f
                        for p in [lineage, *parents] for f in p.get("failed_siblings", [])]
        else:
            recent = memory.get("admitted_factors", memory.get("recent_admitted", []))
            self.admitted.update(_formula_key(r["expression"]) for r in recent)
            if recent:
                parents = [recent[offset % len(recent)]]
        trees = [_factor_tree(row["expression"]) for row in parents]
        # Interleave so a tight column budget still includes both sides of a pair.
        inputs = [c for group in zip_longest(*(sorted(t.columns) for t in trees)) for c in group if c]
        domains = {classify_column_domain(c) for c in inputs}
        unused = list(memory.get("underexplored_columns", []))
        if not lineage.get("selected_parents") and unused:
            unused.insert(0, unused[offset % len(unused)])
        other = [c for c in available if classify_column_domain(c) not in domains]
        columns = list(dict.fromkeys(c for c in [*inputs, *unused, *other, *available] if c in available))[:limit]
        brief = dict(allowed_columns=columns)
        seeds = _seeds(brief, role, trees, offset, excluded)
        return dict(backend="typed_gp", theme=f"{role} microstructure", allowed_columns=columns,
                    allowed_ops=None, seed_expressions=seeds, rationale="Vary prior factors and underused inputs.")

    def _distill(self, rows, brief, role):
        decisions = []
        count = 0
        for i, row in enumerate(rows):
            train = row.get("train", {})
            metrics = train_metrics_only(train)
            quality = metrics.get("qual_score", 0.) if "qual_score" in train else abs(metrics.get("icir", 0.))
            try:
                node = _typed(row.get("expression"), brief, role)
            except ValueError:
                node = None
            if node is None or quality <= 0 or canonical_key(node) in self.admitted:
                decisions.append(dict(index=i, decision="veto", veto_reason="redundant_or_weak_train"))
            elif count >= self.max_admit_per_round:
                decisions.append(dict(index=i, decision="veto", veto_reason="admit_cap"))
            else:
                self.admitted.add(canonical_key(node))
                count += 1
                domains = sorted({classify_column_domain(c).replace("_", " ") for c in node.columns})
                mechanism = (f"Use {to_expr_str(node)} to measure {', '.join(domains)} "
                             f"as a {node.out_type.value} signal for {role}.")
                decisions.append(dict(index=i, decision="admit", name=f"gp_{role}_{node.op or node.col}_{i}",
                                      mechanism=mechanism, inspiration="Typed microstructure search",
                                      expr_matches_mechanism=True, simplified_expression=None))
        return dict(decisions=decisions, lessons="Keep distinct expressions with positive training quality.")


def compute_action_overlap_metrics(masks: Mapping[str, np.ndarray]) -> dict:
    """Pairwise Jaccard similarity. Two empty action sets are identical, as in retrieval."""
    arrays = [np.asarray(mask, dtype=bool) for mask in masks.values()]
    if any(a.ndim != 1 or a.shape != arrays[0].shape for a in arrays):
        raise ValueError("action masks must be aligned one-dimensional arrays")
    scores = []
    for a, b in combinations(arrays, 2):
        union = np.count_nonzero(a | b)
        scores.append(np.count_nonzero(a & b) / union if union else 1.)
    return dict(n_masked=len(arrays), mean_action_jaccard=float(np.mean(scores)) if scores else 0.,
                max_action_jaccard=max(scores, default=0.))


def _pool_health(arrays):
    health = compute_pool_spectral_health(arrays)
    # Use the same mean imputation and row sample as compute_pool_spectral_health.
    units = [u for x in arrays if (u := _unit_vector(_sample(x, 50000))) is not None]
    n = len(units)
    correlations = [min(1., abs(float(a @ b))) for a, b in combinations(units, 2)]
    # Entropy in memory.py is normalized by log(n).
    rank = n ** health["spectral_entropy"] if n > 1 else float(n)
    return dict(**health, effective_rank=rank,
                mean_abs_corr=float(np.mean(correlations)) if correlations else 0.,
                max_abs_corr=max(correlations, default=0.))


def _check_dates(cfg, dates, forbidden_dates, holdout_lock_paths):
    days = _dates(dates)
    forbidden = set(_dates(forbidden_dates))
    paths = set(map(Path, holdout_lock_paths))
    default = explore_root(cfg) / "holdout_locks.jsonl"
    if default.exists():
        paths.add(default)
    for path in paths:
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    record = json.loads(line)
                    if not isinstance(record, dict) or not isinstance(record.get("holdout_dates"), list):
                        raise ValueError("invalid holdout_dates lock")
                    forbidden.update(_dates(record["holdout_dates"]))
    if not days or days & forbidden or any("20260915" <= d <= "20261020" for d in days):
        raise ValueError("development dates must be nonempty and exclude forbidden or locked holdout dates")
    return sorted(days)


_HEADLINES = {
    "ic": "IC", "icir": "ICIR", "fill_auc": "fill AUC", "quality_gain_bps": "quality gain (bps)",
    "delta_bp": "delta (bp)", "avoidance_gain_bps": "avoidance gain (bps)", "net_edge_bps": "net edge (bps)",
}


def evaluate_admitted_pool(cfg, dev_dates, admitted_factors: Sequence[dict], *, target_role: str,
                           target_horizon_s: int, dev_evaluator: RoleEvaluator | None = None,
                           forbidden_dates: Sequence[str] = (), holdout_lock_paths: Sequence[Path | str] = ()) -> dict:
    """Evaluate emitted specs and expression-only warm starts on one development split."""
    days = _check_dates(cfg, dev_dates, forbidden_dates, holdout_lock_paths)
    evaluator = get_role_evaluator(target_role) if dev_evaluator is None else dev_evaluator
    arrays, masks, qualities = [], {}, []
    headlines = defaultdict(list)
    if admitted_factors:
        panel = load_panel(cfg, days).sort("date", "instrument", "ts_ms")
        if set(panel["date"].unique()) != set(days):
            raise ValueError("development partition date mismatch")
        features = panel.drop(c for c in panel.columns if c.startswith("fwd_"))
        label = label_column(target_horizon_s)
        trees = {i: _factor_tree(item["expression"]) for i, item in enumerate(admitted_factors)
                 if not item.get("spec_path")}
        if trees:
            columns = set().union(*(node.columns for node in trees.values()))
            cache = PanelCache(panel, columns, [], target_horizon_s)
        for i, item in enumerate(admitted_factors):
            if i in trees:
                values = cache.evaluate(trees[i])
            else:
                values = _eval_proto_on_panel(load_prototype_spec(item["spec_path"]), features)
            result = evaluator.evaluate(values, panel, label, target_horizon_s)
            if result.role != target_role or not np.isfinite(result.qual_score):
                raise ValueError("invalid development role or quality score")
            arrays.append(values)
            qualities.append(float(result.qual_score))
            if result.div_mode == "action_jaccard" and result.trigger_mask is not None:
                masks[str(i)] = result.trigger_mask
            metrics = train_metrics_only(result.train_metrics)
            if "mean_ic" in metrics:
                metrics["ic"] = metrics["mean_ic"]
            if "auc" in metrics:
                metrics["fill_auc"] = metrics["auc"]
            for key in _HEADLINES:
                if key in metrics:
                    headlines["mean_dev_" + key].append(metrics[key])
    dev = dict(mean_dev_qual=float(np.mean(qualities)) if qualities else None,
               best_dev_qual=max(qualities, default=None),
               median_dev_qual=float(np.median(qualities)) if qualities else None)
    dev.update({key: float(np.mean(values)) for key, values in headlines.items()})
    return dict(n_admitted=len(arrays), pool_health=_pool_health(arrays),
                action_overlap=compute_action_overlap_metrics(masks), dev_eval=dev)


@dataclass(frozen=True)
class ABArmConfig:
    name: str
    enable_dag_retriever: bool
    dag_sampling_strategy: str = "softmax"


_ARMS = (ABArmConfig("flat", False), ABArmConfig("dag_softmax", True),
         ABArmConfig("dag_top1_cross_pair", True, "top1_cross_pair"))


def _search_summary(campaign, result, memory, ledger, initial_count):
    rounds = result["rounds"]
    if len(rounds) != campaign.rounds:
        raise ValueError("unequal round budget")
    seen = set()
    repeats = total = skips = 0
    for i, row in enumerate(rounds, 1):
        search = row["search_report"]
        gp = search["brief"]["gp_config"]
        if (row["backend"] != "typed_gp" or gp["population_size"] != campaign.population_size
                or gp["generations"] != campaign.generations or len(search["generations"]) != campaign.generations
                or gp["seed"] != campaign.seed + i
                or search["gp_raw_evals"] != campaign.population_size * campaign.generations):
            raise ValueError("unequal GP search budget")
        current = {_formula_key(r["expression"]) for r in search["champions"]}
        repeats += len(seen & current)
        total += len(current)
        seen.update(current)
        skips += len(search.get("tombstone_skips", []))
    dag = memory.get_dag() if campaign.enable_dag_retriever else None
    effective = memory.total_effective_trials
    added = len(memory.admitted_factors) - initial_count
    return dict(target_role=campaign.target_role, rounds=len(rounds), seed=campaign.seed,
                population_size=campaign.population_size, generations=campaign.generations,
                effective_trials=effective, ledger_total_weight=ledger.n_trials(), raw_evals=memory.total_raw_evals,
                new_admitted_count=added, yield_per_100_eff_trials=100. * added / max(1., effective),
                tombstone_skips=skips, cross_round_duplicate_rate=repeats / max(1, total),
                dag_max_depth=max((n.depth for n in dag.nodes.values()), default=0) if dag else 0,
                dag_edges_count=len(dag.edges) if dag else 0)


def run_ab_comparison(cfg, dates, out_dir: Path | str, *, target_role: str = "predictive",
                      target_horizon_s: int = 60, rounds: int = 3, population_size: int = 120,
                      generations: int = 18, seed: int = 42, holdout_days: int = 0, embargo_days: int = 1,
                      relay_epochs: int = 1, max_cols_per_brief: int = 6, top_k: int = 5,
                      max_admit_per_round: int = 2, initial_admitted: Sequence[dict] = (),
                      train_role_evaluator: RoleEvaluator | None = None, dev_evaluator: RoleEvaluator | None = None,
                      forbidden_dates: Sequence[str] = (), holdout_lock_paths: Sequence[Path | str] = ()) -> dict:
    """Use fresh per-arm outputs. Finish all searches before opening dev_test."""
    dates = sorted(_dates(dates))
    split = split_gp_dates(dates, holdout_days=holdout_days, embargo_days=embargo_days)
    blocked = (*forbidden_dates, *split.holdout)
    _check_dates(cfg, (*split.inner_train, *split.inner_val, *split.dev_test), blocked, holdout_lock_paths)
    base = CampaignConfig(rounds=rounds, population_size=population_size, generations=generations, seed=seed,
                          target_role=target_role, target_horizon_s=target_horizon_s, holdout_days=holdout_days,
                          embargo_days=embargo_days, relay_epochs=relay_epochs, max_cols_per_brief=max_cols_per_brief,
                          top_k=top_k, allowed_backends=("typed_gp",), enable_role_gp_fitness=True)
    initial = [dict(row, columns=sorted(_factor_tree(row["expression"]).columns)) for row in initial_admitted]
    if len({row["name"] for row in initial}) != len(initial):
        raise ValueError("duplicate warm-start name")
    root = Path(out_dir)
    for name in [*(arm.name for arm in _ARMS), "ab_results.json", "AB_REPORT.md"]:
        if (root / name).exists():
            raise FileExistsError(f"benchmark output already exists: {root / name}")
    arms, pools = {}, {}
    for arm in _ARMS:
        folder = root / arm.name
        folder.mkdir(parents=True)
        campaign = replace(base, enable_dag_retriever=arm.enable_dag_retriever,
                           dag_sampling_strategy=arm.dag_sampling_strategy,
                           emit_dir=folder / "specs", memory_path=folder / "memory.json")
        ResearchMemory(admitted_factors=initial).save(campaign.memory_path)
        ledger = TrialLedger(folder / "trial_ledger.jsonl")
        audit = DevTestAuditLog(folder / "dev_test_audit.jsonl")
        llm = DeterministicCampaignLLM(seed, max_admit_per_round, initial_admitted=initial)
        result = run_campaign(cfg, dates, campaign, llm, ledger=ledger, dev_audit=audit,
                              role_evaluator=train_role_evaluator)
        memory = ResearchMemory.load(campaign.memory_path)
        arms[arm.name] = dict(arm=arm.name, **_search_summary(campaign, result, memory, ledger, len(initial)))
        pools[arm.name] = (memory.admitted_factors, audit)

    flat = arms["flat"]["effective_trials"]
    for name, (factors, audit) in pools.items():
        summary = arms[name]
        summary["relative_trial_ratio"] = summary["effective_trials"] / flat if flat else None
        if factors:
            audit.record_touch(caller="evaluate_admitted_pool", identifier=name, horizon_s=target_horizon_s,
                               val_dates=split.dev_test, n_candidates_evaluated=len(factors))
        summary.update(evaluate_admitted_pool(cfg, split.dev_test, factors, target_role=base.target_role,
                       target_horizon_s=target_horizon_s, dev_evaluator=dev_evaluator, forbidden_dates=blocked,
                       holdout_lock_paths=holdout_lock_paths))
    def evaluator_name(evaluator):
        return type(get_role_evaluator(base.target_role) if evaluator is None else evaluator).__name__

    report = dict(target_role=base.target_role, target_horizon_s=target_horizon_s, holdout_touched=False,
                  train_evaluator=evaluator_name(train_role_evaluator), dev_evaluator=evaluator_name(dev_evaluator),
                  embargo_days=embargo_days, holdout_days=holdout_days,
                  inner_train=list(split.inner_train), inner_val=list(split.inner_val), dev_test=list(split.dev_test),
                  budget=dict(rounds=rounds, population_size=population_size, generations=generations, seed=seed,
                              relay_epochs=relay_epochs, max_cols_per_brief=max_cols_per_brief, top_k=top_k,
                              max_admit_per_round=max_admit_per_round),
                  initial_admitted=[r["expression"] for r in initial], equal_budget=True, arms=arms)
    (root / "ab_results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (root / "AB_REPORT.md").write_text(format_ab_report_markdown(report), encoding="utf-8")
    return report


def format_ab_report_markdown(report: dict) -> str:
    """Render a fixed-order comparison with one column per strategy."""
    arms = [report["arms"][arm.name] for arm in _ARMS]
    budget = report["budget"]
    lines = [
        "# Phase 3 A/B benchmark", "",
        f"Role `{report['target_role']}` at {report['target_horizon_s']} seconds. **Holdout was NOT touched.**",
        "",
        f"- Training dates — {', '.join(report['inner_train'])}",
        f"- Inner validation dates — {', '.join(report['inner_val'])}",
        f"- Development test dates (OOS) — {', '.join(report['dev_test'])}",
        f"- Training evaluator — `{report['train_evaluator']}`. Development evaluator — `{report['dev_evaluator']}`.",
        f"- Equal typed GP budget — {budget['rounds']} rounds × {budget['population_size']} individuals "
        f"× {budget['generations']} generations, seed {budget['seed']}, {budget['relay_epochs']} relay epochs",
        f"- Warm starts — {len(report['initial_admitted'])}. "
        f"Admission cap — {budget['max_admit_per_round']} per round.",
        "", "| Metric | " + " | ".join(a["arm"] for a in arms) + " |", "|---|---:|---:|---:|",
    ]

    def add(label, values):
        cells = ["—" if x is None else f"{x:.6g}" for x in values]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")

    for label, key in [
        ("Raw evaluations", "raw_evals"), ("Effective trials", "effective_trials"),
        ("Effective trials / flat", "relative_trial_ratio"), ("Ledger weight", "ledger_total_weight"),
        ("New admissions", "new_admitted_count"), ("Yield / 100 effective trials", "yield_per_100_eff_trials"),
        ("Tombstone skips", "tombstone_skips"), ("Cross-round duplicate rate", "cross_round_duplicate_rate"),
        ("DAG max depth", "dag_max_depth"), ("DAG edges", "dag_edges_count"), ("Pool size", "n_admitted"),
    ]:
        add(label, [arm[key] for arm in arms])
    for section, labels in [
        ("pool_health", dict(spectral_entropy="Spectral entropy", effective_rank="Effective rank",
                             mean_abs_corr="Mean absolute correlation", max_abs_corr="Max absolute correlation")),
        ("action_overlap", dict(n_masked="Action masks", mean_action_jaccard="Mean action Jaccard",
                                max_action_jaccard="Max action Jaccard")),
        ("dev_eval", dict(mean_dev_qual="Mean dev OOS quality", median_dev_qual="Median dev OOS quality",
                          best_dev_qual="Best dev OOS quality")),
    ]:
        for key, label in labels.items():
            add(label, [arm[section][key] for arm in arms])
    for metric, label in _HEADLINES.items():
        values = [arm["dev_eval"].get(f"mean_dev_{metric}") for arm in arms]
        if any(x is not None for x in values):
            add(f"Mean dev {label}", values)
    lines.extend(["", "Pool metrics include warm starts. Duplicate rate counts champions seen in earlier rounds.",
                  "Effective trials reflect diversity. Ledger weight includes campaign proposals and reviews.",
                  "A dash indicates an unavailable metric. Action overlap is zero with fewer than two masks.", ""])
    return "\n".join(lines)

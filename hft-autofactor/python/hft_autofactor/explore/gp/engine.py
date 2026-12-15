"""Seeded evolution with training-only selection and a single validation shortlist."""
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re

import numpy as np

from ..dev_audit import DevTestAuditLog
from ...eval.gating import TrialLedger
from ...ingest import load_panel
from ..layout import sanitize_for_json
from .ast_node import (allowed_root_types_for_role, canonical_key, crossover_trees, mutate_tree,
                       parse_expression, random_tree, to_expr_str, walk)
from .dag_retriever import RoleEvaluator, get_role_evaluator, train_metrics_only
from .fitness import (PanelCache, _diagnostics, _sample, cluster_dedup, estimate_effective_trials,
                      plateau_check, score, score_vector, solve_map_lambda, split_gp_dates)
from .memory import MAP_REWARD_DIMS
from .operators import OPERATORS
from .types import COLUMN_TYPES, ColType


@dataclass(frozen=True)
class GPConfig:
    population_size: int = 150
    generations: int = 20
    tournament_k: int = 5
    elitism: int = 5
    crossover_rate: float = 0.6
    mutation_rate: float = 0.35
    max_depth: int = 4
    max_nodes: int = 12
    max_cols: int = 4
    top_k: int = 5
    holdout_days: int = 0
    embargo_days: int = 1
    seed: int = 42
    lambda_corr: float = 1.5
    corr_threshold: float = 0.55
    lambda_to: float = 0.3
    lambda_conc: float = 0.5
    lambda_comp: float = 0.02
    fitness_mode: str = "legacy"
    value_palette: tuple[float, ...] = (0.35, 0.70, 0.80, 0.70, 0.65)
    max_seed_frac: float = 0.15

    def __post_init__(self):
        if min(self.population_size, self.generations, self.tournament_k, self.max_depth,
               self.max_nodes, self.max_cols, self.top_k) < 1 or self.max_cols > 4:
            raise ValueError("invalid GP population or tree limits")
        if min(self.elitism, self.holdout_days, self.embargo_days, self.seed) < 0:
            raise ValueError("GP counts must be non-negative")
        if not (0 <= self.crossover_rate <= 1 and 0 <= self.mutation_rate <= 1
                and self.crossover_rate + self.mutation_rate <= 1):
            raise ValueError("invalid crossover/mutation probabilities")
        if self.fitness_mode not in ("legacy", "map"):
            raise ValueError("invalid fitness mode")
        if not isinstance(self.value_palette, (tuple, list)) or len(self.value_palette) != 5 or not all(
                isinstance(x, (int, float)) and 0 < x <= 1 for x in self.value_palette):
            raise ValueError("value_palette requires five finite floors in (0, 1]")
        object.__setattr__(self, "value_palette", tuple(self.value_palette))
        if not isinstance(self.max_seed_frac, (int, float)) or not 0 <= self.max_seed_frac <= 1:
            raise ValueError("invalid max_seed_frac")
        penalties = (self.lambda_corr, self.lambda_to, self.lambda_conc, self.lambda_comp)
        if not all(math.isfinite(x) and x >= 0 for x in penalties) or not 0 <= self.corr_threshold <= 1:
            raise ValueError("invalid fitness weights or correlation threshold")


@dataclass
class SearchBrief:
    round_id: str
    theme: str
    allowed_columns: list[str]
    target_horizon_s: int = 900
    allowed_ops: list[str] | None = None
    seed_expressions: list[str] = field(default_factory=list)
    library_factors: list[str] = field(default_factory=list)
    gp_config: GPConfig = field(default_factory=GPConfig)
    target_role: str = "predictive"
    parent_seeds: list[dict[str, str]] = field(default_factory=list)
    failed_tombstones: list[str] = field(default_factory=list)

    def __post_init__(self):
        allowed_root_types_for_role(self.target_role)
        if not re.fullmatch(r"[A-Za-z0-9_-]+", self.round_id):
            raise ValueError("round_id must be a safe filename component")
        if not self.allowed_columns or set(self.allowed_columns) - COLUMN_TYPES.keys():
            raise ValueError("brief contains missing or unknown allowed columns")
        if self.allowed_ops is not None and set(self.allowed_ops) - OPERATORS.keys():
            raise ValueError("unknown allowed operator")
        if self.target_horizon_s <= 0 or any(c.startswith("fwd_") for c in self.library_factors):
            raise ValueError("invalid target horizon or library factor")

    @classmethod
    def from_json(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cls(gp_config=GPConfig(**data.pop("gp_config", {})), **data)

    def to_dict(self):
        data = asdict(self)
        if self.target_role == "predictive" and not self.parent_seeds and not self.failed_tombstones:
            for key in ("target_role", "parent_seeds", "failed_tombstones"):
                del data[key]
        return data


@dataclass
class GPResult:
    champions: list
    report: dict


def _report_value(value):
    """Apply the explore JSON convention to NaNs and overflowing diagnostics."""
    if isinstance(value, dict):
        return {k: _report_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_report_value(v) for v in value]
    if isinstance(value, float) and math.isinf(value):
        return None
    return sanitize_for_json(value)


def _parse_seed(expr, cols, ops, limits, target_type=ColType.DIR):
    if not isinstance(expr, str):
        raise ValueError("seed expression must be a string")
    node = parse_expression(expr, cols, **{"target_type": target_type, **limits})
    if any(n.op and n.op not in ops for _, n in walk(node)):
        raise ValueError("seed contains a disabled operator")
    return node


def _formula_key(expr):
    try:
        return canonical_key(parse_expression(expr, target_type=frozenset(ColType),
                                              max_depth=100, max_nodes=1000))
    except ValueError:
        return re.sub(r"\s+", "", expr)


def _quality_pass(metrics):
    return metrics["finite_frac"] >= 0.2 and metrics["active_frac"] >= 0.05


def _role_score(node, cache, panel, evaluator, config):
    metrics = _diagnostics(node, cache)
    metrics["fitness"] = None
    if _quality_pass(metrics):
        result = evaluator.evaluate(cache.evaluate(node), panel, cache.label, cache.horizon_s)
        penalty = config.lambda_corr * max(0, metrics["max_lib_corr"] - config.corr_threshold)
        fitness = result.qual_score - penalty - config.lambda_comp * node.size
        metrics.update(train_metrics_only(result.train_metrics))
        metrics.update(qual_score=result.qual_score, fitness=float(fitness) if np.isfinite(fitness) else None)
    return metrics


def _role_validation(node, cache, panel, evaluator, role, train):
    metrics = {**cache.ic_metrics(node), **cache.quality(node)}
    proxy = hasattr(evaluator, "allowed_train_dates")
    if not proxy:
        try:
            result = evaluator.evaluate(cache.evaluate(node), panel, cache.label, cache.horizon_s)
        except ValueError as exc:
            if "date" not in str(exc).lower():
                raise
            proxy = True
    if proxy:
        result = get_role_evaluator(role).evaluate(cache.evaluate(node), panel, cache.label, cache.horizon_s)
    metrics.update(train_metrics_only(result.train_metrics))
    metrics.update(qual_score=result.qual_score, proxy=proxy)
    base, value = train["qual_score"], result.qual_score
    if role == "predictive":
        consistent = train["mean_ic"] * metrics["mean_ic"] > 0
    elif role == "maker_fill_pred" and "raw_auc" in train and "raw_auc" in metrics:
        consistent = (train["raw_auc"] - 0.5) * (metrics["raw_auc"] - 0.5) > 0 and value > 0
    else:
        consistent = base > 0 and value > 0
    # Probe and proxy scores need not have comparable scales.
    retention = value / base if base and not proxy else None
    return metrics, bool(consistent and np.isfinite(value)), retention


def run_gp_search(cfg, dates, brief: SearchBrief, *, relay_epochs: int = 1,
                  relay_callback=None, extra_library_arrays=None, ledger: TrialLedger | None = None,
                  dev_audit: DevTestAuditLog | None = None,
                  role_evaluator: RoleEvaluator | None = None) -> GPResult:
    if relay_epochs < 1:
        raise ValueError("relay_epochs must be at least one")
    config = brief.gp_config
    rng = np.random.default_rng(config.seed)
    split = split_gp_dates(dates, holdout_days=config.holdout_days, embargo_days=config.embargo_days)
    cols = {k: COLUMN_TYPES[k] for k in brief.allowed_columns}
    ops = sorted(OPERATORS if brief.allowed_ops is None else brief.allowed_ops)
    limits = dict(max_depth=config.max_depth, max_nodes=config.max_nodes, max_cols=config.max_cols)
    target_type = allowed_root_types_for_role(brief.target_role)
    legacy = (brief.target_role == "predictive" and role_evaluator is None
              and not brief.parent_seeds and not brief.failed_tombstones)

    def load(days, library, **cache_options):
        factors = [*cols, *library]
        if role_evaluator is not None:
            factors.extend(["spread_bps", "bid1_qty", "ask1_qty", "depth_bid5", "depth_ask5"])
        panel = load_panel(cfg, days, factors=factors)
        if set(panel["date"].unique().to_list()) != set(days):
            raise ValueError("partition date mismatch")
        if role_evaluator is not None:
            panel = panel.sort("date", "instrument", "ts_ms")
        cache = PanelCache(panel, cols, library, brief.target_horizon_s, **cache_options)
        return cache, panel if role_evaluator is not None else None

    train, train_panel = load(split.inner_train, brief.library_factors, extra_library_arrays=extra_library_arrays)
    dead = {_formula_key(expr) for expr in brief.failed_tombstones}
    tombstone_skips = []
    lineage_map: dict[str, set[str]] = {}
    injected_parents = []
    rejected_seeds = []
    seeds = []
    size = config.population_size
    proposals = [(p["expression"], p["parent_id"]) for p in brief.parent_seeds]
    proposals.extend((expr, None) for expr in brief.seed_expressions)
    for expr, parent_id in proposals:
        if dead and isinstance(expr, str) and _formula_key(expr) in dead:
            tombstone_skips.append(expr)
            continue
        try:
            node = _parse_seed(expr, cols, ops, limits, target_type)
            if node not in seeds:
                seeds.append(node)
            if parent_id and node in seeds[:size]:
                lineage_map.setdefault(canonical_key(node), set()).add(parent_id)
                injected_parents.append(dict(parent_id=parent_id, expression=expr))
        except ValueError as exc:
            rejection = dict(expression=expr, reason=str(exc))
            if parent_id:
                rejection["parent_id"] = parent_id
            rejected_seeds.append(rejection)

    def inherit(child, *parents):
        if brief.parent_seeds and child not in parents:
            ids = set().union(*(lineage_map.get(canonical_key(p), ()) for p in parents))
            if ids:
                lineage_map.setdefault(canonical_key(child), set()).update(ids)
        return child

    def mutate(n):
        return inherit(mutate_tree(rng, n, cols, ops, target_type=target_type, **limits), n)

    def generate():
        return random_tree(rng, target_type, cols, ops, **limits)

    population = seeds[:size]
    if seeds:
        population.extend(mutate(seeds[i % len(seeds)]) for i in range(min(size - len(population),
                                                                           int(size * config.max_seed_frac))))
    population.extend(generate() for _ in range(size - len(population)))
    archive, nodes_by_key, vectors = {}, {}, {}
    use_map = config.fitness_mode == "map" and role_evaluator is None
    scorer = score_vector if use_map else score
    trial_rows = _sample(np.flatnonzero(train.good), 2048)
    history = []
    relay_active = relay_epochs > 1 and relay_callback is not None
    epochs = min(relay_epochs, config.generations)
    boundaries = {math.ceil(i * config.generations / epochs): i for i in range(1, epochs)} if relay_active else {}
    relay_history = []
    for generation in range(config.generations):
        for n in population:
            key = canonical_key(n)
            if key not in archive:
                nodes_by_key[key] = n
                if key in dead:
                    archive[key] = dict(fitness=None, reward_vec=None)
                elif role_evaluator is not None:
                    archive[key] = _role_score(n, train, train_panel, role_evaluator, config)
                else:
                    archive[key] = scorer(n, train, config)
                if archive[key]["fitness"] is not None:
                    vectors[key] = train.evaluate(n)[trial_rows]

        if use_map:
            valid = [e for e in archive.values() if e["reward_vec"] is not None]
            rewards = np.asarray([e["reward_vec"] for e in valid], dtype=float).reshape(-1, 5)
            lam = solve_map_lambda(rewards, np.asarray(config.value_palette))
            for entry, value in zip(valid, rewards @ lam):
                entry["fitness"] = float(value)

        def fitness(n):
            value = archive[canonical_key(n)]["fitness"]
            return value if value is not None else -math.inf

        ranked = sorted(population, key=fitness, reverse=True)
        unique_population = len({canonical_key(n) for n in population})
        history.append(dict(generation=generation, best_fitness=archive[canonical_key(ranked[0])]["fitness"],
                            unique_population=unique_population))
        if use_map:
            history[-1].update(lambda_star=lam.tolist(),
                               mean_reward_vec=rewards.mean(axis=0).tolist() if len(rewards) else None)
        if generation + 1 == config.generations:
            break

        def tournament():
            return max((population[i] for i in rng.integers(len(population), size=config.tournament_k)),
                       key=fitness)

        next_gen = ranked[:config.elitism]
        if generation + 1 in boundaries:
            metrics = ("fitness", "mean_ic", "icir", "max_lib_corr", "ac1")
            if role_evaluator is not None:
                metrics += ("qual_score",)
            top = [dict(expression=to_expr_str(n), **{k: archive[canonical_key(n)].get(k) for k in metrics})
                   for n in list(dict.fromkeys(ranked))[:5]]
            summary = _report_value(dict(epoch=boundaries[generation + 1], generation=generation + 1,
                total_generations=config.generations, best_fitness=top[0]["fitness"],
                unique_ratio=unique_population / size, top_expressions=top))
            if use_map:
                summary.update(lambda_star=lam.tolist(), bottleneck_dim=MAP_REWARD_DIMS[int(np.argmax(lam))])
            if dead:
                summary["failed_tombstones"] = brief.failed_tombstones[:20]
            injected, rejected, skipped = [], [], []
            for expr in relay_callback(summary) or ():
                if dead and isinstance(expr, str) and _formula_key(expr) in dead:
                    skipped.append(expr)
                    continue
                try:
                    node = _parse_seed(expr, cols, ops, limits, target_type)
                except ValueError as exc:
                    rejected.append(dict(expression=expr, reason=str(exc)))
                    continue
                if not legacy and (canonical_key(node) in archive or
                                   any(canonical_key(n) == canonical_key(node) for n in injected)):
                    continue
                if len(injected) < max(1, size // 5) and node not in next_gen and node not in injected:
                    injected.append(node)
            if injected:
                # Reserve offspring slots and exclude the displaced worst parents.
                population = ranked[:max(1, size - len(injected))]
                next_gen = next_gen[:size - len(injected)] + injected
            relay_history.append(dict(**summary, injected=[to_expr_str(n) for n in injected],
                                      rejected=rejected))
            if not legacy:
                relay_history[-1]["deduped_tombstones"] = skipped
                tombstone_skips.extend(skipped)
        while len(next_gen) < size:
            parent = tournament()
            draw = rng.random()
            if draw < config.crossover_rate:
                partner = tournament()
                child = crossover_trees(rng, parent, partner, target_type=target_type, **limits)
                parent = inherit(child, parent, partner)
            elif draw < config.crossover_rate + config.mutation_rate:
                parent = mutate(parent)
            next_gen.append(parent)
        population = next_gen

    trials = estimate_effective_trials(vectors)
    trials["gp_raw_evals"] = size * config.generations
    active_ledger = ledger
    if active_ledger is None and getattr(cfg, "reports_dir", None) is not None:
        active_ledger = TrialLedger(cfg.reports_dir / "trial_ledger.jsonl")
    if active_ledger is not None:
        active_ledger.log(
            factor=f"gp:{brief.round_id}", horizon_s=brief.target_horizon_s,
            params=dict(round_id=brief.round_id, theme=brief.theme, fitness_mode=config.fitness_mode,
                        population_size=size, generations=config.generations, seed=config.seed),
            stage="explore_gp_search", metrics=dict(distinct_evaluated=len(archive), **trials),
            n_trials_weight=max(1, len(archive)),
        )
    del train, train_panel
    val, val_panel = load(split.inner_val, [])
    ranked = sorted((n for n in archive if archive[n]["fitness"] is not None),
                    key=lambda n: -archive[n]["fitness"])
    diagnostics, eligible = [], []
    for key in ranked[:min(30, size)]:
        n = nodes_by_key[key]
        if role_evaluator is None:
            result = {**val.ic_metrics(n), **val.quality(n)}
            base = archive[key]["mean_ic"]
            ic = result["mean_ic"]
            retention = abs(ic / base) if base else math.nan
            consistent = bool(base * ic > 0)
            quality = _quality_pass(result)
            retained = bool(retention >= 0.5)
            robust = plateau_check(n, val, brief.target_horizon_s) if quality and consistent and retained else None
        else:
            result, consistent, retention = _role_validation(
                n, val, val_panel, role_evaluator, brief.target_role, archive[key])
            quality = _quality_pass(result)
            # No IC plateau or retention threshold was applied to role scores.
            retained = robust = None
        row = dict(expression=to_expr_str(n), fitness=archive[key]["fitness"], train=archive[key],
                   validation=result, sign_consistent=consistent, retention=retention,
                   retention_pass=retained, quality_pass=quality, plateau_pass=robust)
        if brief.parent_seeds:
            row["lineage_parent_ids"] = sorted(lineage_map.get(key, ()))
        diagnostics.append(row)
        if robust or (role_evaluator is not None and quality and consistent):
            eligible.append(dict(node=n, **row))

    active_audit = dev_audit
    if active_audit is None and getattr(cfg, "out_root", None) is not None:
        active_audit = DevTestAuditLog.for_config(cfg)
    if active_audit is not None:
        active_audit.record_touch(
            caller="run_gp_search", identifier=brief.round_id, horizon_s=brief.target_horizon_s,
            val_dates=split.inner_val, n_candidates_evaluated=len(diagnostics),
            metadata=dict(distinct_evaluated=len(archive), n_eligible=len(eligible), fitness_mode=config.fitness_mode),
        )
    selected = cluster_dedup(eligible, val, top_k=config.top_k)
    champions = [c.pop("node") for c in selected]
    report = dict(brief=brief.to_dict(), split=asdict(split), generations=history,
                  rejected_seeds=rejected_seeds, validation_candidates=diagnostics,
                  champions=selected, distinct_evaluated=len(archive), **trials)
    if brief.parent_seeds:
        report["parent_seeds_injected"] = injected_parents
    if not legacy:
        report["tombstone_skips"] = tombstone_skips
    if use_map:
        report["final_lambda_star"] = history[-1]["lambda_star"]
    if relay_active:
        report["relay_history"] = relay_history
    return GPResult(champions, _report_value(report))

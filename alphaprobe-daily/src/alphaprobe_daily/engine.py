"""Genetic search with a one-way boundary between evolution and validation."""
from dataclasses import dataclass, field
import random
import numpy as np

from .ast_node import (canonical_key, crossover_trees, mutate_tree, parse_expression, random_tree,
                       to_expr_str, validate, walk, window_neighbors)
from .memory import compute_pool_spectral_health
from .metrics import evaluate_daily_factor, neutralize_values, spearman
from .operators import OPERATORS
from .splits import assert_not_holdout, TRAIN_START, TRAIN_END, VAL_START, VAL_END
from .types import DAILY_COLUMN_TYPES


@dataclass
class DailyGPConfig:
    population_size: int = 24
    generations: int = 4
    tournament_k: int = 3
    elitism: int = 3
    crossover_rate: float = .45
    mutation_rate: float = .45
    max_depth: int = 4
    max_nodes: int = 12
    max_cols: int = 4
    top_k_champions: int = 5
    horizon_d: int = 5
    portfolio_top_k: int = 50
    cost_bps_oneway: float = 15.
    seed: int = 42
    lambda_corr: float = 1.5
    corr_threshold: float = .55
    lambda_comp: float = .02
    min_val_ic_retention: float = .40
    require_positive_mono: bool = True
    require_positive_net_excess: bool = False
    neutralize_mode: str = "none"


@dataclass
class DailySearchBrief:
    round_id: int
    theme: str
    allowed_columns: list[str]
    horizon_d: int = 5
    allowed_ops: list[str] | None = None
    seed_expressions: list[str] = field(default_factory=list)
    parent_seeds: list[str] = field(default_factory=list)
    failed_tombstones: list[str] = field(default_factory=list)
    gp_config: DailyGPConfig = field(default_factory=DailyGPConfig)


def check_splits(train, val):
    for panel in (train, val):
        assert_not_holdout(panel.dates)
    for panel, start, end in ((train, TRAIN_START, TRAIN_END), (val, VAL_START, VAL_END)):
        if any(d > end or (active and d < start) for d, active in zip(panel.dates, panel.eval_row_mask)):
            raise ValueError(f"Evaluation dates outside {start} through {end}")


def behavior_vector(values, panel, sample_size=4096):
    """Same evenly spaced date-stock coordinates for every train factor."""
    rows = np.flatnonzero(panel.eval_row_mask)
    width = len(panel.instruments)
    n = width * len(rows)
    pos = np.linspace(0, n-1, min(n, sample_size), dtype=int)
    idx = rows[pos // width], pos % width
    return np.where(panel.tradable_mask[idx], values[idx], np.nan)


def estimate_effective_trials(vectors):
    return compute_pool_spectral_health(vectors)["effective_trials"]


def _number(v):
    return float(v) if np.isfinite(v) else 0.


def _similarity(x, y):
    return abs(_number(spearman(x, y)))


def cluster_dedup(candidates, vectors, top_k=5, threshold=.8):
    kept = []
    for row in candidates:
        if len(kept) >= top_k:
            break
        if all(_similarity(vectors[row["canonical_key"]], vectors[k["canonical_key"]]) < threshold
               for k in kept):
            kept.append(row)
    return kept


def _evolve(panel, brief, library, scoring):
    cfg = brief.gp_config
    rng = random.Random(cfg.seed)
    limits = dict(max_depth=cfg.max_depth, max_nodes=cfg.max_nodes, max_cols=cfg.max_cols)
    columns = [c for c in brief.allowed_columns if c in DAILY_COLUMN_TYPES and c in panel.data]
    ops = list(OPERATORS) if brief.allowed_ops is None else list(brief.allowed_ops)
    if not columns or not set(ops) <= OPERATORS.keys() or min(cfg.population_size, cfg.generations) < 1:
        raise ValueError("Bad search space or population settings")
    banned = set(brief.failed_tombstones)
    for expr in brief.failed_tombstones:
        try:
            banned.add(canonical_key(parse_expression(expr)))
        except ValueError:
            pass
    population, records, vectors = {}, {}, {}

    def admit(pool, node):
        if len(pool) >= cfg.population_size:
            return
        validate(node, **limits)
        if any((n.col and n.col not in columns) or (n.op and n.op not in ops) for n in walk(node)):
            return
        key = canonical_key(node)
        if key not in banned:
            pool[key] = node

    for expr in [*brief.seed_expressions, *brief.parent_seeds]:
        try:
            admit(population, parse_expression(expr))
        except ValueError:
            continue

    def fill(pool):
        for _ in range(cfg.population_size * 8):
            if len(pool) >= cfg.population_size:
                break
            try:
                admit(pool, random_tree(rng, columns, ops, **limits))
            except ValueError:
                break

    fill(population)
    for generation in range(cfg.generations):
        for key, node in population.items():
            if key in records:
                continue
            x = neutralize_values(panel.evaluate(node), panel, cfg.neutralize_mode)
            m = evaluate_daily_factor(x, panel, **scoring)
            vec = behavior_vector(x, panel)
            vectors[key] = vec
            rho = max((_similarity(vec, v) for v in library), default=0.)
            weight = .35 if cfg.require_positive_net_excess else .25
            score = (abs(_number(m["icir"])) + weight * max(0., _number(m["topk_net_sharpe"]))
                     - cfg.lambda_corr * max(0., rho - cfg.corr_threshold)
                     - cfg.lambda_comp * len(list(walk(node))))
            if cfg.require_positive_net_excess and m["topk_net_excess_ann"] <= 0:
                score -= .10
            records[key] = dict(expression=to_expr_str(node), canonical_key=key,
                                train_qual_score=score, train_direction=m["direction"],
                                train_metrics=m, library_corr=rho)

        def fitness(k):
            return records[k]["train_qual_score"]

        if generation + 1 == cfg.generations or not population:
            break
        ranked = sorted(population, key=fitness, reverse=True)

        def tournament():
            return population[max(rng.choices(ranked, k=cfg.tournament_k), key=fitness)]

        new = {k: population[k] for k in ranked[:cfg.elitism]}
        for _ in range(cfg.population_size * 3):
            if len(new) >= cfg.population_size:
                break
            node = tournament()
            if rng.random() < cfg.crossover_rate:
                node = crossover_trees(node, tournament(), rng, **limits)
            if rng.random() < cfg.mutation_rate:
                node = mutate_tree(node, rng, columns, ops, **limits)
            admit(new, node)
        fill(new)
        population = new
    ordered = sorted(records.values(), key=lambda r: r["train_qual_score"], reverse=True)
    return ordered, estimate_effective_trials(vectors)


def _quality(m):
    return m["finite_frac"] >= .5 and m["active_frac"] >= .2 and m["n_days"] > 0


def run_daily_gp_search(train_panel, val_panel, brief, *, library_vectors=None):
    check_splits(train_panel, val_panel)
    cfg = brief.gp_config
    scoring = dict(horizon_d=brief.horizon_d, top_k=cfg.portfolio_top_k,
                   cost_bps_oneway=cfg.cost_bps_oneway)
    library = library_vectors.values() if isinstance(library_vectors, dict) else library_vectors
    ordered, trials = _evolve(train_panel, brief, [] if library is None else list(library), scoring)
    shortlisted = ordered[:min(25, cfg.population_size)]
    checked, accepted, vectors, cache = [], [], {}, {}

    def frozen(node, sign):
        key = canonical_key(node), sign
        if key not in cache:
            cache[key] = evaluate_daily_factor(val_panel.evaluate(node), val_panel,
                                                direction=sign, neutralize_mode=cfg.neutralize_mode,
                                                **scoring)
        return cache[key]

    for row in shortlisted:
        sign = row["train_direction"]
        node = parse_expression(row["expression"])
        val = frozen(node, sign)
        train = row["train_metrics"]
        base, denom = val["signed_mean_ic"], abs(train["raw_mean_ic"])
        neighbors = {to_expr_str(n): frozen(n, sign)["signed_mean_ic"] for n in window_neighbors(node)}
        gates = dict(quality_pass=_quality(train) and _quality(val),
                     sign_consistent=base > 0,
                     retention_pass=denom > 0 and base / denom >= cfg.min_val_ic_retention,
                     mono_pass=not cfg.require_positive_mono or val["mono_5"] > 0,
                     net_pass=not cfg.require_positive_net_excess or val["topk_net_excess_ann"] > 0,
                     plateau_pass=all(v > 0 and v >= .6 * base for v in neighbors.values()))
        result = dict(row, val_metrics=val, **gates, plateau_ics=neighbors, passed=all(gates.values()))
        checked.append(result)
        if result["passed"]:
            accepted.append(result)
            mask = val_panel.tradable_mask & val_panel.eval_row_mask[:, None]
            vectors[row["canonical_key"]] = neutralize_values(
                val_panel.evaluate(node), val_panel, cfg.neutralize_mode)[mask]
    champions = cluster_dedup(accepted, vectors, cfg.top_k_champions)
    return dict(round_id=brief.round_id, theme=brief.theme, n_evaluated=len(ordered),
                effective_trials=trials, candidates=checked, champions=champions,
                train_leaders=[r for r in shortlisted if _quality(r["train_metrics"])][:cfg.top_k_champions],
                failed_tombstones=[r["canonical_key"] for r in ordered if not _quality(r["train_metrics"])])

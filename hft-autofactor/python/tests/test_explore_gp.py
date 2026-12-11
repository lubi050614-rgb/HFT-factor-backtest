"""Exercise the GP through the same registration, grouping and audit gates as real specs."""
from dataclasses import asdict, replace
import json

import numpy as np
import polars as pl
import pytest
import yaml

from hft_autofactor.eval.ic import spearman
from hft_autofactor.explore.cli import main
from hft_autofactor.explore.causality import panel_prefix_check
from hft_autofactor.explore.complexity import NON_DIRECTIONAL_COLUMNS, audit_spec_complexity
from hft_autofactor.explore.gp import GPConfig, SearchBrief, run_gp_search
from hft_autofactor.explore.gp.ast_node import (compile_to_prototype_source, crossover_trees,
    canonical_key, mutate_tree, parse_expression, random_tree, to_expr_str, validate, walk)
from hft_autofactor.explore.gp.fitness import (PanelCache, cluster_dedup, estimate_effective_trials,
                                               plateau_check, score, solve_map_lambda, split_gp_dates)
from hft_autofactor.explore.gp.operators import OPERATORS
from hft_autofactor.explore.gp.types import ALLOWED_WINDOWS, COLUMN_TYPES, ColType
from hft_autofactor.explore.registry import load_prototype_spec


EXPRESSIONS = [
    "ts_log_ret(mid_px, 5)", "ts_range_pos(mid_px, 5)", "ts_zscore(mid_px, 5)",
    "ts_mean(oir, 5)", "ts_delta(rv_60s, 5)", "ts_ema_diff(oir, 5, 10)",
    "ts_rank(rv_60s, 5)", "tanh_clip(oir)", "signed_log1p(ts_delta(rv_60s, 5))",
    "mul_mag(oir, pos_part(wdi))", "mul_mag(oir, neg_part(wdi))", "sub_z(oir, wdi, 5)",
    "mul_mag(oir, rv_60s)", "div_mag(oir, rv_60s)", "gate_high(oir, rv_60s, 5)",
    "ts_corr(oir, wdi, 5)",
    "imbalance(rv_60s, depth_bid5)", "log_ratio(rv_60s, depth_bid5)",
    "mul_mag(oir, sub_mag(rv_60s, depth_bid5))", "px_log_ratio(mid_px, open_px)",
    "gate_low(oir, rv_60s, 5)", "soft_gate(oir, rv_60s, 5)", "add_z(oir, wdi, 5)",
    "agree_gate(oir, wdi)", "ts_pos_frac(oir, 5)", "ts_decay_lin(oir, 5)",
]
COLS = ["mid_px", "oir", "wdi", "rv_60s", "depth_bid5", "open_px"]


def make_day(day, seed, rows=120):
    rng = np.random.default_rng(seed)
    groups = []
    for inst in ("a", "b"):
        oir, wdi = rng.normal(size=(2, rows))
        mag = rng.integers(0, 10, rows).astype(float)
        mid = 10 + rng.normal(0, 0.01, rows)
        mag[15:23] = 2
        mid[15:23] = 4
        mid[30] = -1
        mag[30] = -1
        for values in (oir, mid, mag):
            values[35] = np.nan
            values[45] = np.inf
        clean_mag = np.where(np.isfinite(mag), mag, np.nan)
        median = np.full(rows, np.nan)
        median[4:] = np.median(np.lib.stride_tricks.sliding_window_view(clean_mag, 5), axis=1)
        signal = np.where(np.isfinite(median) & np.isfinite(oir), np.where(mag > median, oir, 0), np.nan)
        label = signal + rng.normal(0, 0.12, rows)
        groups.append(pl.DataFrame(dict(date=[day] * rows, instrument=[inst] * rows,
            ts_ms=np.arange(rows) * 3000, oir=oir, wdi=wdi, rv_60s=mag, mid_px=mid,
            depth_bid5=np.arange(rows) % 7, open_px=np.full(rows, 10.),
            fwd_mid_ret_60s=label, flags=np.arange(rows) % 29 == 0)))
    return pl.concat(groups)


@pytest.fixture(scope="module")
def panel():
    return pl.concat([make_day(str(i), i, 60) for i in (1, 2)]).reverse()


@pytest.mark.parametrize("expr", EXPRESSIONS)
def test_compiled_operator_contract(expr, panel, tmp_path):
    node = parse_expression(expr)
    assert parse_expression(to_expr_str(node)) == node
    source = compile_to_prototype_source(node, name="gp_check", mechanism="fixture", inspiration=expr)
    path = tmp_path / "spec.py"
    path.write_text(source, encoding="utf-8")
    audit = audit_spec_complexity(path)
    assert audit["passed"] and audit["cols"] == sorted(node.columns)
    prototype = load_prototype_spec(path)
    assert prototype.info_set == ", ".join(sorted(node.columns))
    cache = PanelCache(panel, COLS, [], 60)
    actual = np.concatenate([prototype.compute(part).to_numpy()
                             for part in panel.sort("date", "instrument", "ts_ms").partition_by(
                                 ["date", "instrument"], maintain_order=True)])
    np.testing.assert_allclose(actual, cache.evaluate(node), rtol=1e-6, atol=1e-9)
    check = panel_prefix_check(panel, prototype)
    assert check.passed, [d.first_diff for d in check.diffs]


def test_type_catalog_and_operator_coverage():
    tested = {n.op for expr in EXPRESSIONS for _, n in walk(parse_expression(expr)) if n.op}
    assert tested == OPERATORS.keys()
    assert len(tested) == 26
    assert all(COLUMN_TYPES[k] is ColType.MAG for k in NON_DIRECTIONAL_COLUMNS)


@pytest.mark.parametrize("expr", ["mid_px", "rv_60s", "signed_log1p(rv_60s)", "fake(oir)",
    "ts_mean(oir, 3)", "ts_mean(oir, 5)tail", "ts_mean(oir,,5)", "ts_zscore(ts_zscore(oir, 5), 5)",
    "tanh_clip(tanh_clip(oir))", "ts_ema_diff(oir, 10, 5)", "ts_ema_diff(oir, 5, 5)",
    "gate_high(sub_z(mul_mag(oir, rv_60s), mul_mag(wdi, depth_bid5), 5), rv_300s, 5)"])
def test_invalid_tree(expr):
    with pytest.raises(ValueError):
        parse_expression(expr)


@pytest.mark.parametrize("expr", [
    "imbalance(rv_60s, rv_60s)", "log_ratio(rv_60s, rv_60s)",
    "mul_mag(oir, sub_mag(rv_60s, rv_60s))", "px_log_ratio(mid_px, mid_px)",
    "sub_z(oir, oir, 5)", "add_z(oir, oir, 5)", "ts_corr(oir, oir, 5)",
    "agree_gate(ts_mean(wdi, 5), ts_mean(wdi, 5))"])
def test_identical_children(expr):
    with pytest.raises(ValueError, match="distinct operands"):
        parse_expression(expr)


def test_generation_with_limited_operands():
    rng = np.random.default_rng(3)
    for _ in range(20):
        tree = random_tree(rng, ColType.DIR, ["mid_px"], ["px_log_ratio", "ts_log_ret"])
        assert tree.op == "ts_log_ret"
        tree = random_tree(rng, ColType.DIR, ["mid_px", "open_px"], ["px_log_ratio"])
        assert tree.children[0] != tree.children[1]


def test_400_row_windows(tmp_path):
    x = np.arange(410, dtype=float) - 200
    x[402] = np.inf
    rows = np.lib.stride_tricks.sliding_window_view(x[:402], 400)
    weights = np.arange(1, 401)
    for op, expected in [("ts_pos_frac", (rows > 0).mean(axis=1) - .5),
                         ("ts_decay_lin", rows @ weights / weights.sum())]:
        node = parse_expression(f"{op}(oir, 400)")
        path = tmp_path / f"{op}.py"
        path.write_text(compile_to_prototype_source(node, name=op, mechanism="test", inspiration=op))
        result = load_prototype_spec(path).compute(pl.DataFrame({"oir": x})).to_numpy()
        want = np.r_[np.full(399, np.nan), expected, np.full(8, np.nan)]
        np.testing.assert_allclose(result, want)
        np.testing.assert_allclose(OPERATORS[op].eval_np(x, 400), want)


def test_genetics_obey_limits():
    rng = np.random.default_rng(37)
    cols = ["oir", "rv_60s", "mid_px"]
    for _ in range(60):
        parent = random_tree(rng, ColType.DIR, cols, None, 3, 8, 2)
        mutant = mutate_tree(rng, parent, cols, None, 3, 8, 2)
        child = crossover_trees(rng, parent, mutant, 3, 8, 2)
        for n in (parent, mutant, child):
            assert validate(n, 3, 8, 2).columns <= set(cols)
    with pytest.raises(ValueError):
        random_tree(rng, ColType.DIR, ["mid_px"], [], 4, 12, 4)


def test_window_semantics():
    x = np.array([0., 1, 1, 2, 1, np.nan])
    rank = OPERATORS["ts_rank"].eval_np(x, 5)
    np.testing.assert_equal(rank, [np.nan] * 4 + [0., np.nan])
    for name in ("ts_zscore", "ts_range_pos"):
        assert np.isnan(OPERATORS[name].eval_np(np.ones(10), 5)).all()
    assert np.isnan(OPERATORS["ts_corr"].eval_np(x, np.zeros_like(x), 5)).all()
    for w in ALLOWED_WINDOWS:
        assert np.isnan(OPERATORS["ts_log_ret"].eval_np(x[:3], w)).all()


def test_split_embargo():
    dates = list(range(12))
    split = split_gp_dates(dates[::-1] + dates, holdout_days=2)
    parts = list(asdict(split).values())
    assert [d for part in parts for d in part] == dates
    assert len(split.embargo_train_val) == len(split.embargo_val_test) == 1
    assert split.holdout == (10, 11)
    assert split_gp_dates(dates, embargo_days=0).holdout == ()
    with pytest.raises(ValueError, match="insufficient"):
        split_gp_dates(dates[:4])


def test_trials_clustering_and_fitness(panel):
    x = np.arange(40, dtype=float)
    trials = estimate_effective_trials([("a", x), ("b", -x), ("a", x)])
    assert trials == pytest.approx(dict(gp_raw_evals=3, gp_unique_evals=2, gp_effective_trials=1))
    cache = PanelCache(panel, COLS, ["oir"], 60)
    n = parse_expression("oir")
    assert plateau_check(n, cache, 60)
    stats = score(n, cache, GPConfig())
    assert stats["max_lib_corr"] == pytest.approx(1)
    assert stats["n_obs"] == 4
    direct = panel.filter(pl.col("flags").not_())
    ics = [spearman(part["oir"].to_numpy(), part["fwd_mid_ret_60s"].to_numpy())
           for part in direct.partition_by(["date", "instrument"])]
    assert stats["mean_ic"] == pytest.approx(np.mean(ics))
    winner = dict(node=n, fitness=3)
    assert cluster_dedup([dict(node=parse_expression("tanh_clip(oir)"), fitness=2), winner],
                         cache) == [winner]


def test_subexpression_cache_and_perturbations(panel):
    cache = PanelCache(panel, COLS, [], 60)
    child = parse_expression("ts_mean(oir, 5)")
    first = cache.evaluate(child)
    cache.evaluate(parse_expression("sub_z(ts_mean(oir, 5), wdi, 10)"))
    assert cache.evaluate(child) is first
    assert len(cache.memo) == 2
    # A 100-row perturbation has no validation IC in a 60-row group.
    assert not plateau_check(parse_expression("ts_mean(oir, 40)"), cache, 60)
    sparse = score(parse_expression("ts_mean(oir, 100)"), cache, GPConfig())
    assert sparse["finite_frac"] == 0 and sparse["fitness"] is None

    independent = [np.array([1., -1, 1, -1]), np.array([1., 1, -1, -1])]
    assert estimate_effective_trials(independent)["gp_effective_trials"] == pytest.approx(2)


def test_search_determinism_and_cli(tmp_path, small_cfg):
    dates = [f"202601{i:02d}" for i in range(1, 13)]
    split = split_gp_dates(dates, holdout_days=2)
    # Only the two permitted partitions exist. Reading any other date fails the test.
    for i, d in enumerate((*split.inner_train, *split.inner_val)):
        path = small_cfg.parquet_path(d)
        path.parent.mkdir(parents=True)
        make_day(d, i + 100).write_parquet(path)
    planted = "gate_high(oir, rv_60s, 5)"
    brief = SearchBrief("synthetic", "liquidity-conditioned flow", ["oir", "rv_60s"],
                        target_horizon_s=60, allowed_ops=["gate_high", "ts_delta", "tanh_clip"],
                        seed_expressions=[planted, "ts_mean(oir, 5)"], library_factors=["wdi"],
                        gp_config=GPConfig(population_size=18, generations=4, elitism=2,
                                           holdout_days=2, top_k=3))
    result = run_gp_search(small_cfg, dates, brief)
    again = run_gp_search(small_cfg, dates, brief)
    assert again.report == result.report
    assert result.champions == again.champions
    planted_row = next(c for c in result.report["validation_candidates"] if c["expression"] == planted)
    assert planted_row["plateau_pass"] and planted_row["retention_pass"]
    validation = PanelCache(make_day(split.inner_val[0], 100 + len(split.inner_train)), COLS, [], 60)
    assert spearman(validation.evaluate(result.champions[0]),
                    validation.evaluate(parse_expression(planted))) == pytest.approx(1.0)
    unseeded = replace(brief, seed_expressions=[], allowed_ops=["gate_high"],
                       gp_config=replace(brief.gp_config, max_depth=2, population_size=40))
    discovery = run_gp_search(small_cfg, dates, unseeded)
    assert any(c["expression"] == planted and c["plateau_pass"]
               for c in discovery.report["validation_candidates"])
    winner = discovery.report["champions"][0]
    assert winner["expression"].startswith("gate_high(")
    assert winner["validation"]["mean_ic"] >= 0.5 * winner["train"]["mean_ic"] > 0
    assert result.report["rejected_seeds"]
    assert result.report["gp_raw_evals"] == 72
    assert 1 <= result.report["gp_effective_trials"] <= result.report["gp_unique_evals"]
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(dict(out_root=str(small_cfg.out_root))), encoding="utf-8")
    path = tmp_path / "brief.json"
    data = asdict(brief)
    data["gp_config"]["holdout_days"] = 0
    path.write_text(json.dumps(data), encoding="utf-8")
    out = tmp_path / "report.json"
    emit = tmp_path / "specs"
    assert main(["gp-search", "--config", str(config), "--dates", ",".join(dates),
                 "--brief", str(path), "--out", str(out), "--emit-dir", str(emit),
                 "--holdout-days", "2"]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["split"]["holdout"] == dates[-2:]
    assert report["gp_effective_trials"] == result.report["gp_effective_trials"]
    files = sorted(emit.glob("*.py"))
    assert len(files) == len(result.champions)
    for i, spec in enumerate(files, 1):
        assert spec.stem == f"synthetic_cand_{i}"
        assert load_prototype_spec(spec).name == spec.stem
        assert audit_spec_complexity(spec)["passed"]

    brief.gp_config = replace(brief.gp_config, fitness_mode="map")
    mapped = run_gp_search(small_cfg, dates, brief)
    assert mapped == run_gp_search(small_cfg, dates, brief)
    assert all(len(g["lambda_star"]) == len(g["mean_reward_vec"]) == 5
               for g in mapped.report["generations"])
    assert mapped.report["final_lambda_star"] == mapped.report["generations"][-1]["lambda_star"]
    assert main(["gp-search", "--config", str(config), "--dates", ",".join(dates),
                 "--brief", str(path), "--out", str(out), "--holdout-days", "2",
                 "--fitness-mode", "map"]) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == mapped.report

    symmetric = replace(brief, allowed_columns=["oir", "wdi"], allowed_ops=["add_z"],
                        seed_expressions=["add_z(oir, wdi, 5)", "add_z(wdi, oir, 5)"],
                        gp_config=replace(brief.gp_config, population_size=2, generations=1))
    assert run_gp_search(small_cfg, dates, symmetric).report["distinct_evaluated"] == 1


@pytest.mark.parametrize("op,window,symmetric", [
    ("add_z", ", 5", True), ("ts_corr", ", 5", True),
    ("sub_z", ", 5", False), ("agree_gate", "", False)])
def test_canonical_key(panel, op, window, symmetric):
    left = parse_expression(f"{op}(oir, wdi{window})")
    right = parse_expression(f"{op}(wdi, oir{window})")
    assert (canonical_key(left) == canonical_key(right)) == symmetric
    cache = PanelCache(panel, COLS, [], 60)
    assert (cache.evaluate(left) is cache.evaluate(right)) == symmetric


def test_library_span(panel):
    rng = np.random.default_rng(31)
    raw = rng.normal(size=(panel.height, 4))
    basis, _ = np.linalg.qr(raw - raw.mean(axis=0))
    libs = ["a", "b", "c"]
    frame = panel.with_columns(pl.Series("oir", basis[:, :3].sum(axis=1)),
                               pl.Series("wdi", basis[:, 3]), pl.lit(0).alias("flags"),
                               *[pl.Series(name, basis[:, i]) for i, name in enumerate(libs)])
    cache = PanelCache(frame, COLS, libs, 60)
    assert cache.library_r2(cache.data["oir"]) == pytest.approx(1, abs=1e-5)
    assert score(parse_expression("oir"), cache, GPConfig())["max_lib_corr"] < 0.65
    assert cache.library_r2(cache.data["wdi"]) == pytest.approx(0, abs=1e-5)


def test_map_dual():
    rewards = np.tile([0.9, 0.1, 0.9, 0.9, 0.9], (8, 1))
    palette = np.full(5, 0.7)
    lam = solve_map_lambda(rewards, palette)
    assert np.isfinite(lam).all() and np.all(lam >= 0)
    assert lam[1] > max(np.delete(lam, 1))
    np.testing.assert_array_equal(solve_map_lambda(rewards[:1], palette), np.full(5, 0.2))


def test_rre_and_noise_pfs():
    rng = np.random.default_rng(9)
    inst = np.repeat(np.arange(6), 100)
    frame = pl.DataFrame(dict(date=["d"] * len(inst), instrument=inst,
                              ts_ms=np.tile(np.arange(100), 6), oir=inst,
                              fwd_mid_ret_60s=rng.normal(size=len(inst))))
    cache = PanelCache(frame, ["oir"], [], 60)
    assert cache.cs_idx.shape == (100, 6)
    assert cache.rre_stability(inst) == pytest.approx(1)
    assert cache.rre_stability(rng.normal(size=len(inst))) < 0.99
    smooth = rng.normal(size=len(inst))
    spiky = smooth.copy()
    spiky[::40] *= 100
    assert cache.noise_pfs(spiky, 19) < cache.noise_pfs(smooth, 19)


@pytest.mark.parametrize("kwargs", [
    {"fitness_mode": "other"}, {"value_palette": (0.5,) * 4},
    *[{"value_palette": (0.5,) * 4 + (x,)} for x in (0, 1.1, np.nan)],
    *[{"max_seed_frac": x} for x in (-0.1, 1.1, np.nan)]])
def test_map_config_validation(kwargs):
    with pytest.raises(ValueError):
        GPConfig(**kwargs)

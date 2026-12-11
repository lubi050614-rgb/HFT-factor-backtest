"""Compiler contracts run in the core env. Only real fits need Julia."""
from dataclasses import asdict, replace
import json

import numpy as np
import polars as pl
import pytest
import yaml

from hft_autofactor.eval.ic import spearman
from hft_autofactor.explore.causality import panel_prefix_check
from hft_autofactor.explore.cli import main
from hft_autofactor.explore.complexity import audit_spec_complexity
from hft_autofactor.explore.gp.ast_node import Node, parse_expression
from hft_autofactor.explore.gp.engine import GPConfig, SearchBrief
from hft_autofactor.explore.gp.fitness import PanelCache, split_gp_dates
from hft_autofactor.explore.gp.pysr_blend import PySRBlendConfig, evaluate_pysr_blend
from hft_autofactor.explore.gp.pysr_compiler import (
    compile_pysr_prototype, constant_plateau_check, eval_math_np, expand_template_equation,
    extract_constants, perturb_constants,
)
from hft_autofactor.explore.gp.pysr_env import (
    DEFAULT_JULIA_PKG_SERVER, DEFAULT_JULIA_PROJECT, configure_pysr_env, pysr_available,
)
from hft_autofactor.explore.gp.pysr_search import run_pysr_search
from hft_autofactor.explore.gp.pysr_loss import input_perturbation_pfs, orthogonal_residual_target, session_rank_target
from hft_autofactor.explore.gp.types import ColType
from hft_autofactor.explore.registry import load_prototype_spec


def day_panel(day, seed):
    rng = np.random.default_rng(seed)
    n = 360
    x, z, noise = rng.normal(size=(3, n))
    return pl.DataFrame(dict(date=[day] * n, instrument=np.repeat(["a", "b"], n // 2),
                             ts_ms=np.tile(np.arange(n // 2) * 3000, 2), oir=x, wdi=z,
                             rv_60s=np.abs(z), fwd_mid_ret_60s=x + .2 * noise))


def test_session_rank_target_invariance_and_mask():
    lab = "fwd_mid_ret_60s"
    days = np.tile([1, 1, 2, 2], 8)
    instruments = np.tile(["a", "b", "a", "b"], 8)
    raw = np.repeat([3., 1., 4., 4., np.nan, np.inf, -2., 8.], 4)
    scaled = np.where(days == 2, 100 * raw, raw)
    scaled[(days == 2) & (raw == 8)] = 1e6
    panel = pl.DataFrame({"date": days, "instrument": instruments, lab: scaled})
    mask = np.ones(len(raw), dtype=bool)
    mask[0] = False
    target = session_rank_target(panel, lab, mask=mask)
    assert target.dtype == np.float64 and target.flags.c_contiguous
    np.testing.assert_array_equal(target, session_rank_target(panel.with_columns(pl.Series(lab, raw)), lab, mask=mask))
    valid = mask & np.isfinite(scaled)
    np.testing.assert_array_equal(np.isnan(target), ~valid)
    for day in (1, 2):
        for instrument in ("a", "b"):
            rows = valid & (days == day) & (instruments == instrument)
            y = target[rows]
            assert y.mean() == pytest.approx(0, abs=1e-12)
            assert y.std() == pytest.approx(1)
            x = np.arange(len(y))  # Already in rank order.
            assert np.corrcoef(x, y)[0, 1] == pytest.approx(spearman(x, scaled[rows]))
    assert np.isnan(session_rank_target(panel.with_columns(pl.lit(1.).alias(lab)), lab)).all()
    with pytest.raises(ValueError, match="mask length"):
        session_rank_target(panel, lab, mask=mask[1:])
    with pytest.raises(ValueError, match="missing label"):
        session_rank_target(panel, "missing")


def test_template_and_constants():
    expr = expand_template_equation("w1 = 7.86 - abs(#1); w2 = 7.02 + #2",
                                    "w1(x, y) * a + w2(x, y) * b", dict(w1=["x", "y"], w2=["x", "y"]))
    assert expr == "(7.86 - abs(x)) * a + (7.02 + y) * b"
    assert extract_constants("x**2 - -2.5 + 0") == [-2.5, 0]
    assert extract_constants(perturb_constants("x**2 - -2.5 + 0", .8, 0)) == [-2., 0]
    assert constant_plateau_check("x + 1", lambda _: -.3)
    assert not constant_plateau_check("x + 1", lambda s: .3 if extract_constants(s) == [1] else -.3)
    assert not constant_plateau_check("x + 1", lambda s: .3 if extract_constants(s) == [1] else .12)
    assert constant_plateau_check("x", lambda _: pytest.fail("no constants"))


def test_env(monkeypatch):
    for key in ("JULIA_PKG_SERVER", "PYTHON_JULIAPKG_PROJECT"):
        monkeypatch.delenv(key, raising=False)
    assert configure_pysr_env() == {"JULIA_PKG_SERVER": DEFAULT_JULIA_PKG_SERVER,
                                    "PYTHON_JULIAPKG_PROJECT": str(DEFAULT_JULIA_PROJECT)}
    monkeypatch.setenv("JULIA_PKG_SERVER", "custom")
    assert configure_pysr_env()["JULIA_PKG_SERVER"] == "custom"
    assert configure_pysr_env(pkg_server="override")["JULIA_PKG_SERVER"] == "override"


@pytest.mark.parametrize("expr", ["slog1p(a - b) + tanh(pdiv(a, b)) * abs(-a)",
                                  "+exp(a) / sqrt(b) - log(b) + a**2"])
def test_compiler_contract(tmp_path, expr):
    atoms = dict(a=parse_expression("ts_decay_lin(oir, 5)"), b=Node(ColType.MAG, col="rv_60s"),
                 unused=parse_expression("wdi"))
    source = compile_pysr_prototype(expr, name="pysr_check", mechanism="test", inspiration=expr,
                                    atom_nodes=atoms)
    assert ".sign(" not in source
    path = tmp_path / "spec.py"
    path.write_text(source, encoding="utf-8")
    spec = load_prototype_spec(path)
    assert spec.info_set == "oir, rv_60s"
    assert audit_spec_complexity(path, max_cols=4)["passed"]
    panel = day_panel("20260101", 1)
    cache = PanelCache(panel, ["oir", "rv_60s", "wdi"], [], 60)
    expected = eval_math_np(expr, {k: cache.evaluate(v) for k, v in atoms.items()})
    actual = np.concatenate([spec.compute(p).to_numpy() for p in panel.partition_by("instrument")])
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    assert panel_prefix_check(panel, spec).passed


def test_block_icir_loss_properties():
    from hft_autofactor.explore.gp.pysr_loss import BLOCK_ICIR_LOSS_JULIA, block_icir_loss_np, fit_front

    assert "hft_block_icir_loss" in BLOCK_ICIR_LOSS_JULIA
    with pytest.raises(ValueError, match="unknown PySR loss_mode"):
        fit_front(None, None, [], seed=0, niterations=1, populations=1, population_size=4,
                  maxsize=4, max_train_rows=20, loss_mode="bad")

    y = np.array([-1., -1., 1., 1.])
    noise = np.array([-1., 1., -1., 1.])

    def loss(rs):
        pred = np.concatenate([r * y + np.sqrt(1 - r*r) * noise for r in rs])
        return block_icir_loss_np(pred, np.tile(y, len(rs)))

    stable = loss([.5] * 5)
    assert loss([.8] * 5) < stable < loss([.1, .3, .5, .7, .9])
    assert stable < loss([-.5, -.5, .5, .5, .5])
    assert block_icir_loss_np(np.ones(20), np.tile(y, 5)) == 1
    assert block_icir_loss_np(y, y) == pytest.approx(0)
    assert block_icir_loss_np(y * np.nan, y) == np.inf


def test_pysr_search_dual_library_r2_gate(small_cfg, monkeypatch):
    from hft_autofactor.explore.gp import pysr_search

    dates = [f"202601{i:02d}" for i in range(1, 13)]
    libs = ["lib_a", "lib_b", "lib_c"]
    for i, day in enumerate(dates):
        panel = day_panel(day, i)
        raw = np.random.default_rng(i).normal(size=(panel.height, 4))
        q, _ = np.linalg.qr(raw - raw.mean(axis=0))
        combo, orth = q[:, :3].sum(axis=1), q[:, 3]
        panel = panel.with_columns(*[pl.Series(k, v) for k, v in zip(libs, q.T)],
                                   pl.Series("oir", combo), pl.Series("wdi", orth),
                                   pl.Series("fwd_mid_ret_60s", combo + 2 * orth))
        path = small_cfg.parquet_path(day)
        path.parent.mkdir(parents=True)
        panel.write_parquet(path)

    def front(*args, **kwargs):
        assert kwargs["loss_mode"] == "block_icir"
        return [dict(equation=name, complexity=1) for name in ("oir", "wdi")]

    monkeypatch.setattr(pysr_search, "fit_front", front)
    brief = SearchBrief("test", "flow", ["oir", "wdi"], library_factors=libs, target_horizon_s=60)
    result = run_pysr_search(small_cfg, dates, brief, loss_mode="block_icir")
    combo, orth = result.report["validation_candidates"]
    assert result.report["loss_mode"] == "block_icir"
    assert combo["train"]["max_lib_corr"] < .80
    assert combo["train"]["library_r2"] == pytest.approx(1)
    assert not combo["library_pass"]
    assert orth["train"]["library_r2"] == pytest.approx(0)
    assert orth["library_pass"] and [c.expr_str for c in result.champions] == ["wdi"]
    for row in (combo, orth):
        for partition in ("train", "validation"):
            assert 0 <= row[partition]["lag1_retention"] <= 1


def test_pysr_blend_multiobjective_priority_and_dynamic_baseline(small_cfg, monkeypatch):
    from hft_autofactor.explore.gp import pysr_blend

    dates = [f"202601{i:02d}" for i in range(1, 17)]
    for i, day in enumerate(dates):
        rng = np.random.default_rng(i)
        persistent = np.linspace(-1, 1, 180)
        noisy = []
        for _ in range(2):
            # Swapping disjoint pairs gives both factors equal rank IC against their sum.
            a, b = rng.permutation(180).reshape(2, -1)
            shuffled = persistent.copy()
            shuffled[a], shuffled[b] = persistent[b], persistent[a]
            noisy.extend(shuffled)
        smooth = np.tile(persistent, 2)
        panel = day_panel(day, i).with_columns(pl.Series("oir", noisy), pl.Series("wdi", smooth),
                                              pl.Series("fwd_mid_ret_60s", smooth + noisy))
        path = small_cfg.parquet_path(day)
        path.parent.mkdir(parents=True)
        panel.write_parquet(path)

    def front(*args, **kwargs):
        assert kwargs["loss_mode"] == "block_icir"
        return [dict(equation="f1", complexity=7), dict(equation="f2", complexity=1)]

    monkeypatch.setattr(pysr_blend, "fit_front", front)
    cfg = PySRBlendConfig(horizon_s=60, loss_mode="block_icir", edge_warmup_rows=12, cs_top_k=1)
    report = evaluate_pysr_blend(small_cfg, ["oir", "wdi"], [], dates, blend_cfg=cfg).report
    a, b = report["validation_candidates"]
    assert a["passed_val_gates"] and b["passed_val_gates"]
    assert a["validation"]["icir"] == pytest.approx(b["validation"]["icir"])
    assert a["validation"]["lag1_retention"] < b["validation"]["lag1_retention"]
    for row in (a, b):
        val = row["validation"]
        assert 0 <= val["input_pfs"] <= 1
        assert "min_inst_ic" in val and 0 < val["min_inst_ic"] <= val["mean_ic"] + 1e-12
        expected = abs(val["icir"]) * (.4 + .3 * val["lag1_retention"] + .3 * val["input_pfs"]) - .005 * row["complexity"]
        assert row["val_priority_score"] == pytest.approx(expected)
    assert a["val_priority_score"] < b["val_priority_score"] and report["selected_expression"] == "f2"
    for key in ("ridge_baseline", "dynamic_ridge_baseline"):
        assert report[key]["dev_test"]["n_obs"] == report["dev_test"]["n_obs"]
    json.dumps(report, allow_nan=False)


real_fit = pytest.mark.skipif(not pysr_available(), reason="pysr not installed")


def partitions(cfg, include_dev):
    dates = [f"202601{i:02d}" for i in range(1, 13)]
    split = split_gp_dates(dates, holdout_days=2)
    for i, day in enumerate((*split.inner_train, *split.inner_val, *(split.dev_test if include_dev else ()))):
        path = cfg.parquet_path(day)
        path.parent.mkdir(parents=True)
        day_panel(day, i).write_parquet(path)
    return dates, split


def test_input_perturbation_pfs_catches_step_discontinuity():
    x = np.random.default_rng(17).normal(size=(2, 2000))
    x = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    env = dict(zip(("f1", "f3"), x))
    smooth = input_perturbation_pfs("tanh(f1 - slog1p(f3))", env, seed=42)
    step = input_perturbation_pfs("f1 - pdiv(f3, f3)", env, seed=42)
    assert smooth > 0.95 and smooth > step


def test_orthogonal_residual_target_and_search_plumbing(small_cfg, monkeypatch):
    raw = np.random.default_rng(9).normal(size=(500, 2))
    lib_a, orth_signal = np.linalg.qr(raw - raw.mean(axis=0))[0].T
    y = 2 * lib_a + orth_signal
    residual = orthogonal_residual_target(y, [lib_a], resid_weight=1)
    assert abs(np.corrcoef(residual, lib_a)[0, 1]) < 1e-5
    assert np.corrcoef(residual, orth_signal)[0, 1] > .99
    mixed = orthogonal_residual_target(y, [lib_a], resid_weight=.65)
    assert abs(np.corrcoef(mixed, lib_a)[0, 1]) < abs(np.corrcoef(y, lib_a)[0, 1])
    assert np.corrcoef(mixed, y)[0, 1] > 0

    dates, split = partitions(small_cfg, False)
    train = pl.concat([day_panel(day, i) for i, day in enumerate(split.inner_train)])
    ranked = session_rank_target(train, "fwd_mid_ret_60s")
    expected = orthogonal_residual_target(ranked, [train["oir"].to_numpy(), train["wdi"].to_numpy()])
    assert not np.allclose(expected, ranked)

    def front(matrix, target, names, **kwargs):
        np.testing.assert_allclose(target, expected)
        return [dict(equation="oir", complexity=1)]

    monkeypatch.setattr("hft_autofactor.explore.gp.pysr_search.fit_front", front)
    brief = SearchBrief("resid", "flow", ["oir"], library_factors=["oir"], target_horizon_s=60,
                        gp_config=GPConfig(holdout_days=2))
    report = run_pysr_search(small_cfg, dates, brief, target_mode="session_rank_resid",
                             extra_library_arrays={"extra": train["wdi"].to_numpy()}).report
    assert report["target_mode"] == "session_rank_resid"
    assert 0 < report["validation_candidates"][0]["validation"]["input_pfs"] <= 1
    with pytest.raises(ValueError, match="session_rank_resid"):
        evaluate_pysr_blend(small_cfg, ["oir"], [], dates, blend_cfg=PySRBlendConfig(target_mode="session_rank_resid"))


def test_pysr_target_mode_plumbing(small_cfg, monkeypatch):
    from hft_autofactor.explore.gp import pysr_blend, pysr_search

    dates, split = partitions(small_cfg, True)
    brief = SearchBrief("target_test", "flow", ["oir"], target_horizon_s=60,
                        gp_config=GPConfig(holdout_days=2))
    bc = PySRBlendConfig(horizon_s=60, holdout_days=2, edge_warmup_rows=12, cs_top_k=1)
    lab = "fwd_mid_ret_60s"
    train = pl.concat([day_panel(day, i) for i, day in enumerate(split.inner_train)])
    good = train["ts_ms"].to_numpy() != 0
    fitted = []
    ranked_dates = []

    def front(matrix, target, names, **kwargs):
        fitted.append(target.copy())
        return [dict(equation=names[0], complexity=1)]

    def rank(panel, label, **kwargs):
        ranked_dates.append(set(panel["date"]))
        return session_rank_target(panel, label, **kwargs)

    load_panel = pysr_search.load_panel

    def unsorted_panel(*args, **kwargs):
        panel = load_panel(*args, **kwargs)
        return panel.with_columns((pl.col("ts_ms") == 0).cast(pl.Int64).alias("flags")).reverse()

    monkeypatch.setattr(pysr_search, "load_panel", unsorted_panel)
    for module in (pysr_search, pysr_blend):
        monkeypatch.setattr(module, "fit_front", front)
        monkeypatch.setattr(module, "session_rank_target", rank)

    search = run_pysr_search(small_cfg, dates, brief, target_mode="session_rank").report
    assert search["target_mode"] == "session_rank"
    np.testing.assert_allclose(fitted.pop(), session_rank_target(train, lab, mask=good)[good])

    def blend_report(config):
        return evaluate_pysr_blend(small_cfg, ["oir", "wdi"], [], dates, blend_cfg=config).report

    raw = blend_report(bc)
    np.testing.assert_array_equal(fitted.pop(), train[lab].to_numpy())
    ranked = blend_report(replace(bc, target_mode="session_rank"))
    np.testing.assert_allclose(fitted.pop(), session_rank_target(train, lab))
    assert ranked_dates == [set(split.inner_train)] * 2
    assert ranked["config"]["target_mode"] == "session_rank"
    for key in ("ridge_baseline", "validation_candidates", "dev_test"):
        assert ranked[key] == raw[key]
    with pytest.raises(ValueError, match="unknown PySR target_mode 'bad'"):
        run_pysr_search(small_cfg, dates, brief, target_mode="bad")
    with pytest.raises(ValueError, match="unknown PySR target_mode 'bad'"):
        blend_report(replace(bc, target_mode="bad"))


@real_fit
def test_real_block_icir_and_session_rank(small_cfg):
    dates, _ = partitions(small_cfg, False)
    brief = SearchBrief("rank_test", "flow", ["oir"], target_horizon_s=60,
                        gp_config=GPConfig(holdout_days=2))
    result = run_pysr_search(small_cfg, dates, brief, loss_mode="block_icir", target_mode="session_rank",
                             niterations=2, populations=2, population_size=16)
    assert result.report["validation_candidates"]


@real_fit
def test_template_blend(small_cfg):
    dates, split = partitions(small_cfg, True)
    cfg = PySRBlendConfig(horizon_s=60, holdout_days=2, niterations=2, populations=2,
                          population_size=16, edge_warmup_rows=12, cs_top_k=1)
    report = evaluate_pysr_blend(small_cfg, ["oir", "wdi"], ["rv_60s"], dates, blend_cfg=cfg).report
    assert report["split"]["holdout"] == list(split.holdout)
    assert report["selected_expression"] and "w1" not in report["selected_expression"]
    for row in (report["dev_test"], report["ridge_baseline"]["dev_test"]):
        assert row["mean_ic"] is not None and row["edges_by_tau"] and row["cs_edge"]
    json.dumps(report, allow_nan=False)


@real_fit
def test_search_and_cli(small_cfg, tmp_path):
    dates, split = partitions(small_cfg, False)
    brief = SearchBrief("pysr_test", "flow", ["oir"], target_horizon_s=60,
                        gp_config=GPConfig(holdout_days=2))
    result = run_pysr_search(small_cfg, dates, brief, niterations=2, maxsize=8)
    assert result.champions and result.report["pysr_effective_trials"] >= 1
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(dict(out_root=str(small_cfg.out_root))), encoding="utf-8")
    brief_file = tmp_path / "brief.json"
    brief_file.write_text(json.dumps(asdict(brief)), encoding="utf-8")
    emit, out = tmp_path / "specs", tmp_path / "result.json"
    assert main(["gp-search", "--config", str(config), "--dates", ",".join(dates), "--brief",
                 str(brief_file), "--backend", "pysr", "--pysr-iterations", "2", "--pysr-maxsize",
                 "8", "--emit-dir", str(emit), "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["split"]["dev_test"] == list(split.dev_test)
    panel = day_panel(split.inner_val[0], len(split.inner_train))
    for i, champ in enumerate(result.champions, 1):
        path = emit / f"pysr_test_cand_{i}.py"
        assert audit_spec_complexity(path)["passed"]
        spec = load_prototype_spec(path)
        assert panel_prefix_check(panel, spec).passed
        cache = PanelCache(panel, brief.allowed_columns, [], 60)
        env = {k: (cache.evaluate(n) - champ.atom_scaling[k][0]) / champ.atom_scaling[k][1]
               for k, n in champ.atom_nodes.items()}
        actual = np.concatenate([spec.compute(p).to_numpy() for p in panel.partition_by("instrument")])
        np.testing.assert_allclose(actual, eval_math_np(champ.expr_str, env), atol=1e-9)

def _ts_panel():
    panel = pl.concat([day_panel("20260101", 4), day_panel("20260102", 5)])
    oir = panel["oir"].to_numpy().copy()
    oir[[0, 37, 180, 431]] = np.nan
    oir[238] = np.inf
    return panel.with_columns(pl.Series("oir", oir), (100 + pl.col("wdi") * .01).alias("mid_px"))


def _compiled_ts_values(panel, expr, atoms, path, *, prefix=True, atom_scaling=None):
    path.write_text(compile_pysr_prototype(expr, name="ts_check", mechanism="test", inspiration=expr,
                                          atom_nodes=atoms, atom_scaling=atom_scaling), encoding="utf-8")
    assert audit_spec_complexity(path)["passed"]
    spec = load_prototype_spec(path)
    if prefix:
        assert panel_prefix_check(panel, spec).passed
    return np.concatenate([spec.compute(p).to_numpy() for p in panel.partition_by("date", "instrument")])


def test_ts_ops_numpy_polars_parity_and_causality(tmp_path):
    from hft_autofactor.explore.gp.pysr_compiler import TS_UNARY_OPS, eval_ts_math_np
    from hft_autofactor.explore.gp.types import COLUMN_TYPES

    panel = _ts_panel()
    atoms = {k: Node(COLUMN_TYPES[k], col=k) for k in ("oir", "wdi", "mid_px")}
    cache = PanelCache(panel, list(atoms), [], 60)
    env = {k: panel[k].to_numpy() for k in atoms}
    expr = "tanh(ts_z20(oir - 0.35 * wdi)) + 0.5 * ts_d5(ts_ema20(oir)) - ts_decay20(ts_d20(mid_px))"
    for i, expression in enumerate([expr, *(f"{name}(oir)" for name in TS_UNARY_OPS)]):
        expected = eval_ts_math_np(expression, env, cache.groups)
        actual = _compiled_ts_values(panel, expression, atoms, tmp_path / f"ts_{i}.py", prefix=expression == expr)
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0, equal_nan=True)
    np.testing.assert_array_equal(eval_ts_math_np("oir - 0.2 * wdi", env, cache.groups),
                                  eval_math_np("oir - 0.2 * wdi", env))
    x = np.arange(150, dtype=float)
    x[[0, 35]] = np.nan
    for name, (kind, w) in TS_UNARY_OPS.items():
        actual = eval_ts_math_np(f"{name}(x)", {"x": x}, [slice(0, len(x))])
        state = np.nan
        for i, v in enumerate(x):
            expected = np.nan
            if kind == "ts_ema" and np.isfinite(v):
                alpha = 2 / (w + 1)
                state = v if np.isnan(state) else alpha * v + (1 - alpha) * state
                expected = state
            elif kind == "ts_delta" and i >= w:
                expected = v - x[i-w]
            elif kind in ("ts_zscore", "ts_decay_lin") and i >= w - 1:
                window = x[i-w+1:i+1]
                expected = ((v - window.mean()) / (window.std() + 1e-8) if kind == "ts_zscore"
                            else np.dot(window, np.arange(1, 21)) / 210)
            np.testing.assert_allclose(actual[i], expected, rtol=0, atol=1e-12)


def test_ts_type_checker_and_session_sampler():
    from hft_autofactor.explore.gp.pysr_ts import check_ts_expr_types, select_contiguous_sessions
    from hft_autofactor.explore.gp.types import COLUMN_TYPES

    for expr in ("mid_px + oir", "mid_px", "oir + depth_bid5", "ts_z20(1.5)", "ts_decay20(mid_px)",
                 "abs(oir)", "pdiv(depth_bid5, mid_px)", "ts_ema20(depth_bid5)", "oir + abs(wdi)",
                 "ts_d5(ts_z20(ts_ema20(oir)))"):
        assert not check_ts_expr_types(expr, COLUMN_TYPES)
    for expr in ("ts_z20(mid_px) - oir", "tanh(ts_z20(oir - 0.3 * wdi))", "pdiv(oir, depth_bid5)",
                 "ts_d20(mid_px)", "0.5 - depth_bid5", "depth_bid5 - 2", "tanh(abs(wdi))"):
        assert check_ts_expr_types(expr, COLUMN_TYPES)
    groups = [slice(i, i + 10) for i in range(0, 100, 10)]
    rows, starts, ends = select_contiguous_sessions(groups, 35)
    np.testing.assert_array_equal(starts, [0, 10, 20])
    np.testing.assert_array_equal(ends, [10, 20, 30])
    np.testing.assert_array_equal(rows.reshape(3, 10), np.arange(10) + np.array([[0], [40], [90]]))
    np.testing.assert_array_equal(select_contiguous_sessions(groups, 4)[0], np.arange(10))
    # Stratified sampling covers every instrument across the calendar without stride aliasing.
    strat_groups = [slice(i * 10, (i + 1) * 10) for i in range(50)]
    strat_keys = [(f"202601{d + 1:02d}", f"ETF{m}") for d in range(10) for m in range(5)]
    s_rows, s_starts, s_ends = select_contiguous_sessions(strat_groups, 50, group_keys=strat_keys)
    assert len(s_starts) == 5
    picked = [strat_keys[s_rows[a] // 10] for a in s_starts]
    assert len({inst for _, inst in picked}) == 5
    assert len({day for day, _ in picked}) == 5


@pytest.mark.parametrize("target_mode", ["raw", "session_rank", "session_rank_resid"])
def test_native_ts_search_plumbing(small_cfg, tmp_path, monkeypatch, target_mode):
    from hft_autofactor.explore.gp import pysr_search

    dates, split = partitions(small_cfg, False)
    full = pl.concat([day_panel(day, i) for i, day in enumerate(split.inner_train)])
    for day in split.inner_train:
        path = small_cfg.parquet_path(day)
        frame = pl.read_parquet(path)
        frame.with_columns((pl.col("ts_ms") == 3000).cast(pl.Int64).alias("flags")).write_parquet(path)
    expr = "tanh(ts_z20(oir))"
    mask = full["ts_ms"].to_numpy() != 3000
    y = full["fwd_mid_ret_60s"].to_numpy()
    if target_mode != "raw":
        y = session_rank_target(full, "fwd_mid_ret_60s", mask=mask).copy()
        if target_mode == "session_rank_resid":
            y[mask] = orthogonal_residual_target(y[mask], [full["wdi"].to_numpy()[mask]])
    full = full.with_columns(pl.Series("expected_y", y))
    oir_valid = full["oir"].to_numpy()[mask]
    oir_valid = oir_valid[np.isfinite(oir_valid)]
    oir_rms = float(np.sqrt(np.mean(oir_valid * oir_valid)))

    def front(matrix, target, names, *, group_starts, group_ends, good_mask, feat_types, lib_q, **kw):
        assert names == ["oir"] and feat_types == [1] and kw["parsimony"] == .0005
        np.testing.assert_array_equal(group_ends - group_starts, 180)
        assert len(matrix) == 540 and not good_mask[group_starts + 1].any()
        np.testing.assert_allclose(lib_q.T @ lib_q, np.eye(1), atol=1e-12)
        parts = full.partition_by("date", "instrument")
        # 2 instruments x N days: stratified round-robin picks inst0@day0, inst1@mid_day, inst0@last_day.
        expected_parts = [parts[0], parts[(len(parts) - 1) // 2], parts[-2]]
        for a, b, p in zip(group_starts, group_ends, expected_parts):
            np.testing.assert_allclose(matrix[a:b, 0], p["oir"].to_numpy() / oir_rms, atol=1e-12)
            np.testing.assert_array_equal(target[a:b], p["expected_y"].to_numpy())
        return [dict(equation=expr, complexity=3, loss=.2)]

    monkeypatch.setattr(pysr_search, "fit_native_ts_candidates", front)
    brief = SearchBrief("ts", "flow", ["oir"], library_factors=["wdi"], target_horizon_s=60,
                        gp_config=GPConfig(holdout_days=2))
    result = run_pysr_search(small_cfg, dates, brief, search_mode="native_ts", max_train_rows=599,
                             target_mode=target_mode)
    assert result.report["search_mode"] == "native_ts" and result.report["parsimony"] == .0005
    champ, = result.champions
    assert champ.atom_scaling["oir"][0] == 0.0 and champ.atom_scaling["oir"][1] == pytest.approx(oir_rms)
    assert champ.expr_str == expr
    assert result.report["validation_candidates"][0]["validation"]["input_pfs"] > .9
    _compiled_ts_values(_ts_panel(), expr, champ.atom_nodes, tmp_path / "winning.py",
                        atom_scaling=champ.atom_scaling)


@real_fit
def test_real_native_ts_julia_parity_and_determinism(small_cfg, tmp_path, monkeypatch):
    from hft_autofactor.explore.gp import pysr_ts
    from hft_autofactor.explore.gp.pysr_compiler import TS_UNARY_OPS, eval_ts_math_np

    dates, split = partitions(small_cfg, False)
    for day in split.inner_train:
        path = small_cfg.parquet_path(day)
        frame = pl.read_parquet(path)
        frame.with_columns(
            pl.when(pl.col("ts_ms") == 9000).then(float("nan")).otherwise(pl.col("oir")).alias("oir"),
            (pl.col("ts_ms") == 3000).cast(pl.Int64).alias("flags"),
        ).write_parquet(path)
    brief = SearchBrief("ts", "flow", ["oir", "wdi"], target_horizon_s=60, gp_config=GPConfig(holdout_days=2))
    kwargs = dict(search_mode="native_ts", target_mode="session_rank", niterations=4,
                  populations=3, population_size=16, maxsize=9)
    harvest = pysr_ts.harvest_candidates

    def checked_harvest(model):
        assert len(model.julia_state_[0][0]) == 3
        records = harvest(model)
        assert 0 < len(records) <= 48
        assert len({r["equation"] for r in records}) == len(records)
        assert all(np.isfinite(r["loss"]) for r in records)
        col_types = dict.fromkeys(brief.allowed_columns, ColType.DIR)
        assert all(pysr_ts.check_ts_expr_types(r["equation"], col_types) for r in records)
        return records

    monkeypatch.setattr(pysr_ts, "harvest_candidates", checked_harvest)
    result = run_pysr_search(small_cfg, dates, brief, **kwargs)
    assert run_pysr_search(small_cfg, dates, brief, **kwargs).report == result.report
    assert result.champions
    panel = _ts_panel()
    for i, champ in enumerate(result.champions):
        actual = _compiled_ts_values(panel, champ.expr_str, champ.atom_nodes, tmp_path / f"champ_{i}.py",
                                     atom_scaling=champ.atom_scaling)
        cache_p = PanelCache(panel, list(champ.atom_nodes), [], 60)
        scaled_env = {k: (cache_p.data[k] - champ.atom_scaling[k][0]) / champ.atom_scaling[k][1]
                      for k in champ.atom_nodes}
        np.testing.assert_allclose(actual, eval_ts_math_np(champ.expr_str, scaled_env, cache_p.groups),
                                   atol=1e-9, rtol=0, equal_nan=True)

    from pysr.julia_import import jl
    from pysr.julia_helpers import jl_array

    env = {k: panel[k].to_numpy() for k in ("oir", "wdi")}
    atoms = {k: Node(ColType.DIR, col=k) for k in env}
    cache = PanelCache(panel, list(env), [], 60)
    groups = cache.groups
    assert jl.seval("isempty(HftTsCtx.group_starts[])")
    args = [jl_array(x) for x in (np.stack(list(env.values())), np.array([s.start+1 for s in groups]),
                                  np.array([s.stop for s in groups]), np.array([1, 1], dtype=np.int8))]
    # Construct actual DynamicExpressions nodes, independent of what evolution discovers.
    for i, (expr, tree) in enumerate([
            ("ts_z20(ts_ema20(oir) - 0.25 * wdi) + ts_d5(ts_decay20(oir))",
             "b(1,u(8,b(2,u(10,x),b(3,c,y))),u(4,u(12,x)))"),
            *((f"{op}(oir)", f"u({idx},x)") for idx, op in enumerate(TS_UNARY_OPS, 4))]):
        node = jl.seval(f"""let N = Node{{Float64,2}}
            x, y, c = N(feature=1), N(feature=2), N(val=0.25)
            u(op,a) = N(op=op,children=(a,))
            b(op,a,b) = N(op=op,children=(a,b))
            {tree}
        end""")
        values, _, _, _, ok = jl.HftTsCtx.eval_ts_node(node, *args)
        assert ok
        numpy_values = eval_ts_math_np(expr, env, groups)
        polars_values = _compiled_ts_values(panel, expr, atoms, tmp_path / f"nested_{i}.py", prefix=i == 0)
        np.testing.assert_allclose(np.asarray(values), numpy_values, atol=1e-9, rtol=0)
        np.testing.assert_allclose(np.asarray(values), polars_values, atol=1e-9, rtol=0)

    # Check the calibrated loss independently, including missing pairs, sample
    # standard deviation, lag indexing and projection on exactly the good rows.
    ctx = jl.HftTsCtx
    x = env["oir"]
    y = panel["fwd_mid_ret_60s"].to_numpy().copy()
    y[::37] = np.nan
    y[groups[-1]] *= -1
    good = np.arange(len(x)) % 17 != 0
    v = x[good].copy()
    valid = np.isfinite(v)
    v[valid] -= v[valid].mean()
    v[~valid] = 0
    v /= np.linalg.norm(v)
    orth = np.random.default_rng(9).standard_normal(len(v))
    orth -= (orth @ v) * v
    q = np.sqrt(.70) * v + np.sqrt(.30) * orth / np.linalg.norm(orth)
    dataset = jl.Dataset(args[0], jl_array(y))
    leaf = jl.seval("Node{Float64,2}(feature=1)")

    def ic_at(s, lag):
        rows = np.arange(s.start, s.stop - lag)
        m = good[rows] & good[rows + lag] & np.isfinite(x[rows]) & np.isfinite(y[rows + lag])
        return np.corrcoef(x[rows[m]], y[rows[m] + lag])[0, 1]

    ics = np.array([ic_at(s, 0) for s in groups])
    ic = ics.mean()
    ir = abs(ic) / (ics.std(ddof=1) + .002)
    lag = np.clip(np.mean([ic_at(s, 1) for s in groups]) / ic, 0, 1)
    expected = (1 / (1 + ir) + .35 * (.70 - .55) + .15 * max(0, .50 - lag)
                + .10 * max(0, .55 - np.mean(ics * ic > 0)))
    try:
        for basis, loss in [(q, expected), (v, np.inf)]:
            ctx.set_ctx(args[1], args[2], jl_array(good), jl_array(basis[:, None]), args[3],
                        jl_array(np.arange(1, len(groups) + 1)))
            assert ctx.hft_ts_loss(leaf, dataset, None) == pytest.approx(loss, rel=0, abs=1e-12)
    finally:
        ctx.reset_ctx()


def _macro_examples():
    from hft_autofactor.explore.gp.pysr_macros import MacroOperatorSpec
    d, m = ColType.DIR, ColType.MAG
    return [MacroOperatorSpec("sgate_hi", ("x", "v"), (d, m), d, "x * tanh(ts_zscore(v, 100))"),
            MacroOperatorSpec("cohere", ("a", "b"), (d, d), d, "tanh(a * b)"),
            MacroOperatorSpec("asym_ema20", ("x",), (d,), m, "ts_ema(relu(-x), 20)"),
            MacroOperatorSpec("pulse60", ("x",), (d,), d, "ts_decay(x, 60)")]


def test_macro_dsl_guardrails_and_llm_parser():
    from hft_autofactor.explore.gp.pysr_macros import build_macro_synthesis_prompt, parse_llm_macro_proposals
    examples = _macro_examples()
    single = examples[-1]
    bad = [replace(single, name=f"invalid{i}", body=body) for i, body in enumerate(
        ["x * 0.3742", "ts_ema(x, 17)", "x" + " + x"*9, "ts_delta(ts_ema(ts_delta(x, 5), 20), 10)",
         "x - x", "x / 1"])]
    bad.extend([replace(examples[0], name="mix_types", body="x + v"),
                replace(examples[0], name="unused", body="tanh(x)"),
                replace(single, name="price_out", arg_types=(ColType.PX,), body="x"),
                replace(single, name="oir"), replace(single, name="ts_z10"), single])
    payload = json.dumps({"macros": [s.to_dict() for s in examples + bad]})
    accepted, rejected = parse_llm_macro_proposals("```json\n" + payload + "\n```")
    assert [m.spec for m in accepted] == examples, rejected
    assert [m.operator_complexity for m in accepted] == [2, 1, 2, 1]
    assert len(rejected) == len(bad) and all(r["reason"] for r in rejected)
    prompt = build_macro_synthesis_prompt("flow", ["oir"], {"oir": ColType.DIR}, slice_ic_blindspots={"late": .02})
    assert "late" in prompt and "arg_types" in prompt


@real_fit
def test_real_native_ts_macros_julia_parity_and_cli(small_cfg, tmp_path):
    from hft_autofactor.explore.gp.pysr_macros import verify_macro_sandbox
    from hft_autofactor.explore.gp.pysr_ts import check_ts_expr_types

    specs = _macro_examples()
    macros = [verify_macro_sandbox(s, check_julia=True) for s in specs]
    expr = "ts_z10(sgate_hi(oir, rv_60s))"
    types = {"oir": ColType.DIR, "rv_60s": ColType.MAG}
    assert check_ts_expr_types(expr, types, macros)
    assert not check_ts_expr_types(f"ts_d5({expr})", types, macros)
    from pysr.julia_helpers import jl_array
    from pysr.julia_import import jl
    from hft_autofactor.explore.gp.pysr_compiler import eval_ts_math_np
    from hft_autofactor.explore.gp.pysr_ts import _macro_context

    panel = _ts_panel()
    types["wdi"] = ColType.DIR
    env = {c: panel[c].to_numpy() for c in types}
    groups = PanelCache(panel, list(env), [], 60).groups
    args = [jl_array(a) for a in (np.stack(list(env.values())), np.array([g.start+1 for g in groups]),
                                  np.array([g.stop for g in groups]), np.array([1, 2, 1], dtype=np.int8))]
    ctx = jl.HftTsCtx
    config = _macro_context(jl, jl_array, macros[2:], macros[:2])
    try:
        ctx.set_ctx(args[1], args[2], jl_array(np.ones(len(panel), bool)), jl_array(np.empty((len(panel), 0))),
                    args[3], args[1], jl.seval("Vector{Vector{Float64}}()"), *config)
        for i, (equation, tree) in enumerate([
                (expr, "u(7,b(5,x,v))"), (f"ts_d5({expr})", "u(4,u(7,b(5,x,v)))"),
                ("cohere(pulse60(oir),wdi)", "b(6,u(14,x),y)"),
                ("ts_d5(asym_ema20(oir))", "u(4,u(13,x))")]):
            node = jl.seval(f"""let N=SymbolicRegression.Node{{Float64,2}}
                x,v,y = N(feature=1),N(feature=2),N(feature=3)
                u(op,a) = N(op=op,children=(a,))
                b(op,a,b) = N(op=op,children=(a,b))
                {tree}
            end""")
            values, _, _, _, ok = ctx.eval_ts_node(node, *args)
            assert bool(ok) == check_ts_expr_types(equation, types, macros) == (i != 1)
            if ok:
                expected = eval_ts_math_np(equation, env, groups, macros)
                np.testing.assert_allclose(np.asarray(values), expected, atol=1e-9, rtol=0)
                path = tmp_path / f"nested_macro_{i}.py"
                atoms = {c: Node(t, col=c) for c, t in types.items()}
                path.write_text(compile_pysr_prototype(equation, atom_nodes=atoms, macro_operators=specs,
                                name="nested_macro", mechanism="test", inspiration=equation), encoding="utf-8")
                proto = load_prototype_spec(path)
                actual = np.concatenate([proto.compute(part).to_numpy() for part in panel.partition_by("date", "instrument")])
                np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)
    finally:
        ctx.reset_ctx()
    dates, _ = partitions(small_cfg, False)
    brief = SearchBrief("macro_test", "flow", list(types), target_horizon_s=60, gp_config=GPConfig(holdout_days=2))
    result = run_pysr_search(small_cfg, dates, brief, search_mode="native_ts", macro_operators=macros, niterations=2)
    assert result.champions and len(result.report["macros"]) == len(specs)
    config, brief_file, proposals = [tmp_path / f for f in ("config.yaml", "brief.json", "macros.json")]
    config.write_text(yaml.safe_dump(dict(out_root=str(small_cfg.out_root))), encoding="utf-8")
    brief_file.write_text(json.dumps(asdict(brief)), encoding="utf-8")
    proposals.write_text(json.dumps([s.to_dict() for s in specs]), encoding="utf-8")
    emit = tmp_path / "emit"
    assert main(["gp-search", "--config", str(config), "--dates", ",".join(dates), "--brief", str(brief_file),
                 "--backend", "pysr", "--pysr-search-mode", "native_ts", "--pysr-macros", str(proposals),
                 "--pysr-iterations", "2", "--emit-dir", str(emit), "--out", str(tmp_path / "result.json")]) == 0
    assert list(emit.glob("*.py"))
    for path in emit.glob("*.py"):
        assert audit_spec_complexity(path)["passed"]
        assert panel_prefix_check(_ts_panel(), load_prototype_spec(path)).passed


def _daily_fixture(n_days):
    from hft_autofactor.explore.gp.pysr_compiler import eval_ts_math_np

    rng = np.random.default_rng(44)
    dates = [f"202601{i:02d}" for i in range(1, n_days + 1)]
    ret, flow, noise = rng.normal(size=(3, 6 * n_days))
    groups = [slice(i * n_days, (i + 1) * n_days) for i in range(6)]
    z = eval_ts_math_np("ts_z5(ret_1d)", {"ret_1d": ret}, groups)
    label = 2 * flow - .6 * np.nan_to_num(z) + .3 * noise
    panel = pl.DataFrame(dict(instrument=np.repeat(list("abcdef"), n_days), date=np.tile(dates, 6),
                              close_px=100 + ret, ret_1d=ret, daily_volume=np.exp(noise),
                              daily_oir=flow, fwd_ret_3d=label, fwd_ret_1d=label))
    return dates, panel


def test_daily_rank_mask_and_calendar_gaps(monkeypatch):
    from hft_autofactor.explore.gp.daily_cs import DailyCSPanel, daily_cs_rank_target, register_daily_column_types
    from hft_autofactor.explore.gp.types import COLUMN_TYPES

    with monkeypatch.context() as patch:
        patch.delitem(COLUMN_TYPES, "custom_flow", raising=False)
        patch.setitem(COLUMN_TYPES, "custom_flow", ColType.DIR)
        assert register_daily_column_types({"custom_flow": "directional"})["custom_flow"] == ColType.DIR
        with pytest.raises(ValueError, match="conflicting ColType for custom_flow"):
            register_daily_column_types({"custom_flow": "MAG"})
    panel = pl.DataFrame(dict(date=["a", "a", "a", "b", "b", "c", "c", "c"],
                              instrument=list("xyzxyxyz"), flags=[0, 0, 0, 1, 0, 0, 0, 0],
                              target=[1., 2., 2., np.inf, 3., 4., 4., 7.]))
    mask = np.array([True] * 7 + [False])
    target = daily_cs_rank_target(panel, "target", mask=mask)
    np.testing.assert_allclose(target[:3], [-np.sqrt(2), 1 / np.sqrt(2), 1 / np.sqrt(2)])
    assert np.isnan(target[3:]).all()
    cache = DailyCSPanel(panel, [], [], label_col="target", eval_dates=["c"])
    # Sorted x, y, z histories have lengths 3, 3, 2. Only y has a valid previous day on c.
    np.testing.assert_array_equal(cache.prev_row[cache.good], [-1, 4, -1])


def _write_daily_dev(cfg, panel, split):
    for day in (*split.inner_train, *split.embargo_train_val, *split.inner_val):
        path = cfg.parquet_path(day)
        path.parent.mkdir(parents=True, exist_ok=True)
        panel.filter(pl.col("date") == day).write_parquet(path)


def test_daily_cs_panel_dual_axis_warmup_and_embargo_guard(small_cfg, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from hft_autofactor.explore.gp.daily_cs import (
        DailyCSPanel, daily_panel_prefix_check, register_daily_column_types, select_daily_cs_subset,
    )
    from hft_autofactor.explore.gp.pysr_search import _Equation

    register_daily_column_types()
    dates, panel = _daily_fixture(24)
    cols = ["daily_oir", "close_px"]
    brief = SearchBrief("daily", "flow", cols, gp_config=GPConfig(holdout_days=2))
    with pytest.raises(ValueError, match="embargo_days"):
        run_pysr_search(small_cfg, dates, brief, panel_mode="daily_cs", horizon_days=3)
    brief.gp_config = replace(brief.gp_config, embargo_days=3)
    split = split_gp_dates(dates, holdout_days=2, embargo_days=3)
    _write_daily_dev(small_cfg, panel, split)
    monkeypatch.setattr("hft_autofactor.explore.gp.pysr_search.fit_front", lambda *args, **kw: [])
    report = run_pysr_search(small_cfg, dates, brief, panel_mode="daily_cs", horizon_days=3).report
    assert (report["horizon_days"], report["label_col"]) == (3, "fwd_ret_3d")

    dates, panel = _daily_fixture(25)  # Twenty prior observations and five evaluation dates.
    def cache(frame):
        return DailyCSPanel(frame, cols, ["daily_volume"], label_col="fwd_ret_3d", eval_dates=dates[-5:])

    with pytest.raises(ValueError, match="at most one"):
        cache(pl.concat([panel, panel.head(1)]))
    atoms = {col: Node(kind, col=col) for col, kind in zip(cols, (ColType.DIR, ColType.PX))}
    eq = _Equation("ts_z20(daily_oir)", 2)
    observed = []
    for frame in (panel, panel.with_columns(pl.when(pl.col("date").is_in(dates[:-5])).then(1e10)
                                            .otherwise(pl.col("fwd_ret_3d")).alias("fwd_ret_3d"))):
        val = cache(frame)
        val.native_ts = True
        val.prepare(atoms)
        x = val.evaluate(eq)
        assert np.isfinite(x[val.good]).all() and np.isnan(val.data[val.label][~val.good]).all()
        metrics = val.ic_metrics(eq)
        assert metrics["n_obs"] == 5
        observed.append((metrics, val.library_r2(x), val.lag1_retention(x, metrics["mean_ic"]), val.quality(eq)))
    assert observed[0] == observed[1]
    rows, starts, ends, cs, lo, hi, prev = select_daily_cs_subset(val, 55)
    np.testing.assert_array_equal(ends - starts, [25] * 3)
    np.testing.assert_array_equal(hi - lo + 1, [3] * 5)
    assert np.all(prev[starts] == 0) and np.all(val.good[rows[cs - 1]])
    path = tmp_path / "causal.py"
    path.write_text(compile_pysr_prototype("ts_z10(ts_d5(close_px)) - daily_oir", atom_nodes=atoms,
                    name="daily_signal", mechanism="test", inspiration="test"), encoding="utf-8")
    assert daily_panel_prefix_check(panel, load_prototype_spec(path)).passed
    future = SimpleNamespace(name="future", compute=lambda part: part["close_px"].shift(-1))
    assert not daily_panel_prefix_check(panel, future).passed


@real_fit
def test_real_daily_cs_native_ts_and_cli(small_cfg, tmp_path):
    from hft_autofactor.explore.gp.daily_cs import (
        DailyCSPanel, compute_daily_prototype_column, daily_panel_prefix_check,
        register_daily_column_types, select_daily_cs_subset,
    )
    from hft_autofactor.explore.gp.pysr_compiler import eval_ts_math_np

    register_daily_column_types()
    dates, panel = _daily_fixture(28)
    cols = ["daily_oir", "ret_1d"]
    brief = SearchBrief("daily", "flow", cols, gp_config=GPConfig(holdout_days=2))
    _write_daily_dev(small_cfg, panel, split_gp_dates(dates, holdout_days=2))
    options = dict(panel_mode="daily_cs", horizon_days=1, search_mode="native_ts", target_mode="session_rank",
                   niterations=2, maxsize=8)
    result = run_pysr_search(small_cfg, dates, brief, **options)
    assert result.champions and result.report["panel_mode"] == "daily_cs"
    config, brief_file, emit, out = (tmp_path / name for name in ("config.yaml", "brief.json", "specs", "out.json"))
    config.write_text(yaml.safe_dump(dict(out_root=str(small_cfg.out_root))), encoding="utf-8")
    brief_file.write_text(json.dumps(asdict(brief)), encoding="utf-8")
    assert main(["gp-search", "--config", str(config), "--dates", ",".join(dates), "--brief", str(brief_file),
                 "--backend", "pysr", "--panel-mode", "daily_cs", "--pysr-search-mode", "native_ts",
                 "--pysr-target-mode", "session_rank", "--pysr-iterations", "2", "--pysr-maxsize", "8",
                 "--emit-dir", str(emit), "--out", str(out)]) == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["panel_mode"] == "daily_cs" and report["champions"]
    val = DailyCSPanel(panel, cols, ["daily_volume"], label_col="fwd_ret_1d", eval_dates=dates[4:])
    env = {col: val.data[col] / report["atom_scaling"][col][1] for col in cols}
    for i, row in enumerate(report["champions"], 1):
        path = emit / f"daily_cand_{i}.py"
        assert audit_spec_complexity(path)["passed"]
        spec = load_prototype_spec(path)
        assert daily_panel_prefix_check(panel, spec).passed
        actual = compute_daily_prototype_column(panel, spec)[spec.name].to_numpy()
        expected = eval_ts_math_np(row["expression"], env, val.groups)
        np.testing.assert_allclose(actual, expected, atol=1e-9, rtol=0)

    from pysr.julia_import import jl
    from pysr.julia_helpers import jl_array
    rows, starts, ends, cs, lo, hi, prev = select_daily_cs_subset(val, panel.height)
    x, y = val.data[cols[0]], val.data[val.label]
    v = x[val.good] - x[val.good].mean()
    v /= np.linalg.norm(v)
    orth = val.library_basis[:, 0].copy()
    orth -= (orth @ v) * v
    q = np.sqrt(.7) * v + np.sqrt(.3) * orth / np.linalg.norm(orth)
    ics = np.array([np.corrcoef(x[g], y[g])[0, 1] for g in val.cs_groups])
    lag_ics = [np.corrcoef(x[val.prev_row[g]], y[g])[0, 1] for g in val.cs_groups]
    ic = ics.mean()
    lag = np.clip(np.mean(lag_ics) / ic, 0, 1)
    ir = abs(ic) / (ics.std(ddof=1) + .002)
    expected = (1 / (1 + ir) + .35 * (.7 - .55) + .15 * max(0, .50 - lag)
                + .10 * max(0, .55 - np.mean(ics * ic > 0)))
    ctx = jl.HftTsCtx
    try:
        ctx.set_ctx(*(jl_array(a) for a in (starts + 1, ends, val.good, q[:, None], np.array([1], dtype=np.int8),
                                            np.arange(1, len(lo) + 1))), rows=jl_array(cs), cs_lo=jl_array(lo),
                    cs_hi=jl_array(hi), prev=jl_array(prev))
        dataset = jl.Dataset(jl_array(x[None, :]), jl_array(y))
        loss = ctx.hft_ts_loss(jl.seval("Node{Float64,2}(feature=1)"), dataset, None)
        assert loss == pytest.approx(expected, abs=1e-12, rel=0)
    finally:
        ctx.reset_ctx()


def test_physical_type_guard_intraday_vs_daily_cs(small_cfg, monkeypatch):
    from hft_autofactor.explore.gp.ast_node import Node, validate
    from hft_autofactor.explore.gp.engine import GPConfig, SearchBrief
    from hft_autofactor.explore.gp.pysr_search import run_pysr_search
    from hft_autofactor.explore.gp.pysr_ts import check_ts_expr_types
    from hft_autofactor.explore.gp.types import COLUMN_TYPES, ColType

    # 1. Intraday (allow_mag_root=False): DIR root only; reject MAG & PX roots
    for expr in ("rv_300s", "rv_300s * rv_300s", "abs(oir)", "-rv_300s", "mid_px", "mid_px + oir", "oir + rv_300s"):
        assert not check_ts_expr_types(expr, COLUMN_TYPES, allow_mag_root=False), expr
    for expr in ("oir", "-oir", "oir * rv_300s", "pdiv(oir, rv_300s)", "ts_z20(mid_px)"):
        assert check_ts_expr_types(expr, COLUMN_TYPES, allow_mag_root=False), expr

    # 2. Daily CS (allow_mag_root=True): allow DIR & MAG roots, still block PX & cross-dim adds
    for expr in ("rv_300s", "rv_300s * rv_300s", "abs(oir)", "-rv_300s", "oir", "oir * rv_300s"):
        assert check_ts_expr_types(expr, COLUMN_TYPES, allow_mag_root=True), expr
    for expr in ("mid_px", "-mid_px", "mid_px + oir", "mid_px + rv_300s", "oir + rv_300s"):
        assert not check_ts_expr_types(expr, COLUMN_TYPES, allow_mag_root=True), expr

    # 3. ast_node.validate supports tuple target_type for daily_cs while defaulting to DIR
    mag_node = Node(ColType.MAG, col="rv_300s")
    px_node = Node(ColType.PX, col="mid_px")
    with pytest.raises(ValueError, match="expected DIR root"):
        validate(mag_node)
    assert validate(mag_node, target_type=(ColType.DIR, ColType.MAG)) is mag_node
    with pytest.raises(ValueError, match="expected DIR/MAG root"):
        validate(px_node, target_type=(ColType.DIR, ColType.MAG))

    # 4. run_pysr_search in atoms mode enforces semantic type guard (rejects abs/MAG in intraday)
    dates = [f"202601{i:02d}" for i in range(1, 13)]
    for i, day in enumerate(dates):
        panel = day_panel(day, i)
        path = small_cfg.parquet_path(day)
        path.parent.mkdir(parents=True, exist_ok=True)
        panel.write_parquet(path)
    brief = SearchBrief(
        round_id="atoms_type_guard",
        theme="test atoms semantic type guard",
        allowed_columns=["oir", "rv_60s"],
        target_horizon_s=60,
        gp_config=GPConfig(population_size=10, generations=2, holdout_days=0, embargo_days=1),
    )
    fake_front = [
        {"equation": "abs(oir)", "complexity": 2, "loss": 0.5},
        {"equation": "rv_60s * rv_60s", "complexity": 3, "loss": 0.4},
        {"equation": "oir * rv_60s", "complexity": 3, "loss": 0.3},
    ]
    monkeypatch.setattr("hft_autofactor.explore.gp.pysr_search.fit_front", lambda *a, **k: fake_front)
    res = run_pysr_search(small_cfg, dates, brief, search_mode="atoms", panel_mode="intraday")
    by_expr = {row["expression"]: row for row in res.report["validation_candidates"]}
    assert by_expr["abs(oir)"].get("rejected") == "semantic type"
    assert by_expr["rv_60s * rv_60s"].get("rejected") == "semantic type"
    assert by_expr["oir * rv_60s"].get("rejected") != "semantic type"

import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from hft_autofactor.explore import round_runner as rr


def entry(name, is_t, oos_t, net=None):
    return {"name": name, "mechanism": "test", "family": "A",
            "horizons": {"15": {"passed": True, "is_t": is_t, "oos_t": oos_t,
                                "oos_mean_ic": .1, "non_overlap_edge": {"best_net_bps": net}}}}


@pytest.fixture
def repo(tmp_path):
    rr.library_path(tmp_path).parent.mkdir()
    rr.scratch_dir(tmp_path).mkdir()
    rr.library_path(tmp_path).write_text("{}", encoding="utf-8")
    return SimpleNamespace(out_root=tmp_path / "out"), tmp_path


def test_retirement_uses_numeric_round_order_and_only_prior_admissions():
    lib = {"iter003_round10": {"dedup": {"killed": [{"name": "old"}, {"name": "base"}]}},
           "iter003_round2": {"admitted": [{"name": "old"}, {"name": "future"}]},
           "iter003_round1": {"dedup": {"killed": [{"name": "future"}]}},
           "eval_v2_rescreen_2026_08_05": {"verdicts": [{"name": "base", "passed_horizons": [15]}]}}
    assert rr.retired_library_names(lib) == {"old", "base"}
    assert rr.build_library_names(lib) == ["future"]
    assert set(rr.build_library_names(lib, exclude_round="iter003_round10")) == {"old", "future", "base"}


def test_corr_active_union_reranks_and_aligns_instruments(repo):
    cfg, root = repo
    x = np.zeros(1200)
    y = np.zeros_like(x)
    x[:200] = np.arange(200) - 99.5
    y[:200] = x[:200] + 100
    # Nonzero on just one side: intersection-only ranking would yield 1.
    x[200:205] = 80
    for name, values in (("x", x), ("y", y)):
        path = rr.panel_path(cfg, name, "20250102")
        path.parent.mkdir(parents=True)
        df = pl.DataFrame({"instrument": ["a", "b"] * 600, "ts_ms": np.arange(1200) // 2,
                           name: values})
        (df if name == "x" else df.reverse()).write_parquet(path)
    result = rr.corr_dedup(cfg, "iter003_round1", ["x", "y"], root)
    pair, = result["pairs"]
    assert pair["n"] == 1200
    assert abs(pair["rho"]) < .85
    assert .85 < pair["rho_active"] < 1
    assert pair["effective_rho"] == pytest.approx(pair["rho_active"])


def test_archive_is_ranked_dedup_counts_unique_retirements_and_replays(repo):
    cfg, root = repo
    champ = entry("old", 3, 20)
    lib = {"iter003_round1": {"admitted": [champ]}}
    rr.library_path(root).write_text(json.dumps(lib), encoding="utf-8")
    allr = {"pass": [entry("x", -6, 4, 1), entry("y", 4, 5, -1)], "fail": []}
    corr = {"pairs": [{"a": "x", "b": "old", "rho": .2, "effective_rho": .92},
                      {"a": "y", "b": "old", "rho": -.9}]}
    args = (cfg, root, "iter003_round2", allr, corr, {"x": "A", "y": "A"}, {"A": 2})
    for _ in range(2):
        block = rr.build_archive(*args)
        assert block["summary"]["dedup_killed"] == 1
        assert block["summary"]["library_total"] == 2
        assert block["dedup"]["superseded_library_names"] == ["old"]
        kill, = block["dedup"]["killed"]
        assert kill["name"] == "old" and kill["against"] == "y"
        assert kill["rho"] == -.9
        assert set(rr.build_library_names(json.loads(rr.library_path(root).read_text()))) == {"x", "y"}
    bundle = rr.emit_bundle(cfg, args[2], block, allr, corr, args[-2])
    assert bundle["round_health"] == {"admitted_new": 2, "superseded_library": 1,
                                      "active_library_total": 2, "net_positive_new": 1,
                                      "early_stop_recommended": False}
    # Explicit legacy scoring reverses both decisions (including the active-only pair).
    block = rr.build_archive(*args, rank_by="oos_t")
    assert block["admitted"] == []
    assert block["summary"]["library_total"] == 1
    assert rr.emit_bundle(cfg, args[2], block, allr, corr, {})["round_health"]["early_stop_recommended"]


def test_rank_score_ties_and_legacy_fields():
    candidate = entry("x", -4, 20)
    candidate["horizons"]["30"] = {"passed": True, "oos_t": -5}
    candidate["horizons"]["60"] = {"passed": False, "is_t": 99}
    assert rr._rank_score(candidate) == (5, 2)
    assert rr._rank_score(candidate, rank_by="oos_t") == (20, 2)
    candidate["horizons"]["30"]["is_t"] = 0
    assert rr._rank_score(candidate) == (4, 2)
    assert rr._rank_score(candidate) > rr._rank_score(entry("y", 4, 99))


def test_health_counts_only_passed_edges(repo):
    cfg, root = repo
    candidate = entry("x", 4, 4)
    candidate["horizons"]["30"] = {"passed": False, "non_overlap_edge": {"best_net_bps": 10}}
    allr = {"pass": [candidate], "fail": []}
    corr = {"pairs": []}
    key = "iter003_round1"
    block = rr.build_archive(cfg, root, key, allr, corr, {"x": "A"}, {"A": 1})
    rr.emit_bundle(cfg, key, block, allr, corr, {})
    health = json.loads((rr.iterations_dir(cfg, key) / "bundle.json").read_text())["round_health"]
    assert health["admitted_new"] == 1 and health["net_positive_new"] == 0
    assert health["early_stop_recommended"]


def test_round_screen_cache_and_extraction_respect_holdout(repo, monkeypatch):
    cfg, _ = repo
    dates = ["20250101", "20250102", "20250103"]
    folder = rr.reports_dir(cfg)
    folder.mkdir(parents=True)
    report = {"dates": dates, "split": {"holdout_dates": []}, "passed": True,
              "horizons": [{"horizon_s": 15, "non_overlap_edge": {"best_net_bps": 2}}]}
    path = folder / f"screen_x_{dates[0]}_{dates[-1]}_000000.json"
    path.write_text(json.dumps(report))
    calls = []
    def run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(rr.subprocess, "run", run)
    rr.screen(cfg, "config", ["x"], dates, holdout_days=1)
    assert calls[0][-2:] == ["--holdout-days", "1"]
    report["split"]["holdout_dates"] = dates[-1:]
    path.write_text(json.dumps(report))
    rr.screen(cfg, "config", ["x"], dates, holdout_days=1)
    assert len(calls) == 1
    data = rr.extract_all(cfg, "iter003_round1", ["x"], {}, dates, holdout_days=1)
    assert data["pass"][0]["horizons"]["15"]["non_overlap_edge"] == {"best_net_bps": 2}

"""Durability, concurrent backfills, and development-search accounting."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace

import pytest

from hft_autofactor.digest.report import ledger_counts
from hft_autofactor.eval.gating import TrialLedger, t_hurdle
from hft_autofactor.explore import BlendConfig, DevTestAuditLog, dev_test_audit_path, evaluate_blend
from hft_autofactor.explore.gp import GPConfig, SearchBrief, engine, orchestrator, pysr_search
from test_explore_orchestrator import FakeLLMBackend, setup_campaign


def records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def test_weights_and_legacy_entries(tmp_path):
    ledger = TrialLedger(tmp_path / "ledger")
    assert ledger.n_trials() == 0
    ledger.path.write_text('{"stage":"old"}\ninvalid\n{"stage":"old","n_trials_weight":"bad"}')
    for weight in [0, -1, False, True, float("nan"), float("inf"), None, "bad"]:
        with pytest.raises(ValueError, match="finite positive"):
            ledger.log("f", 1, {}, "new", {}, n_trials_weight=weight)
    assert ledger.log("f", 1, {}, "new", {}, n_trials_weight=2.01) == 3
    assert ledger.n_trials() == 6
    assert ledger.n_trials("old") == 2
    assert ledger_counts(ledger.path) == dict(total=6, by_stage=dict(old=2, unparseable=1, new=3))
    ledger.log("f", 1, {"backfill_id": "old-id"}, "old", {})
    assert not ledger.log_retroactive_estimate("old-id", factor="f", horizon_s=1, n_trials_weight=20)


def write_both(paths_and_index):
    root, i = paths_and_index
    ledger = TrialLedger(root / "ledger")
    audit = DevTestAuditLog(root / "audit")
    ledger.log(str(i), 1, {}, "search", {}, n_trials_weight=1.1)
    audit.record_touch(caller="search", identifier=str(i), horizon_s=1, n_candidates_evaluated=3,
                       val_dates=["b", "a", "b"] if i % 2 else ["c"])
    added = ledger.log_retroactive_estimate("prior", factor="f", horizon_s=1, n_trials_weight=4.2)
    touched = audit.log_retroactive_estimate("prior", identifier="f", horizon_s=1, val_dates=["a", "b"],
                                             n_candidates_evaluated=10, n_touches_estimated=4)
    return added, touched


@pytest.mark.parametrize("executor", [ThreadPoolExecutor, ProcessPoolExecutor])
def test_simultaneous_writers_and_backfills(tmp_path, executor):
    with executor(4) as pool:
        added, touched = zip(*pool.map(write_both, [(tmp_path, i) for i in range(12)]))
    assert sum(added) == sum(touched) == 1
    ledger = TrialLedger(tmp_path / "ledger")
    assert ledger.n_trials() == 29
    assert ledger.n_trials("search") == 24
    audit = DevTestAuditLog(tmp_path / "audit")
    assert audit.summary(["b", "a", "b"]) == dict(total_touches=16, split_touches=10,
        total_candidates_evaluated=46, by_caller=dict(search=12, retroactive_post_hoc_estimate=4))
    assert audit.summary()["split_touches"] == 16
    seq = candidates = 0
    splits = {}
    for row in records(audit.path):
        dates = tuple(row["val_dates"])
        weight = row.get("n_touches_weight", 1)
        seq += weight
        candidates += row["n_candidates_evaluated"]
        splits[dates] = splits.get(dates, 0) + weight
        assert (row["touch_seq"], row["split_touch_count"], row["cumulative_candidates_evaluated"]) == (
            seq, splits[dates], candidates)


def test_audit_validation(tmp_path):
    audit = DevTestAuditLog(tmp_path / "nested/audit")
    kwargs = dict(identifier="x", val_dates=[], horizon_s=1)
    assert audit.summary() == dict(total_touches=0, split_touches=0, total_candidates_evaluated=0, by_caller={})
    with pytest.raises(ValueError):
        audit.record_touch(caller="x", **kwargs, n_candidates_evaluated=-1)
    for backfill_id, weight in [("", 1), ("valid", 0)]:
        with pytest.raises(ValueError):
            audit.log_retroactive_estimate(backfill_id, **kwargs, n_touches_estimated=weight)
    assert audit.summary()["total_touches"] == 0
    assert audit.log_retroactive_estimate("prior", **kwargs)
    assert not audit.log_retroactive_estimate("prior", **kwargs, n_touches_estimated=0)


def test_campaign_search_and_screen_accounting(setup_campaign, tmp_path):
    cfg, dates, camp = setup_campaign
    ledger = TrialLedger(tmp_path / "custom/ledger")
    audit = DevTestAuditLog(tmp_path / "custom/audit")
    hashes = {}

    class RecordingBackend(FakeLLMBackend):
        model = "offline"
        temperature = 0.3

        def complete_json(self, system_prompt, user_prompt, *, tag):
            hashes[tag] = hashlib.sha256((system_prompt + "\n" + user_prompt).encode()).hexdigest()
            return super().complete_json(system_prompt, user_prompt, tag=tag)

    result = orchestrator.run_campaign(cfg, dates, replace(camp, rounds=1), RecordingBackend(),
                                       ledger=ledger, dev_audit=audit)
    gp, review, screen = records(ledger.path)
    report = result["rounds"][0]["search_report"]
    assert gp["stage"] == "explore_gp_search" and gp["n_trials_weight"] == report["distinct_evaluated"]
    assert review["stage"] == "explore_campaign_llm"
    assert review["params"]["llm"] == dict(backend_class="RecordingBackend", model="offline", temperature=0.3)
    assert review["params"]["prompt_sha256"] == dict(plan=hashes["camp_1_plan"], relay=[hashes["camp_1_relay_1"]],
                                                      distill=hashes["camp_1_distill"])
    assert review["metrics"] == dict(n_plan_seeds=2, n_relay_proposals=2, n_champions_reviewed=len(report["champions"]))
    assert review["n_trials_weight"] == sum(review["metrics"].values())
    assert screen["stage"] == "explore_screen" and screen["n_trials_weight"] == 1
    gp_touch, screen_touch = records(audit.path)
    assert gp_touch["caller"] == "run_gp_search" and gp_touch["val_dates"] == report["split"]["inner_val"]
    assert gp_touch["n_candidates_evaluated"] == len(report["validation_candidates"])
    assert screen_touch["caller"] == "screen_prototype" and screen_touch["metadata"]["horizons"] == [60]
    assert screen_touch["n_candidates_evaluated"] == 1
    assert not dev_test_audit_path(cfg).exists()


@pytest.mark.parametrize("mode,cycles", [("atoms", 550), ("native_ts", 40)])
def test_pysr_and_blend_default_paths(setup_campaign, monkeypatch, mode, cycles):
    cfg, dates, _ = setup_campaign
    brief = SearchBrief("r", "flow", ["oir", "rv_60s"], target_horizon_s=60,
                        gp_config=GPConfig(holdout_days=2))
    fit = "fit_front" if mode == "atoms" else "fit_native_ts_candidates"
    monkeypatch.setattr(pysr_search, fit, lambda *a, **kw: [dict(equation="oir", complexity=1)])
    report = pysr_search.run_pysr_search(cfg, dates, brief, search_mode=mode, niterations=3,
                                         populations=2, population_size=5).report
    blend = evaluate_blend(cfg, brief.allowed_columns, dates, 60, blend_cfg=BlendConfig(holdout_days=2, n_test_days=3))
    ledger = TrialLedger(cfg.reports_dir / "trial_ledger.jsonl")
    assert ledger.n_trials("explore_pysr_search") == 2 * (5 + 3 * cycles)
    assert ledger.n_trials("explore_blend") == 3
    assert t_hurdle(ledger.n_trials()) > t_hurdle(2)
    search, blend_touch = records(dev_test_audit_path(cfg))
    assert search["caller"] == "run_pysr_search" and search["val_dates"] == report["split"]["inner_val"]
    assert search["n_candidates_evaluated"] == len(report["validation_candidates"]) == 1
    assert blend_touch["caller"] == "evaluate_blend" and blend_touch["val_dates"] == blend.split["test_dates"]
    assert blend_touch["n_candidates_evaluated"] == 3


@pytest.mark.parametrize("backend", ["typed_gp", "pysr"])
def test_search_records_budget_before_validation(setup_campaign, monkeypatch, backend):
    cfg, dates, _ = setup_campaign
    brief = SearchBrief("r", "flow", ["oir", "rv_60s"], target_horizon_s=60,
                        gp_config=GPConfig(holdout_days=2, generations=1, population_size=8))
    ledger = TrialLedger(cfg.reports_dir / "trial_ledger.jsonl")
    module = engine if backend == "typed_gp" else pysr_search
    load_panel = module.load_panel
    split = engine.split_gp_dates(dates, holdout_days=2, embargo_days=1)

    def load(cfg, days, **options):
        if set(days) == set(split.inner_val):
            assert ledger.n_trials() > 0
            raise RuntimeError("validation unavailable")
        return load_panel(cfg, days, **options)

    monkeypatch.setattr(module, "load_panel", load)
    monkeypatch.setattr(pysr_search, "fit_front", lambda *a, **kw: [])
    search = engine.run_gp_search if backend == "typed_gp" else pysr_search.run_pysr_search
    with pytest.raises(RuntimeError, match="validation unavailable"):
        search(cfg, dates, brief)
    assert not dev_test_audit_path(cfg).exists()


@pytest.mark.parametrize("method", ["ridge", "dynamic_ridge"])
def test_blend_records_after_loading_before_scoring(setup_campaign, method, monkeypatch):
    cfg, dates, _ = setup_campaign
    bc = BlendConfig(method=method, holdout_days=2, n_test_days=3)
    ledger = TrialLedger(cfg.reports_dir / "trial_ledger.jsonl")
    audit = DevTestAuditLog.for_config(cfg)
    with pytest.raises(FileNotFoundError):
        evaluate_blend(cfg, ["missing_factor"], dates, 60, blend_cfg=bc)
    assert ledger.n_trials() == audit.summary()["total_touches"] == 0

    def fail(*args):
        assert ledger.n_trials("explore_blend") == audit.summary()["total_candidates_evaluated"] == 1
        raise RuntimeError("scoring failed")

    monkeypatch.setattr("hft_autofactor.explore.blend._scored", fail)
    with pytest.raises(RuntimeError, match="scoring failed"):
        evaluate_blend(cfg, ["oir"], dates, 60, blend_cfg=bc)

"""Synthetic fixtures only. Never depend on, or write to, market caches or real ledgers."""
import json

import numpy as np
import polars as pl
import pytest

from arbbench import protocol
from . import frozen
from .mining import Batch, Study
from .mining_inputs import Access, TrainingAdapter
from .fifo_selection import Selection
from .trial_register import ledger_path

DAYS = ("20260716", "20260717", "20260720", "20260721", "20260722", "20260723", "20260724")
A, B = DAYS[0], DAYS[-1]
X = np.arange(100, dtype=float)


def make_inputs(root, days, codes=("159915",), defect=None):
    panels, tasks = {}, []
    for day in days:
        frames = []
        for code in codes:
            x = X if code == "159915" else -X
            times = X.astype(int)*15000
            frames.append(pl.DataFrame(dict(date=day, instrument=code+".SZ", ts_ms=times, flags=0,
                oir=x, wdi=np.sin(x), rv_60s=2+np.cos(x), mid_px=5.+x/1000, bid1_qty=100+X,
                ask1_qty=np.where((X>50) & (X%2==0), 300, 100), fwd_mid_ret_60s=x/1e5)))
            ids = [f"{day}-{code}-{i}" for i in range(len(x))]
            delta = (X - 49.5) * (-1 if day == B else 1) / 10
            features = pl.DataFrame(dict(task_id=ids, ts_ms=times, l3_spread_ticks=1, l3_imb=0.))
            pairs = pl.DataFrame(dict(task_id=ids, entry_ms=2, ttl_s=1, target_qty=10000,
                maker_qty=10000*(delta>0), policy_left=0, base_left=0, delta_bp=delta,
                passive_vs_wait_bp=np.maximum(delta, 0), marked=False))
            if day == A:
                if defect == "duplicate":
                    pairs = pl.concat([pairs.head(99), pairs.head(1)])
                if defect == "missing":
                    pairs = pairs.head(99)
                if defect == "mismatch":
                    features = features.with_columns(ts_ms=pl.col("ts_ms")+1)
            part = root/"probes"/day/code
            part.mkdir(parents=True, exist_ok=True)
            hashes = {}
            for name, df in (("features", features), ("pairs", pairs)):
                path = part/(name+".parquet")
                df.write_parquet(path)
                hashes[name] = protocol.sha(path)
            tasks.append(dict(code=code, date=day, valid=len(X), hashes=hashes))
        path = root/"parquet"/f"dt={day}"/"factors.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pl.concat(frames).write_parquet(path)
        panels[day] = dict(panel_sha256=protocol.sha(path))
    for name, values in (("panels", panels), ("tasks", tasks)):
        (root/(name+".json")).write_text(json.dumps(values), encoding="utf8")
    return dict(panel_manifest=str(root/"panels.json"), task_manifest=str(root/"tasks.json"),
                probe_root=str(root/"probes"), panel_root=str(root), codes=list(codes),
                search_days=list(days[:-1]), test_days=[days[-1]], purpose="internal",
                initial={"imbalance": "oir"}, role=frozen.FILL)


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "RESULT", tmp_path/"logs")
    monkeypatch.setattr(protocol, "AF", tmp_path/"factor")


@pytest.mark.parametrize("role", [frozen.FILL, frozen.FILTER])
def test_reversal_roundtrip(tmp_path, role, monkeypatch):
    plan = dict(make_inputs(tmp_path, [A, B]), role=role)
    study = Study(plan, tmp_path/"model")
    training = study.freeze()
    assert set(training["training_receipts"]) == {A+"/159915"}
    monkeypatch.setattr(frozen, "fit", lambda *args: pytest.fail("refit on evaluation"))
    report = Study(plan, study.folder).score()["arms"]["fixed"]
    result = report["factors"][0]
    if role == frozen.FILL:
        assert result["auc"] == 0 and result["brier"] > .25
    else:
        assert result["selected_delta_bp"] == pytest.approx(-4.75)
        assert result["all_task_delta_bp"] == pytest.approx(-.2375)
        assert result["posted"] == 5
    assert report["summary"]["new"]["mean"] is None
    with pytest.raises(FileExistsError):
        study.score()


def test_rules_stay_symbol_specific_and_do_not_use_future_distribution(tmp_path):
    plan = make_inputs(tmp_path, [A, B], ("159915", "159919"))
    study = Study(plan, tmp_path/"model")
    table = Batch(study.source("search", [A])).table("oir")
    rule = frozen.fit(frozen.FILTER, table)
    assert [c.rule for c in rule.cuts] == ["only_high", "only_low"]
    first = frozen.evaluate(rule, table)
    flipped = frozen.evaluate(rule, table.with_columns(delta_bp=-pl.col("delta_bp")))
    assert first["decision_sha256"] == flipped["decision_sha256"]
    assert first["selected_delta_bp"] == -flipped["selected_delta_bp"]
    assert frozen.evaluate(rule, table.with_columns(signal=pl.lit(0.)))["posted"] == 0
    missing = frozen.evaluate(rule, table.with_columns(signal=pl.lit(float("nan"))))
    assert missing["finite"] == 0 and missing["all_task_delta_bp"] == 0
    with pytest.raises(ValueError, match="unexpected decision"):
        rule.predict(table)


def test_calibration_and_direction_frozen(tmp_path):
    study = Study(make_inputs(tmp_path, [A, B]), tmp_path/"model")
    table = Batch(study.source("search", [A])).table("oir")
    rule = frozen.fit(frozen.FILL, table.with_columns(signal=-pl.col("signal")))
    assert rule.sign == -1
    current = frozen.evaluate(rule, table)
    swapped = frozen.evaluate(rule, table.with_columns(maker_qty=10000-pl.col("maker_qty")))
    assert current["decision_sha256"] == swapped["decision_sha256"]
    assert current["auc"] == 0 and swapped["auc"] == 1
    assert frozen.evaluate(rule, table.with_columns(maker_qty=pl.lit(0)))["auc"] is None
    assert frozen.evaluate(rule, table.with_columns(signal=pl.lit(1.)))["auc"] == .5


@pytest.mark.parametrize("defect", ["missing", "duplicate", "mismatch"])
def test_bad_task_grid(tmp_path, defect):
    study = Study(make_inputs(tmp_path, [A, B], defect=defect), tmp_path/"model")
    with pytest.raises(ValueError, match="task|match"):
        study.freeze()


@pytest.mark.parametrize("purpose,day", [("search","20260901"), ("benchmark", A), ("holdout", A),
    ("internal","20260601"), ("benchmark","20260915"), ("benchmark","20261030"), ("search","20260732")])
def test_calendar_before_io(tmp_path, purpose, day):
    with pytest.raises(ValueError):
        Access(tmp_path).check(purpose, [day])


def test_late_lock_stops_schema_cache_and_scoring(tmp_path):
    study = Study(make_inputs(tmp_path, [A, B]), tmp_path/"model")
    inputs = study.source("search", [A])
    batch = Batch(inputs)
    batch.table("oir")
    ev = TrainingAdapter(inputs, frozen.FILL)
    panel = inputs.panel()
    ev.evaluate(X, panel, "", 60)
    study.freeze()
    lock = tmp_path/"explore/holdout_locks.jsonl"
    lock.parent.mkdir()
    lock.write_text(json.dumps(dict(holdout_dates=["2026-07-16"])), encoding="utf8")
    for call in (lambda: inputs.parquet_path(A), lambda: batch.table("oir"),
                 lambda: ev.evaluate(X, panel, "", 60), study.score):
        with pytest.raises(ValueError, match="locked"):
            call()


def test_lock_at_start_stops_campaign_before_schema(tmp_path, monkeypatch):
    plan = dict(make_inputs(tmp_path, DAYS), gp=dict(rounds=1, population_size=8, generations=1))
    study = Study(plan, tmp_path/"model")
    lock = protocol.AF/".local_out_satellite/explore/holdout_locks.jsonl"
    lock.parent.mkdir(parents=True)
    lock.write_text(json.dumps(dict(holdout_dates=[A])), encoding="utf8")
    monkeypatch.setattr(pl, "read_parquet", lambda *a: pytest.fail("opened a locked partition"))
    with pytest.raises(ValueError, match="unauthorized"):
        study.freeze()
    assert not study.folder.exists()


def test_tamper_and_changed_profile(tmp_path):
    plan = make_inputs(tmp_path, [A, B])
    study = Study(plan, tmp_path/"model")
    study.freeze()
    altered = dict(plan, execution=dict(target_qty=1000000))
    with pytest.raises(ValueError, match="changed freeze"):
        Study(altered, study.folder).score()
    model = study.folder/"frozen.json"
    data = json.loads(model.read_text())
    data["model"]["rules"]["oir"]["sign"] *= -1
    model.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="changed freeze"):
        study.score()


def test_no_test_read_during_fit_and_digest_rechecked(tmp_path):
    study = Study(make_inputs(tmp_path, [A,B]), tmp_path/"model")
    (tmp_path/"probes"/B/"159915/pairs.parquet").write_bytes(b"stale")
    study.freeze()
    with pytest.raises(ValueError, match="digest mismatch"):
        study.score()


@pytest.mark.parametrize("role", [frozen.FILL, frozen.FILTER])
def test_full_offline_three_arms(tmp_path, role, monkeypatch):
    from hft_autofactor.explore.gp import engine, orchestrator
    former = engine._role_validation, orchestrator.run_gp_search
    monkeypatch.setattr(engine, "get_role_evaluator", lambda *a: pytest.fail("proxy used"))
    plan = dict(make_inputs(tmp_path, DAYS), role=role, gp=dict(rounds=1, population_size=8, generations=1))
    study = Study(plan, tmp_path/"ab")
    model = study.freeze()
    assert model["proposal_validation"] == "frozen_fifo"
    assert model["inner_days"] == (DAYS[3],)
    for proposal in model["proposals"].values():
        assert proposal["checks"]
        assert all(row["proxy"] is False and row["validation_source"] == "frozen_fifo"
                   for row in proposal["checks"])
    assert len(model["proposals"]) == 3
    assert any(item["origin"] == "new" for rows in model["arms"].values() for item in rows)
    report = study.score()
    assert former == (engine._role_validation, orchestrator.run_gp_search)
    assert report["trial_receipt"]["total_raw_slots"] == 24
    assert report["trial_receipt"]["total_inner_checks"] == sum(
        len(x["checks"]) for x in model["proposals"].values())
    for arm in report["arms"].values():
        target = 0 if role == frozen.FILL else -.2375
        assert arm["summary"]["initial"]["mean"] == pytest.approx(target)
        assert arm["summary"]["combined"]["count"] == len(arm["factors"])
        if not arm["summary"]["new"]["count"]:
            assert arm["summary"]["new"]["mean"] is None


def test_training_rejections_not_scored(tmp_path, monkeypatch):
    study = Study(make_inputs(tmp_path, [A, B]), tmp_path/"ab")
    def proposals(train, initial):
        failed = dict(expression="oir", name="rejected", screen_passed=False)
        changed = dict(expression="wdi", name="changed", validated_expression="oir")
        return {"fixed": [*initial, failed, changed]}, {}
    monkeypatch.setattr(study, "proposals", proposals)
    model = study.freeze()
    assert {r["reason"] for r in model["rejected"]} == {"failed_screen", "changed_expression"}
    assert len(study.score()["arms"]["fixed"]["factors"]) == 1


def test_frozen_null_control(tmp_path):
    # Same input permutations as backtest_review/mining_review.py, using the new API.
    study = Study(make_inputs(tmp_path, [A,B]), tmp_path/"ab")
    train = Batch(study.source("search", [A])).table("oir").sort("ts_ms")
    test = Batch(study.source("internal", [B])).table("oir").sort("ts_ms")
    results = []
    rng = np.random.default_rng(42)
    for _ in range(256):
        t = train.with_columns(signal=rng.permutation(X))
        v = test.with_columns(signal=rng.permutation(X))
        results.append([frozen.evaluate(frozen.fit(role,t), v)[metric] for role,metric in
                       ((frozen.FILL, "auc"), (frozen.FILTER, "selected_delta_bp"))])
    assert np.mean(results, axis=0) == pytest.approx([.496740625, -.02951891447])


def test_fail_closed_on_missing_lock_or_day(tmp_path):
    plan = make_inputs(tmp_path, [A, B])
    with pytest.raises(FileNotFoundError):
        Study(dict(plan, locks=[str(tmp_path/"missing.jsonl")]), tmp_path/"model")
    study = Study(dict(plan, search_days=[A, DAYS[1]]), tmp_path/"model")
    with pytest.raises(ValueError, match="missing receipt"):
        study.freeze()


@pytest.mark.parametrize("role", [frozen.FILL, frozen.FILTER])
def test_fifo_veto_on_reversal(tmp_path, role):
    plan = dict(make_inputs(tmp_path, [A,B]), role=role)
    study = Study(plan, tmp_path/"model")
    train = Batch(study.source("search", [A]))
    inner = Batch(study.source("internal", [B]))
    gate = Selection(train, inner, role)
    result = gate.check_tree("oir", 1.)
    assert not result["passed"] and result["reason"] == "no_frozen_fifo_gain"
    assert result["fifo"]["rule_sha256"] == result["training_rule"]
    assert result["qual_score"] == pytest.approx(-.5 if role == frozen.FILL else -.2375)
    with pytest.raises(ValueError, match="disjoint"):
        Selection(train, Batch(study.source("internal",[A])), role)


def test_missing_inner_task_never_falls_back(tmp_path):
    plan = dict(make_inputs(tmp_path, DAYS), gp=dict(rounds=1, population_size=8, generations=1))
    (tmp_path/"probes"/DAYS[3]/"159915/pairs.parquet").write_bytes(b"corrupt")
    study = Study(plan,tmp_path/"model")
    with pytest.raises(ValueError, match="digest mismatch"):
        study.freeze()
    assert not (study.folder/"frozen.json").exists()
    rows = [json.loads(line) for line in ledger_path().read_text().splitlines()]
    assert [r["event"] for r in rows] == ["start", "failed"]
    assert rows[-1]["total_planned_slots"] == 24
    assert rows[-1]["total_raw_slots"] == 0


def test_cross_folder_overlaps_before_benchmark_read(tmp_path):
    # No benchmark data on disk. Only the reservation layer sees these calendar keys.
    from .trial_register import register
    plan = dict(make_inputs(tmp_path,[A,B]), purpose="benchmark", test_days=["20260901","20260902"])
    first = Study(plan,tmp_path/"a")
    register("attempt", first, score_rules=2)
    second = Study(dict(plan, role=frozen.FILTER, test_days=["20260902","20260903"]),tmp_path/"b")
    with pytest.raises(ValueError, match="already reserved"):
        register("attempt",second,score_rules=2)
    third = Study(dict(plan, test_days=["20260903"]),tmp_path/"c")
    assert register("attempt",third,score_rules=4)["total_score_rules"] == 6


def test_repeated_training_evaluation_is_counted(tmp_path):
    plan = make_inputs(tmp_path, [A,B])
    for i in range(2):
        study = Study(plan, tmp_path/f"run{i}")
        study.freeze()
        receipt = study.score()["trial_receipt"]
        assert receipt["prior_overlapping_attempts"] == i
        assert receipt["total_score_rules"] == i+1


def test_corrupt_ledger_stops_before_open(tmp_path):
    study = Study(make_inputs(tmp_path,[A,B]), tmp_path/"run")
    study.freeze()
    with ledger_path().open("a") as f:
        f.write("incomplete{\n")
    with pytest.raises(ValueError, match="unreadable trial ledger"):
        study.score()
    assert not (study.folder/"report.json").exists()

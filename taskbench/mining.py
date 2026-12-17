"""Guarded typed-GP proposals and frozen taskbench validation. See MINING.md."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import polars as pl

from arbbench import protocol
from hft_autofactor.explore.gp import dag_ab_benchmark as ab, orchestrator as orch
from hft_autofactor.explore.gp.ast_node import canonical_key
from hft_autofactor.explore.gp.fitness import PanelCache, split_gp_dates
from . import frozen, fifo_selection, trial_register
from .trial_register import register
from .mining_inputs import Access, Inputs, Profile, TrainingAdapter


def version():
    gp = Path(orch.__file__).parent
    files = [Path(__file__), Path(frozen.__file__), Path(__file__).with_name("mining_inputs.py"),
             Path(fifo_selection.__file__), Path(trial_register.__file__),
             *sorted(gp.glob("*.py")), gp.parents[1]/"eval/ic.py"]
    return frozen.digest([pl.__version__, np.__version__, *(protocol.sha(p) for p in files)])


def write_new(path, record):
    text = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)
    with path.open("x", encoding="utf8") as stream:
        stream.write(text + "\n")


class Study:
    def __init__(self, plan, folder):
        self.plan, self.folder = plan, Path(folder)
        self.access = Access(Path(plan["panel_root"]), tuple(map(Path, plan.get("locks", []))))
        self.profile = Profile(tuple(plan["codes"]), **plan.get("execution", {}))
        if plan["role"] not in (frozen.FILL, frozen.FILTER):
            raise ValueError("only maker_fill_pred and maker_filter support frozen scoring")
        self.role = plan["role"]
        self.search_days = self.access.check("search", plan["search_days"])
        self.test_days = self.access.check(plan["purpose"], plan["test_days"])
        if plan["purpose"] not in ("internal", "benchmark") or self.search_days[-1] >= self.test_days[0]:
            raise ValueError("evaluation must strictly follow search")
        self.search_options = plan.get("gp")
        self.inner_days = ()
        self.inner_receipts = {}
        if self.search_options is not None:
            split = split_gp_dates(self.search_days, holdout_days=0, embargo_days=1)
            self.train_days = split.inner_train
            self.inner_days = split.inner_val
            self.proposal_days = (*split.inner_train, *split.inner_val)
        else:
            self.train_days = self.proposal_days = self.search_days

    def source(self, purpose, days):
        return Inputs(self.access, Path(self.plan["probe_root"]), Path(self.plan["panel_manifest"]),
                      Path(self.plan["task_manifest"]), self.profile, purpose, days)

    def proposals(self, train, initial):
        if self.search_options is None:
            return {"fixed": initial}, {}
        opts = self.search_options
        cfg = self.source("search", self.proposal_days)
        # Check panel identities and exact universe before the first GP schema read.
        cfg.panel()
        training = Batch(train)
        inner = self.source("internal", self.inner_days)
        validation = Batch(inner)
        self.inner_receipts = inner.receipts
        if {**train.receipts, **inner.receipts} != cfg.receipts:
            raise ValueError("GP and FIFO manifests differ")
        seed = opts.get("seed", 42)
        evaluator = TrainingAdapter(train, self.role)
        pools, diagnostics = {}, {}
        for arm in ab._ARMS:
            cfg.check()
            root = self.folder/arm.name
            root.mkdir()
            campaign = orch.CampaignConfig(
                rounds=opts["rounds"], population_size=opts["population_size"], generations=opts["generations"],
                seed=seed, target_horizon_s=60, target_role=self.role, holdout_days=0, embargo_days=1,
                allowed_backends=("typed_gp",), auto_screen=False, enable_role_gp_fitness=True,
                enable_dag_retriever=arm.enable_dag_retriever, dag_sampling_strategy=arm.dag_sampling_strategy,
                emit_dir=root/"specs", memory_path=root/"memory.json")
            ab.ResearchMemory(admitted_factors=initial).save(campaign.memory_path)
            ledger = ab.TrialLedger(root/"trial_ledger.jsonl")
            gate = fifo_selection.Selection(training, validation, self.role)
            result, checks = gate.run(cfg, self.search_days, campaign,
                ab.DeterministicCampaignLLM(seed, initial_admitted=initial), ledger=ledger,
                dev_audit=ab.DevTestAuditLog(root/"proposal_audit.jsonl"), role_evaluator=evaluator)
            memory = ab.ResearchMemory.load(campaign.memory_path)
            summary = ab._search_summary(campaign, result, memory, ledger, len(initial))
            diagnostics[arm.name] = dict(**summary, checks=checks)
            register("arm", self, arm=arm.name, raw_slots=summary["raw_evals"],
                     weighted_trials=summary["ledger_total_weight"], inner_checks=len(checks),
                     passed=sum(r["passed"] for r in checks))
            pools[arm.name] = memory.admitted_factors
        return pools, diagnostics

    def freeze(self):
        self.access.check("search", self.search_days)
        self.folder.mkdir(parents=True, exist_ok=False)
        gp = self.search_options
        slots = len(ab._ARMS)*gp["rounds"]*gp["population_size"]*gp["generations"] if gp else 0
        register("start", self, planned_slots=slots, initial=len(self.plan["initial"]))
        try:
            result = self._freeze()
        except Exception as exc:
            register("failed", self, stage="freeze", error=type(exc).__name__)
            raise
        register("freeze", self, model=frozen.digest(result), rules=len(result["rules"]))
        return result

    def _freeze(self):
        train = self.source("search", self.train_days)
        initial = [dict(name=name, expression=expr, columns=sorted(ab._factor_tree(expr).columns))
                   for name, expr in self.plan["initial"].items()]
        if len(set(canonical_key(ab._factor_tree(r["expression"])) for r in initial)) != len(initial):
            raise ValueError("duplicate warm start")
        protocol.record("frozen_task_fit", "panel", self.search_days,
                        target_role=self.role, plan=frozen.digest(self.plan))
        pools, diagnostics = self.proposals(train, initial)
        # Every arm finishes generating candidates before the evaluation partitions are opened.
        batch = Batch(train)
        accepted, rejected, rules = {}, [], {}
        for arm, rows in pools.items():
            accepted[arm] = []
            passed = fifo_selection.verified_new_rules(diagnostics.get(arm, {}).get("checks", []))
            for item in rows:
                expr = item["expression"]
                origin = "new" if item.get("spec_path") else "initial"
                entry = dict(name=item["name"], expression=expr, origin=origin)
                if item.get("screen_passed") is False or item.get("causality_ok") is False:
                    rejected.append(dict(**entry, arm=arm, reason="failed_screen"))
                    continue
                if item.get("validated_expression", expr) != expr:
                    rejected.append(dict(**entry, arm=arm, reason="changed_expression"))
                    continue
                key = canonical_key(ab._factor_tree(expr))
                table = batch.table(expr)
                if origin == "new":
                    path = Path(item["spec_path"])
                    proto = orch.load_prototype_spec(path)
                    entry["source"] = path.relative_to(self.folder).as_posix()
                    entry["source_sha256"] = protocol.sha(path)
                    if not batch.verify_emission(expr, proto):
                        rejected.append(dict(**entry, arm=arm, reason="prefix_or_compilation"))
                        continue
                if key not in rules:
                    try:
                        rules[key] = asdict(frozen.fit(self.role, table))
                    except ValueError as exc:
                        rejected.append(dict(**entry, arm=arm, reason=str(exc)))
                        continue
                if origin == "new" and (key, frozen.digest(rules[key])) not in passed:
                    raise ValueError("candidate not approved by identical FIFO rule")
                accepted[arm].append(dict(**entry, rule=key))
        if not rules:
            write_new(self.folder/"rejected.json", rejected)
            raise ValueError("no identifiable training rules")
        self.access.check("search", self.search_days)
        model = dict(plan_sha256=frozen.digest(self.plan), implementation=version(), role=self.role,
                     train_days=self.train_days, training_receipts=train.receipts,
                     proposal_validation="frozen_fifo" if diagnostics else None, proposals=diagnostics,
                     inner_days=self.inner_days, inner_receipts=self.inner_receipts,
                     arms=accepted, rejected=rejected, rules=rules)
        write_new(self.folder/"plan.json", self.plan)
        write_new(self.folder/"frozen.json", dict(model=model, sha256=frozen.digest(model)))
        return model

    def score(self):
        self.access.check("search", self.search_days)
        self.access.check(self.plan["purpose"], self.test_days)
        packet = json.loads((self.folder/"frozen.json").read_text(encoding="utf8"))
        model = packet["model"]
        if (frozen.digest(model) != packet["sha256"] or model["implementation"] != version() or
                model["plan_sha256"] != frozen.digest(self.plan)):
            raise ValueError("changed freeze, implementation or plan")
        for rows in model["arms"].values():
            for row in rows:
                if "source" in row and protocol.sha(self.folder/row["source"]) != row["source_sha256"]:
                    raise ValueError("emitted source changed")
        # Record even a failed attempt. Retries require a fresh study directory.
        purpose = self.plan["purpose"]
        write_new(self.folder/"attempt.json", dict(sha256=packet["sha256"], days=self.test_days))
        receipt = register("attempt", self, model=packet["sha256"], score_rules=len(model["rules"]))
        try:
            result = self._score(packet, receipt)
        except Exception as exc:
            register("failed", self, stage="score", error=type(exc).__name__)
            raise
        register("score", self, model=packet["sha256"], report=frozen.digest(result))
        return result

    def _score(self, packet, receipt):
        purpose, model = self.plan["purpose"], packet["model"]
        protocol.record("frozen_task_score", "panel", self.test_days, target_role=self.role,
                        purpose=purpose, model=packet["sha256"], candidates=len(model["rules"]))
        inputs = self.source(purpose, self.test_days)
        batch = Batch(inputs)
        reports = {}
        for name, rows in model["arms"].items():
            metrics = []
            for item in rows:
                rule = frozen.Frozen.restore(model["rules"][item["rule"]])
                table = batch.table(item["expression"])
                metrics.append(dict(**item, **frozen.evaluate(rule, table),
                                    by_day={d:frozen.evaluate(rule, table.filter(pl.col("date")==d))
                                            for d in self.test_days}))
            reports[name] = dict(factors=metrics, summary=summarize(metrics, self.role))
        self.access.check("search", self.search_days)
        inputs.check()
        report = dict(purpose=purpose, days=self.test_days, role=self.role, receipts=inputs.receipts,
                      freeze_sha256=packet["sha256"], arms=reports, trial_receipt=receipt)
        write_new(self.folder/"report.json", report)
        return report


class Batch:
    def __init__(self, inputs):
        self.inputs = inputs
        panel = inputs.panel()
        self.grid = inputs.aligned(panel)
        self.features = panel.drop(c for c in panel.columns if c.startswith("fwd_"))
        self.cache = None

    def table(self, expr):
        self.inputs.check()
        tree = ab._factor_tree(expr)
        if self.cache is None:
            # PanelCache requires a label slot even for pure tree evaluation.
            clean = self.features.with_columns(fwd_mid_ret_60s=pl.lit(0.))
            self.cache = PanelCache(clean, set(clean.columns) & set(orch.COLUMN_TYPES), [], 60)
        values = self.cache.evaluate(tree)
        valid = self.cache.good
        x = np.where(valid, values, np.nan)[self.grid["_row"].to_numpy()]
        self.inputs.check()
        return self.grid.with_columns(signal=x)

    def verify_emission(self, expression, proto):
        self.inputs.check()
        expected = self.cache.evaluate(ab._factor_tree(expression))
        actual = orch._eval_proto_on_panel(proto, self.features)
        if not np.allclose(expected, actual, equal_nan=True, rtol=1e-7, atol=1e-10):
            return False
        for group in self.cache.groups:
            size = group.stop-group.start
            prefix = self.features.slice(group.start, size//2)
            if not np.allclose(actual[group][:size//2], orch._eval_proto_on_panel(proto, prefix),
                               equal_nan=True, rtol=1e-7, atol=1e-10):
                return False
        return True


def summarize(rows, role):
    key = "auc" if role == frozen.FILL else "all_task_delta_bp"
    out = {}
    for subset in ("initial", "new", "combined"):
        group = [row for row in rows if subset == "combined" or row["origin"] == subset]
        scores = [row[key] for row in group if row[key] is not None]
        out[subset] = dict(count=len(group), valid=len(scores), metric=key,
                           mean=float(np.mean(scores)) if scores else None)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "score"])
    parser.add_argument("plan", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    study = Study(json.loads(args.plan.read_text(encoding="utf-8-sig")), args.folder)
    if args.action == "freeze":
        print("Frozen rules:", len(study.freeze()["rules"]))
    else:
        print(json.dumps({k:v["summary"] for k,v in study.score()["arms"].items()}, indent=2))


if __name__ == "__main__":
    main()

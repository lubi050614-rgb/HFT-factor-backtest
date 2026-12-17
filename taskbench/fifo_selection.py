"""Candidate selection on a disjoint FIFO partition inside the typed-GP search."""
from dataclasses import asdict
from types import FunctionType

import numpy as np
from hft_autofactor.explore.gp import engine, orchestrator
from hft_autofactor.explore.gp.ast_node import canonical_key, to_expr_str

from . import frozen


def _bind(fn, name, replacement):
    """Bind one upstream dependency to this call only, without patching shared module state.

    The upstream RoleEvaluator only sees a vector. Its validation call site is the
    first place where both the tree and its training metrics are available.
    """
    if name not in fn.__code__.co_names or not callable(fn.__globals__.get(name)):
        raise RuntimeError(f"unsupported GP integration point {name}")
    bound = FunctionType(fn.__code__, {**fn.__globals__, name: replacement},
                         fn.__name__, fn.__defaults__, fn.__closure__)
    bound.__kwdefaults__ = fn.__kwdefaults__
    return bound


class Selection:
    def __init__(self, train, validation, role):
        a, b = train.inputs, validation.inputs
        if (a.purpose != "search" or b.purpose != "internal" or a.profile != b.profile
                or max(a.days) >= min(b.days)):
            raise ValueError("expected disjoint chronological FIFO partitions with identical execution")
        self.train, self.validation, self.role = train, validation, role
        self.calls = 0

    def check_tree(self, expr, train_quality):
        # Fit the rule only on the search partition. A bad partition must propagate,
        # whereas a factor with undefined training tails is a normal rejection.
        table = self.train.table(expr)
        try:
            rule = frozen.fit(self.role, table)
        except ValueError as exc:
            return dict(passed=False, reason=str(exc), qual_score=0.)
        trained = frozen.evaluate(rule, table)
        test = frozen.evaluate(rule, self.validation.table(expr))
        info = dict(train_score=trained, fifo=test, training_rule=frozen.digest(asdict(rule)))
        if self.role == frozen.FILL:
            quality = (test["auc"] if test["auc"] is not None else .5) - .5
            gain = trained["auc"] - .5
        else:
            quality, gain = test["all_task_delta_bp"], trained["all_task_delta_bp"]
        reason = "pass"
        if test["finite"] < 20:
            reason = "insufficient_fifo_support"
        elif train_quality <= 0 or gain <= 0:
            reason = "nonpositive_training_score"
        elif quality <= 0:
            reason = "no_frozen_fifo_gain"
        elif self.role == frozen.FILTER and test["extra_incomplete_rate"] > 0:
            reason = "more_unfinished_tasks"
        return dict(**info, qual_score=quality, passed=reason=="pass", reason=reason)

    def validate(self, node, cache, panel, evaluator, role, train):
        if (role != self.role or evaluator.inputs is not self.train.inputs or
                tuple(cache.dates) != self.validation.inputs.days):
            raise ValueError("GP validation split or role mismatch")
        self.train.inputs.check()
        self.validation.inputs.check()
        metrics = {**cache.ic_metrics(node), **cache.quality(node)}
        expr = to_expr_str(node)
        result = self.check_tree(expr, train["qual_score"])
        if not engine._quality_pass(metrics):
            result.update(passed=False, reason="panel_quality")
        if "fifo" in result:
            # Guard against a drift between the GP engine and deployed tree execution.
            grid = self.validation.grid
            x = np.where(cache.good, cache.evaluate(node), np.nan)[grid["_row"].to_numpy()]
            if not np.allclose(x, self.validation.table(expr)["signal"].to_numpy(), equal_nan=True):
                raise ValueError("GP and frozen factor values differ")
        self.calls += 1
        metrics.update(result, proxy=False, validation_source="frozen_fifo")
        return metrics, result["passed"], None

    def run(self, *args, **kwargs):
        search = _bind(engine.run_gp_search, "_role_validation", self.validate)
        campaign = _bind(orchestrator.run_campaign, "run_gp_search", search)
        result = campaign(*args, **kwargs)
        rows = []
        for round_ in result["rounds"]:
            report = round_["search_report"]
            for item in report["validation_candidates"]:
                val = item["validation"]
                if val.get("validation_source") != "frozen_fifo" or val["proxy"]:
                    raise RuntimeError("validation bypassed FIFO gate")
                rows.append(dict(round=round_["round_id"], expression=item["expression"],
                                 fitness=item["fitness"], **val))
        if len(rows) != self.calls:
            raise RuntimeError("incomplete GP validation audit")
        return result, rows


def verified_new_rules(candidates):
    """Only the identical rule that passed inner validation may be scored later."""
    from hft_autofactor.explore.gp.dag_ab_benchmark import _factor_tree
    return {(canonical_key(_factor_tree(r["expression"])), r["training_rule"])
            for r in candidates if r["passed"]}

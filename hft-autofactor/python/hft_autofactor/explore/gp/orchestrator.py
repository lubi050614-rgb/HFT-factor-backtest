"""Plan, search, distill and screen development-only factor campaigns."""
from collections.abc import Sequence
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import polars as pl

from ..dev_audit import DevTestAuditLog
from ...eval.gating import TrialLedger
from ...eval.ic import label_column
from ...ingest import factor_columns, load_panel
from ..complexity import audit_spec_complexity
from ..layout import sanitize_for_json
from ..registry import _RESERVED_COLUMNS, load_prototype_spec
from ..runner import run_prototype
from ..screen import ScreenConfig, screen_prototype
from .ast_node import (accepts, allowed_root_types_for_role, compile_to_prototype_source, parse_expression,
                       to_expr_str)
from .dag_retriever import (FactorNode, FactorRole, HFTBayesianRetriever, RoleEvaluator, format_lineage_context,
                            get_role_evaluator, train_metrics_only)
from .engine import GPConfig, SearchBrief, _parse_seed, run_gp_search
from .fitness import PanelCache, split_gp_dates
from .llm_backend import LLMBackend
from .memory import ResearchMemory, compute_pool_spectral_health, compute_slice_ic_blindspots
from .operators import OPERATORS
from .pysr_compiler import compile_pysr_prototype, eval_ts_math_np
from .pysr_env import pysr_available
from .pysr_loss import TARGET_MODES
from .pysr_macros import build_macro_synthesis_prompt, parse_llm_macro_proposals
from .pysr_search import run_pysr_search
from .pysr_ts import check_ts_expr_types
from .types import ALLOWED_WINDOWS, COLUMN_TYPES, ColType


@dataclass
class CampaignConfig:
    rounds: int = 3
    target_horizon_s: int = 900
    holdout_days: int = 20
    embargo_days: int = 1
    allowed_backends: tuple[str, ...] = ("typed_gp", "pysr")
    relay_epochs: int = 1
    auto_screen: bool = False
    max_cols_per_brief: int = 6
    seed: int = 42
    emit_dir: Path = Path("gp_campaign_specs")
    memory_path: Path = Path("gp_research_memory.json")
    base_library_factors: tuple[str, ...] = ()
    population_size: int = 120
    generations: int = 18
    max_depth: int = 4
    max_nodes: int = 12
    max_cols: int = 4
    top_k: int = 5
    pysr_iterations: int = 15
    pysr_maxsize: int = 12
    round_prefix: str = "camp"
    screen_cfg: ScreenConfig | None = None
    fitness_mode: str = "legacy"
    pysr_loss_mode: str = "corr"
    pysr_target_mode: str = "raw"
    target_role: str = "predictive"
    enable_dag_retriever: bool = False
    dag_sampling_strategy: str = "softmax"
    dag_temperature: float = 1.0
    dag_gamma: float = 0.25
    dag_omega: float = 0.20
    pysr_search_mode: str = "atoms"
    enable_dag_macro_synthesis: bool = False
    enable_role_gp_fitness: bool = False

    def __post_init__(self):
        self.target_role = FactorRole(self.target_role).value
        for name in ("enable_dag_retriever", "enable_dag_macro_synthesis", "enable_role_gp_fitness"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")
        if self.pysr_search_mode not in ("atoms", "native_ts"):
            raise ValueError("invalid pysr_search_mode")
        self.make_retriever()  # Validate even when retrieval is disabled.
        if self.fitness_mode not in ("legacy", "map"):
            raise ValueError("invalid fitness_mode")
        if self.pysr_target_mode not in TARGET_MODES:
            raise ValueError("invalid pysr_target_mode")
        if self.pysr_loss_mode not in ("corr", "block_icir"):
            raise ValueError("invalid pysr_loss_mode")
        if not self.allowed_backends or set(self.allowed_backends) - {"typed_gp", "pysr"}:
            raise ValueError("allowed_backends must contain typed_gp or pysr")
        if self.rounds < 1 or self.max_cols_per_brief < 2 or self.relay_epochs < 1:
            raise ValueError("invalid round, column or relay budget")
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", self.round_prefix):
            raise ValueError("invalid round_prefix")

    def make_retriever(self) -> HFTBayesianRetriever:
        return HFTBayesianRetriever(gamma=self.dag_gamma, omega=self.dag_omega,
                                    temperature=self.dag_temperature,
                                    sampling_strategy=self.dag_sampling_strategy)


def discover_available_columns(cfg, sample_date: str) -> list[str]:
    return sorted(COLUMN_TYPES.keys() & pl.read_parquet_schema(cfg.parquet_path(sample_date)).keys())


def _llm_provenance(llm):
    return dict(backend_class=type(llm).__name__, model=getattr(llm, "model", None),
                temperature=getattr(llm, "temperature", None))


def _prompt_hash(system, prompt):
    return hashlib.sha256(f"{system}\n{prompt}".encode("utf-8")).hexdigest()


def _prompt(instruction, **context):
    return instruction + "\n" + json.dumps(context, ensure_ascii=False, sort_keys=True, allow_nan=False)


_ROLE_REVIEW = {
    "predictive": "Does lagged IC persist and does the sign agree across ETFs?",
    "taker": "Do sparse tail triggers retain positive net edge after spread costs across days?",
    "maker_filter": "Does matched quote quality gain justify the admission and incomplete rates?",
    "maker_fill_pred": "Do queue depletion AUC and fill probability calibration support quoting?",
    "maker_toxicity": "Do the top 10% of alerts avoid adverse moves versus random alerts?",
    "arb_risk": "Do the top 10% of alerts avoid second-leg tail losses versus random alerts?",
}


def build_plan_prompt(memory_summary, available_columns, available_ops, allowed_backends, round_id,
                      horizon_s, max_cols_per_brief, lineage_context: dict | None = None,
                      target_role: str = "predictive"):
    context = {}
    if target_role != "predictive" or lineage_context is not None:
        context.update(target_role=target_role, objective=_ROLE_REVIEW[target_role])
    if lineage_context is not None:
        context["lineage_context"] = lineage_context
        # Historical free text and rejection summaries may discuss later partitions.
        memory_summary = {k: memory_summary[k] for k in ("pool_diagnostics", "n_rounds",
                          "underexplored_columns", "total_effective_trials", "total_raw_evals")
                          if k in memory_summary}
    return _prompt('Plan one causal search. Use the lessons and underexplored columns. Select at least '
        'two columns within budget. Return {"backend":"typed_gp"|"pysr","theme":str,"allowed_columns":'
        '[str],"allowed_ops":[str]|null,"seed_expressions":[str],"rationale":str}.',
        round_id=round_id, horizon_s=horizon_s, max_cols_per_brief=max_cols_per_brief,
        allowed_backends=list(allowed_backends), available_columns=list(available_columns),
        column_types={c: COLUMN_TYPES[c].value for c in available_columns}, available_ops=available_ops,
        windows=ALLOWED_WINDOWS, memory=memory_summary, **context)


def build_relay_prompt(brief, epoch_summary, available_ops, failed_tombstones: Sequence[str] | None = None):
    details = brief.to_dict()
    context = {}
    if failed_tombstones:
        context["failed_tombstones"] = list(failed_tombstones[:20])
        details.pop("failed_tombstones", None)
    if brief.parent_seeds or failed_tombstones:
        details["gp_config"].pop("holdout_days", None)
    return _prompt('Suggest diverse typed seeds within the brief. Return {"seed_expressions":[str],'
                   '"rationale":str}.', brief=details, epoch_summary=epoch_summary,
                   available_ops=available_ops, windows=ALLOWED_WINDOWS, **context)


def build_distill_prompt(brief, backend, champion_rows, lineage_context: dict | None = None,
                         target_role: str = "predictive"):
    context = {}
    details = brief.to_dict()
    question = ('Is turnover (train.ac1) suitable '
                f'for h={brief.target_horizon_s}s? Does validation support plateau robustness?')
    if target_role != "predictive" or lineage_context is not None:
        question = _ROLE_REVIEW[target_role]
        context["target_role"] = target_role
    if lineage_context is not None:
        context["lineage_context"] = lineage_context
        details["gp_config"].pop("holdout_days", None)
        champion_rows = [dict({k: row[k] for k in ("expression", "columns", "atoms") if k in row},
                              train=train_metrics_only(row.get("train", {}))) for row in champion_rows]
    return _prompt('For each zero-based index: What economic mechanism explains '
        f'the sign? Can Occam simplification preserve that mechanism? {question} '
        "Does each expression's actual columns/operators match its claimed mechanism? "
        'Return {"decisions":[{"index":0,"decision":"admit"|"veto","name":"snake_case","mechanism":str,'
        '"expr_matches_mechanism":true|false,"inspiration":str,"simplified_expression":null|str,'
        '"veto_reason":str}],"lessons":str}.',
        brief=details, backend=backend, champions=champion_rows, **context)


def _strings(value, field):
    if not isinstance(value, list) or any(not isinstance(x, str) for x in value):
        raise ValueError(f"{field} must be an array of strings")
    return list(dict.fromkeys(value))


def _route(requested, allowed):
    if requested == "pysr":
        if requested not in allowed:
            return "typed_gp", "pysr disabled by allowed_backends"
        if not pysr_available():
            return "typed_gp", "pysr unavailable"
    if requested not in allowed:
        raise ValueError(f"invalid backend selection: {requested!r}")
    return requested, None


def _prototype_name(value, reserved, emit_dir):
    name = re.sub("[^a-z0-9]+", "_", str(value).lower()).strip("_") or "factor"
    if not name[0].isalpha() or name.startswith("fwd_"):
        name = "gp_" + name
    stem = name
    index = 1
    while name in reserved or (emit_dir / f"{name}.py").exists():
        index += 1
        name = f"{stem}_{index}"
    return name


def _emit(node, decision, brief, backend, path, target_type=ColType.DIR):
    gp = brief.gp_config
    metadata = dict(name=path.stem, mechanism=decision.get("mechanism", ""),
                    inspiration=decision.get("inspiration", ""), max_cols=gp.max_cols)
    if backend == "pysr":
        expression = node.expr_str
        source = compile_pysr_prototype(expression, atom_nodes=node.atom_nodes,
                                        atom_scaling=node.atom_scaling, macro_operators=node.macro_operators,
                                        **metadata)
    else:
        limits = dict(max_depth=gp.max_depth, max_nodes=gp.max_nodes, max_cols=gp.max_cols,
                      target_type=target_type)
        if decision.get("simplified_expression"):
            try:
                node = _parse_seed(decision["simplified_expression"],
                    {c: COLUMN_TYPES[c] for c in brief.allowed_columns},
                    OPERATORS if brief.allowed_ops is None else brief.allowed_ops, limits)
            except ValueError:
                pass  # Preserve the validated champion when the suggestion violates the brief.
        expression = to_expr_str(node)
        source = compile_to_prototype_source(node, max_depth=gp.max_depth, max_nodes=gp.max_nodes,
                                             target_type=target_type, **metadata)
    with path.open("x", encoding="utf-8") as output:
        output.write(source)
    try:
        proto = load_prototype_spec(path)
        audit = audit_spec_complexity(path, max_cols=gp.max_cols)
        if not audit["passed"]:
            raise ValueError(f"complexity audit failed: {audit}")
    except Exception:
        path.unlink()
        raise
    return proto, expression, audit["cols"]


def _screen(cfg, dates, proto, brief, campaign, **audit_options):
    dev = dates[:-campaign.holdout_days] if campaign.holdout_days else dates
    run = run_prototype(cfg, proto, dev, overwrite=True)
    if run.status != "ok":
        return dict(causality_ok=False, screen_status=run.status, screen_passed=False, oos_ic=None)
    sc = replace(campaign.screen_cfg or ScreenConfig(embargo_days=campaign.embargo_days),
                 holdout_days=campaign.holdout_days)
    report = screen_prototype(cfg, proto, dates, horizons=[brief.target_horizon_s], screen_cfg=sc,
                              library_factors=brief.library_factors, **audit_options)
    return dict(causality_ok=True, screen_status=report.status, screen_passed=report.passed,
                oos_ic=report.horizons[0]["oos_mean_ic"] if report.horizons else None)


def _distill(cfg, dates, campaign, brief, backend, result, review, reserved, **audit_options):
    decisions = {}
    rows = result.report["champions"]
    for decision in review.get("decisions", []):
        index = decision.get("index")
        if type(index) is not int or not 0 <= index < len(rows) or index in decisions:
            raise ValueError(f"invalid or repeated distillation index {index!r}")
        if decision.get("decision") not in ("admit", "veto"):
            raise ValueError(f"invalid decision for champion {index}")
        decisions[index] = decision

    admitted, vetoed = [], []
    prototypes = {}
    for index, (node, row) in enumerate(zip(result.champions, rows, strict=True)):
        decision = decisions.get(index, {})
        candidate = dict(expression=row["expression"], columns=(row["columns"] if backend == "pysr"
                                                                else sorted(node.columns)))
        if decision.get("decision") != "admit":
            vetoed.append(dict(**candidate, reason=decision.get("veto_reason") or "no admission decision"))
            continue
        if decision.get("expr_matches_mechanism") is False:
            vetoed.append(dict(**candidate, reason="mechanism_mismatch"))
            continue
        name = _prototype_name(decision.get("name") or f"{brief.round_id}_{index}", reserved, campaign.emit_dir)
        path = campaign.emit_dir / f"{name}.py"
        try:
            proto, expression, columns = _emit(node, decision, brief, backend, path,
                                               allowed_root_types_for_role(campaign.target_role))
        except (SyntaxError, ValueError, TypeError) as exc:
            vetoed.append(dict(**candidate, reason=f"audit_fail: {exc}"))
            continue
        validation = row["validation"]
        item = dict(name=name, expression=expression, columns=columns, mechanism=proto.mechanism,
                    validated_expression=candidate["expression"], val_ic=validation.get("mean_ic"),
                    val_icir=validation.get("icir"), screen_passed=None, spec_path=str(path))
        if row.get("lineage_parent_ids"):
            item["lineage_parent_ids"] = row["lineage_parent_ids"]
        if backend == "pysr" and accepts(allowed_root_types_for_role(campaign.target_role), ColType.MAG):
            types = {k: v.out_type for k, v in node.atom_nodes.items()}
            if not check_ts_expr_types(expression, types, node.macro_operators):
                item["root_type"] = ColType.MAG.value
        if campaign.auto_screen:
            item.update(_screen(cfg, dates, proto, brief, campaign, **audit_options))
        admitted.append(item)
        prototypes[name] = proto
        reserved.add(name)
    return admitted, vetoed, prototypes


def _eval_proto_on_panel(proto, sorted_panel) -> np.ndarray:
    parts = []
    for _, group in sorted_panel.group_by("date", "instrument", maintain_order=True):
        values = proto.compute(group).cast(pl.Float64).to_numpy()
        if values.shape != (group.height,):
            raise ValueError(f"{proto.name} returned values misaligned with its panel group")
        parts.append(values)
    arr = np.concatenate(parts)
    arr[~np.isfinite(arr)] = np.nan
    return arr


class _CampaignDAG:
    """Keep aligned samples in memory for this training split only."""

    def __init__(self, campaign, memory, train_panel, label_col, arrays, role_evaluator=None):
        self.role = campaign.target_role
        self.horizon = campaign.target_horizon_s
        self.panel = train_panel
        self.label = label_col
        self.retriever = campaign.make_retriever()
        self.evaluator = get_role_evaluator(self.role) if role_evaluator is None else role_evaluator
        self.dag = memory.get_dag()
        self.vectors: dict[str, np.ndarray] = {}
        self.masks: dict[str, np.ndarray] = {}
        # Admissions from rounds with retrieval disabled may not be in the persisted graph.
        loaded = {}
        for item in memory.admitted_factors:
            node = self.dag.add_node(FactorNode.from_admitted(item))
            if item["name"] in arrays:
                loaded[node.node_id] = arrays[item["name"]]
        cache = None
        for node in self.dag.nodes.values():
            node.role_scores.pop(self.role, None)  # Never reuse a score from an earlier split.
            values = loaded.get(node.node_id)
            if values is None:
                try:
                    tree = parse_expression(node.expression, target_type=allowed_root_types_for_role(self.role),
                                            max_depth=100, max_nodes=1000)
                except ValueError:
                    continue
                if not tree.columns.issubset(train_panel.columns):
                    continue
                if cache is None:
                    cache = PanelCache(train_panel, COLUMN_TYPES.keys() & set(train_panel.columns), [], self.horizon)
                values = cache.evaluate(tree)
            self._score(node, values)

    def _score(self, node: FactorNode, values: np.ndarray, *, parents=None, round_id="") -> None:
        result = self.evaluator.evaluate(values, self.panel, self.label, self.horizon)
        node.role_scores[self.role] = result.score_dict()
        if parents is not None:
            # A canonical duplicate retains its original id and lineage.
            node = self.dag.add_node(node, parent_ids=parents, role=self.role, round_id=round_id)
        if result.behavior_vector is not None:
            self.vectors[node.node_id] = result.behavior_vector
        else:
            self.vectors.pop(node.node_id, None)
        if result.trigger_mask is not None:
            self.masks[node.node_id] = result.trigger_mask

    def retrieve(self, seed):
        selection = self.retriever.select(self.dag, self.role, seed=seed,
                                          behavior_vectors=self.vectors, trigger_masks=self.masks)
        parents, posterior = [], {}
        context = dict(target_role=self.role, sampling_strategy=self.retriever.sampling_strategy,
                       selected_parents=[])
        if selection:
            parents = list(selection.selected_node_ids)
            if selection.partner_node_id:
                parents.append(selection.partner_node_id)
            for key in parents:
                self.dag.increment_retrieval(key, self.role)
            context = format_lineage_context(self.dag, selection)
            posterior = selection.posterior_probs
        return context, dict(target_role=self.role, parent_ids=parents, retrieval_posterior=posterior)

    def review_rows(self, brief, backend, rows, champions):
        """Give the reviewer role metrics for the original, pre-simplification expressions."""
        if not rows:
            return []
        cache = PanelCache(self.panel, brief.allowed_columns, [], self.horizon)
        reviewed = []
        for row, champion in zip(rows, champions, strict=True):
            if backend == "typed_gp":
                values = cache.evaluate(champion)
            else:
                env = {}
                for name, atom in champion.atom_nodes.items():
                    mean, scale = (champion.atom_scaling or {}).get(name, (0., 1.))
                    env[name] = (cache.evaluate(atom) - mean) / scale
                values = eval_ts_math_np(champion.expr_str, env, cache.groups, champion.macro_operators)
            result = self.evaluator.evaluate(values, self.panel, self.label, self.horizon)
            metrics = {**row.get("train", {}), **result.train_metrics, "qual_score": result.qual_score}
            reviewed.append(dict(expression=row["expression"], train=metrics,
                                 **{k: row[k] for k in ("columns", "atoms") if k in row}))
        return reviewed

    def record(self, round_id, parents, admitted, vetoed, report, arrays):
        for item in admitted:
            node = FactorNode.from_admitted(item)
            lineage = [key for key in item.get("lineage_parent_ids", []) if key in self.dag.nodes]
            self._score(node, arrays[item["name"]], parents=lineage or parents, round_id=round_id)
        # Structural seed rejections and training-only review vetoes are evidence.
        # Validation shortlist diagnostics remain exclusively in ResearchMemory.
        # A retrieved parent outside this brief's grammar is not a failed child.
        failures = [row for row in report.get("rejected_seeds", []) if "parent_id" not in row]
        for epoch in report.get("relay_history", []):
            failures.extend(epoch.get("rejected", []))
        for key in parents:
            for failure in [*failures, *vetoed]:
                self.dag.record_failure(key, self.role, failure["expression"], failure["reason"], round_id)


def run_campaign(cfg, dates, campaign_cfg: CampaignConfig, llm: LLMBackend, *,
                 ledger: TrialLedger | None = None, dev_audit: DevTestAuditLog | None = None,
                 role_evaluator: RoleEvaluator | None = None) -> dict:
    audit_options = {}
    if ledger is not None:
        audit_options["ledger"] = ledger
    if dev_audit is not None:
        audit_options["dev_audit"] = dev_audit
    active_ledger = ledger or TrialLedger(cfg.reports_dir / "trial_ledger.jsonl")
    campaign = campaign_cfg
    memory = ResearchMemory.load(campaign.memory_path)
    dates = sorted(set(dates))
    split = split_gp_dates(dates, holdout_days=campaign.holdout_days, embargo_days=campaign.embargo_days)
    sample = split.inner_train[0]
    available = discover_available_columns(cfg, sample)
    schema = pl.read_parquet_schema(cfg.parquet_path(sample))
    panel_factors = [c for c in factor_columns(schema.names()) if not c.startswith("fwd_")]
    library = list(dict.fromkeys(c for c in (*campaign.base_library_factors, *panel_factors)
                                 if c in panel_factors))[:32]
    factors = list(dict.fromkeys([*available, *library]))
    if campaign.enable_dag_retriever and "spread_bps" in schema and "spread_bps" not in factors:
        factors.append("spread_bps")
    panel = load_panel(cfg, split.inner_train, factors=factors)
    if campaign.enable_dag_retriever and set(panel["date"].unique()) != set(split.inner_train):
        raise ValueError("partition date mismatch")
    label_col = label_column(campaign.target_horizon_s)
    panel = panel.sort("date", "instrument", "ts_ms")
    train_labels = panel[label_col]
    inner_train_panel = panel.drop(c for c in panel.columns if c.startswith("fwd_"))
    del panel
    static_arrays = [inner_train_panel[c].cast(pl.Float64).to_numpy() for c in library]
    extra_library_arrays: dict[str, np.ndarray] = {}
    for item in memory.admitted_factors:
        path = item.get("spec_path")
        if path and Path(path).is_file():
            try:
                proto = load_prototype_spec(path)
                extra_library_arrays[item["name"]] = _eval_proto_on_panel(proto, inner_train_panel)
            except (OSError, ValueError, KeyError, pl.exceptions.PolarsError):
                continue
    reserved = set(_RESERVED_COLUMNS).union(schema, (i["name"] for i in memory.admitted_factors))
    training = inner_train_panel.with_columns(train_labels)
    retrieval = (_CampaignDAG(campaign, memory, training, label_col, extra_library_arrays, role_evaluator)
                 if campaign.enable_dag_retriever else None)
    gp_options = {}
    if campaign.enable_role_gp_fitness or (role_evaluator is not None and campaign.target_role != "predictive"):
        gp_options["role_evaluator"] = (role_evaluator if role_evaluator is not None
                                        else get_role_evaluator(campaign.target_role))
    ops = {k: dict(args=["|".join(sorted(t.value for t in a)) if isinstance(a, frozenset)
                         else a.value for a in op.arg_types], returns=op.return_type.value)
           for k, op in OPERATORS.items()}
    campaign.emit_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    first = len(memory.rounds) + 1
    system = "You are reviewing quantitative factor research. Respond with the requested JSON object."
    for idx in range(first, first + campaign.rounds):
        round_id = f"{campaign.round_prefix}_{idx}"
        vectors = [*static_arrays, *extra_library_arrays.values()]
        health = compute_pool_spectral_health(vectors)
        blindspots = compute_slice_ic_blindspots(training, vectors, label_col)
        lineage, provenance = None, {}
        parent_seeds, failed_tombstones = [], []
        if retrieval:
            lineage, provenance = retrieval.retrieve(campaign.seed + idx)
            for pid in provenance["parent_ids"]:
                parent_seeds.append(dict(parent_id=pid, expression=retrieval.dag.nodes[pid].expression))
                for failure in retrieval.dag.failed_children_for_role(pid, campaign.target_role):
                    if failure["expression"] not in failed_tombstones:
                        failed_tombstones.append(failure["expression"])
        summary = memory.summarize_for_prompt(available, pool_spectral_health=health, slice_ic_blindspots=blindspots,
                                              **(dict(max_admitted=0, max_rejected=0) if retrieval else {}))
        prompt = build_plan_prompt(summary, available, ops,
            campaign.allowed_backends, round_id, campaign.target_horizon_s, campaign.max_cols_per_brief,
            lineage_context=lineage, target_role=campaign.target_role)
        prompt_hashes = dict(plan=_prompt_hash(system, prompt), relay=[])
        relay_injected_count = 0
        plan = llm.complete_json(system, prompt, tag=f"{round_id}_plan")
        backend, fallback = _route(plan.get("backend"), campaign.allowed_backends)
        columns = [c for c in _strings(plan.get("allowed_columns"), "allowed_columns") if c in available]
        if len(columns) == 1:
            columns += [c for c in available if c not in columns][:1]
        if len(columns) < 2:
            raise ValueError("plan requires at least two available typed columns")
        allowed_ops = plan.get("allowed_ops")
        if allowed_ops is not None:
            allowed_ops = _strings(allowed_ops, "allowed_ops")
        gp = GPConfig(population_size=campaign.population_size, generations=campaign.generations,
                      max_depth=campaign.max_depth, max_nodes=campaign.max_nodes, max_cols=campaign.max_cols,
                      top_k=campaign.top_k, holdout_days=campaign.holdout_days,
                      embargo_days=campaign.embargo_days, seed=campaign.seed + idx, fitness_mode=campaign.fitness_mode)
        brief = SearchBrief(round_id, plan["theme"], columns[:campaign.max_cols_per_brief],
                            campaign.target_horizon_s, allowed_ops,
                            _strings(plan.get("seed_expressions", []), "seed_expressions"), library, gp,
                            target_role=campaign.target_role, parent_seeds=parent_seeds,
                            failed_tombstones=failed_tombstones)

        def relay(summary):
            nonlocal relay_injected_count
            prompt = build_relay_prompt(brief, summary, ops, failed_tombstones=failed_tombstones)
            prompt_hashes["relay"].append(_prompt_hash(system, prompt))
            response = llm.complete_json(system, prompt, tag=f"{round_id}_relay_{summary['epoch']}")
            proposals = _strings(response.get("seed_expressions", []), "seed_expressions")
            relay_injected_count += len(proposals)
            return proposals

        if backend == "typed_gp":
            result = run_gp_search(cfg, dates, brief, relay_epochs=campaign.relay_epochs, relay_callback=relay,
                                   extra_library_arrays=extra_library_arrays or None, **gp_options, **audit_options)
        else:
            macros = None
            if retrieval and campaign.pysr_search_mode == "native_ts" and campaign.enable_dag_macro_synthesis:
                prompt = build_macro_synthesis_prompt(brief.theme, brief.allowed_columns, COLUMN_TYPES,
                    slice_ic_blindspots=blindspots, lineage_context=lineage, target_role=campaign.target_role)
                prompt_hashes["macro"] = _prompt_hash(system, prompt)
                proposals = llm.complete_json(system, prompt, tag=f"{round_id}_macro")
                macros, rejected = parse_llm_macro_proposals(proposals)
                allowed = allowed_root_types_for_role(campaign.target_role)
                for macro in macros:
                    if not accepts(allowed, macro.spec.return_type):
                        rejected.append(dict(name=macro.spec.name, reason="role return type"))
                macros = [m for m in macros if accepts(allowed, m.spec.return_type)]
            result = run_pysr_search(cfg, dates, brief, niterations=campaign.pysr_iterations,
                                     maxsize=campaign.pysr_maxsize, loss_mode=campaign.pysr_loss_mode,
                                     search_mode=campaign.pysr_search_mode, target_role=campaign.target_role,
                                     macro_operators=macros,
                                     target_mode=campaign.pysr_target_mode, extra_library_arrays=extra_library_arrays or None, **audit_options)
            if macros is not None:
                result.report["rejected_macros"] = rejected
        rows = result.report["champions"]
        if backend == "pysr":
            # Make the symbolic atom aliases interpretable during semantic review.
            rows = [dict(row, atoms={k: to_expr_str(n) for k, n in champion.atom_nodes.items()})
                    for row, champion in zip(rows, result.champions, strict=True)]
        if retrieval:
            rows = retrieval.review_rows(brief, backend, rows, result.champions)
        prompt = build_distill_prompt(brief, backend, rows, lineage_context=lineage, target_role=campaign.target_role)
        prompt_hashes["distill"] = _prompt_hash(system, prompt)
        review = llm.complete_json(system, prompt, tag=f"{round_id}_distill")
        params = dict(round_id=round_id, backend=backend, theme=brief.theme, allowed_columns=brief.allowed_columns,
                      llm=_llm_provenance(llm), prompt_sha256=prompt_hashes)
        metrics = dict(n_plan_seeds=len(brief.seed_expressions), n_relay_proposals=relay_injected_count,
                       n_champions_reviewed=len(rows))
        if retrieval:
            params.update(target_role=campaign.target_role, parent_ids=provenance["parent_ids"])
            metrics["retrieval_posterior"] = provenance["retrieval_posterior"]
        active_ledger.log(
            factor=f"campaign_llm:{round_id}", horizon_s=brief.target_horizon_s, stage="explore_campaign_llm",
            n_trials_weight=max(1, len(brief.seed_expressions) + relay_injected_count + len(rows)),
            params=params, metrics=metrics,
        )
        admitted, vetoed, prototypes = _distill(cfg, dates, campaign, brief, backend, result, review, reserved, **audit_options)
        for name, proto in prototypes.items():
            extra_library_arrays[name] = _eval_proto_on_panel(proto, inner_train_panel)
        memory.record_round(round_id=round_id, backend=backend, theme=brief.theme,
                            allowed_columns=brief.allowed_columns, search_report=result.report,
                            admitted_items=admitted, vetoed_items=vetoed, lessons=review.get("lessons", ""))
        if fallback:
            memory.rounds[-1]["backend_fallback_reason"] = fallback
        if retrieval:
            retrieval.record(round_id, provenance["parent_ids"], admitted, vetoed, result.report, extra_library_arrays)
            memory.rounds[-1].update(provenance)
            memory.set_dag(retrieval.dag)
        memory.save(campaign.memory_path)
        reports.append(dict(**memory.rounds[-1], search_report=result.report,
                            admitted_items=admitted, vetoed_items=vetoed))
    return sanitize_for_json(dict(rounds=reports, memory_path=str(campaign.memory_path),
        total_effective_trials=memory.total_effective_trials, admitted_factors=memory.admitted_factors))

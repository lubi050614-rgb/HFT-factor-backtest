"""Plan, search, distill and screen development-only factor campaigns."""
from dataclasses import asdict, dataclass, replace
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
from .ast_node import compile_to_prototype_source, to_expr_str
from .engine import GPConfig, SearchBrief, _parse_seed, run_gp_search
from .fitness import split_gp_dates
from .llm_backend import LLMBackend
from .memory import ResearchMemory, compute_pool_spectral_health, compute_slice_ic_blindspots
from .operators import OPERATORS
from .pysr_compiler import compile_pysr_prototype
from .pysr_env import pysr_available
from .pysr_loss import TARGET_MODES
from .pysr_search import run_pysr_search
from .types import ALLOWED_WINDOWS, COLUMN_TYPES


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

    def __post_init__(self):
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


def discover_available_columns(cfg, sample_date: str) -> list[str]:
    return sorted(COLUMN_TYPES.keys() & pl.read_parquet_schema(cfg.parquet_path(sample_date)).keys())


def _llm_provenance(llm):
    return dict(backend_class=type(llm).__name__, model=getattr(llm, "model", None),
                temperature=getattr(llm, "temperature", None))


def _prompt_hash(system, prompt):
    return hashlib.sha256(f"{system}\n{prompt}".encode("utf-8")).hexdigest()


def _prompt(instruction, **context):
    return instruction + "\n" + json.dumps(context, ensure_ascii=False, sort_keys=True, allow_nan=False)


def build_plan_prompt(memory_summary, available_columns, available_ops, allowed_backends, round_id,
                      horizon_s, max_cols_per_brief):
    return _prompt('Plan one causal search. Use the lessons and underexplored columns. Select at least '
        'two columns within budget. Return {"backend":"typed_gp"|"pysr","theme":str,"allowed_columns":'
        '[str],"allowed_ops":[str]|null,"seed_expressions":[str],"rationale":str}.',
        round_id=round_id, horizon_s=horizon_s, max_cols_per_brief=max_cols_per_brief,
        allowed_backends=list(allowed_backends), available_columns=list(available_columns),
        column_types={c: COLUMN_TYPES[c].value for c in available_columns}, available_ops=available_ops,
        windows=ALLOWED_WINDOWS, memory=memory_summary)


def build_relay_prompt(brief, epoch_summary, available_ops):
    return _prompt('Suggest diverse typed seeds within the brief. Return {"seed_expressions":[str],'
                   '"rationale":str}.', brief=asdict(brief), epoch_summary=epoch_summary,
                   available_ops=available_ops, windows=ALLOWED_WINDOWS)


def build_distill_prompt(brief, backend, champion_rows):
    return _prompt('For each zero-based index: What economic mechanism explains '
        'the sign? Can Occam simplification preserve that mechanism? Is turnover (train.ac1) suitable '
        f'for h={brief.target_horizon_s}s? Does validation support plateau robustness? '
        "Does each expression's actual columns/operators match its claimed mechanism? "
        'Return {"decisions":[{"index":0,"decision":"admit"|"veto","name":"snake_case","mechanism":str,'
        '"expr_matches_mechanism":true|false,"inspiration":str,"simplified_expression":null|str,'
        '"veto_reason":str}],"lessons":str}.',
        brief=asdict(brief), backend=backend, champions=champion_rows)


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


def _emit(node, decision, brief, backend, path):
    gp = brief.gp_config
    metadata = dict(name=path.stem, mechanism=decision.get("mechanism", ""),
                    inspiration=decision.get("inspiration", ""), max_cols=gp.max_cols)
    if backend == "pysr":
        expression = node.expr_str
        source = compile_pysr_prototype(expression, atom_nodes=node.atom_nodes,
                                        atom_scaling=node.atom_scaling, **metadata)
    else:
        limits = dict(max_depth=gp.max_depth, max_nodes=gp.max_nodes, max_cols=gp.max_cols)
        if decision.get("simplified_expression"):
            try:
                node = _parse_seed(decision["simplified_expression"],
                    {c: COLUMN_TYPES[c] for c in brief.allowed_columns},
                    OPERATORS if brief.allowed_ops is None else brief.allowed_ops, limits)
            except ValueError:
                pass  # Preserve the validated champion when the suggestion violates the brief.
        expression = to_expr_str(node)
        source = compile_to_prototype_source(node, max_depth=gp.max_depth, max_nodes=gp.max_nodes,
                                             **metadata)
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
            proto, expression, columns = _emit(node, decision, brief, backend, path)
        except (SyntaxError, ValueError, TypeError) as exc:
            vetoed.append(dict(**candidate, reason=f"audit_fail: {exc}"))
            continue
        validation = row["validation"]
        item = dict(name=name, expression=expression, columns=columns, mechanism=proto.mechanism,
                    validated_expression=candidate["expression"], val_ic=validation.get("mean_ic"),
                    val_icir=validation.get("icir"), screen_passed=None, spec_path=str(path))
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


def run_campaign(cfg, dates, campaign_cfg: CampaignConfig, llm: LLMBackend, *,
                 ledger: TrialLedger | None = None, dev_audit: DevTestAuditLog | None = None) -> dict:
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
    panel = load_panel(cfg, split.inner_train, factors=list(dict.fromkeys([*available, *library])))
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
        blindspots = compute_slice_ic_blindspots(inner_train_panel.with_columns(train_labels), vectors, label_col)
        summary = memory.summarize_for_prompt(available, pool_spectral_health=health, slice_ic_blindspots=blindspots)
        prompt = build_plan_prompt(summary, available, ops,
            campaign.allowed_backends, round_id, campaign.target_horizon_s, campaign.max_cols_per_brief)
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
                            _strings(plan.get("seed_expressions", []), "seed_expressions"), library, gp)

        def relay(summary):
            nonlocal relay_injected_count
            prompt = build_relay_prompt(brief, summary, ops)
            prompt_hashes["relay"].append(_prompt_hash(system, prompt))
            response = llm.complete_json(system, prompt, tag=f"{round_id}_relay_{summary['epoch']}")
            proposals = _strings(response.get("seed_expressions", []), "seed_expressions")
            relay_injected_count += len(proposals)
            return proposals

        if backend == "typed_gp":
            result = run_gp_search(cfg, dates, brief, relay_epochs=campaign.relay_epochs, relay_callback=relay,
                                   extra_library_arrays=extra_library_arrays or None, **audit_options)
        else:
            result = run_pysr_search(cfg, dates, brief, niterations=campaign.pysr_iterations,
                                     maxsize=campaign.pysr_maxsize, loss_mode=campaign.pysr_loss_mode,
                                     target_mode=campaign.pysr_target_mode, extra_library_arrays=extra_library_arrays or None, **audit_options)
        rows = result.report["champions"]
        if backend == "pysr":
            # Make the symbolic atom aliases interpretable during semantic review.
            rows = [dict(row, atoms={k: to_expr_str(n) for k, n in champion.atom_nodes.items()})
                    for row, champion in zip(rows, result.champions, strict=True)]
        prompt = build_distill_prompt(brief, backend, rows)
        prompt_hashes["distill"] = _prompt_hash(system, prompt)
        review = llm.complete_json(system, prompt, tag=f"{round_id}_distill")
        active_ledger.log(
            factor=f"campaign_llm:{round_id}", horizon_s=brief.target_horizon_s, stage="explore_campaign_llm",
            n_trials_weight=max(1, len(brief.seed_expressions) + relay_injected_count + len(rows)),
            params=dict(round_id=round_id, backend=backend, theme=brief.theme, allowed_columns=brief.allowed_columns,
                        llm=_llm_provenance(llm), prompt_sha256=prompt_hashes),
            metrics=dict(n_plan_seeds=len(brief.seed_expressions), n_relay_proposals=relay_injected_count,
                         n_champions_reviewed=len(rows)),
        )
        admitted, vetoed, prototypes = _distill(cfg, dates, campaign, brief, backend, result, review, reserved, **audit_options)
        for name, proto in prototypes.items():
            extra_library_arrays[name] = _eval_proto_on_panel(proto, inner_train_panel)
        memory.record_round(round_id=round_id, backend=backend, theme=brief.theme,
                            allowed_columns=brief.allowed_columns, search_report=result.report,
                            admitted_items=admitted, vetoed_items=vetoed, lessons=review.get("lessons", ""))
        if fallback:
            memory.rounds[-1]["backend_fallback_reason"] = fallback
        memory.save(campaign.memory_path)
        reports.append(dict(**memory.rounds[-1], search_report=result.report,
                            admitted_items=admitted, vetoed_items=vetoed))
    return sanitize_for_json(dict(rounds=reports, memory_path=str(campaign.memory_path),
        total_effective_trials=memory.total_effective_trials, admitted_factors=memory.admitted_factors))

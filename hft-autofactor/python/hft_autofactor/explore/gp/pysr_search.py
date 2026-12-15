"""Symbolic search over causal temporal atoms on the two inner GP partitions."""
from collections.abc import Mapping
from dataclasses import asdict, dataclass

import numpy as np
import polars as pl

from ..dev_audit import DevTestAuditLog
from ...eval.gating import TrialLedger
from ...eval.ic import label_column, spearman
from ...ingest import load_panel
from .ast_node import FactorRole, Node, accepts, allowed_root_types_for_role, to_expr_str
from .daily_cs import (DailyCSPanel, PANEL_MODES, daily_cs_rank_target, register_daily_column_types,
                       select_daily_cs_subset)
from .engine import GPResult, SearchBrief, _report_value
from .fitness import _sample, _unit_vector, cluster_dedup, estimate_effective_trials, score, split_gp_dates
from .pysr_compiler import constant_plateau_check, eval_ts_math_np, referenced_atoms
from .pysr_macros import load_macro_specs, macro_map, verify_macro_sandbox
from .pysr_loss import (TARGET_MODES, fit_front, input_perturbation_pfs, orthogonal_residual_target,
                        session_rank_target)
from .types import COLUMN_TYPES, ColType
from .pysr_ts import (COL_TYPE_CODES, _Equation, _SearchPanel, check_ts_expr_types, fit_native_ts_candidates,
                      select_contiguous_sessions)


def expand_temporal_atoms(allowed_columns, windows=(20, 100)):
    """Interleave columns so early columns do not monopolize the atom budget."""
    groups = []
    for name in dict.fromkeys(allowed_columns):
        kind = COLUMN_TYPES[name]
        col = Node(kind, col=name)
        atoms = [] if kind == ColType.PX else [(name, col)]
        ops = {ColType.PX: ("ts_log_ret", "ts_zscore"), ColType.DIR: ("ts_decay_lin",),
               ColType.MAG: ("ts_delta", "ts_rank")}[kind]
        for w in windows:
            for op in ops:
                node = Node(ColType.DIR, op=op, children=(col, Node(ColType.WIN, window=w)))
                atoms.append((f"{op}_{name}_{w}", node))
        groups.append(atoms)
    entries = [group[i] for i in range(max(map(len, groups), default=0))
               for group in groups if i < len(group)]
    return dict(entries[:max(16, len(groups))])


@dataclass
class PySRChampion:
    expr_str: str
    atom_nodes: dict
    atom_scaling: dict | None
    macro_operators: tuple = ()


def _native_input_pfs(expr, val, used, seed):
    rng = np.random.default_rng(seed)
    base = val.evaluate(_Equation(expr, 0))[val.good]
    correlations = []
    for heavy_tail in (False, True):
        perturbed = {}
        for name in sorted(used):
            x = val.env[name]
            observed = x[val.good & np.isfinite(x)]
            if not len(observed):
                return 0.0
            noise = rng.standard_t(3, len(x)) / np.sqrt(3) if heavy_tail else rng.standard_normal(len(x))
            perturbed[name] = x + 0.05 * observed.std() * noise
        values = eval_ts_math_np(expr, perturbed, val.groups, val.macros)
        correlations.append(spearman(base, values[val.good]))
    return float(np.clip(min(correlations), 0, 1)) if np.isfinite(correlations).all() else 0.0


def run_pysr_search(cfg, dates, brief: SearchBrief, *, niterations=15, populations=4,
                    population_size=30, maxsize=12, max_train_rows=40000,
                    loss_mode: str = "corr", target_mode: str = "raw", max_library_r2: float = 0.65,
                    extra_library_arrays=None, search_mode: str = "atoms", parsimony: float | None = None, macro_operators=None,
                    panel_mode: str = "intraday", horizon_days: int | None = None, label_col: str | None = None,
                    warmup_days: int = 60, column_types: Mapping[str, ColType | str] | None = None,
                    ledger: TrialLedger | None = None, dev_audit: DevTestAuditLog | None = None,
                    target_role: str = "predictive") -> GPResult:
    """Mine the inner partitions. Daily extra library arrays follow (instrument, date) order."""
    if panel_mode not in PANEL_MODES:
        raise ValueError(f"unknown panel_mode {panel_mode!r}")
    daily = panel_mode == "daily_cs"
    target_role = FactorRole(target_role).value
    allow_mag_root = daily or accepts(allowed_root_types_for_role(target_role), ColType.MAG)
    if daily or column_types is not None:
        register_daily_column_types(column_types)
    h_days = None
    if daily:
        h_days = 1 if horizon_days is None else int(horizon_days)
        if h_days < 1 or brief.gp_config.embargo_days < h_days:
            raise ValueError("daily_cs requires embargo_days >= horizon_days >= 1")
        if warmup_days < 0:
            raise ValueError("warmup_days must be nonnegative")
    if search_mode not in ("atoms", "native_ts"):
        raise ValueError(f"unknown PySR search_mode {search_mode!r}")
    native = search_mode == "native_ts"
    if macro_operators is not None and not native:
        raise ValueError("macro_operators requires native_ts")
    macros = tuple(verify_macro_sandbox(s) for s in load_macro_specs(macro_operators or ()))
    macro_map(macros)  # Reject duplicate names before loading training data.
    if parsimony is None:
        parsimony = 0.0005 if native else 0.01
    if target_mode not in TARGET_MODES:
        raise ValueError(f"unknown PySR target_mode {target_mode!r}")
    if loss_mode not in ("corr", "block_icir"):
        raise ValueError(f"unknown PySR loss_mode {loss_mode!r}")
    if not 0 < max_library_r2 <= 1:
        raise ValueError("max_library_r2 must be in (0, 1]")
    config = brief.gp_config
    split = split_gp_dates(dates, holdout_days=config.holdout_days, embargo_days=config.embargo_days)
    atoms = ({col: Node(COLUMN_TYPES[col], col=col) for col in dict.fromkeys(brief.allowed_columns)}
             if native else expand_temporal_atoms(brief.allowed_columns))
    if brief.allowed_ops is not None:
        atoms = {k: n for k, n in atoms.items() if not n.op or n.op in brief.allowed_ops}

    if daily:
        schema = pl.read_parquet_schema(cfg.parquet_path(split.inner_train[0]))
        candidate = f"fwd_ret_{h_days}d"
        eff_label = label_col or (candidate if candidate in schema else label_column(brief.target_horizon_s))

    def load(days, library, **cache_options):
        if daily:
            columns = list(dict.fromkeys(["instrument", "date", *brief.allowed_columns, *library, eff_label,
                                          *(["flags"] if "flags" in schema else [])]))
            panel = pl.concat([pl.read_parquet(cfg.parquet_path(day), columns=columns) for day in days],
                              how="vertical_relaxed").sort("instrument", "date")
        else:
            panel = load_panel(cfg, days, factors=list(dict.fromkeys([*brief.allowed_columns, *library])))
        if set(panel["date"].unique().to_list()) != set(days):
            raise ValueError("partition date mismatch")
        if daily:
            cache = DailyCSPanel(panel, brief.allowed_columns, library, brief.target_horizon_s,
                                 label_col=eff_label, **cache_options)
        else:
            panel = panel.sort("date", "instrument", "ts_ms")
            cache = _SearchPanel(panel, brief.allowed_columns, library, brief.target_horizon_s, **cache_options)
        cache.native_ts = native
        cache.macros = macros
        return cache, panel

    train, train_panel = load(split.inner_train, brief.library_factors, extra_library_arrays=extra_library_arrays)
    if target_mode == "raw":
        target = train.data[train.label]
    else:
        target = (daily_cs_rank_target if daily else session_rank_target)(train_panel, train.label, mask=train.good)
        if target_mode == "session_rank_resid":
            library = [v[train.good] for v in train._library_vectors()]
            target = target.copy()
            target[train.good] = orthogonal_residual_target(target[train.good], library, resid_weight=0.65)
    if native and not daily:
        gb = train_panel.group_by("date", "instrument", maintain_order=True).len()
        group_keys = list(zip(gb["date"].to_list(), gb["instrument"].to_list()))
    del train_panel
    scaling = train.prepare(atoms)
    if scaling is not None:
        atoms = {k: atoms[k] for k in scaling}
    if not atoms:
        raise ValueError("no usable training atoms")
    fit_options = dict(seed=config.seed, niterations=niterations, populations=populations,
                       population_size=population_size, maxsize=maxsize, parsimony=parsimony)
    if native:
        if daily:
            rows, starts, ends, cs_rows, cs_starts, cs_ends, prev = select_daily_cs_subset(train, max_train_rows)
            fit_options.update(cs_rows=cs_rows, cs_starts=cs_starts, cs_ends=cs_ends, prev_rows=prev,
                               min_cs_size=train.min_cs_size)
        else:
            rows, starts, ends = select_contiguous_sessions(train.groups, max_train_rows, group_keys=group_keys)
        good = train.good[rows]
        good_rows = rows[good]
        units = (_unit_vector(v[good_rows]) for v in train._library_vectors())
        columns = [v for v in units if v is not None]
        q = np.empty((good.sum(), 0))
        if columns:
            u, s, _ = np.linalg.svd(np.column_stack(columns), full_matrices=False)
            q = u[:, s > 1e-6 * s[0]]
        front = fit_native_ts_candidates(
            np.column_stack([x[rows] for x in train.env.values()]), target[rows], list(atoms),
            group_starts=starts, group_ends=ends, good_mask=good, lib_q=q,
            feat_types=[COL_TYPE_CODES[COLUMN_TYPES[k]] for k in atoms], macros=macros,
            allow_mag_root=allow_mag_root, **fit_options)
    else:
        front = fit_front(np.column_stack(list(train.env.values()))[train.good], target[train.good], list(atoms),
                          max_train_rows=max_train_rows, loss_mode=loss_mode, **fit_options)
    active_ledger = ledger
    if active_ledger is None and getattr(cfg, "reports_dir", None) is not None:
        active_ledger = TrialLedger(cfg.reports_dir / "trial_ledger.jsonl")
    if active_ledger is not None:
        cycles = 40 if native else 550
        estimate = max(1, len(front), int(populations) * (int(population_size) + int(niterations) * cycles))
        active_ledger.log(
            factor=f"pysr:{brief.round_id}", horizon_s=brief.target_horizon_s, stage="explore_pysr_search",
            n_trials_weight=estimate, metrics=dict(front_candidates=len(front), pysr_estimated_tree_evals=estimate),
            params=dict(round_id=brief.round_id, panel_mode=panel_mode, horizon_days=h_days,
                        search_mode=search_mode, loss_mode=loss_mode, target_mode=target_mode,
                        niterations=niterations, populations=populations, population_size=population_size,
                        maxsize=maxsize, seed=config.seed, n_macros=len(macros)),
        )
    if daily:
        prefix = (*split.inner_train, *split.embargo_train_val)[-warmup_days:] if warmup_days else ()
        val = load((*prefix, *split.inner_val), [], eval_dates=split.inner_val)[0]
    else:
        val = load(split.inner_val, [])[0]
    val.prepare(atoms, scaling)
    diagnostics, eligible, vectors = [], [], {}
    trial_rows = _sample(np.flatnonzero(train.good), 2048)
    atom_types = {k: (COLUMN_TYPES[k] if native else atoms[k].out_type) for k in atoms}
    for record in front:
        expr = record["equation"]
        if not check_ts_expr_types(expr, atom_types, macros, allow_mag_root=allow_mag_root):
            diagnostics.append(dict(expression=expr, rejected="semantic type"))
            continue
        used = referenced_atoms(expr, atoms, macros)
        cols = sorted(set().union(*(atoms[k].columns for k in used)))
        equation = _Equation(expr, int(record["complexity"]))
        train_vals = train.evaluate(equation)
        vectors[expr] = train_vals[trial_rows]
        if not cols or len(cols) > config.max_cols:
            diagnostics.append(dict(expression=expr, columns=cols, rejected="column budget"))
            continue
        metrics = score(equation, train, config)
        validation = {**val.ic_metrics(equation), **val.quality(equation)}
        validation["input_pfs"] = (_native_input_pfs(expr, val, used, config.seed) if native else
                                   input_perturbation_pfs(expr, val.env, seed=config.seed))
        base, ic = metrics["mean_ic"], validation["mean_ic"]
        retention = abs(ic / base) if base else np.nan
        consistent = bool(ic * base > 0)
        robust = constant_plateau_check(expr, lambda s: val.ic_metrics(_Equation(s, 0))["mean_ic"])
        quality = validation["finite_frac"] >= 0.2 and validation["active_frac"] >= 0.05
        lib_r2 = train.library_r2(train_vals)
        metrics["library_r2"] = lib_r2
        metrics["lag1_retention"] = train.lag1_retention(train_vals, base)
        validation["lag1_retention"] = val.lag1_retention(val.evaluate(equation), ic)
        library_pass = bool(metrics["max_lib_corr"] < 0.80 and lib_r2 < max_library_r2)
        row = dict(expression=expr, columns=cols, train=metrics, validation=validation,
                   fitness=metrics["fitness"], retention=retention, retention_pass=bool(retention >= 0.5),
                   sign_consistent=consistent, quality_pass=quality, plateau_pass=robust,
                   library_pass=library_pass)
        diagnostics.append(row)
        if metrics["fitness"] is not None and consistent and retention >= 0.5 and quality and robust and library_pass:
            eligible.append(dict(node=equation, **row))
    active_audit = dev_audit
    if active_audit is None and getattr(cfg, "out_root", None) is not None:
        active_audit = DevTestAuditLog.for_config(cfg)
    if active_audit is not None:
        active_audit.record_touch(
            caller="run_pysr_search", identifier=brief.round_id, horizon_s=brief.target_horizon_s,
            val_dates=split.inner_val, n_candidates_evaluated=len(diagnostics),
            metadata=dict(panel_mode=panel_mode, search_mode=search_mode, front_candidates=len(front),
                          n_eligible=len(eligible)),
        )
    selected = cluster_dedup(eligible, val, top_k=config.top_k)
    champions = []
    for row in selected:
        expr = row.pop("node").expr_str
        used = sorted(referenced_atoms(expr, atoms, macros))
        champions.append(PySRChampion(expr, {k: atoms[k] for k in used},
                                      None if scaling is None else {k: scaling[k] for k in used}, tuple(m.spec for m in macros)))
    trials = estimate_effective_trials(vectors)
    report = dict(panel_mode=panel_mode, horizon_days=h_days, label_col=train.label, backend="pysr", loss_mode=loss_mode, target_mode=target_mode, brief=brief.to_dict(), split=asdict(split),
                  search_mode=search_mode, parsimony=parsimony,
                  macros=[dict(m.spec.to_dict(), operator_complexity=m.operator_complexity,
                               micro_ops=m.micro_ops, ts_span=m.ts_span) for m in macros],
                  atoms={k: to_expr_str(n) for k, n in atoms.items()}, atom_scaling=scaling,
                  validation_candidates=diagnostics, champions=selected,
                  pysr_effective_trials=trials["gp_effective_trials"], **trials)
    return GPResult(champions, _report_value(report))

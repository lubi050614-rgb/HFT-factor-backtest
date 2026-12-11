"""Command-line entry point for an isolated GP research round."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from polars.exceptions import PolarsError

from ...pipeline.cli import expand_date_spec
from .ast_node import compile_to_prototype_source, to_expr_str
from .engine import SearchBrief, run_gp_search
from .llm_backend import PendingLLMResponseError, build_llm_backend
from .pysr_loss import TARGET_MODES


def add_parser(sub):
    p = sub.add_parser("gp-campaign", help="run a multi-round LLM factor campaign (exit 3 awaits file relay)")
    p.add_argument("--config", default=argparse.SUPPRESS)
    p.add_argument("--dates", required=True)
    p.add_argument("--memory", type=Path, required=True)
    p.add_argument("--emit-dir", type=Path, required=True)
    p.add_argument("--fitness-mode", choices=("legacy", "map"))
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--pysr-target-mode", choices=TARGET_MODES, default="raw")
    p.add_argument("--pysr-loss-mode", choices=("corr", "block_icir"), default="corr")
    p.add_argument("--horizon", type=int, default=900)
    p.add_argument("--holdout-days", type=int, default=20)
    p.add_argument("--backends", default="typed_gp,pysr")
    p.add_argument("--llm-backend", choices=("codex", "openai", "file"), default="codex")
    p.add_argument("--relay-dir", type=Path)
    p.add_argument("--llm-model")
    p.add_argument("--relay-epochs", type=int, default=1)
    p.add_argument("--auto-screen", action="store_true")
    p.add_argument("--library-factors", default="")
    p.add_argument("--population-size", type=int, default=120)
    p.add_argument("--generations", type=int, default=18)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path)

    p = sub.add_parser("gp-search", help="evolve typed causal factors on inner development dates")
    p.add_argument("--config", default=argparse.SUPPRESS, help="pipeline YAML config")
    p.add_argument("--dates", required=True)
    p.add_argument("--fitness-mode", choices=("legacy", "map"))
    p.add_argument("--brief", type=Path, required=True)
    p.add_argument("--out", type=Path, help="JSON report (default stdout)")
    p.add_argument("--emit-dir", type=Path)
    p.add_argument("--holdout-days", type=int)
    p.add_argument("--backend", choices=("typed_gp", "pysr"), default="typed_gp")
    p.add_argument("--pysr-macros", type=Path, default=None)
    p.add_argument("--panel-mode", choices=("intraday", "daily_cs"), default="intraday")
    p.add_argument("--horizon-days", type=int)
    p.add_argument("--label-col")
    p.add_argument("--column-types", type=Path)
    p.add_argument("--pysr-search-mode", choices=("atoms", "native_ts"), default="atoms")
    p.add_argument("--pysr-parsimony", type=float, default=None)
    p.add_argument("--pysr-loss-mode", choices=("corr", "block_icir"), default="corr")
    p.add_argument("--pysr-iterations", type=int, default=15)
    p.add_argument("--pysr-target-mode", choices=TARGET_MODES, default="raw")
    p.add_argument("--pysr-maxsize", type=int, default=12)

    p = sub.add_parser("pysr-blend", help="select regime-gated blends on inner validation dates")
    p.add_argument("--loss-mode", choices=("corr", "block_icir"), default="corr")
    p.add_argument("--target-mode", choices=("raw", "session_rank"), default="raw")
    p.add_argument("--parsimony", type=float, default=0.01)
    p.add_argument("--config", default=argparse.SUPPRESS)
    p.add_argument("--dates", required=True)
    p.add_argument("--factors", required=True)
    p.add_argument("--regime-cols", default="")
    p.add_argument("--horizon", type=int, default=900)
    p.add_argument("--holdout-days", type=int, default=0)
    p.add_argument("--niterations", type=int, default=20)
    p.add_argument("--no-template", action="store_true")
    p.add_argument("--out", type=Path)


def _search(args, cfg):
    if args.panel_mode == "daily_cs" or args.column_types:
        if args.backend != "pysr":
            raise ValueError("daily panel options require the pysr backend")
        from .daily_cs import register_daily_column_types
        register_daily_column_types(json.loads(args.column_types.read_text(encoding="utf-8")) if args.column_types else None)
    brief = SearchBrief.from_json(args.brief)
    if args.fitness_mode is not None:
        brief.gp_config = replace(brief.gp_config, fitness_mode=args.fitness_mode)
    if args.holdout_days is not None:
        brief.gp_config = replace(brief.gp_config, holdout_days=args.holdout_days)
    dates = expand_date_spec(args.dates)
    if args.backend == "pysr":
        from .pysr_macros import load_macro_specs
        from .pysr_search import run_pysr_search
        result = run_pysr_search(cfg, dates, brief, niterations=args.pysr_iterations,
                                 maxsize=args.pysr_maxsize, loss_mode=args.pysr_loss_mode,
                                 target_mode=args.pysr_target_mode, search_mode=args.pysr_search_mode,
                                 parsimony=args.pysr_parsimony, panel_mode=args.panel_mode,
                                 horizon_days=args.horizon_days, label_col=args.label_col,
                                 macro_operators=load_macro_specs(args.pysr_macros) if args.pysr_macros else None)
    else:
        result = run_gp_search(cfg, dates, brief)
    if args.emit_dir:
        args.emit_dir.mkdir(parents=True, exist_ok=True)
        for i, node in enumerate(result.champions, start=1):
            stem = f"{brief.round_id}_cand_{i}"
            name = stem.lower().replace("-", "_")
            if not name[0].isalpha() or name.startswith("fwd_"):
                name = "gp_" + name
            expr = node.expr_str if args.backend == "pysr" else to_expr_str(node)
            metadata = dict(name=name, mechanism=f"Draft for review ({brief.theme}): {expr}",
                            inspiration=f"GP search round {brief.round_id} on {brief.theme}",
                            max_cols=brief.gp_config.max_cols)
            if args.backend == "pysr":
                from .pysr_compiler import compile_pysr_prototype
                source = compile_pysr_prototype(expr, atom_nodes=node.atom_nodes,
                                                atom_scaling=node.atom_scaling, macro_operators=node.macro_operators, **metadata)
            else:
                source = compile_to_prototype_source(node, max_depth=brief.gp_config.max_depth,
                                                     max_nodes=brief.gp_config.max_nodes, **metadata)
            path = args.emit_dir / f"{stem}.py"
            path.write_text(source, encoding="utf-8")
            result.report["champions"][i - 1]["spec_path"] = str(path)
    return result.report


def _campaign(args, cfg):
    from .memory import ResearchMemory, _write_json_atomic
    from .orchestrator import CampaignConfig, run_campaign

    campaign = CampaignConfig(rounds=args.rounds, target_horizon_s=args.horizon,
        fitness_mode=args.fitness_mode or "legacy", pysr_loss_mode=args.pysr_loss_mode,
        pysr_target_mode=args.pysr_target_mode,
        memory_path=args.memory, emit_dir=args.emit_dir, holdout_days=args.holdout_days,
        allowed_backends=tuple(x.strip() for x in args.backends.split(",")), relay_epochs=args.relay_epochs,
        auto_screen=args.auto_screen, population_size=args.population_size, generations=args.generations,
        seed=args.seed, base_library_factors=tuple(x.strip() for x in args.library_factors.split(",") if x.strip()))
    dates = expand_date_spec(args.dates)
    relay_dir = args.relay_dir or args.emit_dir / "_llm_relay"
    llm = build_llm_backend(args.llm_backend, relay_dir=relay_dir, model=args.llm_model)
    if args.llm_backend != "file":
        return run_campaign(cfg, dates, campaign, llm)

    # A manual response can arrive after earlier rounds have already committed.
    # Keep the invocation's original round budget across CLI reruns.
    marker = relay_dir / "pending_campaign.json"
    memory = ResearchMemory.load(args.memory)
    completed = len(memory.rounds)
    if marker.exists():
        pending = json.loads(marker.read_text(encoding="utf-8"))
        if pending["memory"] != str(args.memory.resolve()):
            raise ValueError("relay directory belongs to a different pending campaign")
    else:
        pending = dict(start=completed, end=completed + args.rounds,
                       memory=str(args.memory.resolve()), rounds=[])
        _write_json_atomic(marker, pending)
    # Recover a memory commit even if interrupted immediately before the relay checkpoint.
    recorded = pending["start"] + len(pending["rounds"])
    pending["rounds"].extend(memory.rounds[recorded:completed])
    report = dict(memory_path=str(args.memory), total_effective_trials=memory.total_effective_trials,
                  admitted_factors=memory.admitted_factors)
    for _ in range(completed, pending["end"]):
        report = run_campaign(cfg, dates, replace(campaign, rounds=1), llm)
        pending["rounds"].extend(report["rounds"])
        _write_json_atomic(marker, pending)
    report["rounds"] = pending["rounds"]
    marker.unlink(missing_ok=True)
    return report


def run(args, cfg):
    try:
        if args.command == "gp-campaign":
            report = _campaign(args, cfg)
        elif args.command == "pysr-blend":
            from .pysr_blend import PySRBlendConfig, evaluate_pysr_blend
            bc = PySRBlendConfig(horizon_s=args.horizon, holdout_days=args.holdout_days, loss_mode=args.loss_mode,
                                 target_mode=args.target_mode, parsimony=args.parsimony,
                                 niterations=args.niterations, use_template=not args.no_template)
            factors = [s.strip() for s in args.factors.split(",")]
            regimes = [s.strip() for s in args.regime_cols.split(",")] if args.regime_cols else []
            report = evaluate_pysr_blend(cfg, factors, regimes, expand_date_spec(args.dates),
                                         blend_cfg=bc).report
        else:
            report = _search(args, cfg)
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(payload + "\n", encoding="utf-8")
        else:
            print(payload)
    except PendingLLMResponseError as exc:
        print(exc, file=sys.stderr)
        return 3
    except (ValueError, TypeError, argparse.ArgumentTypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OSError, KeyError, PolarsError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0

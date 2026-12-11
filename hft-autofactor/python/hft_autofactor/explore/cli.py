"""``hftaf-explore`` CLI: subcommands list | add | run | screen | blend | round.

Minute-scale factor prototyping on the materialized parquet panel -- no C++
engine, no raw-data access.  Examples::

    hftaf-explore list   --config config/pipeline.yaml
    hftaf-explore add    --spec prototypes/my_idea.py
    hftaf-explore run    --dates 20250701..20250731 --protos my_idea --chunk-days 5
    hftaf-explore screen --dates 20250701..20250731 --protos my_idea

``run`` arms the panel prefix causality test: a prototype that fails any
truncation cutoff is rejected and its partitions are removed.  ``screen``
applies the RankIC/NW + library-dedup + purged IS/OOS pre-screen.

Exit codes: 0 ok, 1 at least one rejection/operational failure, 2 usage or
config error.  Installed as the ``hftaf-explore`` console script
(``pyproject.toml``); ``python -m hft_autofactor.explore`` is equivalent.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from polars.exceptions import PolarsError

from ..config import load_config
from ..pipeline.cli import expand_date_spec
from .blend import BlendConfig, evaluate_blend
from .holdout import HoldoutConfig, HoldoutLockedError, evaluate_holdout
from .layout import prototypes_dir, spec_meta_path, spec_path
from .registry import (
    Prototype,
    PrototypeError,
    PrototypeRegistry,
    default_registry,
    load_prototype_spec,
)
from .runner import run_prototype
from .screen import PANEL_FACTORS, ScreenConfig, screen_prototype

__all__ = ["main", "build_parser", "load_registry"]


def load_registry(cfg) -> PrototypeRegistry:
    """Built-ins + persisted specs under ``{out_root}/explore/prototypes``.

    A persisted spec colliding with a built-in name is skipped with a
    warning (built-ins win; re-adding under a taken name is refused).
    """
    registry = default_registry()
    spec_dir = prototypes_dir(cfg)
    if spec_dir.is_dir():
        for path in sorted(spec_dir.glob("*.py")):
            try:
                proto = load_prototype_spec(path, source=str(path))
            except PrototypeError as exc:
                print(f"warning: skipping spec {path}: {exc}", file=sys.stderr)
                continue
            if proto.name in registry:
                print(
                    f"warning: persisted spec {proto.name!r} collides with an "
                    "existing registration; skipped",
                    file=sys.stderr,
                )
                continue
            registry.register(proto)
    return registry


def _parse_int_list(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    return [int(x) for x in spec.split(",") if x.strip()]


_FLOAT_GATES = """max_abs_corr min_is_t min_net_edge_bps edge_tau min_oos_t min_retention
min_abs_ic min_finite_frac min_active_frac max_top1_var_share min_lag1_retention
min_inst_sign_agreement min_resid_ic min_resid_is_t min_resid_oos_t cost_bps_per_side""".split()
_INT_GATES = """ic_nw_max_lag min_active_obs holdout_days embargo_days n_test_days max_spec_cols edge_warmup_rows""".split()
_BOOL_GATES = ["hl_hurdle", "check_active_corr", "cluster_t_by_date",
               "use_dev_audit_oos_hurdle", "adjust_horizon_multiplicity"]


def _add_gates(parser):
    parser.add_argument("--gate-config", type=Path, help="YAML file containing gate profiles")
    parser.add_argument("--profile", help="gate profile (default with --gate-config: v3_taker)")
    for key in _FLOAT_GATES + _INT_GATES:
        parser.add_argument("--" + key.replace("_", "-"), type=int if key in _INT_GATES else float)
    for key in _BOOL_GATES:
        parser.add_argument("--" + key.replace("_", "-"), action=argparse.BooleanOptionalAction,
                            default=None)


def _gate_settings(args):
    config = ScreenConfig()
    flags = []
    if args.gate_config or args.profile:
        path = args.gate_config or Path("config/gating_v3.yaml")
        if args.gate_config is None and not path.is_file():
            path = Path(__file__).resolve().parents[3] / path
        profile = args.profile or "v3_taker"
        config = ScreenConfig.from_yaml(path, profile)
        flags.extend(["--gate-config", str(path.resolve()), "--profile", profile])
    for key in _FLOAT_GATES + _INT_GATES + _BOOL_GATES:
        value = getattr(args, key)
        if value is None:
            continue
        setattr(config, "use_hl_hurdle" if key == "hl_hurdle" else key, value)
        option = key.replace("_", "-")
        if key in _BOOL_GATES:
            flags.append(("--" if value else "--no-") + option)
        else:
            flags.extend(["--" + option, str(value)])
    return config, flags


def _print_cs_edge(edge):
    print("CS top-{top_k} (warmup={warmup_rows}): spread_gross={spread_gross_bps:+.2f}bp "
          "net_2x={spread_net_2x_bps:+.2f}bp | 0.5*(L-S) gross={half_spread_gross_bps:+.2f}bp "
          "net_1x={half_spread_net_1x_bps:+.2f}bp | long_vs_mkt={long_excess_gross_bps:+.2f}bp "
          "hit={hit_rate:.1%} (n={n_rebalances})".format(**edge))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hftaf-explore",
        description="explore lane: minute-scale factor prototyping on the "
        "materialized parquet panel (no C++, no raw data)",
    )
    parser.add_argument(
        "--config", default="config/pipeline.yaml", help="pipeline YAML config"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    from .gp.cli import add_parser as add_gp_parser
    add_gp_parser(sub)

    sub.add_parser("list", help="list registered prototypes")

    p_add = sub.add_parser("add", help="validate + persist a prototype spec file")
    p_add.add_argument("--spec", required=True, help="path to a PROTOTYPE spec .py")
    p_add.add_argument(
        "--overwrite", action="store_true",
        help="replace an already-persisted prototype of the same name",
    )

    p_run = sub.add_parser(
        "run", help="compute prototypes over a date range (causality-gated)"
    )
    p_run.add_argument("--dates", required=True, help="YYYYMMDD[,YYYYMMDD|A..B]")
    p_run.add_argument(
        "--protos", default=None,
        help="comma list of prototype names (default: all registered)",
    )
    p_run.add_argument("--chunk-days", type=int, default=5)
    p_run.add_argument("--k", type=int, default=8, help="truncation cutoffs per chunk")
    p_run.add_argument("--overwrite", action="store_true")

    p_scr = sub.add_parser(
        "screen", help="RankIC/NW + library dedup + purged IS/OOS pre-screen"
    )
    p_scr.add_argument("--dates", required=True, help="YYYYMMDD[,YYYYMMDD|A..B]")
    p_scr.add_argument(
        "--protos", default=None,
        help="comma list of prototype names (default: all registered)",
    )
    p_scr.add_argument("--horizons", default=None, help="comma list in seconds")
    p_scr.add_argument(
        "--library-factors", default=None,
        help="dedup universe for the duplication gate: comma list of panel "
        "column names, or the literal 'panel' = every factor column present "
        "in the panel (default: the 12 canonical library factors)",
    )
    _add_gates(p_scr)

    p_blend = sub.add_parser("blend", help="fit a factor blend and evaluate marginal OOS ICIR")
    p_blend.add_argument("--dates", required=True)
    p_blend.add_argument("--factors", required=True, help="comma-separated factor columns")
    p_blend.add_argument("--horizon", type=int, required=True)
    p_blend.add_argument("--method", choices=["ridge", "equal_z", "dynamic_ridge"], default=BlendConfig.method)
    p_blend.add_argument("--dyn-window-days", type=int, default=BlendConfig.dyn_window_days)
    p_blend.add_argument("--dyn-top-k", type=int, default=BlendConfig.dyn_top_k)
    p_blend.add_argument("--dyn-min-icir", type=float, default=BlendConfig.dyn_min_icir)
    p_blend.add_argument("--dyn-shrinkage", type=float, default=BlendConfig.dyn_shrinkage)
    p_blend.add_argument("--dyn-ema-gamma", type=float, default=BlendConfig.dyn_ema_gamma)
    p_blend.add_argument("--dyn-max-weight", type=float, default=BlendConfig.dyn_max_weight)
    p_blend.add_argument("--ridge-alpha", type=float, default=BlendConfig.ridge_alpha)
    p_blend.add_argument("--n-test-days", type=int, default=BlendConfig.n_test_days)
    p_blend.add_argument("--embargo-days", type=int, default=BlendConfig.embargo_days)
    p_blend.add_argument("--holdout-days", type=int, default=BlendConfig.holdout_days)
    p_blend.add_argument("--taus", default="0.01,0.02,0.05")
    p_blend.add_argument("--cs-top-k", type=int, default=BlendConfig.cs_top_k)
    p_blend.add_argument("--edge-warmup-rows", type=int, default=BlendConfig.edge_warmup_rows)
    p_blend.add_argument("--cost-bps-per-side", type=float, default=BlendConfig.cost_bps_per_side)
    p_blend.add_argument("--ic-nw-max-lag", type=int, default=BlendConfig.ic_nw_max_lag)

    audit = sub.add_parser("holdout-eval", help="run the locked final holdout audit")
    audit.add_argument("--dates", required=True)
    audit.add_argument("--factors", required=True)
    audit.add_argument("--horizon", type=int, required=True)
    audit.add_argument("--holdout-days", type=int, default=HoldoutConfig.holdout_days)
    audit.add_argument("--embargo-days", type=int, default=HoldoutConfig.embargo_days)
    audit.add_argument("--method", choices=("equal_z", "ridge"), default=HoldoutConfig.method)
    audit.add_argument("--taus", default="0.01,0.02,0.05")
    audit.add_argument("--edge-tau", type=float, default=HoldoutConfig.edge_tau)
    audit.add_argument("--cs-top-k", type=int, default=HoldoutConfig.cs_top_k)
    audit.add_argument("--edge-warmup-rows", type=int, default=HoldoutConfig.edge_warmup_rows)
    audit.add_argument("--use-cs-edge-gate", action="store_true")
    audit.add_argument("--cost-bps-per-side", type=float, default=HoldoutConfig.cost_bps_per_side)
    audit.add_argument("--min-dsr", type=float, default=HoldoutConfig.min_dsr)
    audit.add_argument("--min-net-edge-bps", type=float, default=HoldoutConfig.min_net_edge_bps)
    audit.add_argument("--eval-id")
    audit.add_argument("--force-unlock", action="store_true")

    p_round = sub.add_parser(
        "round",
        help="run a full iter round deterministically: add -> parallel run "
        "-> screen -> extract -> dedup -> archive (candidates.json merge) "
        "-> bundle. No git.",
    )
    p_round.add_argument("--round", required=True, help="round key, e.g. iter003_round6")
    p_round.add_argument(
        "--spec-dir", required=True,
        help="dir of source spec .py files to add (e.g. explore-specs-iter003)",
    )
    p_round.add_argument("--repo", default=".", help="repo root (default cwd)")
    p_round.add_argument("--workers", type=int, default=4, help="parallel run chunks")
    p_round.add_argument("--k", type=int, default=8, help="causality truncation cutoffs")
    p_round.add_argument("--chunk-days", type=int, default=5)
    _add_gates(p_round)
    p_round.add_argument(
        "--stage", default="all",
        choices=["all", "run", "archive", "render"],
        help="all=add+run+screen+archive+bundle; run=add+run+screen; "
        "archive=extract+dedup+archive+bundle; render=report from candidates.json",
    )

    return parser


def _select_protos(
    registry: PrototypeRegistry, spec: str | None
) -> list[Prototype]:
    if not spec:
        return list(registry)
    names = [n.strip() for n in spec.split(",") if n.strip()]
    return [registry.get(n) for n in names]


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except (OSError, ValueError) as exc:
        print(f"error: cannot load config {args.config!r}: {exc}", file=sys.stderr)
        return 2

    if args.command in ("gp-search", "pysr-blend", "gp-campaign"):
        from .gp.cli import run as run_gp
        return run_gp(args, cfg)

    if args.command in ("screen", "round"):
        try:
            sc, flags = _gate_settings(args)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"error: invalid gate settings: {exc}", file=sys.stderr)
            return 2
    if args.command == "holdout-eval":
        try:
            hc = HoldoutConfig(holdout_days=args.holdout_days, embargo_days=args.embargo_days,
                               method=args.method, taus=tuple(float(t) for t in args.taus.split(",")),
                               edge_tau=args.edge_tau, cost_bps_per_side=args.cost_bps_per_side,
                               cs_top_k=args.cs_top_k, edge_warmup_rows=args.edge_warmup_rows,
                               use_cs_edge_gate=args.use_cs_edge_gate,
                               min_dsr=args.min_dsr, min_net_edge_bps=args.min_net_edge_bps)
            report = evaluate_holdout(cfg, [f.strip() for f in args.factors.split(",")],
                                      expand_date_spec(args.dates), args.horizon, holdout_cfg=hc,
                                      eval_id=args.eval_id, force_unlock=args.force_unlock)
        except (ValueError, argparse.ArgumentTypeError, KeyError, OSError, PolarsError, HoldoutLockedError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        status = "forced reopen" if report.forced_reopen else "first opening"
        print(f"{'PASS' if report.passed else 'FAIL'} {report.eval_id} | locked ({status})")
        for name, stats in (("dev", report.dev_stats), ("holdout", report.holdout_stats)):
            print(f"{name} IC={stats['mean_ic']:+.4f} ICIR={stats['icir']:+.3f} t(NW)={stats['t_stat_nw']:+.2f}")
        print(f"DSR={report.holdout_stats['dsr']:.4f} (threshold {hc.min_dsr:.4f})")
        _print_cs_edge(report.cs_edge)
        for edge in report.edges_by_tau:
            print(f"tau={edge['tau']:.2%} best_net_bps={edge['best_net_bps']:+.2f}")
        print(f"report: {report.report_path}")
        return 0
    if args.command == "blend":
        try:
            dates = expand_date_spec(args.dates)
            factors = [name.strip() for name in args.factors.split(",")]
            bc = BlendConfig(method=args.method, ridge_alpha=args.ridge_alpha,
                             dyn_window_days=args.dyn_window_days, dyn_top_k=args.dyn_top_k,
                             dyn_min_icir=args.dyn_min_icir, dyn_shrinkage=args.dyn_shrinkage,
                             dyn_ema_gamma=args.dyn_ema_gamma, dyn_max_weight=args.dyn_max_weight,
                             n_test_days=args.n_test_days, embargo_days=args.embargo_days,
                             holdout_days=args.holdout_days, ic_nw_max_lag=args.ic_nw_max_lag,
                             cs_top_k=args.cs_top_k, edge_warmup_rows=args.edge_warmup_rows,
                             taus=tuple(float(t) for t in args.taus.split(",")),
                             cost_bps_per_side=args.cost_bps_per_side)
            report = evaluate_blend(cfg, factors, dates, args.horizon, blend_cfg=bc)
        except (ValueError, argparse.ArgumentTypeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        except (OSError, KeyError, PolarsError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print("weights", " ".join(f"{f}={w:+.4f}" for f, w in report.weights.items()))
        if report.dynamic_diagnostics:
            diag = report.dynamic_diagnostics
            print(f"dynamic avg_active={diag['mean_active_factors']:.2f} "
                  f"mean_l1_turnover={diag['mean_daily_weight_l1_turnover']:.3f}")
        for split, stats in (("IS", report.is_stats), ("OOS", report.oos_stats)):
            print(f"{split} IC={stats['mean_ic']:+.4f} ICIR={stats['icir']:+.3f} "
                  f"t(NW)={stats['t_stat_nw']:+.2f}")
        print(f"lag-1 retention={report.oos_stats['lag1_retention']:.3f} "
              f"instrument sign agreement={report.oos_stats['inst_sign_agreement']:.1%}")
        for edge in report.edges_by_tau:
            print(f"tau={edge['tau']:.2%} gross={edge['gross_bps']:+.2f} "
                  f"net={edge['net_bps']:+.2f} bps")
        for name, row in report.marginal_contributions.items():
            print(f"{name} delta ICIR={row['delta_oos_icir']:+.3f}")
        _print_cs_edge(report.cs_edge)
        print(f"report: {report.report_path}")
        return 0

    registry = load_registry(cfg)

    # --------------------------- list ------------------------------- #
    if args.command == "list":
        if len(registry) == 0:
            print("(no prototypes registered)")
            return 0
        for proto in registry:
            mech = proto.mechanism.replace("\n", " ")
            if len(mech) > 72:
                mech = mech[:69] + "..."
            print(f"{proto.name:<24} [{proto.source}]")
            print(f"    mechanism:   {mech}")
            print(f"    info set:    {proto.info_set}")
            print(f"    inspiration: {proto.inspiration}")
        print(f"{len(registry)} prototype(s)")
        return 0

    # ---------------------------- add ------------------------------- #
    if args.command == "add":
        try:
            proto = load_prototype_spec(args.spec, source=str(Path(args.spec)))
        except PrototypeError as exc:
            print(f"error: refused: {exc}", file=sys.stderr)
            return 1
        dst = spec_path(cfg, proto.name)
        if dst.is_file() and not args.overwrite:
            print(
                f"error: prototype {proto.name!r} already persisted at {dst} "
                "(use --overwrite to replace)",
                file=sys.stderr,
            )
            return 1
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(Path(args.spec).read_bytes())
        meta = spec_meta_path(cfg, proto.name)
        meta.write_text(
            json.dumps(proto.metadata_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"added {proto.name} -> {dst}")
        return 0

    # --------------------------- round ------------------------------ #
    if args.command == "round":
        from .round_runner import run_round

        run_round(
            args.config, args.repo, args.round, args.spec_dir,
            workers=args.workers, k=args.k, chunk_days=args.chunk_days,
            stage=args.stage, holdout_days=sc.holdout_days, gate_flags=flags, screen_cfg=sc,
        )
        return 0

    # ------------------------- run / screen -------------------------- #
    try:
        dates = expand_date_spec(args.dates)
    except (ValueError, argparse.ArgumentTypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not dates:
        print("error: no dates given", file=sys.stderr)
        return 2

    try:
        protos = _select_protos(registry, args.protos)
    except PrototypeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not protos:
        print("error: no prototypes selected", file=sys.stderr)
        return 2

    if args.command == "run":
        n_bad = 0
        for proto in protos:
            result = run_prototype(
                cfg, proto, dates,
                chunk_days=args.chunk_days, k=args.k, overwrite=args.overwrite,
            )
            if result.status == "ok":
                print(
                    f"{'OK':>18}  {proto.name:<24} {len(result.partitions)} "
                    f"partition(s)  {result.report_path}"
                )
            elif result.status == "skipped":
                print(
                    f"{'SKIPPED':>18}  {proto.name:<24} up-to-date "
                    f"({len(result.partitions)} partition(s))"
                )
            elif result.status == "rejected_causality":
                n_bad += 1
                print(f"{'REJECTED':>18}  {proto.name:<24} causality: {result.message}")
                print(f"{'':>18}  report: {result.report_path}")
            else:
                n_bad += 1
                print(f"{'FAILED':>18}  {proto.name:<24} {result.message}")
                if result.report_path:
                    print(f"{'':>18}  report: {result.report_path}")
        print(
            f"{len(protos)} prototype(s): {len(protos) - n_bad} ok/skipped, "
            f"{n_bad} rejected/failed"
        )
        return 1 if n_bad else 0

    if args.command == "screen":
        horizons = _parse_int_list(args.horizons)
        if args.library_factors is None:
            library_factors: object = None
        elif args.library_factors.strip().lower() == "panel":
            library_factors = PANEL_FACTORS
        else:
            library_factors = [
                n.strip()
                for n in args.library_factors.split(",")
                if n.strip()
            ]
        n_bad = 0
        for proto in protos:
            try:
                report = screen_prototype(
                    cfg, proto, dates, horizons=horizons, screen_cfg=sc,
                    library_factors=library_factors,
                )
            except (FileNotFoundError, ValueError, KeyError) as exc:
                n_bad += 1
                print(f"{'ERROR':>10}  {proto.name:<24} {exc}")
                continue
            verdict = "PASS" if report.passed else "FAIL"
            print(
                f"{verdict:>10}  {proto.name:<24} status={report.status}  "
                f"max|corr|={report.duplicate_check.get('max_abs_corr', float('nan')):.3f}"
            )
            for reason in report.reasons:
                print(f"{'':>10}    - {reason}")
            for row in report.horizons:
                gate = "pass" if row["passed"] else "fail"
                print(
                    f"{'':>10}    h={row['horizon_s']:>4}s  "
                    f"is_ic={row['is_mean_ic']:+.4f} (t={row['is_t_stat_nw']:+.2f})  "
                    f"oos_ic={row['oos_mean_ic']:+.4f} (t={row['oos_t_stat_nw']:+.2f})  "
                    f"[{gate}]"
                )
            if report.report_path:
                print(f"{'':>10}    report: {report.report_path}")
        return 1 if n_bad else 0

    parser.error(f"unknown command {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

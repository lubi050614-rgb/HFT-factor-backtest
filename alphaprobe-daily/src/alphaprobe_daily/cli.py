import argparse
from pathlib import Path

from .benchmark import DEFAULT_UNIVERSES, run_style_neutral_benchmark
from .engine import DailyGPConfig
from .etl import build_daily_panel_parquet
from .llm_backend import (CodexCLIBackend, FileRelayBackend, HeuristicDailyPlanner,
                          OpenAICompatBackend, PendingLLMResponseError)
from .metrics import NEUTRALIZE_MODES
from .orchestrator import DailyCampaignConfig, run_daily_campaign
from .panel import DailyPanel, UNIVERSES


def main(argv=None):
    parser = argparse.ArgumentParser(prog="alphaprobe-daily")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build-panel")
    build.add_argument("--ricequant-root", type=Path, required=True)
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--years", type=int, nargs="+", default=range(2020, 2027))
    for name in ("smoke", "campaign", "benchmark"):
        p = commands.add_parser(name)
        p.add_argument("--panel-dir", type=Path, required=True)
        p.add_argument("--output-dir", type=Path, required=True)
        p.add_argument("--horizon", type=int, default=5)
        p.add_argument("--top-k", type=int, default=50)
        p.add_argument("--cost-bps-oneway", type=float, default=15.)
        if name == "benchmark":
            p.add_argument("--universes", nargs="+", choices=UNIVERSES, default=DEFAULT_UNIVERSES)
            continue
        p.add_argument("--universe", choices=UNIVERSES, default="all_a")
        p.add_argument("--rounds", type=int, default=2)
        p.add_argument("--population", type=int, default=24)
        p.add_argument("--generations", type=int, default=4)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--neutralize", choices=NEUTRALIZE_MODES, default="none")
        p.add_argument("--require-positive-net-excess", action="store_true")
        p.set_defaults(planner="heuristic", step_file_relay=False)
        if name == "campaign":
            p.add_argument("--planner", choices=["heuristic", "codex", "openai", "file"], default="heuristic")
            p.add_argument("--relay-dir", type=Path)
            p.add_argument("--step-file-relay", action="store_true",
                           help="Execute at most one file-planned round per call")
    args = parser.parse_args(argv)
    if args.command == "build-panel":
        result = build_daily_panel_parquet(args.ricequant_root, args.output_dir, years=args.years)
        print("Built", ", ".join(result["years"]))
        return
    if args.command == "benchmark":
        run_style_neutral_benchmark(args.panel_dir, args.output_dir, universes=args.universes,
                                    horizon_d=args.horizon, top_k=args.top_k,
                                    cost_bps_oneway=args.cost_bps_oneway)
        print("Wrote benchmark_summary.json and benchmark_report.md to", args.output_dir)
        return
    if args.step_file_relay:
        if args.planner != "file":
            parser.error("--step-file-relay requires --planner file")
        args.rounds = 1
    planner = {"heuristic": HeuristicDailyPlanner, "codex": CodexCLIBackend, "openai": OpenAICompatBackend,
               "file": lambda: FileRelayBackend(args.relay_dir or args.output_dir / "relay")}[args.planner]()
    config = DailyGPConfig(population_size=args.population, generations=args.generations,
                           horizon_d=args.horizon, portfolio_top_k=args.top_k,
                           cost_bps_oneway=args.cost_bps_oneway, seed=args.seed,
                           neutralize_mode=args.neutralize,
                           require_positive_net_excess=args.require_positive_net_excess)
    panels = [DailyPanel.load_dir(args.panel_dir, split=s, universe=args.universe,
                                 horizon_d=args.horizon, memo_budget_mb=96)
              for s in ("train", "val")]
    try:
        campaign = DailyCampaignConfig(args.output_dir, args.rounds, config, universe=args.universe)
        result = run_daily_campaign(*panels, campaign, planner)
    except PendingLLMResponseError as exc:
        print(f"PENDING_RELAY_PROMPT={exc.prompt_path}")
        print(f"PENDING_RELAY_RESPONSE={exc.response_path}")
        raise SystemExit(10) from None
    print(f"Completed {len(result['rounds'])} rounds, emitted {len(result['prototypes'])} prototypes")


if __name__ == "__main__":
    main()

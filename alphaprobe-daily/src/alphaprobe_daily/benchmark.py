"""Fixed baselines with separate Train sign fits for each universe and mode."""
from pathlib import Path

from .ast_node import parse_expression, walk
from .memory import atomic_json, clean_json
from .metrics import evaluate_daily_factor
from .panel import DailyPanel

DEFAULT_UNIVERSES = ("csi500", "csi1000", "all_a_liquid")
BASELINES = (
    "ts_log_ret(adj_close, 20)", "ts_log_ret(adj_close, 60)", "ts_log_ret(adj_close, 120)",
    "cs_rank(log_turnover)", "cs_rank(turnover_rate)", "neg(cs_rank(hl_range))",
    "cs_rank(amihud_1d)", "cs_rank(ep_ratio_ttm)", "cs_rank(book_to_market_ratio_lf)",
)
METRICS = ("signed_mean_ic", "icir", "mono_5", "topk_net_excess_ann", "topk_net_sharpe",
           "topk_daily_turnover", "style_corr_size", "style_corr_liquidity")


def _report(summary):
    lines = ["# Daily style benchmark", "",
             "Validation (2024) uses the direction fitted on Train (2020–2023) for each mode.",
             f"Horizon {summary['horizon_d']} days, Top {summary['top_k']}, "
             f"{summary['cost_bps_oneway']:g} bps per side. Net excess is annualized.",
             "Barra mode uses industry demeaning alone when exposures or sufficient peers are unavailable.",
             "A dash indicates an unavailable metric or a missing Train fit.", ""]
    for universe in summary["universes"]:
        lines += [f"## {universe}", "",
                  "| Factor | Mode | Sign | Val IC | ICIR | mono_5 | Top-K Net Excess | Net Sharpe "
                  "| Turnover | style_corr_size | style_corr_liquidity |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in summary["results"]:
            if row["universe"] != universe:
                continue
            val = row["val_metrics"] or {}
            mode = "raw" if row["neutralize_mode"] == "none" else "barra_ind"
            sign = f"{row['train_direction']:+g}" if row["train_direction"] else "—"
            cells = [f"`{row['expression']}`", mode, sign]
            for key in METRICS:
                fmt = ".2%" if key in ("topk_net_excess_ann", "topk_daily_turnover") else ".4f"
                cells.append(format(val[key], fmt) if val.get(key) is not None else "—")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def run_style_neutral_benchmark(panel_dir, output_dir, *, universes=DEFAULT_UNIVERSES,
                                horizon_d=5, top_k=50, cost_bps_oneway=15.0):
    output = Path(output_dir)
    scoring = dict(horizon_d=horizon_d, top_k=top_k, cost_bps_oneway=cost_bps_oneway)
    summary = dict(**scoring, universes=list(universes), results=[])
    nodes = {expr: parse_expression(expr) for expr in BASELINES}
    columns = {expr: next(n.col for n in walk(node) if n.col) for expr, node in nodes.items()}
    for universe in summary["universes"]:
        rows = [dict(universe=universe, expression=expr, neutralize_mode=mode,
                     train_direction=None, train_metrics=None, val_metrics=None)
                for expr in BASELINES for mode in ("none", "barra_ind")]
        for split in ("train", "val"):
            panel = DailyPanel.load_dir(panel_dir, split=split, universe=universe, horizon_d=horizon_d,
                                        allowed_columns=set(columns.values()), memo_budget_mb=64)
            for row in rows:
                expr = row["expression"]
                if columns[expr] not in panel.data or (split == "val" and row["train_direction"] is None):
                    continue
                metrics = evaluate_daily_factor(panel.evaluate(nodes[expr]), panel, **scoring,
                                                direction=row["train_direction"],
                                                neutralize_mode=row["neutralize_mode"])
                row[split + "_metrics"] = metrics
                if split == "train" and metrics["n_days"]:
                    row["train_direction"] = metrics["direction"]
            del panel
        summary["results"].extend(rows)
    summary = clean_json(summary)
    atomic_json(output / "benchmark_summary.json", summary)
    (output / "benchmark_report.md").write_text(_report(summary), encoding="utf-8")
    return summary

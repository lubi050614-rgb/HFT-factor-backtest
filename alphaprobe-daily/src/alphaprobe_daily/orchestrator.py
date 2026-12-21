"""Campaign loop. Only training leaders enter the planner's research graph."""
from dataclasses import asdict, dataclass, field, replace
import json
from pathlib import Path

from .ast_node import compile_to_prototype_source, depth, parse_expression, walk
from .dag_retriever import DailyBayesianRetriever, FactorNode, format_lineage_context
from .engine import DailyGPConfig, behavior_vector, check_splits, run_daily_gp_search
from .memory import ResearchMemory, atomic_json, clean_json, compute_pool_spectral_health
from .metrics import neutralize_values
from .types import DAILY_COLUMN_TYPES, classify_daily_domain


@dataclass
class DailyCampaignConfig:
    output_dir: Path
    rounds: int = 2
    gp_config: DailyGPConfig = field(default_factory=DailyGPConfig)
    sampling_strategy: str = "softmax"
    universe: str | None = None


def run_daily_campaign(train_panel, val_panel, campaign_cfg, planner):
    check_splits(train_panel, val_panel)
    cfg = DailyCampaignConfig(**campaign_cfg) if isinstance(campaign_cfg, dict) else campaign_cfg
    if cfg.rounds < 1:
        raise ValueError("Positive rounds required")
    output = Path(cfg.output_dir)
    specs = output / "prototypes"
    specs.mkdir(parents=True, exist_ok=True)
    memory = ResearchMemory(output / "memory.json")
    dag = memory.get_dag()
    columns = sorted(set(DAILY_COLUMN_TYPES) & train_panel.data.keys() & val_panel.data.keys())
    mode = cfg.gp_config.neutralize_mode

    def vector(node):
        x = neutralize_values(train_panel.evaluate(node), train_panel, mode)
        return behavior_vector(x, train_panel)

    summary = {"universe": cfg.universe, "horizon_d": cfg.gp_config.horizon_d, "gp_config": asdict(cfg.gp_config),
               "planner": type(planner).__name__, "rounds": [], "prototypes": []}
    report = ["# Daily AlphaPROBE", "", "Training determines direction. Validation uses that fixed sign.",
              f"Neutralization mode `{mode}`.", ""]
    first = len(memory.data["rounds"]) + 1
    summary_path, report_path = output / "summary.json", output / "report.md"
    if first > 1 and summary_path.exists():
        previous = json.loads(summary_path.read_text(encoding="utf-8"))
        if (previous.get("universe", cfg.universe) != cfg.universe or
                DailyGPConfig(**previous["gp_config"]) != cfg.gp_config):
            raise ValueError("Campaign settings changed. Use a fresh output directory.")
        # memory.json is the commit point if a previous run stopped during a write.
        summary["rounds"] = [r for r in previous["rounds"] if r["round_id"] < first]
        summary["prototypes"] = [p for p in previous["prototypes"]
                                 if int(Path(p).stem.split("_")[1]) < first]
        if report_path.exists():
            prior = report_path.read_text(encoding="utf-8").split(f"\n## Round {first} ·", 1)[0]
            report = prior.rstrip().splitlines() + [""]
    emitted = {row["canonical_key"] for r in summary["rounds"] for row in r["champions"]}
    vectors = {key: vector(parse_expression(n.expression)) for key, n in dag.nodes.items()}
    for rid in range(first, first + cfg.rounds):
        config = replace(cfg.gp_config, seed=cfg.gp_config.seed + rid - 1)
        retriever = DailyBayesianRetriever(seed=config.seed, sampling_strategy=cfg.sampling_strategy)
        selection = retriever.retrieve(dag, vectors)
        lineage = format_lineage_context(dag, selection)
        brief = planner.plan(round_id=rid, memory=memory.summarize_for_prompt(),
                             lineage_context=lineage, columns=columns,
                             parents=[dag.nodes[p].expression for p in selection.parent_ids],
                             config=config)
        brief.failed_tombstones = list(memory.tombstones)
        result = run_daily_gp_search(train_panel, val_panel, brief, library_vectors=vectors)
        report += [f"## Round {rid} · {brief.theme}", "",
                   f"Evaluated {result['n_evaluated']} expressions, with "
                   f"{result['effective_trials']:.2f} effective trials.", ""]
        rejected = {gate: sum(not row[gate] for row in result["candidates"])
                    for gate in ("quality_pass", "sign_consistent", "retention_pass", "mono_pass",
                                 "net_pass", "plateau_pass")}
        report += [f"Checked {len(result['candidates'])} unique candidates on validation.", "",
                   "| Gate | Failures |", "| --- | ---: |",
                   *(f"| {gate} | {count} |" for gate, count in rejected.items()), ""]
        if not result["champions"]:
            report += ["No candidate passed all validation gates.", ""]
        for row in result["champions"]:
            key = row["canonical_key"]
            if key in emitted:
                continue
            emitted.add(key)
            node = parse_expression(row["expression"])
            name = f"daily_{rid:03d}_{len(emitted):03d}"
            source = compile_to_prototype_source(node, name=name, mechanism=brief.theme,
                                                 inspiration=lineage, direction=row["train_direction"],
                                                 horizon_d=brief.horizon_d, neutralize_mode=mode)
            file = specs / f"{name}.py"
            file.write_text(source, encoding="utf-8")
            summary["prototypes"].append(str(file.relative_to(output)))
            val = row["val_metrics"]
            report += [f"- `{row['expression']}` with sign {row['train_direction']:+g}, "
                       f"validation IC {val['signed_mean_ic']:.4f}, "
                       f"annualized net excess {val['topk_net_excess_ann']:.2%}, "
                       f"max absolute style correlation {val['max_abs_style_corr']:.4f}"]
        before = len(dag.nodes)
        for row in result["train_leaders"]:
            if row["canonical_key"] in dag.by_key:
                continue
            node = parse_expression(row["expression"])
            cols = tuple(sorted({n.col for n in walk(node) if n.col}))
            domains = tuple(sorted(set(map(classify_daily_domain, cols))))
            ident = f"F{len(dag.nodes)+1:05d}"
            dag.add_node(FactorNode(ident, row["expression"], row["canonical_key"], cols, domains,
                                    depth(node), selection.parent_ids, row["train_qual_score"],
                                    row["train_direction"], row["train_metrics"]), rid, brief.theme)
            vectors[ident] = vector(node)
        if len(dag.nodes) == before:
            for p in selection.parent_ids:
                dag.record_failure(p)
        summary["rounds"].append(result)
        summary["dag_size"] = len(dag.nodes)
        atomic_json(summary_path, summary)
        report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
        memory.data["dag"] = dag.to_dict()
        memory.record_round(dict(round_id=rid, theme=brief.theme, effective_trials=result["effective_trials"],
                                 spectral_health=compute_pool_spectral_health(vectors)),
                            result["failed_tombstones"])
    return clean_json(summary)

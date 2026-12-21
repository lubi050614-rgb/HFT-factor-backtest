"""Planning adapters. External text supplies a theme, columns and typed expressions only."""
import json
import os
from pathlib import Path
import subprocess
from urllib.request import Request, urlopen

from .ast_node import parse_expression, walk
from .engine import DailySearchBrief
from .operators import OPERATORS
from .types import ALLOWED_WINDOWS, DAILY_COLUMN_TYPES, classify_daily_domain

SEEDS = {
    "price_trend": ["cs_ind_neutral(ts_log_ret(adj_close, 20))", "cs_rank(neg(ret_5d))"],
    "volume_liquidity": ["cs_zscore(div_mag(ret_1d, amihud_1d))", "cs_rank(log_turnover)"],
    "intraday_structure": ["cs_rank(neg(overnight_ret))", "cs_demean(close_pos)"],
    "volatility_range": ["neg(cs_rank(hl_range))", "cs_rank(ts_std(ret_1d, 10))"],
    "micro_activity": ["cs_rank(avg_trade_amt)", "cs_rank(ts_delta(num_trades, 5))"],
    "valuation_fundamental": ["cs_rank(ep_ratio_ttm)", "cs_rank(book_to_market_ratio_lf)"],
}


def _columns(expression):
    return {n.col for n in walk(parse_expression(expression)) if n.col}


class HeuristicDailyPlanner:
    def plan(self, *, round_id, memory, lineage_context, columns, parents, config):
        coverage = memory["domain_coverage"]
        domains = sorted(coverage, key=lambda d: (coverage[d], list(coverage).index(d)))
        available = {classify_daily_domain(c) for c in columns}
        focus = [d for d in domains if d in available][:2]
        seeds = [s for d in focus for s in SEEDS[d] if _columns(s) <= set(columns)
                 and s not in lineage_context]
        chosen = {c for c in columns if classify_daily_domain(c) in focus}
        for expr in seeds + parents:
            chosen.update(_columns(expr))
        # Always offer a directional terminal when available, even in a narrow panel.
        for c in ("ret_1d", "ret_5d", "intraday_ret"):
            if c in columns:
                chosen.add(c)
        seeds += [c for c in sorted(chosen) if DAILY_COLUMN_TYPES[c].value == "directional"]
        return DailySearchBrief(round_id, " + ".join(focus), sorted(chosen), config.horizon_d,
                                seed_expressions=seeds, parent_seeds=parents, gp_config=config)


class _JsonPlanner:
    def plan(self, *, round_id, memory, lineage_context, columns, parents, config):
        prompt = json.dumps(dict(
            task="Return only a JSON object with theme (string), allowed_columns and seed_expressions (lists of strings). Use directional roots and bare column identifiers.",
            round_id=round_id, horizon=config.horizon_d, memory=memory, lineage=lineage_context,
            neutralize_mode=config.neutralize_mode, require_positive_net_excess=config.require_positive_net_excess,
            columns={c: DAILY_COLUMN_TYPES[c].value for c in columns}, windows=ALLOWED_WINDOWS,
            operators={k: {"args": [[t.value for t in group] for group in v.arg_types],
                           "out": v.out_type.value, "min_window": v.min_w} for k, v in OPERATORS.items()}))
        plan = json.loads(self.complete(prompt, round_id))
        if (not isinstance(plan, dict) or not isinstance(plan.get("theme"), str)
                or not plan["theme"].strip() or any(not isinstance(plan.get(key), list)
                    or not all(isinstance(s, str) for s in plan[key])
                    for key in ("allowed_columns", "seed_expressions"))):
            raise ValueError("Invalid daily plan")
        selected = set(plan["allowed_columns"]).intersection(columns)
        for expr in parents:
            selected.update(_columns(expr))
        seeds = plan["seed_expressions"]
        if not selected:
            raise ValueError("Invalid daily plan")
        return DailySearchBrief(round_id, str(plan["theme"]), sorted(selected), config.horizon_d,
                                seed_expressions=seeds, parent_seeds=parents, gp_config=config)


class CodexCLIBackend(_JsonPlanner):
    def __init__(self, executable="codex", model: str = "gpt-6.3-astra", reasoning_effort: str = "high"):
        self.executable, self.model, self.reasoning_effort = executable, model, reasoning_effort

    def complete(self, prompt, round_id):
        cmd = [self.executable, "exec", "--sandbox", "read-only", "--skip-git-repo-check",
               "-m", self.model, "-c", f'model_reasoning_effort="{self.reasoning_effort}"', "-"]
        env = os.environ.copy()
        env.pop("OPENAI_API_KEY", None)
        return subprocess.run(cmd, input=prompt, encoding="utf-8", capture_output=True, env=env,
                              check=True, timeout=300).stdout.strip()


class OpenAICompatBackend(_JsonPlanner):
    def __init__(self, base_url=None, model=None, api_key=None):
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        self.model = model or os.environ["OPENAI_MODEL"]
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")

    def complete(self, prompt, round_id):
        body = dict(model=self.model, messages=[dict(role="user", content=prompt)],
                    response_format={"type": "json_object"})
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = Request(self.base_url.rstrip("/") + "/chat/completions",
                          data=json.dumps(body).encode(), headers=headers)
        with urlopen(request, timeout=120) as response:
            return json.load(response)["choices"][0]["message"]["content"]


class PendingLLMResponseError(RuntimeError):
    def __init__(self, prompt_path, response_path=None):
        self.prompt_path = Path(prompt_path)
        self.response_path = (Path(response_path) if response_path is not None else
                              self.prompt_path.with_name(self.prompt_path.name.replace("prompt_", "response_", 1)))
        super().__init__(f"Waiting for planner response at {self.response_path}")


class FileRelayBackend(_JsonPlanner):
    def __init__(self, directory):
        self.directory = Path(directory)

    def complete(self, prompt, round_id):
        self.directory.mkdir(exist_ok=True, parents=True)
        request = self.directory / f"prompt_{round_id}.json"
        response = self.directory / f"response_{round_id}.json"
        request.write_text(prompt, encoding="utf-8")
        if not response.is_file():
            raise PendingLLMResponseError(request, response)
        return response.read_text(encoding="utf-8-sig")

"""Restricted, economically typed macro expressions for native time-series search."""
import ast
import json
import keyword
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from .ast_node import FactorRole, accepts, allowed_root_types_for_role
from .dag_retriever import _NON_TRAIN, train_metrics_only
from .pysr_compiler import TS_UNARY_OPS
from .types import COLUMN_TYPES, ColType

ALLOWED_MACRO_WINDOWS: tuple[int, ...] = (5, 10, 20, 40, 60, 100, 120, 200)
ALLOWED_MACRO_CONSTANTS: frozenset[float] = frozenset({0., .5, 1., 2.})
MAX_MACRO_MICRO_OPS = 8
MAX_MACRO_TS_DEPTH = 2
_TEMPORAL = ("ts_delta", "ts_zscore", "ts_ema", "ts_decay")
_UNARY = ("tanh", "abs", "slog1p", "relu", "neg")
_RESERVED = set(COLUMN_TYPES) | set(TS_UNARY_OPS) | set(_TEMPORAL + _UNARY + ("exp", "sqrt", "log", "pdiv"))


@dataclass(frozen=True)
class MacroOperatorSpec:
    name: str
    params: tuple[str, ...]
    arg_types: tuple[ColType, ...]
    return_type: ColType
    body: str
    rationale: str = ""

    def to_dict(self):
        return dict(name=self.name, params=list(self.params), arg_types=[t.value for t in self.arg_types],
                    return_type=self.return_type.value, body=self.body, rationale=self.rationale)

    @classmethod
    def from_dict(cls, d):
        def kind(v):
            return ColType[v] if v in ColType.__members__ else ColType(v)
        return cls(d["name"], tuple(d["params"]), tuple(map(kind, d["arg_types"])),
                   kind(d["return_type"]), d["body"], d.get("rationale", ""))


def load_macro_specs(source):
    if isinstance(source, (str, Path)):
        source = json.loads(Path(source).read_text(encoding="utf-8"))
    if isinstance(source, Mapping):
        source = source["macros"]
    return [MacroOperatorSpec.from_dict(s) if isinstance(s, Mapping) else s for s in source]


@dataclass(frozen=True)
class CompiledMacro:
    spec: MacroOperatorSpec
    arity: int
    micro_ops: int
    ts_span: int
    operator_complexity: int
    ir: tuple

    def expand(self, args, literal, apply):
        def visit(node):
            op, *children = node
            if op == "param":
                return args[children[0]]
            if op == "literal":
                return literal(children[0])
            return apply(op, *(visit(c) for c in children))
        return visit(self.ir)

    def julia_function(self):
        params = [f"x{i}" for i in range(self.arity)]

        def emit(op, *a):
            if isinstance(op, tuple):
                return f"Main.HftTsCtx.temporal_w({_TEMPORAL.index(op[0])+1}, {op[1]}, {a[0]}, starts, ends)"
            if op in ("+", "-", "*"):
                return f"({a[0]} .{op} {a[1]})"
            if op == "pdiv":
                return f"({a[0]} ./ (abs.({a[1]}) .+ 1e-4))"
            if op == "relu":
                return f"ifelse.(isnan.({a[0]}), NaN, max.({a[0]}, 0.0))"
            if op == "slog1p":
                return f"(sign.({a[0]}) .* log1p.(abs.({a[0]})))"
            return f"(-{a[0]})" if op == "neg" else f"{op}.({a[0]})"
        return f"({', '.join(params)}, starts, ends) -> " + self.expand(params, str, emit)


def compile_macro_spec(spec) -> CompiledMacro:
    from .pysr_ts import COL_TYPE_CODES, CONST, DIR, MAG, PX, _binary_kind
    if isinstance(spec, CompiledMacro):
        spec = spec.spec
    if isinstance(spec, Mapping):
        spec = MacroOperatorSpec.from_dict(spec)
    if not re.fullmatch(r"[a-z][a-z0-9_]{1,23}", spec.name) or keyword.iskeyword(spec.name) or spec.name in _RESERVED:
        raise ValueError("invalid or reserved macro name")
    params = spec.params
    if (len(params) not in (1, 2) or len(set(params)) != len(params) or len(spec.arg_types) != len(params)
            or any(not p.isidentifier() or keyword.iskeyword(p) for p in params)
            or any(t not in COL_TYPE_CODES for t in spec.arg_types) or spec.return_type not in (ColType.DIR, ColType.MAG)):
        raise ValueError("invalid macro signature")
    used = set()
    count = 0

    def visit(n):
        nonlocal count
        if isinstance(n, ast.Name) and n.id in params:
            i = params.index(n.id)
            used.add(i)
            return ("param", i), COL_TYPE_CODES[spec.arg_types[i]], 0
        if isinstance(n, ast.Constant) and type(n.value) in (int, float) and n.value in ALLOWED_MACRO_CONSTANTS:
            return ("literal", float(n.value)), CONST, 0
        if isinstance(n, ast.BinOp) and type(n.op) in (ast.Add, ast.Sub, ast.Mult):
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(n.op)]
            args = [n.left, n.right]
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            op, args = "neg", [n.operand]
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
            op, args = n.func.id, n.args
        else:
            raise ValueError("unsupported macro expression or literal")
        temporal = op in _TEMPORAL
        if temporal:
            if len(args) != 2 or not isinstance(args[1], ast.Constant) or type(args[1].value) != int or args[1].value not in ALLOWED_MACRO_WINDOWS:
                raise ValueError("invalid macro window")
            window = args[1].value
            args = args[:1]
        binary = op in ("+", "-", "*", "pdiv")
        if (not binary and not temporal and op not in _UNARY) or len(args) != (2 if binary else 1):
            raise ValueError("unsupported operator or arity")
        children, kinds, spans = zip(*(visit(arg) for arg in args))
        k = kinds[0]
        if binary:
            k = _binary_kind(op, *kinds)
        elif temporal:
            if k == CONST or (k == PX and op in ("ts_ema", "ts_decay")):
                k = -1
            elif op in ("ts_zscore", "ts_delta"):
                k = DIR
        elif k == PX or (op == "neg" and k == MAG) or (op == "relu" and k == CONST):
            k = -1
        elif k != CONST:
            k = MAG if op in ("relu", "abs") else DIR
        if k < 0:
            raise ValueError("incompatible macro operands")
        count += int(op != "neg" or k != CONST)
        return ((op, window) if temporal else op, *children), k, max(spans) + temporal

    ir, kind, span = visit(ast.parse(spec.body.strip(), mode="eval").body)
    if (len(used) != len(params) or kind != COL_TYPE_CODES[spec.return_type] or
            not 1 <= count <= MAX_MACRO_MICRO_OPS or span > MAX_MACRO_TS_DEPTH):
        raise ValueError("invalid macro result type, unused parameter, complexity or temporal depth")
    return CompiledMacro(spec, len(params), count, span, max(1, (count + 1) // 2), ir)


def macro_map(specs):
    result = {}
    for spec in specs or ():
        m = spec if isinstance(spec, CompiledMacro) else compile_macro_spec(spec)
        if m.spec.name in result:
            raise ValueError(f"duplicate macro {m.spec.name}")
        result[m.spec.name] = m
    return result


def verify_macro_sandbox(spec: MacroOperatorSpec | CompiledMacro, *, check_julia: bool = False) -> CompiledMacro:
    from ...eval.ic import spearman
    from ..causality import panel_prefix_check
    from ..complexity import audit_spec_complexity
    from ..registry import load_prototype_spec
    from .ast_node import Node
    from .pysr_compiler import compile_pysr_prototype, eval_ts_math_np
    from .pysr_env import pysr_available

    m = compile_macro_spec(spec)
    spec = m.spec
    rng = np.random.default_rng(724)
    groups = [slice(i, i+260) for i in range(0, 1040, 260)]
    choices = {ColType.DIR: ["oir", "wdi"], ColType.MAG: ["rv_60s", "depth_bid5"],
               ColType.PX: ["mid_px", "last_px"]}
    data = {}
    for kind, names in choices.items():
        for name in names:
            x = rng.normal(size=1040)
            if kind == ColType.PX:
                x = 100 + .1*x
            if kind == ColType.MAG:
                x = np.exp(.35*x)
            x[50:65] = x[50]
            x[[0, 260, 520]] = [np.nan, np.inf, -np.inf]
            data[name] = x
    panel = pl.DataFrame(dict(date=np.repeat(["20260101", "20260102"], 520),
                              instrument=np.tile(np.repeat(["510300", "510500"], 260), 2),
                              ts_ms=np.tile(np.arange(260)*3000, 4), **data))
    cols = [choices[t].pop(0) for t in spec.arg_types]
    env = {c: data[c] for c in cols}
    call = f"{spec.name}({', '.join(cols)})"

    def evaluate(expr, inputs):
        return eval_ts_math_np(expr, inputs, groups, [m])

    raw = evaluate(call, env)
    if np.isfinite(raw).mean() < .5 or not np.nanstd(raw) > 1e-8:
        raise ValueError("degenerate macro output")
    expr = call if spec.return_type == ColType.DIR else f"ts_d5({call})"
    with TemporaryDirectory() as folder:
        path = Path(folder) / "macro_check.py"
        path.write_text(compile_pysr_prototype(expr, name="macro_check", mechanism="sandbox",
                        inspiration=expr, atom_nodes={c: Node(COLUMN_TYPES[c], col=c) for c in cols},
                        macro_operators=[spec]), encoding="utf-8")
        proto = load_prototype_spec(path)
        if not audit_spec_complexity(path)["passed"] or not panel_prefix_check(panel, proto).passed:
            raise ValueError("macro prototype failed complexity or prefix audit")
        actual = np.concatenate([proto.compute(part).to_numpy() for part in panel.partition_by("date", "instrument")])
        np.testing.assert_allclose(actual, evaluate(expr, env), atol=1e-9, rtol=0)
    for heavy in (False, True):
        perturbed = {}
        for c, x in env.items():
            noise = rng.standard_t(3, len(x))/np.sqrt(3) if heavy else rng.standard_normal(len(x))
            perturbed[c] = x + .05 * x[np.isfinite(x)].std() * noise
        if not spearman(raw, evaluate(call, perturbed)) >= .85:
            raise ValueError("macro perturbation stability below 0.85")
    if check_julia and pysr_available():
        _verify_julia(m, env, groups, raw)
    return m


def _verify_julia(m, env, groups, expected):
    from .pysr_env import require_pysr
    from .pysr_ts import COL_TYPE_CODES, HFT_TS_JULIA_SETUP, _FIT_LOCK, _macro_context
    require_pysr()
    from pysr.julia_import import jl
    from pysr.julia_helpers import jl_array
    with _FIT_LOCK:
        if not jl.seval("isdefined(Main, :HftTsCtx)"):
            jl.seval(HFT_TS_JULIA_SETUP)
        ctx = jl.HftTsCtx
        starts, ends, types = [jl_array(a) for a in (np.array([g.start+1 for g in groups]),
                             np.array([g.stop for g in groups]), np.array([COL_TYPE_CODES[t] for t in m.spec.arg_types], dtype=np.int8))]
        unary = m.arity == 1
        config = _macro_context(jl, jl_array, [m] if unary else [], [] if unary else [m])
        try:
            ctx.set_ctx(starts, ends, jl_array(np.ones(len(expected), bool)), jl_array(np.empty((len(expected), 0))),
                        types, starts, jl.seval("Vector{Vector{Float64}}()"), *config)
            children = ",".join(f"N(feature={i+1})" for i in range(m.arity))
            node = jl.seval(f"let N=SymbolicRegression.Node{{Float64,2}}; N(op={13 if unary else 5}, children=({children},)); end")
            x = np.stack(list(env.values()))
            vals, _, _, _, ok = ctx.eval_ts_node(node, jl_array(x), starts, ends, types)
            if not ok:
                raise ValueError("Julia rejected macro node")
            np.testing.assert_allclose(np.asarray(vals), expected, atol=1e-9, rtol=0)
        finally:
            ctx.reset_ctx()


def filter_valid_macros(specs: Iterable, *, check_julia: bool = False) -> tuple[list[CompiledMacro], list[dict]]:
    accepted, rejected, seen = [], [], set()
    for spec in specs:
        name = spec.get("name") if isinstance(spec, Mapping) else getattr(getattr(spec, "spec", spec), "name", None)
        try:
            if name in seen:
                raise ValueError("duplicate macro name")
            seen.add(name)
            accepted.append(verify_macro_sandbox(spec, check_julia=check_julia))
        except Exception as exc:
            rejected.append(dict(name=name, reason=str(exc)))
    return accepted, rejected


def diagnose_parent_weaknesses(lineage_context: Mapping | None, target_role: str = "predictive") -> dict:
    """Project lineage to training diagnostics and failed expressions, never free-text reviews."""
    role = FactorRole(target_role).value
    # These are prompt hints, not search gates.
    floors = {
        "predictive": {"lag1_ret": .5, "turn_match": .5, "sign_agree": .6, "icir": .5},
        "taker": {"net_edge_bps": 0., "t_stat": 1., "daily_positive_rate": .5, "coverage_penalty": .8},
        "maker_filter": {"quality_gain_bps": 0., "admission_rate": .05},
        "maker_fill_pred": {"auc": .55, "brier_skill": 0.},
        "maker_toxicity": {"avoidance_gain_bps": 0.},
        "arb_risk": {"avoidance_gain_bps": 0.},
    }[role]
    context = lineage_context or {}
    selected = list(context.get("selected_parents", []))
    if context.get("suggested_cross_partner"):
        selected.append(context["suggested_cross_partner"])
    parents, failed = [], []
    for parent in selected:
        metrics = train_metrics_only(parent.get("train_metrics", {}))
        weak = [k for k, floor in floors.items() if k in metrics and
                (abs(metrics[k]) if k == "icir" else metrics[k]) <= floor]
        if role == "maker_filter":
            weak.extend(k for k in ("incomplete_rate", "extra_incomplete_rate") if metrics.get(k, 0) > 0)
        if role in ("maker_toxicity", "arb_risk") and abs(metrics.get("alert_rate", .1) - .1) > .02:
            weak.append("alert_rate")
        parents.append(dict(node_id=parent.get("node_id"), expression=parent.get("expression"),
                            train_metrics=metrics, bottlenecks=weak))
        for item in parent.get("failed_siblings", []):
            expr = item.get("expression") if isinstance(item, Mapping) else item
            if isinstance(expr, str) and expr not in failed:
                failed.append(expr)
    return dict(target_role=role, parents=parents, failed_siblings=failed)


def _training_context(value):
    """Apply the DAG partition exclusions to caller-supplied diagnostics too."""
    if isinstance(value, Mapping):
        return {k: train_metrics_only(v) if k == "train_metrics" else _training_context(v)
                for k, v in value.items() if not _NON_TRAIN.search(k)}
    if isinstance(value, (list, tuple)):
        return [_training_context(item) for item in value]
    return value


def build_macro_synthesis_prompt(theme: str, allowed_columns: Sequence[str], column_types: Mapping[str, ColType], *,
                                 slice_ic_blindspots: Mapping | None = None, existing_macros: Sequence[str] = (),
                                 max_proposals: int = 4, lineage_context: Mapping | None = None,
                                 target_role: str = "predictive", parent_weaknesses: Mapping | None = None) -> str:
    targeted = lineage_context is not None or parent_weaknesses is not None or target_role != "predictive"
    if targeted:
        slice_ic_blindspots = _training_context(slice_ic_blindspots)
    prompt = (f"Theme {theme}. Propose up to {max_proposals} macros as JSON "
            '{"macros":[{"name":"...", "params":["x"], "arg_types":["DIR"], "return_type":"DIR", '
            '"body":"tanh(x)", "rationale":"..."}]}. '
            "Name MUST match ^[a-z][a-z0-9_]{1,23}$ (max 24 chars, short snake_case). "
            "Use all 1-2 parameters. "
            f"Use +,-,*,pdiv,neg,tanh,abs,slog1p,relu or {_TEMPORAL} with literal windows {ALLOWED_MACRO_WINDOWS}. "
            "Constants 0, 0.5, 1, 2 only. At most 8 operations and 2 nested windows "
            "(prefer <=1 window op inside each macro so outer ts_z5/ts_z10/ts_d5 can compose on top). "
            "Use PX only in delta or zscore. Return DIR or MAG. "
            f"Columns {[(c, column_types[c].name) for c in allowed_columns]}. "
            f"Existing names {list(existing_macros)}. Slice IC blindspots {slice_ic_blindspots}.")
    if not targeted:
        return prompt
    roots = "DIR|MAG" if accepts(allowed_root_types_for_role(target_role), ColType.MAG) else "DIR"
    prompt = prompt.replace("Return DIR or MAG.", f"Return {roots} only.")
    if parent_weaknesses is None:
        parent_weaknesses = diagnose_parent_weaknesses(lineage_context, target_role)
    else:
        parent_weaknesses = _training_context(parent_weaknesses)
    return (prompt + f" Target role {FactorRole(target_role).value}. Address parent bottlenecks and avoid "
            "failed siblings. Training diagnostics " + json.dumps(parent_weaknesses, sort_keys=True, allow_nan=False))


def parse_llm_macro_proposals(payload: str | Mapping | Sequence, *,
                              check_julia: bool = False) -> tuple[list[CompiledMacro], list[dict]]:
    try:
        if isinstance(payload, str):
            payload = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", payload.strip()))
        if isinstance(payload, Mapping):
            payload = payload["macros"]
        return filter_valid_macros(payload, check_julia=check_julia)
    except (KeyError, TypeError, ValueError) as exc:
        return [], [dict(name=None, reason=str(exc))]

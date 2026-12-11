"""Restricted algebra shared by Pareto scoring and standalone prototype emission."""
import ast
import inspect
import math
import operator
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache

import numpy as np

from .ast_node import Node
from .operators import OPERATORS, finite, signed_log


def expand_template_equation(equation: str, combine: str,
                             expr_arg_names: Mapping[str, Sequence[str]]) -> str:
    bodies = {}
    for definition in equation.strip().rstrip(";").split(";"):
        name, sep, body = definition.partition("=")
        name = name.strip()
        if not sep or name not in expr_arg_names or name in bodies:
            raise ValueError(f"invalid template definition {definition!r}")
        args = expr_arg_names[name]

        def positional(match):
            pos = int(match[1])
            if not 1 <= pos <= len(args):
                raise ValueError(f"invalid positional argument {match[0]}")
            return args[pos - 1]

        bodies[name] = re.sub(r"#(\d+)", positional, body.strip())
    if bodies.keys() != expr_arg_names.keys():
        raise ValueError("incomplete template equation")
    for name, body in bodies.items():
        args = r"\s*,\s*".join(map(re.escape, expr_arg_names[name]))
        combine, count = re.subn(rf"\b{re.escape(name)}\(\s*{args}\s*\)", lambda _: f"({body})", combine)
        if not count:
            raise ValueError(f"missing template call {name}")
    return combine


_BINARY = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "pdiv"}
TS_UNARY_OPS: dict[str, tuple[str, int]] = {
    "ts_d5": ("ts_delta", 5), "ts_d20": ("ts_delta", 20),
    "ts_z5": ("ts_zscore", 5), "ts_z10": ("ts_zscore", 10), "ts_z20": ("ts_zscore", 20), "ts_z40": ("ts_zscore", 40),
    "ts_ema20": ("ts_ema", 20), "ts_ema100": ("ts_ema", 100),
    "ts_decay20": ("ts_decay_lin", 20),
}
_ARITY = dict(pdiv=2, tanh=1, abs=1, slog1p=1, exp=1, sqrt=1, log=1)
_ARITY.update(dict.fromkeys(TS_UNARY_OPS, 1))


def _power(node):
    try:
        exponent = ast.literal_eval(node)
    except (ValueError, TypeError):
        exponent = None
    if type(exponent) is not int or abs(exponent) > 8:
        raise ValueError("expected a small integer exponent")
    return exponent


def _walk(node, env, literal, apply, macros=None):
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.Constant) and type(node.value) in (float, int) and math.isfinite(node.value):
        return literal(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        arg = _walk(node.operand, env, literal, apply, macros)
        return apply("neg", arg) if isinstance(node.op, ast.USub) else arg
    if isinstance(node, ast.BinOp):
        left = _walk(node.left, env, literal, apply, macros)
        if isinstance(node.op, ast.Pow):
            return apply("**", left, _power(node.right))
        op = _BINARY.get(type(node.op))
        if op:
            return apply(op, left, _walk(node.right, env, literal, apply, macros))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        if macros and node.func.id in macros and macros[node.func.id].arity == len(node.args):
            return apply(node.func.id, *(_walk(arg, env, literal, apply, macros) for arg in node.args))
        if _ARITY.get(node.func.id) == len(node.args):
            return apply(node.func.id, *(_walk(arg, env, literal, apply, macros) for arg in node.args))
    raise ValueError(f"unsupported PySR expression: {ast.unparse(node)}")


@lru_cache(maxsize=512)
def _tree(expr):
    try:
        return ast.parse(expr.strip().replace("^", "**"), mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"invalid PySR expression {expr!r}") from exc


def parse_math_expr(expr_str, symbol_names, macro_operators=None):
    from .pysr_macros import macro_map
    tree = _tree(expr_str)
    _walk(tree, dict.fromkeys(symbol_names), lambda _: None, lambda *_: None, macro_map(macro_operators))
    return tree


def referenced_atoms(expr, names, macro_operators=None):
    tree = parse_math_expr(expr, names, macro_operators)
    functions = {n.func for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and n not in functions}


_NUMPY = {"+": operator.add, "-": operator.sub, "*": operator.mul, "**": np.power,
          "neg": operator.neg, "pdiv": lambda x, y: x / (np.abs(y) + 1e-4),
          "tanh": np.tanh, "abs": np.abs, "slog1p": lambda x: np.sign(x) * np.log1p(np.abs(x)),
          "exp": lambda x: np.exp(np.clip(x, -10, 10)), "sqrt": lambda x: np.sqrt(np.abs(x)),
          "log": lambda x: np.log(np.abs(x) + 1e-8)}


def eval_math_np(expr_str, env):
    with np.errstate(all="ignore"):
        values = {k: np.asarray(v, dtype=float) for k, v in env.items()}
        result = _walk(_tree(expr_str), values, np.float64, lambda op, *a: _NUMPY[op](*a))
        if values:
            result = np.broadcast_to(result, next(iter(values.values())).shape)
        return np.where(np.isfinite(result), result, np.nan)


def _ts_np(op, x, w):
    x = np.where(np.isfinite(x), x, np.nan)
    out = np.full(x.shape, np.nan)
    if op == "ts_delta":
        out[w:] = x[w:] - x[:-w]
    elif op == "ts_ema":
        alpha = 2.0 / (w + 1)
        state = np.nan
        for i in np.flatnonzero(np.isfinite(x)):
            state = x[i] if np.isnan(state) else alpha * x[i] + (1 - alpha) * state
            out[i] = state
    elif len(x) >= w:
        windows = np.lib.stride_tricks.sliding_window_view(x, w)
        if op == "ts_zscore":
            # Compute both passes in coordinates relative to the latest price.
            offsets = windows - x[w - 1:, None]
            mean = offsets.mean(axis=1)
            sd = np.sqrt(np.mean((offsets - mean[:, None]) ** 2, axis=1))
            out[w - 1:] = -mean / (sd + 1e-8)
        else:
            out[w - 1:] = (windows @ np.arange(1, w + 1)) / (0.5 * w * (w + 1))
    return out


def eval_ts_math_np(expr_str: str, env: Mapping[str, np.ndarray], groups: Sequence[slice], macro_operators=None) -> np.ndarray:
    tree = _tree(expr_str)
    from .pysr_macros import macro_map
    macros = macro_map(macro_operators)
    if not macros and not any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
               and n.func.id in TS_UNARY_OPS for n in ast.walk(tree)):
        return eval_math_np(expr_str, env)
    size = len(next(iter(env.values())))
    values = {k: np.asarray(v, dtype=float) for k, v in env.items()}

    if macros:
        values = {k: np.where(np.isfinite(v), v, np.nan) for k, v in values.items()}

    def apply(op, *args):
        if op in macros:
            return macros[op].expand(args, np.float64, apply)
        if op == "relu":
            return np.where(np.isfinite(args[0]), np.maximum(args[0], 0.), np.nan)
        if not isinstance(op, tuple) and op not in TS_UNARY_OPS:
            return _NUMPY[op](*args)
        kind, w = TS_UNARY_OPS.get(op, op)
        x = np.broadcast_to(args[0], (size,))
        out = np.full(size, np.nan)
        for s in groups:
            out[s] = _ts_np(kind, x[s], w)
        return out

    with np.errstate(all="ignore"):
        result = _walk(tree, values, np.float64, apply, macros)
    return np.where(np.isfinite(result), result, np.nan)


def _literals(node):
    # Exponents select a discrete operator and are not fitted coefficients.
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        yield from _literals(node.left)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        yield node
    elif isinstance(node, ast.Constant):
        yield node
    else:
        for child in ast.iter_child_nodes(node):
            yield from _literals(child)


def extract_constants(expr_str):
    return [float(ast.literal_eval(n)) for n in _literals(_tree(expr_str))]


def perturb_constants(expr_str, factor, idx):
    tree = ast.parse(ast.unparse(_tree(expr_str)), mode="eval")
    target = list(_literals(tree))[idx]

    class Perturb(ast.NodeTransformer):
        def visit(self, node):
            if node is target:
                return ast.Constant(float(ast.literal_eval(node)) * factor)
            return super().visit(node)

    return ast.unparse(Perturb().visit(tree))


def constant_plateau_check(expr_str, eval_ic_fn, *, pct=0.2, min_ratio=0.6):
    indices = [i for i, value in enumerate(extract_constants(expr_str)) if value]
    if not indices:
        return True
    base = eval_ic_fn(expr_str)
    if not np.isfinite(base) or base == 0:
        return False
    for i in indices:
        for factor in (1 - pct, 1 + pct):
            ic = eval_ic_fn(perturb_constants(expr_str, factor, i))
            if not (np.isfinite(ic) and ic * base > 0 and abs(ic) >= min_ratio * abs(base)):
                return False
    return True


_POLARS = {"+": "({0} + {1})", "-": "({0} - {1})", "*": "({0} * {1})", "**": "{0}.pow({1})",
           "neg": "(-{0})", "pdiv": "({0} / ({1}.abs() + 1e-4))", "tanh": "{0}.tanh()",
           "abs": "{0}.abs()", "slog1p": "signed_compress({0})", "exp": "{0}.clip(-10, 10).exp()",
           "sqrt": "{0}.abs().sqrt()", "log": "({0}.abs() + 1e-8).log()"}


def signed_compress(x):
    import polars as pl
    return pl.when(x >= 0).then(x.abs().log1p()).otherwise(-x.abs().log1p())


def _ts_delta(x, w):
    x = finite(x)
    return x - x.shift(w)


def _ts_zscore(x, w):
    # Recompute both moments per window. A sliding variance can retain
    # roundoff from earlier windows, especially after a large price jump.
    x = finite(x)
    offsets = pl.concat_list([x.shift(i) - x for i in reversed(range(w))])
    u = pl.element()
    sd = offsets.list.eval((u - u.mean()).pow(2)).list.mean().sqrt()
    valid = x.is_not_null().cast(pl.Int32).rolling_sum(w) == w
    return pl.when(valid).then(-offsets.list.mean() / (sd + 1e-8))


def _ts_ema(x, w):
    x = finite(x)
    return pl.when(x.is_finite()).then(x.ewm_mean(span=w, adjust=False, ignore_nulls=True))


def _ts_decay(x, w):
    x = finite(x)
    valid = x.is_not_null().cast(pl.Int32).rolling_sum(w) == w
    return pl.when(valid).then(x.fill_null(0).rolling_sum(w, weights=list(range(1, w + 1))) / (0.5 * w * (w + 1)))


_TS_HELPERS = {"ts_delta": _ts_delta, "ts_zscore": _ts_zscore,
               "ts_ema": _ts_ema, "ts_decay_lin": _ts_decay}
for _name, (_kind, _width) in TS_UNARY_OPS.items():
    _args = f"{{0}}, {_width}"
    _POLARS[_name] = f"{_TS_HELPERS[_kind].__name__}({_args})"


def compile_pysr_prototype(expr_str: str, *, name: str, mechanism: str, inspiration: str,
                           atom_nodes: Mapping[str, Node], max_cols=4, atom_scaling=None, macro_operators=None) -> str:
    from .pysr_macros import macro_map
    macros = macro_map(macro_operators)
    used = sorted(referenced_atoms(expr_str, atom_nodes, macros.values()))
    cols = sorted(set().union(*(atom_nodes[k].columns for k in used)))
    if not cols or len(cols) > min(4, max_cols):
        raise ValueError("PySR prototype requires one to four columns within the brief's budget")
    helpers = {finite: None}
    bindings, lines = {}, []

    def render(node):
        if node.window is not None:
            return str(node.window)
        if node not in bindings:
            if node.col:
                value = f"pl.col({node.col!r}).cast(pl.Float64)"
            else:
                op = OPERATORS[node.op]
                value = op.to_polars_code(*(render(c) for c in node.children))
                for helper in op.helpers:
                    if helper is signed_log:
                        value = value.replace("signed_log(", "signed_compress(")
                        helper = signed_compress
                    helpers[helper] = None
            symbol = f"atom_{len(lines)}"
            lines.append(f"    {symbol} = finite({value})")
            bindings[node] = symbol
        return bindings[node]

    symbols = {}
    for key in used:
        value = render(atom_nodes[key])
        if atom_scaling is not None:
            mean, scale = atom_scaling[key]
            mean, scale = float(mean), float(scale)
            if mean == 0.0 and scale == 1.0:
                pass
            elif mean == 0.0:
                value = f"({value} / {scale!r})"
            else:
                value = f"(({value} - {mean!r}) / {scale!r})"
        symbols[key] = value

    def apply(op, *args):
        if op in macros:
            return macros[op].expand(args, literal, apply)
        if op == "relu":
            return f"pl.when(({args[0]}).is_not_null()).then(({args[0]}).clip(lower_bound=0.0))"
        if op == "slog1p":
            helpers[signed_compress] = None
        if op in TS_UNARY_OPS or isinstance(op, tuple):
            kind, w = TS_UNARY_OPS.get(op, op)
            helper = _TS_HELPERS["ts_decay_lin" if kind == "ts_decay" else kind]
            helpers[helper] = None
            # Materialize the operand once before window operations reference it.
            key = f"ts_input_{len(lines)}"
            lines.append(f"    {key} = {('__pysr_' + key)!r}")
            lines.append(f"    part = part.with_columns(({args[0]}).alias({key}))")
            return f"{helper.__name__}(pl.col({key}), {w})"
        return _POLARS[op].format(*args)

    def literal(v):
        return f"pl.lit({float(v)!r})"

    root = _walk(_tree(expr_str), symbols, literal, apply, macros)
    source = "\n\n".join(inspect.getsource(h) for h in helpers)
    imports = "import numpy as np\n" if "np." in source else ""
    return (imports + "import polars as pl\nfrom hft_autofactor.explore.registry import explore_prototype\n\n"
            + source + "\n\ndef compute(part: pl.DataFrame) -> pl.Series:\n" + "\n".join(lines)
            + f"\n    return part.select(finite({root}).alias('value')).to_series()\n\n"
            + f"PROTOTYPE = explore_prototype(name={name!r}, mechanism={mechanism!r}, "
              f"inspiration={inspiration!r}, info_set={', '.join(cols)!r}, compute=compute)\n")

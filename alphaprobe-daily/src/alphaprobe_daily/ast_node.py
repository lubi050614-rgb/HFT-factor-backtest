"""Typed expression grammar. No Python evaluation of planner input."""
import ast
from dataclasses import dataclass, replace
import json
import random

from .operators import OPERATORS
from .types import ALLOWED_WINDOWS, ColType, DAILY_COLUMN_TYPES

DIR, WIN = ColType.DIR, ColType.WIN
_REDUNDANT = {"cs_rank", "cs_zscore", "cs_demean", "cs_ind_neutral", "cs_barra_neutral", "ts_zscore",
              "ts_rank", "tanh_clip", "signed_log1p", "neg"}


@dataclass(frozen=True)
class Node:
    out_type: ColType
    col: str | None = None
    window: int | None = None
    op: str | None = None
    children: tuple["Node", ...] = ()


def walk(node):
    yield node
    for child in node.children:
        yield from walk(child)


def depth(node):
    return 1 + max((depth(c) for c in node.children), default=0)


def _render(node, canonical):
    if node.col is not None:
        return node.col
    if node.window is not None:
        return str(node.window)
    args = [_render(c, canonical) for c in node.children]
    if canonical and node.op in ("add_cs", "ts_corr"):
        args[:2] = sorted(args[:2])
    return f"{node.op}({', '.join(args)})"


def to_expr_str(node):
    return _render(node, False)


def canonical_key(node):
    return _render(node, True)


def parse_expression(expression):
    def convert(tree):
        if isinstance(tree, ast.Name) and tree.id in DAILY_COLUMN_TYPES:
            return Node(DAILY_COLUMN_TYPES[tree.id], col=tree.id)
        if isinstance(tree, ast.Constant) and type(tree.value) is int:
            return Node(WIN, window=tree.value)
        if (isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name)
                and not tree.keywords and tree.func.id in OPERATORS):
            op = tree.func.id
            return Node(OPERATORS[op].out_type, op=op, children=tuple(map(convert, tree.args)))
        raise ValueError("Unknown daily column, operator or syntax")
    try:
        return convert(ast.parse(expression.strip(), mode="eval").body)
    except SyntaxError as exc:
        raise ValueError("Invalid expression") from exc


def validate(node, max_depth=4, max_nodes=12, max_cols=4, target_type=DIR):
    nodes = list(walk(node))
    if target_type is not None and node.out_type != target_type:
        raise ValueError("Unexpected root type")
    if (depth(node) > max_depth or len(nodes) > max_nodes or
            len({n.col for n in nodes if n.col}) > max_cols):
        raise ValueError("Expression exceeds search limits")
    for n in nodes:
        if sum(v is not None for v in (n.col, n.window, n.op)) != 1 or (not n.op and n.children):
            raise ValueError("Malformed node")
        if n.col is not None:
            if DAILY_COLUMN_TYPES.get(n.col) != n.out_type:
                raise ValueError("Unknown or mistyped column")
        elif n.window is not None:
            if n.out_type != WIN or type(n.window) is not int or n.window not in ALLOWED_WINDOWS:
                raise ValueError("Invalid window")
        else:
            spec = OPERATORS.get(n.op)
            if not spec or n.out_type != spec.out_type or len(n.children) != len(spec.args):
                raise ValueError(f"Invalid operator signature: {n.op}")
            for c, allowed in zip(n.children, spec.arg_types):
                if c.out_type not in allowed or (c.window is not None and c.window < spec.min_w):
                    raise ValueError(f"Invalid type or window for {n.op}")
                if c.op == n.op and n.op in _REDUNDANT:
                    raise ValueError(f"Redundant {n.op}")
            if spec.distinct and canonical_key(n.children[0]) == canonical_key(n.children[1]):
                raise ValueError("Operands must differ")
            if n.op == "ts_ema_diff" and not n.children[1].window < n.children[2].window:
                raise ValueError("EMA requires short < long")
    return True


def substitute(node, old, new):
    """Replace one occurrence by identity (or by preorder index)."""
    if isinstance(old, int):
        old = list(walk(node))[old]
    if node is old:
        return new
    return replace(node, children=tuple(substitute(c, old, new) for c in node.children))


def window_neighbors(node):
    for leaf in walk(node):
        if leaf.window is None:
            continue
        idx = ALLOWED_WINDOWS.index(leaf.window)
        for i in (idx - 1, idx + 1):
            if 0 <= i < len(ALLOWED_WINDOWS):
                other = substitute(node, leaf, Node(WIN, window=ALLOWED_WINDOWS[i]))
                try:
                    validate(other, depth(node), len(list(walk(node))), len(DAILY_COLUMN_TYPES),
                             node.out_type)
                except ValueError:
                    continue
                yield other


def random_tree(rng=None, allowed_columns=None, allowed_ops=None, *, max_depth=4,
                max_nodes=12, max_cols=4, target_type=DIR):
    rng = rng or random.Random()
    cols = list(DAILY_COLUMN_TYPES if allowed_columns is None else allowed_columns)
    ops = list(OPERATORS if allowed_ops is None else allowed_ops)

    def grow(kind, remaining):
        leaves = [c for c in cols if DAILY_COLUMN_TYPES[c] == kind]
        choices = [op for op in ops if OPERATORS[op].out_type == kind]
        if leaves and (remaining == 1 or not choices or rng.random() < .25):
            return Node(kind, col=rng.choice(leaves))
        if remaining <= 1 or not choices:
            raise ValueError("No eligible terminal")
        op = rng.choice(choices)
        spec = OPERATORS[op]
        windows = [w for w in ALLOWED_WINDOWS if w >= spec.min_w]
        args = []
        for kinds in spec.arg_types:
            if WIN in kinds:
                args.append(Node(WIN, window=rng.choice(windows)))
            else:
                available = [k for k in kinds if any(DAILY_COLUMN_TYPES[c] == k for c in cols)]
                args.append(grow(rng.choice(available or kinds), remaining-1))
        return Node(kind, op=op, children=tuple(args))

    for _ in range(100):
        try:
            node = grow(target_type, max_depth)
            validate(node, max_depth, max_nodes, max_cols, target_type)
            return node
        except ValueError:
            continue
    raise ValueError("No feasible expression found")


def mutate_tree(node, rng=None, allowed_columns=None, allowed_ops=None, **limits):
    rng = rng or random.Random()
    for _ in range(20):
        leaf = rng.choice(list(walk(node)))
        try:
            if leaf.out_type == WIN:
                branch = Node(WIN, window=rng.choice(ALLOWED_WINDOWS))
            else:
                branch = random_tree(rng, allowed_columns, allowed_ops, target_type=leaf.out_type,
                                     **limits)
            child = substitute(node, leaf, branch)
            validate(child, **limits)
            if child != node:
                return child
        except ValueError:
            continue
    return node


def crossover_trees(a, b, rng=None, **limits):
    rng = rng or random.Random()
    pairs = [(x, y) for x in walk(a) for y in walk(b) if x.out_type == y.out_type and x != y]
    rng.shuffle(pairs)
    for x, y in pairs:
        child = substitute(a, x, y)
        try:
            validate(child, **limits)
            return child
        except ValueError:
            continue
    return a


def compile_to_prototype_source(node, *, name, mechanism="", inspiration="", **metadata):
    validate(node, depth(node), len(list(walk(node))), len(DAILY_COLUMN_TYPES))
    info = dict(metadata, name=name, mechanism=mechanism, inspiration=inspiration,
                expression=to_expr_str(node), canonical_key=canonical_key(node))
    # Round-trip JSON to restrict generated literals to passive metadata.
    info = json.loads(json.dumps(info, allow_nan=False))
    return f'''"""Daily factor prototype. Requires alphaprobe_daily."""
import numpy as np
from alphaprobe_daily.ast_node import parse_expression
from alphaprobe_daily.panel import DailyPanel

PROTOTYPE = {info!r}
_NODE = parse_expression(PROTOTYPE["expression"])


def compute(panel: DailyPanel) -> np.ndarray:
    return panel.evaluate(_NODE)
'''

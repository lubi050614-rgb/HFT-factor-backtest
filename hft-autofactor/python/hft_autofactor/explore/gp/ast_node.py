"""Validated expression grammar, typed variation and standalone prototype rendering."""
from dataclasses import dataclass, replace
from enum import Enum
from functools import cached_property
import ast
import inspect
import re
from typing import Mapping

from .operators import OPERATORS, finite
from .types import ALLOWED_WINDOWS, COLUMN_TYPES, ColType


DISTINCT_OPERANDS = {"imbalance", "log_ratio", "sub_mag", "px_log_ratio", "sub_z",
                     "add_z", "agree_gate", "ts_corr"}


class FactorRole(str, Enum):
    PREDICTIVE = "predictive"
    TAKER = "taker"
    MAKER_FILTER = "maker_filter"
    MAKER_FILL_PRED = "maker_fill_pred"
    MAKER_TOXICITY = "maker_toxicity"
    ARB_RISK = "arb_risk"


def allowed_root_types_for_role(role: str | FactorRole) -> ColType | frozenset[ColType]:
    if FactorRole(role) in (FactorRole.PREDICTIVE, FactorRole.TAKER):
        return ColType.DIR
    return frozenset((ColType.DIR, ColType.MAG))


def accepts(required, actual):
    return actual == required if isinstance(required, ColType) else actual in required


@dataclass(frozen=True)
class Node:
    out_type: ColType
    col: str | None = None
    window: int | None = None
    op: str | None = None
    children: tuple["Node", ...] = ()

    def __post_init__(self):
        if not isinstance(self.out_type, ColType) or not isinstance(self.children, tuple):
            raise ValueError("nodes require an economic type and an immutable tuple of children")
        if sum(v is not None for v in (self.col, self.window, self.op)) != 1:
            raise ValueError("expected one terminal or operator")
        if self.op is None:
            if self.children:
                raise ValueError("terminal cannot have children")
            if self.col is not None and COLUMN_TYPES.get(self.col) != self.out_type:
                raise ValueError(f"invalid column type for {self.col}")
            if self.window is not None and (self.window not in ALLOWED_WINDOWS
                    or type(self.window) is not int or self.out_type != ColType.WIN):
                raise ValueError(f"invalid window {self.window}")
            return
        spec = OPERATORS.get(self.op)
        if (spec is None or spec.return_type != self.out_type
                or len(self.children) != len(spec.arg_types)
                or not all(accepts(t, c.out_type) for t, c in zip(spec.arg_types, self.children))):
            raise ValueError(f"invalid signature for {self.op}")
        if self.op in DISTINCT_OPERANDS and self.children[0] == self.children[1]:
            raise ValueError(f"{self.op} requires distinct operands")
        if self.op in {"ts_zscore", "tanh_clip", "signed_log1p", "ts_rank"}:
            if self.children[0].op == self.op:
                raise ValueError(f"redundant nesting of {self.op}")
        if self.op == "ts_ema_diff" and self.children[1].window >= self.children[2].window:
            raise ValueError("EMA spans must be increasing")

    @cached_property
    def size(self):
        return 1 + sum(c.size for c in self.children)

    @cached_property
    def depth(self):
        return 1 + max((c.depth for c in self.children), default=0)

    @cached_property
    def columns(self):
        if self.col is not None:
            return frozenset((self.col,))
        return frozenset().union(*(c.columns for c in self.children))


def validate(node, max_depth=4, max_nodes=12, max_cols=4, target_type=ColType.DIR):
    if not accepts(target_type, node.out_type):
        expected = target_type.name if isinstance(target_type, ColType) else "/".join(t.name for t in target_type)
        raise ValueError(f"expected {expected} root")
    if node.depth > max_depth or node.size > max_nodes or len(node.columns) > min(4, max_cols):
        raise ValueError("expression exceeds depth, node or column budget")
    return node


def parse_expression(expr_str: str, col_types: Mapping[str, ColType] = COLUMN_TYPES,
                     **limits) -> Node:
    tokens = iter(re.findall(r"[A-Za-z_]\w*|\d+|[^\s]", expr_str))
    token = next(tokens, None)

    def take():
        nonlocal token
        current, token = token, next(tokens, None)
        return current

    def parse():
        name = take()
        if name is None:
            raise ValueError("unexpected end of expression")
        if token != "(":
            if name.isdecimal():
                return Node(ColType.WIN, window=int(name))
            if name not in col_types:
                raise ValueError(f"unknown column {name!r}")
            return Node(col_types[name], col=name)
        if name not in OPERATORS:
            raise ValueError(f"unknown operator {name!r}")
        take()
        children = [parse()]
        while token == ",":
            take()
            children.append(parse())
        if take() != ")":
            raise ValueError("expected closing parenthesis")
        return Node(OPERATORS[name].return_type, op=name, children=tuple(children))

    root = parse()
    if token is not None:
        raise ValueError(f"unexpected trailing token {token!r}")
    return validate(root, **limits)


COMMUTATIVE_OPS = frozenset({"add_z", "ts_corr"})


def canonical_key(node: Node) -> str:
    if node.op is None:
        return node.col or str(node.window)
    parts = [canonical_key(child) for child in node.children]
    if node.op in COMMUTATIVE_OPS and len(parts) >= 2 and parts[0] > parts[1]:
        parts[0], parts[1] = parts[1], parts[0]
    return f"{node.op}({', '.join(parts)})"


def to_expr_str(node: Node) -> str:
    if node.op:
        return f"{node.op}({', '.join(map(to_expr_str, node.children))})"
    return node.col or str(node.window)


def walk(node, path=()):
    yield path, node
    for i, child in enumerate(node.children):
        yield from walk(child, (*path, i))


def substitute(node, path, replacement):
    if not path:
        return replacement
    i, *rest = path
    children = list(node.children)
    children[i] = substitute(children[i], rest, replacement)
    return replace(node, children=tuple(children))


def _choice(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def random_tree(rng, target_type: ColType | frozenset[ColType] = ColType.DIR,
                allowed_cols=COLUMN_TYPES, allowed_ops=None, max_depth=4, max_nodes=12, max_cols=4):
    ops = [OPERATORS[k] for k in sorted(OPERATORS if allowed_ops is None else allowed_ops)]
    cols = sorted(allowed_cols)

    def grow(kind, depth, budget, used, exclude=None):
        if kind == ColType.WIN:
            return Node(kind, window=_choice(rng, ALLOWED_WINDOWS))
        terminals = [c for c in cols if COLUMN_TYPES[c] == kind
                     and (exclude is None or c != exclude.col)
                     and (c in used or len(used) < min(4, max_cols))]
        choices = [op for op in ops if op.return_type == kind and depth > 1
                   and len(op.arg_types) < budget]
        rng.shuffle(choices)
        if terminals and (not choices or rng.random() < 0.35):
            return Node(kind, col=_choice(rng, terminals))
        for op in choices:
            children = []
            remaining = budget - 1
            local = used.copy()
            try:
                for i, arg in enumerate(op.arg_types):
                    kinds = [k for k in ColType if accepts(arg, k)]
                    rng.shuffle(kinds)
                    for child_kind in kinds:
                        try:
                            exclude_child = children[0] if i == 1 and op.name in DISTINCT_OPERANDS else None
                            child = grow(child_kind, depth - 1,
                                         remaining - (len(op.arg_types) - i - 1), local, exclude_child)
                            break
                        except ValueError:
                            continue
                    else:
                        raise ValueError("no feasible child")
                    children.append(child)
                    local.update(child.columns)
                    remaining -= child.size
                if op.name == "ts_ema_diff":
                    spans = sorted(rng.choice(ALLOWED_WINDOWS, 2, replace=False))
                    children[1:] = [Node(ColType.WIN, window=int(w)) for w in spans]
                candidate = Node(kind, op=op.name, children=tuple(children))
                if candidate != exclude:
                    return candidate
            except ValueError:
                continue
        if terminals:
            return Node(kind, col=_choice(rng, terminals))
        raise ValueError(f"no feasible {kind.name} expression under these constraints")

    if isinstance(target_type, ColType):
        return validate(grow(target_type, max_depth, max_nodes, set()), max_depth, max_nodes,
                        max_cols, target_type)
    roots = [kind for kind in ColType if kind in target_type]
    rng.shuffle(roots)
    for kind in roots:
        try:
            return validate(grow(kind, max_depth, max_nodes, set()), max_depth, max_nodes,
                            max_cols, target_type)
        except ValueError:
            continue
    raise ValueError("no feasible root under these constraints")


def window_neighbors(node):
    i = ALLOWED_WINDOWS.index(node.window)
    return [Node(ColType.WIN, window=ALLOWED_WINDOWS[j]) for j in (i - 1, i + 1)
            if 0 <= j < len(ALLOWED_WINDOWS)]


def mutate_tree(rng, node, allowed_cols, allowed_ops=None, max_depth=4, max_nodes=12,
                max_cols=4, target_type: ColType | frozenset[ColType] = ColType.DIR):
    validate(node, max_depth, max_nodes, max_cols, target_type)
    paths = list(walk(node))
    ops = sorted(OPERATORS if allowed_ops is None else allowed_ops)
    for _ in range(16):
        path, old = _choice(rng, paths)
        try:
            if old.window is not None:
                new = _choice(rng, window_neighbors(old))
            elif rng.random() < 0.5 and old.op:
                choices = [k for k in ops if k != old.op and
                           OPERATORS[k].arg_types == OPERATORS[old.op].arg_types and
                           OPERATORS[k].return_type == old.out_type]
                if not choices:
                    continue
                new = replace(old, op=_choice(rng, choices))
            else:
                depth = 1 if old.col and rng.random() < 0.5 else max_depth - len(path)
                new = random_tree(rng, old.out_type if path else target_type, allowed_cols, ops, depth,
                                  max_nodes - node.size + old.size, max_cols)
            if new != old:
                return validate(substitute(node, path, new), max_depth, max_nodes, max_cols, target_type)
        except ValueError:
            continue
    return node


def crossover_trees(rng, parent_a, parent_b, max_depth=4, max_nodes=12, max_cols=4,
                    target_type: ColType | frozenset[ColType] = ColType.DIR):
    validate(parent_a, max_depth, max_nodes, max_cols, target_type)
    validate(parent_b, max_depth, max_nodes, max_cols, target_type)
    pairs = [(p, b) for p, a in walk(parent_a) for _, b in walk(parent_b)
             if a != b and (a.out_type == b.out_type if p else accepts(target_type, b.out_type))]
    rng.shuffle(pairs)
    for path, child in pairs:
        try:
            return validate(substitute(parent_a, path, child), max_depth, max_nodes, max_cols, target_type)
        except ValueError:
            continue
    return parent_a


def compile_to_prototype_source(node: Node, *, name: str, mechanism: str, inspiration: str,
                                max_depth=4, max_nodes=12, max_cols=4, target_type=ColType.DIR) -> str:
    validate(node, max_depth, max_nodes, max_cols, target_type)
    helpers = {finite: None}
    lines = []
    bindings = {}

    def render(n):
        if n.op is None:
            if n.col is None:
                return str(n.window)
            return f"finite(pl.col({n.col!r}).cast(pl.Float64))"
        if n in bindings:
            return bindings[n]
        spec = OPERATORS[n.op]
        helpers.update(dict.fromkeys(spec.helpers))
        args = [render(c) for c in n.children]
        symbol = f"expr_{len(lines)}"
        lines.append(f"    {symbol} = finite({spec.to_polars_code(*args)})")
        bindings[n] = symbol
        return symbol

    root = render(node)
    helper_source = "".join(inspect.getsource(h) + "\n\n" for h in helpers)
    uses_numpy = any(isinstance(n, ast.Name) and n.id == "np" for n in ast.walk(ast.parse(helper_source)))
    imports = "import numpy as np\n" if uses_numpy else ""
    return (imports + "import polars as pl\n"
            "from hft_autofactor.explore.registry import explore_prototype\n\n\n"
            + helper_source
            + "def compute(part: pl.DataFrame) -> pl.Series:\n"
            + "".join(line + "\n" for line in lines)
            + f"    return part.select(({root}).alias('value')).to_series()\n\n\n"
            + f"PROTOTYPE = explore_prototype(\n    name={name!r},\n    mechanism={mechanism!r},\n"
            + f"    info_set={', '.join(sorted(node.columns))!r},\n"
            + f"    inspiration={inspiration!r},\n    compute=compute,\n)\n")

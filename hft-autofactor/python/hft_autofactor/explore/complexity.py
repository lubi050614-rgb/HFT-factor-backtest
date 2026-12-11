"""Static prototype audit and concentration statistics for Gate 0."""
import ast
from pathlib import Path

import numpy as np
import polars as pl


NON_DIRECTIONAL_COLUMNS = frozenset({
    "rv_60s", "rv_300s", "n_trades_60s", "quoted_spread_ticks",
    "large_trade_share_60s", "trade_gap_ms", "book_event_intensity_60s",
})


def _columns(expr):
    names = set()
    for node in ast.walk(expr):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "col" and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "pl"):
            literals = node.args
        elif (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
              and node.value.id == "part"):
            literals = [node.slice]
        else:
            continue
        names.update(n.value for n in literals if isinstance(n, ast.Constant)
                     and isinstance(n.value, str))
    return names


class _SignAudit(ast.NodeVisitor):
    def __init__(self):
        self.bindings = {}
        self.bad = set()

    def visit_FunctionDef(self, node):
        outer = self.bindings
        self.bindings = outer.copy()
        self.generic_visit(node)
        self.bindings = outer

    def visit_Assign(self, node):
        self.visit(node.value)
        for target in node.targets:
            if isinstance(target, ast.Name):
                self.bindings[target.id] = _columns(node.value)

    def visit_Call(self, node):
        if isinstance(node.func, ast.Attribute) and node.func.attr == "sign":
            expr = node.func.value
            cols = _columns(expr)
            for name in ast.walk(expr):
                if isinstance(name, ast.Name):
                    cols.update(self.bindings.get(name.id, ()))
            self.bad.update(cols & NON_DIRECTIONAL_COLUMNS)
        self.generic_visit(node)


def audit_spec_complexity(source: str | Path, *, max_cols: int = 4) -> dict:
    if isinstance(source, Path):
        source = source.read_text(encoding="utf-8-sig")
    elif "\n" not in source and source.endswith(".py"):
        source = Path(source).read_text(encoding="utf-8-sig")
    tree = ast.parse(source)
    cols = sorted(_columns(tree))
    audit = _SignAudit()
    audit.visit(tree)
    ok = len(cols) <= max_cols
    return dict(n_cols=len(cols), cols=cols, max_cols=max_cols, cols_ok=ok,
                bad_sign_cols=sorted(audit.bad), passed=ok and not audit.bad)


def series_quality_metrics(panel: pl.DataFrame, column: str, *, zero_eps: float = 1e-12) -> dict:
    values = panel[column].to_numpy()
    x = values[np.isfinite(values)]
    share = float("nan")
    if x.size:
        squares = (x - x.mean()) ** 2
        k = (x.size + 99) // 100
        total = squares.sum()
        if total > 0:
            share = float(np.partition(squares, -k)[-k:].sum() / total)
    return dict(finite_frac=x.size / values.size if values.size else 0.,
                active_frac=float((np.abs(x) > zero_eps).mean()) if x.size else 0.,
                top1_var_share=share)

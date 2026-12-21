import random
import numpy as np
import pytest

from alphaprobe_daily.ast_node import (parse_expression, canonical_key, validate, to_expr_str,
    random_tree, mutate_tree, crossover_trees, window_neighbors, compile_to_prototype_source)
from alphaprobe_daily.panel import DailyPanel


@pytest.mark.parametrize("expr", [
    "adj_close", "ts_zscore(adj_open, 1)", "ts_corr(ret_1d, ret_5d, 1)",
    "ts_corr(ret_1d, ret_5d, 3)", "ts_corr(ret_1d, ret_1d, 5)",
    "cs_rank(cs_rank(ret_1d))", "cs_rank(adj_open)", "ts_mean(ret_1d, 7)",
    "ts_ema_diff(ret_1d, 5, 3)", "px_log_ratio(adj_low, adj_low)",
    "add_cs(ret_5d, ret_5d)", "neg(neg(ret_1d))", "ts_std(ret_1d, 3)",
    "fwd_open_ret_5d", "open('unsafe')", "barra_size", "cs_barra_neutral(cs_barra_neutral(ret_1d))",
])
def test_invalid(expr):
    with pytest.raises(ValueError):
        validate(parse_expression(expr))


def test_roundtrip_and_variation():
    a = parse_expression("add_cs(ret_5d, ret_1d)")
    b = parse_expression("add_cs(ret_1d, ret_5d)")
    assert canonical_key(a) == canonical_key(b)
    assert parse_expression(to_expr_str(a)) == a
    assert canonical_key(parse_expression("ts_corr(ret_1d, ret_5d, 5)")) == canonical_key(
        parse_expression("ts_corr(ret_5d, ret_1d, 5)"))
    assert [to_expr_str(n) for n in window_neighbors(parse_expression("ts_zscore(adj_close, 3)"))] == [
        "ts_zscore(adj_close, 5)"]
    rng = random.Random(123)
    for _ in range(30):
        x = random_tree(rng)
        y = mutate_tree(x, rng)
        assert validate(x) and validate(y) and validate(crossover_trees(x, y, rng))


def test_compiled_suspended_panel():
    mask = np.ones((15, 8), bool)
    mask[5, 3] = False
    x = np.arange(120.).reshape(mask.shape) + 1
    x[~mask] = np.nan
    panel = DailyPanel(tuple(f"2023-01-{i:02d}" for i in range(1,16)), tuple("ABCDEFGH"),
                       np.arange(8), {"adj_close": x}, mask, mask, np.ones(15, bool))
    node = parse_expression("cs_rank(ts_zscore(adj_close, 5))")
    source = compile_to_prototype_source(node, name="factor", mechanism="test", inspiration="a'b")
    spec = {}
    exec(compile(source, "prototype.py", "exec"), spec)
    expected = panel.evaluate(node)
    panel.memo.clear()
    np.testing.assert_allclose(spec["compute"](panel), expected, atol=1e-9, rtol=0)
    assert np.isfinite(expected[6, 3]) and np.isnan(expected[5, 3])

# 开发与验收规范

## 1. 工程与防泄漏原则

1. **零前视铁律**：任何策略输入与 ARR 校准均须基于因果逐笔订单簿（`build_l3_market_events(..., price_special_orders=True)`），禁止直接用时间戳领先的原始 `quote.parquet` 快照驱动稳健档策略。
2. **严格时间切分**：任何参数选择、标的池筛查或阈值标定，均须严格限制在训练/校准期（`max(train_dates) < min(test_dates)`），严禁将留出期信息混入前段统计。
3. **账本精度**：Python 账本层必须保持 `Decimal` 精确十进制结算；Numba 编译引擎必须保持整数定点数与有理数费率，且须通过与 Python `Session` 的 C9 逐笔成交等价性测试。
4. **纯净仓库**：严禁将原始行情 Parquet、`.cache/`、`data/` 或大体积研究产出 JSON 提交至 `main` 分支。

## 2. 提交前必跑验收命令

每次修改引擎、撮合、账本、策略或筛查模块后，提交前必须执行并通过以下检查：

```bash
# 1. 全套单元测试（当前 125 项）
python -m unittest discover -s tests -q

# 2. 若涉及行情回放且本地具备样本数据，运行 replay_etf.py 核对 BBO、成交笔数与成交量
python replay_etf.py data/etf_split/159131.SZ --date 20260901 --symbol 159131.SZ

# 3. 若修改 fast_engine.py 或 fast_arr.py，运行专用核、通用核与 ARR 核一致性测试
python -m unittest tests/test_fast_engine.py tests/test_fast_strategy.py tests/test_fast_arr.py -v
```

## 3. 代码与测试组织

- 核心库代码置于 `src/hft_platform/`，避免在模块顶层执行磁盘 I/O 或重型计算；
- 命令行实验与基准脚本置于 `tools/`，统一提供 `argparse` 参数与可复现随机种子；
- 新增功能必须附带基于合成数据、无需大体积外部 Parquet 即可独立运行的 `unittest` 用例，放入 `tests/`。

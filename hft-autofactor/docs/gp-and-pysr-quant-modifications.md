# 强类型 GP（替代 gplearn）与 PySR 的深度量化改造说明

> **事实声明**：本仓库**并未直接魔改第三方 `gplearn` 库**。针对原生 `gplearn` 在高频 L2/L3 量化场景下的 5 项结构性缺陷，我们从零构建了强类型遗传感知引擎 **`Typed GP`**（位于 `python/hft_autofactor/explore/gp/`）作为基线；同时，针对开源 **`PySR`（`SymbolicRegression.jl`）** 进行了从表层原子包装（`atoms` 模式）到 **Julia 原生时序内核（`native_ts` v1→v3）+ 范式 A 护栏宏算子 DSL + 日频截面模式（`daily_cs`）** 的深度量化改造。
>
> **统计严谨性说明**：下文中引用的 74 日 `dev_test ICIR` 对比数据均来自本地开发集消融实验（`54` 日开发集，20 日 Holdout 全程锁定），用于评估**搜索引擎本身在相同约束下的表达发现能力**；因同一开发集经历多轮消融，`dev_test` 指标不可等同于实盘净收益，实盘可行性评估请见 [factor-to-live-trading-bottlenecks.md](factor-to-live-trading-bottlenecks.md)。

---

## 1. 为什么放弃原生 `gplearn` 并自研强类型 `Typed GP`

开源 `gplearn` 面向静态表格监督学习（MSE / MAE 回归），直接用于 3 秒高频 ETF 面板会系统性失效。下表逐项对照原生 `gplearn` 的缺陷与本仓库 `Typed GP` 的工程改造：

| 维度 | 原生 `gplearn` 的量化缺陷 | 本仓库 `Typed GP` 的量化改造 | 代码位置 |
|---|---|---|---|
| **1. 量纲与类型系统** | 无类型约束，任意列可相加相除（如 `mid_px + oir`、`rv_60s / ts_ms`），大量预算浪费在物理无意义的垃圾树上 | 建立 4 类强类型系统 `ColType`：`PX`（价格）、`DIR`（有向信号）、`MAG`（非负幅度）、`WIN`（离散因果窗口 `5..400`），所有算子声明严格参数类型与返回类型，语法树在生成/交叉/变异期 100% 类型合法 | `gp/types.py`<br>`gp/operators.py`<br>`gp/ast_node.py` |
| **2. 因果时序算子** | 仅支持逐行标量算子（`add/sub/mul/div`），无会话边界概念，直接做滚动会跨日/跨标的穿越 | 内置纯因果分会话滚动算子（`ts_mean`、`ts_delta`、`ts_zscore`、`ts_decay_lin`、`ts_rank`、`ts_corr`、`ts_pos_frac`、`gate_high`、`gate_low`、`agree_gate`、`add_z`、`sub_z` 等），严格按 `(date, instrument)` 会话隔离 | `gp/operators.py`<br>`gp/fitness.py` |
| **3. 适应度与目标函数** | 单一标量点对点误差（MSE / Pearson），极易过拟合单日极端尖峰、高换手微跳噪声或复刻已有因子库 | 提供两套多目标评分内核：<br>① **`legacy` 模式**：会话均值 RankIC/ICIR 减去库相关惩罚、换手自相关惩罚、单日集中度惩罚与复杂度惩罚；<br>② **`map` 模式（MAP 对偶求解）**：构建 5 维奖励向量 `[r_pred, r_stab, r_turn, r_div, r_comp]`，基于 `value_palette` 通过 `solve_map_lambda` 动态求解拉格朗日对偶权重 $\lambda^*$，自动加权拉升当前种群短板维度 | `gp/fitness.py`<br>`gp/engine.py` |
| **4. 等价树去重与子空间正交** | 交换律等价树（`add(a,b)` 与 `add(b,a)`）反复评估；仅能靠人工剔除高相关冗余因子 | ① `canonical_key` 对称算子规范化哈希缓存，避免等价树重复计算；<br>② SVD 线性子空间投影 `library_r2`（不仅检查两两相关 `max_lib_corr`，更防止新因子落入已有因子库的线性张成空间）；<br>③ 候选池 `cluster_dedup` 聚类去重 | `gp/ast_node.py`<br>`gp/fitness.py` |
| **5. 稳健性与诚实记账** | 无参数高原检验，无多重检验记账 | ① `plateau_check` 窗口微扰高原检验（防止窄窗口尖峰树）；<br>② `estimate_effective_trials` 估算特征值有效试验数；<br>③ 搜索后自动将 `distinct_evaluated` 写入跨进程加锁 `TrialLedger`，并将 `inner_val` 评估写入 `DevTestAuditLog` | `gp/fitness.py`<br>`gp/engine.py` |

### `Typed GP`：`legacy` vs `MAP` 实测对照（74 日 13-ETF `iopv_74d` 开发集，3 种子均值）

数据来源：`.local_out_iopv_74d/reports/benchmarks/m2_ab/m2_ab_results.json`

| Brief 题材 | 模式 | 平均唯一评估树 | 平均冠军数 | `dev_test` 平均 \|ICIR\| | `dev_test` 最优 \|ICIR\| | `lag1` 留存率 | 均库 $R^2$ | 平均节点数 | 耗时 (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `book_flow` | `legacy` | 95.3 | 5.0 | **2.496** | **3.293** | 0.436 | 0.244 | 6.2 | 363.2 |
| `book_flow` | `map` | 98.0 | 5.0 | 2.145 | 2.925 | **0.525** | 0.312 | **5.4** | **305.2** |
| `iopv_cross` | `legacy` | 48.3 | 5.0 | 0.926 | 1.233 | **0.654** | 0.074 | **4.1** | **193.3** |
| `iopv_cross` | `map` | 58.3 | 5.0 | **1.028** | **1.256** | 0.563 | **0.054** | 5.4 | 221.3 |

**客观评价**：`MAP` 对偶内核在 `book_flow` 上把 `lag1` 留存从 `0.436` 拉升到 `0.525` 且树更精简（`5.4` 节点），在 `iopv_cross` 上略微提升了 `dev_test |ICIR|` 并压低库 $R^2$；但在 25 标的大面板 `book_flow_top25` 上（`top25_showdown.json`），`MAP` 过度偏向高 `lag1`（`0.841`）而牺牲了预测力（`avg_dev_test_icir` 降至 `0.596` vs `legacy` `1.883`），说明五维 `value_palette` 地板阈值需随题材谨慎设定，并非无脑碾压 `legacy`。

---

## 2. 为什么原生 `PySR` 难以直接挖高频因子，及我们的三代深度改造

开源 `PySR`（底层 `SymbolicRegression.jl`）拥有多岛屿异步进化、模拟退火与 Nelder-Mead 常数优化器，理论搜索效率远高于纯 Python GP，但**直接拿原生 PySR 跑高频数据存在四大毒点**：
1. **损失函数错配**：原生 PySR 最小化逐行 MSE，面对 3s 收益信噪比 $< 0.01$ 的厚尾数据，最优解退化为常数 `0`。
2. **静态逐行、无时序原语**：原生 `eval_tree_array` 逐点运算，无法在 Julia 搜索循环内直接构造会话内滚动算子（如 `ts_z20`、`ts_ema100`、`ts_d5`）。
3. **跨会话/微跳/共线性失控**：缺少 `+1 tick` 延迟留存惩罚、输入端厚尾扰动稳定性校验与 SVD 库正交投影，极易挖出依赖 `pdiv` 极小分母或与已有因子高度共线的脆性树。
4. **日频/高频面板结构差异**：高频为单日会话内时序排序，日频为跨截面多标的排序，原生 PySR 均无原生支持。

为此，我们对 `PySR` 实施了三个阶段的工程改造：

### 第一代（`search_mode="atoms"`，`gp/pysr_loss.py`）
- **自定义 Julia 损失函数**：编写 `CORR_LOSS_JULIA`（`1 - |r|`）与 `BLOCK_ICIR_LOSS_JULIA`（5 块分段 ICIR + 符号翻转惩罚）。
- **目标构造升级（`target_mode`）**：支持 `raw`、`session_rank`（会话内秩标准化，逼近 Spearman RankIC）与 `session_rank_resid`（先对已有因子库做正交残差化）。
- **前置时序原子展开**：由 Python 预先将原始列展开为固定窗口时序原子（`expand_temporal_atoms`，窗口 `20 / 100`），再交由 PySR 做静态非线性组合。
- **局限**：PySR 只能在固定死板的预计算原子上做组合，无法动态搜索嵌套时序窗口，且单次 `atoms` 模式默认 `550 cycles/iter` 导致搜索试验空间极大。

### 第二代（`search_mode="native_ts"` v1→v3，`gp/pysr_ts.py` & `gp/pysr_compiler.py`）
这是本次改造的核心工程突破——**直接将高频时序语义写入 Julia 损失函数上下文 `HftTsCtx`**：
1. **Julia 原生因果时序算子**：在 `HFT_TS_JULIA_SETUP` 中以 $O(N)$ 滑动窗口实现 9 个原生一元时序算子（`ts_d5`, `ts_d20`, `ts_z5`, `ts_z10`, `ts_z20`, `ts_z40`, `ts_ema20`, `ts_ema100`, `ts_dec20`）与 4 个标量算子（`+`, `-`, `*`, `pdiv`, `tanh`, `abs`, `slog1p`），严格遵守 `group_starts / group_ends` 会话边界，零跨日穿越。
2. **搜索期四大硬约束直接内置于 Julia 目标函数**：
   - **类型语义检查**（`feat_types` + `check_ts_expr_types`）：拒绝非法价格/方向混算与过深时序嵌套。
   - **会话级 ICIR + 符号翻转惩罚**：在连续抽样会话（`select_contiguous_sessions`）上逐会话算相关系数并最大化稳定性。
   - **`+1 tick` 延迟留存约束（`lag1_retention`）**：在 Julia 内核中直接抽样检查滞后 1 步相关性，惩罚仅靠盘口微跳成立的虚假信号。
   - **SVD 子空间正交投影（`lib_q`）**：预先对已有因子库做薄 SVD 得到标准正交基 $Q$，在搜索目标中直接惩罚新候选在 $\text{span}(Q)$ 上的投影能量 $R^2_{\text{lib}} = \|Q^\top \hat{v}\|_2^2$。
3. **验证期双保险稳健性过滤**：
   - **输入端高斯 + Student-$t_3$ 厚尾扰动（`_native_input_pfs`）**：给输入特征叠加 5% 标准差的高斯与 $t_3$ 厚尾噪声，剔除 `pdiv` 极小分母或窄阈值尖峰树。
   - **常数高原检验（`constant_plateau_check`）**：对 PySR 优化出的浮点常数做微扰，要求验证集 IC 符号与幅度稳定。
4. **三端数值对齐与独立编译**：`pysr_compiler.py` 将胜出符号树编译为纯 Polars 独立 `.py` 因子规格，并有单测断言 Julia / NumPy / Polars 三端误差 $< 10^{-10}$ 及截断前缀因果 100% 一致。

### 第三代（范式 A 护栏宏算子 + `panel_mode="daily_cs"`，`gp/pysr_macros.py` & `gp/daily_cs.py`）
- **范式 A（`--pysr-macros`）**：允许将通过 5 层沙箱校验的复合宏算子动态注入 `HftTsCtx`，扩充时序表达力同时按真实微原语复杂度计费（防止作弊压缩复杂度）。
- **解耦日频截面模式（`--panel-mode daily_cs`）**：在 `gp/daily_cs.py` 中将面板按 `("instrument", "date")` 排序以复用 Julia 纵向时序算子，同时通过 `cs_rows / cs_starts / cs_ends` 索引在 Julia 内核中按交易日计算**横截面 Spearman IC**，强制 `embargo_days >= horizon_days` 并支持预热期 `warmup_days` 无泄漏隔离。

---

## 3. 改造前后全量实测对比（74 日 13-ETF 与 25-ETF 真实面板）

### 3.1 13-ETF `iopv_74d` 开发集（`native_ts_vs_gp_54d.json` vs `m2_ab_results.json`）

| 题材 | 引擎 | `dev_test` 平均 \|ICIR\| | `dev_test` 最优 \|ICIR\| | `lag1` 留存 | 均库 $R^2$ | 平均耗时 (s) |
|---|---|---:|---:|---:|---:|---:|
| `book_flow` | `Typed GP (legacy)` | 2.496 | 3.293 | 0.436 | **0.244** | 363.2 |
| `book_flow` | `Typed GP (MAP)` | 2.145 | 2.925 | **0.525** | 0.312 | 305.2 |
| `book_flow` | **`PySR native_ts`** | **3.046** | **3.653** | 0.445 | 0.294 | **242.0** |
| `iopv_cross` | `Typed GP (legacy)` | 0.926 | 1.233 | **0.654** | 0.074 | 193.3 |
| `iopv_cross` | `Typed GP (MAP)` | 1.028 | 1.256 | 0.563 | **0.054** | 221.3 |
| `iopv_cross` | **`PySR native_ts`** | **1.043** | **1.340** | 0.612 | 0.090 | **162.3** |

### 3.2 25-ETF `top25` 开发集（`top25_showdown.json` & `top25_native_ts_v3.json`）

| 题材 | 引擎 | `dev_test` 平均 \|ICIR\| | `dev_test` 最优 \|ICIR\| | `lag1` 留存 | 均库 $R^2$ | 平均耗时 (s) |
|---|---|---:|---:|---:|---:|---:|
| `book_flow_top25` | `Typed GP (legacy)` | 1.883 | 2.135 | 0.563 | **0.154** | 787.5 |
| `book_flow_top25` | `Typed GP (MAP)` | 0.596 | 0.943 | **0.841** | 0.450 | 577.9 |
| `book_flow_top25` | `PySR native_ts (v1)` | 2.041 | 2.697 | 0.560 | 0.163 | **223.8** |
| `book_flow_top25` | **`PySR native_ts (v3)`** | **2.419** | **2.991** | 0.520 | 0.202 | 295.2 |
| `sweep_cross_top25` | `Typed GP (legacy)` | 0.809 | 1.182 | **0.767** | 0.096 | **241.6** |
| `sweep_cross_top25` | `Typed GP (MAP)` | 0.857 | 1.251 | 0.684 | 0.146 | 367.2 |
| `sweep_cross_top25` | `PySR native_ts (v1)` | 0.461 | 1.052 | 0.727 | 0.093 | 303.3 |
| `sweep_cross_top25` | **`PySR native_ts (v3)`** | **1.034** | **1.379** | 0.655 | **0.072** | 562.4 |

### 3.3 关键工程复盘
1. **搜索能力对比**：`PySR native_ts v3` 通过将时序算子、SVD 库正交与 `lag1` 约束下沉到 Julia 内核，在两个数据集、全部 4 个题材上的 `dev_test |ICIR|` 均反超 `Typed GP (legacy)` 与 `MAP`，且在 `book_flow_top25` 上比 `Typed GP` 快 **2.7×**（`295s` vs `787s`）。
2. **多重检验账本代价**：更强的符号搜索引擎意味着更大的隐性假设空间。单次 `PySR native_ts` 跨岛预算达 `populations * (population_size + niterations * 40)`（数千棵树），`atoms` 模式更高达 `33,120` 棵树。现已强制将两者评估预算全部记入 `TrialLedger`，避免搜索引擎变强反而加剧过拟合。
3. **搜索强 ≠ 实盘赚钱**：上述改造成功解决了“如何高效、无穿越、低冗余地挖出统计意义上的高 IC 表达式”，但并未自动解决“高 IC 如何转化为扣费和逆向选择后的正实盘收益”。这一核心矛盾详见下一份文档。

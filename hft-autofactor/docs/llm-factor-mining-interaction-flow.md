# LLM 在因子挖掘链路中的交互流程与工程机制

> **范围与事实基准**：本文档严格对应 `hft-autofactor` 当前代码实现，涉及核心模块包括 `python/hft_autofactor/explore/gp/orchestrator.py`、`memory.py`、`llm_backend.py`、`engine.py`、`pysr_search.py`、`pysr_macros.py`、`eval/gating.py` 与 `explore/dev_audit.py`。所有流程、字段与约束均来自实盘代码与本地 74 日开发集实验，不含概念性虚构模块。

---

## 1. 设计原则：LLM 负责“语义编排与假设提出”，确定性内核负责“数值搜索与防穿越裁决”

在 `hft-autofactor` 中，LLM **从不直接接触原始行情或 Holdout 数据，也不直接决定因子最终入库**。整个链路采用三层硬隔离：

1. **数据防穿越隔离**：`run_campaign`（`orchestrator.py`）先通过 `split_gp_dates(..., holdout_days, embargo_days)` 切出 `inner_train` 与 `inner_val`；所有传递给 LLM 的谱健康度诊断、切片盲区诊断与候选评估指标均只来自开发集（且盲区诊断 `compute_slice_ic_blindspots` 仅在 `inner_train` 上计算，不触碰 `dev_test` 或 `holdout`）。
2. **结构化 JSON 协议与防幻觉校验**：所有 LLM 调用均走 `LLMBackend.complete_json(system_prompt, user_prompt, tag=...)`，支持三种传输后端：
   - `CodexCLIBackend`（本地 `codex exec --sandbox read-only`，复用 ChatGPT 订阅态）
   - `OpenAICompatBackend`（标准 `/chat/completions` + `json_object` 响应格式）
   - `FileRelayBackend`（无网络/人工审阅模式，写 `{tag}_prompt.md` 并等待 `{tag}_response.json`，缺失时抛出 `PendingLLMResponseError`）
3. **搜索与审计强制记账**：每一轮 LLM 交互（`plan`、`relay`、`distill`）均计算 `SHA-256(system + "\n" + prompt)`，连同后端类名、`model`、`temperature` 与提案数写入跨进程加锁的 `reports/trial_ledger.jsonl`（`stage="explore_campaign_llm"`），确保 LLM 假设空间被纳入多重检验诚实计数 $N$。

---

## 2. 端到端宏观架构图

```mermaid
flowchart TD
    Data["开发集面板 (inner_train / inner_val, Holdout 严格隔离)"] --> Diag["池诊断引擎 (memory.py)"]
    Mem["持久化研究记忆 (gp_research_memory.json)"] --> Diag

    Diag -->|"谱熵 / 条件数 / 领域与窗口覆盖 / 切片 IC 盲区"| PlanLLM["LLM Stage 1: Plan (round_plan)"]
    PlanLLM -->|"JSON: backend, theme, allowed_columns, allowed_ops, seed_expressions"| Router["后端路由与预算校验 (_route / SearchBrief)"]

    Router -->|"backend = typed_gp"| GP["Typed GP 进化搜索 (engine.py)"]
    Router -->|"backend = pysr"| PySR["PySR 符号回归搜索 (pysr_search.py)"]
    MacroLLM["可选范式 A: LLM 宏算子合成"] -->|"AST 白名单 + 因果前缀沙箱 (pysr_macros.py)"| PySR

    GP <-->|"每轮 epoch 边界: top5 + MAP lambda* 瓶颈维度"| RelayLLM["LLM Stage 2: Relay 种子注入"]
    GP -->|"记入 distinct_evaluated"| Ledger["TrialLedger (trial_ledger.jsonl, 跨进程文件锁)"]
    PySR -->|"记入跨岛树评估预算"| Ledger
    GP -->|"inner_val 评估登记"| DevAudit["DevTestAuditLog (dev_test_audit.jsonl)"]
    PySR -->|"inner_val 评估登记"| DevAudit

    GP -->|"Top-K 去重冠军"| DistillLLM["LLM Stage 3: Distill 语义蒸馏与否决"]
    PySR -->|"Top-K 去重冠军 + 原子映射"| DistillLLM

    DistillLLM -->|"admit / veto + expr_matches_mechanism + Occam 简化"| Emit["代码编译与复杂度审计 (_emit / audit_spec_complexity)"]
    DistillLLM -->|"Prompt SHA-256 + LLM 元数据"| Ledger

    Emit -->|"auto_screen = True"| Causality["前缀截断因果校验 (run_prototype)"]
    Causality --> Screen["预筛门控 (screen_prototype / v4_calibrated)"]
    Screen -->|"动态并入 extra_library_arrays"| DynLib["跨轮次动态因子库闭环"]
    DynLib --> Mem
    Screen --> Mem
```

---

## 3. 单轮 Campaign 详细时序交互图（`run_campaign`）

下图对应 `python/hft_autofactor/explore/gp/orchestrator.py`（L238–L329）单轮迭代的真实调用顺序与数据结构：

```mermaid
sequenceDiagram
    autonumber
    participant Orch as Orchestrator (run_campaign)
    participant Mem as ResearchMemory (memory.py)
    participant LLM as LLMBackend (Codex / OpenAI / FileRelay)
    participant Engine as Search Engine (Typed GP / PySR)
    participant Audit as TrialLedger & DevTestAuditLog
    participant Gate as Runner & Screen (screen.py)

    Orch->>Mem: 计算已有因子池谱健康度 (spectral_entropy, cond_number) 与 inner_train 切片盲区 (时段/交易所/波动率)
    Mem-->>Orch: 返回压缩记忆摘要 (underexplored_columns, recent_admitted, recent_rejected, lessons)

    Note over Orch,LLM: Stage 1 — 规划本轮搜索简报 (Plan)
    Orch->>LLM: build_plan_prompt(...) [tag={round_id}_plan]
    LLM-->>Orch: JSON {backend, theme, allowed_columns, allowed_ops, seed_expressions, rationale}
    Orch->>Orch: 计算 plan prompt SHA-256; _route() 校验后端可用性与列预算

    Note over Orch,Engine: Stage 2 — 数值搜索与中继注入 (Search + Relay)
    Orch->>Engine: run_gp_search / run_pysr_search (携带 extra_library_arrays 动态库)
    opt Typed GP 且 relay_epochs > 1
        Engine->>Orch: 到达 epoch 边界，回调 relay(epoch_summary: top5 + MAP lambda* + bottleneck_dim)
        Orch->>LLM: build_relay_prompt(...) [tag={round_id}_relay_{epoch}]
        LLM-->>Orch: JSON {seed_expressions, rationale}
        Orch-->>Engine: 校验合法语法树后替换最差父代 (上限 population_size // 5)
    end
    Engine->>Audit: 先记账 TrialLedger (distinct_evaluated / PySR 跨岛预算)
    Engine->>Engine: 在 inner_val 上校验 retention / plateau / lag1 / input_pfs + cluster_dedup
    Engine->>Audit: 登记 DevTestAuditLog (val_dates, n_candidates_evaluated)
    Engine-->>Orch: 返回 GPResult(champions, report)

    Note over Orch,LLM: Stage 3 — 语义审计与奥卡姆蒸馏 (Distill)
    Orch->>LLM: build_distill_prompt(brief, backend, champion_rows) [tag={round_id}_distill]
    LLM-->>Orch: JSON {decisions:[admit/veto, mechanism, expr_matches_mechanism, simplified_expression], lessons}
    Orch->>Audit: 写入 TrialLedger (stage="explore_campaign_llm", LLM 模型/温度/3阶段 Prompt SHA-256)

    Note over Orch,Gate: Stage 4 — 编译、因果校验、预筛与动态库闭环
    Orch->>Orch: _distill(): 拒绝 veto / expr_matches_mechanism=false / AST 复杂度超限
    Orch->>Gate: _emit() 编译为独立 .py 规格 -> run_prototype (前缀截断测试) -> screen_prototype
    Gate-->>Orch: 返回 causality_ok, screen_status, screen_passed, oos_ic
    Orch->>Orch: 将新通过因子计算为 inner_train 数组并注入 extra_library_arrays
    Orch->>Mem: record_round() + 原子落盘 gp_research_memory.json
```

---

## 4. 范式 A：LLM 合成护栏宏算子交互流程（`--pysr-macros`）

除常规 `Campaign` 编排外，项目在 `python/hft_autofactor/explore/gp/pysr_macros.py` 中实现了**“范式 A：LLM 合成可组合宏算子（Macro-Operator DSL）”**，让 LLM 在**搜索开始前**针对 `inner_train` 切片盲区提案新算子，再由确定性沙箱拦截所有不安全或含前视风险的提案：

```mermaid
flowchart LR
    Blind["inner_train 盲区诊断 (不看 dev_test / holdout)"] --> SynthLLM["LLM 宏算子提案 (JSON DSL)"]
    SynthLLM --> Firewall["5 层确定性防火墙 (verify_macro_sandbox)"]

    subgraph Sandbox["沙箱校验 (pysr_macros.py)"]
        F1["1. AST 白名单校验 (仅允许 17 个纯因果微原语)"]
        F2["2. 语法与参数量校验 (arity in 1..2, max_ops <= 8)"]
        F3["3. 类型签名与跨度校验 (in_types / out_type / ts_span)"]
        F4["4. 截断前缀因果测试 (t <= t_cut 前缀必须 bit 级一致)"]
        F5["5. Julia / NumPy / Polars 三端数值一致性校验 (< 1e-10)"]
        F1 --> F2 --> F3 --> F4 --> F5
    end

    Firewall --> Sandbox
    Sandbox -->|"不通过 (如含未来偏移 / 非法原语 / 数值发散)"| Reject["硬拒绝并记入 rejected_llm_macros"]
    Sandbox -->|"全部通过"| Compile["动态注入 Julia HftTsCtx + Python 编译映射"]
    Compile --> PySRCore["PySR native_ts 进化搜索 (按实际复杂度计费)"]
```

**真实实验证据（`.local_out_202609_top25/reports/benchmarks/m4_paradigm_a/`）**：
- 对抗防火墙测试（`adversarial_firewall_check`）：4 个刻意构造的恶意/非法宏算子（含越界原语、非法嵌套等）被沙箱 **4/4 拦截**。
- 在 `sweep_cross_top25` 实验中，LLM 针对 `inner_train` 盲区合成了 4 个通过全套沙箱校验的宏算子：`vol_surprise`、`sweep_confirm`、`flow_pulse`、`sell_tilt`；但在 `paradigm_a_experiment.json` 的前序实验中，LLM 提交的 4 个提案有 **2 个被沙箱硬拒绝**（`rejected_llm_macros = 2`），证明了护栏的实际拦截作用。

---

## 5. 各交互节点的输入/输出契约与已知局限

| 交互节点 | 触发位置 | LLM 输入摘要 | LLM 输出契约 | 确定性防呆 / 审计机制 |
|---|---|---|---|---|
| **Plan** | `orchestrator.py:279` | 谱熵/条件数、领域与窗口覆盖、未充分探索列、近期通过/否决模式、经验教训 | `backend`, `theme`, `allowed_columns`, `allowed_ops`, `seed_expressions` | 未知列过滤、最少 2 列强制、后端不可用自动回退 `typed_gp` |
| **Relay** | `orchestrator.py:299` | 当前 epoch、Top-5 表达式与指标、`MAP` 模式下 `lambda_star` 及瓶颈维度 `bottleneck_dim` | `seed_expressions`, `rationale` | AST 类型与深度/节点校验，注入比例硬上限 `20%` |
| **Distill** | `orchestrator.py:316` | Brief、后端类型、冠军列表（含 `train/validation` 指标与 PySR 原子展开） | `decision (admit/veto)`, `mechanism`, `expr_matches_mechanism`, `simplified_expression`, `lessons` | `expr_matches_mechanism=false` 自动否决；简化表达式若违背类型/预算则自动回退原冠军；AST 复杂度二次审计 |
| **Macro Synthesis** | `pysr_macros.py` | 仅 `inner_train` 盲区与允许微原语清单 | `MacroSpec` JSON 列表 | 5 层沙箱（白名单 + 截断前缀因果 + 三端对齐），零执行任意 Python 代码 |

### 诚实说明：当前 LLM 链路的边界与局限
1. **LLM 无法凭空创造不存在的可交易 Alpha**：实测显示，在 M4 动态库闭环实验（`.local_out_iopv_74d/reports/benchmarks/m4_ab/m4_ab_results.json`）中，动态入库成功将跨轮因子最大相关控制在 `0.0415`、池谱熵保持 `0.9986`（条件数 `1.15`），但最终筛选与 L3 仿真仍受限于底层微观结构净边际（详见 [factor-to-live-trading-bottlenecks.md](factor-to-live-trading-bottlenecks.md)）。
2. **审阅合规与多重检验成本**：LLM 提案虽已接入 `TrialLedger` 记账与 Prompt SHA-256 存证，但大语言模型自身的预训练先验仍构成隐性搜索空间，因此最终任何候选都必须经过 `v4_calibrated` 门控与**单次预注册 Holdout** 验证，绝不可仅凭 LLM 的语义背书入库。

# 项目开发、实验执行与验收规范（ETFbacktest）

## 1. 开发与验收基准
1. 主会话负责实现、算法分析和最终验证。先检查相关目录、现有实现和测试入口，明确目标、输入输出、边界条件、修改范围和验收用例。
2. 执行覆盖改动的测试或编译检查。涉及行情回放且有样本数据时，运行 `replay_etf.py` 的命令行入口，核对最优买卖价、成交笔数和成交量。
3. 测试失败时，根据失败命令、日志及预期与实际结果修复并复测。最终报告实际运行的命令、结果及未验证项。

## 2. 强制实验执行工作流（NAS + 8.133 限额计算 + 本地开发）
**所有智能体 CLI（Codex / Gemini / Claude）在执行重型 ETL、多日/多标的回测、因子挖掘或批量压测时，必须严格遵守以下三端工作流：**

1. **职责边界（严禁越界）**：
   - **本地 Windows**：仅用于写代码、跑秒级单元测试、审阅拉回的轻量报告（`summary.json` / `report.md`）。**禁止**将 NAS 原始 5GB/日全市场 Parquet 全量拉回本地。
   - **8.133 服务器（SSH 别名 `etf-srv`，`192.0.2.10`）**：重计算节点，代码/虚拟环境/缓存均放本地 SSD（`/home/etfuser/projects/ETFbacktest`）。**禁止**在 NAS 上创建 `.venv` 或写入 `NUMBA_CACHE_DIR`。
   - **NAS（`/mnt/nas`）**：只读原始数据湖（`/mnt/nas/tickparquet2`、`/mnt/nas/data/riceQuant`）与派生小表/实验归档盘（`/mnt/nas/etfuser/etf_workspace/{derived,outputs,logs}`）。

2. **硬性内存与 tmpfs 防护红线**：
   - `8.133` 的 `/tmp` 是 **30G tmpfs 内存盘**且 Swap=0。**严禁**裸跑重任务或向 `/tmp`、`/dev/shm` 写入临时大文件！
   - **从本地派发到 `8.133` 必须通过**：
     ```powershell
     .\tools\remote_run.ps1 -Action sync
     .\tools\remote_run.ps1 -Action run [-Detached] -JobName <name> -MemoryHigh 3G -MemoryMax 4G -CpuQuota 400% -Cmd "<command>"
     .\tools\remote_run.ps1 -Action pull-report -RemotePath "/mnt/nas/etfuser/etf_workspace/outputs/<run_id>"
     ```
   - **直接在 `8.133` 本机跑实验必须通过**：
     ```bash
     bash /home/etfuser/projects/ETFbacktest/tools/capped_run.sh <command>
     ```
   - 两条入口均自动套用 `systemd-run --user --scope -p MemoryHigh=3G -p MemoryMax=4G -p CPUQuota=400% nice -n 19 ionice -c 3`，并强制将 `TMPDIR` / `NUMBA_CACHE_DIR` 定向到本地 SSD，将 `OMP/OPENBLAS/MKL_NUM_THREADS=1`。

3. **防泄漏时间锁**：
   - `2026-07`–`2026-08`：Train / Search；`2026-09`：Validation / Benchmark；`2026-10`：Locked Holdout OOS（严禁在搜索与调参阶段读取）。

4. **配置参考**：完整节点路径与默认限额见 `configs/workflow_8133.yaml` 与 `docs/REMOTE_WORKFLOW.md`。

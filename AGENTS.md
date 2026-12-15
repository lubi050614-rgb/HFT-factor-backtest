# D:\Project\ETF 全局多智能体实验工作流规范

本工作区包含 `ETFbacktest`、`hft-autofactor`、`microbench` 三个协同仓库。**所有智能体 CLI（Codex / Gemini / Claude）在本工作区跑重型数据实验、ETL、因子挖掘或批量回测时，必须统一遵循以下三端限额模式：**

1. **存储与计算分层**：
   - **NAS（`8.133:/mnt/nas`）**：只读原始数据湖（`/mnt/nas/tickparquet2`、`/mnt/nas/data/riceQuant`）+ 共享派生小表与实验报告归档（`/mnt/nas/etfuser/etf_workspace/{derived,outputs,logs}`）。严禁在 NAS 放 `.venv` 或编译缓存。
   - **8.133 服务器（SSH 别名 `etf-srv`，`192.0.2.10`）**：重计算节点，代码与 `.venv` 放本地 SSD（`/home/etfuser/projects/...`）。注意 `/tmp` 是 **30G tmpfs 内存盘**，严禁写大临时文件到 `/tmp` 或 `/dev/shm`。
   - **本地 Windows**：开发、秒级单测、轻量报告复盘。禁止把 NAS 原始大文件全量拉回本地。
2. **强制限额入口（严禁裸跑重任务）**：
   - 本地派发远程实验：`D:\Project\ETF\ETFbacktest\tools\remote_run.ps1 -Action sync` + `-Action run`（默认 `MemoryHigh=3G`, `MemoryMax=4G`, `CPUQuota=400%`, `nice 19`, `ionice 3`）。
   - `8.133` 本机执行：`bash /home/etfuser/projects/ETFbacktest/tools/capped_run.sh <command>`。
3. **Codex 模型标准**：默认锁定 `gpt-6.3-astra` + `model_reasoning_effort = "high"`。
4. **防泄漏时间锁**：`2026-07`–`2026-08`（Train/Search）、`2026-09`（Val/Benchmark）、`2026-10`（Locked Holdout OOS）。

# Claude Code 项目工作流与验收规范（ETFbacktest）

请严格遵守同目录下的 [AGENTS.md](./AGENTS.md) 与 [docs/REMOTE_WORKFLOW.md](./docs/REMOTE_WORKFLOW.md) 中的全部规范，核心红线如下：

1. **三端实验工作流**：
   - 本地 Windows 仅跑代码修改与秒级单元测试，严禁全量拉取 NAS 原始 5GB/日 Parquet。
   - 所有重型 ETL、多日/多标的回测与批量压测必须通过 `.\tools\remote_run.ps1 -Action sync` + `-Action run`（本地派发）或 `bash /home/etfuser/projects/ETFbacktest/tools/capped_run.sh <cmd>`（8.133 本机执行）在 `8.133`（`etf-srv`）上以 cgroup 硬内存限额（默认 `MemoryHigh=3G`, `MemoryMax=4G`, `CPUQuota=400%`）运行。
   - 严禁向 `8.133` 的 `/tmp`（30G tmpfs 内存盘）或 `/dev/shm` 写大文件，严禁将 `.venv` 或 `NUMBA_CACHE_DIR` 建在 `/mnt/nas` 上。
2. **防泄漏时间锁**：`2026-07`–`2026-08`（Train/Search）、`2026-09`（Validation）、`2026-10`（Locked Holdout OOS）。
3. **验收要求**：运行覆盖改动的单元测试，涉及逐笔回放时核对 `replay_etf.py` 指标并如实报告结果与未验证项。

# 三端混合工作流使用指南（NAS + 8.133 限额计算 + 本地开发）

本指南对应配置文件 [workflow_8133.yaml](../configs/workflow_8133.yaml) 与一键派发脚本 [remote_run.ps1](../tools/remote_run.ps1)。

## 1. 三端职责与物理护栏

| 节点 | 路径 | 职责 | 严格禁忌 |
|---|---|---|---|
| **NAS（阿里云 8EB）** | `/mnt/nas/tickparquet2`、`/mnt/nas/data/riceQuant`、`/mnt/nas/etfuser/etf_workspace` | 只读原始行情、一次性流式派生表（`etf_split` / `arb_baskets` / `l3_labels`）、实验报告与日志归档 | **严禁放 `.venv`、`.git` 密集小文件或 `NUMBA_CACHE_DIR`** |
| **8.133 服务器（`etf-srv`）** | `/home/etfuser/projects/ETFbacktest`（本地 SSD，剩余 137G） | 存放轻量代码、`.venv`、`.numba_cache`、`.tmp_disk`；在 cgroup 内存硬限额下跑流式 ETL 与多月批量回测 | **严禁往 `/tmp` 或 `/dev/shm` 写大文件（`8.133` 的 `/tmp` 是 30G tmpfs 内存盘！）** |
| **本地 Windows** | `D:\Project\ETF\ETFbacktest` | 编写代码、秒级跑单元测试、审阅拉回的 `report.md` / `summary.json`、通过 Codex (`gpt-6.3-astra` High) 推进研发 | 不向本地全量拷原始 5GB/日 Parquet |

## 2. 内存与资源硬护栏

`tools/remote_run.ps1 -Action run` 每次执行都会自动注入以下保护：
- **cgroup 硬内存天花板**：`systemd-run --user --scope -p MemoryHigh=3G -p MemoryMax=4G -p CPUQuota=400%`（可按需调整参数，绝不会 OOM 拖垮服务器）；
- **最低调度优先级**：`nice -n 19 ionice -c 3`，服务器上其他业务需要 CPU/IO 时自动让路；
- **强制重定向临时目录**：`TMPDIR` / `NUMBA_CACHE_DIR` 全部指向本地 SSD，彻底绕开 30G 的 `/tmp` 内存盘；
- **禁止 BLAS 线程风暴**：`OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。

## 3. 常用一键命令

```powershell
# 1. 服务器健康与内存体检
.\tools\remote_run.ps1 -Action health

# 2. 同步轻量源码到 8.133 本地 SSD（自动排除原始大文件、outputs、.hft-runtime）
.\tools\remote_run.ps1 -Action sync

# 3. 首次初始化 8.133 本地 SSD 虚拟环境与 NAS 专属归档目录
.\tools\remote_run.ps1 -Action setup

# 4. 前台限额运行（默认 MemoryMax=4G, CPUQuota=400%）
.\tools\remote_run.ps1 -Action run -Cmd "python -m unittest tests/test_arb_m1.py -q"

# 5. 后台限额跑流式 ETL 或批量回测（日志自动写入 NAS）
.\tools\remote_run.ps1 -Action run -Detached -JobName basket_159915_0901 `
  -MemoryHigh 3G -MemoryMax 4G -CpuQuota 400% `
  -Cmd "python tools/prepare_arb_basket.py --etf 159915.SZ --dates 20260901 --raw-root /mnt/nas/tickparquet2/2026 --out-dir /mnt/nas/etfuser/etf_workspace/derived/arb_baskets"

# 6. 查看运行中的限额任务与日志
.\tools\remote_run.ps1 -Action status
.\tools\remote_run.ps1 -Action logs -JobName basket_159915_0901

# 7. 只把几 KB 的评审报告拉回本地查看
.\tools\remote_run.ps1 -Action pull-report -RemotePath "/mnt/nas/etfuser/etf_workspace/outputs/<run_id>"
```

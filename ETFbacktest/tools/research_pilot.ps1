# August 3 controls, optionally followed by the two independent 512200 accounts.
[CmdletBinding()]
param([ValidatePattern('^[a-z][a-z0-9_]{2,45}$')]
      [string]$RunId = ('cells_' + (Get-Date -Format 'yyyyMMdd_HHmmss')),
      [switch]$FullBasket)

$ErrorActionPreference = 'Stop'
$controller = Join-Path $PSScriptRoot 'remote_run.ps1'
$userLine = ssh -G etf-srv | Where-Object { $_ -match '^user ' }
if ($LASTEXITCODE -ne 0 -or $userLine -notmatch '^user ([A-Za-z0-9_-]+)$') {
    throw 'Cannot resolve etf-srv account'
}
$account = $userLine.Substring(5)
$base = "/home/$account/projects/ETFbacktest"
$repo = "$base/.tmp_disk/$RunId/ETFbacktest"
$out = "/mnt/nas/$account/etf_workspace/outputs/$RunId"
$command = @'
set -euo pipefail
export PATH="__BASE__/.venv/bin:$PATH"
export TZ=Asia/Shanghai POLARS_MAX_THREADS=1 NUMBA_NUM_THREADS=1
mkdir "__OUT__"
python tools/research_admission.py --day 2026-08-03 --cells /mnt/nas/bdeng/hft/experiments/20261219_arb_cells/out --out "__OUT__/summary.json"
python replay_etf.py /mnt/nas/tickparquet2/2026 --date 20260803 --symbol 159915.SZ > "__OUT__/report.md"
'@
if ($FullBasket) {
    $command += [Environment]::NewLine + @'
python -u tools/research_0803.py --extract
full=$(python -m hft_platform.cli arb --config configs/rv_full.yaml)
hybrid=$(python -m hft_platform.cli arb --config configs/rv_hybrid.yaml)
python tools/audit_research_0803.py --full "$full" --hybrid "$hybrid" --pilot "__OUT__" --target "__OUT__/basket"
'@
}
$command = $command.Replace('__BASE__', $base).Replace('__OUT__', $out)
& $controller -Action sync -RemoteRepo $repo
& $controller -Action run -RemoteRepo $repo -JobName $RunId -MemoryHigh 3G -MemoryMax 4G -CpuQuota '400%' -Cmd $command
if ($FullBasket) { $out += '/basket' }
& $controller -Action pull-report -RemotePath $out -LocalDest (Join-Path $PSScriptRoot "../outputs/remote_$RunId")

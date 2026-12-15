# Run from D:\Project\ETF after setting PYTHONPATH as in CASH_FIX.md.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('sync','start','logs','pull')][string]$Action,
    [Parameter(Mandatory)][ValidatePattern('^[a-z][a-z0-9_]{2,45}$')][string]$RunId,
    [ValidateSet('june','september','recover')][string]$Window = 'june'
)
$ErrorActionPreference = 'Stop'
$base = Split-Path $PSScriptRoot
$tool = Join-Path $base 'ETFbacktest\tools\remote_run.ps1'
$python = Join-Path $base 'hft-autofactor\.venv_pysr\Scripts\python.exe'
$archive = Join-Path $base 'ETFbacktest\tools\arb_review_bundle.zip'
$repo = "/home/etfuser/projects/ETFbacktest/.tmp_disk/$RunId/ETFbacktest"
$output = "/mnt/nas/etfuser/etf_workspace/outputs/$RunId"
$job = "$($RunId)_$Window"
$init = @'
export PATH=/home/etfuser/projects/ETFbacktest/.venv/bin:$PATH
export PYTHONPATH=$PWD/..:$PWD/src:$PWD:$PWD/tools:$PWD/tests
export POLARS_MAX_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TZ=Asia/Shanghai
'@
if ($Window -ne 'recover') { $output += "/$Window" }
switch ($Action) {
    'sync' {
        Push-Location $base
        try {
            $options = @()
            if ($Window -eq 'recover') { $options += '--repair' }
            & $python -B -X utf8 -m backtest_review.stage_remote @options
            if ($LASTEXITCODE -ne 0) { throw 'Archive failed' }
            try { & $tool -Action sync -RemoteRepo $repo }
            finally { Remove-Item -LiteralPath $archive }
            $setup = @'
python -m zipfile -e tools/arb_review_bundle.zip ..
for month in 202606 202609; do
    if [ ! -e "$month" ]; then ln -s /mnt/nas/tickparquet2/2026 "$month"; fi
done
'@
            & $tool -Action run -RemoteRepo $repo -JobName "$($RunId)_setup" -Cmd ($init + [Environment]::NewLine + $setup)
        } finally { Pop-Location }
    }
    'start' {
        $cmd = "python -u -m backtest_review.recover_panel $RunId"
        if ($Window -ne 'recover') {
            $cmd = @"
python -u -m backtest_review.replay_stages $Window
mkdir -p '$output'
cp ../backtest_review/final_$Window.json '$output/summary.json'
cp ../backtest_review/inputs_$Window.json '$output/report.md'
echo WINDOW_DONE
"@
        }
        & $tool -Action run -Detached -RemoteRepo $repo -JobName $job -Cmd ($init + [Environment]::NewLine + $cmd)
    }
    'logs' { & $tool -Action logs -JobName $job }
    'pull' {
        $dest = Join-Path $PSScriptRoot "$RunId\$Window"
        & $tool -Action pull-report -RemotePath $output -LocalDest $dest
        if ($Window -ne 'recover') {
            $inputs = Get-Content -LiteralPath (Join-Path $dest 'report.md') -Raw -Encoding UTF8
            $null = $inputs | ConvertFrom-Json
            [IO.File]::WriteAllText((Join-Path $dest 'inputs.json'),$inputs)
            Remove-Item -LiteralPath (Join-Path $dest 'report.md')
        }
    }
}

[CmdletBinding()]
param(
    [Parameter(Mandatory)][ValidateSet('health','sync','setup','run','status','logs','pull-report')]
    [string]$Action,
    [string]$SshHost = 'etf-srv',
    [string]$RemoteRepo = '',
    [string]$NasWorkspace = '',
    [ValidatePattern('^[0-9]+[MG]$')][string]$MemoryHigh = '3G',
    [ValidatePattern('^[0-9]+[MG]$')][string]$MemoryMax = '4G',
    [ValidatePattern('^[0-9]+%$')][string]$CpuQuota = '400%',
    [string]$Cmd,
    [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$JobName = 'daily',
    [switch]$Detached,
    [switch]$AllowPendingRelay,
    [string]$RemotePath,
    [string]$LocalDest
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
if (!$RemoteRepo -or !$NasWorkspace) {
    $line = & ssh -G $SshHost | Where-Object { $_ -match '^user ' } | Select-Object -First 1
    if ($LASTEXITCODE -ne 0 -or $line -notmatch '^user ([a-zA-Z0-9_-]+)$') { throw 'SSH account unknown' }
    $account = $Matches[1]
    if (!$RemoteRepo) { $RemoteRepo = "/home/$account/projects/alphaprobe-daily" }
    if (!$NasWorkspace) { $NasWorkspace = "/mnt/nas/$account/etf_workspace" }
}
foreach ($path in @($RemoteRepo, $NasWorkspace)) {
    if ($path -notmatch '^/[a-zA-Z0-9_./-]+$' -or $path.Contains('..')) { throw 'Invalid remote path' }
}
if ($RemoteRepo -match '^/(mnt/nas|tmp|dev/shm)(/|$)') { throw 'Use an SSD project directory' }
function Invoke-DailySsh([string]$Script) {
    $payload = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes(("set -e`n" + $Script).Replace("`r","")))
    & ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 $SshHost "echo '$payload' | base64 -d | bash -s"
    if ($AllowPendingRelay -and $Action -eq 'run' -and $LASTEXITCODE -eq 10) { exit 10 }
    if ($LASTEXITCODE -ne 0) { throw "SSH exited $LASTEXITCODE" }
}
$log = "$NasWorkspace/logs/alphaprobe-$JobName.log"
switch ($Action) {
    'health' { Invoke-DailySsh "hostname; free -h; df -h /home /mnt/nas; systemctl --user is-active default.target" }
    'status' { Invoke-DailySsh "systemctl --user list-units 'alphaprobe-*.scope' --no-pager" }
    'logs' { Invoke-DailySsh "tail -n 150 '$log'" }
    'sync' {
        $archive = Join-Path $root ("sync-" + [guid]::NewGuid().ToString('N') + ".tar.gz")
        try {
            & tar -czf $archive -C $root --exclude=__pycache__ --exclude=*.egg-info src tools tests README.md pyproject.toml
            if ($LASTEXITCODE -ne 0) { throw 'Cannot archive project' }
            Invoke-DailySsh "mkdir -p '$RemoteRepo/.tmp_disk'"
            & scp -q -o BatchMode=yes $archive "${SshHost}:$RemoteRepo/.tmp_disk/source.tar.gz"
            if ($LASTEXITCODE -ne 0) { throw 'SCP failed' }
            Invoke-DailySsh "tar -xzf '$RemoteRepo/.tmp_disk/source.tar.gz' -C '$RemoteRepo'"
        } finally {
            if (Test-Path -LiteralPath $archive) { Remove-Item -LiteralPath $archive }
        }
    }
    'pull-report' {
        if (!$RemotePath) { $RemotePath = "$NasWorkspace/outputs/alphaprobe-daily" }
        if (!$LocalDest) { $LocalDest = Join-Path $root 'reports' }
        if (!$RemotePath.StartsWith("$NasWorkspace/outputs/") -or $RemotePath.Contains('..') -or $RemotePath -notmatch '^/[a-zA-Z0-9_./-]+$') {
            throw 'Only NAS output directories are supported'
        }
        New-Item -ItemType Directory -Force -Path $LocalDest | Out-Null
        & scp -q -o BatchMode=yes -r "${SshHost}:$RemotePath" $LocalDest
        if ($LASTEXITCODE -ne 0) { throw 'Report download failed' }
    }
    { $_ -in 'setup','run' } {
        if ($Action -eq 'setup') {
            $Cmd = "python3 -m venv .venv && .venv/bin/python -m pip install -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com --progress-bar off -q setuptools wheel && .venv/bin/python -m pip install --no-build-isolation -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com --progress-bar off numpy polars pytest -e ."
        } elseif (!$Cmd) { throw 'Specify -Cmd' }
        $encoded = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes("set -e`n" + $Cmd))
        $launch = "systemd-run --user --scope --unit=alphaprobe-$JobName-`$(date +%Y%m%d_%H%M%S)-`$`$ -p MemoryHigh=$MemoryHigh -p MemoryMax=$MemoryMax -p CPUQuota=$CpuQuota nice -n 19 ionice -c 3 bash .tmp_disk/$JobName.sh"
        if ($Detached) { $launch = "nohup $launch > '$log' 2>&1 </dev/null &" }
        else { $launch = "$launch 2>&1 | tee '$log'" }
        Invoke-DailySsh @"
set -o pipefail
cd '$RemoteRepo'
mkdir -p .tmp_disk '$NasWorkspace'/{derived/daily_stock,outputs,logs}
export TMPDIR='$RemoteRepo/.tmp_disk' TEMP='$RemoteRepo/.tmp_disk' TMP='$RemoteRepo/.tmp_disk' POLARS_MAX_THREADS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PATH='$RemoteRepo/.venv/bin':`$PATH PYTHONPATH='$RemoteRepo/src' NAS_WORKSPACE='$NasWorkspace'
echo '$encoded' | base64 -d > '.tmp_disk/$JobName.sh'
$launch
"@
    }
}

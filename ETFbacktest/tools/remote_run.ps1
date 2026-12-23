<#
.SYNOPSIS
    Three-tier ETF research workflow controller:
    Local (dev/review) -> SSH -> 8.133 (memory-capped compute on local SSD) <-> NAS (cold data + derived tables + archive).

.EXAMPLE
    # 1. Sync lightweight source code to 8.133 local SSD (excludes raw data, outputs, .hft-runtime)
    .\tools\remote_run.ps1 -Action sync

    # 2. Initialize remote local-SSD venv + NAS workspace directories
    .\tools\remote_run.ps1 -Action setup

    # 3. Run any command under hard cgroup memory/CPU limits (MemoryMax=4G, nice 19, ionice idle, TMPDIR on local SSD)
    .\tools\remote_run.ps1 -Action run -Cmd "python -m unittest tests/test_arb_m1.py -q"
    .\tools\remote_run.ps1 -Action run -MemoryMax 6G -CpuQuota 600% -Detached -JobName arb_202609 -Cmd "python tools/prepare_arb_basket.py ..."

    # 4. Check remote status / logs or pull report back to local
    .\tools\remote_run.ps1 -Action status
    .\tools\remote_run.ps1 -Action logs -JobName arb_202609
    .\tools\remote_run.ps1 -Action pull-report -RemotePath "/mnt/nas/etfuser/etf_workspace/outputs/<run_id>"
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('health', 'sync', 'setup', 'run', 'status', 'logs', 'pull-report')]
    [string]$Action,

    [string]$SshHost = 'etf-srv',
    [ValidateRange(1, 5)][int]$HandshakeAttempts = 3,
    [ValidateRange(1, 120)][int]$ConnectTimeout = 20,
    [string]$RemoteRepo = '',
    [string]$NasWorkspace = '',
    [string]$MemoryHigh = '3G',
    [string]$MemoryMax = '4G',
    [string]$CpuQuota = '400%',
    [string]$Cmd = '',
    [string]$JobName = '',
    [switch]$Detached,
    [string]$RemotePath = '',
    [string]$LocalDest = ''
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

# The published profile uses a placeholder account. Honor explicit overrides.
if (-not $RemoteRepo -or -not $NasWorkspace) {
    $userLine = & ssh -G $SshHost | Where-Object { $_ -match '^user ' }
    if ($LASTEXITCODE -ne 0 -or $userLine -notmatch '^user ([A-Za-z0-9_-]+)$') {
        throw "Cannot resolve SSH account for $SshHost. Set -RemoteRepo and -NasWorkspace explicitly."
    }
    $account = $userLine.Substring(5)
    if (-not $RemoteRepo) { $RemoteRepo = "/home/$account/projects/ETFbacktest" }
    if (-not $NasWorkspace) { $NasWorkspace = "/mnt/nas/$account/etf_workspace" }
}

function Invoke-EtfTransport([string]$Program, [string[]]$TransportArgs) {
    $options = @('-o', 'BatchMode=yes', '-o', "ConnectTimeout=$ConnectTimeout",
                 '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3')
    for ($attempt = 1; $attempt -le $HandshakeAttempts; $attempt++) {
        $log = [IO.Path]::GetTempFileName()
        try {
            if ($Program -eq 'ssh') {
                # -E separates local handshake failures from remote command stderr.
                # Never resubmit a job after authentication or a dropped session.
                & ssh -E $log @options @TransportArgs
            } else {
                $savedPreference = $ErrorActionPreference
                try {
                    $ErrorActionPreference = 'Continue'
                    & scp -q @options @TransportArgs 2> $log
                } finally {
                    $ErrorActionPreference = $savedPreference
                }
            }
            $status = $LASTEXITCODE
            $message = [string](Get-Content -LiteralPath $log -Raw)
            if ($status -eq 0) {
                if ($message) { Write-Warning $message.Trim() }
                return
            }
            $beforeAuth = $message -match '(?im)Connection timed out during banner exchange|connect to host .+ port \d+: Connection timed out'
            if (-not $beforeAuth -or $attempt -eq $HandshakeAttempts) {
                throw "$Program failed (exit $status, attempt $attempt). $message"
            }
            $delay = [int][Math]::Pow(2, $attempt)
            Write-Warning "$Program handshake timed out for $SshHost. Retrying in $delay seconds ($attempt/$HandshakeAttempts)."
            Start-Sleep -Seconds $delay
        } finally {
            Remove-Item -LiteralPath $log -Force -ErrorAction SilentlyContinue
        }
    }
}

function Invoke-Ssh([string]$Script) {
    $clean = $Script -replace "`r`n", "`n"
    $bytes = [System.Text.Encoding]::UTF8.GetBytes($clean)
    $b64 = [Convert]::ToBase64String($bytes)
    Invoke-EtfTransport ssh @($SshHost, "echo '$b64' | base64 -d | bash -s")
}

switch ($Action) {
    'health' {
        Invoke-Ssh @"
set -e
echo "=== Host ==="
hostname; nproc
echo "=== Memory ==="
free -h
echo "=== Local SSD & NAS ==="
df -h / /mnt/nas
echo "=== Remote Repo & Venv ==="
ls -ld "$RemoteRepo" "$RemoteRepo/.venv" "$NasWorkspace" 2>&1 || true
echo "=== Active user scopes ==="
systemctl --user list-units --type=scope --state=running --no-pager 2>/dev/null || true
"@
    }

    'sync' {
        Write-Host "[sync] Packaging lightweight source archive (excluding raw data, caches, .hft-runtime, outputs)..."
        $tmpTar = Join-Path $env:TEMP ("etfbacktest_sync_" + [Guid]::NewGuid().ToString('N').Substring(0, 8) + ".tar.gz")
        try {
            Push-Location $RepoRoot
            try {
                & tar -czf $tmpTar `
                    --exclude=.git `
                    --exclude=.hft-runtime `
                    --exclude=.venv `
                    --exclude=.cache `
                    --exclude=__pycache__ `
                    --exclude=outputs `
                    --exclude=202607 `
                    --exclude=202608 `
                    --exclude=202609 `
                    --exclude=202610 `
                    --exclude=data/etf_split `
                    --exclude=data/arb_baskets `
                    --exclude=data/pcf `
                    --exclude=data/meta `
                    --exclude=data/future_bar_1m `
                    src tests tools configs docs pyproject.toml README.md STATS.md replay_etf.py AGENTS.md GEMINI.md CLAUDE.md
                if ($LASTEXITCODE -ne 0) { throw "tar failed with exit code $LASTEXITCODE" }
            } finally {
                Pop-Location
            }
            $sizeKB = [Math]::Round((Get-Item $tmpTar).Length / 1KB, 1)
            Write-Host "[sync] Uploading $sizeKB KB to ${SshHost}:${RemoteRepo}..."
            Invoke-Ssh "mkdir -p '$RemoteRepo' '$RemoteRepo/.tmp_disk' '$RemoteRepo/.numba_cache'"
            Invoke-EtfTransport scp @($tmpTar, "${SshHost}:${RemoteRepo}/.tmp_disk/sync.tar.gz")
            Invoke-Ssh @"
set -e
tar -xzf "$RemoteRepo/.tmp_disk/sync.tar.gz" -C "$RemoteRepo"
rm -f "$RemoteRepo/.tmp_disk/sync.tar.gz"
if [ -f "$RemoteRepo/tools/capped_run.sh" ]; then
    sed -i 's/\r$//' "$RemoteRepo/tools/capped_run.sh"
    chmod +x "$RemoteRepo/tools/capped_run.sh"
fi
echo "[sync] Synced to $RemoteRepo"
"@
        } finally {
            if (Test-Path $tmpTar) { Remove-Item -Force $tmpTar }
        }
    }

    'setup' {
        Write-Host "[setup] Creating local-SSD venv and NAS workspace directories on $SshHost..."
        Invoke-Ssh @"
set -e
mkdir -p "$RemoteRepo/.tmp_disk" "$RemoteRepo/.numba_cache"
mkdir -p "$NasWorkspace/derived/etf_split" "$NasWorkspace/derived/arb_baskets" "$NasWorkspace/derived/l3_labels" "$NasWorkspace/outputs" "$NasWorkspace/logs"
if [ ! -d "$RemoteRepo/.venv" ]; then
    python3 -m venv "$RemoteRepo/.venv"
fi
export TMPDIR="$RemoteRepo/.tmp_disk"
"$RemoteRepo/.venv/bin/python" -m pip install setuptools wheel -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com --progress-bar off -q
"$RemoteRepo/.venv/bin/python" -m pip install --no-build-isolation -e "$RemoteRepo" -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com --progress-bar off
"$RemoteRepo/.venv/bin/python" -c "import pyarrow, numpy, numba, pydantic, yaml, hft_platform; print('SETUP_OK', pyarrow.__version__, numba.__version__)"
"@
    }

    'run' {
        if ([string]::IsNullOrWhiteSpace($Cmd)) {
            throw "Action 'run' requires -Cmd"
        }
        if ([string]::IsNullOrWhiteSpace($JobName)) {
            $JobName = "etf_" + (Get-Date -Format "yyyyMMdd_HHmmss")
        }
        $unit = "etf-job-$JobName"
        $logFile = "$NasWorkspace/logs/$JobName.log"
        # Use local-SSD TMPDIR and NUMBA_CACHE_DIR to avoid /tmp (30G tmpfs RAM disk) and slow NAS locks.
        $runner = @"
set -euo pipefail
mkdir -p "$RemoteRepo/.tmp_disk" "$RemoteRepo/.numba_cache" "$NasWorkspace/logs"
cd "$RemoteRepo"
export TMPDIR="$RemoteRepo/.tmp_disk"
export TEMP="$RemoteRepo/.tmp_disk"
export TMP="$RemoteRepo/.tmp_disk"
export NUMBA_CACHE_DIR="$RemoteRepo/.numba_cache"
export PATH="${RemoteRepo}/.venv/bin:`$PATH"
export PYTHONPATH="${RemoteRepo}/src:${RemoteRepo}:${RemoteRepo}/tools"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
$Cmd
"@
        $runnerB64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes(($runner -replace "`r`n", "`n")))
        if ($Detached) {
            Write-Host "[run] Launching detached job '$JobName' (MemoryHigh=$MemoryHigh, MemoryMax=$MemoryMax, CPUQuota=$CpuQuota)..."
            Write-Host "[run] Log: $logFile"
            Invoke-Ssh @"
set -e
mkdir -p "$NasWorkspace/logs"
nohup systemd-run --user --scope --unit="$unit" \
  -p MemoryHigh="$MemoryHigh" -p MemoryMax="$MemoryMax" -p CPUQuota="$CpuQuota" \
  nice -n 19 ionice -c 3 bash -c "echo '$runnerB64' | base64 -d | bash -s" \
  > "$logFile" 2>&1 < /dev/null &
echo "LAUNCHED pid=`$! unit=$unit log=$logFile"
"@
        } else {
            Write-Host "[run] Running foreground capped job '$JobName' (MemoryHigh=$MemoryHigh, MemoryMax=$MemoryMax, CPUQuota=$CpuQuota)..."
            Invoke-Ssh @"
set -e
systemd-run --user --scope --unit="$unit" \
  -p MemoryHigh="$MemoryHigh" -p MemoryMax="$MemoryMax" -p CPUQuota="$CpuQuota" \
  nice -n 19 ionice -c 3 bash -c "echo '$runnerB64' | base64 -d | bash -s"
"@
        }
    }

    'status' {
        Invoke-Ssh @"
echo "=== Running ETF cgroup scopes ==="
systemctl --user list-units --type=scope --state=running 'etf-job-*' --no-pager 2>/dev/null || true
echo "=== Recent NAS logs ==="
ls -lt "$NasWorkspace/logs" 2>/dev/null | head -n 15 || true
echo "=== Server Memory ==="
free -h
"@
    }

    'logs' {
        if ([string]::IsNullOrWhiteSpace($JobName)) {
            throw "Action 'logs' requires -JobName"
        }
        Invoke-Ssh "tail -n 100 '$NasWorkspace/logs/$JobName.log'"
    }

    'pull-report' {
        if ([string]::IsNullOrWhiteSpace($RemotePath)) {
            throw "Action 'pull-report' requires -RemotePath (e.g. /mnt/nas/etfuser/etf_workspace/outputs/<run_id>)"
        }
        if ([string]::IsNullOrWhiteSpace($LocalDest)) {
            $leaf = Split-Path -Leaf $RemotePath
            $LocalDest = Join-Path $RepoRoot "outputs\remote_$leaf"
        }
        New-Item -ItemType Directory -Path $LocalDest -Force | Out-Null
        Invoke-EtfTransport scp @("${SshHost}:${RemotePath}/summary.json", "${SshHost}:${RemotePath}/report.md", $LocalDest)
        Write-Host "[pull-report] Saved to $LocalDest"
    }
}

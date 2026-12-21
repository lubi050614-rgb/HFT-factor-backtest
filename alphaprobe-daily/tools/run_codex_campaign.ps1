[CmdletBinding()]
param(
    [ValidateSet('csi500','csi1000','all_a_liquid')][string]$Universe = 'csi500',
    [Parameter(Mandatory)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$OutputName,
    [ValidateRange(1,10)][int]$Rounds = 6,
    [ValidateRange(1,10000)][int]$Population = 30,
    [ValidateRange(1,10000)][int]$Generations = 5,
    [ValidateRange(1,252)][int]$Horizon = 5,
    [ValidateSet('none','ind','barra_ind')][string]$Neutralize = 'barra_ind',
    [ValidateRange(1,10000)][int]$TopK = 50,
    [switch]$RequirePositiveNetExcess = $true,
    [string]$Model = 'gpt-6.3-astra',
    [ValidatePattern('^[a-z]+$')][string]$ReasoningEffort = 'high'
)
$ErrorActionPreference = 'Continue'
$PSNativeCommandUseErrorActionPreference = $false
$runner = Join-Path $PSScriptRoot 'remote_run.ps1'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$local = Join-Path $root "reports\$OutputName"
$relay = Join-Path $local 'relay'
$sshHost = 'etf-srv'
$account = 'etfuser'
$userLine = & ssh -G $sshHost 2>$null | Where-Object { $_ -match '^user ' } | Select-Object -First 1
if ($LASTEXITCODE -eq 0 -and $userLine -match '^user ([a-zA-Z0-9_-]+)$') { $account = $Matches[1] }
$nas = "/mnt/nas/$account/etf_workspace"
$remote = "$nas/outputs/$OutputName"
$settings = @{
    SshHost = $sshHost
    RemoteRepo = "/home/$account/projects/alphaprobe-daily"
    NasWorkspace = $nas
    MemoryHigh = '3G'
    MemoryMax = '4G'
    CpuQuota = '400%'
    JobName = "campaign-$OutputName"
}
$utf8 = [Text.UTF8Encoding]::new($false)

function Copy-CampaignFile([string]$Source, [string]$Destination) {
    & scp -q -o BatchMode=yes $Source $Destination
    if ($LASTEXITCODE -ne 0) { throw "SCP failed for $Source" }
}

function ConvertFrom-PlannerResponse([string]$Text, $Columns) {
    # Accept a single object, including a Markdown-fenced answer.
    $start = $Text.IndexOf('{')
    $end = $Text.LastIndexOf('}')
    if ($start -lt 0 -or $end -le $start -or $Text.TrimStart().StartsWith('[')) {
        throw 'Expected one JSON object'
    }
    $json = $Text.Substring($start, $end - $start + 1)
    $plan = ConvertFrom-Json -InputObject $json -ErrorAction Stop
    if ($plan.theme -isnot [string] -or !$plan.theme.Trim() -or
        $plan.allowed_columns -isnot [array] -or $plan.seed_expressions -isnot [array]) {
        throw 'Invalid theme, allowed_columns or seed_expressions'
    }
    foreach ($item in ($plan.allowed_columns + $plan.seed_expressions)) {
        if ($item -isnot [string]) { throw 'Expected strings in planner lists' }
    }
    if (!($plan.allowed_columns | Where-Object { $Columns -ccontains $_ })) {
        throw 'No known columns in planner response'
    }
    # Re-encode through a fixed schema so Python receives strict JSON and exact keys.
    return ConvertTo-Json -Compress -Depth 4 -InputObject ([ordered]@{
        theme = $plan.theme
        allowed_columns = $plan.allowed_columns
        seed_expressions = $plan.seed_expressions
    })
}

function Resolve-CodexExe {
    $cmd = Get-Command codex.exe -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($cmd) { return $cmd.Name }
    $roots = @(
        (Join-Path $env:USERPROFILE '.vscode\extensions'),
        (Join-Path $env:USERPROFILE '.vscode-insiders\extensions'),
        (Join-Path $env:USERPROFILE '.antigravity\extensions')
    )
    $found = foreach ($r in $roots) {
        if (Test-Path -LiteralPath $r) {
            Get-ChildItem -Path $r -Directory -Filter 'openai.chatgpt-*' -ErrorAction SilentlyContinue |
                ForEach-Object {
                    Get-ChildItem -Path (Join-Path $_.FullName 'bin') -Filter 'codex.exe' -Recurse -ErrorAction SilentlyContinue
                }
        }
    }
    $latest = $found | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($latest) { return $latest.FullName }
    return 'codex.exe'
}

function New-CampaignResponse([string]$PromptFile, [string]$ResponseFile) {
    $codexExe = Resolve-CodexExe
    $promptText = [IO.File]::ReadAllText($PromptFile, $utf8)
    $columns = (ConvertFrom-Json -InputObject $promptText).columns.PSObject.Properties.Name
    $effort = 'model_reasoning_effort="' + $ReasoningEffort + '"'
    if (!$PSNativeCommandArgumentPassing -or $PSNativeCommandArgumentPassing -eq 'Legacy') {
        $effort = $effort.Replace('"', '\"')
    }
    $originalKey = $env:OPENAI_API_KEY
    $OutputEncoding = $utf8
    try {
        $env:OPENAI_API_KEY = $null
        for ($attempt = 1; $attempt -le 2; $attempt++) {
            $raw = "$ResponseFile.$([guid]::NewGuid().ToString('N')).txt"
            $promptText | & $codexExe exec --sandbox read-only -m $Model -c $effort --skip-git-repo-check -o $raw - | Out-Host
            if ($LASTEXITCODE -ne 0) { throw "Codex exited $LASTEXITCODE" }
            try {
                $json = ConvertFrom-PlannerResponse ([IO.File]::ReadAllText($raw, $utf8)) $columns
                [IO.File]::WriteAllText($ResponseFile, $json, $utf8)
                return
            } catch {
                if ($attempt -eq 2) { throw }
                Write-Warning 'Invalid planner JSON. Retrying once.'
                $promptText += "`nReturn ONLY one strict JSON object with theme (string), allowed_columns and seed_expressions (arrays of strings). Use supplied columns. No Markdown."
            }
        }
    } finally {
        $env:OPENAI_API_KEY = $originalKey
    }
}

$countCmd = @"
python -c 'import json, pathlib; p = pathlib.Path("$remote/memory.json"); print("CAMPAIGN_ROUNDS=", len(json.loads(p.read_text(encoding="utf-8"))["rounds"]) if p.exists() else 0, sep="")'
"@
function Get-CampaignCount($Lines) {
    $marker = @($Lines | Where-Object { $_ -match '^CAMPAIGN_ROUNDS=\d+$' })
    if ($marker.Count -ne 1) { throw 'Cannot determine completed round count' }
    return [int]($marker[0].Split('=')[1])
}

New-Item -ItemType Directory -Force -Path $relay | Out-Null
& $runner -Action sync @settings
$initial = & $runner -Action run @settings -Cmd $countCmd
$completed = Get-CampaignCount $initial
$command = "alphaprobe-daily campaign --panel-dir $nas/derived/daily_stock --output-dir $remote --universe $Universe --planner file --relay-dir $remote/relay --step-file-relay --rounds 1 --population $Population --generations $Generations --horizon $Horizon --neutralize $Neutralize --top-k $TopK"
if ($RequirePositiveNetExcess) { $command += ' --require-positive-net-excess' }
while ($completed -lt $Rounds) {
    $next = $completed + 1
    Write-Host "Running round $next of $Rounds"
    $step = "$command`n$countCmd"
    $lines = @(& $runner -Action run @settings -AllowPendingRelay -Cmd $step)
    $status = $LASTEXITCODE
    $lines | Out-Host
    if ($status -eq 10) {
        $request = "$remote/relay/prompt_$next.json"
        $answer = "$remote/relay/response_$next.json"
        if ($lines -cnotcontains "PENDING_RELAY_PROMPT=$request" -or
            $lines -cnotcontains "PENDING_RELAY_RESPONSE=$answer") {
            throw 'Unexpected planner relay paths'
        }
        $promptFile = Join-Path $relay "prompt_$next.json"
        $responseFile = Join-Path $relay "response_$next.json"
        Copy-CampaignFile "etf-srv:$request" $promptFile
        New-CampaignResponse $promptFile $responseFile
        # Publish the file only after a complete transfer.
        Copy-CampaignFile $responseFile "etf-srv:$answer.part"
        $lines = @(& $runner -Action run @settings -Cmd "mv '$answer.part' '$answer'`n$step")
        $status = $LASTEXITCODE
        $lines | Out-Host
    }
    if ($status -ne 0) { throw "Remote round failed with exit code $status" }
    $completed = Get-CampaignCount $lines
    if ($completed -ne $next) { throw "Expected $next completed rounds, got $completed" }
}
foreach ($file in 'report.md','summary.json') {
    Copy-CampaignFile "etf-srv:$remote/$file" (Join-Path $local $file)
}
Write-Host "Downloaded $completed rounds to $local"

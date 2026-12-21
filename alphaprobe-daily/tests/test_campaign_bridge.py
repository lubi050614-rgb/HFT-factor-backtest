"""Exercise the Windows bridge offline, including the real runner's exit handling."""
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(not shutil.which("powershell.exe"), reason="Windows PowerShell integration")
def test_local_codex_relay(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("remote_run.ps1", "run_codex_campaign.ps1"):
        shutil.copyfile(Path(__file__).parents[1] / "tools" / name, tools / name)
    harness = tmp_path / "mock.ps1"
    harness.write_text(r"""
$ErrorActionPreference = 'Stop'
$env:PATH = '' # No external SSH, SCP or Codex process can run in this test.
$env:OPENAI_API_KEY = 'test-only'
$global:rounds = 1
$global:plans = 0
$global:uploads = 0
$global:downloads = 0
$remote = '/mnt/nas/etfuser/etf_workspace/outputs/trial'
function tar { $global:LASTEXITCODE = 0 }
function ssh {
    $global:LASTEXITCODE = 0
    if ($args[0] -eq '-G') { Write-Output 'user etfuser'; return }
    if ($args[-1] -notmatch "echo '([^']+)'") { throw 'Bad SSH payload' }
    $scriptBody = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($Matches[1]))
    if ($scriptBody -notmatch "echo '([^']+)'") { return } # sync
    if (!$scriptBody.Contains('MemoryHigh=3G -p MemoryMax=4G -p CPUQuota=400%')) { throw 'Missing caps' }
    $cmd = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String($Matches[1]))
    if (!$cmd.Contains('memory.json')) { throw 'Missing count check' }
    if ($cmd.Contains('alphaprobe-daily campaign')) {
        foreach ($flag in '--rounds 1','--planner file','--neutralize barra_ind','--require-positive-net-excess') {
            if (!$cmd.Contains($flag)) { throw "Missing $flag" }
        }
        $id = $global:rounds + 1
        if (!$cmd.Contains("mv '$remote/relay/response_$id.json.part'")) {
            Write-Output "PENDING_RELAY_PROMPT=$remote/relay/prompt_$id.json"
            Write-Output "PENDING_RELAY_RESPONSE=$remote/relay/response_$id.json"
            $global:LASTEXITCODE = 10
            return
        }
        $global:rounds++
    }
    Write-Output "CAMPAIGN_ROUNDS=$global:rounds"
}
function scp {
    $global:LASTEXITCODE = 0
    if ($args[-2] -like '*/prompt_*.json') {
        [IO.File]::WriteAllText($args[-1], '{"columns":{"ret_1d":"directional"}}')
    } elseif ($args[-1] -like '*/response_*.json.part') {
        $json = [IO.File]::ReadAllText($args[-2])
        if ((ConvertFrom-Json -InputObject $json).theme -ne 'ok') { throw 'Invalid upload' }
        $global:uploads++
    } elseif ($args[-2] -like '*/report.md' -or $args[-2] -like '*/summary.json') {
        $global:downloads++
    }
}
function codex.exe {
    $global:LASTEXITCODE = 0
    if ($env:OPENAI_API_KEY -or $args -notcontains 'read-only' -or $args -notcontains 'gpt-6.3-astra') {
        throw 'Incorrect local Codex setup'
    }
    $global:plans++
    $reply = 'invalid'
    if ($global:plans -gt 1) {
        $reply = 'Here is the answer {"theme":"ok","allowed_columns":["ret_1d"],"seed_expressions":[]}'
    }
    [IO.File]::WriteAllText($args[-2], $reply)
}
& .\tools\run_codex_campaign.ps1 -OutputName trial -Rounds 3
if ($global:rounds -ne 3 -or $global:plans -ne 3 -or $global:uploads -ne 2 -or
    $global:downloads -ne 2 -or $env:OPENAI_API_KEY -ne 'test-only') { throw 'Bridge assertion failed' }
""", encoding="ascii")
    result = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-NonInteractive", "-File", str(harness)],
                            cwd=tmp_path, capture_output=True, timeout=30)
    assert result.returncode == 0, (result.stdout, result.stderr)

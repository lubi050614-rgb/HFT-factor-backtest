$ErrorActionPreference='Stop'
$script=Join-Path $PSScriptRoot '../../ETFbacktest/tools/remote_run.ps1'
$runId='sparse_jbl_1222_v1'
$account=(((ssh -G etf-srv 2>$null) | Where-Object { $_ -match '^user ' } | Select-Object -First 1) -split ' ')[1]
if ($account -notmatch '^[a-zA-Z0-9_-]+$') { throw 'Check etf-srv account' }
$root="/home/$account/projects/ETFbacktest"
$repo="$root/.tmp_disk/$runId"
$out="/mnt/nas/$account/etf_workspace/outputs/$runId"
& $script -Action sync -RemoteRepo $repo
$code=Get-Content -Raw -Encoding UTF8 (Join-Path $PSScriptRoot 'experiment.py')
$code=$code.Replace('/mnt/nas/dingzy/etf_workspace/outputs/sparse_jbl_1222_v1',$out)
$buf=[System.IO.MemoryStream]::new()
$gz=[IO.Compression.GzipStream]::new($buf,[IO.Compression.CompressionMode]::Compress)
$bytes=[Text.Encoding]::UTF8.GetBytes($code)
$gz.Write($bytes,0,$bytes.Length)
$gz.Dispose()
$b64=[Convert]::ToBase64String($buf.ToArray())
$buf.Dispose()
$cmd="echo '$b64' | base64 -d | gzip -dc > experiment.py && $root/.venv/bin/python experiment.py"
& $script -Action run -RemoteRepo $repo -JobName $runId -Cmd $cmd
& $script -Action pull-report -RemotePath $out -LocalDest $PSScriptRoot

param([string]$Id='navdc_1222_e07a',[string[]]$Files=@('extract','score','disclosures','events','report'),[switch]$Sync,[switch]$Pull)
$ErrorActionPreference='Stop'
if($Id -notmatch '^[a-z0-9_]+$'){throw 'Invalid run ID'}
$script=Join-Path $PSScriptRoot '../../ETFbacktest/tools/remote_run.ps1'
$account=(((ssh -G etf-srv 2>$null) | Where-Object { $_ -match '^user ' } | Select-Object -First 1) -split ' ')[1]
if ($account -notmatch '^[a-zA-Z0-9_-]+$') { throw 'Check etf-srv account' }
$root="/home/$account/projects/ETFbacktest"
$repo="$root/.tmp_disk/$Id"
$out="/mnt/nas/$account/etf_workspace/outputs/$Id"
if($Sync){ & $script -Action sync -RemoteRepo $repo }
foreach($file in $Files){
    if($file -notmatch '^[a-z0-9_]+$'){throw 'Invalid filename'}
    if ($file -eq 'disclosures') {
        $install='mkdir -p temp && test -d pdfdeps/pymupdf || TMPDIR="$PWD/temp" '+$root+'/.venv/bin/python -m pip install --no-cache-dir --disable-pip-version-check --no-deps --target pdfdeps pymupdf==1.26.5'
        & $script -Action run -RemoteRepo $repo -JobName "$($Id)_pdf" -Cmd $install
    }
    $paths=@("$file.py")
    foreach ($path in $paths) {
        $leaf=Split-Path $path -Leaf
        $buf=[System.IO.MemoryStream]::new()
        $gz=[IO.Compression.GzipStream]::new($buf,[IO.Compression.CompressionMode]::Compress)
        $bytes=[IO.File]::ReadAllBytes((Join-Path $PSScriptRoot $path))
        $gz.Write($bytes,0,$bytes.Length)
        $gz.Dispose()
        $b64=[Convert]::ToBase64String($buf.ToArray())
        $buf.Dispose()
        for($i=0;$i -lt $b64.Length;$i+=6400) {
            $part=$b64.Substring($i,[Math]::Min(6400,$b64.Length-$i))
            $op=if($i -eq 0){'>'}else{'>>'}
            $cmd="echo '$part' $op $leaf.gz64"
            if ($i+6400 -ge $b64.Length) { $cmd+=" && base64 -d $leaf.gz64 | gzip -dc > $leaf" }
            & $script -Action run -RemoteRepo $repo -JobName "$($Id)_upload_$($file)_$i" -Cmd $cmd
        }
    }
    & $script -Action run -RemoteRepo $repo -JobName "$($Id)_$file" -Cmd "export OUT=$out; mkdir -p $out; $root/.venv/bin/python -u $file.py"
}
if($Pull){ & $script -Action pull-report -RemotePath $out -LocalDest $PSScriptRoot }

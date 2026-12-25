# Frames per second of the GPU metrics on another PC's GPU (written for the Radeon 780M), whole runs with decoding and downloading.
#   powershell -File check_amd_fps2.ps1 -Package <unpacked VideoMetricsLab v3.3> -FullSource <1080p> -FullTest <1080p> -UhdSource <4K HDR10> -UhdTest <4K HDR10>
# Two builds, one library: "before" is release/v3.4 at fdf4244b, "after" has the new low-memory rule and 3-SSIM without its conversion pass.
# About 5 minutes. Says whether the per-frame scores are identical, and how many of the runs were split for memory. Writes only below its own new folder in %TEMP% and removes it. Run it with -File: it sets variables of its process.
param([string]$Package, [string]$FullSource, [string]$FullTest, [string]$UhdSource, [string]$UhdTest, [string]$Gpu = 'radeon', [int]$Rounds = 3,
    [int]$FullLong = 1200, [int]$UhdLong = 264, [string]$Only = '.')  # (the long runs' frames: fewer where a clip is shorter; Only: a pattern for size and metrics)
$ErrorActionPreference = 'Stop'
foreach ($file in $Package, $FullSource, $FullTest, $UhdSource, $UhdTest) { if (-not (Test-Path -LiteralPath $file)) { throw "not found: $file" } }
$here = $PSScriptRoot
$tools = Join-Path (Split-Path $here) 'resources\tools'
$work = Join-Path $env:TEMP ('vml_gpu_' + [guid]::NewGuid().ToString('N').Substring(0, 8))
$apps = @{ before = (Join-Path $work 'before'); after = (Join-Path $work 'after') }  # one folder a build: nothing is copied while it is timed
$started = Get-Date
$decoding = @{}  # what the logs say of videos not decoded on the GPU
$program = @{ before = 'final'; after = 'after' }
$scores = @{}  # the last rows of each build, by pair, metrics and frames
$splits = @{}  # runs split for memory, by build and set
$pairs = [ordered]@{
    '4K'    = @{ Files = @($UhdSource, $UhdTest); Short = 24; Long = $UhdLong }
    '1080p' = @{ Files = @($FullSource, $FullTest); Short = 48; Long = $FullLong }
}

# Seconds of one run. Stops where frames are missing or the CPU took over, so that every figure is the GPU's.
function Measure-Run([string]$Build, [string]$Pair, [string]$Metrics, [int]$Frames) {
    $out = Join-Path $work ([guid]::NewGuid().ToString('N').Substring(0, 8))
    New-Item -ItemType Directory $out | Out-Null
    $files = $pairs[$Pair].Files
    $arguments = @('compare', $files[0], $files[1], '-m', $Metrics, '--gpu', $Gpu, '--structural-on', 'gpu', '--color', 'pq-bt2020', '--no-settings', '--no-cache',
        '--black-bars', 'none', '--bitrate-stats', 'off', '--frames', "0-$($Frames - 1)", '--frames-json', $out, '--log-file', "$out\run.log", '-q')
    if ($Pair -ne '4K') { $arguments = $arguments | Where-Object { $_ -notin '--color', 'pq-bt2020' } }  # (only for an HDR10 pair without tags)
    $watch = [Diagnostics.Stopwatch]::StartNew()
    & "$($apps[$Build])\VideoMetricsLab-cli.exe" $arguments | Out-Null
    $seconds = $watch.Elapsed.TotalSeconds
    if ($LASTEXITCODE -ne 0) { throw "$Build $Pair $Metrics ended with code $LASTEXITCODE`n$(Get-Content "$out\run.log" -Tail 12 | Out-String)" }
    $moved = @(Select-String -LiteralPath "$out\run.log" -Pattern 'calculated on the CPU: |the pass is made again|running it again alone|Structural Vulkan failed|the GPU did not start|are made again')
    if ($moved) { throw "$Build $Pair ${Metrics}: not all on the GPU: $($moved[0].Line)" }
    foreach ($line in Select-String -LiteralPath "$out\run.log" -Pattern 'decoded on the CPU|decoded in software|decoded by FFmpeg') {
        if ($line.Line -notmatch 'ProRes|other H.264 on it') { $script:decoding["$Build $Pair ${Metrics}: $($line.Line)"] = 1 }  # (those two tell what the PC can do, not what this run did)
    }
    $json = [IO.File]::ReadAllText((Get-ChildItem $out -Filter *.json | Select-Object -First 1).FullName) | ConvertFrom-Json
    if (@($json.rows).Count -ne $Frames) { throw "$Build $Pair ${Metrics}: $(@($json.rows).Count) frames scored, not $Frames" }
    $scores["$Build $Pair $Metrics $Frames"] = $json.rows | ConvertTo-Json -Depth 9 -Compress
    $memory = if (Select-String -LiteralPath "$out\run.log" -Pattern 'scoring the metrics in two passes' -Quiet) { 'split for memory' }
        elseif (Select-String -LiteralPath "$out\run.log" -Pattern 'the pass goes on, as its metrics apart' -Quiet) { 'went on with little memory' }
        else { 'memory enough' }
    $splits["$Build $Pair $Metrics $memory"]++
    $ended = Get-Date
    Write-Host ('  {0:HH:mm:ss.f} to {1:HH:mm:ss.f}  {2,-6} {3,-5} {4,-26} {5,4} frames  {6,6:n2} s  {7}' -f $ended.AddSeconds(-$seconds), $ended, $Build, $Pair, $Metrics, $Frames, $seconds, $memory)
    Remove-Item -Recurse -Force -LiteralPath $out
    $seconds
}

function Get-Median($Values) { $sorted = @($Values | Sort-Object); ($sorted[[int][math]::Floor(($sorted.Count - 1) / 2)] + $sorted[[int][math]::Floor($sorted.Count / 2)]) / 2 }

# Frames per second without the start: the frames a long run has more, by the seconds it takes longer.
function Measure-Rates([string]$Title, [string]$Pair, [string]$Metrics, [string[]]$Builds) {
    if ("$Pair $Title" -notmatch $Only) { return }
    $short, $long = $pairs[$Pair].Short, $pairs[$Pair].Long
    $few = @{}; $many = @{}
    foreach ($build in $Builds) { Measure-Run $build $Pair $Metrics $short | Out-Null; $few[$build] = @(); $many[$build] = @() }  # warm up
    for ($round = 0; $round -lt $Rounds; $round++) {
        $turn = @(if ($round % 2) { $Builds[($Builds.Count - 1)..0] } else { $Builds })
        foreach ($build in $turn) {
            $few[$build] += Measure-Run $build $Pair $Metrics $short
            $many[$build] += Measure-Run $build $Pair $Metrics $long
        }
    }
    foreach ($build in $Builds) {
        $rate = ($long - $short) / ((Get-Median $many[$build]) - (Get-Median $few[$build]))
        '{0,-6} {1,-28} {2,-7} {3,7:n1} fps   seconds, {4} frames: {5}; {6} frames: {7}' -f $Pair, $Title, $build, $rate,
            $short, (($few[$build] | ForEach-Object { '{0:n2}' -f $_ }) -join ' '), $long, (($many[$build] | ForEach-Object { '{0:n2}' -f $_ }) -join ' ')
        $memory = foreach ($did in 'split for memory', 'went on with little memory', 'memory enough') { "$did $([int]$splits["$build $Pair $Metrics $did"])" }
        "       of $(2 * $Rounds + 1) runs: $($memory -join ', ')"
    }
    $same = $scores["$($Builds[0]) $Pair $Metrics $long"] -ceq $scores["$($Builds[1]) $Pair $Metrics $long"]
    "       per-frame scores: $(if ($same) { 'identical' } else { 'DIFFERENT' })"
}

try {
    New-Item -ItemType Directory $work | Out-Null
    foreach ($build in 'before', 'after') {
        $app = $apps[$build]
        Copy-Item -Recurse -LiteralPath $Package $app
        foreach ($folder in 'ffmpeg', 'libvmaf', 'vmaf_vulkan') { Copy-Item "$tools\$folder\*" "$app\resources\tools\$folder" -Recurse -Force }
        Copy-Item "$here\native\*.dll" "$app\resources\native" -Force
        Copy-Item "$here\dll\final.dll" "$app\resources\tools\vmaf_vulkan\vmaf_vulkan.dll" -Force
        Copy-Item "$here\vml-cli-$($program[$build]).exe" "$app\VideoMetricsLab-cli.exe" -Force
    }
    $env:VML_HOME = Join-Path $work 'home'
    New-Item -ItemType Directory $env:VML_HOME | Out-Null
    "GPUs: $((Get-CimInstance Win32_VideoController | ForEach-Object { "$($_.Name) $($_.DriverVersion)" }) -join '; '); mains power (2 = yes): $((Get-CimInstance Win32_Battery).BatteryStatus)"

    Measure-Rates 'PSNR+SSIM+XPSNR+PSNR-HVS-M' '4K' 'psnr,ssim,xpsnr,psnr_hvs' @('before', 'after')
    Measure-Rates 'VMAF+PSNR+SSIM+XPSNR' '4K' 'vmaf,psnr,ssim,xpsnr' @('before', 'after')
    Measure-Run 'after' '4K' '3ssim' 8 | Out-Null  # the changed program's first run, alone
    Start-Sleep -Seconds 4
    if (Get-WinEvent -FilterHashtable @{ LogName = 'System'; StartTime = $started; Id = 153, 4101 } -ErrorAction SilentlyContinue) { throw 'the display driver was reset: stopped' }
    Measure-Rates '3-SSIM' '4K' '3ssim' @('before', 'after')
    Measure-Rates '3-SSIM' '1080p' '3ssim' @('before', 'after')
    'Videos not decoded on the GPU: ' + $(if ($decoding.Count) { ($decoding.Keys | Sort-Object) -join "`n  " } else { 'none' })
    $resets = @(Get-WinEvent -FilterHashtable @{ LogName = 'System'; StartTime = $started; Id = 153, 4101 } -ErrorAction SilentlyContinue)
    "done in $([int]((Get-Date) - $started).TotalSeconds) s; display-driver resets: $($resets.Count)"
} finally {
    Remove-Item -Recurse -Force -LiteralPath $work -ErrorAction SilentlyContinue
}

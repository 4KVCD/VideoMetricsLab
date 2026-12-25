# Last check on the Radeon 780M: the published vmaf_vulkan.dll (v34) against the final one.
#   powershell -File check_amd3.ps1 -Package <unpacked VideoMetricsLab v3.3> -FullSource <1080p> -FullTest <1080p> -UhdSource <4K> -UhdTest <4K>
# About 2 minutes. Writes only below its own new folder in %TEMP% and removes it. Run it with -File: it sets variables of its process.
# After each changed program's first run it looks for a display-driver reset in the System log and stops if there is one.
param([string]$Package, [string]$FullSource, [string]$FullTest, [string]$UhdSource, [string]$UhdTest, [string]$Gpu = 'radeon', [int]$Rounds = 3)
$ErrorActionPreference = 'Stop'
foreach ($file in $Package, $FullSource, $FullTest, $UhdSource, $UhdTest) { if (-not (Test-Path -LiteralPath $file)) { throw "not found: $file" } }
$here = $PSScriptRoot
$tools = Join-Path (Split-Path $here) 'resources\tools'
$work = Join-Path $env:TEMP ('vml_gpu_' + [guid]::NewGuid().ToString('N').Substring(0, 8))
$app = Join-Path $work 'app'
$started = Get-Date
$pairs = [ordered]@{ '4K' = @($UhdSource, $UhdTest); '1080p' = @($FullSource, $FullTest) }

function Copy-Free([string]$From, [string]$To) {  # (Windows holds a file for a moment after the process that used it)
    for ($try = 0; ; $try++) {
        try { Copy-Item -LiteralPath $From $To -Force; return } catch { if ($try -ge 25) { throw }; Start-Sleep -Milliseconds 200 }
    }
}

# One run with a build of vmaf_vulkan.dll (v34, final).
function Invoke-Vml([string]$Build, [string]$Pair, [string]$Metrics, [int]$Frames, [string]$On = 'gpu', [string]$Lanes = '', [string]$Program = 'final') {
    Copy-Free "$here\dll\$Build.dll" "$app\resources\tools\vmaf_vulkan\vmaf_vulkan.dll"
    $out = Join-Path $work ([guid]::NewGuid().ToString('N').Substring(0, 8))
    New-Item -ItemType Directory $out | Out-Null
    $env:VV_SUBGROUP = if ($Lanes) { $Lanes } else { $null }
    $env:VV_GPU_TIME = "$out\time.txt"
    $where = if ($On -eq 'cpu') { @('--cpu') } else { @('--gpu', $Gpu) }
    $arguments = @('compare', $pairs[$Pair][0], $pairs[$Pair][1], '-m', $Metrics) + $where + @('--no-settings', '--no-cache', '--black-bars', 'none',
        '--bitrate-stats', 'off', '--frames', "0-$($Frames - 1)", '--frames-json', $out, '--log-file', "$out\run.log", '-q')
    $watch = [Diagnostics.Stopwatch]::StartNew()
    & "$app\VideoMetricsLab-cli-$Program.exe" $arguments | Out-Null
    $seconds = $watch.Elapsed.TotalSeconds
    if ($LASTEXITCODE -ne 0) { throw "$Build $Pair $Metrics ended with code $LASTEXITCODE`n$(Get-Content "$out\run.log" -Tail 12 | Out-String)" }
    $moved = @(Select-String -LiteralPath "$out\run.log" -Pattern 'calculated on the CPU: |the pass is made again|running it again alone').Count
    $json = [IO.File]::ReadAllText((Get-ChildItem $out -Filter *.json | Select-Object -First 1).FullName) | ConvertFrom-Json
    $times = [ordered]@{}
    if (Test-Path "$out\time.txt") {
        $section = $false
        foreach ($line in Get-Content "$out\time.txt") {
            if ($line -match '^\d+x\d+ (\d+) pairs: ([\d.]+) ms a pair on the GPU, ([\d.]+) ms') { $section = [int]$Matches[1] -ge $Frames; if ($section) { $times['whole pair'] = [double]$Matches[2]; $times['pace'] = [double]$Matches[3] } }
            elseif ($section -and $line -match '^ +([\d.]+) ms  (.+)$') { $times[$Matches[2]] = [double]$Matches[1] }
        }
    }
    Remove-Item -Recurse -Force -LiteralPath $out
    [pscustomobject]@{ Seconds = $seconds; Rows = ($json.rows | ConvertTo-Json -Compress -Depth 4); Count = @($json.rows).Count; Times = $times; Moved = $moved }
}

function Stop-AtReset([string]$After) {
    Start-Sleep -Milliseconds 700
    $events = @(Get-WinEvent -FilterHashtable @{ LogName = 'System'; StartTime = $started } -ErrorAction SilentlyContinue |
        Where-Object { $_.Id -in 153, 4101 -or $_.ProviderName -match 'Display|amdkmdag|amdwddmg' })
    if ($events) { throw "STOP after ${After}: $($events[0].TimeCreated) $($events[0].ProviderName) $($events[0].Id) $($events[0].Message)" }
}

function Get-Median($Values) { $sorted = @($Values | Sort-Object); ($sorted[[int][math]::Floor(($sorted.Count - 1) / 2)] + $sorted[[int][math]::Floor($sorted.Count / 2)]) / 2 }

# GPU milliseconds a pair, pass by pass. Cases: name, build, lanes.
function Measure-GpuTime([string]$Metrics, $Cases) {
    foreach ($pair in $pairs.Keys) {
        $all = @{}; $rows = @{}
        for ($round = 0; $round -lt $Rounds; $round++) {
            $turn = @(if ($round % 2) { $Cases[($Cases.Count - 1)..0] } else { $Cases })
            foreach ($case in $turn) {
                $run = Invoke-Vml $case[1] $pair $Metrics 48 'gpu' $case[2]
                $rows[$case[0]] = $run.Rows
                foreach ($name in $run.Times.Keys) { $all["$($case[0])|$name"] = @($all["$($case[0])|$name"] | Where-Object { $null -ne $_ }) + $run.Times[$name] }
            }
        }
        "$pair $Metrics, GPU ms a pair, median of $Rounds (all)"
        foreach ($case in $Cases) {
            $parts = foreach ($key in ($all.Keys | Where-Object { $_ -like "$($case[0])|*" -and $_ -notlike '*|pace' } | Sort-Object { - (Get-Median $all[$_]) })) {
                if ((Get-Median $all[$key]) -ge 0.02) { "$($key.Split('|')[1]) $((Get-Median $all[$key]).ToString('0.000')) ($(($all[$key] | ForEach-Object { $_.ToString('0.000') }) -join ' '))" }
            }
            "  $($case[0]) [same digits as $($Cases[0][0]): $($rows[$case[0]] -ceq $rows[$Cases[0][0]])]: $($parts -join '; ')"
        }
    }
}

try {
    New-Item -ItemType Directory $work | Out-Null
    Copy-Item -Recurse -LiteralPath $Package $app
    foreach ($folder in 'ffmpeg', 'libvmaf', 'vmaf_vulkan') { Copy-Item "$tools\$folder\*" "$app\resources\tools\$folder" -Recurse -Force }
    Copy-Item "$here\native\*.dll" "$app\resources\native" -Force
    Copy-Item "$here\vml-cli-final.exe" "$app\VideoMetricsLab-cli-final.exe" -Force
    $env:VML_HOME = Join-Path $work 'home'
    New-Item -ItemType Directory $env:VML_HOME | Out-Null
    "GPUs: $((Get-CimInstance Win32_VideoController | ForEach-Object { "$($_.Name) $($_.DriverVersion)" }) -join '; ')"

    $env:VV_GPU_TIME_PASSES = '0'  # the passes run beside each other, as in the app
    '--- 1. first runs of the final library, 8 frames, each alone'
    foreach ($pair in '1080p', '4K') { foreach ($metrics in 'psnr,psnr_yuv,xpsnr', 'psnr_hvs') { Invoke-Vml 'final' $pair $metrics 8 | Out-Null; Stop-AtReset "$metrics $pair" } }
    '  no reset'

    '--- 2. scores'
    foreach ($pair in $pairs.Keys) {
        $onGpu = Invoke-Vml 'final' $pair 'psnr,psnr_yuv,xpsnr' 48
        $onCpu = Invoke-Vml 'final' $pair 'psnr,psnr_yuv,xpsnr' 48 'cpu'
        "  $pair, $($onGpu.Count) frames: PSNR and PSNR YUV beside XPSNR equal the CPU's: $($onGpu.Rows -ceq $onCpu.Rows); the GPU did it: $($onGpu.Times.Contains('whole pair'))"
        $others = 'vmaf,vmaf_v1,ms_ssim,cambi,ciede2000,psnr_yuv,ssim_yuv'
        $before = Invoke-Vml 'v34' $pair $others 48
        $after = Invoke-Vml 'final' $pair $others 48
        "  $pair, the other metrics, $($before.Count) and $($after.Count) frames, published against final: same digits $($before.Rows -ceq $after.Rows); the GPU did it: $($before.Times.Contains('whole pair')) $($after.Times.Contains('whole pair')); moved to the CPU: $($before.Moved) $($after.Moved)"
    }
    Stop-AtReset 'the scores'

    '--- 3. GPU time, published against final library: the passes beside each other, then one at a time'
    Measure-GpuTime 'psnr,xpsnr' @(@('published', 'v34', ''), @('final', 'final', ''))
    $env:VV_GPU_TIME_PASSES = $null
    Measure-GpuTime 'psnr,ssim,xpsnr,psnr_hvs' @(@('published', 'v34', ''), @('final', 'final', ''))
    Stop-AtReset 'the GPU times'
    "done in $([int]((Get-Date) - $started).TotalSeconds) s; no display-driver reset"
} finally {
    Remove-Item -Recurse -Force -LiteralPath $work -ErrorAction SilentlyContinue
}

# Second check on the Radeon 780M: XPSNR without its frame copy, PSNR-HVS-M with 32 blocks a workgroup, two frames downloaded at once.
#   powershell -File check_amd2.ps1 -Package <unpacked VideoMetricsLab v3.3> -FullSource <1080p> -FullTest <1080p> -UhdSource <4K> -UhdTest <4K>
# About 5 minutes. Writes only below its own new folder in %TEMP% and removes it. Run it with -File: it sets variables of its process.
# After each changed program's first run it looks for a display-driver reset in the System log and stops if there is one.
param([string]$Package, [string]$FullSource, [string]$FullTest, [string]$UhdSource, [string]$UhdTest, [string]$Gpu = 'radeon', [int]$Rounds = 3, [int]$Repeats = 10)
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

# One run with a build of vmaf_vulkan.dll (old, new, b32) and a program (both: two downloads at once; seq: one after the other).
function Invoke-Vml([string]$Build, [string]$Pair, [string]$Metrics, [int]$Frames, [string]$On = 'gpu', [string]$Lanes = '', [string]$Program = 'both') {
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
    [pscustomobject]@{ Seconds = $seconds; Rows = ($json.rows | ConvertTo-Json -Compress -Depth 4); Count = @($json.rows).Count; Times = $times }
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
    foreach ($program in 'both', 'seq') { Copy-Item "$here\vml-cli-$program.exe" "$app\VideoMetricsLab-cli-$program.exe" -Force }
    $env:VML_HOME = Join-Path $work 'home'
    New-Item -ItemType Directory $env:VML_HOME | Out-Null
    "GPUs: $((Get-CimInstance Win32_VideoController | ForEach-Object { "$($_.Name) $($_.DriverVersion)" }) -join '; ')"

    '--- 1. first runs, 8 frames, each alone'
    foreach ($pair in '1080p', '4K') { Invoke-Vml 'new' $pair 'xpsnr' 8 | Out-Null; Stop-AtReset "XPSNR $pair" }
    foreach ($pair in '1080p', '4K') {
        Invoke-Vml 'b32' $pair 'psnr_hvs' 8 | Out-Null; Stop-AtReset "PSNR-HVS-M with 32 blocks $pair"
        Invoke-Vml 'new' $pair 'xpsnr' 8 'gpu' 'xpsnr_8=32,xpsnr_16=32' | Out-Null; Stop-AtReset "XPSNR in 32 lanes $pair"
    }
    '  no reset'

    '--- 2. scores'
    foreach ($pair in $pairs.Keys) {
        $onGpu = Invoke-Vml 'new' $pair 'psnr,xpsnr' 48
        $onCpu = Invoke-Vml 'new' $pair 'psnr,xpsnr' 48 'cpu'
        "  $pair, $($onGpu.Count) frames: the new XPSNR and PSNR equal the CPU's: $($onGpu.Rows -ceq $onCpu.Rows); the GPU did it: $($onGpu.Times.Contains('whole pair'))"
    }
    $first = Invoke-Vml 'new' '1080p' 'psnr_yuv' 300
    $same = 0; for ($i = 0; $i -lt $Repeats; $i++) { if ((Invoke-Vml 'new' '1080p' 'psnr_yuv' 300).Rows -ceq $first.Rows) { $same++ } }
    $sequential = Invoke-Vml 'new' '1080p' 'psnr_yuv' 300 'gpu' '' 'seq'
    "  two downloads at once, 1080p, $($first.Count) frames: $same of $Repeats runs alike; as one after the other: $($first.Rows -ceq $sequential.Rows)"
    Stop-AtReset 'the scores'

    '--- 3. GPU time'
    Measure-GpuTime 'psnr,xpsnr' @(@('old', 'old', ''), @('new', 'new', ''), @('new, 32 lanes', 'new', 'xpsnr_8=32,xpsnr_16=32'))
    Measure-GpuTime 'psnr_hvs' @(@('4 blocks', 'new', ''), @('32 blocks', 'b32', ''))

    Stop-AtReset 'the GPU times'
    $env:VV_GPU_TIME_PASSES = '0'  # from here on the passes run beside each other, as in the app; only the pace is taken

    '--- 4. two downloads at once, 4K, ms a pair from the first pair to the last (decoding, downloads and scoring together)'
    foreach ($metrics in 'psnr_yuv', 'psnr,xpsnr') {
        $rates = @{ both = @(); seq = @() }
        for ($round = 0; $round -lt 2 * $Rounds; $round++) {
            foreach ($program in $(if ($round % 2) { 'both', 'seq' } else { 'seq', 'both' })) {
                $pace = (Invoke-Vml 'new' '4K' $metrics 144 'gpu' '' $program).Times['pace']
                if ($null -eq $pace) { throw "no pace in the time file: $metrics $program" }
                $rates[$program] += $pace
            }
        }
        foreach ($program in 'seq', 'both') {
            '  {0,-12} {1,-5} median {2,7:n3} ms   rounds {3}' -f $metrics, $program, (Get-Median $rates[$program]), (($rates[$program] | ForEach-Object { '{0:n3}' -f $_ }) -join ' ')
        }
    }
    Stop-AtReset 'the timings'
    "done in $([int]((Get-Date) - $started).TotalSeconds) s; no display-driver reset"
} finally {
    Remove-Item -Recurse -Force -LiteralPath $work -ErrorAction SilentlyContinue
}

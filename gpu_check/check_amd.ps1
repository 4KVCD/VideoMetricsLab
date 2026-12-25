# The GPU metrics of release/v3.4 on another PC's GPU (written for the Radeon 780M): are the scores right, and which program is quickest?
#   powershell -File check_amd.ps1 -Package <unpacked VideoMetricsLab v3.3> -FullSource <1080p> -FullTest <1080p> -UhdSource <4K HDR10> -UhdTest <4K HDR10>
# About 10 minutes. Writes only below its own new folder in %TEMP% and removes it, but for the results' text. Run it with -File: it sets variables
# of its process. After each program's first run it looks for a display-driver reset in the System log and stops if there is one.
param([string]$Package, [string]$FullSource, [string]$FullTest, [string]$UhdSource, [string]$UhdTest, [string]$Gpu = 'radeon', [int]$Rounds = 3)
$ErrorActionPreference = 'Stop'
foreach ($file in $Package, $FullSource, $FullTest, $UhdSource, $UhdTest) { if (-not (Test-Path -LiteralPath $file)) { throw "not found: $file" } }
$here = $PSScriptRoot
$tools = Join-Path (Split-Path $here) 'resources\tools'
$work = Join-Path $env:TEMP ('vml_gpu_' + [guid]::NewGuid().ToString('N').Substring(0, 8))
$app = Join-Path $work 'app'
$started = Get-Date
$full = @($FullSource, $FullTest)
$uhd = @($UhdSource, $UhdTest)
$libraryMetrics = 'vmaf,psnr,ssim,xpsnr,psnr_yuv,ssim_yuv,psnr_hvs'  # vmaf_vulkan.dll's
$hdrMetrics = 'hdr_psnr,hdr_ssim,hdr_ms_ssim'                        # the app's own, as 3-SSIM
$asPq = @('--color', 'pq-bt2020')                                    # for an HDR10 pair without tags; tags win
$ways = 'plain', 'ask32', '64'                                       # how 3-SSIM's program adds up; plain is release/v3.4's on this GPU

# One run. Way: VML_STRUCTURAL_LANES, or VV_SUBGROUP for PSNR-HVS-M. Gives seconds, rows by metric name and the log's lines on the scoring.
function Invoke-Vml([string]$Name, $Pair, [string]$Metrics, [int]$Frames, [string]$On = 'gpu', [string]$Way = '', [string[]]$More = @()) {
    $env:VML_STRUCTURAL_LANES = $null; $env:VV_SUBGROUP = $null
    if ($Way -like '*=*') { $env:VV_SUBGROUP = $Way } elseif ($Way) { $env:VML_STRUCTURAL_LANES = $Way }
    $out = Join-Path $work ($Name -replace '[^\w]', '_')
    New-Item -ItemType Directory -Force $out | Out-Null
    $log = Join-Path $out 'run.log'
    $where = if ($On -eq 'cpu') { @('--cpu') } else { @('--structural-on', 'gpu', '--gpu', $Gpu) }
    $arguments = @('compare', $Pair[0], $Pair[1], '-m', $Metrics) + $where + $More + @('--no-settings', '--no-cache', '--black-bars', 'none',
        '--bitrate-stats', 'off', '--frames', "0-$($Frames - 1)", '--frames-json', $out, '--log-file', $log, '-q')
    $watch = [Diagnostics.Stopwatch]::StartNew()
    & "$app\VideoMetricsLab-cli.exe" $arguments | Out-Null
    $seconds = $watch.Elapsed.TotalSeconds
    if ($LASTEXITCODE -ne 0) { throw "$Name ended with code $LASTEXITCODE`n$(Get-Content $log -Tail 12 | Out-String)" }
    $json = Get-ChildItem $out -Filter *.json | Select-Object -First 1
    [pscustomobject]@{ Seconds = $seconds; Text = [IO.File]::ReadAllText($json.FullName); Log = Get-Content $log }
}

function Get-Rows($Run) {
    $json = $Run.Text | ConvertFrom-Json
    $names = $json.PSObject.Properties | Where-Object { $_.Value -is [array] -and $_.Value.Count -eq $json.rows[0].Count -and $_.Value[0] -is [string] } |
        Select-Object -First 1 -ExpandProperty Value
    @{ Names = $names; Rows = $json.rows }
}

# Largest difference of a frame, metric by metric.
function Show-Differences([string]$Title, $One, $Other) {
    $a = Get-Rows $One; $b = Get-Rows $Other
    $parts = for ($i = 2; $i -lt $a.Names.Count; $i++) {
        $most = -1.0; $missing = 0
        for ($r = 0; $r -lt $a.Rows.Count; $r++) {
            $x = $a.Rows[$r][$i]; $y = $b.Rows[$r][$i]
            if ($null -eq $x -and $null -eq $y) { continue }
            if ($null -eq $x -or $null -eq $y) { $missing++; continue }
            $most = [Math]::Max($most, [Math]::Abs($x - $y))
        }
        if ($most -ge 0 -or $missing) { '{0} {1:g3}{2}' -f $a.Names[$i], $most, $(if ($missing) { " ($missing frames only on one side)" }) }
    }
    "$Title ($($a.Rows.Count) and $($b.Rows.Count) frames): $($parts -join ', ')"
}

function Test-SameRows($One, $Other) { ((Get-Rows $One).Rows | ConvertTo-Json -Compress -Depth 4) -ceq ((Get-Rows $Other).Rows | ConvertTo-Json -Compress -Depth 4) }

function Show-Scoring($Run) {
    $Run.Log | Where-Object { $_ -match 'Structural Vulkan scoring|retrying|fall|fail|refus|unsupported|on the CPU' -and $_ -notmatch 'ProRes' } | Select-Object -First 6 | ForEach-Object { "    log: $($_.Substring(0, [Math]::Min(260, $_.Length)))" }
}

function Stop-AtReset([string]$After) {
    Start-Sleep -Milliseconds 700
    $events = @(Get-WinEvent -FilterHashtable @{ LogName = 'System'; StartTime = $started } -ErrorAction SilentlyContinue |
        Where-Object { $_.Id -in 153, 4101 -or $_.ProviderName -match 'Display|amdkmdag|amdwddmg' })
    if ($events) { throw "STOP after ${After}: $($events[0].TimeCreated) $($events[0].ProviderName) $($events[0].Id) $($events[0].Message)" }
}

# Frames per second without the start: the frames a long run has more, by the seconds it takes longer.
function Measure-Rates([string]$Title, [string]$Metrics, $Cases, [int]$Short, [int]$Long, [int]$Times, [string[]]$More = @()) {
    $rates = @{}; foreach ($case in $Cases) { $rates[$case[0]] = @() }
    for ($round = 0; $round -lt $Times; $round++) {
        $turn = @(if ($round % 2) { $Cases[($Cases.Count - 1)..0] } else { $Cases })  # @(): one case stays a list of one
        foreach ($case in $turn) {
            $few = Invoke-Vml "$Title $($case[0]) $round few" $uhd $Metrics $Short $case[1] $case[2] $More
            $many = Invoke-Vml "$Title $($case[0]) $round many" $uhd $Metrics $Long $case[1] $case[2] $More
            $rates[$case[0]] += ($Long - $Short) / ($many.Seconds - $few.Seconds)
        }
    }
    foreach ($case in $Cases) {
        $sorted = @($rates[$case[0]] | Sort-Object)
        '{0,-34} {1,-8} median {2,7:n2} fps   rounds {3}' -f $Title, $case[0], $sorted[[int][math]::Floor($sorted.Count / 2)], (($rates[$case[0]] | ForEach-Object { '{0:n2}' -f $_ }) -join ' ')
    }
}

try {
    New-Item -ItemType Directory $work | Out-Null
    Copy-Item -Recurse -LiteralPath $Package $app
    foreach ($folder in 'ffmpeg', 'libvmaf', 'vmaf_vulkan') { Copy-Item "$tools\$folder\*" "$app\resources\tools\$folder" -Recurse -Force }
    Copy-Item "$here\native\*.dll" "$app\resources\native" -Force
    Copy-Item "$here\vml-cli.exe" "$app\VideoMetricsLab-cli.exe" -Force
    $env:VML_HOME = Join-Path $work 'home'
    New-Item -ItemType Directory $env:VML_HOME | Out-Null
    "GPUs: $((Get-CimInstance Win32_VideoController | ForEach-Object { "$($_.Name) $($_.DriverVersion)" }) -join '; ')"

    '--- 1. first runs, 8 frames, each alone'
    foreach ($way in $ways) {
        $run = Invoke-Vml "first 3ssim $way" $full '3ssim' 8 'gpu' $way
        "  3-SSIM ${way}:"; Show-Scoring $run; Stop-AtReset "3-SSIM $way"
    }
    $run = Invoke-Vml 'first 3ssim default' $full '3ssim' 8
    '  3-SSIM as the app chooses by itself (asked for 32 = the driver takes another number):'; Show-Scoring $run
    $run = Invoke-Vml 'first hdr' $uhd $hdrMetrics 8 'gpu' 'ask32' $asPq
    '  HDR metrics:'; Show-Scoring $run; Stop-AtReset 'the HDR metrics'
    $run = Invoke-Vml 'first library' $full $libraryMetrics 8
    '  VMAF, PSNR, SSIM, XPSNR, PSNR-HVS-M:'; Show-Scoring $run; Stop-AtReset 'the library''s metrics'

    '--- 2. scores: largest difference of a frame'
    foreach ($size in @('1080p', $full), @('4K', $uhd)) {
        $name, $pair = $size
        $frames = if ($name -eq '4K') { 24 } else { 60 }
        $onGpu = Invoke-Vml "scores $name gpu" $pair $libraryMetrics $frames
        Show-Scoring $onGpu
        Show-Differences "$name library's, GPU against CPU" $onGpu (Invoke-Vml "scores $name cpu" $pair $libraryMetrics $frames 'cpu')
        "$name PSNR-HVS-M asked for 32 lanes, same digits: " + (Test-SameRows (Invoke-Vml "scores $name hvs" $pair 'psnr_hvs' $frames) (Invoke-Vml "scores $name hvs32" $pair 'psnr_hvs' $frames 'gpu' 'psnr_hvs_8=32,psnr_hvs_16=32'))
        foreach ($set in @('3-SSIM', '3ssim', @()), @('HDR metrics', $hdrMetrics, $asPq)) {
            if ($name -eq '1080p' -and $set[0] -eq 'HDR metrics') { continue }  # they take HDR videos only: the 4K pair
            $runs = @{}; foreach ($way in $ways) { $runs[$way] = Invoke-Vml "scores $name $($set[0]) $way" $pair $set[1] $frames 'gpu' $way $set[2] }
            Show-Differences "$name $($set[0]), GPU against CPU" $runs['plain'] (Invoke-Vml "scores $name $($set[0]) cpu" $pair $set[1] $frames 'cpu' '' $set[2])
            "$name $($set[0]), same digits as plain: 32 lanes asked for $(Test-SameRows $runs['plain'] $runs['ask32']), 64 lanes $(Test-SameRows $runs['plain'] $runs['64'])"
        }
    }
    Stop-AtReset 'the scores'

    '--- 3. speed, 4K, frames per second without the start'
    $lanes = @(@('default', 'gpu', ''), @('plain', 'gpu', 'plain'), @('ask32', 'gpu', 'ask32'), @('64', 'gpu', '64'))
    Measure-Rates '3-SSIM' '3ssim' $lanes 24 144 $Rounds
    Measure-Rates 'HDR PSNR + SSIM + MS-SSIM' $hdrMetrics $lanes 24 144 $Rounds $asPq
    Measure-Rates 'PSNR-HVS-M' 'psnr_hvs' @(@('default', 'gpu', ''), @('32 lanes', 'gpu', 'psnr_hvs_8=32,psnr_hvs_16=32')) 24 144 $Rounds
    $both = @(@('GPU', 'gpu', ''), @('CPU', 'cpu', ''))
    Measure-Rates 'VMAF + PSNR + SSIM + XPSNR' 'vmaf,psnr,ssim,xpsnr' $both 12 60 1
    foreach ($one in @('PSNR-HVS-M', 'psnr_hvs', @()), @('3-SSIM', '3ssim', @()), @('HDR PSNR + SSIM + MS-SSIM', $hdrMetrics, $asPq)) {
        Measure-Rates $one[0] $one[1] @(, @('CPU', 'cpu', '')) 12 60 1 $one[2]
    }
    Stop-AtReset 'the timings'
    "done in $([int]((Get-Date) - $started).TotalSeconds) s; no display-driver reset"
} finally {
    Remove-Item -Recurse -Force -LiteralPath $work -ErrorAction SilentlyContinue
}

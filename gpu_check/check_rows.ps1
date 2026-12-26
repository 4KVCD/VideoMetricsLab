# 12-bit VMAF with ADM on the GPU against the build before it, which had ADM on the CPU for a Radeon: same scores, how much faster.
#   powershell -NoProfile -ExecutionPolicy Bypass -File check_rows.ps1 -Package <unpacked VideoMetricsLab v3.3> -Source <1080p> -Test <1080p>
# About 3 minutes. Writes only below its own new folder in %TEMP% and removes it.
param([string]$Package, [string]$Source, [string]$Test, [string]$Gpu = 'radeon', [int]$Frames = 480, [int]$Rounds = 3)
$ErrorActionPreference = 'Stop'
foreach ($file in $Package, $Source, $Test) { if (-not (Test-Path -LiteralPath $file)) { throw "not found: $file" } }
$here = $PSScriptRoot
$tools = Join-Path (Split-Path $here) 'resources\tools'
$work = Join-Path $env:TEMP ('vml_12bit_' + [guid]::NewGuid().ToString('N').Substring(0, 8))
$started = Get-Date

function New-App([string]$Name, [string]$Binaries) {
    $app = Join-Path $work $Name
    Copy-Item -Recurse -LiteralPath $Package $app
    foreach ($folder in 'ffmpeg', 'libvmaf', 'vmaf_vulkan') { Copy-Item "$tools\$folder\*" "$app\resources\tools\$folder" -Recurse -Force }
    foreach ($folder in 'libvmaf', 'vmaf_vulkan') {
        if (Test-Path "$Binaries\$folder") { Copy-Item "$Binaries\$folder\*" "$app\resources\tools\$folder" -Force }
    }
    Copy-Item "$Binaries\native\*.dll" "$app\resources\native" -Force
    Copy-Item "$Binaries\vml-cli.exe" "$app\VideoMetricsLab-cli.exe" -Force
}

# One run: its per-frame scores as text, its pace, its processor time and what the log says of the GPU and the decoders.
function Get-Run([string]$App, [string]$Reference, [string]$Metrics, [string[]]$More = @('--gpu', $Gpu)) {
    $id = [guid]::NewGuid().ToString('N').Substring(0, 8)
    $log = Join-Path $work "$id.log"
    $json = Join-Path $work $id
    $arguments = @('compare', "`"$Reference`"", "`"$Test`"", '-m', $Metrics) + $More + @('--no-settings', '--no-cache', '--black-bars', 'none',
        '--bitrate-stats', 'off', '--frames', "0-$($Frames - 1)", '--frames-json', "`"$json`"", '--log-file', "`"$log`"", '-q')
    $watch = [Diagnostics.Stopwatch]::StartNew()
    $process = Start-Process -FilePath "$work\$App\VideoMetricsLab-cli.exe" -ArgumentList $arguments -NoNewWindow -PassThru -RedirectStandardOutput "$log.out"
    $null = $process.Handle  # Keeps the exit code readable.
    $process.WaitForExit()
    $text = [IO.File]::ReadAllText($log)
    $pace = if ($text -match 'after the first pair: ([0-9.]+) fps') { [double]$Matches[1] } else { 0 }
    $file = Get-ChildItem -LiteralPath $json -Recurse -Filter *.json -ErrorAction SilentlyContinue | Select-Object -First 1
    [pscustomobject]@{
        Exit = $process.ExitCode; Seconds = $watch.Elapsed.TotalSeconds; Pace = $pace
        Scores = if ($file) { ([IO.File]::ReadAllText($file.FullName) | ConvertFrom-Json) } else { $null }
        Said = @($text -split "`r?`n" | Where-Object { $_ -match 'VMAF on the GPU|Running VMAF|decoded by FFmpeg|on the CPU|instead|fall(s|ing)? back|failed|not verified|differs' } |
            ForEach-Object { $_ -replace '^\S+ \S+ ', '' } | Select-Object -First 12)
    }
}

# Every number of a run's per-frame file, in order.
function Get-Numbers($Value) {
    if ($null -eq $Value -or $Value -is [string] -or $Value -is [bool]) { return }
    if ($Value -is [ValueType]) { return [double]$Value }
    if ($Value -is [array]) { foreach ($item in $Value) { Get-Numbers $item }; return }
    foreach ($property in $Value.PSObject.Properties) { Get-Numbers $property.Value }
}

function New-Clip([string]$Path, [int]$Pictures, [string[]]$Codec) {
    & ffmpeg -nostdin -v error -i $Source -an -frames:v $Pictures @Codec $Path
    if ($LASTEXITCODE -ne 0) { throw "making $Path failed" }
}

function Get-Median([double[]]$Values) { ($Values | Sort-Object)[[int][math]::Floor($Values.Count / 2)] }

try {
    New-Item -ItemType Directory $work | Out-Null
    New-App 'old' "$here\before"
    New-App 'new' "$here\after"
    $env:VML_HOME = Join-Path $work 'home'
    New-Item -ItemType Directory $env:VML_HOME | Out-Null
    "GPUs: $((Get-CimInstance Win32_VideoController | ForEach-Object { "$($_.Name) $($_.DriverVersion)" }) -join '; ')"
    $p4444 = Join-Path $work 'p4444.mov'
    New-Clip $p4444 $Frames @('-c:v', 'prores_ks', '-profile:v', '4444', '-pix_fmt', 'yuv444p12le')
    $cases = @(
        @('ProRes 4444, VMAF + NEG', $p4444, 'vmaf,vmaf_neg', $Rounds),
        @('ProRes 4444, VMAF + PSNR + SSIM + XPSNR', $p4444, 'vmaf,psnr,ssim,xpsnr', 1))
    foreach ($case in $cases) {
        $runs = @{ old = @(); new = @() }
        for ($round = 0; $round -lt $case[3]; $round++) { foreach ($app in 'old', 'new') { $runs[$app] += Get-Run $app $case[1] $case[2] } }
        "== $($case[0])"
        foreach ($app in 'old', 'new') {
            '  {0}: {1:n1} pairs/s, {2:n2} s (median of {3}), exit codes {4}' -f $app, (Get-Median ($runs[$app].Pace)),
                (Get-Median ($runs[$app].Seconds)), $case[3], (($runs[$app].Exit) -join ',')
            $runs[$app][0].Said | ForEach-Object { '    log: ' + $_.Substring(0, [math]::Min(220, $_.Length)) }
        }
        $old = @(Get-Numbers $runs.old[0].Scores)
        foreach ($run in $runs.new) {
            $new = @(Get-Numbers $run.Scores)
            $differ = 0; $most = 0.0
            for ($i = 0; $i -lt [math]::Min($old.Count, $new.Count); $i++) {
                if ($old[$i] -ne $new[$i]) { $differ++; $most = [math]::Max($most, [math]::Abs($old[$i] - $new[$i])) }
            }
            $verdict = if ($old.Count -eq 0 -or $old.Count -ne $new.Count -or $differ -or $run.Exit -ne 0) { 'FAILED' } else { 'same' }
            "  scores: $verdict, $($old.Count) numbers before, $($new.Count) now, $differ differ, by $most at most"
        }
    }
    '== the new build, the CPU against the GPU'
    $sides = @((Get-Run 'new' $p4444 'vmaf,vmaf_neg' @('--cpu')), (Get-Run 'new' $p4444 'vmaf,vmaf_neg')) | ForEach-Object { , @(Get-Numbers $_.Scores) }
    $differ = 0
    for ($i = 0; $i -lt $sides[0].Count; $i++) { if ($sides[0][$i] -ne $sides[1][$i]) { $differ++ } }
    "  $($sides[0].Count) and $($sides[1].Count) numbers, $differ differ"
    $resets = @(Get-WinEvent -FilterHashtable @{ LogName = 'System'; StartTime = $started; Id = 153, 4101 } -ErrorAction SilentlyContinue | Where-Object { $_.ProviderName -ne 'disk' })
    "done in $([int]((Get-Date) - $started).TotalSeconds) s; display-driver resets: $($resets.Count)"
} finally {
    Remove-Item -Recurse -Force -LiteralPath $work -ErrorAction SilentlyContinue
}

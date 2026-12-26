# Whether each metric is calculated by what was chosen for it, with an original Vship for one metric and the built-in one
# for another in the same run (written for the Radeon 780M: Vship HIP).
#   powershell -NoProfile -ExecutionPolicy Bypass -File check_vship_choice.ps1 -Package <unpacked VideoMetricsLab v3.3> -Source <1080p> -Test <1080p>
# About a minute. Writes only below its own new folder in %TEMP% and removes it.
param([string]$Package, [string]$Source, [string]$Test, [string]$Gpu = 'radeon', [string]$Original = 'vship-hip', [int]$Frames = 48)
$ErrorActionPreference = 'Stop'
foreach ($file in $Package, $Source, $Test) { if (-not (Test-Path -LiteralPath $file)) { throw "not found: $file" } }
$here = $PSScriptRoot
$tools = Join-Path (Split-Path $here) 'resources\tools'
$work = Join-Path $env:TEMP ('vml_vship_' + [guid]::NewGuid().ToString('N').Substring(0, 8))
$app = Join-Path $work 'app'
$cli = Join-Path $app 'VideoMetricsLab-cli.exe'
$started = Get-Date

# One run: the average, device and maker of each metric, and what the log says of a fallback.
function Show-Run([string]$Name, [string[]]$Options) {
    $json = Join-Path $work "$Name.json"
    $log = Join-Path $work "$Name.log"
    $watch = [Diagnostics.Stopwatch]::StartNew()
    & $cli compare $Source $Test --gpu $Gpu --no-settings --no-cache --black-bars none --bitrate-stats off --frames "0-$($Frames - 1)" --json $json --log-file $log -q @Options | Out-Null
    "$Name (exit code $LASTEXITCODE, $([math]::Round($watch.Elapsed.TotalSeconds, 1)) s): $($Options -join ' ')"
    if (Test-Path -LiteralPath $json) {
        $result = @(([IO.File]::ReadAllText($json) | ConvertFrom-Json).videos)[0]
        foreach ($metric in $result.metrics.PSObject.Properties) {
            '  {0,-12} {1,12:n6}  {2}  {3}' -f $metric.Name, $metric.Value.score, $metric.Value.computed_on, $metric.Value.version
        }
    }
    Select-String -LiteralPath $log -Pattern 'fail|calculated on the CPU|using CPU|not available|unavailable' | Select-Object -First 6 |
        ForEach-Object { '  log: ' + $_.Line.Substring(0, [math]::Min(230, $_.Line.Length)) }
}

try {
    New-Item -ItemType Directory $work | Out-Null
    Copy-Item -Recurse -LiteralPath $Package $app
    foreach ($folder in 'ffmpeg', 'libvmaf', 'vmaf_vulkan', 'vship') { Copy-Item "$tools\$folder\*" "$app\resources\tools\$folder" -Recurse -Force }
    Copy-Item "$here\native\*.dll" "$app\resources\native" -Force
    Copy-Item "$here\vml-cli.exe" $cli -Force
    $env:VML_HOME = Join-Path $work 'home'
    New-Item -ItemType Directory $env:VML_HOME | Out-Null
    "GPUs: $((Get-CimInstance Win32_VideoController | ForEach-Object { "$($_.Name) $($_.DriverVersion)" }) -join '; ')"

    Show-Run 'built-in' @('-m', 'ssimulacra2,butteraugli')
    Show-Run 'original' @('-m', 'ssimulacra2', '--ssimulacra2-on', $Original)
    Show-Run 'original-vulkan' @('-m', 'ssimulacra2', '--ssimulacra2-on', 'vship')
    Show-Run 'mixed' @('-m', 'vmaf,vmaf_neg,ssimulacra2,butteraugli', '--vmaf-neg-on', 'cpu', '--ssimulacra2-on', $Original, '--butteraugli-on', 'gpu')
    $resets = @(Get-WinEvent -FilterHashtable @{ LogName = 'System'; StartTime = $started; Id = 153, 4101 } -ErrorAction SilentlyContinue)
    "done in $([int]((Get-Date) - $started).TotalSeconds) s; display-driver resets: $($resets.Count)"
} finally {
    Remove-Item -Recurse -Force -LiteralPath $work -ErrorAction SilentlyContinue
}

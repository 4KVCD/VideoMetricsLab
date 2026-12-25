# Frames per second of the GPU metrics on another PC's GPU (written for the Radeon 780M), whole runs with decoding and downloading.
#   powershell -File check_amd_ties.ps1 -Package <unpacked VideoMetricsLab v3.3> -FullSource <1080p> -FullTest <1080p> -UhdSource <4K HDR10> -UhdTest <4K HDR10>
# 3-SSIM, three builds, one library: "old" is release/v3.4; "kept" has its formula and conversion pass, but the changed programs after it;
# "direct" has the new formula without the pass. At 1080p: which frames' scores moved, the CPU's score of them,
# and which frames have pixels exactly on a limit between regions. Then the 4K speed, 7 rounds.
# About 3 minutes. Writes only below its own new folder in %TEMP% and removes it. Run it with -File: it sets variables of its process.
param([string]$Package, [string]$FullSource, [string]$FullTest, [string]$UhdSource, [string]$UhdTest, [string]$Gpu = 'radeon', [int]$Rounds = 7,
    [int]$FullLong = 1200, [int]$UhdLong = 264, [string]$Only = '.')  # (the long runs' frames: fewer where a clip is shorter; Only: a pattern for size and metrics)
$ErrorActionPreference = 'Stop'
foreach ($file in $Package, $FullSource, $FullTest, $UhdSource, $UhdTest) { if (-not (Test-Path -LiteralPath $file)) { throw "not found: $file" } }
$here = $PSScriptRoot
$tools = Join-Path (Split-Path $here) 'resources\tools'
$work = Join-Path $env:TEMP ('vml_gpu_' + [guid]::NewGuid().ToString('N').Substring(0, 8))
$apps = @{ old = (Join-Path $work 'old'); kept = (Join-Path $work 'kept'); direct = (Join-Path $work 'direct') }  # one folder a build: nothing is copied while it is timed
$started = Get-Date
$decoding = @{}  # what the logs say of videos not decoded on the GPU
$program = @{ old = 'final'; kept = 'kept'; direct = 'newdirect' }
$structuralOn = 'gpu'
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
    $arguments = @('compare', $files[0], $files[1], '-m', $Metrics, '--gpu', $Gpu, '--structural-on', $structuralOn, '--color', 'pq-bt2020', '--no-settings', '--no-cache',
        '--black-bars', 'none', '--bitrate-stats', 'off', '--frames', "0-$($Frames - 1)", '--frames-json', $out, '--log-file', "$out\run.log", '-q')
    if ($Pair -ne '4K') { $arguments = $arguments | Where-Object { $_ -notin '--color', 'pq-bt2020' } }  # (only for an HDR10 pair without tags)
    $watch = [Diagnostics.Stopwatch]::StartNew()
    & "$($apps[$Build])\VideoMetricsLab-cli.exe" $arguments | Out-Null
    $seconds = $watch.Elapsed.TotalSeconds
    if ($LASTEXITCODE -ne 0) { throw "$Build $Pair $Metrics ended with code $LASTEXITCODE`n$(Get-Content "$out\run.log" -Tail 12 | Out-String)" }
    $moved = @(Select-String -LiteralPath "$out\run.log" -Pattern 'calculated on the CPU: |the pass is made again|running it again alone|Structural Vulkan failed|the GPU did not start|are made again')
    if ($moved -and $structuralOn -eq 'gpu') { throw "$Build $Pair ${Metrics}: not all on the GPU: $($moved[0].Line)" }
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

# The scores of one run, one number a frame.
function Get-Scores([string]$Build, [string]$Pair, [int]$Frames) {
    Measure-Run $Build $Pair '3ssim' $Frames | Out-Null
    , [double[]]@(($scores["$Build $Pair 3ssim $Frames"] | ConvertFrom-Json) | ForEach-Object { $row = if ($_.value) { $_.value } else { $_ }; $row[$row.Count - 1] })
}

# Pixels exactly on a limit between 3-SSIM's regions, counted in whole numbers. The regions follow from the squared Sobel gradient G of
# both pictures and the source's largest one M: edges above .0144 M (= 9/625), smooth below .0036 M (= 9/2500). 8-bit limited-range luma.
Add-Type -TypeDefinition @'
using System; using System.Diagnostics; using System.IO;
public static class Ties {
    static Stream Open(string ffmpeg, string file, int frames) {
        var start = new ProcessStartInfo(ffmpeg, "-v error -i \"" + file + "\" -map 0:v:0 -vf extractplanes=y -frames:v " + frames + " -fps_mode passthrough -f rawvideo -pix_fmt gray -");
        start.UseShellExecute = false; start.RedirectStandardOutput = true;
        return Process.Start(start).StandardOutput.BaseStream;
    }
    static void Read(Stream stream, byte[] luma) {
        for (int at = 0; at < luma.Length; ) { int got = stream.Read(luma, at, luma.Length - at); if (got <= 0) throw new EndOfStreamException(); at += got; }
        for (int i = 0; i < luma.Length; i++) luma[i] = Math.Min((byte)235, Math.Max((byte)16, luma[i]));  // as the scorer's clamp
    }
    static long Gradient(byte[] p, int i, int w) {
        int a = p[i + w + 1] - p[i - w - 1], b = p[i - w + 1] - p[i + w - 1];
        long x = a + b + 2 * (p[i + 1] - p[i - 1]), y = a - b + 2 * (p[i + w] - p[i - w]);
        return x * x + y * y;
    }
    public static string[] Count(string ffmpeg, string source, string test, int w, int h, int frames) {
        var lines = new string[frames]; var a = new byte[w * h]; var b = new byte[w * h];
        using (var first = Open(ffmpeg, source, frames)) using (var second = Open(ffmpeg, test, frames))
        for (int n = 0; n < frames; n++) {
            Read(first, a); Read(second, b);
            long peak = 0, edge = 0, smooth = 0, near = 0, edges = 0, smooths = 0, middle = 0;
            for (int y = 1; y < h - 1; y++) for (int x = 1; x < w - 1; x++) peak = Math.Max(peak, Gradient(a, y * w + x, w));
            for (int y = 5; y < h - 5; y++) for (int x = 5; x < w - 5; x++) {
                long one = Gradient(a, y * w + x, w), larger = Math.Max(one, Gradient(b, y * w + x, w));
                long above = 625 * larger - 9 * peak, below = 2500 * one - 9 * peak;
                double rounding = 3e-6 * 9 * peak;  // as close as the scorer's floats may miss
                if (above > 0) edges++; else if (below < 0) smooths++; else middle++;  // exactly on a limit: the middle
                if (above == 0) edge++; else if (above < 0 && below == 0) smooth++;
                else if (Math.Abs(above) <= rounding || (above < 0 && Math.Abs(below) <= rounding)) near++;
            }
            lines[n] = peak == 0 || edge + smooth + near == 0 ? "" : "largest gradient " + peak + "; on the edge limit " + edge + ", on the smooth limit " + smooth
                + ", just beside one " + near + "; pixels: edges " + edges + ", smooth " + smooths + ", middle " + middle;
        }
        return lines;
    }
}
'@

function Compare-Scores([string]$Title, [double[]]$One, [double[]]$Other) {
    $apart = @(for ($i = 0; $i -lt [math]::Min($One.Count, $Other.Count); $i++) { [math]::Abs($One[$i] - $Other[$i]) })
    '    {0,-46} {1} of {2} frames differ, at most {3:e2}' -f $Title, @($apart | Where-Object { $_ -gt 0 }).Count, $apart.Count, ($apart | Measure-Object -Maximum).Maximum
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
    foreach ($build in 'old', 'kept', 'direct') {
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

    $old, $kept, $direct = foreach ($build in 'old', 'kept', 'direct') { , (Get-Scores $build '1080p' 120) }
    $structuralOn = 'cpu'
    $cpu = Get-Scores 'direct' '1080p' 120
    $structuralOn = 'gpu'
    Compare-Scores 'old against kept (0: the formula is the cause)' $old $kept
    Compare-Scores 'old against direct' $old $direct
    Compare-Scores 'CPU against old' $cpu $old
    Compare-Scores 'CPU against direct' $cpu $direct
    $ffmpeg = (Get-Command ffmpeg).Source
    $ties = [Ties]::Count($ffmpeg, $FullSource, $FullTest, 1920, 1080, 120)
    "frames with pixels on or just beside a limit: $(@($ties | Where-Object { $_ }).Count) of 120. Frames that moved, or have such pixels:"
    for ($n = 0; $n -lt 120; $n++) {
        if ($ties[$n] -or $old[$n] -ne $direct[$n]) { "    frame $n  old $($old[$n])  direct - old $('{0:e2}' -f ($direct[$n] - $old[$n]))  CPU - old $('{0:e2}' -f ($cpu[$n] - $old[$n]))  $(if ($ties[$n]) { $ties[$n] } else { 'no pixel on or beside a limit' })" }
    }
    Measure-Rates '3-SSIM' '4K' '3ssim' @('old', 'direct')
    'Videos not decoded on the GPU: ' + $(if ($decoding.Count) { ($decoding.Keys | Sort-Object) -join "`n  " } else { 'none' })
    $resets = @(Get-WinEvent -FilterHashtable @{ LogName = 'System'; StartTime = $started; Id = 153, 4101 } -ErrorAction SilentlyContinue)
    "done in $([int]((Get-Date) - $started).TotalSeconds) s; display-driver resets: $($resets.Count)"
} finally {
    Remove-Item -Recurse -Force -LiteralPath $work -ErrorAction SilentlyContinue
}

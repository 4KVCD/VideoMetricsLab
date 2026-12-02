# Fetches libvmaf-fast (https://github.com/4KVCD/libvmaf-fast), the fork of
# Netflix's libvmaf the app's GPU VMAF comes from, into resources/tools:
#   libvmaf/libvmaf.dll          libvmaf with CUDA: VMAF and VMAF NEG on NVIDIA
#                                GPUs, and the libvmaf every GPU scorer
#                                predicts with and VMAF v1's CAMBI and SpEED
#   vmaf_vulkan/vmaf_vulkan.dll  VMAF's features with Vulkan, and VMAF v1's
#                                ADM3 and motion3
# each with its licences, and libvmaf/libvmaf-fast.json saying which release.
#
# The release is pinned by its version and the SHA-256 of its archive, and
# every file in it is checked against the archive's SHA256SUMS as well. The
# DLLs are committed, as Vship's are: building the app does not run this,
# only updating them does. A release of the app takes a release of
# libvmaf-fast, published first (docs/RELEASING.md); while the app is
# developed, build_libvmaf_fast_local.ps1 builds the fork's latest commit
# into the same place instead.
#
# Release v1.4.1 is the tag libvmaf-fast-v1.4.1, its archive
# libvmaf-fast-v1.4.1-windows-x64.zip (the fork's fast/README.md); v1.4 before it
# (-Version v1.4 -Sha256 5a5242feaf1a9c02acbe5dcc135c011a94ba83c7cd8ff3574a119e6802fbf17e),
# v1.3 (-Version v1.3 -Sha256 5d0af2a48acf11c78c3e55bc0a7810a97e1d2432e0af04294f8d10e56a00a9be), v1.2
# (-Version v1.2 -Sha256 83cb02fb4272af580d510981582999aa24aae8733d8a0dae66b493b9dcaa763a),
# v1.1 (-Version v1.1 -Sha256 e4a6cc5c0d5f5d1bddfa254cce96ba992a633d1f8424dc044eab785cd7a6cbe0),
# and v1 (-Version v1 -Sha256 a57fda1ca60870c52cba31ef75722311b7a8fc1fd13070b01aeb9340c6cdfc0f).
# The release before those was named after libvmaf: 3.2.0-fast.1, tag
# v3.2.0-fast.1, its archive named the same way (-Version 3.2.0-fast.1 -Sha256 3ad8ab2b0fd26f0c
# 89389d55e086f4cad1d0e059d63845ecf88e5aaed6c38f9c).
param(
    [string]$Version = 'v1.4.1',
    [string]$Sha256 = '9be26497ae1f38a95a94a576b5270be536ac89b89e2a6a0a2f4288478f5cfc1f',
    [string]$Archive = ''  # a copy of the release archive on disk, instead of downloading it
)
$ErrorActionPreference = 'Stop'
$projectDirectory = Split-Path $PSScriptRoot -Parent
$tools = Join-Path $projectDirectory 'resources/tools'
$name = "libvmaf-fast-$Version-windows-x64"
$work = Join-Path $env:TEMP "fetch-$name"
if (Test-Path $work) { Remove-Item -Recurse -Force $work }
New-Item -ItemType Directory -Path $work | Out-Null
try {
    if (-not $Archive) {
        $Archive = Join-Path $work "$name.zip"
        $tag = if ($Version -match '^\d+\.\d+\.\d+-fast\.') { "v$Version" } else { "libvmaf-fast-$Version" }
        $url = "https://github.com/4KVCD/libvmaf-fast/releases/download/$tag/$name.zip"
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $url -OutFile $Archive -UseBasicParsing
    }
    $hash = (Get-FileHash $Archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($hash -ne $Sha256) { throw "$name.zip has SHA-256 $hash, expected $Sha256" }

    $unpacked = Join-Path $work 'unpacked'
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($Archive, $unpacked)
    # Every file against the archive's own sums: what is installed is what
    # was released, not only what was downloaded.
    $listed = @{}
    foreach ($line in Get-Content (Join-Path $unpacked 'SHA256SUMS')) {
        if ($line -match '^([0-9a-f]{64})  (.+)$') { $listed[$matches[2]] = $matches[1] }
    }
    $libraries = 'libvmaf/libvmaf.dll', 'vmaf_vulkan/vmaf_vulkan.dll'
    foreach ($file in $libraries) {
        if (-not $listed.ContainsKey($file)) { throw "$file is not in the release" }
    }
    foreach ($entry in $listed.GetEnumerator()) {
        $actual = (Get-FileHash (Join-Path $unpacked $entry.Key) -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($actual -ne $entry.Value) { throw "$($entry.Key) does not match the release's SHA256SUMS" }
    }

    $build = Get-Content (Join-Path $unpacked 'BUILD.txt')
    $line = $build | Select-String '/commit/([0-9a-f]{40})$' | Select-Object -First 1
    if (-not $line) { throw "BUILD.txt does not say which commit $name was built from" }
    $commit = $line.Matches[0].Groups[1].Value

    # Replaced whole, licences included: nothing of an older build stays.
    foreach ($folder in 'libvmaf', 'vmaf_vulkan') {
        $target = Join-Path $tools $folder
        if (Test-Path $target) { Remove-Item -Recurse -Force $target }
        Copy-Item -Recurse (Join-Path $unpacked $folder) $target
    }
    [System.IO.File]::WriteAllText((Join-Path $tools 'libvmaf/libvmaf-fast.json'),
        "{`n  `"version`": `"$Version`",`n  `"commit`": `"$commit`",`n  `"release`": true`n}`n")
    Write-Host "libvmaf-fast $Version into $tools"
    $build | Select-Object -Skip 1 -First 2 | ForEach-Object { Write-Host "  $_" }
    foreach ($file in $libraries) { Write-Host "  $file SHA-256 $($listed[$file])" }
}
finally {
    Remove-Item -Recurse -Force $work -ErrorAction SilentlyContinue
}

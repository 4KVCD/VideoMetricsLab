# Builds Vship-fast's Vulkan library (resources/tools/vship/vulkan/libvship.dll)
# from a pinned commit (pins.json) with the MinGW-w64 g++ that builds the
# D3D11 tone mapper (WinLibs, UCRT, POSIX threads).
#
# Vship-fast (github.com/4KVCD/Vship-fast) is this project's fork of Vship,
# faster, with metrics that compute as libjxl 0.12.0's and pycvvdp's do. It
# has no releases: the file follows from the source and this script alone.
#
# The shaders are the SPIR-V committed in its libvshipSpvShaders, embedded by
# its own shaderEmbedder.
#
# Needs git, g++ on PATH and a Vulkan driver (vulkan-1.dll is linked by name).
param(
    [string]$VshipCommit = '',  # another than pins.json's, to try one
    [string]$WorkDirectory = ''  # for the clones it keeps; by default one of its own in %LOCALAPPDATA%\VideoMetricsLab-build
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'tools.ps1')
if (-not $VshipCommit) { $VshipCommit = Get-Pin 'vship_fast_commit' }
if (-not $WorkDirectory) { $WorkDirectory = Join-Path $buildCache 'vship' }
$projectDirectory = Split-Path $PSScriptRoot -Parent
$output = Join-Path $projectDirectory 'resources/tools/vship/vulkan/libvship.dll'

New-Item -ItemType Directory -Path $WorkDirectory -Force | Out-Null
$vship = Join-Path $WorkDirectory 'Vship-fast'
$headers = Join-Path $WorkDirectory 'Vulkan-Headers'
$withoutFiles = '--filter=blob:none', '--no-checkout'
Get-PinnedClone (Get-Pin 'vship_fast_url') $VshipCommit $vship -Options $withoutFiles
Get-PinnedClone (Get-Pin 'vulkan_headers_url') (Get-Pin 'vulkan_headers_commit') $headers -Options $withoutFiles

Push-Location $vship
try {
    # The SPIR-V shaders, embedded as a C++ header (Makefile: shaderEmbedder).
    Invoke-Program 'building the shader embedder' {
        g++ src/Vulkan/spvFileToCppHeader.cpp -std=c++17 -O2 -static -o shaderEmbedder.exe
    }
    Invoke-Program 'embedding the shaders' { .\shaderEmbedder.exe libvshipSpvShaders include/libvshipSpvShaders.hpp }

    $makefile = Get-Content Makefile
    $version = foreach ($part in 'MAJOR', 'MINOR', 'MINORMINOR') {
        ($makefile | Select-String "^VSHIP_VERSION_$part=(\d+)").Matches[0].Groups[1].Value
    }
    # The Makefile's Vulkan flags, its -ffp-contract=off among them (the host's
    # float arithmetic rounded as written). libstdc++, libgcc and winpthreads
    # are linked in, so the DLL needs only vulkan-1.dll and Windows' own
    # runtime.
    Invoke-Program 'building libvship.dll' {
        g++ src/VshipLib.cpp `
            "-DVSHIP_VERSION_MAJOR=$($version[0])" "-DVSHIP_VERSION_MINOR=$($version[1])" `
            "-DVSHIP_VERSION_MINORMINOR=$($version[2])" `
            -std=c++17 -I include -I (Join-Path $headers 'include') -DNDEBUG -O3 -DVULKANBUILD -ffp-contract=off -w `
            -shared -static-libgcc -static-libstdc++ '-Wl,-Bstatic' -lwinpthread '-Wl,-Bdynamic' `
            @reproducibleLink `
            (Join-Path $env:SystemRoot 'System32/vulkan-1.dll') -o $output
    }
}
finally {
    Pop-Location
}
Write-Host "Vship-fast $($version -join '.') Vulkan (commit $($VshipCommit.Substring(0, 7))): $output"
Write-FileHash $output

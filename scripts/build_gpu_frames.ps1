# Builds the frame decoders the GPU metrics read their frames from, into
# resources/native: nvdec_frames.dll (NVIDIA, native/nvdec_frames.cpp),
# vpl_frames.dll (Intel, native/vpl_frames.cpp), amf_frames.dll (AMD,
# native/amf_frames.cpp), mf_frames.dll (AMD, Windows' own decoders:
# native/mf_frames.cpp) and software_frames.dll (what FFmpeg decodes in
# software, native/software_frames.cpp and native/software), with one C API (native/
# decoder_abi.h). Needs only MinGW-w64 g++: each GPU maker's decoder library
# comes with its driver and is loaded at run time, NVIDIA's kernels are PTX text
# (native/nvdec_kernels_ptx.h), and the software decoder is compiled against FFmpeg's headers
# (native/ffmpeg, from scripts/build_ffmpeg_decoders.ps1) and given FFmpeg's
# dav1d's and splot's libraries at run time. The headers
# in native/ffnvcodec, native/onevpl, native/amf and native/vulkan are FFmpeg's
# nv-codec-headers, Intel's oneVPL API, AMD's AMF SDK and Khronos' Vulkan
# headers (all MIT; amf_frames, mf_frames and software_frames hand pictures over to Vulkan on the GPU).
#
# The app's build runs it when it is needed (cpp/native_libraries.cmake).
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'tools.ps1')
$projectDirectory = Split-Path $PSScriptRoot -Parent
$outputDirectory = Join-Path $projectDirectory 'resources/native'
New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
$native = Join-Path $projectDirectory 'native'
$builds = @(
        @{ Name = 'nvdec_frames'; Libraries = @(); Includes = @() },
        @{ Name = 'vpl_frames'; Libraries = @('-ld3d11', '-ldxgi', '-luuid'); Includes = @() },
        @{ Name = 'amf_frames'; Libraries = @('-ld3d11', '-ldxgi', '-luuid')
            Includes = @('-I', (Join-Path $native 'vulkan')) },
        @{ Name = 'mf_frames'; Libraries = @('-ld3d11', '-ldxgi', '-luuid', '-lmfplat', '-lmfuuid', '-lole32')
            Includes = @('-I', (Join-Path $native 'vulkan')) },
        @{ Name = 'software_frames'; Libraries = @()
            Includes = @('-I', (Join-Path $native 'ffmpeg/include'), '-I', (Join-Path $native 'vulkan')) })
# The five libraries compile at the same time, one g++ each (a job per library); each one's messages are
# printed after all have finished, under its name.
$work = New-BuildFolder
$jobs = foreach ($build in $builds) {
    Start-Job -ArgumentList $native, $work, $build, $reproducibleLink -ScriptBlock {
        param($native, $work, $build, $reproducibleLink)
        & g++ -std=c++17 -O3 -Wall -Wextra -shared -static -s -I $native @($build.Includes) `
            (Join-Path $native "$($build.Name).cpp") `
            -o (Join-Path $work "$($build.Name).dll") @($build.Libraries) `
            @reproducibleLink 2>&1 | ForEach-Object { "$_" }
        $LASTEXITCODE  # the job's last output
    }
}
$failed = @()
foreach ($index in 0..($builds.Count - 1)) {
    $output = @(Receive-Job -Job $jobs[$index] -Wait)
    Remove-Job -Job $jobs[$index]
    $name = $builds[$index].Name
    $output | Select-Object -SkipLast 1 | ForEach-Object { Write-Host "${name}: $_" }
    if ($output.Count -eq 0 -or $output[-1] -ne 0) { $failed += "$name.dll" }
}
if (-not $failed) { foreach ($build in $builds) { Install-Library (Join-Path $work "$($build.Name).dll") $outputDirectory } }
Remove-Item -LiteralPath $work -Recurse -Force
if ($failed) { throw "build failed: $($failed -join ', ')" }

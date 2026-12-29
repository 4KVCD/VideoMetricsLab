# Builds splot, the AV2 decoder the app decodes AV2 with (the software frame
# decoder, native/software_frames.cpp, the AV2 probe and Video Compare's
# playback), into resources/tools/ffmpeg beside FFmpeg's libraries and dav1d,
# where the app looks for it (splot_library_path in decoder_choice.cpp):
#   splot.dll                     for CPUs that run x86-64-v3 code (AVX2: Intel
#                                 since 2013, AMD since 2015)
#   splot-x86-64-v2.dll           the same for older CPUs (SSE4.2), slower
#   licenses/LICENSE.splot.md     its licence
#
# splot (github.com/splotlabs/splot, an AV2 decoder in Rust) has no release
# yet, and AV2 is not final: its source is pinned by a commit (pins.json; the
# hash fixes every byte of the source). Its C API has what the app needs beyond
# decoding: a setting to leave the film grain out (the app scores a video with
# or without it), and a flag saying whether a picture carries a film grain
# model (the AV2 probe reports it).
# splot compiles in the SIMD level of the CPU it is built for, so a DLL built
# for x86-64-v3 (AVX2) would crash on a CPU without it: hence the two DLLs,
# the app choosing by the CPU (platform::cpu_runs_x86_64_v3). Above that, it
# picks at decoder start: AVX-512 kernels where the CPU has them, and in the
# x86-64-v2 DLL SSE2 or AVX2 (that DLL is about 1.1-1.2x slower on an AVX2
# CPU, splot's figures). Both are built with the C runtime linked in, so
# they need only Windows. The DLLs are committed: building the app does not
# run this, only updating splot does.
#
# Needs Git and rustup (the commit's rust-toolchain.toml names the Rust
# version, which rustup installs on first use) with the MSVC toolchain.
param(
    [string]$Commit = ''  # another than pins.json's, to try one
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'tools.ps1')
if (-not $Commit) { $Commit = Get-Pin 'splot_commit' }

$projectDirectory = Split-Path $PSScriptRoot -Parent
$output = Join-Path $projectDirectory 'resources/tools/ffmpeg'
$work = Join-Path $buildCache "splot-$($Commit.Substring(0, 8))"

Assert-OnPath 'git', 'cargo'

if (Test-Path $work) { Remove-Item -Recurse -Force $work }
New-Item -ItemType Directory -Path $work | Out-Null
$source = Join-Path $work 'splot'
Get-PinnedClone (Get-Pin 'splot_url') $Commit $source -Options '-c', 'core.autocrlf=false'

New-Item -ItemType Directory -Path (Join-Path $output 'licenses') -Force | Out-Null
# The flags replace the repository's own for x86-64 (.cargo/config.toml), so
# they are repeated here with the CPU level changed: x86-64-v3 is theirs. The
# source paths panics name (the crates' are in Cargo's folder) start at
# `cargo` and `splot`: the PC's own hold its user's name.
$cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
$variants = @(
    @{ Name = 'splot.dll'; Cpu = 'x86-64-v3' },
    @{ Name = 'splot-x86-64-v2.dll'; Cpu = 'x86-64-v2' }
)
try {
    foreach ($variant in $variants) {
        $env:CARGO_ENCODED_RUSTFLAGS = @('-C', "target-cpu=$($variant.Cpu)", '-C', 'target-feature=+crt-static',
            "--remap-path-prefix=$cargoHome=cargo", "--remap-path-prefix=$source=splot") -join [char]0x1f  # (paths can have spaces)
        $env:CARGO_TARGET_DIR = Join-Path $work "target-$($variant.Cpu)"
        Push-Location $source
        try {
            # Rust 1.100.1 stalls selecting instructions for AVX-512 angular
            # prediction in the older-CPU build. Keep its normal SSE2/AVX2 dispatch.
            if ($variant.Cpu -eq 'x86-64-v2' -and $Commit -eq (Get-Pin 'splot_commit')) {
                $patch = Join-Path $PSScriptRoot 'patches/splot/v2-dispatch.patch'
                $patchLf = Join-Path $work 'v2-dispatch.patch'
                [IO.File]::WriteAllText($patchLf, [IO.File]::ReadAllText($patch).Replace("`r`n", "`n"))
                Invoke-Program 'applying the splot compatibility patch' {
                    git -c gc.auto=0 -c maintenance.auto=false apply $patchLf
                }
            }
            Invoke-Program "building splot for $($variant.Cpu)" { cargo build --release --locked -p splot-capi }
        } finally {
            Pop-Location
        }
        $built = Join-Path $env:CARGO_TARGET_DIR 'release/splot_capi.dll'
        if (-not (Test-Path $built)) { throw "the build for $($variant.Cpu) made no splot_capi.dll" }
        Copy-Item $built (Join-Path $output $variant.Name) -Force
    }
} finally {
    Remove-Item Env:CARGO_ENCODED_RUSTFLAGS, Env:CARGO_TARGET_DIR -ErrorAction SilentlyContinue
}
Copy-Item (Join-Path $source 'LICENSE.md') (Join-Path $output 'licenses/LICENSE.splot.md') -Force

Write-Host "splot $Commit in $output"
foreach ($variant in $variants) { Write-FileHash (Join-Path $output $variant.Name) }
# What they import, said for the record: Windows' own libraries only.
if (Get-Command objdump -ErrorAction SilentlyContinue) {
    foreach ($variant in $variants) {
        $imports = Get-ImportedDlls (Join-Path $output $variant.Name)
        Write-Host "  $($variant.Name) imports $($imports -join ', ')"
    }
}

# Builds resources/native/vvdecvk_frames.dll (native/vvdecvk_frames.cpp): VVC decoded on the GPU by vvdec-vulkan
# (github.com/4KVCD/vvdec-vulkan, Fraunhofer's VVdeC with its parse and reconstruction on the GPU in Vulkan), its
# pictures handed over on the GPU to Vulkan VMAF and Vship (vvdec_handover_*), where Settings' VVC decoder is the GPU
# (not the default). The release needs it (scripts/build_release.ps1).
#
# The decoder is built with MinGW-w64 (as the other native decoders, which link it statically) from a checkout of
# vvdec-vulkan at the release pins.json names (the hand-over, with film grain), its shaders compiled with Slang
# (slangc) and Khronos' Vulkan headers; vulkan-1.dll is loaded at run time.
#
#   scripts\build_vvdecvk_frames.ps1 -Source <vvdec-vulkan checkout> -Slangc <slangc.exe> -VulkanHeaders <include dir>
param(
    [Parameter(Mandatory = $true)][string]$Source,
    [Parameter(Mandatory = $true)][string]$Slangc,
    [Parameter(Mandatory = $true)][string]$VulkanHeaders
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'tools.ps1')
$projectDirectory = Split-Path $PSScriptRoot -Parent
$native = Join-Path $projectDirectory 'native'
$outputDirectory = Join-Path $projectDirectory 'resources/native'
$build = Join-Path $buildCache 'vvdec-vulkan'
Assert-OnPath 'g++', 'cmake', 'mingw32-make'  # MinGW-w64's

# CMake refuses a build folder configured for another checkout: made anew.
$cache = Join-Path $build 'CMakeCache.txt'
$configuredFor = if (Test-Path -LiteralPath $cache) {  # (Select-String on a missing file ends the script)
    Select-String -LiteralPath $cache -Pattern '^CMAKE_HOME_DIRECTORY:INTERNAL=(.+)$' |
        ForEach-Object { $_.Matches[0].Groups[1].Value }
}
if ($configuredFor -and $configuredFor -ne (Resolve-Path $Source).ProviderPath.Replace('\', '/')) {
    Remove-Item -Recurse -Force $build
}

# The decoder's library, with the Vulkan path
Invoke-Program 'configuring vvdec-vulkan' {
    cmake -S $Source -B $build -G 'MinGW Makefiles' -DCMAKE_BUILD_TYPE=Release -DVVDEC_ENABLE_VULKAN=ON `
        "-DVVDEC_SLANGC=$Slangc" "-DVVDEC_VULKAN_HEADERS=$VulkanHeaders" -DBUILD_SHARED_LIBS=OFF -DVVDEC_LIBRARY_ONLY=ON `
        -DVVDEC_ENABLE_LINK_TIME_OPT=OFF -DVVDEC_ENABLE_WERROR=OFF
}
Invoke-Program 'building vvdec-vulkan' { mingw32-make -C $build -j ([Environment]::ProcessorCount) vvdec }
$library = Join-Path $Source 'lib/release-static/libvvdec.a'

# The decoder module, vvdec linked in (its generated vvdec.h is in the build folder)
New-Item -ItemType Directory -Path $outputDirectory -Force | Out-Null
Invoke-Program 'building vvdecvk_frames.dll' {
    g++ -std=c++17 -O3 -Wall -Wextra -shared -static -s -I $native -I $build -I (Join-Path $Source 'include') `
        (Join-Path $native 'vvdecvk_frames.cpp') $library -o (Join-Path $outputDirectory 'vvdecvk_frames.dll') `
        '-Wl,--no-insert-timestamp'
}
# What it was built from, as git cannot say for a DLL it ignores: scripts/build_release.ps1 checks it.
$commit = (& git -C $Source rev-parse HEAD).Trim()
if (& git -C $Source status --porcelain) { $commit += '-with-changes' }
$module = (Get-FileHash (Join-Path $native 'vvdecvk_frames.cpp') -Algorithm SHA256).Hash
Set-Content -Encoding ascii -Path (Join-Path $outputDirectory 'vvdecvk_frames.dll.source') -Value "$commit $module"
Write-Host "vvdecvk_frames.dll: $(Join-Path $outputDirectory 'vvdecvk_frames.dll')"
# Others can be built, to try them; build_release.ps1 takes only the pinned commit.
$slang = & { $ErrorActionPreference = 'Continue'; & $Slangc -v 2>&1 | ForEach-Object { "$_" } }  # (said on stderr)
$built = "vvdec-vulkan $commit and Slang $slang"
$pinned = "vvdec-vulkan $(Get-Pin 'vvdec_vulkan_commit') and Slang $(Get-Pin 'slang_version')"
if ($built -ne $pinned) {
    Write-Host "NOT THE PINS: built from $built, scripts/pins.json has $pinned" -ForegroundColor Yellow
}

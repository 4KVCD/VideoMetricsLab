# Builds the FFmpeg the app decodes with in its own processes, into
# resources/tools/ffmpeg:
#   avcodec-63.dll, avutil-61.dll   FFmpeg's libavcodec and libavutil, which
#                                   the software frame decoder (native/
#                                   software_frames.cpp) decodes with
#   avformat-63.dll, swresample-7.dll, swscale-10.dll
#                                   what Video Compare's playback in the C++
#                                   app also reads files, converts sound and
#                                   converts pictures with
#   licenses/COPYING.LGPLv2.1.txt   their licence
#   licenses/COPYING.vvdec.txt      VVdeC's licence (BSD-3-Clause-Clear)
# (licenses/LICENSE.winpthreads.txt, the licence of the MinGW threads VVdeC
# runs on, is committed there; this script does not write it.)
# and the headers software_frames.cpp is compiled against into native/ffmpeg.
#
# FFmpeg's release source is pinned (pins.json) by its version and the SHA-256 of its archive, which is kept, once
# downloaded, in %LOCALAPPDATA%\VideoMetricsLab-build\downloads: a rebuild does not download it again (VVdeC is still
# cloned from GitHub). It is configured LGPL (no --enable-gpl, no --enable-nonfree), with no external library, program,
# filter or network: only the decoders, parsers and demuxers listed below, Direct3D 11's video decoding for H.264, HEVC,
# VP9, AV1 and MPEG-2, Vulkan's decoding of ProRes (compute shaders, compiled here into libavcodec; vulkan-1.dll is
# loaded only when such a decoder opens), NASM's assembly, Windows' threads, and the C runtime's support linked in, so
# the DLLs need only Windows. libavcodec imports libswresample (the Opus decoder resamples).
#
# The Vulkan ProRes decoder has three changes FFmpeg made after the pinned release, each its commit as it is
# (scripts/patches/ffmpeg): prores-vulkan-quant-matrix.patch (8cf5b8b0b3: the quantisation matrix as the shader reads
# it), prores-vulkan-clip.patch (9a69dc787d: samples clipped as the software decoder clips them) and
# prores-vulkan-prefetch.patch (7d3ace8cb2: faster on graphics cards; it reads past a packet's end, for which
# native/software_frames.cpp keeps room: VULKAN_PACKET_SPARE). Each goes once the pinned release has it.
#
# One external library: Fraunhofer HHI's VVC decoder VVdeC, its master
# pinned by commit (pins.json), with 4KVCD's fixes that VVdeC
# has not merged yet (scripts/patches/vvdec, the same as vvdec-vulkan's): film-grain-seed.patch,
# pull request #486 (each picture's grain from its own coded data, so the
# grain does not change with where decoding starts), and
# film-grain-cr-scale.patch, pull request #490 (no Cr grain at levels outside
# Cr's intensity intervals), and log-callback.patch, pull request #492 (the
# message callback all decoders share is an atomic pointer: opening several at
# once could end the app). It is built here
# as a static library with the same compiler and linked into libavcodec
# (its C++ runtime and threads statically too) as the decoder "libvvdec"
# (scripts/patches/ffmpeg: libvvdec.c, and libvvdec.patch, which registers
# it). FFmpeg's own VVC decoder stays the default for VVC;
# the app asks for libvvdec by name. The DLLs and headers are committed, as
# libvmaf-fast's are: building the app does not run this, only updating them
# does.
#
# Needs MinGW-w64's gcc, nasm, mingw32-make and pkgconf on PATH (WinLibs has
# all four), CMake, Git for Windows' git and bash (FFmpeg's configure
# script, the patches), and glslc, the shader compiler (Google's shaderc;
# the committed DLLs' is MSYS2's mingw-w64-ucrt-x86_64-shaderc 2026.5, with
# its glslang and spirv-tools packages).
param(
    [string]$Archive = ''  # a copy of the source archive on disk, kept in the downloads folder instead of downloading it
)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'tools.ps1')
$version = Get-Pin 'ffmpeg_version'
$projectDirectory = Split-Path $PSScriptRoot -Parent
$output = Join-Path $projectDirectory 'resources/tools/ffmpeg'
$headers = Join-Path $projectDirectory 'native/ffmpeg'
$work = Join-Path $buildCache "ffmpeg-$version"
$decoders = 'h264,hevc,vvc,libvvdec,vp9,av1,mpeg2video,ffv1,prores,dnxhd,' +
    'aac,aac_latm,ac3,eac3,dca,truehd,mlp,flac,opus,vorbis,mp3float,mp2float,alac,wmav1,wmav2,wmapro,' +
    'pcm_s16le,pcm_s24le,pcm_s32le,pcm_f32le,pcm_bluray,pcm_dvd'
$parsers = 'h264,hevc,vvc,vp9,av1,mpegvideo,dnxhd,aac,aac_latm,ac3,dca,mlp,flac,opus,vorbis,mpegaudio'
$demuxers = 'matroska,mov,mpegts,mpegps,avi,mxf,ogg,flv,asf,ivf,obu,h264,hevc,vvc,mpegvideo'
# Both of each: a *_d3d11va2 decoder is built from the *_d3d11va one's file.
$hwaccels = ((@('h264', 'hevc', 'vp9', 'av1', 'mpeg2') | ForEach-Object { "${_}_d3d11va,${_}_d3d11va2" }) +
    'prores_vulkan') -join ','
$libraries = @('avcodec-63.dll', 'avformat-63.dll', 'avutil-61.dll', 'swresample-7.dll', 'swscale-10.dll')

Assert-OnPath 'gcc', 'nasm', 'mingw32-make', 'pkgconf', 'cmake', 'git', 'glslc'
$bash = (Get-Command bash -ErrorAction SilentlyContinue).Source
if (-not $bash) { $bash = Join-Path $env:ProgramFiles 'Git/bin/bash.exe' }
if (-not (Test-Path $bash)) { throw "Git for Windows' bash is needed for FFmpeg's configure" }

# The verified archive first, before the last build's work folder goes: a failed download leaves that as it was
$Archive = Get-PinnedArchive -Url (Get-Pin 'ffmpeg_url') -Sha256 (Get-Pin 'ffmpeg_sha256') -Given $Archive
if (Test-Path $work) { Remove-Item -Recurse -Force $work }
New-Item -ItemType Directory -Path $work | Out-Null
Expand-Tar $Archive $work

# VVdeC, as a static library installed under the work folder, where FFmpeg's
# configure finds it through pkg-config: the library only (not its player
# and tests), without link-time optimisation (its archive would hold GCC's
# intermediate code, which libavcodec's link would have to optimise), and
# with its warnings not taken for errors (a newer compiler's new warning
# would stop the build). The source paths in its error messages start at
# `vvdec`: the PC's own hold its user's name.
$vvdecSource = Join-Path $work 'vvdec'
$vvdecInstall = Join-Path $work 'vvdec-install'
Get-PinnedClone (Get-Pin 'vvdec_url') (Get-Pin 'vvdec_commit') $vvdecSource
$vvdecVersion = (& git -C $vvdecSource describe --tags --always).Trim() + '+fg-fixes'
foreach ($fix in 'film-grain-seed.patch', 'film-grain-cr-scale.patch', 'log-callback.patch') {
    Invoke-Program "applying 4KVCD's fix $fix to VVdeC" {
        git -C $vvdecSource apply (Join-Path $PSScriptRoot "patches/vvdec/$fix")
    }
}
Invoke-Program 'configuring VVdeC' {
    cmake -S $vvdecSource -B (Join-Path $vvdecSource 'build') -G 'MinGW Makefiles' -DCMAKE_BUILD_TYPE=Release `
        -DBUILD_SHARED_LIBS=OFF -DVVDEC_LIBRARY_ONLY=ON -DVVDEC_ENABLE_LINK_TIME_OPT=OFF -DVVDEC_ENABLE_WERROR=OFF `
        -DVVDEC_TOPLEVEL_OUTPUT_DIRS=OFF "-DCMAKE_INSTALL_PREFIX=$vvdecInstall" `
        "-DCMAKE_CXX_FLAGS=-ffile-prefix-map=$($vvdecSource.Replace('\', '/'))=vvdec"
}
Invoke-Program 'building VVdeC' {
    cmake --build (Join-Path $vvdecSource 'build') --target install -j ([Environment]::ProcessorCount)
}

# The decoder libvvdec in FFmpeg's source, and the name the app logs for it; the changes to the Vulkan ProRes decoder.
$ffmpegSource = Join-Path $work "ffmpeg-$version"
$patches = Join-Path $PSScriptRoot 'patches/ffmpeg'
# Applied with LF line ends, as FFmpeg's sources have them: a Windows checkout with Git's
# default core.autocrlf gives a patch CRLF, which none of its lines would match.
foreach ($name in 'libvvdec.patch', 'prores-vulkan-quant-matrix.patch', 'prores-vulkan-clip.patch',
        'prores-vulkan-prefetch.patch') {
    $patchLf = Join-Path $work $name
    [IO.File]::WriteAllText($patchLf, ([IO.File]::ReadAllText((Join-Path $patches $name)) -replace "`r`n", "`n"))
    # (-C1: upstream's lines around a change can be newer than the release's)
    Invoke-Program "patching FFmpeg: $name" { git -C $ffmpegSource apply -C1 $patchLf }
}
# Khronos' Vulkan headers, the repository's, beside the source: the configure line names them, and holds no path of this PC.
Copy-Item (Join-Path $projectDirectory 'native/vulkan') (Join-Path $work 'vulkan-headers') -Recurse
Copy-Item (Join-Path $patches 'libvvdec.c') (Join-Path $ffmpegSource 'libavcodec/libvvdec.c')
[IO.File]::WriteAllText((Join-Path $ffmpegSource 'libavcodec/libvvdec_build.h'),
    "#define LIBVVDEC_BUILD `"VVdeC $vvdecVersion`"`n")  # its last tag, commits since, commit

# configure, make and install, in bash; TMPDIR as a POSIX path (configure
# cannot use Windows' %TEMP%). pkg-config finds VVdeC from the environment,
# not from configure's line, which is kept in the libraries.
$script = @"
set -e
# Compiler warnings on stdout: Windows PowerShell stops at a native
# command's stderr when its output is redirected.
exec 2>&1
cd "`$(cygpath -u '$work')/ffmpeg-$version"
mkdir -p ../tmp
export TMPDIR="`$(cygpath -u '$work')/tmp"
# A fixed time for the DLLs' headers: the linker writes the time it links at
# otherwise (--no-insert-timestamp notwithstanding), and the same source
# would give other DLLs at each build.
export SOURCE_DATE_EPOCH=0
export PKG_CONFIG_PATH="`$(cygpath -u '$vvdecInstall')/lib/pkgconfig"
# The prefix is a neutral path, installed under a staging folder: the
# configure line is in the libraries (avcodec_configuration), and a path of
# the PC that built them, with its user's name, would be too.
./configure --prefix=/ffmpeg --target-os=mingw32 --arch=x86_64 \
  --enable-shared --disable-static --disable-programs --disable-doc --disable-avdevice \
  --disable-avfilter --disable-network --disable-autodetect --disable-everything \
  --enable-decoder=$decoders --enable-parser=$parsers --enable-demuxer=$demuxers --enable-protocol=file \
  --enable-d3d11va --enable-vulkan --extra-cflags=-I../vulkan-headers --enable-hwaccel=$hwaccels \
  --enable-w32threads --x86asmexe=nasm \
  --enable-libvvdec --pkg-config=pkgconf --pkg-config-flags=--static \
  --extra-ldflags='-static-libgcc -static -Wl,--no-insert-timestamp'
# configure leaves out what it cannot build, with no error
grep -q '#define CONFIG_PRORES_VULKAN_HWACCEL 1' config_components.h || { echo 'no Vulkan ProRes decoder'; exit 1; }
mingw32-make -j`$(nproc)
mingw32-make install DESTDIR="`$(cygpath -u '$work')/stage"
"@
# As a file: Windows PowerShell 5.1 mangles quotes in a native command's arguments.
$scriptFile = Join-Path $work 'build.sh'
[IO.File]::WriteAllText($scriptFile, ($script -replace "`r", ''))
Invoke-Program "building FFmpeg $version" { & $bash $scriptFile.Replace('\', '/') }

$install = Join-Path $work 'stage/ffmpeg'
New-Item -ItemType Directory -Path (Join-Path $output 'licenses') -Force | Out-Null
foreach ($library in $libraries) {
    Copy-Item (Join-Path $install "bin/$library") $output -Force
}
$licence = Join-Path $work "ffmpeg-$version/COPYING.LGPLv2.1"
Copy-Item $licence (Join-Path $output 'licenses/COPYING.LGPLv2.1.txt') -Force
Copy-Item (Join-Path $vvdecSource 'LICENSE.txt') (Join-Path $output 'licenses/COPYING.vvdec.txt') -Force

# Each DLL needs only Windows and the others: VVdeC's C++ runtime and threads
# linked in, not MinGW's DLLs, which this PC has on PATH but a user's does not.
foreach ($library in $libraries) {
    $imports = Get-ImportedDlls (Join-Path $output $library)
    $foreign = @($imports | Where-Object {
        $_ -notmatch '^(KERNEL32|ADVAPI32|USER32|SHELL32|ole32|OLEAUT32|bcrypt|ntdll)\.dll$' -and
        $_ -notmatch '^api-ms-win-' -and $_ -notin $libraries })
    if ($foreign) { throw "$library imports $($foreign -join ', '), which Windows does not have" }
}

# The headers software_frames.cpp and the C++ app's playback (cpp/app/
# ffmpeg_api.h) include, as the compiler finds them.
$include = (Resolve-Path (Join-Path $install 'include')).Path.Replace('\', '/')
$native = (Join-Path $projectDirectory 'native').Replace('\', '/')
$playback = (Join-Path $projectDirectory 'cpp/app/ffmpeg_api.h').Replace('\', '/')
# Forward slashes throughout: the list's lines end in " \", the separator.
$listed = & g++ -std=c++17 -MM -I $native -I "$native/vulkan" -I $include "$native/software_frames.cpp" -x c++-header $playback
if ($LASTEXITCODE -ne 0) { throw 'finding the headers software_frames.cpp and ffmpeg_api.h include failed' }
$used = @(($listed -join ' ') -split '\s+' | Where-Object { $_.StartsWith("$include/") } |
    ForEach-Object { $_.Substring($include.Length + 1) } | Sort-Object -Unique)
if (-not $used) { throw 'software_frames.cpp includes no header of FFmpeg''s' }
if (Test-Path $headers) { Remove-Item -Recurse -Force $headers }
foreach ($header in $used) {
    $target = Join-Path $headers "include/$header"
    New-Item -ItemType Directory -Path (Split-Path $target -Parent) -Force | Out-Null
    Copy-Item (Join-Path $include $header) $target
}
# The libraries' exports, from which the C++ app's build makes the import
# libraries MSVC links with (cpp/app/CMakeLists.txt).
New-Item -ItemType Directory -Path (Join-Path $headers 'lib') -Force | Out-Null
foreach ($library in $libraries) {
    $name = [IO.Path]::GetFileNameWithoutExtension($library)  # avcodec-63
    $folder = 'lib' + ($name -replace '-\d+$', '')             # libavcodec
    Copy-Item (Join-Path $work "ffmpeg-$version/$folder/$name.def") (Join-Path $headers "lib/$name.def")
}
Copy-Item $licence (Join-Path $headers 'LICENSE.ffmpeg.txt') -Force

Write-Host "FFmpeg $version's libraries in $output, $($used.Count) headers in $headers"
Write-Host "  shaders compiled by $((& glslc --version | Select-Object -First 1))"
foreach ($library in $libraries) { Write-FileHash (Join-Path $output $library) }

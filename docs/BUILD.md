# Building the Distributable Package

Create a self-contained Windows release zip with:

```powershell
./scripts/build_release.ps1 -QtPath C:\Qt\6.12.0\msvc2022_64
```

| Output | Typical Size / Path |
| --- | --- |
| Unpacked folder | ~140 MB |
| Release zip | ~39 MB |
| Default location | `%LOCALAPPDATA%\VideoMetricsLab-build\cpp\` |

Pass `-OutputRoot <path>` to change the output directory, or `-AllowLocalLibvmaf` for local testing against a development build of `libvmaf-fast` (official releases require a published `libvmaf-fast` release; see [RELEASING.md](RELEASING.md)).

## Prerequisites & Compiler Notes

- Same prerequisites as [cpp/README.md](../cpp/README.md): Visual Studio 2022 (or Build Tools with C++), CMake 3.25+, Qt 6.12.0 (MSVC 2022 + `qttranslations`), MinGW-w64 `g++` on `PATH` (for native helper DLLs), and `ffmpeg.exe` / `ffprobe.exe` on `PATH` (for the post-build self-test).
- **Use MSVC for the app itself:** The `windows` CMake preset automatically selects Visual Studio's MSVC compiler from any shell. If you use another generator such as Ninja, configure from an **x64 Native Tools Command Prompt for VS 2022** (`vcvars64`); otherwise CMake may pick up MinGW `g++` from `PATH`, which causes `vml-cli` to load mismatched GCC runtimes and fail silently.
- **Why output goes to `%LOCALAPPDATA%`:** Repositories often live inside OneDrive folders, where writing build packages triggers continuous uploads and file-lock errors. (`cpp/build/` is gitignored.)

## What `build_release.ps1` Does

1. Compiles all native helper DLLs from the current commit's source.
2. Builds `VideoMetricsLab.exe` and `VideoMetricsLab-cli.exe` in Release mode.
3. Copies Qt DLLs/plugins, Qt translations, Microsoft C++ runtime DLLs, and `resources/` into the staging folder.
4. Verifies every imported DLL is either bundled or part of Windows, and checks that no bundled binary leaks local user paths.
5. Runs `VideoMetricsLab.exe --self-test --quiet` and `VideoMetricsLab-cli.exe devices` in an isolated profile.
6. Archives the verified folder into a zip.

## Bundled Components

Exact pinned versions and commits for Windows and macOS are tracked in `scripts/pins.json`.

- **Executables (`VideoMetricsLab.exe`, `VideoMetricsLab-cli.exe`):** Share the same core engine; the CLI binary links as a console subsystem so it prints to terminals. Both also serve as the isolated subprocess host (`--vml-isolated`) for GPU scoring.
- **Qt 6.12.0 & MSVC runtime:** Core, Gui, Widgets, Network, Windows platform/style plugins, GIF/ICO/JPEG image plugins, schannel TLS plugin, and `translations\qtbase_*.qm` for all supported UI languages (deployed as replaceable LGPL DLLs via `windeployqt`). Unused Qt components (D3D shader compilers, software OpenGL, TUIO touch, network info, insecure TLS) are excluded. Microsoft's C++ runtime DLLs are bundled so no redistributable installer is required.
- **`d3d11_tonemap.dll`:** Video Compare's Direct3D 11 presenter (NV12/P010 → RGB, HDR pass-through or SDR tone-mapping). Built from `native/d3d11_tonemap.cpp` by `scripts/build_d3d11_tonemap.ps1`.
- **`software_frames.dll` & bundled decoder libraries (`resources/tools/ffmpeg/`):**
  - In-process software decoder (`native/software_frames.cpp`) that feeds frames directly to GPU metrics and CPU PSNR/SSIM/XPSNR without FFmpeg pipe bottlenecks.
  - For 12-bit comparisons, including ProRes 4444, the software decoder (ProRes, DNxHR, HEVC) or external FFmpeg supplies 12-bit frames. Built-in VMAF v0.6.1 and NEG use Vulkan after a separate 12-bit device check, with motion and ADM rounded as on the CPU. If the check fails, scoring stays on the CPU.
  - Supports H.264, HEVC, VVC, VP9, MPEG-2, FFV1, DNxHD and DNxHR (CPU), and ProRes 422 (CPU or Vulkan GPU on discrete cards; control via `VML_VULKAN_PRORES=0|1`) in 4:2:0, 4:2:2, and 4:4:4 at 8-bit and 10-bit.
  - Uses committed LGPL builds of **FFmpeg 9.0.3 libraries** (`avcodec-63`, `avformat-63`, `avutil-61`, `swresample-7`, `swscale-10`) with **VVdeC** (`libvvdec`) linked statically for accurate VVC H.274 film grain (`scripts/build_ffmpeg_decoders.ps1`), **dav1d 1.5.5** (`dav1d.dll`, `scripts/build_dav1d.ps1`) for AV1, and **splot** (`splot.dll` / `splot-x86-64-v2.dll`, `scripts/build_splot.ps1`) for AV2.
  - Unsupported codecs, scaled software paths, or damaged streams fall back to external FFmpeg pipes (force with `VML_SOFTWARE_DECODE=ffmpeg`, except VVC with H.274 grain which always decodes through `software_frames.dll` / `grain_feed.cpp`).
- **Hardware frame decoders (`nvdec_frames.dll`, `vpl_frames.dll`, `amf_frames.dll`, `mf_frames.dll`):**
  - Built by `scripts/build_gpu_frames.ps1` (MinGW-w64 `g++`; automatically rebuilt by CMake when sources change).
  - Load vendor driver libraries dynamically at runtime (`nvcuda.dll`/`nvcuvid.dll`, `libvpl.dll`, `amfrt64.dll`)—no vendor SDKs or CUDA runtime are shipped.
  - Decode 4:2:0 (8/10-bit) plus hardware-supported 4:2:2 and 4:4:4 on NVIDIA and Intel GPUs. Intel and AMD decoders scale 4:2:0 via a Direct3D 11 compute shader (`native/d3d11_scale.h`, compiled at runtime by Windows' `d3dcompiler_47.dll`).
- **Experimental GPU VVC decoder (`resources/native/vvdecvk_frames.dll`):** Built from [vvdec-vulkan](https://github.com/4KVCD/vvdec-vulkan) using `scripts/build_vvdecvk_frames.ps1` (requires MinGW-w64 `g++`, Slang, and Khronos Vulkan-Headers; not committed in git, required by `build_release.ps1`).
- **Vship-fast (`resources/tools/vship/vulkan/`):** Fork of Vship ([Vship-fast](https://github.com/4KVCD/Vship-fast)) for Vulkan GPU SSIMULACRA2, Butteraugli, and CVVDP on NVIDIA, AMD, Intel, and Apple Silicon (`scripts/build_vship_vulkan.ps1`). Stock Vship Vulkan/CUDA/HIP builds are also kept for fallback/compatibility.
- **libvmaf-fast (`resources/tools/libvmaf/libvmaf.dll`, `resources/tools/vmaf_vulkan/vmaf_vulkan.dll`):** Committed builds from [libvmaf-fast](https://github.com/4KVCD/libvmaf-fast) providing Vulkan VMAF/VMAF v1/HDR VMAF/CAMBI/CIEDE2000/MS-SSIM, CUDA VMAF fallback on NVIDIA, and SIMD-accelerated CPU VMAF/PSNR/SSIM/XPSNR. Developed locally via `scripts/build_libvmaf_fast_local.ps1` and updated for releases via `scripts/fetch_libvmaf_fast.ps1`. Both `libvmaf` and `Vship` run inside `--vml-isolated` subprocesses so driver crashes fall back cleanly.

## Why External FFmpeg Is Not Bundled

`ffmpeg.exe` and `ffprobe.exe` are located at runtime (Settings, `PATH`, or common install directories) rather than bundled:

- A `libvmaf`-enabled FFmpeg adds ~80 MB to the download.
- Redistribution requires auditing the exact GPL/nonfree build configuration and linked codecs.
- Users comparing encoders generally prefer to keep their own trusted FFmpeg build so scores agree with their standalone CLI runs.

## Verifying a Build

```powershell
.\VideoMetricsLab.exe --self-test
```

Checks FFmpeg, bundled libraries, hardware/software decoders, D3D11 presenter, Qt/TLS, isolated GPU worker, Vship, and Vulkan VMAF/VMAF v1. Writes the report to `~\.videometricslab\self-test.txt` (`--quiet` suppresses the UI dialog and returns an exit code). A missing DLL often silently triggers a slower fallback rather than a crash—always check the self-test output.

## Ubuntu desktop

### Native playback and scoring package

From the repository root on Ubuntu 26.04 x86-64, run `bash scripts/build_linux.sh` with a fresh checkout. Use the development packages listed below plus Git, curl, Meson, NASM, Autotools, patchelf, glslc, Slang's `slangc`, Rust with Cargo, and the development headers for Vulkan, EGL, OpenGL, libdrm, VA-API, PulseAudio, systemd, libplacebo 7, ffnvcodec, zimg and SDL2. The build detects CUDA 13 through `nvcc` and ROCm 7 through `hipcc`. Keep both on PATH to build all engines.

The script builds the pinned dependencies in a temporary directory, stages the installation for CTest and writes Debian packages in `cpp/build/linux-desktop`. Use the script's patched FFmpeg build for native playback. Its Vulkan frame allocator and release function must match. Install the main package with `sudo apt install ./cpp/build/linux-desktop/videometricslab_*.deb`. For the optional AMD engine, also install `./cpp/build/linux-desktop/videometricslab-hip_*.deb`. Run `VideoMetricsLab --self-test --quiet` and `vml-cli --version` from outside the checkout.

On supported Linux desktops, Video Compare samples ProRes 422 10-bit Vulkan images and VVC 4:2:0 linear images directly. Both require a compatible Vulkan surface and a shared playback device. The VVC handover also needs exportable linear images and a matching decoder device and driver. WSL keeps the software decoder for these codecs. Check the active video's memory field for `Vulkan images` to distinguish direct playback from a host upload.

### Desktop with external media tools

Use the desktop preset when a working Qt application is required. Configuration fails if the window would be omitted. The plain `linux` preset remains available for command-line builds. Build the development package on the distribution you intend to run it on. The following example uses Ubuntu 26.04, GCC 15 and Qt 6.10.

```sh
sudo apt install build-essential cmake ninja-build qt6-base-dev qt6-translations-l10n dpkg-dev
cd cpp
cmake --preset linux-desktop -DVML_LINUX_FFMPEG_DIR=/absolute/path/to/ffmpeg/bin
cmake --build --preset linux-desktop-release --parallel
ctest --preset linux-desktop-release
(cd build/linux-desktop && cpack -C Release -G DEB)
```

The supplied directory must contain runnable Linux builds of `ffmpeg`, `ffprobe` and `ffplay` version 9 or newer. Ubuntu 26.04 ships 8.0.1. For a local build, use the archive and checksum in `scripts/pins.json`, install `nasm pkg-config zlib1g-dev libsdl2-dev libzimg-dev` and run these commands in the extracted FFmpeg source.

```sh
./configure --prefix="$PWD/local" --disable-doc --disable-debug --disable-autodetect \
    --enable-pthreads --enable-sdl2 --enable-ffplay --enable-libzimg --enable-zlib
make -j"$(nproc)"
make -j"$(nproc)" install
```

Pass that build's absolute `local/bin` path above. CPack includes the three programs privately and collects their shared-library dependencies. Settings can override this folder. Without a private build the package depends on a distribution FFmpeg 9+ package. To switch back, configure with `-DVML_LINUX_FFMPEG_DIR=` to clear the cached folder.

Install the specific generated file with `sudo apt install ./build/linux-desktop/<package>.deb`. Open VideoMetricsLab from the desktop menu and run `vml-cli devices --diagnose`. Check a short comparison with `--cpu --no-gpu-decode -m 3ssim`, inspect the exported frame numbers and try playback with a local clip. Remove the package with `sudo apt remove videometricslab`.

The external-tools package includes models and translations. It requires separate installation and verification of scoring libraries and vendor GPU engines. A desktop launch in a VM verifies neither GPU decoding nor GPU scoring. Check distribution rights and dependencies separately before redistribution.

## Releasing

Follow [RELEASING.md](RELEASING.md) and review [THIRD_PARTY.md](THIRD_PARTY.md) before publishing. Because Windows executables are unsigned, SmartScreen warns on first launch (**More info → Run anyway**); note this in release announcements.

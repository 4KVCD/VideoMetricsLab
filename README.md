# VideoMetricsLab

**All 23 video quality metrics GPU-accelerated on NVIDIA, AMD, Intel, and Apple Silicon—plus 120 fps 4K HDR compare, worst-frame analysis, BD-rate, and a scriptable CLI.**

[Download v3.4 (Windows & macOS)](https://github.com/4KVCD/VideoMetricsLab/releases/latest) · [Website](https://4kvcd.github.io/VideoMetricsLab/) · [User Guide](docs/USER_GUIDE.md) · [CLI Reference](docs/CLI.md) · [Changelog](CHANGELOG.md) · [Discussions](https://github.com/4KVCD/VideoMetricsLab/discussions)

VideoMetricsLab is a free, open-source native C++ app for Windows and macOS that calculates 23 video quality metrics—including VMAF, HDR VMAF, SSIMULACRA2, Butteraugli, ColorVideo VDP, 3-SSIM, HDR PSNR/SSIM/MS-SSIM, MS-SSIM, CAMBI, CIEDE2000, PSNR, SSIM, and XPSNR—with all 23 metrics accelerated on NVIDIA, AMD, Intel, and Apple GPUs with zero accuracy shortcuts.

## What's New in v3.4

- **Four new metrics (23 total):** **3-SSIM** weights errors in edges, textures, and smooth areas separately; **HDR PSNR**, **HDR SSIM**, and **HDR MS-SSIM** (PU21) measure HDR10 video in human visual brightness space.
- **All 23 metrics on the GPU:** PSNR, PSNR YUV, SSIM, SSIM YUV, XPSNR, and PSNR-HVS-M now run on Vulkan—up to **44% faster** at 4K (422 → 606 fps on RTX 5090) with **36–80% less CPU usage** and shared decoding alongside VMAF.
- **Major UI & usability polish:** A single **Calculate metrics on** control replaces up to nine compute dropdowns, **CPU threads** governs every CPU metric, **Lead** is renamed to **Start offset**, nearly 200 tooltips and messages were rewritten across 20 languages, and accidental scroll-wheel edits and over a dozen layout/high-DPI bugs were fixed.
- **Up to 3.1× faster 12-bit & ProRes scoring:** 4K ProRes 4444 multi-metric scoring is **2.8× faster** (15.6 → 5.6 s) with less than half the RAM; 12-bit VMAF + NEG is up to **3.1× faster** (97 → 302 fps) on AMD Radeon 780M.
- **More accurate PSNR-HVS-M & faster Video Compare:** Precise accumulation eliminates libvmaf's rounding drift on CPU and GPU, and 4K HEVC keyframe jumps are up to **2.2× faster** (77 → 36 ms on Radeon 780M; 68 → 42 ms on RTX 5090).
- **Extensive architectural refactoring:** Over 200 commits unified the scoring, retry, playback, caching, and export pipelines, replaced Google Highway with native SIMD, and removed thousands of lines of duplicated code.

See the full [changelog](CHANGELOG.md).

## Faster Than FFmpeg's libvmaf Filter

Measured on a 4K HDR10 HEVC pair (3840×2160) on a typical gaming PC (RTX 3070 + Core i7-10700), producing identical scores:

| Workload | vs. FFmpeg Default | vs. FFmpeg (16 Threads) |
|---|---|---|
| **VMAF** | **>70x GPU** (3.4 → 239 fps, decoder-limited)<br>**7x CPU** (3.4 → 23.8 fps) | **>11x GPU** (21.6 → 239 fps, decoder-limited) |
| **VMAF + PSNR + SSIM + MS-SSIM** | **236x GPU** (0.5 → 119 fps)<br>**21x CPU** (0.5 → 10.4 fps) | **30x GPU** (4.0 → 119 fps)<br>**2.6x CPU** (4.0 → 10.4 fps) |
| **XPSNR** | *Multithreaded by default in FFmpeg* | **>6.9x** (35 → 243 fps, decoder-limited) |
| **PSNR** | *Multithreaded by default in FFmpeg* | **>2.2x** (116 → 251 fps, decoder-limited) |

*Measured with v3.1.1 against FFmpeg (libvmaf) once started; v3.2 CPU scoring is even faster. "Decoder-limited" means the RTX 3070's single hardware decoder (shared by both videos) is saturated—the metric itself is faster than shown.*

## All 23 Metrics

Score any number of test encodes in one run. Every CPU metric is SIMD-optimized (AVX2, AVX-512, NEON) and GPU metrics use custom Vulkan shaders across NVIDIA, AMD, Intel, and Apple GPUs. YUV metrics can also display separate Y, U, and V columns.

| Metric | Runs On | CPU vs. Stock | GPU vs. Stock | How It's Accelerated |
|---|---|---|---|---|
| **VMAF v0.6.1** & **VMAF NEG** | CPU & GPU | **2.0–2.1x** | **10.3–14.4x** *(3.2–4.4x vs. libvmaf CUDA)* | Custom exact-integer Vulkan shaders + direct GPU decoder handover + shared NEG/multi-model features; AVX2/AVX-512/NEON SIMD on CPU |
| **VMAF v1** | CPU & GPU | **2.0–2.1x** | **9.6–15.6x** | All features (ADM3, motion3, CAMBI, SpEED) ported to Vulkan across all 4 GPU makers; faster SpEED solver & SIMD on CPU |
| **HDR VMAF** | CPU & GPU | **1.5x** | **13.8x** | GPU-side PQ/HDR color conversion + Vulkan feature shaders + direct decoder handover; fused NEON conversion on Apple Silicon |
| **VMAF YUV (6:1:1)** | CPU & GPU | — | — | Single shared Vulkan context across Y, U, and V with direct GPU decoder copies (no stock implementation) |
| **SSIMULACRA2** | CPU & GPU | **1.8–2.7x** | **Up to 1.6x** | Optimized Vulkan compute shaders + direct VRAM handover + shared pass with VMAF; multithreaded in-app C++ CPU engine (no external tools) |
| **Butteraugli** | CPU & GPU | **1.8–2.7x** | **1.75–2.5x** | Optimized Vulkan shaders + direct VRAM handover + shared pass with VMAF; parallelized 3-norm & vectorized CPU passes (up to 3.2 GB less RAM) |
| **ColorVideo VDP** | GPU Only | — | **1.6–2.4x** | Optimized Vulkan compute shaders + direct VRAM handover + single-pass sharing alongside VMAF |
| **3-SSIM** | CPU & GPU | — | — | Vulkan shaders + direct GPU decoder handover; AVX2/AVX-512/NEON SIMD on CPU |
| **HDR PSNR**, **HDR SSIM** & **HDR MS-SSIM** | CPU & GPU | — | — | One perceptual brightness (PU21) conversion shared by all three; Vulkan shaders, AVX2/AVX-512/NEON SIMD on CPU |
| **MS-SSIM** & **MS-SSIM YUV** | CPU & GPU | **4.2–4.7x** | **25.3–36.8x** | Custom multi-scale Vulkan shaders + direct GPU decoder handover; AVX2/AVX-512/NEON SIMD + shared helper threads on CPU |
| **CAMBI** | CPU & GPU | **4.7–5.1x** | **9.0–11.8x** | Rewritten Vulkan shaders with GPU-side pooling & Apple/Intel-tuned passes; run-length SIMD column counting on CPU |
| **CIEDE2000** | CPU & GPU | **13.4–14.8x** | **100–126x** | Custom Vulkan color-difference shader + direct GPU decoder handover; AVX2/AVX-512/NEON SIMD + identical-pixel skipping on CPU |
| **XPSNR** | CPU & GPU | **7.4–7.9x** | — | Custom Vulkan compute shader with shared GPU decode + AVX2/AVX-512/NEON SIMD on CPU |
| **PSNR-HVS-M (8:1:1)** | CPU & GPU | **3.6–5.0x** | — | Vulkan shader and AVX2/AVX-512/NEON SIMD kernels; sums each frame precisely, so scores are more accurate than libvmaf's (up to 0.06 dB lower) |
| **SSIM** & **SSIM YUV (6:1:1)** | CPU & GPU | **6.3–10.2x** | — | Custom Vulkan compute shader with shared GPU decode + AVX2/AVX-512/NEON SIMD on CPU |
| **PSNR**, **PSNR YUV (6:1:1)** & **avg. dB** | CPU & GPU | **1.2–1.7x** | — | Custom Vulkan compute shader with shared GPU decode + AVX2/AVX-512/NEON SIMD on CPU (supports both avg. MSE and avg. dB) |

*v3.2 speedups measured on an RTX 5090 + Core Ultra 9 285K (24 threads) on 1080p & 4K lossy encodes of Big Buck Bunny (4K HDR10 for HDR VMAF), excluding startup, against FFmpeg 9.0.1's libvmaf and xpsnr filters (PSNR/SSIM: per-thread CPU time, as decoding limits whole runs), libjxl tools, and stock Vship Vulkan. Powered by [libvmaf-fast](https://github.com/4KVCD/libvmaf-fast) and [Vship-fast](https://github.com/4KVCD/Vship-fast).*

## Features

**Native Decoding & Alignment**
- **Hardware & in-app decoding:** H.264, HEVC, AV1, VP9, VVC, AV2, ProRes 422/4444, DNxHD/DNxHR, 4:2:2 & 4:4:4 (8/10/12-bit), raw `.266`/`.265`/`.yuv` streams, plus an experimental GPU VVC decoder on Windows.
- **Automatic video alignment:** GPU-accelerated content matching automatically aligns videos with different lengths, start offsets, different releases, or short clips cut from a full film.
- **Smart black-bar & shifted-crop detection:** HandBrake-accurate auto detection (with automatic shifted-crop alignment), Source-only mode, or manual crops.
- **Film grain & resolution tests:** Score VVC, AV1, and AFGS1 film grain on or off, and run custom resolution tests up to **27x faster** than FFmpeg.

**120 fps 4K HDR Video Compare**
- **Instant A/B switching:** Hold **S** to toggle seamlessly between the reference and any encode at up to 120 fps in 4K HDR, with 25%–800% zoom on pure black.
- **True HDR & film grain:** Native HDR10/HLG playback on HDR displays, real-time VVC film-grain synthesis, and up to 7.1 surround audio with Bluetooth latency sync.
- **Looping, frame stepping & stills:** Frame-exact seeking, persistent loop ranges (frames or milliseconds), metric-aware worst-frame markers, and batch/native-resolution PNG still exports (`vml-cli stills`).

**Worst Frames & Weak Segments**
- **Dedicated Worst Frames tab:** Pinpoints each encode's 10, 25, or 50 worst dips and weakest stretches on an interactive graph and sortable lists.
- **Custom weak-segment profiles:** Define your own score thresholds or use built-in presets for animation, CGI, grainy film, HDR, and low-bitrate previews.
- **Instant visual inspection:** Double-click any worst frame or weak segment to jump straight to that frame in Video Compare, or step through them directly in Video Compare (`W` toggles frames vs. weak segments).

**Metric Graphs, Bitrate Viewer & BD-rate**
- **Per-frame Metric Graphs:** Persistent per-video colors (with color-blind palette), floating pointer-dodging readout, 2-video difference graphs, Shift+drag frame-range stats, and right-click jump to Video Compare.
- **Bitrate Viewer:** Inspect video-only bitrate by frame, second, or GOP with I/P/B frame markers—without running any metrics.
- **Built-in BD-rate calculator:** Measure exact bitrate savings at equal quality across every metric from scored runs or CSV/JSON files, including partial-range encodes.

**Extensive CLI (`vml-cli`) for Scripts & AI Agents**
- **Full headless parity:** Batch multi-reference runs (`--batch`), `bitrate`, `bdrate`, `align`, `stills`, `report`, and `saved` cache management.
- **Quality gates & tuning:** Fail pipelines automatically with `--require "vmaf>=95"` or `--fail-on-segments`, find bitrates/CRFs with `target`, and compare runs with `diff`.
- **Built for automation & agents:** Machine-readable `describe` schema and `inspect` probe, up-front flag validation, stable exit/error codes, `--progress jsonl`, reusable comparison lists (`--save-list`/`--list`), and JSON Schemas for every output.

**Saved Results, Exports, Alerts & Modern UI**
- **Fast SQLite Saved Results:** Lists 100,000 saved comparisons in ~12 s, survives moved/renamed/remuxed files, and includes **Relocate files** and **Health Reports**.
- **One-click exports & alerts:** Bundle scores, graphs, worst frames, and weak segments as CSV/JSON/ZIP (optionally auto-exported after each run), with Discord, Telegram, Pushover, Slack, Gotify, ntfy, Pushbullet, or webhook notifications.
- **VML Modern UI:** 9 light/dark themes, custom accent colors, 20 languages, customizable keyboard shortcuts (`F1` cheat sheet), full screen-reader accessibility, and crash-isolated GPU worker processes.

## Videos

Configure each test independently, inspect its codec and bitrate, and calculate
multiple quality metrics in one run.

![Videos tab with H.264, HEVC, AV1 and VVC test encodes, and the Film grain option](docs/screenshots/01-videos.png)

## Metric graphs

Compare real per-frame curves and distribution statistics. The frame readout
shows both test values and their signed delta at the same moment.

![VMAF graph, statistics, and per-frame delta for two test encodes](docs/screenshots/02-metric-graphs.png)

## Worst Frames

See each encode's worst frames and weak stretches on a graph and in lists, and step through them in Video
Compare.

![Worst Frames tab with the VVC encode's lowest-scoring frames and weak stretches](docs/screenshots/06-worst-frames.png)

## Video Compare

Switch instantly between the reference and test encodes during playback, or
seek to an exact frame for close inspection.

![Frame-exact Video Compare view with keyboard controls](docs/screenshots/03-video-compare.png)

## Bitrate Viewer

Analyze video-only bitrate independently by frame, second, or GOP.

![Bitrate Viewer results for two test encodes](docs/screenshots/04-bitrate-viewer.png)

## BD-rate

See how much bitrate one encoder saves over another at the same quality, for every metric, from videos you
have scored or a CSV file.

![BD-rate tab with x265 against x264 on four test clips, and one clip's rate curves](docs/screenshots/05-bd-rate.png)

## Saved Results

Every comparison you have scored, to open, export or delete without adding the videos again.

![Saved Results tab listing the scored comparisons of the four test encodes](docs/screenshots/07-saved-results.png)

## Quick start

### Desktop app
1. Select a reference video.
2. Add one or more test videos.
3. Choose the metrics to calculate.
4. Click **Calculate metrics**.

Results appear in the video table and Metric Graphs tab as each test finishes. Video Compare and Bitrate Viewer can also be used without calculating metrics.

### Command line (`vml-cli`)

```bash
# Score multiple encodes with a quality gate and JSON output
vml-cli compare source.mkv encode_*.mkv \
  -m vmaf,ssimulacra2,cvvdp --require "vmaf>=95" --json results.json

# Check alignment or inspect video metadata before scoring
vml-cli align source.mkv clip.mkv
vml-cli inspect source.mkv --json

# Machine-readable CLI schema for scripts and AI agents
vml-cli describe
```

For detailed instructions, see the [User Guide](docs/USER_GUIDE.md).

## Install

### Packaged release

Download the Windows or macOS zip from the [latest release](https://github.com/4KVCD/VideoMetricsLab/releases/latest),
extract it, and run `VideoMetricsLab.exe` (Windows) or `VideoMetricsLab.app`
(macOS). The macOS app is not notarized: the first time, open it from System
Settings > Privacy & Security > Open Anyway.

The app requires **FFmpeg 9 or newer with libvmaf**. FFmpeg is not bundled. On Windows, when it is not on `PATH`, the
app offers to download it (the latest stable full Windows build from Gyan, checked against its published
SHA-256) or to locate it. On macOS, `brew install ffmpeg-full` installs it (with zscale, which HDR video needs to be
shown in SDR).

### Build from source

Requires Visual Studio 2022, CMake 3.25+, Qt 6.12 and MinGW-w64; see the
[contributing guide](CONTRIBUTING.md):

```powershell
./scripts/build_release.ps1 -QtPath C:\Qt\6.12.0\msvc2022_64
```

## Requirements

- Windows 10 or 11, or macOS 14.4 or later on Apple silicon
- FFmpeg 9+ with `ffmpeg`, `ffprobe`, and `libvmaf`
- On Windows, an optional NVIDIA, Intel, or AMD GPU for hardware decoding and
  the GPU metrics

## Development

```powershell
cd cpp
cmake --preset windows -DCMAKE_PREFIX_PATH=C:/Qt/6.12.0/msvc2022_64
cmake --build --preset windows-release
ctest --preset windows-release
```

Build the distributable with `./scripts/build_release.ps1`. See the
[build guide](docs/BUILD.md) and [contributing guide](CONTRIBUTING.md) for more.

## Documentation

[User Guide](docs/USER_GUIDE.md) ·
[CLI Reference](docs/CLI.md) ·
[Troubleshooting](docs/TROUBLESHOOTING.md) ·
[Known Issues](docs/KNOWN_ISSUES.md) ·
[Architecture](docs/ARCHITECTURE.md) ·
[Changelog](CHANGELOG.md) ·
[Security](SECURITY.md)

## License

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 **4KVCD**.
Third-party components retain their own licenses; see
[Third-Party Notices](docs/THIRD_PARTY.md).

### ❤️ Enjoying VideoMetricsLab?

If VideoMetricsLab has been useful to you, I'd love to hear from you!

[💬 Leave a comment / say thanks](https://github.com/4KVCD/VideoMetricsLab/discussions)

You can also ⭐ star the repository — it helps me know people are finding the project useful.

## Changelog

See the [changelog](CHANGELOG.md) for what changed in each version.

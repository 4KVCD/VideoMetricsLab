# VideoMetricsLab

Calculate up to 19 video quality metrics, among them VMAF, HDR VMAF, SSIMULACRA2, Butteraugli, ColorVideo VDP, MS-SSIM, CAMBI, CIEDE2000, PSNR, SSIM and XPSNR, on NVIDIA, AMD, Intel and Apple GPUs. Compare encodes with frame-exact playback that switches between the source and each encode instantly to easily spot differences.

VideoMetricsLab v3.0 is a major update that adds 10 new metrics (HDR VMAF, MS-SSIM, CAMBI, CIEDE2000, and various YUV metrics), a brand new UI with lots of functionality improvements, significantly faster SIMD implementations for all CPU metrics, a Worst Frames tab, a Saved Results tab for every score you have saved, one-click saves and exports, notifications when a run ends, keyboard shortcuts and full keyboard use (with Windows' contrast themes and Text size followed, and every control named for screen readers), a command line built for scripts and pipelines (exit codes, quality gates, `target` and `diff`, JSON progress, and a JSON Schema for every file), and fixes many bugs. See the [changelog](CHANGELOG.md).

## Extensive CPU and GPU optimizations on all metrics on NVIDIA, AMD, Intel, and Apple

19 metrics, each calculated for any number of test videos in one run, on the GPU where it can, or on the CPU if you choose. Every CPU metric is SIMD optimized (AVX2 on x86, NEON on ARM), and the GPU versions are custom-written and optimized in Vulkan, for NVIDIA, AMD, Intel and Apple GPUs alike. All metrics give the same output as the original implementation with no shortcuts that change scores slightly for speed.

- **VMAF v0.6.1**, Netflix's perceptual quality score, with models for standard and 4K viewing. Up to **1.4x to 1.5x** faster on CPU, **9.8x to 12.9x** faster on GPU compared to stock implementation, and **3.2x to 4.4x** faster than libvmaf's CUDA on NVIDIA.
- **VMAF NEG**, VMAF that doesn't reward sharpening or contrast boosts. The same speed-ups as VMAF.
- **VMAF v1**, Netflix's newer VMAF, including models for standard, phone, 4K and HFR viewing. Up to **1.6x to 1.9x** faster on CPU, **7.8x to 14.8x** faster on GPU compared to stock implementation.
- **HDR VMAF**, Netflix's VMAF for HDR10 video, including models for standard, phone, 4K and HFR viewing. Up to **1.3x** faster on CPU, **12.4x** faster on GPU compared to stock implementation.
- **PSNR** of the luma, and **PSNR YUV** of the Y, U and V planes weighted 6:1:1, by their mean error or their mean dB. Up to **1.2x to 1.7x** faster on CPU compared to stock implementation.
- **SSIM** of the luma, and **SSIM YUV** of the Y, U and V planes weighted 6:1:1. Up to **6.3x to 10.2x** faster on CPU compared to stock implementation, which has no SSIM YUV.
- **XPSNR**, PSNR weighted by how busy each part of the picture is. Up to **4.6x to 6.9x** faster on CPU compared to stock implementation.
- **SSIMULACRA2**, a perceptual score made for modern codecs' artifacts, from the JPEG XL team. Up to **1.8x to 2.7x** faster on CPU than libjxl's tools, with far less memory, and up to **1.6x** faster on GPU than Vship.
- **Butteraugli**, a perceptual distance: how visible the worst differences are. Up to **1.8x to 2.7x** faster on CPU than libjxl's tools, **1.75x to 2.5x** faster on GPU than Vship.
- **ColorVideo VDP**, how visible the differences are on the display you choose, in color and HDR, scored for the displays you pick or automatically HDR or SDR to match the video. GPU only, **1.6x to 2.4x** faster than Vship.
- **MS-SSIM**, SSIM at several scales. Up to **3.5x to 4.5x** faster on CPU, **23.5x to 38.5x** faster on GPU compared to stock implementation.
- **MS-SSIM YUV**, MS-SSIM of the Y, U and V planes, weighted 6:1:1, on CPU and GPU (no stock implementation).
- **PSNR-HVS-M**, PSNR weighted by what the eye sees and what detail masks. Up to **3.1x to 4.1x** faster on CPU compared to stock implementation.
- **CAMBI**, Netflix's banding measure, of the test video alone. Up to **2.1x to 2.4x** faster on CPU, **8.2x to 10.7x** faster on GPU compared to stock implementation.
- **CIEDE2000**, the color difference ΔE. Up to **4.6x to 5.5x** faster on CPU, **74x to 81x** faster on GPU compared to stock implementation.
- **VMAF YUV**, VMAF of the Y, U and V planes, weighted 6:1:1, on CPU and GPU (no stock implementation).

The YUV metrics can show their separate Y, U and V scores in columns of their own. Stock implementation: FFmpeg 9.0.1's libvmaf filter (Netflix's libvmaf) and its xpsnr filter, with all 24 threads of a Core Ultra 9 285K (PSNR and SSIM: the metric's own CPU time per 1080p and 4K 10-bit frame on one thread, as the decoder sets the speed of a whole run of either); the GPU figures are the app on an RTX 5090 against stock on that CPU, since stock has no GPU version of these metrics. A 1080p and a 4K 10-bit pair of lossy encodes (an HDR10 pair for HDR VMAF), times without process start-up. SSIMULACRA2, Butteraugli and ColorVideo VDP are compared with libjxl's tools and stock Vship's Vulkan build. VMAF and VMAF v1 on the GPU come from [libvmaf-fast](https://github.com/4KVCD/libvmaf-fast), SSIMULACRA2, Butteraugli and ColorVideo VDP from [Vship-fast](https://github.com/4KVCD/Vship-fast).

## Features

**Scoring**
- Film grain scored as viewers see it, or without it: VVC, AV1 and AFGS1 grain, at any bit depth.
- Resolution tests: how a video scores scaled down and back up, at any size, with your choice of scaling algorithm, up to **27x** faster than with FFmpeg's libvmaf on the CPU.
- Stock Vship for any video you choose or when Vship-fast fails, on Vulkan, HIP (AMD) or CUDA (NVIDIA).
- GPU video decoding, with software decoding for the rest: VVC with Fraunhofer's VVdeC, **1.4x-2.3x** faster than FFmpeg's VVC decoder, AV2 with splot, **3x-4x** faster than dav2d at 10 bits, and an experimental GPU VVC decoder on Windows, which hands its pictures to the GPU metrics without a trip through system memory.

**Compare and inspect**
- Frame-exact playback that switches instantly between the source and each encode (hold **S**), with zoom, at up to 120 fps in 4K HDR, in HDR on an HDR display, with film grain shown as it is scored and the soundtrack, up to 7.1.
- Metric curves, statistics and per-frame scores (per second for ColorVideo VDP), with each metric's best and worst results highlighted.
- Statistics for any range of frames: Shift+drag across a graph.
- Bitrate by frame, second or GOP, with each frame's type (I, P or B).
- A difference graph for 2 videos' scores and bitrate.
- Worst Frames: each encode's worst frames and weak stretches on a graph and in lists you can sort, with weak-segment rules of your own and presets for animation, grainy film, HDR and more; a double-click shows any of them in Video Compare.
- BD-rate calculation: how much bitrate one encoder saves over another at the same quality.

**Workflow**
- Black bars found the way HandBrake finds them, or entered by hand, and resolution mismatches handled automatically.
- Results saved and reloaded automatically, found again after a video is renamed, moved or remuxed; a metric added later is the only one calculated.
- A Saved Results tab lists every comparison you have scored, to open, export or delete without adding the videos again.
- Metric scores for any range of a video, in seconds or frames, instantly if the video has already been scored.
- One-click saves on every graph, table and list, and one Export button for everything (results, per-frame scores, graphs, worst frames) as CSV or JSON, in a .zip file or a folder, also after every run if you like.
- A notification when a run ends: Pushover, Discord, Gotify, ntfy, Pushbullet, Slack, Telegram or a webhook.
- A redesigned window in nine light and dark looks with an accent color of your own, keyboard shortcuts for the main actions, full keyboard and screen-reader use, in 20 languages.
- Drag and drop videos, sort and reorder the list and the metric columns.
- Raw video files such as .266 open directly, with their frame rate read from the stream.
- A command line, `VideoMetricsLab-cli`, for scripts: comparisons, bitrate and BD-rate, quality gates that fail a run below a score, `target` to find the bitrate or CRF that reaches a score, saved results, JSON progress and exit codes a script can act on. It also reads raw video streams and .yuv files.
- A native C++ app.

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

1. Select a reference video.
2. Add one or more test videos.
3. Choose the metrics to calculate.
4. Click **Calculate metrics**.

Results appear in the video table and Metric Graphs tab as each test finishes.
Video Compare and Bitrate Viewer can also be used without calculating metrics.

For detailed instructions, see the [User Guide](docs/USER_GUIDE.md).

## Install

### Packaged release

Download the Windows or macOS zip from the [latest release](https://github.com/4KVCD/VideoMetricsLab/releases/latest),
extract it, and run `VideoMetricsLab.exe` (Windows) or `VideoMetricsLab.app`
(macOS). The macOS app is not notarized: the first time, open it from System
Settings > Privacy & Security > Open Anyway.

The app requires **FFmpeg 9 or newer with libvmaf**. FFmpeg is not bundled. On Windows, when it is not on `PATH`, the
app offers to download it (the latest stable build from the FFmpeg-Builds project, checked against its published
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

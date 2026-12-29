# Changelog

## v3.4

v3.4 adds four new quality metrics (3-SSIM, HDR PSNR, HDR SSIM, and HDR MS-SSIM) and brings GPU Vulkan acceleration to the remaining seven existing metrics (PSNR, PSNR YUV, PSNR YUV avg. MSE, SSIM, SSIM YUV, XPSNR, and PSNR-HVS-M)—so all 23 metrics in the app can now run on the GPU—alongside broad UI and usability polish, up to 3.1× faster 12-bit and ProRes scoring, higher PSNR-HVS-M accuracy than Netflix's libvmaf, faster Video Compare seeking, and an extensive architectural refactoring across the codebase.

### Highlights
- **Major UI & usability polish across the board:** A single **Calculate metrics on** control replaces up to nine separate compute dropdowns, **CPU threads** now governs every CPU metric, **Lead** is renamed to **Start offset**, nearly 200 tooltips, labels, and CLI messages were rewritten across all 20 languages, scrolling over closed dropdowns or number boxes no longer changes settings by accident, and over a dozen layout, high-DPI, popup, and theming bugs were fixed.
- **Four new metrics (23 total):** Adds **3-SSIM** (weighting edge, texture, and smooth-region errors separately) and three perceptually uniform **PU21 HDR metrics** (**HDR PSNR**, **HDR SSIM**, and **HDR MS-SSIM**) for HDR10 video, running on the GPU by default with native SIMD CPU fallbacks.
- **Every metric on the GPU (including PSNR, SSIM, XPSNR, and PSNR-HVS-M):** Up to **44% faster** at 4K with **36–80% less CPU usage**, sharing a single decode pass alongside VMAF and other GPU metrics (including on integrated GPUs).
- **Up to 3.1× faster 12-bit & ProRes scoring:** ProRes 4444 multi-metric scoring is **2.8× faster** with less than half the memory, and 12-bit VMAF + NEG is up to **3.1× faster** on AMD Radeon.
- **More accurate PSNR-HVS-M:** Eliminates intermediate rounding drift found in Netflix's libvmaf on both CPU and GPU so both devices agree to within a few millionths of a dB.
- **Faster Video Compare seeks:** Up to **2.2× faster** jumps between keyframes in 4K H.264 and HEVC by skipping unreferenced frames.
- **Major architectural refactoring:** Over 200 commits unifying the scoring, retry, playback, caching, and export pipelines, replacing Google Highway with native SIMD, and removing thousands of lines of duplicated code.

### New features
- **3-SSIM (3-Component Weighted SSIM):** Splits each frame into edge, textured, and smooth regions and weights structural errors accordingly. Runs on the GPU (Vulkan) by default, with an AVX2/NEON CPU fallback.
- **HDR PSNR, HDR SSIM, and HDR MS-SSIM (PU21):** Perceptually uniform HDR10 (PQ) metrics that map HDR brightness into human visual space before scoring—unlike standard PSNR and SSIM. Runs on the GPU (Vulkan) by default, with an AVX2/NEON CPU fallback.
- **Unified "Calculate metrics on" selector:** Choose **GPU (recommended)**, **CPU**, or **Custom**. Choosing **Custom** opens a scrolling list where every selected metric can be assigned individually—including GPU/CPU/Vship version choices for SSIMULACRA2, Butteraugli, and CVVDP (also available via `--ssimulacra2-on` and `--butteraugli-on` on the CLI).
- **Unified CPU threads:** Replaces the old "libvmaf threads" option with **CPU threads**, controlling thread counts for every metric calculated on the CPU.
- **Discoverable extra metrics:** A one-time hint on **Add/remove metrics** highlights additional metrics hidden by default.

### Accuracy
- **PSNR-HVS-M is now more accurate than Netflix's libvmaf:** libvmaf rounds while accumulating each frame, which makes its scores slightly too high. VideoMetricsLab now accumulates precisely on both CPU and GPU so the two agree to within a few millionths of a dB. New scores are lower than v3.3 and libvmaf by up to 0.003 dB at 1080p, 0.02 dB at 4K, and 0.06 dB at 8K in our tests. Saved scores are kept; recalculate them if you compare them with new ones that closely.

### Performance

#### 12-bit video and ProRes

| Workload | Speedup | How it got faster |
|---|---|---|
| **ProRes 4444, VMAF + PSNR + SSIM + XPSNR** | **2.8×** at 4K (15.60 → 5.64 s), peak RAM 4,050 → 1,487 MB | Decodes 12-bit video in-app instead of external FFmpeg and shares one decode across all four metrics |
| **ProRes 4444, VMAF** | **73% faster** at 4K (10.42 → 6.02 s), **56% less CPU time** | Skips chroma decoding when only luma is scored and reads packets ahead of the decoder |
| **12-bit VMAF + NEG on AMD Radeon** | **3.1×** (96.8 → 301.8 fps at 1080p on Radeon 780M) | Runs all VMAF stages (including ADM and motion) on the GPU |
| **ProRes 422 (CPU decode), VMAF** | **20% faster** at 4K (6.28 → 5.23 s) | Packet read-ahead and luma-only decoding when chroma is unused |

*4K numbers measured on RTX 5090 + Core Ultra 9 285K limited to 8 threads (240 frames). On M1 Pro, 4K ProRes 4444 VMAF uses 44% less CPU time and runs 4% slower.*

#### GPU metrics

| Workload | Speedup | How it got faster |
|---|---|---|
| **PSNR + SSIM + XPSNR** | **44% faster** at 4K (422 → 606 fps), **54% less CPU use** on RTX 5090 | Scored directly on the GPU where frames are decoded instead of copying to CPU |
| **PSNR-HVS-M** | **37% faster** at 4K (443 → 606 fps), **80% less CPU use** on RTX 5090 | Same GPU scoring path with optimized Vulkan shader |
| **VMAF + PSNR + SSIM + XPSNR** | **42% faster** at 4K (420 → 596 fps) on RTX 5090 | Shares a single GPU decode pass across all four metrics |
| **VMAF at odd dimensions** (e.g. 1919×1079) | **~60% faster** (4.70 → 2.92 s), **80% less CPU time** | Runs on the GPU instead of falling back to CPU |
| **Butteraugli on Apple Silicon** | **17–18% faster** (4K: 6.8 → 8.0 fps on M1 Pro) | Optimized Vship-fast GPU kernels |

- **Broader single-pass shared decoding:** 3-SSIM, HDR metrics, SSIMULACRA2, Butteraugli, VMAF, and Vulkan engine metrics now share one decode of each video—including on integrated GPUs (Intel iGPU and AMD Radeon 780M)—and avoid unnecessary pass splits under low system RAM.

#### CPU metrics

| Metric | Speedup | How it got faster |
|---|---|---|
| **SSIMULACRA2** | **20–21% faster** on Core Ultra 9 285K (4K: 24.2 → 29.3 fps), **12–17%** on Ryzen 7 8845HS | Native SIMD kernels scoring directly in decoder buffers without an extra frame copy |
| **Butteraugli (4 threads)** | **36–49% faster** (1080p: 17.8 → 26.5 fps), **21–22% less RAM** | Cache-sized row bands and faster math in native SIMD |
| **MS-SSIM** | **Up to 9% faster**, **15–25% less CPU time** on 8-core CPUs | Caps worker threads at 75% of logical cores to eliminate contention |

### Video Compare
- **Faster jumps between keyframes:** Skips decoding unreferenced frames during seeks in H.264 and HEVC.

| Device | 4K H.264 | 4K HEVC |
|---|---|---|
| **RTX 5090** | 62.7 → 48.8 ms (**28% faster**) | 68.1 → 41.7 ms (**63% faster**) |
| **M1 Pro** | 437.5 → 292.8 ms (**49% faster**) | 217.4 → 111.0 ms (**96% faster**) |

*On a Radeon 780M, 4K HEVC keyframe jumps dropped from 77.0 to 35.6 ms (**2.2× faster**).*

### Alignment and decoding
- **Faster content alignment for trimmed endings:** Films missing frames at the end now align by seeking instead of decoding from the start (two 20-minute 1080p films: **39.1 → 8.9 s**).
- **Updated bundled libraries:** Updated to **FFmpeg 9.0.3**, **dav1d 1.5.5**, **splot 0.19.0** (AV2), **libvmaf-fast 1.7**, and a newer **VVdeC**.

### Interface, options, and command line
- **"Start offset" replaces "Lead":** Renamed **Lead** to **Start offset** in the Videos tab and `--source-offset` / `--test-offset` on the CLI (legacy `lead` flags and saved files remain accepted).
- **Clearer wording across the entire app:** Rewrote nearly 200 tooltips, dialogs, and CLI messages; renamed 14 confusing option labels; added hover explanations for **Frame subsample** and dozens of previously unexplained controls and form labels; standardized "checked/unchecked" wording; and updated all 20 translation catalogs.
- **Cleaner layout and controls:** Moved **Frame subsample** next to **Range** since it applies across metrics, restricted the bottom status line to the Videos tab, aligned Options panel columns and separators, and blocked accidental scroll/key changes on closed dropdowns and spinboxes.

### Code quality and maintenance
- **Unified scoring, retry, and shared-decode architecture:** Consolidated separate GPU/CPU metric runners, GPU memory weights, side-scorer plumbing, and failed-comparison retries (including provisional score withdrawal) into one execution path so metrics share decodes by default and return decoder slots only after GPU completion.
- **Shared playback, decoding, and device discovery:** Unified pixel layouts and ProRes eligibility rules across scoring and playback; extracted Video Compare's playback clock, seek, and audio-restart logic into a testable timeline; shared Direct3D and Metal frame-wait/shutdown logic; and centralized GPU adapter discovery across the CLI, Settings, and scorer setup.
- **Faster, leaner caching, exports, and UI updates:** Explicitly defined which comparison settings affect cached scores, reused SQLite statements and metadata reads across saved comparisons, eliminated redundant array copies when building score timelines, graphs, summaries, and weak-segment reports, and reduced UI/table refresh work to single passes.
- **Native SIMD & smaller footprint:** Removed 43 Google Highway files in favor of unified SSE2, AVX2, AVX-512, and NEON kernels (~1,370 lines fewer), and compacted Unicode case-folding tables (~1,300 lines fewer).
- **Declarative CLI help, cleaner boundaries, and broader CI:** Generated CLI help directly from declared flags, aliases, and defaults; decoupled scoring ABI headers from application/planning layers; cleaned up misleading names and code comments across the app and `libvmaf-fast`; and added CI checks for portable/subgroup shaders, cache invalidation, and cross-platform builds.

### Bug fixes
- Fixed missing XPSNR frames when combining subsampled GPU VMAF with CPU XPSNR and a reference start offset. Incomplete saved scores could incorrectly pass a CLI quality requirement.
- Fixed incorrect VMAF scores near the start of a subsampled comparison with a reference start offset. The app recalculates affected VMAF and XPSNR scores when it cannot verify them.
- Fixed XPSNR rejecting short frame ranges with subsampling enabled and compared-frame counts extending past the end of a range.
- Fixed reusing scores after a different reference video replaced the original at the same path. Reselecting an unchanged reference now keeps its resolution tests.
- Fixed an earlier reference selection taking over after you re-entered the current reference path.
- Fixed Video Compare loops extending past the last frame or repeatedly restarting a single-frame video.
- Clarified in `--subsample` help that XPSNR scores every frame and that explicitly requesting CVVDP with a sampling interval above 1 results in an error.
- Fixed 10-bit HEVC videos of certain widths (such as 1922×1082 or 2562×1442) hanging indefinitely on Intel GPUs, and added a 10-second stuck-decoder timeout with automatic CPU fallback.
- Fixed mouse-wheel/trackpad scrolling over a closed dropdown or number box—or pressing keys after clicking elsewhere—accidentally changing its value.
- Fixed harmless container messages (such as a missing chapter track in an FFmpeg-cut MP4 or MOV) forcing a fallback to a slower decoder.
- Fixed cached black-bar and GPU-check files being overwritten as empty when antivirus or backup software briefly locked them.
- Fixed settings save/import errors not always being reported, and fixed the window refusing to close after a failed file write.
- Fixed manual crops extending outside the picture being accepted.
- Fixed a CVVDP alternate-display note lingering after switching comparisons, and fixed film-grain/display actions disabling when only some selected videos qualified.
- Fixed short touchpad swipes accumulating and stepping frames too early in Video Compare.
- Fixed `vml-cli devices` listing PSNR, SSIM, and XPSNR twice, and fixed progress display mislabeling SSIMULACRA2/Butteraugli alongside a non-VMAF GPU pass.
- Fixed HDR VMAF being shown as a CPU metric while the GPU calculated it.
- Fixed the unreadable error for HDR VMAF of a video with an odd width or height: it now says that HDR VMAF needs an even width and height.
- Fixed “Reading…” disappearing too early or lingering after a read. The status line now counts videos still waiting to be read.
- Fixed stale run summaries after **Start over** or a selection change, and background remux checks hiding progress or leaving outdated messages.
- Fixed inconsistent elapsed times across the status line, progress tooltip, log, and notification.
- Fixed long export messages hiding run progress and the **Open folder** link, and status text clipping after a font change.
- Fixed clipped CVVDP text and misaligned boxes/separators in the Options panel.
- Fixed high-DPI message dialog clipping, popups extending off-screen, export color swatches and legends not updating on theme switch, long paths overflowing, RTL spinner alignment, and **Stills at times** allowing folder/file edits mid-save.

## v3.3

v3.3 contains 34 small performance optimizations including native raw stream and DNxHD/DNxHR decoding, 12-bit GPU VMAF, hardware ProRes 4444 decoding on Apple Silicon, broader shared decoding across metrics, and faster opening and seeking in Video Compare.

### Highlights
- **Native raw stream & DNxHD/DNxHR decoding:** **3.1× faster** raw H.264/HEVC/AV1/MPEG-2 scoring and **2.7× faster** DNxHD/DNxHR scoring by decoding directly in-app instead of piping through external FFmpeg.
- **12-bit GPU VMAF & Mac ProRes 4444 hardware decoding:** **2.5× faster** 12-bit VMAF/NEG on compatible GPUs, and **15–20% faster** ProRes 4444/XQ scoring on Apple Silicon with **85–88% less CPU time** and up to **58% less RAM**.
- **Broader shared decoding across metrics:** **59–75% faster** VMAF + PSNR + SSIM + XPSNR with subsampling (while keeping full-rate XPSNR), **21% faster** multi-metric GPU passes, and **23% faster** CPU SSIMULACRA2 + Butteraugli.
- **Snappier Video Compare:** Up to **2.6× faster** short seeks, **4.9× faster** direction reversals on Apple Silicon, and **30% faster** 4K AV1 seeks by skipping film-grain synthesis on discarded frames.
- **HDR metadata in JSON & cleaner CLI/docs:** Exports available HDR mastering display and content light level metadata (`MaxCLL`/`MaxFALL`) in JSON, standardizes CLI spelling to American English, and fixes 9 bugs.

### New features
- **Native raw elementary stream decoding & alignment:** Raw `.264`, `.265`, `.obu` (AV1), and MPEG-2 streams now decode directly in-app (using GPU hardware decoding where available) with frame-number content alignment when the frame rate is known.
- **Native DNxHD and DNxHR decoding:** Built-in 8- and 10-bit YUV decoding for DNxHD and DNxHR footage in both metric scoring and Video Compare.
- **GPU-accelerated 12-bit VMAF and VMAF NEG:** Compatible GPUs now score 12-bit VMAF v0.6.1 and NEG directly after a dedicated 12-bit accuracy check (previously CPU-only).
- **Hardware ProRes 4444 and 4444 XQ decoding on Apple Silicon:** Uses macOS hardware decoding directly for 12-bit ProRes 4444 and 4444 XQ (including footage with alpha/transparency) in both scoring and Video Compare, preserving 12-bit precision and skipping chroma conversion when only luma is needed. *(Hardware and software ProRes decoders can differ slightly; disable GPU decoding to reproduce software scores.)*
- **HDR mastering metadata in JSON exports:** Available static HDR mastering display and content light level metadata is now included in JSON results and inspect output.

### Performance and decoding

#### Raw streams and professional formats

| Format | Speedup | How it got faster |
|---|---|---|
| **Raw H.264, HEVC, AV1 & MPEG-2** | **3.1×** (4K H.264 vs. HEVC VMAF: 6.38 → 2.06 s) | Reads compressed packets and decodes directly in-app using GPU decoding where available, avoiding external FFmpeg pipes |
| **DNxHD & DNxHR** | **2.7×** (4K DNxHR HQ vs. HEVC VMAF: 6.97 → 2.57 s) | Decodes supported 8- and 10-bit YUV streams directly in-app |
| **12-bit VMAF & NEG** | **2.5×** (4K ProRes 4444: 10.24 → 4.03 s, with PSNR/SSIM/XPSNR) | Runs 12-bit VMAF v0.6.1 and NEG on compatible GPUs instead of CPU |
| **ProRes 4444 & XQ (Apple Silicon)** | **15–20% faster**, **85–88% less CPU**, **42–58% less RAM** | Direct macOS hardware decoding (M1 Pro 4K VMAF+NEG: 1.91 → 1.59 s, CPU 11.51 → 1.39 s, peak RAM 1,057 → 446 MB; 1080p: 1.63 → 1.42 s, CPU 8.84 → 1.31 s, RAM 280 → 163 MB) |

*Windows numbers measured on a Core Ultra 9 285K + RTX 5090 (600 frames for raw and DNxHR, 180 frames for 12-bit ProRes 4444).*

#### Multi-metric sharing and per-metric speedups

| Metrics | Speedup | How it got faster |
|---|---|---|
| **VMAF + PSNR + SSIM + XPSNR (subsampled)** | **75% faster** at 1080p (5.17 → 2.94 s), **59% faster** at 4K (2.96 → 1.87 s) on RTX 3070 | Shares a single decode pass while keeping every frame for XPSNR and skipping unrequested SSIM frames |
| **SSIM YUV** | **26% faster** at 4K (2.23 → 1.77 s), **8% less CPU time** | Single packed YUV download and faster AVX2 box-sum filtering (285K + RTX 5090) |
| **VMAF + MS-SSIM + CAMBI + CIEDE2000** | **21% faster** at 4K (1.81 → 1.50 s) on RTX 5090 | Shares decoded frames across all GPU metrics even when no perceptual metric is selected; splits passes automatically when VRAM is tight |
| **CPU SSIMULACRA2 + Butteraugli** | **23% faster** at 3840×1608 on 8 cores (12.65 → 10.27 s) | Shares one CPU decode pass instead of decoding the videos twice (results appear together when finished) |
| **VMAF & NEG (AMD Radeon)** | **6% faster** at 4K 10-bit HEVC (2.04 → 1.93 s) on Radeon 780M | Reduced arithmetic in 10-bit visual information fidelity (VIF) GPU shaders |
| **CVVDP** | **6.4% faster** on RTX 5090, **3.0% faster** on RTX 3070 (4K GPU kernel time) | Faster pyramid and masking filters with better tile-edge pixel reuse |
| **CPU Butteraugli (AVX-512)** | **5.5% less CPU time** at 4K on Ryzen 7 8845HS | Enables AVX-512 dispatch on supported Windows CPUs |

### Video Compare
- **Faster opening and seeking:** Uses container header metadata to open videos sooner (skipping redundant MPEG-TS duration scans) and reuses buffered frames for nearby jumps.
- **Apple Silicon seek speed:** On an M1 Pro with paired 1080p H.264 MP4s, short forward jumps dropped from **41 → 16 ms** (**2.6× faster**) and rapid direction reversals dropped from **201 → 41 ms** (**4.9× faster**).
- **Faster 4K AV1 seeking:** Skips AV1 film-grain synthesis for frames discarded during a seek, cutting average 4K seek time from **254 → 195 ms** (**30% faster**).
- **Instant macOS ProRes playback:** ProRes 422 and 4444 start immediately on CPU while hardware decoding initializes, cutting ProRes 4444 CPU time by **26%** on M1 Pro with unchanged first-frame time (~17 ms; peak RAM 133 → 157 MB).

### Startup, seeking, and alignment
- **Faster single-metric startup:** Starts the decoder and scoring engine in parallel, cutting launch-to-first-pair time on raw H.264/HEVC from **506 → 455 ms** at 1080p and **546 → 486 ms** at 4K on RTX 5090.
- **Broader direct container reading:** Reads more MP4, MKV, and MOV files directly inside the decoder process, including non-zero container start times and verified range seeks.
- **Faster content alignment:** Reuses overlapping reads instead of re-decoding (**16% faster** on a long-GOP 1080p alignment, 3.36 → 2.89 s) and reuses its backup window when container timestamps overstate video length.

### Command line, settings, and installation
- **American English CLI & refreshed docs:** Standardized CLI and engine text to American English (still accepting both `--color` and `--colour`, plus British/American settings keys — thanks to @jakejackson), and rewrote CLI `--help`, metric tooltips, and documentation for clarity.
- **Independent PSNR/SSIM defaults:** Changing default PSNR or SSIM in Settings now updates only that metric on untouched rows instead of moving both together.
- **Updated Windows FFmpeg downloader & AV2 decoder:** The Windows downloader now installs Gyan's stable full FFmpeg build with SHA-256 verification (existing installs are left untouched), and the bundled AV2 decoder is updated to 0.16.0.

### Bug fixes
- Fixed XPSNR skipping frames when calculated alongside subsampled metrics.
- Fixed `--align on` being ignored when a comparison also specified a frame range.
- Fixed `vml-cli diff` reporting untested segments as fixed or newly degraded; it now reports per-metric sample overlap.
- Fixed generated exports overwriting explicitly named CLI report files.
- Fixed Video Compare missing the final frame of some AVI files.
- Fixed Windows reading GPU memory usage from the wrong adapter when two GPUs share the same name.
- Fixed standalone HDR VMAF and chroma VMAF jobs starting without reserving their share of GPU memory.
- Fixed wrong frame rates, missing color tags, and dropped final frames in some cut, padded, or layered AV2 files.
- Fixed repeated decoder labels in the status display when three or more passes ran concurrently with different decoders.

## v3.2

v3.2 adds native in-app and GPU decoding for 4:2:2, 4:4:4, and ProRes 422 video, speeds up most CPU metrics with new SIMD and AVX-512 code, brings major GPU metric speedups, and redesigns per-video progress reporting.

### Highlights
- **Native & GPU 4:2:2, 4:4:4, and ProRes 422 decoding:** Up to 3–4x faster than piping through external FFmpeg, with hardware decoding on NVIDIA, Intel, AMD, and Apple GPUs.
- **Major CPU metric speedups (AVX2, AVX-512, NEON):** Up to 4x faster CIEDE2000, 2.7x faster PSNR-HVS-M, ~2x faster VMAF and CAMBI, 43–64% faster Butteraugli, and up to 46% less CPU time on XPSNR with AVX-512.
- **Major GPU metric speedups:** Up to 3.6–5.4x faster CAMBI, 94% faster SSIMULACRA2 on Apple Silicon, 34–90% faster HDR VMAF, and 62% faster AV2 decoding.
- **Faster startup, seeking & black-bar detection:** Up to 12.6x faster late-range seeking for VVC/HEVC with film grain and AV1, background black-bar detection on video add, and 15–47% faster run startup.
- **Better UX & accuracy:** Redesigned per-video progress display, smarter update notices, automatic shifted-crop detection, and over 40 bug fixes.

### Performance and decoding

#### Native & GPU decoding (4:2:2, 4:4:4, ProRes 422, AV2)

| Format / Area | Speedup | Details |
|---|---|---|
| **4:2:2 & 4:4:4 (CPU)** | **74–109% faster** VMAF (4K60) | 8- and 10-bit H.264, HEVC, AV1, VP9, VVC, AV2, MPEG-2, and FFV1 now decode in-app instead of through external FFmpeg pipes (~1 GB less RAM) |
| **4:2:2 & 4:4:4 (NVIDIA GPU)** | **47–118% faster** over CPU | Hardware decoding for H.264 4:2:2 and HEVC 4:2:2/4:4:4 with GPU chroma conversion (4K60 HEVC 4:2:2 VMAF + SSIMULACRA2: 18.0 → 4.3 s on RTX 5090) |
| **4:2:2 & 4:4:4 (Intel & Apple)** | **~4x less CPU time** | Hardware decoding for HEVC 4:2:2/4:4:4 on Intel (38 → 7 CPU s at 4K60 on Core Ultra 9 285K) and Apple VideoToolbox |
| **ProRes 422 (CPU & GPU)** | **70–74%** (CPU) / **up to 2.3x** (GPU) | Decoded in-app on CPU, via Vulkan compute shaders on discrete NVIDIA/AMD GPUs (4K60 VMAF: 5.25 → 2.14 s on RTX 5090), and via VideoToolbox on macOS |
| **AV2 decoding** | **62% faster** (1080p) | 612 → 993 fps on 8 threads (peak RAM increases from ~550 MB to ~1,000 MB) |

#### CPU metrics (SIMD: AVX2, AVX-512, NEON)
All CPU metrics produce identical scores. Whole-run numbers measured on an i7-10700 unless noted.

| Metric | Speedup | How it got faster |
|---|---|---|
| **CIEDE2000** | **3.5–4.0x** (1080p: 27 → 110 fps; 4K: 8 → 28 fps) | AVX2 SIMD + skipping identical pixels; **5–13%** less CPU time with AVX-512 |
| **PSNR-HVS-M** | **Up to 2.7x** per thread (84–169% on 285K) | New AVX2 SIMD, with further gains on AVX-512 |
| **CAMBI** | **~2x** (1080p: 232 → 458 fps; 4K: 55 → 115 fps) | Faster pooling + run-length column counting; up to **10%** less CPU on Apple Silicon (NEON) |
| **VMAF & VMAF NEG** | **90–96%** (1080p: 77 → 147 fps; 4K: 18 → 35 fps) | AVX2/AVX-512 SIMD + shared feature computation when running multiple VMAF models (VMAF + NEG: 17.3 → 9.1 s at 1080p, 18.5 → 9.8 s at 4K) |
| **Butteraugli** | **43–64%** (1080p: 7.6 → 12.5 fps; 4K: 1.5 → 2.15 fps) | Parallel 3-norm summation, vectorized half-res pass, better ring/blur handling (**26–36%** faster at 4K on M1 Pro) |
| **XPSNR** | **18–34%** less CPU (AVX2) / **35–46%** (AVX-512) | Faster AVX2 and new AVX-512 SIMD kernels |
| **SSIM & MS-SSIM** | **Up to 23%** less CPU (AVX-512) | New AVX-512 filter on Zen 4, Zen 5, and newer Xeons, plus minor gains on all CPUs |
| **VMAF v1** | **9–12%** (1080p: 137 → 149 fps; 4K: 34.3 → 38.5 fps) | Faster SpEED solver (up to 2.6x faster at 1080p) and NEON decimation on ARM |
| **HDR VMAF** | **~33%** less CPU (Apple Silicon) | Fused NEON HDR color conversion on macOS; **100–400 MB** less committed RAM on all CPUs |

#### GPU metrics
Rewritten and consolidated Vulkan compute shaders deliver faster GPU scoring with identical scores.

| Metric | Speedup | Hardware & notes |
|---|---|---|
| **CAMBI** | **Up to 3.6x** (NVIDIA) / **2x** (Intel) / **4–5.4x** (Apple) | Pooling kept on GPU (RTX 5090 3840x1608: 2.15 → 0.60 ms; Intel iGPU: 57.8 → 29.2 ms; M1 Pro 4K: 37.8 → 7.0 ms) |
| **SSIMULACRA2** | **94% faster** (Apple) / **18–20%** (AMD) | M1 Pro 4K: 62.6 → 32.2 ms; Radeon 780M: 18–20% faster |
| **HDR VMAF** | **34%** (RTX 3070 4K) / **1.9x** (RTX 5090) / **46%** (Intel) / **30%** (AMD) | RTX 3070 4K: 143 → 192 fps; SpEED chroma now runs on GPU on Apple Silicon |
| **VMAF v1** | **38%** (RTX 5090) / **47%** (Intel) / **11–18%** (Apple) | 13% faster on AMD integrated graphics when CPU-decoded; SpEED chroma on GPU on Apple Silicon |
| **VMAF YUV (chroma)** | **4.2x** for U/V alone (RTX 3070: 3.76 → 0.89 ms at 3840x1608) | Single shared GPU context + direct decoder copies; odd-resolution VMAF YUV, MS-SSIM YUV, and CIEDE2000 now run on GPU |
| **VMAF (Apple Silicon)** | **24% faster** GPU time (M1 Pro 4K: 13.2 → 10.7 ms) | Wider Vulkan VIF tiles on Apple GPUs |
| **MS-SSIM & MS-SSIM YUV** | **4–9% faster** GPU time | Improved Vulkan shaders on NVIDIA and Intel GPUs |

#### Startup, seeking, scheduling & playback
- **Range seeking:** Ranged runs (`--frames` / time ranges) now seek directly to the range start for AV1 (including film grain), VVC and HEVC with film grain (when the landing keyframe carries its own grain data), and MKVs without a header frame count—up to **12.6x faster** for late VVC ranges (131.5 → 10.4 s). Seek proofs are computed once per run and shared across passes.
- **Black-bar detection:** Runs in the background as soon as videos are added when set to Auto. AV1, VVC, and AV2 keyframe previews decode in-process (**2.5–3.5x faster** for VVC), and clips where multiple previews share a keyframe decode that segment once (**up to 4.5x faster** on short 4K clips).
- **Startup & bitrate scanning:** Probing, FFmpeg checks, GPU checks, and pre-warming the next scoring process now run in parallel, cutting short-run startup by **15–47%** (1–2 s faster). Packet/bitrate reads now run in-process instead of spawning `ffprobe` (**25–56% faster** bitrate scans).
- **Lower RAM for reference fingerprinting:** Saved-score runs reuse existing reference fingerprints instead of re-decoding five frames, and new references cap fingerprint decoding at 4 threads per frame (~50% less peak RAM on high-core CPUs).
- **Shared GPU passes & smarter scheduling:** VMAF, SSIMULACRA2, Butteraugli, and CVVDP can now share a single GPU pass on NVIDIA and Apple GPUs (including 4:2:2, 4:4:4, and ProRes 422), spilling heavy metrics to follow-up passes when VRAM is tight (checked against actual system-wide GPU memory on Windows, and up to 75% of available unified memory on macOS). Light GPU metrics can run alongside heavy ones, and slow CPU metrics get their own pass so they don't stall GPU VMAF (RTX 3070: **19–50% faster** for VMAF + SSIMULACRA2/CVVDP/Butteraugli, **6–21% faster** for default metrics; **17–37% faster** for 4:2:2/4:4:4/ProRes on RTX 5090).
- **Broader GPU decoding by default:** macOS defaults to VideoToolbox GPU decoding for all supported codecs/depths (except interlaced H.264), and video alignment decodes both videos on the GPU from 720p upward (above 720p on Intel, all sizes on macOS), cutting CPU use roughly in half.
- **Smoother Video Compare on macOS:** Metal frame pacing fixes cadence on 120 Hz ProMotion displays (cutting wrong-duration frames from 21–56% to ~0.3–4%), and Metal scaling no longer blocks frame presentation.

### New features

- **Redesigned per-video progress display:** Each active video shows an overall progress bar, non-decreasing percentage, and time remaining across all passes, plus separate live lines for CPU metrics, GPU metrics, and each video's decoder (CPU/GPU). The CLI shares the same unified progress model.
- **Smarter update notifications:** Versions more than 3 releases behind show a yellow **Update recommended** badge listing missed releases; versions with a point-release bug fix show a red **Important update** badge. Checks run completely off the UI thread with an 8-second timeout.
- **Automatic shifted-crop detection (by @jakejackson):** Automatically detects encodes cropped to the right dimensions but offset by a few pixels from the reference's picture, logs a warning, and compares only the overlapping picture area instead of silently producing ruined scores.
- **Pause Video Compare when hidden on macOS:** Pressing `Cmd+H` now pauses Video Compare playback and audio.

### Bug fixes (9 by @jakejackson)

> **Recalculate if affected:** Earlier versions could reuse saved scores from a different scaling algorithm, produce corrupted NVIDIA GPU scores on AV1 videos whose bit depth changed mid-stream, give wrong CPU VMAF scores on narrow 10-bit videos (or ARM 8-bit widths divisible by 8 but not 16), apply stale film grain after a GPU VVC seek, score wrong timestamps for saved CVVDP sub-ranges with a reference lead, or misidentify cover-art-first AV1/WMV files when remux recognition was enabled.

**Key fixes**
- Fixed scaled comparisons reusing saved scores from a different scaling algorithm and migrated misfiled score folders back to their proper algorithm.
- Fixed AV1 videos whose bit depth changes mid-stream (8-bit to 10-bit) producing severely corrupted scores on NVIDIA GPUs.
- Fixed VVC videos using palette mode failing to score by detecting palette mode up front and routing them to FFmpeg.
- Fixed CPU VMAF and ADM-based metrics giving wrong scores on narrow 10-bit videos (widths of `32n+1` or `32n+2` up to 514 px) and on ARM CPUs for 8-bit widths divisible by 8 but not 16.
- Fixed GPU VVC decoding applying film grain from skipped leading frames to the first frame after a seek, and stopped retaining film-grain metadata in memory across whole films.
- Fixed cancelling a GPU pass abruptly killing the process and triggering NVIDIA driver error Event 153 on some GPUs (such as the RTX 3070); passes now shut down cleanly without hanging or leaving suspended `ffmpeg`/`ffprobe` processes behind.
- Fixed a power loss or crash during a save potentially leaving an empty `settings.json` or saved-score file, and prevented locked `settings.json`/`speeds.json` files from wiping existing settings or speed history (including refusing Profile Import when settings couldn't be opened, by @jakejackson).
- Fixed `vml-cli` allowing an output file that is a hard link to an input video to overwrite the input (by @jakejackson), and rejected commands where two output flags target the same file.
- Fixed AMD VMAF v1 failing immediately when one video was GPU-decoded and the other CPU-decoded, fixed AMD AMF returning open-GOP HEVC range seeks out of order, and fixed AMD/Windows hardware decoders hanging indefinitely on stalls.
- Fixed a startup hang on multi-GPU systems when the first GPU's Vulkan device fails to initialize, and fixed Intel GPU decoder / Video Compare closes stalling for 5–70+ seconds under heavy CPU load.
- Fixed finding a clip cut from deep inside a long film (past 30 s) taking up to ~20 minutes instead of seconds.
- Fixed Video Compare audio tracks that start late allocating gigabytes of silence or crashing the app, and fixed opening multiple VVC decoders concurrently occasionally crashing with a double-free.
- Fixed cancelling a run mid-way discarding completed CPU SSIMULACRA2 scores while Butteraugli was running, and fixed a failing secondary CPU perceptual metric discarding an already-completed score.

<details>
<summary>More bug fixes (29)</summary>

- Fixed saved CVVDP scores for a sub-range of a video with a reference lead scoring the wrong timestamps, and whole-video comparisons with a reference lead failing to reuse saved per-frame scores.
- Fixed cover-art-first AV1/WMV files being misidentified by their cover art when remux recognition is enabled, or reporting wrong frame counts and sizes.
- Fixed closing a second window (or running `vml-cli settings import` beside an open window) overwriting settings changed in the first window, and prevented saving Settings from clobbering unknown settings from newer versions.
- Fixed several AMD Vulkan handover synchronization and memory bugs on device loss or allocation failure.
- Fixed a mid-run GPU decoder failure wasting an extra pass before falling back to CPU, and fixed a transient GPU failure leaving VMAF v1 stuck on CPU until restart.
- Fixed CAMBI failing to initialize on the GPU leaving broken passes active for other metrics in the same Vulkan context.
- Fixed mid-stream bit-depth or color-tag changes being misreported as resolution ("picture size") changes.
- Fixed overwriting a video under the same filename while the app is open reusing stale cached decoder/timestamp facts, and fixed Windows symbolic links using the link's timestamp instead of the target's.
- Fixed video alignment failing on AV2 videos of different lengths, and switching the reference leaving old frame leads on test rows.
- Fixed ranged comparisons with subsampling refusing every-frame metrics (like XPSNR) when the range falls between subsampling intervals (by @jakejackson).
- Fixed `settings.compared_frames` in subsampled JSON results reporting frames past the end of the range or video (by @jakejackson).
- Fixed multi-display `--cvvdp-display` runs on aligned or lead-offset videos failing on additional displays or omitting the scored range's bitrate.
- Fixed a comparison file with a time-based range keeping the old range if a new reference was chosen before the first finished loading.
- Fixed Video Compare overwriting a frame number or timestamp while typing during playback (by @jakejackson).
- Fixed closing a Video Compare dropdown with `Esc` trapping keyboard shortcuts (by @jakejackson).
- Fixed Video Compare seeks in MPEG-TS files landing on the wrong keyframe or ending playback, HEVC seeks briefly showing a pre-seek frame, and open-GOP H.264 seeks on macOS showing wrong frames.
- Fixed HEVC/VVC end-of-sequence NAL units misaligning later frames in Video Compare, and raw 3D (MV-HEVC) streams seeking to half the requested frame.
- Fixed Video Compare native playback not rescaling properly when moving between monitors with different DPI scaling, and fixed `Next worst` jumping past the end of a newly added shorter video.
- Fixed `Save as...` in Video Compare, Metric Graphs, Worst Frames, and Bitrate Viewer saving the live state instead of what was shown when Save was clicked, and fixed exporting graphs freezing the window.
- Fixed Metric Graphs' floating readout covering too much of the plot, hiding all videos on short windows, truncating wide scores, or showing unshortened filenames on the difference line.
- Fixed typing a time into one end of a graph range shifting the other end.
- Fixed inaccurate tooltips and legends (PSNR YUV infinity note, PSNR-HVS-M infinity tooltip, Worst Frames legend colors, and false whole-file bitrate warnings on ranged BD-rate runs).
- Fixed `Saved Results > Reports` and `vml-cli saved audit` crashing on a corrupted score file, and fixed `Delete...` leaving half-deleted folders or staying disabled after an error.
- Fixed `F5` starting a run when the typed reference path couldn't be read (by @jakejackson).
- Fixed importing a `Test both` run file losing its variant type, and `vml-cli compare --list` failing when requesting VMAF YUV without VMAF.
- Fixed `vml-cli devices` reporting CPU instead of GPU for CAMBI, CIEDE2000, MS-SSIM, and HDR VMAF, and fixed `--json FILE` not being written if stdout closed early.
- Fixed settings saves and FFmpeg checks blocking the UI thread, and fixed screen readers (VoiceOver, Narrator) not activating Pause or checkable appearance/plot controls.
- Fixed custom themes not applying their own colors to hints, badges, and the FFmpeg banner, and fixed quick second clicks on Health Report / Report Card column headers not reversing sort order.
- Fixed macOS `Locate ffmpeg` resolving Homebrew symlinks to versioned Cellar paths, intermittent macOS `Bad address` errors when launching `ffmpeg`, a per-frame Metal scaling memory leak, and a rare macOS crash closing Video Compare during window notifications.

</details>

## v3.1.1

v3.1.1 adds GPU-accelerated automatic video alignment, concurrent GPU metric grouping, zero-copy GPU handover for perceptual metrics, in-app VideoToolbox decoding on macOS, and a script- and agent-friendly CLI.

*(Supersedes v3.1, incorporating all v3.1 features alongside additional decoding, GPU handover, and macOS improvements.)*

### Highlights
- **Automatic video alignment (GPU-accelerated):** Aligns test videos with different lengths, start offsets, clipped segments, or different releases automatically—up to 3.4x faster on GPU than CPU.
- **Concurrent GPU metric grouping:** Runs multiple GPU metrics side by side in one pass—up to 3x faster for multi-pass combinations.
- **Zero-copy GPU handover & in-app macOS decoding:** SSIMULACRA2, Butteraugli, and CVVDP read GPU-decoded frames directly from VRAM (11–14% faster, ~230 MB less RAM); macOS VideoToolbox decodes H.264/HEVC/AV1/VP9 in-app (67–90% less CPU).
- **Much faster black-bar detection & Blu-ray seeking:** 4–5x faster VVC/AV2 black-bar detection, 1.3–2x faster for other codecs, and H.264 Blu-ray seeks in seconds instead of minutes.
- **Video Compare, Graphs, Saved Results & CLI upgrades:** Metric-driven worst-frame/weak-segment stepping, persistent graph colors with floating readout, Relocate files & Health Reports, and `vml-cli describe`/`inspect`.

### Performance and decoding

| Area | Speedup | Details |
|---|---|---|
| **Concurrent GPU metric grouping** | **Up to 3x faster** | Multiple GPU metrics run side by side in one pass where VRAM/compute allow (**Settings > Metrics > Calculate more GPU metrics at the same time** doubles capacity for high-end cards) |
| **Black-bar detection (VVC & AV2)** | **4–5x faster** | Single decode for all ten previews instead of per-preview FFmpeg (10 s clip: 4.1 → 1.0 s at 1080p; 12.0 → 2.4 s at 4K) |
| **Black-bar detection (other codecs)** | **1.3–2x faster** | Parallel in-app keyframe previews (4K HEVC: 4.1 → 2.0 s; 1080p H.264/AV1/VP9/MPEG-2: 1.3–1.6x) |
| **H.264 Blu-ray range seeking** | **~50–60x faster** | Seeks to recovery-point keyframes instead of decoding from frame 0 (frame 60,000 in 5 s vs ~4 min; interlaced in 7 s vs ~7 min) |
| **macOS VideoToolbox in-app decoding** | **67–90% less CPU** | H.264, HEVC, AV1, and VP9 decode in-app instead of through FFmpeg pipes; 4K 10-bit HEVC PSNR/SSIM/XPSNR **46% faster** (up to 3.2x with two test videos on M1 Pro) |
| **GPU handover (SSIMULACRA2, Butteraugli, CVVDP)** | **11–14% faster** (4K) | GPU-decoded frames (NVIDIA, AMD, GPU VVC) stay in VRAM instead of crossing system RAM (~230 MB less RAM) |
| **Repeated-timestamp videos & Video Compare seeks** | **~2.5x** / **~4x faster** | Faster scoring for MKVs with repeated packet timestamps; ~4x faster frame jumps in Video Compare with multiple test videos |
| **In-app CPU scaling & resolution tests** | **11–21% less CPU** | SSE2/NEON in-app scaling replaces external FFmpeg pipes (17–20% less RAM for 4K→1080p); two-step resolution tests also run in-app for CPU and macOS VideoToolbox (19% less CPU, 11% faster on CPU on M1 Pro) |
| **Mixed GPU/CPU VMAF & CPU perceptual decode** | **3–8% faster** (VMAF v1) | GPU-decoded side copies directly on GPU (~40 MB less RAM); CPU SSIMULACRA2/Butteraugli also use hardware decoding when available |
| **Background saved-results exports** | **2.2–3.3x faster** | 196 saved results export in the background (<0.3 s UI pause instead of 6+ s) |

Also improved: VVC in MP4 files created with VVenC now uses the built-in VVC decoder instead of falling back to FFmpeg.

### New features, by @jakejackson

**Automatic video alignment**
When a test video does not match its reference frame for frame, the app matches pictures automatically and scores only the overlapping frames (GPU-accelerated on NVIDIA, Intel, AMD, and Apple GPUs—up to 3.4x faster than CPU):
- **Different lengths, start offsets & full-film clips:** Automatically aligns shorter/longer encodes, start offsets (or manual **Options > Lead** / `--source-lead`, `--test-lead`), and short clips cut from anywhere inside a full movie.
- **Different releases & partial BD-rate:** Aligns different releases of a film (excluding differing intros/outros) and supports partial-length BD-rate using the scored segment's own bitrate.
- **Preview CLI:** `vml-cli align` reports how two videos align without running any metrics.

**Video Compare**
- **Metric-driven worst-frame & weak-segment stepping:** Select a metric with the metric pills so **Previous / Next worst** steps through its worst frames (marking them on the timeline and bolding its score), or toggle **Worst frames | Weak segments** (`W`) to jump between weak segments.
- **Batch & native-resolution stills:** Export frame pairs at multiple timestamps (typed or from a text file) and at each video's native resolution; `vml-cli stills` exports the same pairs without scoring.
- **Customizable playback click:** Single-clicking the video no longer toggles play/pause (avoiding conflicts with double-click-to-zoom); bind play/pause to any mouse gesture in **Settings > Shortcuts**.

**Graphs**
- **Persistent per-video colors & styling:** Each video keeps one color across Metric Graphs, Worst Frames, Bitrate Viewer, and exported graphs (with dashed/dotted lines past 10 videos), plus a color-blind-safe palette, line width setting, and per-video custom color/line style.
- **Floating readout & synced metric pills:** Metric Graphs' readout floats in your chosen corner, dodges the pointer, and supports custom colors; selecting a metric syncs across Metric Graphs, Worst Frames, and Video Compare.

**Window, settings & shortcuts**
- **Inline error hints & queued starts:** Blocked actions show the reason and a one-click fix inline instead of in a dialog; clicking Calculate metrics while videos are probing auto-starts once ready; finishing a run stays on the current tab; **Remove all** clears test videos in one click while keeping saved scores.
- **Settings export/import & grouped reading options:** Export/import full, portable, or weak-segment profile settings (`vml-cli settings export/import/profiles`); **Settings > Storage > Reading videos** groups scan-heavy options with time-cost explanations; window position and size are remembered separately.
- **Shortcut cards & F1 cheat sheet:** **Settings > Shortcuts** organizes bindings by tab; `F1` lists current-tab keys and mouse gestures; `Enter` on a Worst Frames row opens that frame in Video Compare.

**Saved Results, exports & CLI**
- **Relocate files & Reports:** Point saved results to moved video folders with automatic verification (`vml-cli saved relocate`); generate a **Health Report** (outdated, missing, duplicate, or partial results + re-score time) and **Report Card** (`vml-cli saved audit`).
- **Richer exports:** JSON/CSV results include Bitrate Viewer statistics (`--bitrate-stats off` omits them), exact FFmpeg build strings, and decoder fallback notes.
- **Script- & agent-friendly CLI:** Added `vml-cli describe` (full JSON schema of commands, flags, conflict rules, metrics, and exit/error codes) and `vml-cli inspect` (video properties), up-front conflict validation, dedicated `cut_short`/`decode_failed` codes, pure JSON `--progress jsonl` on stderr, and deterministic error text.
- **For contributors:** Synthetic FFmpeg-generated golden test suite (no downloads needed), structured bug report form, environment-variable troubleshooting table, and expanded contributor docs.

### Bug fixes (31 by @jakejackson)

> **Recalculate if affected:** CPU-scored resolution tests previously compared the reference against itself (SSIMULACRA2 100 / Butteraugli 0; automatically recalculated). Earlier versions could also mis-score damaged files with dropped frames, reuse saved scores from a slightly edited master, or add unintended Cr film grain on some VVC encodes.

**Key fixes**
- Fixed crashes when closing the window if Settings had never been opened, dragging over the Videos list's File name column, or running `compare --batch` with `--scale-to both`, `--film-grain both`, or `--resolution-test` + `--name`.
- Fixed CPU-scored resolution tests comparing the reference against itself (SSIMULACRA2 100, Butteraugli 0).
- Fixed damaged files with dropped frames being scored out of sync while reported as aligned.
- Fixed reference videos reusing saved scores from a slightly modified master, and in-place overwritten files of the same size keeping stale scores.
- Fixed `vml-cli` overwriting an input video when passed as an output target (`compare --save-list`, `bitrate --json`, or failed `--settings`/`--batch`/`--list` reads).
- Fixed `settings.json` being reset to defaults when briefly locked at startup.
- Fixed VVC film grain synthesis adding grain to the Cr channel when the bitstream specifies none.
- Fixed Video Compare drawing green/corrupted edge columns on certain GPU-decoded HEVC videos and downscaled references.
- Fixed Video Compare and still exports on VC-1 MKVs decoding from frame 0 on every seek, and MPEG-TS/M2TS/MPEG-PS seeks landing on the next keyframe.
- Fixed Video Compare displaying repeated-timestamp test videos one frame off and disabling GPU decoding for the entire run.

<details>
<summary>More bug fixes (21)</summary>

- Fixed VMAF v1 failing without an explanation on videos below its minimum size.
- Fixed BD-rate plotting duplicate points for a file scored twice, reporting unknown bitrate for ranged runs, and showing empty metric columns.
- Fixed `saved show`, `diff`, and Saved Results showing single-plane (Y, U, or V) comparisons as failed or empty.
- Fixed saved scores from before November 18 not matching after their videos moved to another folder.
- Fixed frame-count checks discarding counts on videos with timestamp gaps and re-reading both videos on every run.
- Fixed subsampled ranges containing zero sampled frames failing at the end instead of before starting, and **Options > Range** losing the start frame when switching from Frames to Time.
- Fixed Video Compare playback never ending (or Play doing nothing) on videos ending slightly before their declared length, and the timeline stopping early at an unplayable shorter video.
- Fixed Video Compare re-decoding every loaded video when returning after adding or removing a test video.
- Fixed keyboard focus getting stuck in Video Compare dropdowns after a mouse choice or leaking to menus, and arrow keys stepping frames instead of switching videos after clicking the timeline.
- Fixed another tab flashing over Video Compare when switching tabs or toggling native/downscaled reference playback, and the frame info bar dropping frame details during Play/Pause.
- Fixed pressing `Enter` in a dialog triggering the default button instead of the focused button.
- Fixed `F5` ignoring a newly typed reference path, and remembered videos being lost if the window closed while loading.
- Fixed Settings edits or theme changes resetting default Options for new rows.
- Fixed toggling metrics with a screen reader (VoiceOver, Narrator) not changing which metrics were scored.
- Fixed the Bitrate Viewer retaining removed videos and staying blank after a restart.
- Fixed Metric Graphs' readout omitting CVVDP.
- Fixed accented and CJK filenames appearing garbled in Excel for score summary and weak-segment CSVs.
- Fixed multi-reference saved-results exports merging into one score summary, quoted/trailing-space/relative Export paths failing, and exports failing on empty weak-segment profiles (such as Default).
- Fixed `Shift+F10` and the menu key not opening context menus on macOS.

</details>

## v3.0

v3.0 is a major release featuring 10 new video quality metrics, massive SIMD CPU speedups, a redesigned UI (VML Modern), a Saved Results manager, and a script-ready CLI.

### Highlights
- **10 new metrics:** HDR VMAF, MS-SSIM, MS-SSIM YUV, CAMBI, CIEDE2000, VMAF YUV, PSNR YUV, PSNR YUV avg. dB, SSIM YUV, and PSNR-HVS-M—with GPU acceleration on NVIDIA, AMD, Intel, and Apple GPUs.
- **Massive CPU & decoding speedups:** 5–8x faster CPU SSIM, XPSNR, and PSNR via SIMD; 3–4x faster 10-bit AV2 decoding; 2.9x faster CPU VMAF; and 1.8–2.7x faster CPU SSIMULACRA2 and Butteraugli with up to 3.2 GB less RAM.
- **VML Modern UI:** Nine light and dark themes, custom accent colors, full keyboard navigation, screen-reader support, and Windows high-contrast/text-size scaling.
- **Worst Frames & Saved Results tabs:** Inspect weakest frames/segments with custom profiles, and browse, search, export, or clean up saved comparisons ~9x faster via an SQLite index.
- **One-click exports, notifications, and pipeline CLI:** Unified folder/ZIP exports, run-completion alerts (Discord, Telegram, Pushover, webhooks, etc.), and CLI quality gates, `target`, `diff`, and JSON schemas.

### New metrics & performance

#### 10 new metrics
All CPU metrics (new and existing) are SIMD-optimized (AVX2 on x86, NEON on ARM), and GPU-capable metrics use custom Vulkan shaders across NVIDIA, AMD, Intel, and Apple GPUs. YUV metrics can display separate Y, U, and V columns without re-running.

| Metric | Runs on | What it measures |
|---|---|---|
| **HDR VMAF** | CPU & GPU | Netflix's perceptual quality models for HDR10 video |
| **MS-SSIM** / **MS-SSIM YUV (6:1:1)** | CPU & GPU | Multi-scale structural similarity (luma or 6:1:1 YUV) |
| **CAMBI** | CPU & GPU | Netflix's banding artifact detector |
| **CIEDE2000** | CPU & GPU | Perceptual color difference (ΔE) |
| **VMAF YUV (6:1:1)** | CPU & GPU | Luma + chroma weighted VMAF |
| **PSNR YUV (6:1:1)** / **avg. dB** | CPU | Luma + chroma weighted PSNR |
| **SSIM YUV (6:1:1)** | CPU | Luma + chroma weighted SSIM |
| **PSNR-HVS-M (8:1:1)** | CPU | Human visual system–weighted PSNR |

Also new: VVC film grain is now synthesized from each frame's own grain parameters rather than reusing a single set.

#### Performance

| Area / Metric | Speedup | What changed |
|---|---|---|
| **CPU SSIM, XPSNR, PSNR** | **5.2–6.6x** / **5.7–7.5x** / **1.2–8.3x** | New AVX2/NEON SIMD optimizations (identical scores; 18% less CPU on letterboxed films for PSNR/SSIM) |
| **10-bit AV2 decoding** | **3–4x faster** | Switched to a much faster built-in AV2 decoder |
| **CPU VMAF, NEG, VMAF v1** | **2.9x faster** | Calculated directly in-app with SIMD instead of piping through FFmpeg's filter (identical scores) |
| **CPU SSIMULACRA2 & Butteraugli** | **1.8–2.7x faster** | Built-in scoring engines replace external tools, cutting 4K Butteraugli RAM by up to 3.2 GB |
| **GPU HDR VMAF & GPU metrics** | **20–39% faster** (HDR VMAF) | Direct GPU handover from NVIDIA and AMD decoders for HDR VMAF, CAMBI, MS-SSIM, MS-SSIM YUV, and CIEDE2000 |
| **GPU VVC → VMAF / VMAF v1** | **15–48% less CPU** | GPU-decoded VVC frames hand off directly on the GPU without copying through system RAM |
| **Saved Results listing** | **~9x faster** (20k) / **170x** (100k) | SQLite index cuts 100,000 saved comparisons from ~35 minutes to ~12 seconds |
| **Repeat bitrate scans** | **200x+ faster** | Video bitrates are cached after the first scan (especially noticeable over network shares) |

*Note: Removed "Calculate CPU metrics for 2 videos in parallel" (`--parallel`) since SIMD and multithreading now saturate the CPU on a single video.*

### New UI & features, by @jakejackson

**VML Modern UI**
- Replaces the retired VML Classic UI with **9 themes**—4 light (Light, Dim, Paper, Desert) and 5 dark (Dark, Mocha, Joker, Nitrate, Phosphor)—plus custom accent colors (**Settings > Appearance**). Follows Windows light/dark mode, high-contrast themes, and system text scaling.
- Integrated themed title bar shows live run status from any tab alongside theme toggle and update checks; confirmations and export statuses appear in a top-right status line instead of modal popups.
- Full keyboard navigation with focus rings, customizable shortcuts (`F1` quick reference, **Settings > Shortcuts**), keyboard graph stepping/zooming/panning, and screen-reader labels on every control.
- Settings split into organized sections; save buttons label what they save with a `Save as...` menu beside them; closing during a run asks for confirmation.

**Worst Frames & weak segments**
- Promoted **Worst Frames** to its own tab with a graph, sortable worst-frame/weak-segment lists, customizable dip counts, and double-click to jump to that frame in Video Compare.
- Added **weak-segment profiles** with built-in presets (animation, CGI, grain-free digital, grainy film, HDR, low-bitrate previews) and rule tags explaining why each segment was flagged.

**Saved Results**
- New **Saved Results** tab to browse, open in Metric Graphs, export, or delete saved comparisons without re-adding the videos.
- Automatically matches saved scores after videos are moved, renamed, copied, or (optionally) remuxed into another container.
- Delete saved results all at once, by age, or by date range—with a warning listing how many cannot be recalculated because their reference is missing.
- Automatic index repair and manual rebuild via **Settings > Saved Results > Rebuild index** (`vml-cli saved rebuild`).

**One-click saving & exporting**
- Dedicated one-click save buttons on every graph, table, and list; JSON export added for per-frame scores, Metric Graphs stats, worst frames, and Bitrate Viewer data.
- Unified **Export** button bundles results, per-frame scores, graphs, worst frames, and weak segments as JSON/CSV into a folder or `.zip` archive, with optional automatic export after each video (**Settings > Storage > After each run**).
- Save and reload comparison lists in the GUI or run them via CLI (`--save-list`, `--list`).

**Runs & notifications**
- Run-completion notifications via Pushover, Discord, Gotify, ntfy, Pushbullet, Slack, Telegram, or custom webhooks (**Settings > Notifications**, `--notify`), with encrypted credential storage.
- Frame-sync warnings flag test videos with dropped or inserted frames; Media info shows exact video lengths and duration mismatches.

**Videos, graphs & Video Compare**
- **Add/remove metrics** splits metrics into General purpose and Specialized with descriptions; drag metric columns into any order and every table, graph, and export follows it.
- Per-row `✕` remove buttons, **Start over** to clear everything, smart shortening of long test filenames (`…CRF 20`, `…CRF 22`), and auto-sized video list layout.
- Millisecond time navigation and range selection (`hh:mm:ss.sss`) across Metric Graphs, Bitrate Viewer, and **Options > Range**; right-click any graph point to open that frame in Video Compare; BD-rate now accepts JSON inputs.
- Video Compare loop ranges support frames or milliseconds and persist across sessions; Zoom offers 25%–800% presets on pure black; missing audio explains why; Advanced info is now selectable and copyable.

**Command line (scripts & pipelines)**
- Added structured exit/error codes, quality gates (`--require "vmaf>=95"`, `--fail-on-segments`), `target` (find bitrate/CRF for a target score), and `diff` (compare two runs).
- Added `--scale-to both`, `--film-grain both`, `--resolution-test WIDTH[:SCALER]`, `--stills`, `--segments`, `saved list/show/delete/rebuild`, and `report`.
- Added `--progress jsonl`, `--timeout` / `--video-timeout`, clean cancel on stdin EOF, `--settings` / `--no-settings`, `--cache-dir`, `--no-save`, `--no-cache`, and JSON Schemas for all JSON outputs.

**For contributors**
- Developer inspection shortcuts (`VML_DEV=1`) to dump UI state as JSON, capture screenshots, draw Tab order, and cycle through themes, languages, and run states.

### Bug fixes (26 by @jakejackson)

> **Recalculate if affected:** Videos smaller than 8×8 pixels previously received bogus perfect SSIMULACRA2/Butteraugli scores instead of being refused, and some `mkvmerge` remuxes with cover art or compressed subtitles reported inflated whole-file bitrates in BD-rate.

**Key fixes**
- Fixed a crash when Video Compare's Loop was enabled at a video's last frame during FFmpeg playback.
- Fixed 1080i Blu-ray and NTSC DVD films stored at 23.976 fps with soft 3:2 pulldown being rejected as variable or mismatched frame rate (#305).
- Fixed VFR MKVs being rejected as cut short, MKV cuts starting after 0:00 being rejected for mismatched duration, and older `mkvmerge` files being measured by audio length instead of video length (#66).
- Fixed black-bar detection failing on RGB videos (such as `libx264rgb` encodes) unless cropping was disabled.
- Fixed `Access is denied` errors when saving scores while the GUI or another `vml-cli` process was reading the same comparison.
- Fixed GPU selection (`Settings` / `--gpu`) not always being respected across scoring and decoding, including selecting the second of two identical GPUs or matching partial GPU names.
- Fixed untagged HDR encodes displaying as washed-out SDR in Video Compare playback, PNG exports, and CLI stills (and fixed HDR-to-SDR viewing during FFmpeg playback).
- Fixed Video Compare audio cutting out permanently after seeking deep into long films indexed only by video packets (#204), and fixed Play doing nothing after seeking near the end or pausing while lagging (#220).
- Fixed UI freezes during runs on network-share videos (#317) and half-second freezes when switching to or from Video Compare (#311).
- Fixed startup slowdowns on PCs whose GPU driver crashes during the GPU metric probe by caching the failed check.

<details>
<summary>More bug fixes (19)</summary>

- Fixed missing test videos at startup being silently dropped from reopened videos instead of named (#323).
- Fixed Calculate metrics auto-starting on a modified list after saved-score lookups finished.
- Fixed weak-segment exports always suggesting the same filename and overwriting previous files.
- Fixed `vml-cli compare -q` staying silent when scores failed to save.
- Fixed canceled run summaries counting canceled or unstarted videos as still queued (#324).
- Fixed Video Compare still reporting a video as missing after the file was restored (#326).
- Fixed Video Compare retrying failed FFmpeg decode methods on every seek.
- Fixed Video Compare unchecking Loop on every restart even though loop timestamps were saved.
- Fixed Video Compare starting playback twice on open, and playing in the background after leaving the tab with Loop checked at the last frame.
- Fixed Video Compare leaving the Timestamp box highlighted red after seeking away, and showing raw decoder errors or "Paused" at the end of playback (#316).
- Fixed the Options panel staying disabled until a row was clicked or going blank when clicking below rows, and fixed **Options > Range** resetting when switching between Time and Frames.
- Fixed the Scaling column showing misleading status for cropped, anamorphic, or single-axis scaled videos.
- Fixed BD-rate graph axis labels disappearing when bitrates were close together (#319) and duplicate warnings for missing metrics.
- Fixed Metric Graphs shifting vertically when switching metrics, clipping the hover readout or widening past the window, and drawing top-of-axis scores (like VMAF 100) one pixel off.
- Fixed mouse-wheel scrolling accidentally changing Settings dropdowns and spinboxes.
- Fixed Tab getting trapped inside tables instead of moving to the next control.
- Fixed quick second clicks on Videos table headers not reversing the sort order.
- Fixed clicking a tab focusing its first text box, and focus jumping unpredictably when a button disabled itself.
- Fixed long tooltips stretching across the screen in a single line.

</details>

## v2.6

v2.6 dramatically speeds up short CLI runs, adds automatic FFmpeg download on Windows, introduces worst-frame and weak-segment detection, and adds multi-GPU selection and batch CLI scoring.

### Highlights
- **Much faster CLI startup:** Eliminates multi-minute low-priority startup delays (48-frame runs: 86–181 s → 3.6–6.3 s) and caches GPU checks (~5 s faster startup).
- **Automatic FFmpeg download (Windows):** Offers to download the latest stable FFmpeg build verified by SHA-256 when FFmpeg is missing.
- **Worst frames & weak segments:** Highlights each video's 10/25/50 worst dips, exports weak segments below custom thresholds, and adds Previous/Next worst stepping, looping, and PNG frame-pair export in Video Compare (#24).
- **Multi-GPU selection & batch CLI:** Pick which GPU runs metrics (**Settings > GPU metrics > GPU** / `--gpu`), batch-compare multiple references (`compare --batch`), and export BD-rate CSVs (`--scores-csv`).

### Performance

| Area | Speedup | Details |
|---|---|---|
| **Low-priority CLI runs** | **20–30x faster** | Eliminated startup/shutdown stalls when scripts run `vml-cli` at low priority (48-frame runs: 85.8–180.5 → 3.6–6.3 s) |
| **Run startup (cached GPU checks)** | **~5 s faster** | GPU self-checks are cached until the app, GPU, or driver changes (1080p VMAF + CVVDP + VMAF v1: 13.4 → 8.2 s) |
| **CLI video probing** | **~36% faster** | Reads all videos concurrently with fewer FFmpeg calls (1080p ref + 3 VVC encodes: 10.2 → 7.5 s) |
| **Instant saved scores & background bitrate** | **Immediate** | Saved scores appear immediately on video add without re-running black-bar detection; bitrate estimates calculate in the background |

### New features

- **Automatic FFmpeg download (Windows):** Prompts to download the latest stable FFmpeg-Builds release (SHA-256 verified) when FFmpeg is not found.
- **Worst frames & weak segments (#24):** Metric Graphs lists each video's 10, 25, or 50 worst dips (double-click to open in Video Compare) and flags weak stretches below your threshold (JSON/CSV export). Video Compare adds **Previous / Next worst** stepping, loop playback around a frame, and side-by-side PNG export; CLI adds `--worst N`, `--segments`, and `--segments-dir`.
- **Multi-GPU selection (#36, by @jakejackson):** Choose which GPU calculates metrics in **Settings > GPU metrics > GPU** or via `--gpu`.
- **Batch CLI & custom naming (#34, by @jakejackson):** Compare encodes across multiple references with `compare --batch list.csv`, export BD-rate CSVs with `--scores-csv`, save per-video run files (`--run-dir`), write logs (`--log-file`), and template filenames (`--name "{test}-{date}"`).
- **Graph export styling (#29–#32, by @jakejackson):** Configure exported graph themes (light, dark, window, or custom colors in **Settings > Storage > Exported graphs**), and include titles and legend tables in Bitrate Viewer PNG exports.
- **Settings open during runs (#37–#38, by @jakejackson):** Settings remains accessible while scoring (locking only FFmpeg/saved-results folder settings), the window remembers its last position and maximized state (#25), and results JSON now records why any video was CPU-decoded.

### Bug fixes

> **Recalculate if affected:** H.264 Blu-ray remuxes whose keyframes lacked repeated parameter sets were previously decoded wrongly on Intel and AMD GPUs (#23), and cropped encodes with thin dark edges could be scored shifted by a row or column (#18, #20).

**Key fixes**
- Fixed H.264 Blu-ray remuxes with non-repeating keyframe headers decoding into corrupted frames on Intel and AMD GPUs (#23).
- Fixed cropped encodes of letterboxed sources being scored shifted or rejected as mismatched shapes when thin dark edges remained (#18, #20).
- Fixed Manual black bars carrying over to subsequently added test videos, even for a different reference (#22).
- Fixed the Video bitrate column showing whole-file bitrate (including audio/subtitles/fonts) instead of an estimated video bitrate (`≈`).
- Fixed SSIMULACRA2, Butteraugli, and CVVDP falling back to CPU on multi-GPU PCs when another GPU's driver crashed the probe (#35–#36, by @jakejackson).
- Fixed AMD GPU decoding running on a different vendor's GPU in multi-GPU systems (#35–#36, by @jakejackson).

<details>
<summary>More bug fixes (14)</summary>

- Fixed videos whose color range switches mid-stream (limited to full) scoring differently on CPU vs. GPU decoding.
- Fixed changing the scaling algorithm or direction recalculating saved scores for same-resolution videos.
- Fixed saved H.264 scores from the older Python app failing to load.
- Fixed the GPU VVC decoder recompiling all shaders (~45 s) after a canceled first run, and taking up to 11 s to close on uncached Intel GPUs.
- Fixed exported graphs and bitrate plots always suggesting the same filename instead of naming after the video (#26).
- Fixed Calculate metrics prompting about film grain for videos whose saved scores were already loaded.
- Fixed the progress line showing `0.0 fps` and over an hour remaining during startup.
- Fixed unmatched CLI glob patterns reporting an `ffprobe` error instead of saying no files matched.
- Fixed holding arrow keys on frame-range spinboxes stepping only once (#28).
- Fixed Metric Graphs' time axis collapsing to a single `0:00:00` label on short clips or deep zooms.
- Fixed status lines and logs using internal FFmpeg decoder names (`d3d11va`, `cuda`, `qsv`) and calling test videos "distorted".
- Fixed Settings' "New videos use" dropdown clipping its label text.
- Fixed `vml-cli bitrate` printing each video's packet count twice when redirected to a file or pipe.

</details>

## v2.5.1

v2.5.1 eliminates 10–20+ second delays when loading cached results by skipping redundant black-bar detection, and fixes several black-bar cropping and export-dialog bugs.

### Performance
- **Instant saved-score loading:** Saved scores now appear immediately when videos are added instead of spending 5–10 s per 4K video re-running black-bar detection.

### Bug fixes

> **Recalculate if affected:** Earlier versions could mis-crop or slightly stretch encodes cropped by HandBrake or containing thin dark edges (#18, #20), lowering scores significantly.

**Key fixes**
- Fixed slightly cropped encodes (e.g., 1920x1078 from 1920x1080) being cropped again and rescaled (#18).
- Fixed cropped encodes that retained a thin dark edge (e.g., 1920x800 vs. 1918x800) being rescaled instead of aligned (#20).
- Fixed encodes that were both cropped and scaled (e.g., 1920x1078 → 1280x718) being stretched by a few rows.
- Fixed non-exact-ratio test videos (such as 854x480 or 1366x768 against 1080p) with black bars being compared a few rows off or refused.
- Fixed Export dialogs opening in the application folder instead of Settings' Export folder or Documents (#19).

<details>
<summary>More bug fixes (6)</summary>

- Fixed Manual black bars keeping an odd pixel row on odd-sized videos given `0:0:0:0` crop (e.g., 1920x1079).
- Fixed saved resolution tests of letterboxed videos recalculating unnecessarily after v2.5.
- Fixed Video Compare displaying an extra line under **Black bars > Source only** that scoring excluded.
- Clarified that "Calculate CPU metrics for 2 videos in parallel" does not apply to PSNR/SSIM/XPSNR when VMAF runs on GPU (#21).
- Fixed logs blaming an NVIDIA decoder when monochrome H.264 decoded on CPU on AMD/Intel GPUs.
- Expanded self-test to check the GPU VVC decoder and explain unavailable GPU decoders.

</details>

## v2.5

v2.5 adds frame-range statistics in Metric Graphs and Bitrate Viewer, manual black-bar cropping, multi-display CVVDP in the GUI, frame-based ranges, and near-instant seeking in raw `.266`/`.265` streams.

### Highlights
- **Frame-range statistics:** Shift+drag or enter start/end frames in Metric Graphs and Bitrate Viewer to inspect stats for any sub-range (#17), plus **Go to frame** (#16).
- **Manual black-bar crops & frame ranges:** Enter exact HandBrake/FFmpeg crop values (**Black bars > Manual**, `--source-crop`, `--test-crop`, #13) and score ranges by frame number (**Range > Frames**, `--frames`).
- **Multi-display CVVDP & film-grain comparisons:** Score CVVDP on additional displays without recalculating other metrics (#15), and compare a video with and without film grain side by side.
- **Near-instant raw stream seeking:** Jumping 1 hour into a 4K raw `.266` or `.265` stream in Video Compare now takes **4.6 s** instead of **4–5 minutes**.

### New features
- **Frame-range stats & Go to frame (#16, #17):** Shift+drag or type frame bounds in Metric Graphs and Bitrate Viewer to view mean, median, lows, and thresholds for just that range (shaded in graphs and PNG exports).
- **Manual black bars (#13):** Specify exact crops via **Black bars > Manual** or `--source-crop` / `--test-crop`.
- **Multi-display CVVDP (#15) & grain A/B:** Use **Also score CVVDP on…** to add extra display rows, or add a film-grain video twice to compare with and without grain.
- **Frame-based ranges & richer JSON results (#14):** Specify ranges in frames (`Range > Frames`, `--frames`); exported JSON now records settings, hardware/driver info, decoders, black-bar decisions, and step timings.
- **Video Compare polish:** Pressing Play at the last frame restarts from frame 0.

### Performance
- **Raw `.266` / `.265` seeking in Video Compare:** Jumping to 1 hour in a 4K raw stream drops from **4–5 minutes** to **4.6 s** (and **0.1–1.1 s** within already-read regions).

### Bug fixes

> **Recalculate if affected:** Odd-line black-bar crops previously rounded down instead of up like HandBrake (#12), and cross-resolution Auto black bars could be off by 1 line. Monochrome H.264 on GPU and mid-stream resolution-changing AV1 videos could also produce wrong scores.

**Key fixes**
- Fixed odd-line black bars rounding down instead of up like HandBrake, causing HandBrake-cropped encodes to be 2–4 lines shorter than the source (#12).
- Fixed cross-resolution test videos being cropped 1 line off under Auto black bars.
- Fixed test videos still probing when Video Compare opened not appearing in Video Compare, and fixed "detecting black bars…" getting stuck when switching tabs.

<details>
<summary>More bug fixes (12)</summary>

- Fixed wrong scores for AV1 videos changing resolution after the first 8 frames on NVIDIA/AMD GPUs, and for monochrome H.264 videos decoded on GPU.
- Fixed a possible macOS crash when Video Compare's window was covered, minimized, or restored as playback stopped.
- Fixed mid-stream resolution-changing VVC videos failing with a generic external-library error.
- Fixed decoding-order timestamp files failing across all decoders instead of being refused with a clear explanation.
- Fixed slow first-run shader compilation for GPU VVC after driver updates, a rare NVIDIA driver crash during that run, and slow closes on Intel GPUs.
- Fixed Video Compare playing nothing for raw streams shorter than the source, and added immediate length-mismatch warnings on add.
- Fixed stock-engine CVVDP/SSIMULACRA2/Butteraugli scores on full-range grayscale videos recalculating on every run.
- Fixed Cancel not responding while waiting for another run's GPU check, and missing FFmpeg showing raw WinError text instead of "not found".
- Fixed Metric Graphs' cursor line drifting on window resize, and graph drags sticking if the mouse button was released outside the window.

</details>

## v2.4

v2.4 adds BD-rate calculation, instant range scoring from cached runs, an experimental GPU VVC decoder, difference graphs, HandBrake-style black-bar detection, and up to 27x faster resolution tests.

### Highlights
- **BD-rate calculator:** New BD-rate tab and `vml-cli bdrate` command to measure bitrate savings at equal quality.
- **Up to 27x faster resolution tests** with custom target sizes, custom scalers, and SSIMULACRA2/Butteraugli/CVVDP support.
- **Instant time-range scoring & difference graphs:** Score any time range (`--range`)—instantly if already cached—and plot 2-video difference graphs (`--difference`).
- **HandBrake-style black bars & experimental GPU VVC decoder:** More accurate auto black-bar detection (#9), **Source only** mode (`--black-bars source`), and opt-in GPU VVC decoding (`--vvc-decoder`).

### Performance

| Area | Speedup | Details |
|---|---|---|
| **Resolution tests** | **Up to 27x faster** | Reworked pipeline with custom size/scaler and perceptual metric support |
| **VMAF on macOS** | **2x faster** | Faster macOS VMAF execution |
| **PSNR, SSIM & XPSNR beside GPU VMAF** | **1.2–1.5x faster** | Shares GPU VMAF's decode instead of decoding a second time |
| **4K VVC with AFGS1 film grain** | **1.1x faster** | Faster VVC grain decoding |
| **Metric Graphs cursor** | **Full refresh rate** | Pointer line now tracks at native display refresh rate |

### New features
- **BD-rate tab & `vml-cli bdrate`:** Calculate bitrate savings between encoders at equal quality.
- **Time-range scoring (`--range`) & difference graphs (`--difference`):** Score any time range (instant from saved scores) and compare two videos directly in Metric Graphs and Bitrate Viewer.
- **Improved black-bar detection (#9):** Matches HandBrake's detection rules and adds **Source only** cropping (`--black-bars source`) for pre-cropped encodes.
- **Experimental GPU VVC decoder:** Opt-in GPU VVC decoding in Settings or via `--vvc-decoder`.
- **HIP/CUDA fallback (#10) & Bitrate Viewer frame types (#11):** Restored optional HIP/CUDA support for GPUs with buggy Vulkan drivers; Bitrate Viewer now marks I/P/B frames and shows frame numbers on hover.
- **Raw video support & CLI updates:** Auto-reads frame rates from raw streams (or prompts / takes `--fps`), added `vml-cli bitrate`, recorded app build in saved scores, and replaced `--frames` with `--range`.

### Bug fixes

> **Recalculate if affected:** Earlier versions could produce wrong XPSNR on some >8-bit cropped films, reuse bicubic scores after switching scalers, score one extra frame on `--duration`, misread HLG/untagged/rotated/AV1-resize/>8-bit packed/full-range videos, or score raw streams at 25 fps.

**Key fixes**
- Fixed wrong XPSNR on some cropped >8-bit videos (e.g., 16.8 dB on identical frames).
- Fixed switching scaling algorithms (e.g., to Lanczos) reusing saved bicubic scores.
- Fixed `--duration` scoring one extra frame with a wrong VMAF value.
- Fixed a single GPU-unsupported video (such as interlaced) forcing all subsequent videos in the queue to CPU.
- Fixed Video Compare FFmpeg playback not stopping at EOF, stale labels after still-frame viewing, and raw-file stills always showing frame 0.
- Fixed Metric Graphs lines distorting during drags, dragging data out of view, and zooms turning blank after removing a line.
- Fixed Bitrate Viewer keeping stale graphs for overwritten files, resetting zoom on checkbox toggles, and guessing raw stream frame rates.

<details>
<summary>More bug fixes (26)</summary>

- Fixed untagged encodes of HLG sources being read as PQ in the GUI, AV1 resize encodes scoring wrong, rotated videos scoring inconsistently (mismatched rotations now error), and mid-stream color-tag changes scoring wrong.
- Fixed >8-bit `p210`/`y210`/`p410`/`rgb48` formats being compared at 8 bits, and untagged full-range (`yuvj`) videos being scored as limited range by perceptual metrics.
- Fixed CPU perceptual tools mistaking numbers in warnings for scores, `--film-grain without` ignoring failed grain scans, raw streams defaulting to 25 fps, and early-stopping XPSNR averaging partial runs silently.
- Fixed `--json` overwriting an input video of the same name, and `--csv` silently writing to a new filename on repeat runs.
- Fixed crashes on grayscale (4:0:0) VVC videos with AFGS1 film grain.
- Fixed partial duration-limited runs or mid-run Save results being saved as complete scores, and cut-short resolution tests saving partial scores.
- Fixed mid-edit input values applying during an active run, and single-metric failures discarding finished PSNR/SSIM/GPU VMAF scores.
- Fixed full disks or crashes leaving truncated results/CSV files in place.
- Fixed Windows AMD H.264 decoding mis-sizing first frames, raw `.yuv` files reusing black bars across `--size` changes, mid-stream size-changing videos failing self-comparisons, and brackets in custom VMAF model filenames failing runs.
- Fixed Video Compare freezing after seeking past an undecodable GPU frame.
- Fixed CLI glob patterns with accented characters or bracketed folders, `--fps 1e9` being accepted, local `ffmpeg.exe` shadowing PATH, and unavailable CVVDP being dropped silently.
- Fixed Bitrate Viewer solid-color row selection and bolding column titles on selection.

</details>

## v2.3

v2.3 adds VVC/AV1 film-grain support, AV2 decoding, up to 2x faster VVC scoring, 1.3–2x faster AMD GPU VMAF, and full macOS feature parity with Windows.

### Highlights
- **Film grain & AV2 support:** Score VVC (including 10-bit VVenC `--fga`), AV1, and AFGS1 videos with or without film grain, and decode AV2 (WebM, IVF, `.obu`) across scoring, Video Compare, and Bitrate Viewer.
- **Major VVC & AMD speedups:** Up to 2x faster CPU-decoded VVC scoring via shared decoding, 1.4–2.3x faster built-in VVC decoding, and 1.3–2x faster AMD GPU VMAF/NEG with 5–9x less CPU.
- **Full macOS parity:** Adds VVC film grain, AV2 decoding, HDR10/HLG display playback, 5.1/7.1 audio with Bluetooth latency sync, VideoToolbox GPU decoding, and Homebrew `ffmpeg-full` detection.

### Performance

| Area | Speedup | Details |
|---|---|---|
| **Black-bar detection (<17 s clips)** | **2.7x faster** | Faster detection on short videos |
| **VVC decoding** | **1.4–2.3x faster** | Built-in VVC decoder replaces FFmpeg's VVC decoder |
| **CPU-decoded VVC scoring** | **Up to 2x faster** | Decodes once for both CPU and GPU metrics |
| **AMD GPU VMAF & NEG** | **1.3–2x faster** | **5–9x less CPU** usage on AMD GPUs |

### New features
- **Film grain toggle (`--film-grain`):** Score VVC, AV1, and AFGS1 videos with or without film grain.
- **AV2 decoding:** Native AV2 support (WebM, IVF, `.obu`) for metrics, Video Compare, and Bitrate Viewer.
- **Perceptual GPU engine option (`--vship`) & Auto CVVDP display:** Choose GPU engine per video; CVVDP now defaults to Automatic (HDR display for HDR, SDR display for SDR).
- **Exports, fallback clarity & CLI:** Added right-click CSV/JSON export (#8), clear GPU fallback reasons, OS-matched update checks, and `--vship-pass`, `--model-v1`, `--gpu-decode`, and `--cvvdp-fill`.
- **macOS parity:** VVC film grain, AV2 decoding, HDR10/HLG playback on HDR displays, multichannel audio with delay compensation, `Ctrl+Tab` tab switching, VideoToolbox selection, Homebrew `ffmpeg-full` detection, and clean child-process shutdown.

### Bug fixes

> **Recalculate if affected:** Earlier versions could silently produce wrong scores under heavy GPU load, score 8-bit vs. 10-bit CPU SSIMULACRA2/Butteraugli 15–20% worse, mis-score lossless H.264 on Intel/AMD/pre-RTX-50 NVIDIA GPUs, or mis-score GPU-decoded MPEG-2/MPEG-4 Part 2 and 10-bit VVenC `--fga 3` encodes.

**Key fixes**
- Fixed silent wrong scores under heavy GPU load by detecting decoder failures and falling back to CPU with a note.
- Fixed CPU SSIMULACRA2 and Butteraugli scoring 8-bit references against 10-bit encodes 15–20% too low.
- Fixed wrong scores against lossless H.264 references (`x264 -qp 0`) on Intel, AMD, and pre-RTX-50 NVIDIA GPUs.
- Fixed already-cached metrics being recalculated when adding a new metric.
- Fixed Video Compare showing wrong frames in some MP4s (such as VVenC encodes).
- Fixed GPU runs failing/falling back and `ffprobe` errors on heavily loaded PCs.

<details>
<summary>More bug fixes (12)</summary>

- Fixed wrong scores for GPU-decoded MPEG-2 and MPEG-4 Part 2, 10-bit VVenC `--fga 3` without grain, and mid-stream resolution changes.
- Fixed CLI closing the console window losing `--json`/`--csv` outputs and reporting canceled videos as completed.
- Fixed 10-bit H.264 failing on the first try on pre-RTX-50 NVIDIA GPUs, and perceptual metrics switching engines after a single failed read.
- Fixed slight GPU-decoding score shifts on scaled 8-bit videos, and Video Compare VVC film grain darkening the image.
- Fixed open-GOP HEVC stream copies falling back to slower decoding, AMD VMAF v1 decoding some videos twice, and VC-1 retrying GPU decode six times.
- Fixed Cancel/close waiting for GPU probes, 5-second exit delays right after launch, Video Compare flashing the Videos tab after black-bar crop changes, and cached results omitting the scoring app version.

</details>

## v2.2.1

v2.2.1 introduces the Apple Silicon macOS port, dramatically faster and reference-accurate GPU SSIMULACRA2, Butteraugli, and CVVDP, raw video stream support, and key stability fixes.

*(Replaces v2.2, incorporating all v2.2 changes plus saved-score and NVIDIA GPU stability fixes.)*

### Highlights
- **macOS (Apple Silicon) support:** Native macOS 14.4+ build with GPU metrics and GPU-accelerated Video Compare playback.
- **Faster, reference-accurate GPU perceptual metrics:** Butteraugli **1.75–2.5x**, CVVDP **1.6–2.4x**, and SSIMULACRA2 up to **1.6x** faster, matching CPU reference accuracy (Butteraugli identical, SSIMULACRA2 within `0.0000001`, CVVDP to 5 decimals).
- **Raw video streams & streamlined GPU defaults:** Added `--fps`, `--size`, and `--pix-fmt` for raw `.264`/`.265`/`.266`/`.obu`/`.yuv` files, standardized on Vulkan for GPU metrics, and added automatic fallback before CPU.

### Performance
- **GPU perceptual metrics:** Butteraugli **1.75–2.5x**, CVVDP **1.6–2.4x**, and SSIMULACRA2 up to **1.6x** faster than previous Vulkan builds, with reference-exact accuracy.
- **Lower default VRAM usage:** SSIMULACRA2, Butteraugli, and CVVDP now run one at a time by default to conserve VRAM (optional single-pass mode remains in **Settings > GPU metrics**).

### New features & changes
- **Apple Silicon macOS build:** Native support for macOS 14.4+ with GPU metrics and Video Compare playback.
- **Raw streams & inherited color tags:** Added CLI `--fps`, `--size`, and `--pix-fmt` for raw streams and `.yuv` files; untagged videos inherit color tags from their counterpart (e.g., `.y4m` against HDR10).
- **UI & CLI refinements:** Added app icon, large shortcut hints (`S`, `←/→`, `Space`) on Video Compare's empty screen, automatic Vulkan default (with CUDA fallback for VMAF on NVIDIA), GPU fallback notes in CLI results/JSON, frame counts in CVVDP JSON, 1-second terminal progress updates, and unlimited-length CPU fallback for SSIMULACRA2/Butteraugli.

### Bug fixes

> **Recalculate if affected:** Earlier versions could produce wrong VMAF/PSNR/SSIM/XPSNR scores when color range or matrix differed between videos, or misread untagged/chroma-sited/grayscale videos in perceptual metrics.

**Key fixes**
- Fixed GPU-saved SSIMULACRA2, Butteraugli, and CVVDP scores from earlier versions being recalculated unnecessarily.
- Fixed GPU VMAF occasionally crashing on NVIDIA GPUs and falling back to CPU.
- Fixed wrong VMAF, PSNR, SSIM, and XPSNR scores when the test video's color range or matrix differed from the reference's, and mismatched color matrices on untagged videos.
- Fixed changing a VMAF model clearing the video's other metric scores, and CLI relative paths causing CVVDP failures or CPU fallbacks.

<details>
<summary>More bug fixes (12)</summary>

- Fixed perceptual metrics stretching mismatched aspect ratios instead of refusing them like VMAF.
- Fixed full-range 8-bit vs. 10-bit scores and cross-resolution scores shifting slightly with GPU decoding enabled.
- Fixed half-pixel chroma siting mismatches when only one video declared chroma siting, and low-contrast full-range grayscale reads.
- Fixed canceling the custom VMAF model dialog resetting the row to Auto and clearing scores, and cleared videos being skipped on the next run.
- Fixed huge `--threads` or `--subsample` CLI values hanging, duration/subsample/threads boxes applying digit-by-digit while typing, missing `--model` files failing late, `-q` hiding CSV write errors, and high-DPI PNG graph titles rendering too small.

</details>

## v2.1

v2.1 is a full C++ rewrite of VideoMetricsLab—delivering a smaller download, 3x faster startup, far lower RAM usage, and 3.2–4.4x faster GPU VMAF on NVIDIA via Vulkan.

### Highlights
- **Full C++ rewrite:** Download shrinks from 87 MB to **39 MB**, startup is **3x faster**, idle RAM drops from 87 MB to **26 MB**, and full runs are **1.25x faster** with 28% less CPU.
- **Vulkan GPU VMAF on NVIDIA:** **3.2–4.4x faster** than CUDA for VMAF v0.6.1 and VMAF NEG under Auto backend.
- **Video Compare memory & UI polish:** Frees memory 30 s after leaving Video Compare (0.1 GB vs. 7.6 GB for four 4K videos), **6x less CPU** hovering graphs, VVC film-grain synthesis in Video Compare, and FFmpeg-based playback replacing GStreamer.

### Performance

| Area | Improvement | Details |
|---|---|---|
| **NVIDIA GPU VMAF & NEG** | **3.2–4.4x faster** | Uses Vulkan by default on NVIDIA GPUs instead of CUDA |
| **Perceptual multi-metric pass** | **1.1x faster** | SSIMULACRA2, Butteraugli, and CVVDP share one pass when VRAM allows |
| **App startup & idle RAM** | **3x faster** / **26 MB** | Idle RAM down from 87 MB; download size down from 87 MB to **39 MB** |
| **Video Compare idle RAM** | **0.1 GB** (was 7.6 GB) | Releases decoded buffers 30 s after leaving the tab |
| **Graph hover & overall runs** | **6x less CPU** / **1.25x faster** | Smoother graph hovering; 28% less CPU on 4K multi-video runs |

### New features & changes
- **VVC film grain in Video Compare** and **FFmpeg playback** (replacing GStreamer).
- **Consistent frame-number pairing** across all CPU and GPU metrics.
- **Per-video graph color picker** in Metric Graphs and Bitrate Viewer.
- **CLI additions:** `--colour` for untagged videos (with guessed-color warnings), `--frames N`, and repeatable `--cvvdp-display`.

### Bug fixes

**Key fixes**
- Fixed saved VMAF scores displaying under the wrong model, and CLI occasionally dropping a video's metrics from tables/JSON.
- Fixed excessive memory growth on long runs (up to 2.1 GB CPU / 770 MB GPU over 3 hours at 60 fps).
- Fixed Video Compare applying one video's black bars to another, keeping stale crops/stills after reference changes, and jumping to the first video when scores arrived.
- Fixed Settings rows overlapping on high-DPI or small windows (#6) and untranslated strings across several tabs.

<details>
<summary>More bug fixes (13)</summary>

- Fixed CVVDP display editor modifying unedited fields, crashes closing with a typed reference path, and a possible GPU VMAF v1 crash on startup failure.
- Fixed CPU SSIMULACRA2/Butteraugli occasional frame-read failures and `"frames compared"` being one frame short on some duration limits.
- Fixed loaded saved runs retaining old resolution tests or showing reference metadata on resolution tests.
- Fixed Video Compare dropping frames on lagging background decoders, leaking decoders until exit, and flashing the Videos tab after black-bar detection.
- Fixed crashed/killed runs leaving up to 1.4 GB of temp files, unreported export/save failures, inconsistent graph colors, and folders named `ffmpeg.exe` breaking FFmpeg detection.

</details>

## v2.0

v2.0 brings GPU VMAF, VMAF NEG, and VMAF v1 to every GPU (NVIDIA, AMD, Intel) via Vulkan, speeds up all CPU metrics and Video Compare dramatically, slashes memory usage, and adds the `VideoMetricsLab-cli` command-line tool.

### Highlights
- **Cross-vendor GPU VMAF (Vulkan):** VMAF v0.6.1, NEG, and v1 now run on NVIDIA, AMD, and Intel GPUs—up to **28x faster** than a 24-core CPU and **4.8–6.4x faster** than CUDA.
- **Much faster CPU metrics & software decode:** Built-in PSNR/SSIM/XPSNR **2.7–11x faster**, CPU SSIMULACRA2/Butteraugli **7x faster**, and in-app software decoding **1.8–2.7x faster** for VVC.
- **120 fps 4K HDR Video Compare & huge RAM savings:** 4K HDR playback jumps from 14 to **120 fps** at 1/15th the CPU; 4K VMAF v1 RAM drops from 13.8 GB to **2.6 GB**; idle RAM drops from 840 MB to **180 MB**.
- **Command-line tool & UI upgrades:** New `VideoMetricsLab-cli`, dark theme, drag-and-drop/sorting, Video Compare zoom and Display P3 HDR playback, and best/worst cell highlighting.

### Performance

| Area | Speedup / Savings | Details |
|---|---|---|
| **GPU VMAF v0.6.1 & NEG (Vulkan)** | **Up to 28x** vs. CPU / **4.8–6.4x** vs. CUDA | Cross-vendor Vulkan compute shaders on NVIDIA, AMD, and Intel; 35% less VRAM on NVIDIA CUDA |
| **GPU VMAF v1 (Vulkan)** | **Up to 17x** vs. CPU | Runs on any GPU with exact CPU-matching scores; 4K RAM drops **13.8 → 2.6 GB** |
| **PSNR, SSIM & XPSNR** | **2.7–11x faster** | Calculated directly in-app instead of through FFmpeg filters |
| **CPU SSIMULACRA2 & Butteraugli** | **7x faster** | Faster CPU perceptual pipeline |
| **In-app software decoding (e.g., VVC)** | **1.8–2.7x faster** VMAF | Decodes GPU-unsupported codecs inside the app |
| **Video Compare 4K HDR** | **14 → 120 fps** | Uses 1/15th the CPU and 0% CPU when idle; idle app RAM drops **840 → 180 MB** |

### New features
- **`VideoMetricsLab-cli`:** Full scriptable command-line interface for automated comparisons.
- **Video Compare upgrades:** Display P3 GPU HDR playback and video zoom.
- **UI & workflow:** Dark theme (auto or manual), best/worst metric highlighting, drag-and-drop videos, reference path paste, row reordering, column sorting, persisted black-bar cache, and session video reopen.

### Bug fixes

> **Recalculate if affected:** XPSNR was previously weighted by the test video instead of the reference (scores rise 0.9–1.8 dB; v1.4 XPSNR scores are recalculated automatically). 10-bit H.264 on AMD GPUs could also produce wrong scores.

**Key fixes**
- Fixed XPSNR weighting using the test video instead of the reference.
- Fixed MP4 references seeking a few frames behind the test video, partly green frames on some NVIDIA GPUs, missing/wrong audio tracks, choppy audio when decoding lagged, and playback pauses when black-bar detection finished.

<details>
<summary>More bug fixes (10)</summary>

- Fixed wrong scores or hangs on 10-bit H.264 decoded on AMD GPUs, and disabled >1080p CVVDP on Intel GPUs where it caused driver hangs.
- Fixed cut-short test videos triggering hours-long CPU SSIMULACRA2/Butteraugli fallbacks, and 10-bit H.264 failing first on Intel/AMD FFmpeg GPU decode.
- Fixed GPU memory growth moving Video Compare between HDR and SDR displays, orphaned FFmpeg processes after crashes, UI freezes seeking slow files, blank re-added videos, raw streams reported as VFR, and stale playing/buffering status while paused.

</details>

<details>
<summary>Technical details: How GPU VMAF works</summary>

v2.0 ports VIF, ADM, and motion to Vulkan compute shaders using exact integer arithmetic and CPU-built lookup tables so every feature matches CUDA bit-for-bit across NVIDIA, AMD, and Intel GPUs, and implements VMAF v1's features (ADM3, motion3, CAMBI, SpEED) on the GPU matching CPU scores exactly. Where supported, GPU-decoded frames stay on the GPU without system-memory copies. Each GPU is self-checked against known results before use, and GPU scoring runs in an isolated process so driver crashes cannot close the app.

</details>

## v1.4

v1.4 adds NVIDIA GPU acceleration for VMAF v0.6.1 and VMAF NEG, direct GPU-decoder handover across NVIDIA/Intel/AMD, Intel GPU SSIMULACRA2 support, and crash-isolated GPU scoring.

### Highlights
- **NVIDIA GPU VMAF & VMAF NEG:** First GPU-accelerated VMAF support, matching CPU scores within `0.00006` (and NEG within `0.0008`).
- **Direct GPU decoder handover:** GPU metrics read frames straight from NVIDIA, Intel, and AMD hardware decoders instead of FFmpeg pipes.
- **Crash-isolated GPU scoring:** Driver or GPU metric crashes no longer close the app.
- **Intel GPU SSIMULACRA2 & improved progress:** Added Intel GPU SSIMULACRA2 and reworked per-metric progress with time remaining.

### Bug fixes

> **Recalculate if affected:** CPU SSIMULACRA2 and Butteraugli previously diverged significantly from GPU scores on SDR video (automatically recalculated once); odd-sized NVIDIA-decoded videos and dropped-frame videos could also score wrong.

**Key fixes**
- Fixed CPU SSIMULACRA2 and Butteraugli diverging from GPU scores on SDR video.
- Fixed GPU metrics on Intel-only GPU PCs and AMD FFmpeg GPU decoding not being used.
- Fixed MKV Video bitrate column including audio tracks.

<details>
<summary>More bug fixes (13)</summary>

- Fixed wrong scores on odd-sized NVIDIA GPU-decoded videos, mismatched frames on dropped/extra-frame videos, and mismatched 24/23.976, 30/29.97, and 60/59.94 fps pairs being accepted.
- Fixed truncated videos being scored instead of failing, and MKVs with longer audio tracks failing for mismatched duration.
- Fixed missing XPSNR with subsampling + GPU VMAF, cover-art-first MP4s comparing the cover, Unicode/CJK filenames failing to load, exit crashes without a Vulkan driver, duplicate rows on saved-run load, wide Spanish/Portuguese windows, Video Compare status without audio, and occasional source-run crashes.

</details>

<details>
<summary>Technical details: How NVIDIA GPU VMAF works & known issues</summary>

Bundles a custom CUDA VMAF build incorporating 12 upstream pull requests (#1477, #1573, #1583, #1612, #1614, #1644, #1647–#1652) to fix NaN VIF scores, motion races, and edge mismatches so GPU scores match CPU scores closely enough to share cached results. Runs in an isolated child process with direct NVIDIA decoder handover.

**Known issues in v1.4:** CVVDP failed at 4K on Intel Core Ultra 9 285K integrated graphics; CPU vs. GPU SSIMULACRA2 differed on HDR (PQ) video (use GPU for HDR).

</details>

## v1.3

v1.3 adds 20 UI languages, Intel GPU Vulkan support, broader color-space handling, per-metric incremental saving, session logs, and automatic GitHub update checks.

### Highlights
- **20 languages:** Automatic Windows display language detection with manual selection in **Settings > Window > Language** (logs and exports stay in English).
- **Intel GPU & broader color support:** Added Vulkan GPU backend (enabling Intel GPUs) and GPU support for BT.2020 SDR, SMPTE 170M, Display P3, ICtCp, YCgCo, monochrome, and alpha videos.
- **Incremental saving & usability:** Metrics save as each finishes (stopping mid-run keeps finished scores), failed cells explain why on hover, optional single-pass perceptual scoring, session log export, update checks, and sleep prevention during runs.

### Bug fixes
- Fixed slightly early test frame timestamps comparing against the previous source frame and causing near-zero VMAF NEG/XPSNR clusters (frames now match nearest in time), plus minor reliability fixes.

## v1.2.1

v1.2.1 adds VMAF v1 with automatic resolution-based model selection, reworks CPU/GPU run status and ETA, preserves finished metrics on cancel, and fixes saved-model and checkbox persistence bugs.

- Added dedicated **VMAF v1** column (auto-selecting 4K/1.5H at 4K+ and 1080p/3H below 4K) and labeled the existing column **VMAF v0.6.1**.
- Reworked run status with separate CPU/GPU progress and more accurate queue ETAs; canceling now keeps finished metrics and stays on the Videos tab; Video Compare avoids re-checking the reference on test switches.
- Fixed saved VMAF scores not loading under Auto model and column metric checkboxes resetting after restart.

## v1.2

v1.2 adds GPU-accelerated ColorVideo VDP, SSIMULACRA2, and Butteraugli (with CPU fallback for SSIMULACRA2/Butteraugli), per-second CVVDP graphing, and the **Add/remove metrics** control to add metrics without recalculating existing scores.

## v1.1.1

v1.1.1 displays the app version in the window title, omits library version metadata from non-VMAF cache entries, and fixes metric graphs clipping VMAF v1 scores above 100.

## v1.1

v1.1 bundles Netflix VMAF v1.0 models (standard, 4K, phone, HFR), introduces a shared metric registry with per-metric provenance/cache identities, and improves graph and readout handling.

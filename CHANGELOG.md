# Changelog

## v3.2

v3.2 adds native in-app and GPU decoding for 4:2:2, 4:4:4, and ProRes 422 video, speeds up most CPU metrics with new SIMD and AVX-512 code (including up to 4x faster CIEDE2000 and ~2x faster VMAF and CAMBI), and brings major GPU speedups (up to 5x faster CAMBI, 94% faster SSIMULACRA2 on Apple Silicon, and 62% faster AV2 decoding). It also cuts startup, range-seeking, black-bar detection, and bitrate-scanning times, adds a redesigned per-video progress display, smarter update notifications, automatic shifted-crop detection, and fixes a wide range of bugs.

### Performance and decoding

- **In-app and GPU decoding for 4:2:2 and 4:4:4 video:** 8-bit and 10-bit 4:2:2 and 4:4:4 videos (H.264, HEVC, AV1, VP9, VVC, AV2, MPEG-2, and FFV1) are now decoded directly inside the app instead of piped through external FFmpeg processes, making CPU-decoded VMAF 74–109% faster at 4K60 with ~1 GB less RAM. Hardware decoding is now used on supported GPUs:
  - **NVIDIA:** Hardware decoding for H.264 4:2:2 and HEVC 4:2:2/4:4:4 with GPU chroma conversion (another 47–118% faster for VMAF on an RTX 5090; 4K60 HEVC 4:2:2 VMAF + SSIMULACRA2 drops from 18.0 s in v3.1.1 to 4.3 s).
  - **Intel:** Hardware decoding for HEVC 4:2:2 and 4:4:4, cutting CPU time to roughly a quarter (38 → 7 CPU s for 4K60 VMAF on a Core Ultra 9 285K).
  - **macOS:** VideoToolbox hardware decoding for HEVC 4:2:2 and 4:4:4, sharply reducing CPU usage on Apple Silicon.
- **In-app and GPU decoding for ProRes 422:** ProRes Proxy, LT, 422, and HQ are now decoded directly inside the app (70–74% faster than external FFmpeg pipes on CPU alone) and GPU-accelerated where available:
  - **Windows and Linux discrete GPUs (NVIDIA and AMD):** Hardware-accelerated via Vulkan compute-shader decoding with direct GPU handover (up to 2.3x faster than CPU decoding at 4K60 on an RTX 5090: VMAF 5.25 → 2.14 s; VMAF + SSIMULACRA2 9.71 → 4.85 s). Integrated GPUs stay on the CPU decoder.
  - **macOS:** Uses Apple's VideoToolbox hardware ProRes engine directly inside the app.
- **Major CPU metric speedups (SIMD: AVX2, AVX-512, NEON):** Every major CPU metric is faster with identical scores (whole-run numbers on an i7-10700 unless noted):
  - **CIEDE2000:** 3.5–4.0x faster (1080p: 27 → 110 fps; 4K: 8 → 28 fps) via AVX2 SIMD and skipping identical pixels, plus another 5–13% less CPU time with AVX-512.
  - **PSNR-HVS-M:** Up to 2.7x faster per thread with AVX2 (84–169% faster on a Core Ultra 9 285K), with further gains on AVX-512.
  - **CAMBI:** ~2x faster (1080p: 232 → 458 fps; 4K: 55 → 115 fps) via faster pooling and run-length column counting, and up to 10% less CPU time on Apple Silicon via NEON.
  - **VMAF and VMAF NEG:** 90–96% faster (1080p: 77 → 147 fps; 4K: 18 → 35 fps; VMAF + NEG together 17.3 → 9.1 s at 1080p and 18.5 → 9.8 s at 4K) via AVX2/AVX-512 SIMD and sharing common features when multiple VMAF models run together.
  - **Butteraugli:** 43–64% faster (1080p: 7.6 → 12.5 fps; 4K: 1.5 → 2.15 fps) via parallelized 3-norm summation, vectorized half-resolution passes, and improved blur/ring handling; 26–36% faster at 4K on Apple M1 Pro.
  - **XPSNR:** 18–34% less CPU time with AVX2, and 35–46% less CPU time with AVX-512.
  - **SSIM and MS-SSIM:** Up to 23% less CPU time with AVX-512 (Zen 4, Zen 5, and newer Xeons), plus small improvements on all CPUs.
  - **VMAF v1:** 9–12% faster (1080p: 137 → 149 fps; 4K: 34.3 → 38.5 fps) via a faster SpEED solver (up to 2.6x faster at 1080p) and NEON decimation on ARM.
  - **HDR VMAF:** ~33% less CPU time for HDR color conversion on Apple Silicon via fused NEON passes, and 100–400 MB less committed memory on all CPUs.
- **Major GPU metric speedups:** Rewritten and consolidated Vulkan compute shaders make nearly every GPU metric faster with identical scores:
  - **CAMBI:** Up to 3.6x faster on NVIDIA (2.15 → 0.60 ms/frame at 3840x1608 on an RTX 5090), 2x faster on Intel integrated graphics (57.8 → 29.2 ms), and 4–5.4x faster on Apple Silicon (19.6 → 4.8 ms at 3840x1608; 37.8 → 7.0 ms at 4K on an M1 Pro) by keeping pooling on the GPU.
  - **SSIMULACRA2:** 94% faster on Apple Silicon (62.6 → 32.2 ms at 4K on an M1 Pro) and 18–20% faster on AMD Radeon 780M.
  - **HDR VMAF:** 34% faster at 4K on an RTX 3070 (143 → 192 fps), 1.9x faster GPU time on an RTX 5090 (2.04 → 1.08 ms at 3840x1608), 46% faster on Intel integrated graphics (51.9 → 35.5 ms), 30% faster on AMD Radeon 780M (10.55 → 8.11 s), and SpEED chroma now runs on the GPU on Apple Silicon.
  - **VMAF v1:** 38% faster GPU time on an RTX 5090 (0.78 → 0.56 ms at 3840x1608), 47% faster on Intel integrated graphics (19.6 → 13.3 ms), 13% faster on AMD integrated graphics when CPU-decoded, and 11–18% faster on Apple Silicon with SpEED chroma moved to the GPU.
  - **VMAF YUV (chroma):** 4.2x faster for U/V alone on an RTX 3070 (3.76 → 0.89 ms at 3840x1608) by consolidating into one GPU context and copying directly from the decoder. Odd-resolution VMAF YUV, MS-SSIM YUV, and CIEDE2000 now run on the GPU instead of falling back to the CPU.
  - **VMAF (Apple Silicon):** 24% faster GPU time at 4K on an M1 Pro (13.2 → 10.7 ms/frame) using wider Vulkan tiles.
  - **MS-SSIM and MS-SSIM YUV:** 4–9% faster GPU time on NVIDIA and Intel GPUs.
- **Faster AV2 decoding:** AV2 decoding is 62% faster at 1080p (612 → 993 fps on 8 threads; peak memory increases from ~550 MB to ~1,000 MB).
- **Faster range seeking, startup, black-bar detection, and bitrate scanning:**
  - **Range seeking:** Ranged runs (`--frames` / time ranges) now seek directly to the start of the range for AV1 (including with film grain), VVC and HEVC with film grain (when the landing keyframe carries its own grain parameters), and MKV files without a header frame count—up to 12.6x faster for late ranges in VVC films (131.5 → 10.4 s). Seek proofs are now computed once per run and shared across passes.
  - **Black-bar detection:** In the GUI, black-bar detection now runs in the background as soon as videos are added when set to Auto, so results are often ready before you start a run. AV1, VVC, and AV2 keyframe previews now decode in-process (VVC detection 2.5–3.5x faster), and clips where multiple preview timestamps share a keyframe decode that segment once instead of repeatedly (up to 4.5x faster on short 4K clips).
  - **Startup and bitrate scanning:** Startup checks (video probing, FFmpeg verification, GPU checks, and pre-warming the next scoring process) now overlap in parallel, cutting short-run startup time by 15–47% (1–2 s faster on typical runs). Whole-file and range packet reads now run directly inside the app instead of spawning `ffprobe`, making Bitrate Viewer and CLI bitrate scans 25–56% faster.
  - **Lower memory for reference fingerprinting:** Saved-score runs now reuse existing reference fingerprints instead of re-decoding five frames with FFmpeg, and new references limit fingerprint decoding to 4 threads per frame (cutting peak RAM roughly in half on high-core CPUs).
- **Shared GPU passes and smarter metric scheduling:** VMAF, SSIMULACRA2, Butteraugli, and CVVDP can now share a single GPU pass on NVIDIA and Apple GPUs so each video is decoded once (including for 4:2:2, 4:4:4, and ProRes 422), spilling the heaviest metrics into follow-up passes if free VRAM is tight (now measured against actual system-wide GPU memory on Windows, and up to 75% of available unified memory on macOS instead of a fixed 6 GB cap). Light GPU metrics can also run alongside heavy ones, and slow CPU metrics now get their own pass so they no longer hold up GPU VMAF.
  - On an RTX 3070, VMAF + SSIMULACRA2, VMAF + CVVDP, and VMAF + Butteraugli are 19–50% faster (with startup; 11–39% faster on long videos), and default metrics are 6–21% faster overall (3–4% on long videos; 12–13% on an RTX 5090, and 17–37% for 4:2:2, 4:4:4, and ProRes 422).
- **Broader GPU decoding by default:** macOS now defaults to VideoToolbox GPU decoding for all supported codecs and bit depths (except interlaced H.264, which VideoToolbox rejects) to minimize CPU usage. Video alignment also decodes both videos on the GPU from 720p upward (above 720p on Intel, all sizes on macOS), cutting CPU usage roughly in half.
- **Smoother Video Compare playback on macOS:** Metal frame pacing now holds frames for their proper display refresh duration on 120 Hz ProMotion displays (cutting wrong-duration frames from 21–56% down to ~0.3–4%), and Metal scaling no longer blocks frame presentation.

### New features

- **Redesigned per-video progress display:** Each active video now shows an overall progress bar, percentage (which never moves backward), and time remaining across all of its passes, along with dedicated live lines for CPU metrics, GPU metrics, and the decoder used for the reference and test video. The CLI uses the same unified progress model, with a clean single-line status on terminals and per-pass entries in `--progress jsonl`.
- **Smarter update notifications:** Versions more than 3 releases behind now show a yellow **Update recommended** badge listing the missed releases and their summaries, while versions that have a newer point-release bug fix show a red **Important update** badge. Update checks now run completely off the UI thread with an 8-second timeout, so slow networks or Windows proxy lookups never delay startup or shutdown.
- **Automatic detection of slightly shifted crops (by @jakejackson):** When an encode is cropped to the right dimensions but offset by a few pixels from the reference's picture (for example, leaving a thin strip of black bar on one edge), the app now detects the shift automatically, logs a warning, and compares only the overlapping picture area instead of silently producing ruined scores.
- **Pause Video Compare when hidden on macOS:** Hiding the app with `Cmd+H` now pauses Video Compare playback and audio, matching minimize behavior.

### Bug fixes (9 by @jakejackson)

**Accuracy and data integrity**
- Fixed scaled comparisons reusing saved scores from a different scaling algorithm (such as showing Lanczos scores when Bicubic was selected) and migrated misfiled score folders back to their correct algorithm.
- Fixed AV1 videos whose bit depth changes mid-stream (8-bit to 10-bit) producing severely corrupted scores on NVIDIA GPUs.
- Fixed VVC videos using palette mode failing to score; the app now detects palette mode up front and routes those files to FFmpeg since the built-in VVC decoder does not support it.
- Fixed CPU VMAF and ADM-based metrics giving wrong scores on narrow 10-bit videos (widths of `32n+1` or `32n+2` up to 514 px) and on ARM CPUs for 8-bit widths divisible by 8 but not 16.
- Fixed GPU VVC decoding applying film grain from skipped leading frames to the first frame after a seek or open-GOP cut, and stopped retaining film-grain metadata in memory for the entire duration of a film.
- Fixed saved CVVDP scores for a sub-range of a video with a reference lead scoring the wrong timestamps, and fixed whole-video comparisons with a reference lead failing to reuse their saved per-frame scores.
- Fixed videos whose embedded cover image is listed before the video stream being misidentified by their cover art when remux recognition is enabled, or reporting wrong frame counts and sizes.
- Fixed a power loss or crash during a save potentially leaving an empty `settings.json` or empty saved-score files behind, and prevented unreadable or locked `settings.json` and `speeds.json` files from wiping out existing settings or speed history (including refusing Profile Import when settings could not be opened, by @jakejackson).
- Fixed closing a second window (or running `vml-cli settings import` alongside an open window) overwriting settings changed in the first window, and prevented saving Settings from clobbering unknown settings written by newer versions.
- Fixed `vml-cli` allowing an output file that is a hard link to an input video to overwrite the input (by @jakejackson), and rejected commands where two output options point to the same file.
- Fixed cancelling a run mid-way discarding already-completed CPU SSIMULACRA2 scores while Butteraugli was running, and fixed a failing secondary CPU perceptual metric discarding an already-finished metric's score.

**Decoding, GPU stability, and cancellation**
- Fixed cancelling a GPU pass (via Cancel, Ctrl+C, or timeouts) abruptly terminating the process and triggering NVIDIA driver error Event 153 on some GPUs (such as the RTX 3070). Passes now shut down cleanly, and cancelling no longer hangs waiting for slow exits or leaves suspended `ffmpeg`/`ffprobe` processes behind on Windows.
- Fixed VMAF v1 failing immediately on AMD GPUs when one video was GPU-decoded and the other was software-decoded, and fixed open-GOP HEVC range seeks returning frames out of order on AMD AMF.
- Fixed AMD and Windows hardware decoders hanging indefinitely if a decoder stalls, and fixed several AMD Vulkan handover synchronization and memory bugs on device loss or allocation failure.
- Fixed a startup hang on multi-GPU systems when the first GPU's Vulkan device cannot be initialized during GPU metric checks.
- Fixed closing the Intel GPU decoder and Video Compare's native player stalling for 5–70+ seconds while the CPU is under heavy load.
- Fixed a mid-run GPU decoder failure wasting an extra pass before falling back to the CPU, and fixed a transient GPU failure leaving VMAF v1 stuck on the CPU until restart.
- Fixed CAMBI failing to initialize on the GPU leaving broken passes active for other metrics in the same Vulkan context.
- Fixed opening multiple VVC decoders concurrently (such as during black-bar detection) occasionally crashing with a double-free.
- Fixed mid-stream bit-depth or color-tag changes being misreported as resolution ("picture size") changes.
- Fixed overwriting a video under the same filename while the app is open reusing stale cached decoder and timestamp facts from the old file, and fixed Windows symbolic links using the link's timestamp instead of the target file's.

**Video alignment and ranges**
- Fixed finding a clip cut from deep inside a long film (past 30 s) taking up to ~20 minutes by decoding the whole film instead of locating it in seconds.
- Fixed video alignment failing on AV2 videos of different lengths, and fixed switching the reference video leaving old frame leads attached to test rows.
- Fixed ranged comparisons with subsampling refusing metrics that always score every frame (such as XPSNR) when the range falls between subsampling intervals (by @jakejackson), and fixed `settings.compared_frames` in JSON results reporting frames past the end of the range or video (by @jakejackson).
- Fixed multi-display `--cvvdp-display` runs on aligned or lead-offset videos failing on additional displays or omitting the scored range's bitrate.
- Fixed a comparison file with a time-based range keeping its old range if a new reference was chosen before the first finished loading.

**Video Compare, graphs, exports, and UI**
- Fixed Video Compare overwriting a frame number or timestamp while you are typing it during playback, and fixed closing a Video Compare dropdown with `Esc` trapping keyboard shortcuts (both by @jakejackson).
- Fixed Video Compare seeks in MPEG-TS files landing on the wrong keyframe or ending playback, HEVC seeks briefly showing a frame from before the seek, open-GOP H.264 seeks on macOS showing wrong frames, HEVC/VVC end-of-sequence NAL units misaligning later frames, and raw 3D (MV-HEVC) streams seeking to half the requested frame number.
- Fixed Video Compare audio tracks that start late allocating gigabytes of silence or crashing the app.
- Fixed Video Compare native playback not rescaling properly when moving the window between monitors with different DPI scaling, and fixed `Next worst` trying to jump past the end of a newly added shorter video.
- Fixed `Save as...` in Video Compare, Metric Graphs, Worst Frames, and the Bitrate Viewer saving the live state after the dialog closed instead of what was shown when you clicked Save, and fixed exporting graphs freezing the window.
- Fixed Metric Graphs' floating readout covering too much of the plot with many metrics, hiding all videos on short windows, truncating wide scores, or showing unshortened filenames on the difference line.
- Fixed typing a time into one end of a graph range shifting the other end, and fixed inaccurate tooltips/legends (PSNR YUV infinity note, PSNR-HVS-M infinity tooltip, Worst Frames legend colors, and a false whole-file bitrate warning on ranged BD-rate runs).
- Fixed `Saved Results > Reports` and `vml-cli saved audit` crashing on a single corrupted score file, and fixed `Delete...` leaving half-deleted folders or staying disabled after an error.
- Fixed `F5` starting a run when the typed reference path could not be read (by @jakejackson), importing a `Test both` run file losing its variant type, and `vml-cli compare --list` failing when a comparison file requests VMAF YUV without VMAF.
- Fixed `vml-cli devices` reporting CPU instead of GPU for CAMBI, CIEDE2000, MS-SSIM, and HDR VMAF when the GPU engine calculates them, and fixed `--json FILE` not being written if stdout closed early.
- Fixed settings saves and FFmpeg path checks blocking the UI thread, and fixed screen readers (VoiceOver, Narrator) not triggering the Pause button or checkable appearance/plot controls.
- Fixed custom themes (Dim, Paper, Desert, Mocha, Joker, Nitrate, Phosphor) not applying their own colors to hints, badges, and the FFmpeg banner, and fixed quick second clicks on Health Report / Report Card column headers not reversing the sort order.
- Fixed macOS `Locate ffmpeg` resolving Homebrew symlinks to versioned Cellar paths that break after Homebrew updates, fixed an intermittent macOS `Bad address` error when launching `ffmpeg`, fixed a per-frame memory leak in Metal scaling, and fixed a rare macOS crash when closing Video Compare during window notifications.

## v3.1.1

v3.1.1 adds automatic video alignment so videos with different lengths, start offsets, or clipped segments are matched by content and scored accurately. It also introduces concurrent GPU metric grouping (up to 3x faster for multi-pass combinations), zero-copy GPU handover for SSIMULACRA2, Butteraugli, and CVVDP, in-app VideoToolbox GPU decoding on macOS, much faster black-bar detection and Blu-ray seeking, worst-frame stepping in Video Compare, persistent graph colors with a floating readout, Relocate files and Health Reports in Saved Results, a script- and agent-friendly CLI, and over 30 bug fixes.

### Performance and decoding

- **Concurrent GPU metric grouping:** Multiple GPU metrics for a video now run side by side in a single GPU pass whenever they fit in VRAM and compute budget, instead of waiting one after another—up to 3x faster for combinations that previously required three passes. Heavy metrics (Butteraugli, CVVDP) still run individually, and integrated GPUs run one metric at a time. **Settings > Metrics > Calculate more GPU metrics at the same time** doubles the concurrent GPU budget for high-end cards with spare VRAM.
- **Zero-copy GPU handover for SSIMULACRA2, Butteraugli, and CVVDP:** GPU-decoded frames (from NVIDIA, AMD, or GPU VVC decoders) now stay in GPU memory instead of copying back and forth through system RAM—making the three metrics together 14% faster at 4K on an RTX 5090 and 11% faster on an RTX 3070, with ~230 MB less RAM.
- **In-app VideoToolbox GPU decoding on macOS:** Hardware-decoded H.264, HEVC, AV1, and VP9 videos now decode directly inside the app instead of piping through an external FFmpeg process, cutting CPU usage by 67–90% and making 4K 10-bit HEVC PSNR, SSIM, and XPSNR 46% faster on an M1 Pro (and up to 3.2x faster with two test videos).
- **Much faster black-bar detection:** VVC and AV2 detection is 4–5x faster (10 s clip: 4.1 → 1.0 s at 1080p; 12.0 → 2.4 s at 4K) by decoding once for all ten preview frames instead of launching FFmpeg per preview. All other codecs are 1.3–2x faster by decoding previews in parallel inside the app (4K HEVC: 4.1 → 2.0 s; 1080p H.264, AV1, VP9, and MPEG-2: 1.3–1.6x).
- **Direct seeking for H.264 Blu-rays and faster repeated-timestamp scoring:** Ranges deep inside H.264 Blu-ray rips now seek to recovery-point keyframes instead of decoding from the beginning (frame 60,000 in 5 s instead of ~4 minutes; interlaced discs in 7 s instead of ~7 minutes). Videos with repeated packet timestamps (such as certain FFmpeg-muxed MKVs) now score ~2.5x faster.
- **In-app CPU scaling and resolution tests:** Scaled comparisons decoded on the CPU now scale directly inside the app (with SSE2/NEON SIMD) instead of through an external FFmpeg process, using 11–21% less CPU time and 17–20% less RAM for a 4K reference scaled to 1080p with identical scores. Two-step resolution tests also scale in-app for CPU decoding and macOS VideoToolbox (19% less CPU time, and 11% faster on CPU on an M1 Pro).
- **Direct GPU copies for mixed GPU/CPU runs:** When one video is GPU-decoded and the other is CPU-decoded (such as a CPU-decoded VVC encode), GPU VMAF and VMAF v1 now copy the GPU-decoded frames directly on the GPU instead of round-tripping through system RAM (VMAF v1 scoring 3–4% faster on an RTX 5090 and 8% faster on an RTX 3070, with ~40 MB less RAM at 1080p). CPU SSIMULACRA2 and Butteraugli also now use hardware decoding when available.
- **Non-blocking saved-results exports and faster Video Compare seeking:** Exporting many saved results now reads and writes files in the background so the window stays responsive (196 saved results: under 0.3 s UI pause instead of 6+ s), and builds results and score summaries 2.2–3.3x faster. Jumping to a frame in Video Compare is ~4x faster with multiple test videos loaded.
- **Built-in VVC MP4 decoding:** VVC in MP4 files created with VVenC is now decoded by the app's built-in VVC decoder instead of falling back to FFmpeg.

### New features, by @jakejackson

**Automatic video alignment**

When a test video does not match its reference frame for frame, VideoMetricsLab can now analyze the pictures, align the two videos automatically, and score only the overlapping frames instead of refusing the file or scoring mismatched frames. Alignment is GPU-accelerated on NVIDIA, Intel, AMD, and Apple GPUs—up to 3.4x faster than CPU decoding (4K pair on an M1 Pro; 1.6x for 1080p on an RTX 5090).
- **Different lengths:** Test videos shorter or longer than the reference are aligned automatically and scored over their shared duration, with the alignment details shown on the row.
- **Start offsets (lead):** Videos that start earlier or later than the reference are scored at the exact frame offset—detected automatically or set manually in **Options > Lead** in frames or time (`--source-lead`, `--test-lead`).
- **Clips cut from a full film:** Add a full movie as the reference and short clips cut from anywhere inside it; the app locates each clip automatically without needing manual frame numbers or ranges.
- **Comparing different releases:** Different releases of the same film can be aligned and compared, clearly labeled as different releases, with differing intros or outros excluded.
- **Partial-range BD-rate:** BD-rate now supports videos scored over only part of their length, using the bitrate of the scored segment.
- **Alignment preview CLI:** `vml-cli align` reports how two videos align and which frames `compare` would score, without running any metrics.

**Video Compare**
- **Metric-driven worst-frame stepping:** Select a metric using the metric pills so **Previous / Next worst** steps through that metric's worst frames, marks them on the timeline, and highlights that metric's score first in bold.
- **Weak-segment stepping:** A **Worst frames | Weak segments** toggle (shortcut `W`) switches Previous / Next worst to jump between weak segments, landing on each segment's worst frame.
- **Batch and native-resolution still exports:** Save stills now supports exporting frame pairs at multiple timestamps (typed or loaded from a text file) and saving each video at its own native resolution, with filenames including the video name, frame number, and timestamp. `vml-cli stills` exports the same stills without a scoring run.
- **Customizable playback click:** Single-clicking the video no longer toggles play/pause (preventing double-click-to-zoom from pausing and resuming); play/pause can be bound to any click or mouse button in **Settings > Shortcuts**.

**Graphs**
- **Consistent per-video colors:** Each video keeps the same color across Metric Graphs, Worst Frames, the Bitrate Viewer, and all exported graphs (in Videos list order, with the reference in gray; videos beyond the first ten use dashed, then dotted lines).
- **Palette and styling controls:** Added a color-blind-safe palette, configurable line width (**Settings > Appearance > Graphs**), and per-video custom color and line style via each video's color swatch.
- **Floating readout:** Metric Graphs' readout now floats in your chosen corner, displays either all metrics or just the active one, dodges the mouse pointer automatically, and supports custom or accent text colors (**Settings > Appearance > Readout**).
- **Synchronized metric selection:** Metric pills now sit at the top of Metric Graphs, and selecting a metric on Metric Graphs, Worst Frames, or Video Compare syncs across all three tabs (enabled by default).

**Window and workflow**
- **Inline error hints with quick fixes:** When Calculate metrics, Add resolution test, or Test both cannot run, the reason and a one-click fix button now appear inline where you clicked instead of in a popup dialog. Redundant Options choices (such as an already-added resolution test) are disabled with an explanation.
- **Queued start while loading:** Clicking Calculate metrics while videos are still being probed automatically starts the run as soon as probing finishes.
- **Stay on current tab:** Finishing a run no longer forces the window to switch to Metric Graphs.
- **One-click Remove all:** Restored **Remove all** to clear test videos in one click while keeping their saved scores.

**Settings and shortcuts**
- **Settings export and import:** Export and import all settings, portable settings (excluding machine-specific paths), or weak-segment profiles alone (`vml-cli settings export`, `import`, and `profiles`). Notification keys are never exported.
- **Grouped video-reading settings:** **Settings > Storage > Reading videos** consolidates the four options that scan beyond normal scoring (frame counting, content alignment, whole-video alignment reads, and remux recognition), explaining each option's benefit and time cost.
- **Separate window geometry settings:** Split window memory into **Remember last window position** and **Remember last window size**.
- **Organized shortcuts and F1 cheat sheet:** **Settings > Shortcuts** groups bindings into cards by tab and displays fixed shortcuts. Pressing `F1` opens a quick reference for the current tab's keys and Video Compare mouse gestures, with options to view all tabs or jump to Settings.
- **Quick jump from Worst Frames:** Pressing `Enter` on a row in Worst Frames' lists opens that exact frame in Video Compare.

**Saved Results**
- **Relocate files:** After moving videos to another folder or drive, point their saved results to the new location with automatic file verification (`vml-cli saved relocate`).
- **Health Report and Report Card:** **Health Report** identifies outdated, missing-file, duplicate, or partial saved results along with estimated re-scoring time; **Report Card** summarizes scores, weak segments, and missing metrics across comparisons (`vml-cli saved audit`).

**Exports and results**
- **Bitrate statistics in exports:** JSON and CSV results and score summaries now include Bitrate Viewer statistics (duration, frame count, and average/min/max bitrate) for the reference and each test video (`--bitrate-stats off` omits them).
- **Exact FFmpeg build and fallback tracking:** Saved scores and results now record the exact FFmpeg build string (not just the version number) and note whenever the built-in decoder fell back to external FFmpeg.

**Command line (built for scripts and AI agents)**
- **Machine-readable CLI schema (`describe`) and video probe (`inspect`):** `vml-cli describe` outputs all commands, flags, conflict rules, metrics, error codes, and exit codes as JSON; `vml-cli inspect` reports the video properties that govern scoring (frame rate, interlacing, HDR, keyframes, repeated timestamps).
- **Up-front validation and stable error codes:** Invalid flag combinations are rejected against a single shared rule table before any video is read. Every command's help lists its exit codes, cut-short and decode-failure errors have dedicated codes (`cut_short`, `decode_failed`), `--progress jsonl` emits pure JSON on stderr even on usage errors, and error/note text omits volatile process IDs and memory addresses for clean run-to-run diffs.

**For contributors**
- The golden test suite now runs on synthetic FFmpeg-generated clips with no external video downloads required.
- Added a structured GitHub bug report form, a consolidated environment-variable troubleshooting table, and expanded contributor documentation for verifying changes against a base branch.

### Bug fixes (31 by @jakejackson)

**Crashes, wrong scores, and data integrity**
- Fixed a crash when closing the window if the Settings tab had never been opened.
- Fixed the app crashing when anything was dragged over the Videos list's File name column.
- Fixed `vml-cli compare --batch` crashing with `--scale-to both` or `--film-grain both`, and with `--resolution-test` combined with `--name`.
- Fixed CPU-scored resolution tests reporting SSIMULACRA2 100 and Butteraugli 0 on every frame because the reference was compared against itself; affected saved scores are automatically recalculated.
- Fixed damaged files where the decoder drops frames being scored out of sync while the result claimed they were aligned.
- Fixed a reference video reusing saved scores from a slightly modified version of the same master (e.g., one shot re-exported), and fixed an in-place overwritten file of the same byte size keeping stale scores.
- Fixed `vml-cli` overwriting an input video when passed as an output target (`compare --save-list`, `bitrate --json`, or `--json` when a `--settings`/`--batch`/`--list` file failed to read).
- Fixed `settings.json` being reset to defaults if another program briefly held the file open at startup.
- Fixed VVC film grain synthesis adding grain to the Cr color channel when the bitstream specifies no Cr grain.
- Fixed VMAF v1 failing without an explanation on videos smaller than its minimum supported dimensions; it now reports the required size.

**Video Compare**
- Fixed Video Compare drawing a green column along the right edge of certain GPU-decoded HEVC videos (such as 1800 px wide) and corrupted edge columns on downscaled references.
- Fixed Video Compare displaying the test video one frame off for files with repeated packet timestamps, and prevented those files from disabling GPU decoding for the entire run.
- Fixed Video Compare and still exports on VC-1 MKVs decoding from frame 0 on every seek (hanging black for minutes deep into a film) and landing 1–2 frames early.
- Fixed Video Compare and still exports landing on the next keyframe instead of the requested frame in MPEG-TS, M2TS, and MPEG-PS files.
- Fixed playback never ending—or Play doing nothing—on videos that end a few frames before their declared duration, and fixed the timeline stopping early at an unplayable shorter video while the active pair kept playing.
- Fixed Video Compare re-decoding every loaded video when returning to the tab after adding or removing a test video.
- Fixed keyboard focus getting stuck in Video Compare dropdowns after a mouse selection (causing keys like `S` to switch items) or leaking to app menus, and fixed arrow keys stepping frames instead of switching test videos after clicking the timeline.
- Fixed another tab flashing over the video area when leaving Video Compare or toggling native/downscaled reference playback, and fixed the frame info bar showing only "Playing" or "Paused" without its frame details.

**Saved results, BD-rate, and ranges**
- Fixed BD-rate plotting duplicate points on one curve when a file was scored twice (both scaling directions, or with and without film grain), fixed BD-rate reporting unknown bitrate for ranged runs, and hid empty metric columns.
- Fixed `saved show`, `diff`, and Saved Results displaying single-plane (Y, U, or V only) comparisons as failed or empty.
- Fixed saved scores created before November 18 not being matched after their videos were moved to another folder.
- Fixed frame-count checks discarding their counts on videos with timestamp gaps, repeatedly re-reading both videos on every run with a misleading prompt.
- Fixed subsampled ranges containing zero sampled frames failing at the end of a run instead of being rejected before starting, and fixed **Options > Range** losing the start frame when switching from Frames to Time.

**Window, settings, graphs, and exports**
- Fixed pressing `Enter` in a dialog activating the default button instead of the focused button (e.g., tabbing to **Later** and pressing `Enter` still restarted the app).
- Fixed `F5` ignoring a newly typed reference path or folder and running with the old one, and fixed remembered videos being lost if the window closed while they were still loading.
- Fixed editing any setting or changing the theme resetting the default Options chosen for new rows.
- Fixed toggling metrics with a screen reader (VoiceOver, Narrator) not updating which metrics were scored.
- Fixed the Bitrate Viewer retaining removed videos and staying blank after a restart that reopened previous videos.
- Fixed Metric Graphs' readout omitting CVVDP.
- Fixed accented and CJK filenames appearing garbled in Excel for score summary and weak-segment CSVs.
- Fixed exporting saved results with multiple references merging them into one score summary named after the first reference, fixed quoted/trailing-space/relative Export folder paths, and fixed exports failing or rejecting weak-segment reports when the profile has no conditions (as in Default).
- Fixed `Shift+F10` and the menu key not opening context menus on macOS.

## v3.1

v3.1 lines up a test video with its reference by its pictures (another length, an offset, a clip cut from anywhere
in a film, another release of it), gives Video Compare metric pills that step through the worst frames, gives each
video one color on every graph, adds Relocate files and a Health Report to Saved Results, makes the command line a
contract scripts and AI agents can rely on, runs a video's GPU metrics side by side, and fixes many bugs, among them
a crash on closing the window.

### Performance and decoding

- A video's GPU metrics run side by side while they fit the GPU: VMAF, SSIMULACRA2 and MS-SSIM together 49 % faster
  at 1080p and 14 % at 4K (RTX 5090). Settings > Metrics > "Calculate more GPU metrics at the same time" runs twice
  as many at once, for very powerful GPUs with memory to spare.
- Black-bar detection's previews are decoded once by the app: 4-5x faster (10 s of VVC: 4.1 -> 1.0 s at 1080p,
  12.0 -> 2.4 s at 4K).
- Exporting many saved results no longer freezes the window: they are read and their files written in the
  background (196 saved results: the window held under 0.3 s instead of 6 s or more), and results and score
  summaries are made 2.2-3.3x faster, once per export.
- VVC in MP4 from VVenC is decoded by the app instead of by FFmpeg.
- libvmaf-fast v1.4.1.

### New features, by @jakejackson

**Lining up videos**
- A test video of another length than its reference is lined up by its pictures, and the part both have is scored, instead of being refused. The row and a note say how it was lined up.
- A test video that starts earlier or later than the reference is scored at its offset, found by itself or set in Options > Lead, in frames or as a time (`--source-lead`, `--test-lead`).
- A clip cut from anywhere in the reference is found and scored against that part of it: add a film and a few samples of it, with no frames to count and no ranges to set.
- Two releases of a film are lined up too: another release is scored and said to be one, and an opening or ending that differs is left out.
- BD-rate takes a video scored over a part of its length, and rates it by that part's own bitrate.
- `vml-cli align` says how two videos line up and what `compare` would compare, without scoring them.
- Lining up decodes on the GPU, on NVIDIA's, Intel's, AMD's and Apple's: up to 3.4x faster for a 4K pair, 1.6x for
  a 1080p pair.

**Video Compare**
- Metric pills choose a metric: Previous / Next worst step through its worst frames, the timeline marks them, and the frame line gives its score first, in bold.
- Worst frames | Weak segments: Previous / Next worst can step through the weak segments instead, each at its worst frame (W).
- Save stills saves frame pairs at a list of times, typed or from a text file, and a pair at each video's native resolution. Each file is named after its own video, frame and time. `vml-cli stills` saves the same pairs without a scoring run.
- Play / pause can be given to a click or another mouse gesture on the video (Settings > Shortcuts).

**Graphs**
- A video has one color on Metric Graphs, Worst Frames, the Bitrate Viewer and every exported graph, in the Videos list's order. The reference is gray, and past ten videos the lines are dashed, then dotted.
- A color-blind safe palette and a line width (Settings > Appearance > Graphs), and a color and line style of your own for any video, from its square.
- Metric Graphs' readout sits in a corner of the graph: every metric or the chosen one, in the corner you pick, and it can move out of the pointer's way (Settings > Appearance > Readout).
- Every readout's text can be in the accent or a color of your own (Settings > Appearance > Readout).
- The Metric pills are at the top of Metric Graphs, and the metric chosen on Metric Graphs, Worst Frames or Video Compare is shown on all three (a setting, on by default).

**The window and runs**
- What stops Calculate metrics or an added test is said where you clicked, with the fix as a button, instead of in a dialog; a choice that would add nothing is grayed and says why.
- Calculate metrics clicked while videos are still being read starts by itself once they are.
- A finished run no longer switches to Metric Graphs.

**Settings and shortcuts**
- Export and import settings: scrubbed of what belongs to this PC, or complete, and weak segment profiles alone (`vml-cli settings export`, `import` and `profiles`). Notification keys are never exported.
- Settings > Storage > Reading videos has the settings that read video files beyond scoring in one group, each saying what it is for and what it costs.
- The window's position and its size are remembered apart.
- Settings > Shortcuts has a card for each place the keys work, with the keys that can't be changed listed too.
- F1 lists the keys of the tab you are on, and Video Compare's mouse gestures, with Show all tabs and a button to Settings > Shortcuts.
- Enter on a row of Worst Frames' lists opens it in Video Compare.

**Saved Results**
- Relocate files: after videos move to another folder or drive, their saved results are pointed at the new place, each file checked first to be the same one (`vml-cli saved relocate`).
- Reports: a Health Report says which saved results are out of date, have lost their files, are duplicates or cover part of a video, and how long scoring them again would take; a Report Card gives each comparison's scores, weak segments and missing metrics (`vml-cli saved audit`).

**Exports and results**
- The Bitrate Viewer's statistics (duration, frames, average, minimum and maximum) for the reference and each test video are in the results and score summaries, JSON and CSV (`--bitrate-stats off` skips them).
- Results and saved scores name FFmpeg's build, not only its version.
- Results say when the app's own decoder gave up on a video and FFmpeg decoded it instead.

**Command line**
- Built for scripts and AI agents: a program can learn the whole command line from `describe`, check a video with `inspect` before scoring it, and act on stable error codes, exit codes and JSON output, with nothing to parse from text.
- `describe` gives the commands, their arguments and rules, the metrics, the codes and the exit codes as JSON.
- `inspect` gives the facts of a video that decide how the app reads it: frame rate, interlacing, HDR, keyframes and repeated timestamps.
- A wrong command is refused before any video is read, and every conflict between arguments is checked by one table of rules that `describe` gives.
- Every command's help ends with its exit codes, and a video cut short or one the app's decoder could not decode has an error code of its own (`cut_short`, `decode_failed`), each with a kind.
- With `--progress jsonl`, every line on the error stream is JSON, a wrong command included.
- Errors and notes read the same from run to run (no memory addresses or process numbers), so two runs' results can be compared.

**Performance**
- In a run, a range far into an H.264 Blu-ray is reached by seeking instead of decoding from the start: frame 60,000 in 5 seconds, about 4 minutes before (7 seconds for an interlaced disc, nearly 7 minutes before).
- Videos whose packets repeat timestamps, as some MKV files made by FFmpeg do, are scored about 2.5 times as fast.
- In Video Compare, jumping to a frame is about 4 times as fast with several test videos loaded.

**For contributors**
- The golden suite runs on synthetic clips anyone can make with FFmpeg, with no videos to download.
- The bug report is an issue form, with fields a person or a program can fill in and read back.
- The troubleshooting guide lists the environment switches for narrowing a problem down, in one table.
- The contributing guide says how to check a change against its base branch and read a run's results.

### Bug fixes (31 by @jakejackson)

- Fixed resolution tests scoring SSIMULACRA2 100 and Butteraugli 0 on every frame when those metrics ran on the CPU. Scores saved that way are calculated again.
- Fixed a damaged file, whose decoder drops frames, being scored with its frames out of step and reported as in sync.
- Fixed a reference taking the saved scores of another reference that differs from it only in places, and a file changed in place at the same size keeping its old scores.
- Fixed VideoMetricsLab crashing as its window closed, unless the Settings tab had been opened.
- Fixed `compare --batch` crashing with `--scale-to both` or `--film-grain both`, and with `--resolution-test` together with `--name`.
- Fixed a settings file that another program held open as the app started being replaced by the defaults.
- Fixed `vml-cli` writing an output file over one of its inputs: `compare --save-list`, `bitrate --json`, and `--json` with an unreadable `--settings` file, or with a `--batch` list or `--list` file that could not be read, could replace a video. No command does now.
- Fixed Video Compare drawing a green column down the right edge of some HEVC videos decoded on the GPU (1800 pixels wide, for one), and wrong edge columns on a reference scaled down to the test video's size.
- Fixed Video Compare showing the test video a frame off on videos whose packets repeat timestamps, and such videos turning GPU decoding off for the run.
- Fixed jumps in a VC-1 MKV in Video Compare, and its stills, decoding the video from its start (black for minutes deep into a film), and showing it a frame or two before the frame asked for.
- Fixed Video Compare and stills showing the next keyframe instead of the frame asked for in MPEG-TS, M2TS and MPEG-PS videos.
- Fixed Enter in a dialog pressing the default button and not the one the focus ring is on, so Tab to Later, then Enter, restarted the app.
- Fixed F5 starting the run without a reference path or a folder still being typed.
- Fixed Video Compare's playback never ending, or Play doing nothing, on a video that ends a few frames before its stated length.
- Fixed Video Compare's keys going elsewhere: to a drop-down after a choice made in it with the mouse (holding S picked another video), and to the app's menus.
- Fixed another tab flashing in the video's place on leaving Video Compare and on switching Reference playback, and the video showing over the tab you came from.
- Fixed Video Compare's timeline ending at a shorter video that can't be played, while the pair shown played on past it.
- Fixed Video Compare's frame line saying only "Playing" or "Paused", without the details shown before Play.
- Fixed a file scored twice (both scaling directions, with and without film grain) giving two points on one BD-rate side, and BD-rate saying "its bitrate is not known" for a video scored over a range.
- Fixed `saved show`, `diff` and Saved Results showing a comparison of Y, U or V scores alone as failed or empty.
- Fixed the frame count check throwing its counts away for a pair with gaps in its timestamps: the note asked for the setting that was already on, and both videos were read whole again at every later run.
- Fixed a range holding none of the frames subsampling scores failing after the run instead of being refused before it.
- Fixed Options > Range dropping the range's first frame when switched from Frames to Time.
- Fixed the remembered videos being forgotten when the window was closed while they were still being looked for.
- Fixed any Settings edit, and a theme change, resetting the Options chosen for new rows.
- Fixed the Bitrate Viewer keeping videos removed from the Videos list, and staying empty after a restart that reopened the videos.
- Fixed Metric Graphs' readout leaving out CVVDP.
- Fixed the score summary and weak segments CSV files showing accented and CJK names as garbage in Excel.
- Fixed an archive of saved results with different references holding one score summary, named after the first reference.
- Fixed an Export folder typed, or saved in the settings file, in quotes, with a space at its end or as a relative path: saves failed, or went to the folder the app was started in.
- Fixed exports calling it a failure, or refusing the weak segments report, when the weak segment profile has no conditions, as the Default profile has.
- Fixed VVC film grain adding Cr grain at levels outside Cr's intervals (VVdeC #490).
- Fixed saved scores from before November 18 not being found once their videos moved to another folder.
- Fixed a drag over the Videos list's File name column closing the app.
- Fixed VMAF v1 failing without a reason on a picture too small for it: it says the size it needs.
- Fixed BD-rate showing metric columns that no video has a BD-rate for.
- Fixed Video Compare decoding every video again on return after a test video was added or removed.
- Fixed a click on the playing video in Video Compare not pausing it at once, and the arrow keys not switching the
  video after a click on the timeline.
- Fixed a metric ticked or unticked with a screen reader (VoiceOver, Narrator) not changing the metrics a run
  scores.
- Fixed Remove all needing a second click.
- Fixed Shift+F10 not opening the focused control's context menu on macOS, and a frame write refused with "No buffer
  space available" failing a run on macOS.

## v3.0

v3.0 is a major update that adds 10 new metrics (HDR VMAF, MS-SSIM, CAMBI, CIEDE2000, and various YUV metrics), a
brand new UI with lots of functionality improvements, significantly faster SIMD implementations for all CPU metrics,
a Worst Frames tab, a Saved Results tab for every score you have saved, one-click saves and exports, notifications
when a run ends, keyboard shortcuts and full keyboard use (with Windows' contrast themes and Text size followed, and
every control named for screen readers), a command line built for scripts and pipelines (exit codes, quality gates,
`target` and `diff`, JSON progress, and a JSON Schema for every file), and fixes many bugs.

### New metrics and performance

**Metrics**

Ten new metrics. "CPU and GPU": it runs on the GPU where it can, or on the CPU if you choose. Every metric on the CPU,
new and old, is SIMD optimized: AVX2 on x86 CPUs, NEON on ARM CPUs. The GPU versions are custom-written and
optimized in Vulkan, so they run on NVIDIA, AMD, Intel and Apple GPUs alike.
- HDR VMAF, Netflix's models for HDR10 video: CPU and GPU (its features on the GPU).
- MS-SSIM: CPU and GPU.
- MS-SSIM YUV (planes weighted 6:1:1): CPU and GPU.
- CAMBI, Netflix's banding measure: CPU and GPU.
- CIEDE2000, the color difference ΔE: CPU and GPU.
- VMAF YUV (6:1:1): CPU and GPU.
- PSNR YUV (6:1:1): CPU.
- PSNR YUV avg. dB (6:1:1): CPU.
- SSIM YUV (6:1:1): CPU.
- PSNR-HVS-M (8:1:1): CPU.

The YUV metrics can show their separate Y, U and V scores in columns of their own.

Also new:
- VVC film grain is made from each picture's own grain data (VVdeC #486).

**Performance**
- On the CPU, SSIM is 5.2-6.6x faster, XPSNR 5.7-7.5x and PSNR 1.2-8.3x (the most on 8-bit video), same scores, and
  PSNR and SSIM use 18 % less CPU on letterboxed films.
- AV2 is decoded with splot instead of dav2d: 10-bit AV2 decodes 3-4x faster.
- VMAF, VMAF NEG and VMAF v1 on the CPU are 2.9x faster, same scores: they are calculated by the app's bundled
  libvmaf-fast instead of FFmpeg's filter.
- SSIMULACRA2 and Butteraugli on the CPU are calculated by the app's own engines instead of libjxl's tools: 1.8-2.7x
  faster, with far less memory at 4K (Butteraugli up to 3.2 GB less).
- VVC decoded on the GPU is handed to VMAF and VMAF v1 on the GPU, without a trip through system memory: 15-48 % less
  CPU.
- Removed the "Calculate CPU metrics for 2 videos in parallel" option (`--parallel` on the command line): the CPU
  metrics are now so much faster from SIMD and multithreading that scoring two videos at once no longer makes a run
  faster.

### A new UI and new features, by @jakejackson

**The window**
- VML Modern, a redesigned window in nine looks, four light (Light, Dim, Paper, Desert) and five dark (Dark, Mocha,
  Joker, Nitrate, Phosphor), with an accent color of your own (Settings > Appearance). It can follow Windows between
  light and dark, in the look you picked for each, and follows Windows' contrast themes and Text size. VML Classic is
  retired.
- The title bar matches the window and shows the run's progress from any tab (Ready, how far the run is, then Done,
  Finished · 1 failed or Canceled), with the theme and the update check.
- Fewer windows to click away: what a click did, an export's result and a run's end show in a line at the top right,
  visible from any tab.
- Keyboard shortcuts for the main actions, such as F5 for Calculate metrics, listed with F1 and changeable in Settings
  > Shortcuts, as is what the mouse does on Video Compare's video. The whole window works from the keyboard: a ring
  shows where you are, the graphs can be stepped through, zoomed and panned with the keys, and screen readers can name
  every control.
- Settings is in sections instead of one long page; save buttons say what they save, with a Save as... choice beside
  them.
- The window asks before it closes during a run.

**Worst Frames and weak segments**
- Worst Frames becomes its own tab (it was inside Metric Graphs), showing where each encode is weakest: its worst
  frames and weak stretches on a graph and in lists you can sort, with your own number of dips, and a double-click to see any of them in Video Compare.
- Weak segment profiles keep your own rules for what counts as weak, with presets for animation, CGI, grain-free
  digital, grainy film, HDR and low-bitrate previews; each segment says which rule made it weak.

**Saved Results**
- A Saved Results tab lists every comparison whose scores are saved, with its scores and details, to open in Metric
  Graphs, export or delete without adding the videos again.
- Saved scores are kept track of in an SQLite index beside their folders: the Saved Results tab, Settings and
  `vml-cli saved` list them from it instead of reading every folder, about 9x faster with 20,000 saved comparisons
  (100,000 saved results list in about 12 seconds, 34.6 minutes before), and the lookups for renamed, moved and
  remuxed videos read it too. Settings > Saved Results > Rebuild index
  (`vml-cli saved rebuild`) makes it again from the folders, and damage to it is repaired.
- Saved scores are found again after a video is renamed, moved or copied, so it isn't scored twice, and (a setting)
  after a test video is remuxed into another container.
- A video's bitrate is read once and remembered: added again, it shows over 200x sooner (a film on a network share).
- Saved results can be deleted all at once, by age, or between two dates, and the question says how many could not be
  scored again because their reference is gone.

**Saving and exporting**
- Every graph, table and list has a save button that saves what it shows in one click.
- One Export button saves everything for the selected videos, or all of them: results, per-frame scores, graphs,
  worst frames and weak segments, as JSON, CSV or both, in a .zip file or a folder; Settings can make the same export
  for each video as its run ends (Settings > Storage > After each run).
- Per-frame scores, Metric Graphs' statistics, the worst frames and the Bitrate Viewer's data can be saved as JSON.
- Comparison files: save the list of videos being compared, and open it again later or run it with the command line
  (`--save-list`, `--list`).

**Runs and notifications**
- A notification when a run ends, by Pushover, Discord, Gotify, ntfy, Pushbullet, Slack, Telegram or a webhook, with a
  message you build yourself (Settings > Notifications; `--notify` on the command line). The keys are stored
  encrypted.
- A warning marks a test video whose frames don't line up with its reference's (a frame dropped or added), a common
  cause of scores that collapse partway through, and says what the check costs.
- The warning for a test video of another length names the video and says how much shorter or longer it is, and Media
  info shows each test video's length.

**Videos, graphs and Video Compare**
- Add/remove metrics lists the metrics in two sections, General purpose and Specialized, saying what each measures;
  drag the metric columns into the order you want, and every table, graph and export follows it.
- A ✕ at the start of each row removes that video, and Start over clears the reference and every test video.
- Long test-video names are shortened to the part that tells them apart ("…CRF 20", "…CRF 22").
- The Videos tab has no dividers to drag: the list of videos takes the room to spare.
- Metric Graphs shows only the metrics that were calculated, and its table's heading says when its statistics are of a
  highlighted range of frames rather than the whole video.
- Metric Graphs and the Bitrate Viewer go to a time and highlight a range of times, and Options > Range takes times,
  all to the millisecond (hh:mm:ss.sss).
- Right-click Metric Graphs' graph to show that frame in Video Compare.
- Video Compare's loop is set to the millisecond or in frames, says which frames it loops, and is remembered.
- Video Compare says why there is no sound, and Advanced info is a panel that can be selected and copied for a bug
  report.
- Video Compare's Zoom is a list from 25% to 800%, and the video sits on pure black.
- BD-rate reads encodes from JSON files as well as CSV.

**Command line**
- Exit codes and error codes a script can act on, and quality gates (`--require "vmaf>=95"`, `--fail-on-segments`)
  that fail a run whose scores fall short.
- `target` finds the bitrate or CRF that reaches a score, and `diff` says how a run differs from an earlier one.
- Scores both ways in one run (`--scale-to both`, `--film-grain both`) and tests a resolution with the scaler of your
  choice (`--resolution-test WIDTH[:SCALER]`).
- `saved list`, `show`, `delete` and `rebuild` work on saved results, and `report` on run files, without the videos.
- `--stills` saves PNGs of the worst frames and weak segments; `--segments` takes weak segment profiles and presets.
- Progress as JSON lines (`--progress jsonl`), time limits (`--timeout`, `--video-timeout`) and a clean cancel when
  the input ends.
- `--settings` / `--no-settings` use or ignore the app's settings; `--cache-dir`, `--no-save` and `--no-cache` say
  where scores are saved, or that they aren't.
- Every JSON file the command line and the window write has a JSON Schema.

**For contributors**
- Developer keys for testing the window, off unless it starts with `VML_DEV=1`: they write the window's state as JSON,
  save a picture of it, draw its Tab order, and step through the looks, the languages and a run's states.

### Code improvements

- The window and the command line now share one engine: they read videos, choose the metrics, plan and run each
  comparison, save scores and write results, exports and notifications through the same code, so the same videos give
  the same scores and files in both. `target`, `diff`, stills and quality gates are part of it too.
- Every result and export file is written by one writer that never leaves half a file after a full disk or a crash,
  and makes missing folders.
- The window's code is split into smaller parts (the run, the exports, the saved-score lookups, the Videos list), and
  its background work runs on one shared pool.

### Bug fixes (10 by @jakejackson)

- Fixed very small videos getting scores that looked real but were not (a perfect SSIMULACRA2 and Butteraugli under 8x8
  pixels) or failing badly: a metric now refuses a picture too small for it, with a message naming it.
- Fixed the Approx. bitrate column showing about the whole file's rate rather than the video's for some mkvmerge remuxes
  with cover art or compressed subtitles; BD-rate took that rate too.
- Fixed the app crashing with Video Compare's Loop ticked at a video's last frame, when FFmpeg plays the pair.
- Fixed scores not being saved ("Access is denied") when the window or another vml-cli was reading the same saved
  comparison at that moment.
- Fixed films from 1080i Blu-rays and NTSC DVDs, stored at 23.976 fps with soft 3:2 pulldown, being refused as a
  variable frame rate, or as "Frame rates do not match" against their source (#305).
- Fixed a variable-frame-rate Matroska video (a web rip, or an encode that dropped frames) being refused as cut short,
  though it plays to its end.
- Fixed a Matroska cut or remux whose first frame is not at 0 being refused as longer than its own re-encode ("Durations
  do not match").
- Fixed MKV files from older mkvmerge versions (statistics tags with a language) being taken as long as their audio, so
  a Blu-ray remux was counted as longer than its encode, and their bitrate being estimated (#66).
- Fixed black-bar detection failing on every RGB video (such as libx264rgb encodes), which stopped the run unless
  cropping was turned off.
- Fixed every weak segments export suggesting the same file name, so a second one replaced the first.
- Fixed the GPU chosen in Settings or with `--gpu` not being kept to: VMAF and VMAF v1 moved to another GPU when the
  chosen one could not run them, and AMD's and NVIDIA's decoders used the first GPU of their maker.
- Fixed the second of two GPUs of the same name not being choosable, a part of a name (`--gpu radeon`) picking different
  GPUs for decoding and for scoring, and a chosen GPU that is no longer there being passed over silently.
- Fixed Video Compare showing an untagged encode of an HDR source as washed-out SDR, in playback, PNG export and the
  command line's stills, while the metrics score it as HDR.
- Fixed Video Compare's sound going silent for good after a seek far into a long film whose audio mkvmerge indexed by
  the video only (#204).
- Fixed Play doing nothing in Video Compare after a seek near a video's end, or after a pause made while playback was
  behind (#220).
- Fixed the window pausing during a run on videos on a network share as each metric's scores arrived (#317), and
  freezing for up to half a second when switching to or from Video Compare (#311).
- Fixed a test video that was missing when the app started being dropped from the reopened videos without a word: the
  window now names it (#323).
- Fixed Video Compare's HDR to SDR view not working on a video without color tags when FFmpeg plays it (since v2.1).

### Minor bug fixes (16 by @jakejackson)

- Fixed Calculate metrics, clicked while saved scores were looked up, starting by itself on a list changed meanwhile.
- Fixed the mouse wheel changing a Settings box's value instead of scrolling the tab when the pointer passed over it.
- Fixed `vml-cli compare -q` saying nothing when the scores could not be saved.
- Fixed every start being slower on a PC whose GPU driver crashes in Vship's GPU check: the crashing check ran again
  each time before the saved answer was found.
- Fixed the Options panel staying disabled after a test video was added, until its row was clicked, and going blank on a
  click below the rows.
- Fixed Options > Range being reset when switched between Time and Frames.
- Fixed Tab never leaving a table once it had rows, so the controls after it could not be reached with the keyboard.
- Fixed Video Compare still saying a video's file is missing after the file is put back, until another tab was opened
  (#326).
- Fixed Video Compare trying again, at every seek, a way of decoding that had already failed for the file, when FFmpeg
  plays the pair.
- Fixed Video Compare's Loop being unticked at every start, though its seconds were kept.
- Fixed the Scaling column, before a run, saying a video would be scaled when the run only cuts its black bars, showing
  nothing for an anamorphic video the run does scale, and showing "Pending" for a letterboxed reference and an encode
  whose sizes differ in one dimension only.
- Fixed a canceled run's summary counting the videos it canceled, and those it never started, as still queued (#324).
- Fixed the BD-rate graph's rate axis having no numbers when the encodes' bitrates were close together or lay between
  two of its steps (#319), and the BD-rate tab warning twice for every metric neither side has scores of.
- Fixed Video Compare's status line showing a decoder's error text while the video played (on a PC without a usable GPU,
  its whole technical status) and saying "Paused" at the video's end (#316).
- Fixed Video Compare starting playback twice as it opened.
- Fixed Video Compare playing, sound included, after you left the tab, when Loop was ticked and the video stood at its
  last frame without having been played.
- Fixed Video Compare's Timestamp box staying red with its error after a wrong time, once the frame had moved on.
- Fixed Metric Graphs' table and graph moving up and down when switching between metrics, and its readout under the
  pointer being cut off after a line was ticked off or on, or a long one widening the tab past the window.
- Fixed a quick second click on a column heading not reversing the sort of the Videos table.
- Fixed a click on a tab putting the cursor in the first box on its page, and the keyboard focus jumping to another part
  of the window when a button grayed itself, such as BD-rate's Clear.
- Fixed graphs drawing a score at the axis's end (VMAF 100) a pixel off, with an empty band past the best score for
  metrics without a fixed top.
- Fixed long tooltips running across the screen in one line.

## v2.6

v2.6 significantly speeds up short video scoring through CLI by removing long startup costs, automatically downloads
FFmpeg on Windows that doesn't have ffmpeg, finds a video's worst moments and weak stretches, and various bug fixes.

### Performance

- The command line no longer waits seconds to minutes to start and finish a run when it runs at low priority, as
  scripts run it (48-frame runs: 85.8-180.5 s -> 3.6-6.3 s each).
- Runs start about 5 s sooner: the GPU checks run once, and their passes are remembered until the app, the GPU or
  its driver changes (a 1080p VMAF, CVVDP and VMAF v1 compare: 13.4 -> 8.2 s).
- The command line starts scoring sooner: it reads all the videos at once and asks FFmpeg less (a 1080p reference
  and 3 VVC encodes: 10.2 -> 7.5 s).
- Saved scores show as soon as the videos are added, with no black-bar check first, whatever version saved them.
- Added videos show their details at once: the video bitrate estimate is worked out in the background, and the
  row shows the rough rate (≈) until it lands.

### New

- On Windows, the app offers to download FFmpeg when it is missing: the latest stable build from the FFmpeg-Builds
  project, checked against its published SHA-256 before use.
- Worst frames: Metric Graphs lists the worst frame of each of a video's 10, 25 or 50 worst dips, with every metric's
  score there; a double-click opens that frame in Video Compare (#24).
- Weak segments: the stretches where scores fall below a threshold you set (such as VMAF < 85), exported as JSON or CSV
  (#24).
- Video Compare steps through the worst frames (Previous worst / Next worst), loops playback around a frame, and saves
  the frame of both videos as PNGs (#24).
- The command line lists the worst dips (`--worst N`) and weak segments (`--segments "vmaf<90"`), and writes them to
  JSON and CSV files (`--segments-dir`) (#24).
- On a PC with more than one GPU, you choose the one that calculates the GPU metrics (Settings > GPU metrics > GPU, or
  the command line's `--gpu`) (#36, by @jakejackson).
- The command line saves each video's result as a file Metric Graphs can open (`--run-dir`), writes its log to a file
  (`--log-file`), and names each video's files after a template such as `--name "{test}-{date}"` (#34, by
  @jakejackson).
- The command line compares the encodes of many references in one run (`compare --batch list.csv`), and writes each
  encode's bitrate and scores in the file the BD-rate calculator reads (`--scores-csv`).
- Exported graphs can be light, dark or in the window's colours, with a background and text colour of your choice
  (Settings > Storage > Exported graphs) (#31; #32, by @jakejackson).
- The Bitrate tab's Export PNG adds a title and a table saying which coloured line is which video, with its figures, as
  Metric Graphs' export does (#29; #30, by @jakejackson).
- Settings stays open while metrics are calculated: only the ffmpeg folder, the saved results' folder and Clear
  saved results are locked until the run ends, and a note says why (#37; #38, by @jakejackson).
- The results JSON says why each video was decoded on the CPU rather than the GPU.
- The window reopens where it was closed, maximized if it was (#25).

### Bug fixes

- Fixed H.264 Blu-ray remuxes whose keyframes do not all carry their own picture settings being decoded wrongly on
  Intel's and AMD's GPU decoders, with no error (lowest frame PSNR 12.7 instead of 50.9 on the reported film) (#23).
- Fixed a test video cut from a letterboxed source when it was encoded being scored against a picture shifted by a
  row or column, or refused as "different shapes", when the source keeps a thin dark edge inside its bars or the
  encode was cut into the picture (#18, #20).
- Fixed a row's Manual black bars carrying over to every test video added afterwards, even for another reference (#22).
- Fixed the Video bitrate column showing the whole file's bitrate, audio, subtitles and fonts included, for files
  that do not record the video's own: it now shows an estimate of the video's, marked ≈.
- Fixed SSIMULACRA2, Butteraugli and CVVDP being calculated on the CPU on PCs where one GPU's driver crashes their
  GPU check (AMD integrated GPUs), even when another GPU works (#35; #36, by @jakejackson).
- Fixed decoding on AMD GPUs running on another maker's GPU on PCs that have both (#35; #36, by @jakejackson).

### Minor bug fixes

- Fixed a video whose colour range changes partway through (limited, then full) scoring differently when decoded on
  the CPU than on the GPU: the later frames' levels were converted.
- Fixed choosing another scaling algorithm or resolution-mismatch direction recalculating saved scores of videos of
  the same size, which nothing scales.
- Fixed saved scores of H.264 test videos from the older Python app not loading, so they were calculated again.
- Fixed the GPU VVC decoder compiling all its shaders again (about 45 s on an RTX 5090) after a first run that was
  cancelled or closed while it compiled them.
- Fixed the GPU VVC decoder taking up to 11 s to close on Intel GPUs whose driver had not cached its shaders yet.
- Fixed Export graph and the bitrate plot's export suggesting the same file name for every video: they are now named
  after the test video shown, or the reference when several are (#26).
- Fixed Calculate metrics asking about the film grain of a video whose saved scores were already in and which was
  not calculated again.
- Fixed the progress line showing a speed of 0.0 fps and over an hour left while a run was still starting (such as
  the GPU VVC decoder's first run).
- Fixed the command line reporting a test-video pattern that matches no file as an ffprobe error ("Invalid argument");
  it now says no file matches it.
- Fixed a held arrow of the frame-range boxes moving one frame and stopping (#28).
- Fixed Metric Graphs' time axis showing a single label ("0:00:00") under the graph of a run shorter than a few
  seconds, or of a graph zoomed in that far: its labels now show tenths or hundredths of a second.
- Fixed status lines and logs naming the GPU decoder by FFmpeg's name ("d3d11va", "cuda", "qsv") and calling the
  test video "distorted": they now say "AMD GPU", "NVIDIA GPU", "Intel GPU" or "CPU".
- Fixed Settings' "New videos use" box cutting off its choice ("GPU (fastest" for "GPU (fastest and most accurate)").
- Fixed the command line's `bitrate` writing each video's "packets read" line twice when its output goes to a file or
  pipe.

## v2.5.1

v2.5.1 fixes the problem where cached results take 10-20+ seconds to load because of black bar detection being
redone, along with some bug fixes.

### Performance

- Saved scores appear as soon as the videos are added, instead of after 5-10 s per 4K video spent finding their black
  bars again.

### Bug fixes

- Fixed an encode cropped a few lines when it was made (such as HandBrake's 1920x1078 from a 1920x1080 source) being
  cut again and the source scaled to it, which lowered every score (PSNR 25.3 instead of 34.8 on a test clip) (#18).
- Fixed an encode cut to the black bars that kept a thin dark edge the detection cut from the source (1920x800 against
  a 1918x800 picture) being scaled to the source's picture, which lowered every score (PSNR 24.1 instead of 34.4 on a
  test clip) (#20).
- Fixed an encode cropped and scaled when it was made (such as 1920x1078 scaled to 1280x718) being stretched by a few
  rows against the source (PSNR 23.7 instead of 33.6 on a test clip).
- Fixed test videos whose size is not an exact fraction of the source's (such as 854x480 or 1366x768 against
  1920x1080) with black bars being compared a few rows off, or refused as "different shapes after cropping".
- Fixed Export results, Save selected results, Export graph, Export CSV, BD-rate's Export CSV and the bitrate plot's
  export opening in the program's own folder: they now open in Settings' Export folder, or Documents (#19).

### Minor bug fixes

- Fixed Black bars > Manual keeping the odd line of an odd-sized video given no crop (0:0:0:0), such as 1920x1079,
  so it was scaled by a row against the other video (PSNR 30.7 instead of 38.6 on a test clip).
- Fixed saved resolution tests of a letterboxed video being calculated again after v2.5's black-bar change, though
  their black bars had not changed.
- Fixed Video Compare showing a test video's extra line with Black bars > Source only, where the scores leave it out.
- "Calculate CPU metrics for 2 videos in parallel" now says that it does not apply to PSNR, SSIM and XPSNR when VMAF
  runs on the GPU, as they are then calculated in VMAF's GPU pass (#21).
- Fixed the log saying an NVIDIA decoder is why a monochrome H.264 video is decoded on the CPU on AMD and Intel GPUs.
- The self-test checks the GPU VVC decoder, and says why a GPU decoder is unavailable.

## v2.5

v2.5 adds statistics for any range of frames in Metric Graphs, black-bar crops entered by hand, ColorVideo VDP on more
than one display in the window, ranges in frames, and fuller results files, and makes seeking in raw .266 and .265
streams near instant, along with various bug fixes.

### New features

- Statistics for any range of frames in Metric Graphs: Shift+drag across a graph, or type the first and last frame,
  and the table shows the mean, median, lows and thresholds of just those frames; the range is shaded on every graph
  and included in Export graph as PNG (#17).
- Black-bar crops entered by hand, for an encode cropped with HandBrake's or FFmpeg's own values: Black bars > Manual,
  or `--source-crop` and `--test-crop` (#13).
- ColorVideo VDP on further displays in the window: "Also score CVVDP on..." adds a row that scores ColorVideo VDP
  alone on another display, without calculating the other metrics again (#15).
- A range can be given in frames as well as in seconds (Range > Frames, `--frames`). ColorVideo VDP scores whole
  seconds, so its range is rounded to the nearest second.
- Results files (`--json`, Export results) now record how the run was made: every setting, the computer and its GPUs'
  drivers, the decoders used, how the black bars were decided, and how long each step took (#14).
- A test video with film grain can be added a second time to be scored without its grain (or with it), so the two
  can be compared side by side.
- Go to frame moves a zoomed graph to the frame (#16).
- Bitrate Viewer: Go to frame and statistics for a range of frames, as in Metric Graphs.
- Video Compare: Play on the last frame starts again from the first.

### Performance

- Seeking in a raw .266 or .265 stream in Video Compare: a jump to 1 hour in a 4K film takes **4.6 s** instead of
  **4-5 minutes**, and seeks within what was already read take 0.1-1.1 s.

### Bug fixes

- Fixed black bars with an odd number of lines being rounded down where HandBrake rounds them up, so an encode cropped
  with HandBrake's values was 2-4 lines shorter than the source's crop and scored lower (#12).
- Fixed a test video at another resolution being cropped 1 line off the source with Auto black bars, which lowered
  every score.
- Fixed test videos that were still being read when Video Compare was opened not appearing in it.
- Fixed Video Compare saying "detecting black bars..." forever when the tab was hidden and shown again during the
  detection.

### Minor bug fixes

- Fixed wrong scores for an AV1 video whose resolution changes after its first 8 frames, on NVIDIA and AMD GPUs.
- Fixed wrong scores for a monochrome (grayscale) H.264 video decoded on the GPU.
- Fixed a possible crash on macOS when Video Compare's window was covered, minimised or restored as playback stopped.
- Fixed a VVC video whose resolution changes partway through failing with "the decoder failed: Generic error in an
  external library".
- Fixed a file whose timestamps are in decoding order (such as a raw stream copied into MP4 without timestamps) failing
  in every decoder: it is now refused with the reason.
- Fixed the first run of the GPU VVC decoder after a driver update taking minutes on a busy CPU, a rare crash in
  NVIDIA's driver during that run, and a slow close on Intel's GPUs.
- Fixed Video Compare playing nothing for a raw stream shorter than the source; videos of a different length are now
  warned about as soon as they are added.
- Fixed ColorVideo VDP, SSIMULACRA2 and Butteraugli scores made with stock Vship of a full-range gray video being
  calculated again on every run instead of loaded.
- Fixed Cancel not responding while a run waited for another run's GPU check.
- Fixed a missing FFmpeg being reported as "could not be run ([WinError 2] ...)" instead of "not found".
- Fixed the frame line in Metric Graphs moving off its frame when the window was resized.
- Fixed a graph drag that went on after the mouse button was released, when the window missed the release.

## v2.4

v2.4 adds an experimental GPU VVC decoder, BD-rate calculation, instant metric scores for any time range for a video
that's already been scored, a difference graph for 2 videos' scores and bitrate and improves resolution test speed up to
**27x**, along with various bug fixes.

### New features

- BD-rate calculation, showing how much bitrate one encoder saves over another at the same quality: a new tab, and the
  command line's `bdrate`.
- Metric scores for any time range of a video, instantly if the video has already been scored (Options, `--range`).
- Better black bar detection, which finds bars the way HandBrake does (#9).
- "Source only" black bars, for an encode that was cropped when it was made: bars are cut from the source only
  (Options, `--black-bars source`).
- Resolution tests, which score the source scaled down and back up, can now use a custom size, their own scaling
  algorithm, and SSIMULACRA2, Butteraugli and ColorVideo VDP.
- Experimental VVC decoding on the GPU, off by default (Settings, `--vvc-decoder`).
- Stock Vship can again run on HIP (AMD) or CUDA (NVIDIA), for a GPU whose Vulkan driver has problems (#10).
- A difference graph for 2 videos' scores and bitrate, in Metric Graphs and Bitrate Viewer (`--difference`).
- Bitrate Viewer can mark each frame as I, P or B, shows the type when you hover over a frame (#11), and gives the frame
  number under the pointer.
- Raw video files, such as .266: the frame rate is read from the stream, or the app asks for it if the stream stores
  none.
- Saved scores and exported results say which build of the app made them.
- Command line: `bitrate` reads a video's bitrate without a comparison, and `--fps` gives a raw video's frame rate.
  Removed `--frames`; use `--range`. `--duration` now takes whole seconds.

### Metric performance

- Resolution tests up to **27x** faster.
- PSNR, SSIM and XPSNR **1.2x-1.5x** faster when calculated with VMAF on the GPU, as the videos are no longer decoded a
  second time for them.
- VMAF on Macs **2x** faster.
- Decoding 4K VVC with AFGS1 film grain **1.1x** faster.

### System performance

- The line that follows the pointer on Metric Graphs now moves at the screen's full refresh rate.

### Bug fixes

- Fixed wrong XPSNR for some videos above 8 bits, such as cropped 10-bit films (16.8 dB for identical pictures).
- Fixed changing a video's scaling algorithm, such as to Lanczos, keeping the scores saved with bicubic.
- Fixed a duration limit scoring one frame more than asked, with a wrong VMAF on that frame, which moved the average
  slightly (`--duration`).
- Fixed one video a GPU decoder cannot take, such as an interlaced one, moving every later video in the list to the CPU.
- Fixed Video Compare's playback through FFmpeg often not stopping at the end of the video.
- Fixed Video Compare showing one frame under another frame's label after going to still frames and back, and every
  still of a raw video file being its first frame.
- Fixed Metric Graphs' lines changing shape slightly while dragged, dragging moving the data out of view, and a zoom
  showing nothing after its line was removed.
- Fixed Bitrate Viewer keeping the old graph for a video encoded again under the same name, resetting the zoom when a
  video was ticked on or off, and showing a raw video file's bitrate from a guessed frame rate.

### Minor bug fixes

- Fixed wrong scores in the window for an HLG source against an encode with no color tags: the encode was read as PQ.
- Fixed wrong scores for AV1 videos whose pictures are smaller than their header says, such as SVT-AV1 resize encodes.
- Fixed videos with a rotation tag scoring differently depending on how they were decoded. A source and encode stored
  at different rotations now give an error instead of a meaningless score.
- Fixed wrong scores for videos whose color tags change partway through.
- Fixed videos above 8 bits in the p210, y210, p410 and rgb48 formats being compared at 8 bits.
- Fixed full-range (yuvj) videos whose range reads "unknown" being scored as limited range by SSIMULACRA2, Butteraugli
  and ColorVideo VDP.
- Fixed a number in a warning from the CPU SSIMULACRA2 or Butteraugli tool being taken as the score.
- Fixed `--film-grain without` scoring a video with its grain, and saying it had none, when the scan for grain failed.
- Fixed raw video files being scored at FFmpeg's guess of 25 fps, which changes ColorVideo VDP and XPSNR.
- Fixed XPSNR's average covering only part of the video, with no warning, when XPSNR stopped early.
- Fixed `--json` overwriting a video when given that video's name.
- Fixed crashes when decoding, opening in Video Compare, or reading the details of grayscale (4:0:0) VVC videos with
  AFGS1 film grain.
- Fixed partial scores being saved as the whole video's after loading a run that had a duration limit.
- Fixed Save results during a run saving unfinished scores that later loaded as complete.
- Fixed a resolution test of a video cut short saying all its frames were compared, and saving its partial scores.
- Fixed a value still being typed when a run started being applied during the run, throwing away finished scores.
- Fixed a failure in XPSNR losing the finished PSNR and SSIM scores, and a failure in a CPU metric losing the finished
  GPU VMAF score.
- Fixed a full disk or crash leaving a cut-off results or CSV file under its real name.
- Fixed Windows' H.264 decoder on AMD GPUs cutting or padding a first picture of a different size than the video.
- Fixed a raw .yuv file read again at another `--size` using the black bars found at the first size.
- Fixed a video that changes picture size partway through failing when compared against itself.
- Fixed a custom VMAF model with a bracket in its file name failing every run.
- Fixed `--csv` run a second time writing a new file name without saying so, leaving scripts reading the old scores.
- Fixed Video Compare's picture freezing after a seek across a frame the GPU decoder cannot decode.
- Fixed command-line faults: file patterns with accented letters or under a folder with brackets in its name finding
  nothing, `--fps 1e9` being accepted, an `ffmpeg.exe` in the current folder being used before the one on PATH, and
  ColorVideo VDP being left out without an error when it could not run.
- Fixed Bitrate Viewer's selected row being drawn in a solid color, and column titles in Bitrate Viewer and Metric Graphs
  turning bold when something was selected.

## v2.3

v2.3 adds VVC film grain support, adds AV2 decoding, improves VVC scoring speed up to **2x**, AMD GPU speed
**1.3x-2x**, and adds back Vship as an option. Various bug fixes including wrong scoring for H.264 lossless, MPEG-2,
and MPEG-4 Part 2 on certain GPUs.

### New features

- Film grain support: score each video with its film grain, as viewers see it, or without it, for VVC (including
  10-bit VVenC `--fga` encodes), AV1 and AFGS1 grain (Options, Settings, `--film-grain`).
- AV2 decoding (WebM, IVF and .obu) for scores, Video Compare and Bitrate Viewer.
- Vship is back as an option: choose GPU or GPU - Vship for each video's SSIMULACRA2,
  Butteraugli and CVVDP (Options, Settings, `--vship`).
- Export scores and statistics as CSV or JSON from the right-click menus (#8).
- CVVDP's default display is now Automatic: the HDR display for HDR video, the SDR display for SDR video.
- The window and the command line now say when a GPU metric falls back, and why.
- The update check offers only a release that has the package for the user's system.
- Command line: added `--vship-pass`, `--model-v1`, `--gpu-decode` and `--cvvdp-fill`.

### Metric performance

- A video decoded on the CPU, such as VVC, is decoded once for both the CPU and GPU metrics: up to **2x** faster.
- VVC decoding **1.4x-2.3x** faster: Fraunhofer's VVdeC decodes VVC instead of FFmpeg's VVC decoder.
- VMAF and VMAF NEG on AMD GPUs **1.3x-2x** faster, with 5x-9x less CPU.

### System performance

- Black-bar detection **2.7x** faster for videos under 17 seconds.

### macOS

The Mac version now has the same features as the Windows version:

- VVC film grain and AV2 decoding, as on Windows.
- Video Compare shows HDR10 and HLG in HDR on an HDR display.
- Video Compare plays a 5.1 or 7.1 soundtrack in the output device's own speakers, and keeps the picture in step
  with the device's delay (such as Bluetooth's).
- Control+Tab and Control+Shift+Tab switch tabs.
- Options offers the Mac's own GPU decoding (Apple VideoToolbox) and names the Mac's chip.
- The app finds Homebrew's `ffmpeg-full`, and says when FFmpeg lacks zscale, which HDR stills and playback need.
- The programs the app starts now end with it, however it ends.
- Fixed a paused program being ended when the app waited for it.
- Command line: `--gpu-decode nvidia`, `intel` and `amd` are refused, as a Mac decodes with its own GPU.

### Bug fixes

- Fixed wrong scores, with no warning, when another program loaded the GPU heavily: once the GPU's video decoder
  fails, the video is decoded again on the CPU, with a note.
- Fixed CPU SSIMULACRA2 and Butteraugli scoring an 8-bit source against a 10-bit encode 15-20% worse.
- Fixed wrong scores against lossless H.264 references (x264 `-qp 0`) on Intel and AMD GPUs and NVIDIA GPUs before
  the RTX 50 series.
- Fixed metrics with saved scores being calculated again when another metric was added.
- Fixed Video Compare showing the wrong frame in some MP4 videos, such as VVenC encodes.
- Fixed GPU runs on a busy PC failing or falling back to slower decoding.
- Fixed a busy PC stopping a comparison with "ffprobe could not be run".

### Minor bug fixes

- Fixed wrong scores for MPEG-2 and MPEG-4 Part 2 videos with GPU decoding.
- Fixed 10-bit VVenC `--fga 3` encodes scoring far too low without their grain.
- Fixed videos whose picture size changes partway through failing or scoring wrongly.
- Command line: fixed closing the console window losing the `--json` and `--csv` files, and a cancelled video being
  reported as done.
- Fixed 10-bit H.264 failing on the first try with GPU decoding on NVIDIA GPUs before the RTX 50 series.
- Fixed SSIMULACRA2, Butteraugli and CVVDP switching to stock Vship after one failed read of a video.
- Fixed SSIMULACRA2, Butteraugli and CVVDP of scaled 8-bit videos changing slightly with GPU decoding.
- Fixed Video Compare's VVC film grain darkening the picture.
- Fixed HEVC stream copies cut at an open-GOP frame falling back to slower decoding.
- Fixed VMAF v1 on AMD GPUs decoding some videos twice, and VC-1 retrying GPU decoding six times.
- Fixed Cancel and closing the window waiting for a GPU check, and the app staying open 5 seconds when closed right
  after it starts.
- Fixed Video Compare showing the Videos tab at the first switch after black bars change the crop.
- Fixed results from saved scores not naming the version that made each score.

## v2.2.1

v2.2.1 replaces v2.2: the changes below, and every change of v2.2.

### Bug fixes

- Fixed SSIMULACRA2, Butteraugli and CVVDP scores saved on the GPU by earlier
  versions being calculated again.
- Fixed VMAF on the GPU sometimes crashing on NVIDIA GPUs and being
  calculated again on the CPU.

### Other changes

- SSIMULACRA2, Butteraugli and CVVDP now try Vship 5.1.2 when Vship-fast
  fails on the GPU, before SSIMULACRA2 and Butteraugli fall back to the CPU.
- SSIMULACRA2 and Butteraugli now fall back to the CPU after a GPU failure
  for videos of any length, not only up to 10 minutes.

## v2.2

v2.2 adds a macOS version for Apple silicon, and with Vship-fast makes
SSIMULACRA2, Butteraugli and CVVDP on the GPU faster and as accurate as
libjxl and pycvvdp.

### Metric performance

- SSIMULACRA2, Butteraugli and CVVDP now use
  [Vship-fast](https://github.com/4KVCD/Vship-fast): Butteraugli
  **1.75x-2.5x**, CVVDP **1.6x-2.4x** and SSIMULACRA2 up to **1.6x** faster
  than Vship's Vulkan build.
- SSIMULACRA2, Butteraugli and CVVDP on the GPU now give the same scores as
  libjxl and pycvvdp for the same pictures: Butteraugli identical,
  SSIMULACRA2 within 0.0000001 and CVVDP to 5 decimals.

### New features

- Added a macOS version for Apple silicon (macOS 14.4 or later), with GPU
  metrics and Video Compare playback on the Mac's GPU.
- Command line: a video without colour tags now takes the other video's, so a
  .y4m encode of an HDR10 source is read as HDR10.
- Command line: added `--fps` to compare raw video streams (.264, .265, .266,
  .obu and others), and `--size` and `--pix-fmt` (with `--fps`) for raw .yuv
  files.
- Video Compare now shows its keys (S, ←/→ and Space) in large type on its
  black screen.
- Added an app icon.

### Other changes

- SSIMULACRA2, Butteraugli and CVVDP are now calculated one at a time, which
  needs less GPU memory; Settings > GPU metrics can still put them in one
  pass, which is faster only on very powerful GPUs.
- Removed the GPU backend setting: the GPU metrics now always use Vulkan
  (VMAF v0.6.1 and VMAF NEG use CUDA on an NVIDIA GPU where Vulkan can't run
  them).
- Removed the GPU/CPU choice for SSIMULACRA2 and Butteraugli: they now run on
  the GPU when one can be used, and on the CPU otherwise.
- Command line: removed `--ssimulacra2-on` and `--butteraugli-on`; `--cpu`
  still calculates both on the CPU.
- Command line: a metric that falls back from the GPU to the CPU now gets a
  note in the results and the JSON.
- Command line: CVVDP's JSON entry now gives its frame count, as the other
  metrics' entries do.
- Command line: on a terminal, the progress line now updates once a second,
  as the window's does.

### Bug fixes

- Fixed wrong VMAF, PSNR, SSIM and XPSNR scores when the test video's colour
  range or colour matrix differs from the reference's.
- Fixed SSIMULACRA2, Butteraugli and CVVDP reading the two videos with
  different colour matrices when one or both had no colour tags, such as a
  540p encode of an untagged 720p source.
- Fixed changing a VMAF model removing the video's other scores too.
- Command line: fixed CVVDP failing, and VMAF, SSIMULACRA2 and Butteraugli
  falling back to the CPU, when the videos were given as relative paths.

### Minor bug fixes

- Fixed SSIMULACRA2, Butteraugli and CVVDP scoring a test video of another
  shape than the reference (such as a 1440x1080 encode of a 4K source)
  stretched, instead of refusing it as VMAF does.
- Fixed VMAF, PSNR, SSIM and XPSNR scores of a full-range 8-bit video against
  a 10-bit one changing with Use GPU decoding.
- Fixed SSIMULACRA2, Butteraugli and CVVDP on the GPU reading the two videos'
  colours half a pixel apart when only one gave its chroma siting, such as a
  .y4m reference made from an .mkv.
- Fixed SSIMULACRA2, Butteraugli and CVVDP on the GPU reading full-range
  greyscale videos with too little contrast.
- Fixed scores of a test video at another resolution than the reference
  (such as a 1080p encode of a 4K source) changing slightly with Use GPU
  decoding.
- Fixed cancelling the custom VMAF model file dialog switching the video to
  the Auto model and removing its scores.
- Fixed videos still showing scores after Clear saved results being skipped by
  the next run.
- Command line: fixed very large `--threads` or `--subsample` values hanging
  the run.
- Fixed the duration limit, frame subsample and threads boxes applying a value
  digit by digit as it was typed.
- Command line: fixed a missing `--model` file being found only when VMAF
  failed during the run.
- Command line: fixed CSV write failures not being shown with `-q`.
- Fixed Metric Graphs' exported PNG drawing its title and table too small on
  high-DPI screens.

## v2.1

v2.1 is VideoMetricsLab rewritten in C++: a smaller download, faster runs,
and a window that opens faster and uses far less memory. [The C++
port](https://github.com/4KVCD/VideoMetricsLab/blob/v2.1/docs/CPP_PORT.md)
has the details and measurements.

### Metric performance

- VMAF v0.6.1 and VMAF NEG now use Vulkan on NVIDIA GPUs too when the GPU
  backend is Auto, **3.2x-4.4x** faster than with CUDA.
- SSIMULACRA2, Butteraugli and CVVDP now share one pass over the videos when
  the GPU has the memory for it, making runs with them **1.1x** faster.

### System performance

- Video Compare now frees its memory 30 s after you leave it: 0.1 GB instead
  of 7.6 GB with four 4K videos.
- Moving the pointer over a graph uses **6x** less CPU.
- The app opens **3x** faster and idles in 26 MB of memory instead of 87 MB.
- Runs are **1.25x** faster with 28% less CPU (three 4K test videos, every
  metric).
- The download is **39 MB** instead of 87 MB.

### New features

- Added film grain synthesis for VVC encodes in Video Compare.
- Command line: added `--colour` for videos without colour tags, such as
  HDR10 in .y4m files, and a warning when colours are guessed.
- Command line: added `--frames N` to compare only the first N frames, for a
  short encode of a longer reference.
- Command line: added `--cvvdp-display` to choose the display CVVDP models;
  repeat it to score on several displays.
- Added a colour picker for each video's line in Metric Graphs and Bitrate
  Viewer.

### Other changes

- Every metric now pairs the two videos' frames by frame number, on the CPU
  and the GPU alike.
- GPU VMAF now uses
  [libvmaf-fast v1.1](https://github.com/4KVCD/libvmaf-fast/releases/tag/libvmaf-fast-v1.1).
- Video Compare now plays videos with FFmpeg instead of GStreamer.

### Bug fixes

- Fixed a saved VMAF score being shown with the wrong model.
- Fixed the command line sometimes losing a video's metrics from its table
  and JSON.
- Fixed long runs using too much memory: up to 2.1 GB with VMAF on the CPU and
  770 MB with VMAF on the GPU over 3 hours at 60 fps.
- Fixed Video Compare cropping a second test video with the first one's black
  bars.
- Fixed Video Compare keeping old black bars and still frames after the
  reference or the scaling changed.
- Fixed Video Compare jumping to the first test video when scores arrived.
- Fixed the Settings tab's rows overlapping on high-DPI screens or in a small
  window; tabs now scroll instead (#6).
- Fixed texts that stayed in English in Video Compare, Metric Graphs, Bitrate
  Viewer, the run line and the CVVDP display editor.

### Minor bug fixes

- Fixed the CVVDP display editor changing values that were not edited.
- Fixed a crash when closing the window with a path typed in the reference
  box.
- Fixed a possible crash of VMAF v1 on the GPU when libvmaf failed to start.
- Fixed SSIMULACRA2 and Butteraugli on the CPU sometimes failing to read a
  frame.
- Fixed "frames compared" being one frame short with some duration limits.
- Fixed loading a saved run keeping the old reference's resolution tests, and
  a loaded resolution test showing the reference's details.
- Fixed Video Compare playing no frames of a test video decoded in the
  background that had fallen behind.
- Fixed runs that crashed or were ended in Task Manager leaving temporary
  files behind, up to 1.4 GB for a 4K run.
- Fixed Video Compare keeping each finished test video's decoder until the
  window closed.
- Fixed a failed graph export or settings save not being reported.
- Fixed Video Compare showing the Videos tab for seconds at the first switch
  after black bars were found.
- Fixed a video's colour changing between Metric Graphs and Bitrate Viewer, or
  after it was removed and added again.
- Fixed FFmpeg showing as not usable when its folder held a folder named
  ffmpeg.exe.

## v2.0

v2.0 is a major performance update. VMAF, VMAF NEG and VMAF v1 now run on
any GPU, the other metrics and Video Compare are several times faster, and the
app uses far less memory.

### Metric performance

- Added Vulkan support for VMAF v1, so it now runs on any GPU (NVIDIA, AMD or
  Intel), up to **17x** faster than on the CPU.
- Added Vulkan support for VMAF v0.6.1 and VMAF NEG, so they now run on any GPU
  (NVIDIA, AMD or Intel), **4.8x-6.4x** faster than Netflix's own CUDA code and
  up to **28x** faster than on a 24-core CPU.
- PSNR, SSIM and XPSNR are now calculated in the app with libvmaf-fast,
  **2.7x-11x** faster than with FFmpeg.
- Added software decoding in the app for videos the GPU can't decode, such as
  VVC, making VMAF **1.8x-2.7x** faster for them.
- SSIMULACRA2 and Butteraugli on the CPU are now **7x** faster.

### System performance

- Video Compare now plays 4K HDR at 120 frames a second instead of 14, using a
  fifteenth of the CPU.
- Greatly reduced memory use: the app now idles at 180 MB instead of 840 MB,
  and VMAF v1 at 4K uses 2.6 GB instead of 13.8 GB.
- Metric Graphs, Video Compare and Settings now open instantly, and the window
  stays responsive with hundreds of videos.
- Video Compare no longer uses any CPU while idle.
- Detected black bars are now remembered between sessions.

### New features

- Added a command line, `VideoMetricsLab-cli`, for running comparisons from
  scripts.
- Video Compare can now play HDR video in Display P3 colours on the GPU.
- Added the ability to zoom in Video Compare.
- Added an option to highlight each metric's best and worst results in the
  Videos tab.
- Added a dark theme, which follows Windows or can be chosen in Settings.
- Added drag and drop for videos, pasting a reference path, reordering rows by
  dragging, and sorting by any column.
- File dialogs now open in the folder your videos last came from, and the app
  can reopen your last session's videos.

### Other changes

- GPU VMAF now uses
  [libvmaf-fast v1](https://github.com/4KVCD/libvmaf-fast/releases/tag/libvmaf-fast-v1).

### Bug fixes

- Fixed XPSNR being weighted by the test video's detail and motion instead of
  the reference's, as XPSNR is defined: scores are 0.9-1.8 dB higher, and
  XPSNR saved by v1.4 is recalculated.
- Fixed the reference showing a few frames behind the test video after a seek,
  for some MP4 references.
- Fixed partly green frames in Video Compare on some NVIDIA GPUs.
- Fixed Video Compare sometimes playing without sound, or with a test video's
  sound instead of the reference's.
- Fixed choppy sound and slow playback in Video Compare when decoding couldn't
  keep up.
- Fixed a pause in Video Compare playback when black-bar detection finished.

### Minor bug fixes

- Fixed wrong scores, or a run that never ended, for 10-bit H.264 decoded on
  AMD GPUs.
- CVVDP is no longer calculated on Intel GPUs above 1080p, where it hangs the
  GPU and blacks out the screen.
- Fixed SSIMULACRA2 and Butteraugli starting again on the CPU, for hours, for a
  test video cut short.
- Fixed 10-bit H.264 on Intel and AMD GPUs failing first with FFmpeg's GPU
  decoding.
- Fixed GPU memory growing each time Video Compare moved between an HDR and an
  SDR display.
- Fixed FFmpeg running on after the app crashed or was ended in Task Manager.
- Fixed the window freezing on a seek while a video's file was slow to read.
- Fixed Video Compare staying blank for a test video added again.
- A raw .hevc or .264 stream is now refused with how to fix it, not as
  variable-frame-rate video, in Video Compare too.
- Fixed Video Compare saying it was playing or buffering while paused.

### How GPU VMAF works

v1.4 calculated VMAF and VMAF NEG on NVIDIA GPUs only, with its own build of
libvmaf's CUDA code. v2.0 moves that work into
[libvmaf-fast](https://github.com/4KVCD/libvmaf-fast), an open-source fork of
Netflix's libvmaf, which adds a Vulkan engine for every GPU:

- **VMAF and VMAF NEG on AMD and Intel GPUs.** libvmaf's CUDA code for VIF, ADM
  and motion is ported to Vulkan compute shaders. GPUs round floating point
  differently and some have no double precision, so the shaders use exact
  integer arithmetic and tables made on the CPU instead: every feature equals
  CUDA's bit for bit. NEG reuses everything VMAF calculates except its gain
  limit.
- **VMAF v1 on any GPU.** libvmaf has no GPU code for VMAF v1's features (ADM3,
  motion3, CAMBI and SpEED), so the engine follows its CPU code, and every
  score equals the CPU's exactly.
- **PSNR, SSIM and XPSNR** are calculated by libvmaf-fast inside the app
  instead of by FFmpeg's filters, with the same scores (XPSNR is FFmpeg's
  filter, ported).
- **NVIDIA GPUs** keep libvmaf's CUDA code for VMAF and NEG, now with 13
  upstream pull requests merged, and the fork's own fixes: 4K VMAF + NEG in
  35% less GPU memory.

Where possible, frames from the GPU's own decoder are handed over without
leaving the GPU. Each GPU is checked against known results before it is used,
and one that gets them wrong (a driver bug) is left to the CPU. As in v1.4, the
GPU code runs in a process of its own, so a crash in it or in the driver
doesn't close the app.

Checked on an RTX 5090, the Intel iGPU of a Core Ultra 9 285K and a Radeon
8060S: VMAF and NEG on Vulkan equal CUDA's in 45 cases, and VMAF v1 on the GPU
equals libvmaf's CPU code in 73 cases, at 8 and 10 bits, up to 8K.

## v1.4

- VMAF v0.6.1 and VMAF NEG can now be calculated on NVIDIA GPUs.
- GPU metrics now take frames straight from the GPU's video decoder (NVIDIA,
  Intel and AMD) instead of through FFmpeg, using much less CPU and running
  noticeably faster.
- Updated Vship's Vulkan build to 5.1.2, with SSIMULACRA2 on Intel GPUs.
- A crash in Vship, libvmaf or the GPU driver while calculating metrics no
  longer closes the app.
- Reworked the progress line, with each metric's progress and time remaining.
- VMAF NEG now sits beside VMAF v0.6.1.

### Bug fixes

- Fixed CPU SSIMULACRA2 and Butteraugli scores being far from the GPU's on SDR
  video. Saved CPU scores are recalculated once.
- Fixed GPU metrics on PCs whose only GPU is Intel's.
- Fixed the Video bitrate column including the soundtrack for MKV files (marked
  ≈ where it can't be separated).
- Fixed FFmpeg's GPU decoding not being used on AMD GPUs.

### Minor bug fixes

- Fixed wrong scores for videos with an odd width or height when decoded on
  NVIDIA GPUs.
- Fixed SSIMULACRA2, Butteraugli and CVVDP comparing mismatched frames when a
  video has dropped or extra frames.
- Fixed 24 fps videos being accepted against 23.976 fps ones (and 30 against
  29.97, 60 against 59.94).
- A video whose pictures end long before its stated length now fails instead
  of being scored.
- Fixed MKV videos with a soundtrack longer than the picture failing with
  "Durations do not match".
- Fixed XPSNR missing from the table and CSV with frame subsampling and VMAF on
  the GPU.
- Fixed MP4 files whose cover art comes before the video comparing or playing
  the cover.
- Fixed adding videos whose name or title contains curly quotes, some accented
  letters, or Chinese, Japanese or Korean text.
- Fixed a crash on exit on PCs with a Vulkan loader but no Vulkan driver.
- Fixed loading a saved run of a listed video adding a second row.
- Fixed the window opening wider than its default size in Spanish and
  Portuguese with some system fonts.
- Fixed Video Compare's status line for references without a soundtrack.
- Fixed an occasional crash when running from source, started from another
  Python program.

### How VMAF on the GPU works

libvmaf, the library that calculates VMAF, has CUDA versions of the features
VMAF is made from (VIF, ADM and motion), but they can't simply be used. No
FFmpeg build the app can rely on includes them, and as merged they score
differently from the CPU: libvmaf's issues and pull requests report randomly
low motion scores, NaN VIF scores, and ADM differing from the CPU's at the
frame edges.

So VideoMetricsLab bundles its own libvmaf with CUDA, built from libvmaf
master ([cea2b4d8](https://github.com/Netflix/vmaf/commit/cea2b4d832a105116a3f16f56d6f5d953421952c))
with 12 open pull requests merged in, each pinned to the commit we tested:

- [#1477](https://github.com/Netflix/vmaf/pull/1477): a native Windows (MSVC)
  build.
- [#1573](https://github.com/Netflix/vmaf/pull/1573): CUDA build fixes, and a
  crash with pinned picture memory.
- [#1583](https://github.com/Netflix/vmaf/pull/1583): a race in the motion
  feature that gave randomly low motion scores, and a double flush at the end
  of a video.
- [#1644](https://github.com/Netflix/vmaf/pull/1644) and
  [#1612](https://github.com/Netflix/vmaf/pull/1612): motion at the frame
  edges, which now mirrors them as the CPU does, and on the first frame.
- [#1614](https://github.com/Netflix/vmaf/pull/1614): a race in VIF that gave
  NaN scores.
- [#1647](https://github.com/Netflix/vmaf/pull/1647) to
  [#1651](https://github.com/Netflix/vmaf/pull/1651): five places where ADM's
  CUDA code differed from the CPU's (contrast masking, rounding, border
  clamping, an angle constant and a denominator shift).
- [#1652](https://github.com/Netflix/vmaf/pull/1652): both frames released
  when one fails to score.

With them, VIF and ADM on the GPU are identical to the CPU's. Motion differs
by about 0.00003, because its CUDA kernel rounds its blur in a different
order ([libvmaf issue 1562](https://github.com/Netflix/vmaf/issues/1562),
not fixed yet). Every frame's VMAF is within 0.00006 of the CPU's, and VMAF
NEG within 0.0008, so a saved score is reused whichever calculated it.

`scripts/build_libvmaf_cuda.ps1` builds it from exactly these commits, and two
builds give the same file. libvmaf scores on the GPU in a process of its own,
so a crash in it or in the NVIDIA driver calculates that video's VMAF on the
CPU instead of closing the app.

Where NVIDIA's decoder can decode both videos, that process decodes them too:
the pictures are cropped, scaled and paired on the GPU and handed to libvmaf
there, without ever being copied to system memory. Otherwise FFmpeg decodes
and pairs the frames and pipes them to it. Either way the frames are paired
by timestamp exactly as FFmpeg's own libvmaf filter pairs them.

VMAF v1 (which has no CUDA version), custom models, resolution tests, 12-bit
videos and comparisons at an odd width or height stay on the CPU.

Thanks to the authors of these pull requests. We hope they are merged, so that
everyone gets accurate VMAF on the GPU.

### Known issues

- On the integrated Intel GPU of a Core Ultra 9 285K, CVVDP fails on 4K videos
  ("A GPU Call failed inside Vship"). SSIMULACRA2 and Butteraugli are not
  affected.
- On HDR (PQ) video, SSIMULACRA2 on the CPU and on the GPU still differ
  widely (35 against 47 on one film): libjxl's tool handles HDR in its own
  way. Butteraugli agrees (2.89 against 2.88). Use the GPU score for HDR.

## v1.3

- Added the window in 20 languages: Simplified and Traditional Chinese,
  Spanish, Brazilian Portuguese, German, French, Japanese, Russian, Korean,
  Italian, Polish, Turkish, Arabic, Indonesian, Vietnamese, Ukrainian, Thai,
  Czech, Hungarian and Dutch. The app opens in Windows' display language, and
  Settings > Window > Language chooses another. The log, saved results and
  exported files stay in English.
- Added Intel GPU support for the GPU metrics with Vship's Vulkan build, which
  runs on any GPU with a Vulkan driver. Settings > GPU metrics > GPU backend
  chooses the build: Auto (the default) uses CUDA on NVIDIA, HIP on AMD and
  Vulkan on other GPUs. On Vulkan, SSIMULACRA2 is calculated on the CPU,
  because Vship 5.1.1's Vulkan build scores it too high (up to 17 points at
  4K).
- Updated the GPU metrics to Vship 5.1's API and color handling. Videos tagged
  BT.2020 SDR, SMPTE 170M (NTSC/DVD), Display P3, ICtCp or YCgCo, and
  monochrome and alpha videos, are now scored on the GPU instead of falling
  back to the CPU, and CVVDP no longer fails on them. RGB videos without a
  transfer tag are now read as sRGB, as Vship's own FFVship does, and their
  saved GPU scores are recalculated.
- Added a setting to calculate SSIMULACRA2, Butteraugli and CVVDP together in
  one pass per video (Settings > GPU metrics, off by default). It decodes each
  video once instead of once per metric, which helps most with 4K VVC (decoded
  on the CPU), but needs more GPU memory.
- Each metric's score now appears and is saved as soon as it is done, instead
  of when the whole video is finished. Stopping a run or closing the app loses
  at most the metric in progress.
- Hovering a red Failed cell now says why that metric failed.
- Added a session log under Settings > Storage > Log files, with Export log...
  (the log files as one .zip) and Copy log (the latest run) buttons.
- The app now checks GitHub for a newer release when it starts, and says so
  only if there is one. Turn it off in Settings > Window.
- Windows no longer goes to sleep while metrics are being calculated. The
  screen can still turn off.

### Bug fixes

- Fixed test frames stamped slightly earlier than the source's being compared
  with the previous source frame, which gave clusters of near-zero VMAF NEG
  and XPSNR scores. Each test frame is now compared with the source frame
  nearest in time. Saved scores of affected videos are kept until they are
  recalculated.

### Minor bug fixes

- Included various small bug fixes and reliability improvements.

### Known issues

- With Vship's Vulkan build (Intel GPUs, or GPU backend set to Vulkan),
  Butteraugli and CVVDP are wrong for videos tagged with SMPTE 170M or 240M
  primaries (NTSC/DVD), and Butteraugli is about 2.5% off for videos tagged
  BT.470BG and for untagged SD videos. CUDA and HIP are not affected.
- 4:1:0 (yuv410p) videos cannot be scored on the GPU: SSIMULACRA2 and
  Butteraugli fall back to the CPU, and CVVDP is not calculated.

## v1.2.1

- Added a VMAF v1 column with its own model list. The existing VMAF column is
  now labelled VMAF v0.6.1, and scores saved by earlier versions still load.
  VMAF v1's Auto model is chosen by the resolution the videos are compared
  at: 4K and above uses the 4K / 1.5H model, because 1.5 screen heights is the
  standard viewing distance for 4K (VMAF v0.6.1's 4K model uses it too).
  Anything below 4K uses the 1080p / 3H model, the standard distance for HD.
- Reworked the run status: each video shows its CPU and GPU metrics progress
  separately, with elapsed time and a more accurate queue ETA, plus many
  related bug fixes.
- Cancelling a run will now keep the metrics a video had already finished.
- Cancelling a run will now stay on the Videos tab rather than jump to the
  Metric Graphs tab.
- Video Compare no longer re-checks the reference each time a different test
  video is picked.

### Bug fixes

- Fixed saved VMAF scores not loading on rows set to VMAF model Auto.
- Fixed the metrics ticked in the Videos tab column headers being unticked
  after a restart.

### Minor bug fixes

- Included various small bug fixes and reliability improvements.

## v1.2

- Added GPU support for ColorVideo VDP, SSIMULACRA2, and Butteraugli with
  Vship integration.
- Added CPU fallback for SSIMULACRA2 and Butteraugli with libjxl. ColorVideo
  VDP has no CPU fallback.
- Added CVVDP per-second scores and graphing alongside its whole-video score.
- Added an Add/remove metrics control to the Videos tab so metric columns can
  be shown or hidden, and new metrics can be added to completed analyses
  without recalculating existing results.

### Minor bug fixes

- Included various small under-the-hood bug fixes and reliability improvements.

## v1.1.1

- Show the application version in the window title: VideoMetricsLab 1.1.1.
- Omit calculation-library version metadata from non-VMAF cache entries

### Bug fixes

- Fixed the metric graph clipping VMAF v1 scores above 100.

## v1.1

- Added bundled Netflix VMAF v1.0 model files, including standard, 4K, phone,
  and HFR variants.
- Refactored metric execution around a shared registry and backend plan.
- Added per-metric results, provenance, and cache identities so saved results
  remain tied to the exact metric implementation and settings.
- Improved graph/readout handling for the generalized metric architecture.

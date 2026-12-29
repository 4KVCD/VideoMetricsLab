# VideoMetricsLab User Guide

VideoMetricsLab measures video quality across 23 metrics, plots per-frame graphs, locates worst frames and weak segments, compares videos visually in HDR or SDR, inspects bitrates, and calculates BD-rates.

> Looking for command-line automation? See the dedicated [Command-Line Reference](CLI.md).

## Contents

- [Quick Start](#quick-start)
- [Videos & Run Settings](#videos--run-settings)
- [Metrics & Scoring](#metrics--scoring)
- [GPU Acceleration & Decoding](#gpu-acceleration--decoding)
- [Videos of Different Lengths & Frame Sync](#videos-of-different-lengths--frame-sync)
- [Metric Graphs](#metric-graphs)
- [Worst Frames & Weak Segments](#worst-frames--weak-segments)
- [Video Compare](#video-compare)
- [Bitrate Viewer](#bitrate-viewer)
- [BD-Rate](#bd-rate)
- [Saving, Exporting & Saved Results](#saving-exporting--saved-results)
- [Settings, Appearance & Notifications](#settings-appearance--notifications)
- [Keyboard & Mouse Shortcuts](#keyboard--mouse-shortcuts)
- [Command Line](#command-line)

---

## Quick Start

1. **Add videos:** On the **Videos** tab, pick a **Reference** video (browse, paste a path, or drop a file onto the reference box), then add one or more encoded test videos by browsing or dragging them onto the table.
2. **Choose metrics:** Tick the metric columns you want to calculate, per video or for all videos with the column header checkboxes. On a fresh install, nine metrics are ticked: **VMAF v0.6.1**, **VMAF NEG**, **VMAF v1**, **PSNR**, **SSIM**, **XPSNR**, **SSIMULACRA2**, **Butteraugli**, and **CVVDP** (needs a supported GPU). **HDR VMAF** is shown but not ticked, because it only scores PQ (HDR10) videos. Nine specialized metrics, such as **MS-SSIM** and **CAMBI**, are hidden; click **Add/remove metrics** to show them.
3. **Review options:** Check crop/black bars, scaling, VMAF model, range, and subsampling in the **Options** panel.
4. **Run:** Click **Calculate metrics**.
5. **Analyze results:**
   - View per-frame curves and detailed statistics in **Metric Graphs**.
   - Find the worst frames and weak stretches in **Worst Frames**.
   - Inspect frames side by side or in motion in **Video Compare**.
   - Check packet/GOP bitrates in **Bitrate Viewer** or encoder efficiency in **BD-Rate**.

---

## Videos & Run Settings

### Managing the video list

- **Reorder & sort:** Drag rows to reorder them, or click any column heading to sort (click again to reverse).
- **Remove videos:** Click the circled **✕** at the start of a row to remove that video, or use **Remove selected** for multiple rows. Removing a video also removes it from Metric Graphs, but its saved scores stay in the cache—adding the file back restores them immediately. Both removal controls are locked during an active run.
- **Selection:** Whenever the test list is non-empty, at least one row stays selected so the **Options** panel always reflects a video's settings. Editing a cell or option applies to all currently selected rows; column header checkboxes apply to all rows.
- **Highlight best/worst scores:** Enable this option below the table to highlight each metric's best score in green and worst score in red across test videos. Selected rows keep their highlights with a selection border.
- **Comparison files:** Use **Comparison file** to save or open portable `.comparison.json` recipes (see [Comparison Lists](COMPARISON_LIST.md)).

### Range (Time or Frames)

Use **Range** to score only part of a video:

- **Time format:** `hh:mm:ss.zzz` (to the millisecond). Setting the end time to `00:00:00.000` compares through the end of the video. An end time inside a video's final partial second also compares to the end (for example, `00:00:00` to `00:00:13` for a 12.5 s, 300-frame clip).
- **Frame inclusion:** Compares frames from the start time up to—but not including—the end time (frame *n* is at `n / fps`, rounded to the nearest millisecond to match Metric Graphs). A range produces the exact same per-frame scores as those frames in a full-video run.
- **Switching units:** Switching between **Time** and **Frames** converts the range using the reference frame rate, and switching back restores your original input without rounding drift.
- **CVVDP rounding:** CVVDP scores whole seconds; non-integer ranges are rounded to the nearest whole second for CVVDP.
- **Fast seeking for late ranges:** When a container proves its frame numbers from timestamps (typical for H.264, HEVC, and VVC in MKV or MP4), late ranges seek directly near the start time. Otherwise, the app decodes from frame 0 to reach the range, so progress may stay at 0% until decoding reaches the start.

### Multi-display CVVDP

Under the Options panel's CVVDP display presets, click **Also score CVVDP on...** to evaluate CVVDP on additional displays in the same run. Each selected video gets an extra row that calculates only CVVDP for that display without recalculating other metrics. Repeat for as many displays as needed. Exported results include all displays under `cvvdp_displays` in JSON and `cvvdp_displays.0.score`, `cvvdp_displays.1.score`, etc. in CSV.

### Live progress display

While a run is active, each video's status area under **Calculate metrics** displays up to three lines:

- **Overall progress:** Video name, progress bar, overall percentage, and ETA (or current phase such as **Checking for black bars**, **Waiting for the GPU**, or **Starting over after a GPU error**). Overall percentage and ETA include queued metrics using measured speeds from this PC; if a metric has never been timed on this PC yet, ETA is omitted.
- **CPU metrics / GPU metrics:** Active metrics on each device with their own percentage, fps, and ETA (or wait state). When a device runs metrics in multiple passes, the label shows which pass is active (for example, **GPU metrics 1–2 of 4**).
- **Decoder:** Shows whether the reference and test video are decoded on the GPU or CPU.

---

## Metrics & Scoring

### Available metrics

Click **Add/remove metrics** above the Videos table (or right-click any metric column header) to show or hide columns from the 23 supported metrics. Hovering any metric shows its unit, direction (higher or lower is better), and reference quality bands.

- **General Purpose** metrics are shown by default on a fresh install (**HDR VMAF** starts unticked because SDR videos fail it).
- **Specialized** metrics start ticked but hidden—simply showing a column is enough to include it in the next run.
- **Settings > Metrics > Default metrics** controls which metrics start ticked for newly added videos.

| Metric | Group | CLI Key | Direction | Notes |
| --- | --- | --- | --- | --- |
| **VMAF** (v0.6.1) | General Purpose | `vmaf` | Higher is better | Supports `auto`, standard, 4K, and custom models |
| **VMAF NEG** | General Purpose | `vmaf_neg` | Higher is better | No Enhancement Gain variant |
| **VMAF v1** | General Purpose | `vmaf_v1` | Higher is better | Bundled 1080p, phone, 4K, and HFR models; best at 10-bit for SDR |
| **HDR VMAF** | General Purpose | `vmaf_hdr` | Higher is better | PQ (HDR10) only; 1080p, phone, 4K, and HFR models |
| **PSNR** | General Purpose | `psnr` | Higher is better | Luma (Y) plane only; mean of per-frame dB (capped at `6×bits + 12` dB) |
| **SSIM** | General Purpose | `ssim` | Higher is better | Luma (Y) plane only |
| **XPSNR** | General Purpose | `xpsnr` | Higher is better | Luma (Y) plane; distortion-weighted sequence average |
| **SSIMULACRA2** | General Purpose | `ssimulacra2` | Higher is better | Perceptual image quality (GPU via Vship-fast, or CPU) |
| **Butteraugli** | General Purpose | `butteraugli` | Lower is better | Perceptual distance (GPU via Vship-fast, or CPU) |
| **CVVDP** | General Purpose | `cvvdp` | Higher is better | Display-aware perceptual video metric (JOD, GPU only) |
| **PSNR YUV avg. dB** | Specialized | `psnr_yuv` | Higher is better | `(6×Y + Cb + Cr) / 8` dB average (JVET CTC convention) |
| **PSNR YUV** | Specialized | `psnr_yuv_mse` | Higher is better | `(6×Y + Cb + Cr) / 8` MSE-averaged (MSU VQMT convention) |
| **SSIM YUV** | Specialized | `ssim_yuv` | Higher is better | `(6×Y + Cb + Cr) / 8` SSIM across all three planes |
| **MS-SSIM** | Specialized | `ms_ssim` | Higher is better | Multi-scale luma SSIM (5 scales; min 176×176) |
| **MS-SSIM YUV** | Specialized | `ms_ssim_yuv` | Higher is better | 6:1:1 weighted MS-SSIM (min 352×352) |
| **PSNR-HVS-M** | Specialized | `psnr_hvs` | Higher is better | 8×8 DCT contrast-masked PSNR (Daala convention; min 16×16, ≤12-bit) |
| **CAMBI** | Specialized | `cambi` | Lower is better | No-reference banding detector (0 = none, ~5 noticeable, 24 max; min 216 px, max 4K) |
| **CIEDE2000** | Specialized | `ciede2000` | Lower is better | Mean pixel color difference ΔE00 (0 = identical, ~1 just noticeable; 8/10/12/16-bit) |
| **VMAF YUV** | Specialized | `vmaf_yuv` | Higher is better | 6:1:1 weighted VMAF on Y, U, and V (min 64×64; enables VMAF) |
| **3-SSIM** | Specialized | `3ssim` | Higher is better | SSIM weighted by edges, smooth areas and texture (min 11×11) |
| **HDR PSNR** | Specialized | `hdr_psnr` | Higher is better | PQ luminance error in decibels, capped at 120 dB |
| **HDR SSIM** | Specialized | `hdr_ssim` | Higher is better | Local similarity of PQ pictures (min 11×11) |
| **HDR MS-SSIM** | Specialized | `hdr_ms_ssim` | Higher is better | Five scales of similarity for PQ pictures (min 176×176) |

3-SSIM uses the [Li and Bovik](https://www.colorado.edu/lab/live/publications/li_jei_jan10.pdf) Sobel classification on nonlinear luma. For YUV inputs, VML uses the Y plane directly, normalizing the declared video range to 0–255 and clipping values outside this range. Chroma alone cannot change the score. Older development builds derived luma from clipped RGB, so their scores can differ. Edges get half the weight, smooth areas and texture get a quarter each. The weights are normalized over the regions present.

The three HDR metrics require PQ (ST 2084) on both inputs. VML converts RGB to absolute luminance using the color primaries, then applies [PU21](https://github.com/gfxdisp/pu21) banding_glare over 0.005–10,000 cd/m² with a reference range of 256. Very large errors can give negative PSNR. SSIM uses valid 11×11 Gaussian windows (σ = 1.5). MS-SSIM averages 2×2 blocks between scales and discards unmatched edges. Select all three together to share conversion and first-scale filtering. All four metrics default to CPU scoring. VML selects native SSE2, AVX2, AVX-512 or NEON kernels when the build and processor support them. Other configurations use scalar code. Select **GPU** for **3-SSIM / HDR (PU21)** in Performance to use Vulkan. Decoding is independent. With compatible hardware decoders, Vulkan reads 8-bit or 10-bit 4:2:0 planes and computes the color values as it scores. For compatible full-rate comparisons, NVIDIA decoders write directly into Vulkan input buffers. CPU scoring can also read native 4:2:0 planes and compute luminance a row at a time. CPU scoring with a discrete hardware decoder still transfers the planes to system memory. Scaling and unsupported formats use the RGB conversion path. GPU and CPU scores can differ slightly and have separate cache entries. If Vulkan cannot score a pair, VML retries on CPU.

### Individual Y, U, and V plane columns

In **Add/remove metrics > Specialized**, enable **Y, U and V of the YUV metrics** to display separate `Y`, `U`, and `V` columns alongside **PSNR YUV avg. dB**, **SSIM YUV**, **MS-SSIM YUV**, **PSNR-HVS-M**, and **VMAF YUV**.

- Plane scores are collected during the parent metric's pass at zero extra cost.
- Videos scored before enabling this toggle show empty plane columns until recalculated.
- Planes are stored and exported as their own metric keys (for example, `psnr_yuv_y`, `psnr_yuv_u`, `psnr_yuv_v`). In the CLI, `-m all` excludes individual planes unless requested by name.

### Metric-specific details

- **VMAF v1:** Includes bundled 1080p, phone, 4K, and high-frame-rate (HFR) models. Calculated by the app's bundled Vulkan or CPU engine; only if that fails does the app fall back to external FFmpeg (which then requires a `libvmaf` build supporting v1 features). For SDR content, 10-bit precision is recommended.
- **HDR VMAF:** Scores PQ (HDR10) videos using Netflix's HDR VMAF models (1080p, phone, 4K, and HFR). Converts both streams to ICtCp and computes features on the GPU when VMAF runs on the GPU (otherwise on the CPU), with identical scores. The first frame's GPU conversion is verified against the CPU; where exact GPU conversion isn't available (8-bit video, macOS), conversion runs on the CPU and features run on the GPU. Non-PQ videos skip HDR VMAF with a log note while scoring other metrics normally. Not used in resolution tests.
- **PSNR, SSIM, and XPSNR:** Calculated on the luma (Y) plane only. PSNR matches encoder `PSNR-Y` and caps identical planes at `6×bits + 12` dB (60 dB at 8-bit, 72 dB at 10-bit). XPSNR treats the reference as the first input (unlike some manual FFmpeg commands that pass `[dist][ref]xpsnr`), uses a distortion-based sequence average rather than an arithmetic mean of dB, and scores identical frames as infinity (`inf`).
- **PSNR YUV avg. dB vs. PSNR YUV:** `PSNR YUV avg. dB` averages dB across planes and frames (JVET CTC style). `PSNR YUV` averages squared error (MSE) across planes and frames before taking the logarithm (MSU VQMT style), so it scores slightly lower when a few frames or one plane are much worse. Running both together costs no extra time. Note that VVenC/VTM's built-in YUV-PSNR uses sample-count weighting and will not match either 6:1:1 formula.
- **Chroma subsampling for YUV metrics:** Non-4:2:0 videos are converted to 4:2:0 for the libvmaf-based YUV metrics. Enabling any chroma-reading metric (`PSNR YUV`, `SSIM YUV`, `MS-SSIM YUV`, `PSNR-HVS-M`, `CIEDE2000`, `VMAF YUV`) passes full YUV frames instead of luma-only, using slightly more memory and bandwidth.
- **CAMBI:** Scores the test video alone (no reference). Scored at the test video's own bit depth and resolution, and on the PQ curve for HDR10.
- **Subsampling:** **Frame subsample** (Video preparation) applies to every metric except XPSNR, which always scores every frame, and CVVDP, which needs every frame and is not available above 1; do not treat subsampled and full-frame scores as identical coverage.
- **Unsupported dimensions or bit depths:** If a metric cannot score a pair (for example, MS-SSIM on video smaller than 176×176), only that metric fails with a reason; all other metrics complete normally.

### Interpreting scores

Metrics measure different aspects of fidelity and are not interchangeable quality percentages. Higher is better for every metric except **Butteraugli**, **CAMBI**, and **CIEDE2000**, where lower is better. Changing crop, scaling, or model changes what is being measured—always pair metric scores with visual inspection in **Video Compare**. Non-VMAF quality bands in the graphs are calibrated heuristics rather than universal standards. An em dash (`—`) indicates unavailable data.

---

## GPU Acceleration & Decoding

### Choosing GPU or CPU

- **Calculate metrics on:** In each video's **Options > Performance** section, choose **GPU** (the default) or **CPU** for all metrics at once, or **Custom** to choose for each metric in the table: every metric has its own box. If a small integrated GPU is slower than your CPU, switch to CPU here. New videos inherit your last choice.
- **CVVDP** is GPU-only: its box has no CPU.

### VMAF, PSNR, SSIM, XPSNR, and the other metrics

- **Vulkan engine (default):** Calculates VMAF v0.6.1, VMAF NEG, VMAF v1, HDR VMAF, CAMBI, CIEDE2000, and MS-SSIM (including MS-SSIM YUV) on any Vulkan-capable GPU (NVIDIA, AMD, Intel, and Apple Silicon via MoltenVK). On NVIDIA GTX 16 / RTX 20+ GPUs where Vulkan is unavailable, VMAF v0.6.1 and VMAF NEG automatically fall back to bundled CUDA code.
- **Score parity:** GPU VMAF agrees with CPU FFmpeg `libvmaf` to within 0.001 per frame (CAMBI is bit-exact; CIEDE2000 and MS-SSIM agree within a few millionths). Saved scores are therefore reused interchangeably between GPU and CPU.
- **PSNR, SSIM, XPSNR, 3-SSIM, and the HDR (PU21) metrics:** Calculated on the GPU with Vulkan as well, with the same scores as on the CPU to within a ten-thousandth.
- **PSNR-HVS-M:** Calculated on the GPU with Vulkan as well, with the same scores as on the CPU to within a few millionths. These scores are more accurate than Netflix's libvmaf, which rounds while it adds up a frame and so reads slightly higher: by up to 0.003 dB at 1080p, 0.02 dB at 4K, and 0.06 dB at 8K in our tests. Scores saved by v3.3 or earlier have that difference, too, and are kept; recalculate them where it matters.
- **On the CPU:** The metrics use SIMD-accelerated code, sharing decoded frames from VMAF's pass whenever possible so videos aren't decoded twice. External FFmpeg is only used as a fallback (except >8-bit XPSNR, which always uses the app's implementation to avoid FFmpeg's width bug).
- **Automatic fallback:** If a GPU calculation fails, crashes, or fails startup self-test, that metric falls back to the CPU automatically (for example, VMAF v1 on videos smaller than ~160 px where SpEED cannot run on GPU).

### SSIMULACRA2, Butteraugli, and CVVDP (Vship)

- **GPU (Vship-fast, default):** Runs on any Vulkan GPU (NVIDIA, AMD, Intel, Apple Silicon) using the app's bundled [Vship-fast](https://github.com/4KVCD/Vship-fast), matching libjxl and reference CVVDP math.
- **Stock Vship alternatives:** In each of these three metrics' own box under **Options > Performance**, you can switch to upstream stock Vship: **Vship Vulkan**, **Vship HIP** (AMD, Windows), or **Vship CUDA** (NVIDIA, Windows) if a Vulkan driver misbehaves. Stock Vship's three backends share saved scores; Vship-fast scores differ slightly and are cached separately.
- **Fallback behavior:** If Vship-fast fails on the GPU, the run retries with stock Vship (marked `[Vship]`, and retried with Vship-fast next time). If GPU scoring is unavailable or fails completely, **SSIMULACRA2** and **Butteraugli** fall back to the app's built-in CPU engines (matching libjxl 0.12.0). Because CPU and GPU convert YUV to RGB differently, their scores are saved apart: a score made on the device you have not chosen is marked `(CPU)` or `(GPU)` and recalculated on the next run. **CVVDP** is GPU-only.

### Single-pass GPU scoring & parallel GPU metrics

- **Single-pass scoring:** On NVIDIA, Intel, and Apple Silicon GPUs, **VMAF**, **SSIMULACRA2**, **Butteraugli**, and **CVVDP** run in a single pass that decodes each video only once (not yet enabled on AMD GPUs), sharing decoded frames with CPU metrics (**PSNR**, **SSIM**, **XPSNR**) whenever possible. If VRAM is tight, heavy metrics automatically split into separate passes; the same happens for scaled 4:2:2/4:4:4 video or sub-second CVVDP ranges.
- **Parallel GPU passes:** Metrics that don't share a pass run side by side when they fit a typical discrete GPU (such as an RTX 3070)—for example, a light metric alongside a heavy one, but not two heavy ones together. Integrated GPUs run one GPU metric at a time (except AMD Radeon 8060S/8065S and Apple Silicon, which share like discrete GPUs).
- **Calculate more GPU metrics at the same time:** Found in **Settings > Metrics > GPU metrics**. Doubles the GPU concurrency budget (for example, running SSIMULACRA2 alongside Butteraugli or CVVDP). Only faster on high-end GPUs with plenty of VRAM; on mid-range GPUs it can reduce speed. Scores are identical either way.

### Selecting a GPU (multi-GPU Windows PCs)

In **Settings > Metrics > GPU metrics > GPU**, choose which GPU runs GPU metrics (or use `--gpu` on the CLI for a single run).

- **Automatic (default)** prefers a discrete GPU. Duplicate GPU names are numbered `#1`, `#2` in Windows order.
- With GPU decoding set to Automatic, the chosen GPU's vendor decoder is tried first.
- If the chosen GPU cannot run a metric, that metric falls back to the CPU rather than spilling onto another GPU—keeping a second GPU free for encoding. Changes take effect on restart.

### VVC, AV2, and raw video streams

- **VVC decoding:** On Windows, **Settings > Metrics > GPU metrics > VVC decoder** selects **CPU** (VVdeC, default) or **GPU** (experimental Vulkan VVC decoder, which frees CPU cores but can be slower than a fast CPU). Both produce identical frames including H.274 film grain. Scaled videos, AFGS1 grain, CUDA VMAF, disabled GPU decode, black-bar detection, and Video Compare always use CPU VVC decoding.
- **AV2 decoding:** Decoded on the CPU using bundled `splot` (FFmpeg and GPUs do not decode AV2). Supports WebM, IVF, and raw OBU (`.obu`) streams at 8-bit and 10-bit, with or without film grain, matching AVM's reference decoder. Raw `.obu` files lack frame-rate metadata, so the GUI prompts for it (CLI requires `--fps`).
- **Raw video streams:** Containerless bitstreams (`.264`, `.265`, `.hevc`, `.266`, `.obu`, `.m2v`, `.m4v`, `.mjpeg`, etc.) are supported directly. Frame rates are read from headers for H.264, HEVC, VVC, AV1, MPEG-1/2/4, Dirac, and AVS2; otherwise the app prompts for the rate (e.g., `24000/1001`). Raw test stream scores are cached under that frame rate (raw references are not cached). Video Compare must decode raw streams from frame 0 when seeking.

---

## Videos of Different Lengths & Frame Sync

Frames are compared strictly by frame index: frame 1,000 of the test video against frame 1,000 of the reference.

### Automatic content alignment

When a test video has a different duration from the reference (at the same constant frame rate), the app automatically checks how they line up by content as soon as the video is added. It searches offsets up to ±30 seconds (skipping black/still frames and checking 25%, 50%, and 75% interior windows with PSNR confirmation to catch mid-video drift).

While checking, **Media info** shows *checking alignment...*. Possible outcomes:

| Outcome | Cell Label | What Happens |
| --- | --- | --- |
| **Lines up from the start** | *lined up: common length* | Same frames from frame 0; one video just runs longer. Sets **Range** to the shared length. |
| **Lines up at an offset** | *lined up: offset* | Test video starts earlier or later by a constant frame count. Sets **Start offset** and common **Range**. |
| **Part of the reference** | *lined up: part of the reference* | Test clips ≤50% of the reference length are searched across the reference's keyframes. Sets reference **Start offset** and clip **Range**. If two scenes match, the row lists both so you can enter the exact **Start offset**. |
| **Different intro or outro** | *lined up: part left out* | Different studio logo, card, or ending in the first/last 10%. Excludes the mismatched section from **Range**. |
| **Another release / master** | *lined up: another release* | Different grading/grain pressing confirmed by a clear PSNR peak across all windows. Scores compare the two masters. |
| **Drift or no match** | *(error message)* | Frames were dropped/added mid-video, or content doesn't match. Excluded from scoring with the reason shown. |
| **Uncertain** | *(prompt on run)* | Only one end matched from frame 0. Clicking **Calculate metrics** offers **Score the common length anyway**. |

Alignment results are cached (~3 KB per pair) and shared with the CLI. For codecs that cannot seek cleanly by frame number (VP9, MPEG-2, VC-1, AV1, or grain-synthesized video), alignment decodes from the start—controlled by **Settings > Storage > Extra video scans > Allow full-file decode for alignment** (on by default). You can disable auto-alignment entirely under **Settings > Storage > Extra video scans > Align test videos to the reference by content**. Raw streams with a known frame rate can be aligned by content. VML reads them from the beginning and matches pictures by frame number.

### Manual Start offset (frame or time offset)

In **Options > Video > Start offset**, you can set a starting offset for either the reference or test video:

- **In frames** (integer, e.g. `36`): Skips that many frames at the start of that video before pairing (with a test offset of `36`, test frame 36 pairs with reference frame 0). Frame numbers in graphs, scores, and Video Compare always stay on the reference timeline. Manual frame offsets bypass auto-alignment.
- **As a time** (with `:` or `.`, e.g. `8:00` or `480.5`): Tells the app roughly where the clip starts so it searches ±30 seconds around that timestamp, even if auto-alignment is disabled.

Changing the reference video clears frame offsets and auto-detected ranges (typed ranges and time offsets are kept and re-checked).

### Frame-sync warnings (`⚠`)

Even when two videos have the same duration, a few dropped or duplicated frames (common when re-encoding a Blu-ray remux with timing gaps using CFR instead of VFR) cause every subsequent frame to pair with the wrong reference frame.

- If fewer frames were compared than expected for the video's duration, the app checks container frame counts (present in MP4 and mkvmerge MKVs; absent in FFmpeg/HandBrake MKVs).
- **Confirmed mismatch or unreadable frames:** A **⚠** appears next to the video name with both counts in the tooltip. If undecodable frames caused a mismatch in a container with stored counts, the run is rejected before saving.
- **Unknown container count:** The **⚠** warns that the video *may* be out of sync. Enable **Settings > Storage > Extra video scans > Confirm "may be out of sync" warnings by counting frames** (or CLI `--frame-counts on`) and recalculate to scan the full stream and confirm. Off by default because scanning a feature film over a network share can take several minutes.

---

## Metric Graphs

The **Metric Graphs** tab plots per-frame scores for every scored video in the **Videos** tab, plus any imported `.metrics.json` run files or comparisons opened from **Saved Results**.

- **Metric pills:** Select which metric to plot at the top of the tab. Click a metric's mean column in the statistics table to view detailed statistics (Median, StDev, Min, Max, Worst 10% / 5% / 1% / 0.1%, and band percentages).
- **Show / hide lines:** Tick or untick rows in the statistics table. Imported or Saved Results lines show a circled **✕** to remove them.
- **Difference mode:** When exactly two videos are visible, enable **Difference** to plot `first − second` frame by frame in a dedicated lower band. Right-click the graph to export **Difference as CSV...** (`<first>_minus_<second>.csv`).
- **Range highlighting:** Enter start/end values in **Highlight range from frame / to frame** or **from time / to time**, or hold **Shift** and drag across the graph. The shaded region updates the statistics table and exported PNG to cover only those frames (CVVDP's whole-video column shows `—`; its graph stats cover whole seconds). CSV exports always include every frame. Click **Clear range** to reset.
- **Navigation & Video Compare:** Use **Go to frame** or **Go to time** to jump directly to a point. Right-click anywhere on the graph and choose **Show frame N in Video Compare** to inspect that exact frame visually.
- **Custom line colors & styles:** Click any video's color swatch in the table (or in Bitrate Viewer) to assign a custom color or dash style (solid, dashed, dotted, dash-dot, long dash), or reset with **Reset to default**. Choices are remembered per file on this PC.
- **Saving:** Click **Save statistics** or **Save graph** at the top right of each card for one-click export, or use the arrow / right-click menu for Save dialogs (**Statistics as JSON/CSV...**, **Graph as PNG...**, which lets you set a custom chart title).

---

## Worst Frames & Weak Segments

The **Worst Frames** tab helps you locate encoding breakdowns without scrubbing through an entire video.

- **Video list (left):** Lists every scored video with its weak-segment count and worst score on the active metric so the weakest encode stands out immediately.
- **Conditions (bottom left):** Configure one or more threshold rules, choose whether **any** or **every** condition must hold, set the **shortest segment** length, and set the **gap to join** nearby segments. Each condition shows how many frames trigger it and how many qualify for final segments (explaining excluded short runs or unmet co-conditions).
- **Graph & tables (right):** The graph shades weak segments and dots the worst frames (click the **ⓘ** next to **Save graph** for the legend). Below it sit two sortable tables:
  - **Worst frames:** The single worst frame of each of the top 10, 25, 50, or **Custom...** (up to 999) dips. Frames within 1 second of a worse frame belong to the same dip. Hover any row for all metric scores on that frame.
  - **Weak segments:** Contiguous frame stretches matching your conditions. When using multiple conditions with **any condition holds**, the **Weak by** column shows which rules triggered each segment.
- **Inspecting frames:** Hover the graph to inspect any frame in the **Details** box (snaps gently to nearby worst-frame dots). Click a table row to highlight it on the graph; double-click or press **Enter** to jump straight to that frame (or segment's worst frame) in **Video Compare**. If a range is highlighted in Metric Graphs, Worst Frames limits its analysis to that range.
- **Saving:** Use **Save graph**, **Save frames**, or **Save segments** for one-click saves, or their arrows / right-click menus for CSV/JSON dialogs (including **All videos' weak segments as JSON or CSV...**).

### Weak segment profiles & built-in presets

Manage reusable rule sets in **Settings > Weak segments** (or switch on the fly in Worst Frames using **Profile** and **From preset**, then click **Save to profile** or **Save as new profile**). Profile names cannot contain commas (used as separators in CLI `--segments`).

| Preset (`KEY`) | Conditions | Min Frames | Join Gap | Best For |
| --- | --- | --- | --- | --- |
| **Animation** (`animation`) | VMAF < 93, SSIMULACRA2 < 75 | 3 | 6 | Flat colors and sharp lines where banding and line damage stand out |
| **CGI** (`cgi`) | VMAF < 92, SSIMULACRA2 < 70 | 3 | 6 | Clean rendered detail and smooth gradients |
| **Grain-free digital** (`digital`) | VMAF < 90, SSIMULACRA2 < 65 | 3 | 6 | Clean live action; standard high-quality thresholds |
| **Grainy film** (`grainy-film`) | VMAF < 85, SSIMULACRA2 < 55 | 6 | 12 | Film grain naturally lowers scores; avoids flagging grain alone |
| **HDR** (`hdr`) | CVVDP < 9 JOD | 1 | 24 | Display-aware HDR evaluation (requires CVVDP scores) |
| **Low-bitrate preview** (`preview`) | VMAF < 70, SSIMULACRA2 < 40 | 12 | 24 | Severe breakdowns only, for heavily compressed previews |

Use **Export/Import** next to the profile selector to share profiles as JSON independently of other settings.

### Exporting weak segments

Weak segment exports follow the active profile (or the Worst Frames tab's current rules). Conditions referencing metrics a video doesn't have are ignored and recorded under `left_out` in JSON. If a profile has no matching conditions (such as the empty `Default` profile), the export falls back to the active metric's default lower-band threshold (e.g., `vmaf<85` or `psnr<35`). JSON exports include per-segment `weak_by`, `condition_frames`, and per-video `segment_count`, `weak_frames`, `weak_seconds`, `weak_percent`, and `condition_counts`.

---

## Video Compare

Load a reference and one or more encodes, then open **Video Compare**—calculating metrics first is optional. Video Compare is an instant A/B switching viewer (not a split side-by-side player) supporting both still inspection and real-time playback.

### Core controls

- **Compare source vs. encode:** Hold **S** (or middle mouse button) to view the reference; release to return to the encode.
- **Switch encodes & step:** **Left/Right** (or mouse Back/Forward) switches encodes; **Space** toggles playback; **,** and **.** (or mouse wheel) step backward and forward one frame.
- **Zoom & pan:** Use **Zoom** (or **Ctrl+Wheel** / double-click to toggle fit vs. 100% pixel-for-pixel) and drag to pan when zoomed. All keys and mouse actions can be customized in **Settings > Shortcuts** (note: assigning single-click to Play/Pause disables double-click zoom).
- **Step through worst frames or weak segments:** For scored videos, pick a metric via the **Metric** pills under the timeline, toggle between **Worst frames** and **Weak segments** (shortcut **W**), and use **Previous worst** / **Next worst** to jump directly to problem areas. Opening from the Worst Frames tab preserves that tab's sort order and highlighted range.
- **Loop around frame:** Tick **Loop around frame N** to repeatedly play a window around the target frame (default ±1 second, configurable in seconds or frames).
- **Film grain & HDR:** Videos with film grain synthesis (VVC H.274, AV1, AFGS1) render with or without grain to match how they were scored. HDR10 and HLG display natively in HDR when Windows HDR is enabled or on a Mac HDR display, and tone-map to SDR otherwise.
- **Crop & focus notes:** Crop geometry is most reliable after a completed analysis (check the preview status if auto-crop has not run yet). Keyboard shortcuts depend on focus—editing a text field consumes keys normally.
- **Advanced info:** Displays exact decode, presentation, and audio setup details with a **Copy** button for bug reports.

### Saving stills

Click **Save stills** (top right) to save the current reference and test frames as two PNGs in your Export folder—cropped and scaled as compared, with HDR tone-mapped to SDR, named `<video> - frame <N> - <time> - <side>.png`.

Use the arrow or right-click menu on **Save stills** for:
- **Frame pair as PNG...** — Choose the destination folder.
- **Frame pair at native resolution...** — Crops black bars as compared without scaling one video to the other's resolution.
- **Frame pairs at times...** — Batch-export frame pairs at a list of reference timestamps (typed or loaded from a text file), either as compared or at native resolution. Click **Stop** anytime to keep pairs already saved.

---

## Bitrate Viewer

Add files directly in **Bitrate Viewer**, or inspect files already loaded from a metric run.

- **Three views:** Packet/frame size, 1-second bitrate, and GOP-based bitrate. Counts the first video stream only (excluding audio, subtitles, and container overhead). Overall bitrate = `video packet bytes × 8 / measured duration`.
- **Difference mode:** With two videos shown, plots `first − second` in a lower band (frame by frame in Frame view; time-aligned in 1-second and GOP views).
- **Range & navigation:** **Go to frame**, **Go to time**, and **Shift+drag** range selection update the summary table to show stats for the selected range only.
- **Exports & caching:** Use **Save graph** (or its arrow / right-click menu) to save PNG graphs or export frame/second/GOP data as JSON (`<video>_bitrate.json`) or CSV (`<video>_bitrate_frames.csv`, `_seconds.csv`, `_gops.csv`). Whole-stream bitrate stats are also embedded in results exports (`bitrate.*`). Bitrate scans are cached by file content, size, and modification time so previously scanned files load instantly.

---

## BD-Rate

The **BD-Rate** tab computes Bjontegaard Delta Rate—how much bitrate a test encoder saves (`−`, green) or costs (`+`, red) relative to an anchor at the same quality—per sequence and per metric, with overall mean and median.

- **Adding data:** Populate **Anchor** and **Test** with **Add videos...** (uses scored videos from the current session, grouped by reference filename) or **Import CSV/JSON...** (reads CLI `compare --scores-csv`, `compare --json`, or `.metrics.json` files). Give each side an encoder label.
- **Partial-video bitrates:** Videos scored over a range or test lead are rated using that scored segment's packet bitrate rather than the whole-file bitrate.
- **Grouping & curves:** Use **Group by** to add per-group means and medians for any extra CSV column (such as `class`). Click any sequence row to plot its log-bitrate RD curves with the overlapping quality range shaded.
- **Exporting:** Use **Copy as markdown** for GitHub/forum tables, **Save table** (JSON/CSV), or **Save chart** (PNG). Calculations match `VideoMetricsLab-cli bdrate`.

---

## Saving, Exporting & Saved Results

### Quick saves vs. Export panel

VideoMetricsLab provides two saving workflows, with non-intrusive status confirmation at the right end of the bottom status bar (`Saved 2 files · Open folder` or `Not saved: ... · Details`):

1. **Card quick saves (one click):** Every table, list, and graph card has a save button in its top-right corner (**Save results**, **Save graph**, **Save statistics**, **Save frames**, **Save segments**, **Save table**, **Save chart**). Clicking saves immediately to **Settings > Storage > Export folder** (defaults to Documents) using the formats ticked in **Settings > Storage > Quick saves** (JSON and/or CSV; graphs are always PNG), never overwriting existing files. Use the button's arrow or right-click for Save dialogs and extra formats (such as **Graphs as ZIP...** or **Run file (.metrics.json)...**).
2. **Export panel (batch export):** Click **Export** at the far right of the tab bar to export selected or all scored videos together. Its checkboxes sync directly with **Settings > Storage > Exports include**:
   - **Results:** Summary scores, statistics, run metadata, and hardware/decoder provenance (`<video> - results.json` / `.csv`; see [RESULTS_JSON.md](RESULTS_JSON.md)).
   - **Per-frame scores:** Full per-frame tables (`<video> - frames.json` / `.csv`; off by default because long videos produce large files).
   - **Graphs:** Per-video metric and bitrate PNGs plus combined `All test videos - <metric>.png` graphs.
   - **Worst frames:** Top dips per metric (`<video> - worst frames.json` / `.csv`).
   - **Weak segments:** Per-video or combined weak-segment reports using the selected profile/preset.
   - **Format & packaging:** Choose **JSON**, **CSV**, or both, packaged as a **ZIP archive** or **Individual files**.
3. **Auto-export after each run:** Enable **Settings > Storage > After each run > Export for each video** to automatically save everything ticked in **Exports include** next to each test video or in your Export folder as each video finishes.

### The Saved Results tab

Every completed comparison is cached automatically under **Settings > Saved Results > Folder** (default `~/.videometricslab/`) and indexed in `saved_results.sqlite` for instant browsing.

- **Browse & filter:** Lists saved comparisons newest first with test video, reference, date, metrics, and disk size. Use **Filter** to narrow by filename or folder. Drag column dividers to resize or right-click column headers to show/hide columns (**Reset column widths** restores defaults). Missing references appear in italics as `*name* (not found)`.
- **Open & export:** Double-click a row (or click **Open in Metric Graphs**) to plot saved scores without reloading the videos. Use **Save results** or right-click to export JSON/CSV results, per-frame scores, Graphs as ZIP, weak segments, or `.metrics.json` run files.
- **Score cards & multiple scores:** The left **Saved scores** column shows large score cards (3 per row) with CPU/GPU tags. Click the circled **i** button for full statistics and provenance columns (configured in **Settings > Saved Results**). When a metric has multiple saved scores (e.g., different CVVDP displays or CPU vs. GPU), **Settings > Saved Results > Use** controls which one is active (default: **Match Videos tab settings**), or you can pick one manually. Out-of-date scores are marked and excluded from exports.
- **Reports (Health Report & Report Card):** Click **Reports...** to scan all listed comparisons in the background without modifying anything:
  - **Health Report:** Shows format version, older/out-of-date metrics that would recalculate, file status (**Here**, **Stale**, **Gone**, **Lost**), duplicates, build/engine versions, partial ranges, and estimated **Time to rescore** (based on this PC's measured `speeds.json` history—never guessed for untimed metrics).
  - **Report Card:** Summarizes scores, VMAF worst 1%, weak segments, range, missing metrics against **Expected metrics**, and estimated **Time to fill**.
  - Export either or both reports as JSON (`saved-audit-1`) or CSV.
- **Deleting & rebuilding:** Use **Delete...** (in Saved Results or **Settings > Saved Results**, supporting all results, older than *N* days, or a date range). Before deleting, the dialog warns how many comparisons have missing references and cannot be recalculated. Active run entries are locked from deletion. If an older app version modified the cache folder, run **Settings > Saved Results > Rebuild index**.

### Content-based cache identity & remux recognition

Saved scores follow files by content rather than filename or folder:

- **Moves, renames, and copies:** Recognized via file size, sampled bytes across the file, and modification time (within 2 seconds to accommodate FAT/exFAT/zip timestamps). Note that FAT drives shift timestamps during daylight saving changes, which triggers recalculation. **Relocate files...** verifies files at their new path using the same check before rewriting stored paths.
- **Remux recognition (opt-in):** Enable **Settings > Storage > Extra video scans > Recognize scored test videos even after they're remuxed** (CLI `--test-remuxes on`) to keep saved scores when a raw stream or video is remuxed into another container (MKV ↔ MP4, adding audio, editing title tags) without re-encoding or changing color tags. This hashes the full coded video stream once in the background after saving (pauses during active runs; ~45 s for a 4 GB file over a network share).
- **Profile folder:** Settings and default cache live in `~/.videometricslab/` (override with `VML_HOME`). If `settings.json` becomes corrupted, the app preserves it as `settings.json.unreadable` and resets to defaults. Right-click **Recalculate selected metrics** clears matching cached entries before running.

> **Privacy note:** Exported result files may contain absolute file paths, filenames, and your CPU/GPU hardware details. Review them before sharing publicly.

---

## Settings, Appearance & Notifications

**Settings** is organized into sub-tabs: **General**, **Appearance**, **Metrics**, **Weak segments**, **Saved Results**, **Storage**, **Notifications**, and **Shortcuts**. During an active run, Settings remains open, though FFmpeg folder, cache folder, and cache deletion stay locked until the run finishes.

### General & Window

- **Window state:** **Remember last window position** and **Remember last window size** (both on by default); **Remember last open reference and test videos** (off by default); **Synchronize metric focus across tabs** (on by default, keeping Metric Graphs, Worst Frames, and Video Compare on the same active metric).
- **Video names:** Controls how long filenames are shortened in Metric Graphs, Video Compare, and Worst Frames:
  - **Unique part only (default):** Trims common prefixes/suffixes at word boundaries (e.g., `…CRF 20`, `…CRF 22`).
  - **First and last characters:** Keeps the start and end with `…` in the middle.
  - **Whole names:** Always displays full filenames (tooltips, exports, and Video Compare's dropdown always show full names).
- **Import / Export settings:** Under **Settings > General > Settings file**, export your configuration as **Portable** (omits machine-specific paths, FFmpeg location, chosen GPU, window geometry, and last open videos) or **Full** (keeps those for machines sharing storage). Neither format ever exports notification keys, webhooks, tokens, or active notification services. Both include custom keyboard/mouse shortcuts and weak segment profiles (importing prompts to **Replace**, **Keep both**, or **Skip** conflicting profile names, then restarts the app).

### Appearance, Themes & Title Bar

- **Theme & Accent:** Choose **Same as Windows**, **Light**, or **Dark**, with system accent, 6 built-in accents, or any custom `#RRGGBB` color. Windows High Contrast themes automatically override custom colors.
- **Built-in looks:** Pick separate looks for Light and Dark modes (switched automatically when set to **Same as Windows**):
  - *Light looks:* **Light** (default VML Modern), **Dim** (lower glare), **Paper** (warm unbleached tone), **Desert** (warm cream with burnt-orange accent).
  - *Dark looks:* **Dark** (default VML Modern), **Mocha** (dark chocolate & amber), **Joker** (plum purple & vivid green), **Nitrate** (sepia film noir & gold), **Phosphor** (high-contrast noir & bright cream).
- **Readout:** Configure Metric Graphs' floating hover panel (**Every metric** or **Chosen metric**, corner placement, optional **Move away from mouse cursor**, and text color). Exported PNGs never include the readout.
- **Graph palette & Exported graphs:** Choose **Standard** (10 colors) or **Color-blind safe** (Okabe–Ito 7 colors) palettes and line width (**Thin**, **Medium**, **Thick**). **Settings > Storage > Exported graphs** sets Light, Dark, window-matched, or custom background/text colors for all exported PNGs.
- **Title bar controls (Windows):** Custom themed title bar with three quick buttons (placed at the right of the tab bar on macOS and in Windows Contrast themes):
  - **Progress:** Shows **Ready**, active run progress bar, **Paused**, **Finished**, **Finished · N failed**, or **Canceled**. Hover for per-video details; click to jump to **Videos**.
  - **Theme:** Quick switcher for Theme, Light look, and Dark look.
  - **Update badge:** Appears when a newer release exists—standard **Update to ...**, yellow **Update recommended** (>3 releases behind), or red **Important update** (critical bug-fix release for your version). Yellow and red notices auto-open once with a summary of what you missed.
- **Language:** Changing the interface language offers **Restart now** (reopening videos if enabled) or **Later**.

### Notifications

Configure **Settings > Notifications** to get alerted when long runs finish (also used by CLI `--notify`).

- **Triggers:** Choose which outcomes notify (finished, finished with failures, canceled) and a minimum run duration in minutes so short checks stay silent.
- **Supported services:**
  - **Pushover:** User key, application token, and priority.
  - **Discord:** Channel webhook URL (color-coded by outcome, up to 25 video fields), optional **Mention** (`<@&roleID>`, `<@userID>`, `@here`, `@everyone`), and silent-message option.
  - **Gotify:** Server URL, app token, and priority (0–10).
  - **ntfy:** Server URL (`https://ntfy.sh` or self-hosted), unguessable topic name (stored like a key), optional access token, and priority.
  - **Pushbullet:** Access token and optional target device `iden`.
  - **Slack:** Incoming webhook URL (sent as plain text).
  - **Telegram:** Bot token (from `@BotFather`), chat ID or `@channel`, and silent option.
  - **Webhook:** Any HTTP/HTTPS `POST` endpoint (Home Assistant, n8n, custom scripts) with optional custom header (e.g., `Authorization: Bearer ...`). Sends JSON:

```json
{
  "event": "run_ended",
  "app": "VideoMetricsLab 3.2",
  "outcome": "finished_with_failures",
  "outcome_text": "Finished with failures",
  "title": "...",
  "message": "...",
  "finished_at": "2026-12-17T12:00:00Z",
  "duration_seconds": 3725,
  "reference": "reference.mkv",
  "videos": [
    {
      "name": "encode.mkv",
      "result": "Scored",
      "scored": true,
      "frames": 1440,
      "metrics": {
        "vmaf": {
          "mean": 95.21, "min": 80.1, "max": 99.0, "median": 95.2,
          "worst_10": 90.1, "worst_5": 88.9, "worst_1": 88.2, "worst_0_1": 84.0
        }
      }
    }
  ]
}
```

- **Message templates:** Customize title, body, and per-video lines with fields (`{outcome}`, `{duration}`, `{reference}`, `{finished}`, `{app}`, `{video_count}`, `{scored_count}`, `{failed_count}`, `{videos}`, `{name}`, `{status}`, `{frames}`, `{scores}`, `{scores.min}`, `{vmaf}`, `{vmaf.worst_1}`, etc.) or start from **Status only** (no filenames/scores leave the PC), **Standard**, or **Detailed** presets. Click **Send test** to verify immediately.
- **Credential security:** On Windows, keys/webhooks are encrypted for your user account via DPAPI by default (**Encrypted for this Windows user**; not portable across PCs). Optional plain-text storage in `settings.json` is available (currently default on macOS/Linux). Keys are never written to logs, and notification failures never interrupt a run.

---

## Keyboard & Mouse Shortcuts

Press **F1** anytime to view active shortcuts for the current tab (toggle **Show all tabs** to see everything). Customize bindings in **Settings > Shortcuts** (double-click or press **Enter**/**F2** on a shortcut, then press the new key; **Delete**/**Backspace** clears it; **Esc** cancels). Uncheck **Enable keyboard shortcuts** to disable global shortcuts while keeping graph and Video Compare controls active. On macOS, **Ctrl** maps to **Command** (except **Control+Tab**).

| Context | Default Shortcut | Action |
| --- | --- | --- |
| **Global** | `F1` | Show shortcut cheatsheet |
| **Global** | `Ctrl+Tab` / `Ctrl+Shift+Tab` | Next / previous main tab |
| **Global** | `Ctrl+PgDn` / `Ctrl+PgUp` | Next / previous sub-tab or metric pill |
| **Graphs** | `Left` / `Right` (`Shift` for ×10) | Move frame cursor (`Home`/`End` first/last, `PgUp`/`PgDn` page) |
| **Graphs** | `+` / `-` / `0` / `Esc` | Zoom in / out / reset view / hide cursor |
| **Graphs (mouse)** | Wheel / Drag / `Shift+Drag` / Double-click | Zoom / pan / highlight range / reset view |
| **Worst Frames** | `Enter` or Double-click | Open selected frame or segment in Video Compare |
| **Video Compare** | `S` (hold) / `Space` / `,` `.` / `Left` `Right` / `W` | Show source / Play-pause / Step frame / Switch encode / Toggle Worst frames vs. Weak segments |
| **Save buttons** | `Alt+Down` / Right-click / Menu key | Open extra export formats and Save dialog |

---

## Command Line

`VideoMetricsLab-cli.exe` (Windows, next to `VideoMetricsLab.exe`) and `VideoMetricsLab.app/Contents/MacOS/VideoMetricsLab-cli` (macOS) provide full headless automation using the same engine, settings, and score cache as the GUI:

```powershell
# Compare encodes with default settings
.\VideoMetricsLab-cli.exe compare reference.mkv encode1.mkv encode2.mkv

# Run specific metrics with JSON output and quality gate
.\VideoMetricsLab-cli.exe compare reference.mkv encodes\*.mkv -m vmaf,ssimulacra2 --require "vmaf>=95" --json results.json

# Check active devices and decoders
.\VideoMetricsLab-cli.exe devices
```

For all subcommands (`compare`, `bitrate`, `bdrate`, `saved`, `report`, `align`, `stills`, `inspect`, `target`, `diff`, `settings`, `devices`, `describe`), options, JSONL progress events, and exit codes, see the **[Command-Line Reference](CLI.md)**.

<details>
<summary>Complete CLI exit codes reference</summary>

Before each command's own precedence order, every command checks in this order:
invalid CLI syntax or arguments (2: unknown option, bad value, or conflicting options), then an unreadable --settings file (4), then an output path colliding with an input or another output (2).

| Command | Code | When |
| --- | --- | --- |
| `compare` | 0 | all videos completed every applicable metric |
| `compare` | 1 | a video or metric failed, or an output file could not be written |
| `compare` | 2 | invalid CLI arguments, unusable FFmpeg, or unwritable --log-file (nothing compared) |
| `compare` | 3 | quality gate failed (a video missed a --require threshold or triggered --fail-on-segments) |
| `compare` | 4 | unreadable input: reference, test video, empty glob (other videos still run), --batch, --list, or --settings file |
| `compare` | 124 | canceled by --timeout or stopped by --video-timeout |
| `compare` | 130 | canceled by Ctrl+C, Ctrl+Break, console close, or stdin EOF (--cancel-on-stdin-eof) |
| `devices` | 0 | reported active devices and metric routing |
| `devices` | 1 | JSON output could not be written |
| `devices` | 2 | invalid CLI arguments or unusable FFmpeg (detected devices are still printed) |
| `devices` | 4 | the --settings file could not be read |
| `devices` | 130 | canceled by Ctrl+C |
| `bitrate` | 0 | all videos analyzed |
| `bitrate` | 1 | output file could not be written |
| `bitrate` | 2 | invalid CLI arguments, unusable ffprobe, --difference without two videos, or raw stream without --fps |
| `bitrate` | 4 | unreadable video (empty glob, raw YUV with no packets, or FFmpeg read error; others still run), or the --settings file could not be read |
| `bitrate` | 130 | canceled by Ctrl+C |
| `bdrate` | 0 | both files read (metrics present in only one file show n/a) |
| `bdrate` | 1 | results could not be written |
| `bdrate` | 2 | invalid CLI arguments or missing --group-by column in anchor file |
| `bdrate` | 4 | unreadable file, no metric scores found, or no shared sequences |
| `saved` | 0 | completed successfully |
| `saved` | 1 | output write error; show: unreadable cache or unusable FFmpeg for --stills; delete: deletion failed; rebuild: index build failed; relocate: no paths rewritten (or none would be in --dry-run) or rewrite failed |
| `saved` | 2 | invalid CLI arguments, ambiguous/too-short delete ID (nothing deleted), invalid show item, or bad --segments |
| `saved` | 4 | no matching saved comparison (other items still run); relocate: no paths under FROM; or the --settings file could not be read |
| `report` | 0 | all run files reported |
| `report` | 1 | output write error or unusable FFmpeg for --stills |
| `report` | 2 | invalid CLI arguments or bad --segments |
| `report` | 4 | empty glob, unreadable run file, or the --settings file could not be read |
| `target` | 0 | all sequences answered (interpolated or extrapolated) |
| `target` | 1 | one or more sequences had no answer, or results could not be written |
| `target` | 2 | invalid CLI arguments or missing --by column |
| `target` | 4 | unreadable file, no scores for the metric, or no encodes for --sequence |
| `diff` | 0 | runs compared |
| `diff` | 1 | results could not be written |
| `diff` | 2 | invalid CLI arguments or bad --segments |
| `diff` | 4 | unreadable run, or the --settings file could not be read |
| `align` | 0 | videos align (from frame 0 or at an offset) |
| `align` | 1 | drift, uncertain, no match, non-alignable pair (e.g., unknown frame rate), check failed, or JSON write error |
| `align` | 2 | invalid CLI arguments or unusable FFmpeg |
| `align` | 4 | unreadable video, or the --settings file could not be read |
| `align` | 130 | canceled by Ctrl+C |
| `stills` | 0 | all frame pairs saved |
| `stills` | 1 | save failed (earlier pairs kept), output folder creation failed, or videos are not comparable / do not align |
| `stills` | 2 | invalid timestamp, out-of-range time, unreadable --at-file, leads leaving zero frames, or unusable FFmpeg (no pairs saved) |
| `stills` | 4 | unreadable video, or the --settings file could not be read |
| `stills` | 130 | canceled by Ctrl+C |
| `inspect` | 0 | all videos inspected |
| `inspect` | 1 | output could not be written |
| `inspect` | 2 | invalid CLI arguments or unusable FFmpeg |
| `inspect` | 4 | unreadable video (others still run), or the --settings file could not be read |
| `inspect` | 130 | canceled by Ctrl+C |
| `describe` | 0 | specification printed or written |
| `describe` | 1 | JSON output could not be written |
| `describe` | 2 | invalid CLI arguments |
| `settings` | 0 | completed successfully |
| `settings` | 1 | output write error; import: settings could not be saved |
| `settings` | 2 | invalid CLI arguments (incompatible option, extra FILE, import with --no-settings) or profile conflict without --on-conflict (nothing imported) |
| `settings` | 4 | unreadable import FILE, unknown profile NAME, or the --settings file could not be read |
| `metrics` | 0 | text printed |
| `metrics` | 1 | output could not be written |
| `metrics` | 2 | invalid CLI arguments |
| `completion` | 0 | text printed |
| `completion` | 1 | output could not be written |
| `completion` | 2 | invalid CLI arguments |

| Command | Where more than one applies |
| --- | --- |
| `compare` | 130, then 124, 4, 1, 3 |
| `devices` | 1, then 2 |
| `bitrate` | 2 (raw stream without --fps, detected after reading), then 4, then 1 |
| `bdrate` | 4, then 2, then 1 |
| `saved` | 2, then 4, then 1 (4 if no item could be read) |
| `report` | 2, then 4, then 1 (4 if no run file could be read) |
| `target` | first error encountered: unreadable file or missing metric (4), missing --by column (2), missing --sequence (4), then 1 |
| `diff` | 4, then 2, then 1 |
| `align` | first error encountered: FFmpeg (2), unreadable video (4), then 1 |
| `stills` | first error encountered: timestamps (2), output folder (1), FFmpeg (2), unreadable video (4), out-of-range time or leads (2), save error (1) |
| `inspect` | 4, then 1 |
| `settings` | 4, then 1 |

</details>

---

Need help with missing FFmpeg filters, unexpected scores, or playback issues? See **[Troubleshooting](TROUBLESHOOTING.md)** and **[Known Limitations](KNOWN_ISSUES.md)**.

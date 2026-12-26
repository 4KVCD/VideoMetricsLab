# Troubleshooting

Quick fixes for common setup, scoring, playback, and crash issues, followed by diagnostic environment variables for narrowing down bugs.

## Contents

- [FFmpeg not found or filters missing](#ffmpeg-not-found-or-filters-missing)
- [Windows SmartScreen or macOS Gatekeeper warning](#windows-smartscreen-or-macos-gatekeeper-warning)
- [Saved results do not reappear](#saved-results-do-not-reappear)
- [Scores much lower than expected on a cropped encode](#scores-much-lower-than-expected-on-a-cropped-encode)
- [Out-of-sync frame warnings](#out-of-sync-frame-warnings)
- [GPU metrics falling back to CPU or stock Vship](#gpu-metrics-falling-back-to-cpu-or-stock-vship)
- [Slow or incorrect playback in Video Compare](#slow-or-incorrect-playback-in-video-compare)
- [Crash or hang](#crash-or-hang)
- [Packaged build self-test](#packaged-build-self-test)
- [Switches for narrowing a problem down](#switches-for-narrowing-a-problem-down)

---

## FFmpeg not found or filters missing

Point VideoMetricsLab to your FFmpeg folder in **Settings > General**, or place a full FFmpeg 9+ build (`ffmpeg` and `ffprobe`) on `PATH`. Verify the exact binaries being used:

```powershell
# Windows (PowerShell)
ffmpeg -version
ffprobe -version
ffmpeg -filters | Select-String 'libvmaf|xpsnr'
```

```bash
# macOS
ffmpeg -filters | grep -E 'libvmaf|xpsnr|zscale'
brew install ffmpeg-full
```

- A version number alone does not guarantee `libvmaf`, `xpsnr`, or `zscale` (needed on macOS to tone-map HDR to SDR) were compiled in.
- Restart VideoMetricsLab after changing `PATH`.

## Windows SmartScreen or macOS Gatekeeper warning

Release binaries are currently unsigned (Windows) and unnotarized (macOS), so the OS may warn on first launch:

- **Windows:** Click **More info → Run anyway** only after verifying the download came from the official GitHub Releases page (and optionally checking its SHA-256).
- **macOS:** Right-click `VideoMetricsLab.app` → **Open**, or allow it under **System Settings > Privacy & Security**.

## Saved results do not reappear

- Check **Settings > Saved Results > Folder** and verify the original file paths and calculation settings match.
- Moving, renaming, or copying a file preserves saved scores only if the file's size, sampled bytes, and modification time match (within 2 seconds). Remuxed files require **Settings > Storage > Extra video scans > Recognize scored test videos even after they're remuxed** to have been enabled when originally saved.
- Different metric selections load as partial results—run **Calculate metrics** to fill only the missing metrics.
- **Do not delete the cache** to troubleshoot a cache miss. Back up `~/.videometricslab/` first, or test loading an exported `.metrics.json` run file.

## Scores much lower than expected on a cropped encode

If an encode was cropped to the active picture size but shifted by a few rows or columns (e.g., `crop=1920:804:0:130` when the picture actually starts at row 138), it retains black-bar lines on one edge and loses picture lines on the opposite edge.

- Under **Black bars: Auto** or **Source only**, VideoMetricsLab automatically detects the shift, compares only the overlapping picture area, and marks the **Scaling** cell **Crop shifted** with a warning icon (CLI note: `shifted_crop`). Hover the cell to see the pixel shift per side.
- Missing picture lines cannot be scored; re-encode with the exact crop coordinates to preserve them.
- If the sampled scenes (25%, 50%, 75%) are too dark or flat for automatic shift detection, enter exact crops manually under **Black bars > Manual** (CLI `--source-crop`, `--test-crop`).

## Out-of-sync frame warnings

Frames are paired strictly by frame index (`N` vs. `N`). If an encode dropped or duplicated frames (common when re-encoding a Blu-ray remux with timing gaps using CFR instead of VFR), all subsequent frames compare against the wrong reference frame.

- Hover the **⚠** icon next to the video name to see the stored frame counts.
- If the container doesn't store frame counts (common with FFmpeg/HandBrake MKVs), enable **Settings > Storage > Extra video scans > Confirm "may be out of sync" warnings by counting frames** (or CLI `--frame-counts on`) and recalculate to verify.

## GPU metrics falling back to CPU or stock Vship

- Hover the test video name in the **Videos** tab under **Backup method used** (or check CLI `notes` / **Settings > Copy log**) to see why a fallback occurred.
- Update your GPU driver and re-run. If a Vulkan driver is unstable for SSIMULACRA2/Butteraugli/CVVDP, choose **Vship CUDA** (NVIDIA) or **Vship HIP** (AMD) in that metric's box under **Options > Performance** (with **Calculate metrics on** set to **Custom**).
- Avoid running GPU scoring while another program heavily saturates the GPU—saturated hardware decoders can output silent corruption on some drivers.

## Slow or incorrect playback in Video Compare

- Open **Advanced info** in Video Compare to check whether native GPU presentation or FFmpeg fallback is active, and verify codec, bit depth, HDR metadata, and hardware decode status. Software decoding on one stream does not force software decoding on others.
- Test one encode first before adding multiple encodes.
- For washed-out HDR colors, verify Windows HDR mode is enabled (or that macOS playback status reports **HDR display**) and check the selected HDR preview mode. Do not rely on screenshots alone to judge HDR output.
- Use a short, shareable clip to investigate sync or frame-mismatch issues.

## Crash or hang

1. Copy the application log via **Settings > Copy log** and note the exact steps, OS version, FFmpeg version, GPU driver version, and app release/commit.
2. Check **Event Viewer → Windows Logs → Application** (Windows) or **Console → Crash Reports** (macOS) for the faulting module.
3. From source, build the Debug preset (`cmake --build --preset windows-debug` or `macos-debug`) to enable bounds and iterator checks.
4. Redact personal file paths before posting, and check [Known Limitations](KNOWN_ISSUES.md) before opening a bug report.

## Packaged build self-test

Run a quick availability check on bundled libraries, decoders, and FFmpeg:

```powershell
# Windows
.\VideoMetricsLab.exe --self-test

# macOS
VideoMetricsLab.app/Contents/MacOS/VideoMetricsLab --self-test
```

Pass `--quiet` to suppress the dialog and use the exit code instead. The report is written to `~/.videometricslab/self-test.txt`. Self-test checks component availability, not HDR visual appearance, frame lock, or runtime speed.

---

## Switches for narrowing a problem down

Set these environment variables before launching the GUI or `VideoMetricsLab-cli` to isolate a subsystem. None are persisted to settings. Always pair with `--no-cache` or an isolated `VML_HOME` so cached scores don't mask the test:

```powershell
$env:VML_RANGE_SEEK = '0'
.\VideoMetricsLab-cli.exe compare reference.mkv test.mkv --range 20:00-20:10 --no-cache --json out.json
Remove-Item Env:VML_RANGE_SEEK
```

### Diagnostic variables (users & bug reports)

| Variable | Value | Effect |
| --- | --- | --- |
| `VML_HOME` | `<folder>` | Uses `<folder>` instead of `~/.videometricslab` for settings, cache, logs, GPU checks, and `speeds.json`. |
| `VML_RANGE_SEEK` | `0` | Disables seeking for late ranges (decodes from frame 0). Scores must match; if they differ, seeking is at fault. |
| `VML_SOFTWARE_DECODE` | `ffmpeg` | Routes software decoding through external FFmpeg instead of the bundled decoder (disables AV2 and VVC H.274 film grain). |
| `VML_CPU_METRICS` | `ffmpeg` | Calculates CPU VMAF, PSNR, SSIM, and XPSNR with FFmpeg filters instead of bundled `libvmaf-fast`. |
| `VML_FEED` | `all` | Feeds supported software-decoded formats (4:2:0/4:2:2/4:4:4, 8/10-bit) into external FFmpeg via pipe instead of letting FFmpeg read the file directly. |
| `VML_GPU` | `<GPU name>` | Overrides Settings' GPU choice (exact or unique partial name; `#2` for duplicates; `--gpu` still takes precedence). |
| `VML_GPU_VENDOR` | `nvidia` \| `intel` \| `amd` | Windows: restricts DirectX GPU enumeration to one vendor (pair with `CUDA_VISIBLE_DEVICES` / `VK_LOADER_DRIVERS_DISABLE` to hide others from CUDA/Vulkan). |
| `VML_VMAF_VULKAN_DEVICE` | `<index>` | Forces the Vulkan metric engine onto a specific Vulkan device index (invalid value disables Vulkan VMAF, falling back to CUDA/CPU; does not affect Vship). |
| `VML_GPU_MEMORY_BUDGET_MB`, `VML_MEMORY_HEADROOM_MB` | `<MB>` | Caps the GPU VRAM or system RAM budget for multi-metric passes to test automatic pass splitting. |
| `VML_RESOURCES` | `<folder>` | Overrides the `resources/` directory path (required if running a binary copied outside its build/package folder). |
| `VML_FFMPEG_FOLDERS` | `dir1:dir2` | macOS: overrides default Homebrew/MacPorts FFmpeg search paths (Settings and `PATH` still apply). |
| `VML_AMF_TRACE` | `<file>` | Windows (AMD): logs timestamped AMF decoder shutdown steps to diagnose hangs on close. |
| `VML_VULKAN_PRORES` | `0` \| `1` | `0` forces ProRes decoding onto the CPU; `1` also tries Vulkan ProRes decoding on integrated GPUs. |

### Pass-through & developer variables

- **Pass-through defaults (only set by VML if unset):** `VVDEC_GPU_PARSE` (default `2`), `VVDEC_GPU_DEVICE`, and on macOS `VK_DRIVER_FILES` (unless `VK_ICD_FILENAMES` is set) and `MVK_CONFIG_LOG_LEVEL`. GPU self-test caches are keyed separately whenever GPU-steering env vars (`VML_GPU*`, `VML_VMAF_VULKAN_DEVICE`, `CUDA_VISIBLE_DEVICES`, `VK_*`, `VMAF_FAST_TEST_*`) change.
- **Developer & test-suite variables:** `VML_DEV=1` (enables `Ctrl+Alt+Shift+F1–F7` UI debug keys; see `cpp/app/dev_tools.h`), `VML_DEV_LANGUAGE=en-XL` (pseudo-localized stretched English), `VML_TEST_ON_SCREEN=1`, `VML_UI_SNAPSHOTS=<folder>`, `VML_GOLDEN_CLIPS=<folder>`, `VMAF_FAST_TEST_CAMBI_POOL_ON_CPU`, `VMAF_FAST_TEST_CAMBI_BRUTE_FORCE`.
- **Compile-time test defines (CPU perceptual engines):** `VML_BUTTERAUGLI_POISON`, `VML_SSIMULACRA2_POISON` (fill row buffers with NaN), and `VML_BUTTERAUGLI_BAND_FROM_ENV` / `VML_SSIMULACRA2_BAND_FROM_ENV` (read strip height from `VML_BUTTERAUGLI_BAND` / `VML_SSIMULACRA2_BAND`).

---

Use the repository's bug report template for non-security issues. Never upload an entire cache folder or private video as a diagnostic attachment.

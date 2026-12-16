# Troubleshooting

## FFmpeg not found or filters missing

Use the app's tool-location picker or place a compatible full build on PATH.
Check the exact executable the app is using:

```powershell
ffmpeg -version
ffprobe -version
ffmpeg -filters | Select-String 'libvmaf|xpsnr'
```

On a Mac, `ffmpeg -filters | grep -E 'libvmaf|xpsnr|zscale'`;
`brew install ffmpeg-full` installs a build with all three (zscale shows HDR
video in SDR).

FFmpeg 9+ is the tested baseline. A version number alone does not guarantee
that a build contains all required filters. Restart after changing PATH.

## Results do not reappear

Check the configured cache folder, original file paths and calculation settings.
Moving/replacing media can change cache identity. Different metric selections
may load partial results. Do not delete the cache to diagnose a cache miss.
Back it up and try loading an explicitly saved `.metrics.json` instead.

## Scores far lower than a cropped encode looks

An encode cut to the size of the reference's picture but from the wrong row
or column (`crop=1920:804:0:130` where the picture starts at row 138) keeps
lines of the black bars on one side and lacks lines of the picture on the
other. With black bars on Auto or Source only, the app finds where its
picture sits from both videos' pictures (once per pair, kept with the black
bars found; with Auto only where the encode's own black bars show the kept
lines, so an encode cut right costs nothing) and compares the part both show; the
row's Scaling cell then says **Crop shifted** with a warning sign (its
tooltip names each side's lines), and the command line gives the note
`shifted_crop`. The lines the encode lacks are not
scored: re-encode with the crop at the picture's place to keep them. Where
the pictures cannot tell (dark or flat scenes at a quarter, half and three
quarters of the video), enter both crops under Black bars > Manual
(`--source-crop`, `--test-crop`).

## Slow or incorrect playback

Read the playback status to identify native versus fallback presentation.
Try one encode first, then add neighbors. Record codec, dimensions, bit depth,
HDR metadata and whether each input is hardware decoded. Software decoding
for one stream does not imply that every stream must use software.

Check Windows HDR mode (on a Mac, that the playback status says "HDR
display") and the selected preview mode for washed-out highlights
or colors. Do not use a screenshot alone as proof of HDR output correctness.
Use a short shareable clip to investigate synchronization or frame mismatches.

## Crash or hang

Preserve the exact error and action sequence. Include the Windows or macOS,
FFmpeg and GPU driver versions and the commit/release, and the log (Settings >
Copy log), which says what the app did up to then. From source, the Debug
build (`cmake --build --preset windows-debug`, or `macos-debug`) checks every
index and iterator.

Windows Event Viewer → Windows Logs → Application may identify the faulting
module; on a Mac, Console → Crash Reports. Redact personal paths before
reporting and check [known limitations](KNOWN_ISSUES.md) before opening an
issue.

## Switches for narrowing a problem down

Environment variables that change how the app and the command line work,
for finding where a problem lies: set one, run the same comparison again
without the saved scores (`--no-cache`, or a `VML_HOME` of its own: a
saved score is not calculated again, and does not record how it was
decoded), and see whether the problem goes or the scores change. None is
saved in the settings, and the app and `vml-cli` read them alike unless the
table says otherwise. Each is read as the program starts or as the run
needs it, in the processes the program starts too, so set it before
starting the program. In PowerShell:

```powershell
$env:VML_RANGE_SEEK = '0'
vml-cli compare reference.mkv test.mkv --range 20:00-20:10 --no-cache --json out.json
Remove-Item Env:VML_RANGE_SEEK
```

| Variable | Value | What it does |
| --- | --- | --- |
| `VML_HOME` | a folder | Takes the place of `.videometricslab` in the home folder: settings, saved scores, logs, GPU checks and metric times (`speeds.json`) there instead. A profile of its own, so a problem can be tried without the settings and saved scores you use. |
| `VML_RANGE_SEEK` | `0` | A range late in a video is decoded from the video's start, never sought to. Scores must not change; if they do, or a problem goes away, the seek is at fault. |
| `VML_SOFTWARE_DECODE` | `ffmpeg` | Videos the app would decode in software with its own decoder are decoded through FFmpeg instead (the pass's other video with them). An AV2 video, which FFmpeg does not decode, and a VVC video scored with its H.274 film grain, which only the app's decoder adds as it should, then have no metrics calculated. |
| `VML_CPU_METRICS` | `ffmpeg` | VMAF on the CPU, PSNR, SSIM and XPSNR are calculated by FFmpeg's filters instead of the app's own libvmaf, to compare the two. |
| `VML_FEED` | `all` (exactly) | Where FFmpeg would read a video's file itself (its own VMAF and xpsnr, the resolution test, SSIMULACRA2 and Butteraugli on the CPU, Vship with FFmpeg decoding), a video the app's software decoder can take (4:2:0, 4:2:2 or 4:4:4, 8 or 10 bits, one size throughout) is decoded by the app and fed to FFmpeg through a pipe instead, from its start, as a VVC video with film grain is. A pass the app decodes itself is not changed, and a video it cannot take is read by FFmpeg as before. |
| `VML_GPU` | a GPU's name | The GPU to score on and decode with first, as Settings > Metrics > GPU metrics > GPU names it (`NVIDIA GeForce RTX 3070 #2` for the second of two alike); a part of a name only one GPU has will do. `--gpu` wins over it, and it wins over Settings, in the window too (whose Settings still show the saved choice). A name that matches no GPU, or several: no GPU is used for the GPU metrics. |
| `VML_GPU_VENDOR` | `nvidia`, `intel` or `amd` | Windows: the GPUs DirectX lists are only that maker's, as on a PC with no others; any other word lists none. That list picks the decoders, Video Compare's GPU and the GPUs to choose from. CUDA and Vulkan still see every GPU: hide the others from them with `CUDA_VISIBLE_DEVICES` and `VK_LOADER_DRIVERS_DISABLE`. For trying one maker's route on a PC that has several. |
| `VML_VMAF_VULKAN_DEVICE` | a number | What the app's Vulkan engine calculates (VMAF, VMAF v1, HDR VMAF, and CIEDE2000, CAMBI and MS-SSIM on the GPU) runs on the device of that number in Vulkan's list, before `VML_GPU`. Vship's metrics are not affected. Anything that is not a usable device's number turns the engine off: VMAF is then calculated by libvmaf's CUDA code on an NVIDIA GPU, else on the CPU, and the engine's other metrics on the CPU. |
| `VML_GPU_MEMORY_BUDGET_MB`, `VML_MEMORY_HEADROOM_MB` | MB | Cap the GPU memory budget, or the PC's memory left, that a pass of two or more metrics watches as it starts. Over the GPU cap (on a GPU the Vulkan engine reports), or under 1024 MB left, the pass is stopped and its metrics scored in two passes of half each, halved again if need be: to try that on any PC. |
| `VML_RESOURCES` | a folder | The app's resource folder (VMAF models, translations, the native libraries of its decoders and of Video Compare, libvmaf, the Vulkan engine, Vship and FFmpeg's libraries) instead of the packaged one or, for a program built from source, that of the repository it is in. A program copied out of either needs it. |
| `VML_FFMPEG_FOLDERS` | folders, `:` between | macOS: where to look for FFmpeg after the PATH, instead of Homebrew's and MacPorts' folders (Homebrew's ffmpeg-full, looked in before the PATH, is left out too). Settings' folder and the PATH still count. For trying a Mac with no FFmpeg. |
| `VML_AMF_TRACE` | a file | Windows, AMD's decoder: each step of a decoder's shutdown is added to the file with its time and thread, to show which call a shutdown that never returns is in. |
| `VML_DEV` | `1` | The window: developers' keys, Ctrl+Alt+Shift+F1 to F7 (its state as JSON, a picture of it, its looks, Tab order, controls' names, languages, a run's states faked). Not for users; `cpp/app/dev_tools.h` lists them. |
| `VML_DEV_LANGUAGE` | `en-XL` | With `VML_DEV=1`: the window starts in English stretched and bracketed, to find text too long for its control. |

Other variables the app sets only where they are not set already, so a
value set beforehand holds: `VVDEC_GPU_PARSE` (the app's `2`) and
`VVDEC_GPU_DEVICE` (the chosen GPU) for vvdec-vulkan's VVC decoding; on a
Mac, `VK_DRIVER_FILES` (not when `VK_ICD_FILENAMES` is set) and
`MVK_CONFIG_LOG_LEVEL` for MoltenVK.
`VMAF_FAST_TEST_CAMBI_POOL_ON_CPU` and `VMAF_FAST_TEST_CAMBI_BRUTE_FORCE`,
set to anything, are test switches of the Vulkan engine's CAMBI. The GPU
checks' saved answers are kept apart for each value of the variables that
steer GPUs (`VML_GPU`, `VML_GPU_VENDOR`, `VML_VMAF_VULKAN_DEVICE`,
`CUDA_VISIBLE_DEVICES` and the like, `VK_...`, `VMAF_FAST_TEST_...`).

For the tests and the golden suite: `VML_TEST_ON_SCREEN=1` runs the window's
tests on the screen rather than off it, `VML_UI_SNAPSHOTS` names a folder
for `vml_appearance_tests` to save every tab in light and, with
`VML_TEST_ON_SCREEN=1`, in dark, and `VML_GOLDEN_CLIPS` the folder of the
golden suite's clips (`cpp/tests/golden`). The other `VML_TEST_...` and
`VML_FAKE_VSHIP...` variables are set by the tests themselves.

A test build can also be made with these compile definitions, passed by
hand: `VML_BUTTERAUGLI_POISON` and `VML_SSIMULACRA2_POISON` fill the CPU
metric's row buffers with NaN instead of zeros, to show no pixel reads a
row before it is written; `VML_BUTTERAUGLI_BAND_FROM_ENV` and
`VML_SSIMULACRA2_BAND_FROM_ENV` take the rows per band from
`VML_BUTTERAUGLI_BAND` (2 to 1024) and `VML_SSIMULACRA2_BAND` (1 to 1024),
on Windows, to show every band gives the same scores.

## Packaged build diagnostics

Run `VideoMetricsLab.exe --self-test` (on a Mac,
`VideoMetricsLab.app/Contents/MacOS/VideoMetricsLab --self-test`); `--quiet`
omits the dialog.
The report is saved to `~/.videometricslab/self-test.txt`. Self-test checks
availability, not actual HDR appearance, frame lock or performance.

Use the repository's bug template for non-security reports. Never upload an
entire cache or private movie as the default diagnostic attachment.

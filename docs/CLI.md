# Command-Line Reference

`VideoMetricsLab-cli` runs the same scoring engine, saved-results cache, and settings as the VideoMetricsLab desktop app without opening a window.

- **Windows (packaged):** `VideoMetricsLab-cli.exe` (next to `VideoMetricsLab.exe`)
- **Windows (source build):** `cpp\build\windows\cli\Release\vml-cli.exe`
- **macOS (packaged):** `VideoMetricsLab.app/Contents/MacOS/VideoMetricsLab-cli`

Examples below use Windows PowerShell. On macOS/Linux, use `/` in paths and parse JSON with `jq`. CLI output is always English and UTF-8 when piped or redirected.

## Short commands

Use `vml` alongside the existing binary names. If the first argument looks like a file path,
`vml source.mkv encode.mkv -m vmaf` runs a comparison. Use explicit `compare` for a bare
filename without an extension or a name that matches a command.

Use `vml metrics` to list metrics and `vml metrics KEY` to see input and device requirements.
`vml compare --help` shows common options. Append `metrics`, `gpu`, `decoding`, `alignment`,
`output` or `all` for a topic or the full reference.

| Metric selection | Included metrics |
| --- | --- |
| `-m fast` | PSNR, SSIM, XPSNR |
| `-m perceptual` | VMAF, SSIMULACRA2, Butteraugli |
| `-m hdr` | HDR VMAF, HDR PSNR, HDR SSIM and HDR MS-SSIM for PQ HDR10 |
| `-m comprehensive` | VMAF, VMAF NEG, VMAF v1, PSNR, SSIM, XPSNR, SSIMULACRA2, Butteraugli, MS-SSIM, PSNR-HVS-M, CAMBI, CIEDE2000, 3-SSIM |
| `-m all` | All non-plane metrics except HDR VMAF |

Mix presets and keys in one list for `compare`, `bdrate` or `saved audit`. For example,
`-m fast,vmaf,psnr` selects VMAF, PSNR, SSIM and XPSNR. VML keeps each metric once,
in the order shown by `vml metrics`.

In a terminal, use `--interactive` or give `-m select` on its own. Move with the arrow keys, toggle with Space,
accept with Enter or cancel with Escape. Add `--controls` to pause and resume scoring with P
or Space. Both keyboard modes require a terminal and conflict with `--cancel-on-stdin-eof`,
`--quiet`, `--progress jsonl` and `--json -`. For scripts, pass keys directly.

Use `--plan` to preview a comparison without scoring or writing results. Omit output destinations,
`--notify`, `--controls`, `--detailed`, `--rank` and `--benchmark`. On actual runs, `--detailed` expands
the table, `--rank` compares successful results and `--benchmark` reports measured performance.
To combine these text reports with JSON, use `--json FILE` so stdout stays available for text.
Use `vml devices --diagnose` to investigate unexpected device choices.

To load completion for this session, put the executable on PATH and run the matching command.
Zsh needs `compinit` enabled.

| Shell | Command |
| --- | --- |
| PowerShell | `vml completion powershell \| Out-String \| Invoke-Expression` |
| Bash | `source <(vml completion bash)` |
| Zsh | `source <(vml completion zsh)` |

## Contents

- [Quick Examples](#quick-examples)
- [compare](#compare)
- [Profiles, Streams & Fallbacks](#profiles-streams--fallbacks)
- [JSONL Progress Events](#jsonl-progress-events)
- [bitrate](#bitrate)
- [bdrate](#bdrate)
- [saved & report](#saved--report)
- [align](#align)
- [stills](#stills)
- [inspect](#inspect)
- [target & diff](#target--diff)
- [settings](#settings)
- [devices & describe](#devices--describe)
- [Raw Video Streams & Raw YUV](#raw-video-streams--raw-yuv)
- [Exit Codes](#exit-codes)

---

## Quick Examples

```powershell
# Score encodes using the app's saved default metrics
.\VideoMetricsLab-cli.exe compare reference.mkv encode1.mkv encode2.mkv

# Score two metrics across a folder (the reference file is automatically excluded from globs)
.\VideoMetricsLab-cli.exe compare reference.mkv encodes\*.mkv -m vmaf,ssimulacra2

# Score all standard metrics and save per-frame CSVs
.\VideoMetricsLab-cli.exe compare reference.mkv a.mkv b.mkv -m all --csv results

# Score the first 30 seconds on CPU only
.\VideoMetricsLab-cli.exe compare reference.mkv encode.mkv --duration 30 --cpu

# Score HDR10 raw/y4m files without color metadata (first 2 seconds)
.\VideoMetricsLab-cli.exe compare reference.y4m encode.y4m -m cvvdp --color pq-bt2020 --duration 2

# Score a 2-minute window starting 1 hour in
.\VideoMetricsLab-cli.exe compare reference.mkv encode.mkv --range 1:00:00-1:02:00

# Score CVVDP on two displays in one run
.\VideoMetricsLab-cli.exe compare reference.mkv encode.mkv -m cvvdp `
    --cvvdp-display "30-inch 4K HDR monitor, dim room" `
    --cvvdp-display "65-inch 4K HDR TV, 1000 nits, living room"

# Compare a raw YUV reference against a raw VVC bitstream
.\VideoMetricsLab-cli.exe compare reference.yuv encode.266 --size 1920x1080 --pix-fmt yuv420p10le --fps 24000/1001

# Compare a 1080p encode upscaled to a 4K reference
.\VideoMetricsLab-cli.exe compare reference_4k.mkv encode_1080p.mkv --scale-to reference

# Pipeline run with custom output naming templates
.\VideoMetricsLab-cli.exe compare reference.mkv encode.mkv `
    --name "{test}-VML-{version}" --run-dir runs --csv scores `
    --json "{test}-VML-{version}-Score-Results.json" --log-file "logs\{test}-{date}-{time}.log"

# Read a score directly in a PowerShell script
$run = .\VideoMetricsLab-cli.exe compare reference.mkv encode.mkv -m vmaf --json - -q | ConvertFrom-Json
$run.videos[0].metrics.vmaf.score

# Inspect bitrates and active hardware devices
.\VideoMetricsLab-cli.exe bitrate encodes\*.mkv
.\VideoMetricsLab-cli.exe devices --json -
```

---

## `compare`

Scores one or more test videos against a reference, prints formatted tables (plus a side-by-side summary for multiple videos), and optionally writes JSON, CSV, stills, run files, and weak-segment reports. Unlike the GUI, `compare` never pauses to prompt before long CPU SSIMULACRA2/Butteraugli runs.

### Metrics & models

| Option | Meaning |
| --- | --- |
| `-m`, `--metrics LIST` | Comma-separated keys: `vmaf`, `vmaf_neg`, `vmaf_v1`, `vmaf_hdr`, `psnr`, `ssim`, `xpsnr`, `ssimulacra2`, `butteraugli`, `cvvdp`, `psnr_yuv`, `psnr_yuv_mse`, `ssim_yuv`, `ms_ssim`, `ms_ssim_yuv`, `psnr_hvs`, `cambi`, `ciede2000`, `vmaf_yuv`, `3ssim`, `hdr_psnr`, `hdr_ssim`, `hdr_ms_ssim` (the three HDR keys require PQ on both inputs); individual planes via `_y`, `_u`, `_v` suffixes (`psnr_yuv_u`, etc.); mix in presets such as `fast` or `all` (every metric except `vmaf_hdr` and individual planes). Default: the app's configured default metrics. |
| `--model auto\|standard\|4k\|FILE` | VMAF v0.6.1 model (`auto` selects 4K for 4K comparisons). |
| `--model-v1 MODEL` | VMAF v1 model: `auto` or a bundled name (`vmaf_v1_3d0h`, `vmaf_v1_5d0h`, `vmaf_v1_1d5h_2160`, `vmaf_v1_3d0h_2160`, or `vmaf_v1_hfr_*` HFR variants). |
| `--model-hdr MODEL` | HDR VMAF model: `auto` or a bundled name (`hdr_vmaf_3d0h`, `hdr_vmaf_5d0h`, `hdr_vmaf_1d5h_2160`, `hdr_vmaf_3d0h_2160`, or `hdr_vmaf_hfr_*` HFR variants). |
| `--cvvdp-display PRESET` | CVVDP display preset name. Repeat to score multiple displays (each listed in JSON `cvvdp_displays`). Default: Automatic (HDR 30-inch monitor for HDR references, SDR 30-inch office monitor otherwise) unless Settings specifies a preset. |
| `--cvvdp-fill` | Scale compared frames to fill the CVVDP display (aspect preserved). Saved separately from default unscaled scores. |
| `--subsample N` | Score every *N*-th frame (applies to every metric except XPSNR, which always scores every frame, and CVVDP, which needs every frame). |

### Geometry, ranges & alignment

| Option | Meaning |
| --- | --- |
| `--black-bars auto\|source\|none` | Detect and crop black bars (`auto`: both videos; `source`: crop reference only for already-cropped encodes; `none`: full frame). |
| `--source-crop`, `--test-crop T:B:L:R` | Manually crop `top:bottom:left:right` pixels on the reference or test video. |
| `--scale-to test\|reference\|both` | Target resolution when dimensions differ. `both` scores both scaling directions, labeling the second `[upscale-distorted-to-source]`. |
| `--scaler bicubic\|bilinear\|lanczos\|spline` | Resampling filter. |
| `--resolution-test WIDTH[:SCALER]` | Compare the reference against itself downscaled to `WIDTH` and upscaled back (default scaler `bicubic`). Repeatable; test videos may be omitted. |
| `--duration SECONDS` | Score only the first `SECONDS` (`90`, `1.5`, `1:30.25`). |
| `--range START-END` | Score from `START` to `END` (`1:00-1:30.5`; omit `END` for end of video). Rounded to whole seconds for CVVDP. |
| `--frames START-END` | Score a specific 0-based reference frame range (e.g., `0-999`). |
| `--align on\|off` | For same-CFR videos of different lengths, `--align on` finds the common span before scoring. An explicit range stays on the reference timeline and must fit inside that span. Without the flag, whole-video jobs follow Settings and explicit ranges use the supplied offsets. Legacy `auto` is accepted as `on`. |
| `--align-whole-video on\|off` | Allow alignment to decode non-seekable codecs (VP9, MPEG-2, VC-1, AV1, grain-synthesized) from frame 0. Default: matches Settings (on). |
| `--source-offset OFFSET`, `--test-offset OFFSET` *(aliases: `--source-lead`, `--test-lead`)* | Skip frames at the start of the reference or test video. An integer skips exact frames (disables auto-align); a timestamp (`8:00`, `480.5`) searches ±30 s around that point. Cannot combine a time offset with another offset, a range, or `--resolution-test`. |
| `--color pq-bt2020\|hlg-bt2020\|bt709` | Override color tags for untagged inputs (e.g., `.y4m`/`.yuv`). Tagged videos keep their own. Scores with forced color are not cached. |
| `--film-grain with\|without\|both` | Score with or without stream film grain synthesis. `both` runs both variants (`[with film grain]` / `[without film grain]`). |
| `--fps RATE` | Frame rate (`24000/1001`, `23.976`, `60`) for raw streams without header rates and raw `.yuv` files. |
| `--size WIDTHxHEIGHT`, `--pix-fmt FORMAT` | Dimensions and FFmpeg pixel format (`yuv420p`, `yuv420p10le`, etc.) required for raw `.yuv` inputs. |
| `--frame-counts on\|off` | When a video looks out of sync and lacks container frame counts, `on` scans the whole file to count frames (`check`/`skip` accepted as aliases). Default: matches Settings (off). |

### Compute & decoding

| Option | Meaning |
| --- | --- |
| `--cpu` | Run every metric on the CPU unless overridden by a per-metric flag below (CVVDP remains GPU-only). |
| `--<metric>-on gpu\|cpu` | Compute device for a specific metric: `--vmaf-on`, `--vmaf-neg-on`, `--vmaf-v1-on`, `--vmaf-hdr-on`, `--vmaf-yuv-on` (U and V planes), `--psnr-on`, `--psnr-yuv-on`, `--psnr-yuv-mse-on`, `--ssim-on`, `--ssim-yuv-on`, `--ms-ssim-on`, `--ms-ssim-yuv-on`, `--xpsnr-on`, `--psnr-hvs-on`, `--cambi-on`, `--ciede2000-on`, `--3ssim-on`, `--hdr-psnr-on`, `--hdr-ssim-on`, `--hdr-ms-ssim-on`. Without an explicit flag, YUV variants inherit their base metric's setting, and all except the last four inherit `--vmaf-on`. Per-metric flags override `--cpu`. |
| `--ssimulacra2-on`, `--butteraugli-on gpu\|cpu\|vship\|vship-hip\|vship-cuda`, `--cvvdp-on gpu\|vship\|vship-hip\|vship-cuda` | Compute backend for SSIMULACRA2, Butteraugli, and CVVDP: `gpu` uses Vship-fast (default); `vship` (Vulkan), `vship-hip` (AMD), and `vship-cuda` (NVIDIA) use stock Vship. CPU, stock Vship, and Vship-fast produce slightly different scores and are cached separately. |
| `--vship vship-fast\|vship\|vship-hip\|vship-cuda` | Default Vship build for SSIMULACRA2, Butteraugli, and CVVDP when running on GPU without a per-metric override. |
| `--vship-pass one\|each` | Run Vship metrics in `one` combined pass or `each` in its own pass (default: `each`). |
| `--more-gpu-at-once on\|off` | Double GPU concurrency budget (beneficial only on high-end GPUs with ample VRAM; ignored on integrated GPUs). |
| `--no-gpu-decode` | Decode all videos on the CPU (including VVC). |
| `--gpu-decode auto\|nvidia\|intel\|amd` | Enable GPU decoding with automatic or specific vendor selection (macOS uses VideoToolbox). |
| `--gpu NAME` | Select GPU by full or partial name (`"rtx 5090"`, `radeon`, `#2` for duplicates) or `auto` (prefers discrete). |
| `--vvc-decoder gpu\|cpu` | Decode VVC on GPU (experimental) or CPU (VVdeC, default). |
| `--threads N` | CPU threads for each metric calculated on the CPU (default: automatic). Decoding is not affected. |

### Outputs, batching & exports

| Option | Meaning |
| --- | --- |
| `--json FILE` | Write results JSON (`-` prints JSON to stdout instead of tables; see [RESULTS_JSON.md](RESULTS_JSON.md)). |
| `--csv FOLDER` | Write per-frame scores as `<video>.csv`. Generated exports use a numbered name if an explicit report reserves the same path. |
| `--frames-json FOLDER` | Write per-frame scores as `<video>.frames.json`. |
| `--score-summary FOLDER` | Write `<reference>.score-summary.json` and `.csv` (also supported by `saved show` and `report`). |
| `--run-dir FOLDER` | Write portable `<video>.metrics.json` run files that can be imported into the GUI on any PC. |
| `--difference` | With exactly two single-variant test videos, also compute `first − second` frame-by-frame differences (added to tables, JSON `difference`, and `<first>_minus_<second>.csv`). |
| `--batch CSV` | Score multiple references in one invocation from a CSV with `reference` and `test` columns (plus optional `sequence` and extra columns kept by `--scores-csv`). Relative paths resolve from the CSV's folder. Writes `{"batch": [...]}` in JSON. Not valid with `--difference` or `--save-list`. |
| `--list FILE` | Run a saved `.comparison.json` list (see [COMPARISON_LIST.md](COMPARISON_LIST.md)). Incompatible with recipe options (`-m`, `--model*`, `--black-bars`, `--scale-to`, `--range`, etc.). |
| `--save-list FILE` | Save the resolved comparison list to `FILE` before scoring starts. |
| `--scores-csv FILE` | Write a `bdrate`-compatible CSV (`sequence`, `kbps`, metric scores, and any extra `--batch` columns; no BOM, CRLF). Excludes partial-range runs, resolution tests, and secondary variants. |
| `--name TEMPLATE` | Custom output filename template for `--csv`, `--segments-dir`, `--run-dir` (and path fields for `--json`, `--scores-csv`, `--segments-report`, `--log-file`). Fields: `{test}`, `{reference}`, `{version}`, `{date}`, `{time}`, `{sequence}` (`{{` / `}}` for literal braces). Collisions append a numeric suffix. |
| `--log-file FILE` | Append the full internal log to `FILE`. |

### Worst frames, weak segments, stills & quality gates

| Option | Meaning |
| --- | --- |
| `--worst N` | Print the top `N` worst dips per metric (frames within 1 s merge into one dip). |
| `--segments CONDITIONS` | Find weak segments using comma-separated rules (quote in shell: `"vmaf<90,ssimulacra2<70"`, `"butteraugli>2"`). Accepts `saved` (active GUI profile), `profile:NAME`, or `preset:KEY`, optionally followed by overrides (`"preset:grainy-film,vmaf<80"`). |
| `--segments-all`, `--segments-any` | Require all conditions or any condition to hold (default: any, or the profile's setting). |
| `--segment-min-frames N`, `--segment-merge-frames N` | Minimum segment length (default `1`) and maximum gap to merge across (default `0`). |
| `--segments-dir FOLDER` | Write per-video `<video>.<metrics>.segments.json` and `.csv`. |
| `--segments-report FILE` | Write one combined weak-segments report (JSON, or CSV if ending in `.csv`). |
| `--require RULES` | Quality gate: comma-separated thresholds (`"vmaf>=95,vmaf.worst_1_percent>=90,butteraugli<=1.5"`). Supported stats: `score` (default), `median`, `min`, `max`, `worst_10_percent`, `worst_5_percent`, `worst_1_percent`, `worst_0.1_percent`. Repeatable. For CVVDP, every requested display must pass. Missing a bar exits with code `3`. |
| `--fail-on-segments` | Quality gate: fail with exit code `3` if any test video has weak segments under `--segments`. |
| `--require-evaluated` | With `--require` or `--fail-on-segments`, fail the gate if any requested check or segment condition could not be evaluated. Without this flag, inapplicable checks are reported and skipped. |
| `--stills FOLDER` | Save PNG frame pairs (`reference`, `test`, and `side-by-side`) cropped/scaled as compared and tone-mapped to SDR. |
| `--stills-from worst\|segments` | Choose frames from worst dips (`worst`, default) or weakest segments (`segments`). |
| `--stills-count N` | Number of dips per metric or segments to capture (default `5`, max `100`). |

### Execution, timeouts, cache & profiles

| Option | Meaning |
| --- | --- |
| `--recalculate` | Ignore cached scores and recalculate everything. |
| `--test-remuxes on\|off` | Hash full coded streams so remuxed references and test videos reuse cached scores. Default: matches Settings (off). |
| `--bitrate-stats on\|off` | Read/cache bitrate stats for `--json`, `--score-summary`, and `--run-dir` (default: `on`). |
| `--notify` | Send run-end notifications using the GUI's **Settings > Notifications** configuration (uses system `curl` on macOS/Linux). |
| `-q`, `--quiet` | Suppress progress output; print results only. |
| `-v`, `--verbose` | Print full application log lines. |
| `--progress text\|jsonl` | Progress format on `stderr`: human-readable `text` (default) or machine-readable `jsonl`. |
| `--timeout SECONDS` | Cancel the entire run after `SECONDS` (or `H:MM:SS`). Completed videos are saved; exits with code `124`. |
| `--video-timeout SECONDS` | Stop any single video exceeding `SECONDS` (code `timed_out`, exit `124`) while continuing other videos. |
| `--cancel-on-stdin-eof` | Cancel cleanly when `stdin` closes (useful for parent scripts that cannot send Ctrl+C). Do not use with an immediately empty `stdin` (`< NUL`). |
| `--settings FILE` | Read defaults from a specific `settings.json` (never modified; exit `4` if unreadable). |
| `--no-settings` | Ignore saved settings and use clean factory defaults for reproducible runs. |
| `--cache-dir FOLDER` | Override the saved-results cache folder. |
| `--no-save` | Read from cache without writing new scores, black bars, or remux records. |
| `--no-cache` | Neither read nor write cached scores (incompatible with `--no-save` and `--cache-dir`). |

> **Output safety:** Every CLI command rejects output paths (`--json`, `--save-list`, `--scores-csv`, `--segments-report`, `--log-file`) that collide with any input file or another output file (exit code `2`) before reading media.

---

### Benchmarking a comparison

Run `vml compare source.mkv test.mkv -m vmaf,psnr --benchmark --no-cache` to time a fresh
comparison. Without `--no-cache`, cached scores are identified and have no new timing.
Metrics sharing a pass share its measurements. Each rate counts pairs once.

- **Startup** runs from the start of the pass to its first scoring progress report.
- **Decoder output** measures the interval from the first complete pair to the last at the
  two reader outputs. For native GPU or software decoding, this is when each decoder
  supplies a picture. For FFmpeg, it is when the app reads each complete picture from
  the pipe, including any filtering and transfer. The scoring pipeline can slow delivery.
  This measures delivered pairs per second during scoring, without a separate decode run.
  It requires a full-rate pass starting at frame zero without alignment offsets or frame
  resampling. Missing timestamps, retries and ambiguous frame counts show `unavailable`.
- **Steady scoring** covers the pairs after the first progress report through final drain.
  Rates require at least 0.1 seconds of measurement. Paused or unsuccessful passes show
  `unavailable` instead of a steady rate.
- **Resources** cover the CLI and its workers and helpers through scoring, including probes.
  CPU seconds include user and kernel time. Windows reports the CLI peak working set and
  the largest single child job's peak committed memory, including its descendants. On
  macOS and Linux, worker counters cover reaped children only and show the peak resident
  size reported by the OS. Separate peaks can occur at different times.

## Profiles, Streams & Fallbacks

- **Settings & `VML_HOME`:** Options omitted on the command line inherit your GUI's `settings.json`. For deterministic scripts, pass `--no-settings` or `--settings FILE`. To isolate everything (settings, cache, logs, GPU checks, `speeds.json`), set the `VML_HOME` environment variable to a dedicated folder (also respected by the GUI).
- **stdout vs. stderr:** Progress and logs go to `stderr`; tables and `--json -` go to `stdout`, so piping works cleanly (`subprocess.run(..., encoding="utf-8")`).
- **Fallbacks:** When a GPU metric or decoder falls back (e.g., Vship-fast → stock Vship → CPU, or native decoder → FFmpeg), a structured note is printed and recorded in JSON `notes`/`note_codes` (see [RESULTS_JSON.md](RESULTS_JSON.md#codes)).
- **Canceling:** `Ctrl+C` (or `Ctrl+Break` on Windows with `CREATE_NEW_PROCESS_GROUP`, or `--cancel-on-stdin-eof`) stops cleanly and saves completed scores (exit `130`). Hard termination (`TerminateProcess`) kills child processes without writing results.

---

## JSONL Progress Events

With `--progress jsonl`, every line on `stderr` is a JSON object with `event`, `seconds` (elapsed), and event-specific fields. Consumers should ignore unknown events and keys.

| `event` | Fields & Meaning |
| --- | --- |
| `note` | Scoring note (`code`, `text`, `videos`). Media-read notes arrive before `run_started`. |
| `alignment` | Auto-alignment status (`path`, `state`: `checking` or `done`, plus `outcome`, `message`, `from_saved`). |
| `run_started` | Run begins (`jobs`: total videos plus extra CVVDP displays). |
| `video_started` | Job begins (`job`, `path`, optional `cvvdp_display`). |
| `progress` | Periodic update (≤1/s): `job`, `path`, `tasks` (each with `metrics`, `state`: `starting`/`waiting`/`running`/`done`/`failed`/`cancelled`, `done`, `total`, `fps`). |
| `benchmark` | When requested, one line of the benchmark report (`text`). |
| `video_done` | Job finished (`job`, `path`, `status`: `done`/`partial`/`failed`/`cancelled`/`timed_out`, `text`). |
| `message`, `problem` | Informational or error line (`text`). `problem` lines appear even with `-q` (including exit-2 CLI errors, which omit `run_done`). |
| `log` | Log entry (`level`: `ERROR`/`WARNING`/`INFO`, `logger`, `text`). |
| `run_done` | Final event once media reading succeeded (`exit_code`, `cancelled`, `timed_out`). |

---

## `bitrate`

Reads video stream packet bitrates via `ffprobe` without decoding (matching the **Bitrate Viewer** tab) and caches results.

```powershell
.\VideoMetricsLab-cli.exe bitrate encodes\*.mkv
.\VideoMetricsLab-cli.exe bitrate encode.266 --fps 24000/1001 --csv bitrate_out
```

| Option | Meaning |
| --- | --- |
| `--fps RATE` | Frame rate for raw bitstreams without header rates (raw `.yuv` has no packets). |
| `--csv FOLDER` | Export `<video>_bitrate_frames.csv`, `_bitrate_seconds.csv`, and `_bitrate_gops.csv`. |
| `--no-adjust-start` | With `--csv`, keep container timestamps instead of shifting stream start to 0. |
| `--difference` | With two videos, also compute `first − second` (table, JSON `difference`, and `_minus_` CSVs). |
| `--json FILE` | Write JSON (`format: "bitrate-1"`, or `-` for stdout). |
| `-q`, `--quiet` | Suppress progress output. |
| `--settings`, `--no-settings`, `--cache-dir`, `--no-save`, `--no-cache` | Same profile and cache controls as `compare`. |

---

## `bdrate`

Calculates Bjontegaard Delta Rate (PCHIP monotone cubic interpolation of `ln(kbps)` vs. score, integrated over the overlapping quality range; lower-is-better metrics negated automatically).

```powershell
.\VideoMetricsLab-cli.exe compare --batch x264.csv -m vmaf,psnr --scores-csv x264_scores.csv
.\VideoMetricsLab-cli.exe compare --batch x265.csv -m vmaf,psnr --scores-csv x265_scores.csv
.\VideoMetricsLab-cli.exe bdrate --anchor x264_scores.csv --test x265_scores.csv --group-by class
```

- **Input formats:** CSV (`sequence`, `kbps`, and metric-key columns such as `vmaf`, `psnr`, `ssim`, `cvvdp`, plus optional grouping columns) or JSON (`compare --json`, batch JSON, or `.metrics.json` run files).
- **Pairing & warnings:** Sequences pair by name. Cells show `n/a` when a metric is incomplete, has fewer than 2 encodes, has tied scores, or has non-overlapping score ranges. Fewer than 4 encodes emits a warning.

| Option | Meaning |
| --- | --- |
| `--anchor FILE`, `--test FILE` | Anchor and test encoder score files (CSV or JSON). |
| `-m`, `--metrics LIST` | Comma-separated metric keys and presets (default: all metric columns present). |
| `--group-by COLUMN` | Add per-group mean and median rows for values of `COLUMN` in the anchor CSV. |
| `--json FILE` | Write full-precision JSON (`format: "bdrate-1"`, or `-` for stdout). |
| `-q`, `--quiet` | Suppress warnings. |

---

## `saved` & `report`

Inspect, export, audit, relocate, or delete cached comparisons without needing the original video files on disk.

```powershell
# List saved comparisons (newest first)
.\VideoMetricsLab-cli.exe saved list --filter encode

# Inspect or export by ID prefix (≥6 hex chars) or test video path
.\VideoMetricsLab-cli.exe saved show 3fa9c1 --segments "vmaf<90" --worst 5 --json -
.\VideoMetricsLab-cli.exe saved show encodes\encode.mkv --frames-json scores

# Delete by ID prefix (≥12 hex chars; no confirmation prompt)
.\VideoMetricsLab-cli.exe saved delete 3fa9c1d24b07

# Rebuild the SQLite cache index
.\VideoMetricsLab-cli.exe saved rebuild

# Rewrite saved paths after moving files (preview first with --dry-run)
.\VideoMetricsLab-cli.exe saved relocate Y:\Media \\server\share\Movies --dry-run
.\VideoMetricsLab-cli.exe saved relocate Y:\Media \\server\share\Movies

# Generate Health Report and Report Card
.\VideoMetricsLab-cli.exe saved audit --report both --metrics vmaf,psnr,ssimulacra2 --csv reports

# Generate reports from portable .metrics.json run files
.\VideoMetricsLab-cli.exe report runs\*.metrics.json --segments saved
```

- `saved` and `report` accept `--settings FILE` and `--no-settings` (`saved` also accepts `--cache-dir FOLDER`).
- `saved show` and `report` accept `compare`'s export options (`--json`, `--csv`, `--frames-json`, `--score-summary`, `--run-dir`, `--worst`, `--segments*`, `--stills*`). Output JSON sets `read_from` to `"saved results"` or `"run files"`.
- `saved relocate FROM TO` verifies every file at its new path (size, sampled bytes, and mtime within 2 s) before rewriting paths. Resolution tests follow their reference automatically.
- `saved audit` supports `--report health|card|both`, `--metrics LIST`, `--filter TEXT`, `--json FILE` (`saved-audit-1`), and `--csv PATH`.

---

## `align`

Checks whether a test video aligns with a reference by content (same engine as `compare --align on`), printing the outcome (`aligned`, `offset`, `drift`, `uncertain`, `no_match`), common frame range, lead, window matches, and PSNR checks.

```powershell
.\VideoMetricsLab-cli.exe align reference.mkv encode.mkv
.\VideoMetricsLab-cli.exe align reference.mkv encode.mkv --json - -q
```

Supports `--black-bars`, `--align-whole-video`, `--source-offset TIME`, `--test-offset TIME` (legacy aliases `--source-lead`, `--test-lead`), `--json FILE` (`align-1`), `--no-cache`, `--no-save`, and `--cache-dir`.

---

## `stills`

Extracts matching PNG frame pairs at specific reference timestamps without running any metrics.

```powershell
.\VideoMetricsLab-cli.exe stills reference.mkv release2.mkv --at 0:12:03,1:04:10 --out stills
.\VideoMetricsLab-cli.exe stills reference.mkv release2.mkv --at-file times.txt --size native --out stills
```

- `--at TIMES` (repeatable, comma-separated `seconds`, `M:SS`, or `H:MM:SS.sss`) or `--at-file FILE`.
- `--size compared` (default: cropped and scaled as compared) or `native` (cropped only, each video at its own resolution).
- Auto-aligns differing durations by default; override with `--align off`, `--align-whole-video`, `--source-offset`, `--test-offset` (legacy aliases `--source-lead`, `--test-lead`), and `--black-bars`. Raw `.yuv` files are not supported by `stills` yet.

---

## `inspect`

Prints the media facts VideoMetricsLab uses to plan decoding and scoring—useful for bug reports or matching test clips: codec, dimensions, pixel format, container, color tags, stated/average/variable frame rate, soft 3:2 pulldown, interlacing, HDR type, repeated packet timestamps, and the first `N` keyframes (`--keyframes N`, default `8`, `0` to skip; copied without decoding, classified as `idr`, `recovery_point`, `cra`, `bla`, `gdr`, `other`, or `keyframe`). Supports `--json FILE` (`inspect-1`).

```powershell
.\VideoMetricsLab-cli.exe inspect encode.mkv
.\VideoMetricsLab-cli.exe inspect encodes\*.mkv --keyframes 3 --json -
```

---

## `target` & `diff`

Helper commands for automated encode-score-iterate loops:

```powershell
# Find bitrate (or CRF) needed to hit VMAF 95
.\VideoMetricsLab-cli.exe target --scores x264_scores.csv --metric vmaf --value 95
.\VideoMetricsLab-cli.exe target --scores x264_scores.csv --metric vmaf --value 95 --by crf --json -

# Target a specific statistic from run files
.\VideoMetricsLab-cli.exe target --scores runs\*.metrics.json --metric vmaf --value 90 --stat worst_1_percent

# Compare two runs' scores and weak segments (fixed, remaining, appeared)
.\VideoMetricsLab-cli.exe diff runs\old.metrics.json runs\new.metrics.json --segments "vmaf<90"
```

- **`target`:** Interpolates the PCHIP rate-distortion curve at `--value` (linear extrapolation outside the scored range is flagged `extrapolated: true`). Use `--by COLUMN` to interpolate against a CSV column like `crf` instead of `ln(kbps)`, `--stat` for non-mean stats (JSON inputs only), and `--sequence NAME` to filter. Output format: `target-1`.
- **`diff OLD NEW`:** Accepts `.metrics.json` files or saved comparison IDs (≥6 hex chars). Shows per-metric deltas for overall score and worst 1% (all stats in `diff-1` JSON). Each shared metric shows the old, new and shared sample counts. The scores use each run's own samples. With `--segments`, dips outside the other run's coverage appear under `unverified_old` or `unverified_new` instead of counting as fixed or newly appeared.

---

## `settings`

Exports and imports application settings and weak segment profiles (matching **Settings > General > Settings file** and **Settings > Weak segments > Export/Import**).

```powershell
# Export scrubbed settings (default) or complete settings
.\VideoMetricsLab-cli.exe settings export settings.json
.\VideoMetricsLab-cli.exe settings export settings.json --complete

# Export specific weak segment profiles (omit names to export all)
.\VideoMetricsLab-cli.exe settings profiles anime.json Anime Default

# Import settings or profiles
.\VideoMetricsLab-cli.exe settings import settings.json --on-conflict keep-both
```

Notification credentials and active notification services are never exported or imported. Use `--on-conflict replace|keep-both|skip` for conflicting profile names (required on conflict, else exit `2`) and `--profiles-only` to import only profiles from a settings file.

---

## `devices` & `describe`

- **`devices`:** Reports FFmpeg version and where each metric will run on this PC (`devices --json -`, format `devices-1`). Respects `--settings` and `--no-settings`.
- **`describe`:** Outputs a machine-readable JSON specification (`describe-1`, `docs/schemas/describe.schema.json`) of every CLI command, argument, validation rule (`only_with`, `not_with`, `required_unless`, `count`), metric key, JSON error/note code, and document schema—so wrappers never need to parse `--help` text.
  `metric_groups` lists the keys in each preset. Apply an argument's `implies` mapping before
  checking rules. For example, `compare -m select` enables `--interactive`. A rule with a
  `value` applies only to that value, so `--json -` and `--json FILE` can have different conflicts.

```powershell
.\VideoMetricsLab-cli.exe devices
.\VideoMetricsLab-cli.exe describe --json describe.json
```

---

## Raw Video Streams & Raw YUV

- **Raw bitstreams** (`.264`, `.265`, `.hevc`, `.266`, `.obu`, `.m2v`, `.m4v`, `.mjpeg`, etc.): Frame rates are read from headers for H.264, HEVC, VVC, AV1, MPEG-1/2/4, Dirac, and AVS2; pass `--fps` for others or to override a wrong header rate. Scores match containerized streams identically. Use `--color` if color tags are missing from the bitstream. For long raw streams where black-bar sampling must decode from frame 0, pass `--black-bars none` to skip.
- **Raw YUV (`.yuv`):** Uncompressed pixel data with no metadata—requires `--size`, `--pix-fmt`, and `--fps`. Inherits color tags from the other video if tagged, otherwise use `--color`.

---

## Exit Codes

A check without applicable data has `passed: null` and an explanation in `why`. With `--require-evaluated` it has `passed: false` and fails the gate. The segment check and segment reports include `conditions_attempted`, `conditions_evaluated`, `frames_evaluated` (distinct sampled frames), and `left_out` for omitted conditions. A measured count of zero weak segments means the evaluated frames met the rules. A null count means no frames were evaluated.

All commands validate arguments in this initial order: parse/rule errors (`2`) → unreadable `--settings` file (`4`) → output path colliding with an input or another output (`2`).

| Command | `0` | `1` | `2` | `3` | `4` | `124` | `130` | Precedence (when multiple apply) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `compare` | All applicable metrics succeeded | Video/metric failed or write error | Invalid args, bad FFmpeg, or unwritable `--log-file` | Quality gate failed (`--require` / `--fail-on-segments`) | Unreadable video, empty glob, or bad `--batch`/`--list`/`--settings` | `--timeout` or `--video-timeout` | Canceled (`Ctrl+C`, stdin EOF) | `130 → 124 → 4 → 1 → 3` |
| `devices` | Reported all metrics | JSON write failed | Invalid args or bad FFmpeg | — | Unreadable `--settings` | — | Canceled | `1 → 2` |
| `bitrate` | All videos read | File write failed | Invalid args, bad `ffprobe`, `--difference` ≠ 2 videos, raw stream without `--fps` | — | Unreadable video, empty glob, raw `.yuv`, or bad `--settings` | — | Canceled | `2 → 4 → 1` |
| `bdrate` | Both files read | File write failed | Invalid args or missing `--group-by` column | — | Unreadable file, no metric scores, or no shared sequences | — | — | `4 → 2 → 1` |
| `saved` | Done | Write/read/delete/rebuild/relocate failed, or bad FFmpeg for `--stills` | Invalid args, ambiguous/short delete ID, or bad `--segments` | — | No matching comparison/path or bad `--settings` | — | — | `2 → 4 → 1` (none read: `4`) |
| `report` | All run files reported | Write error or bad FFmpeg for `--stills` | Invalid args or bad `--segments` | — | Empty glob, unreadable run file, or bad `--settings` | — | — | `2 → 4 → 1` (none read: `4`) |
| `target` | All sequences answered | Sequence had no answer or write failed | Invalid args or missing `--by` column | — | Unreadable file, no metric scores, or missing `--sequence` | — | — | First found: `4 → 2 → 4 → 1` |
| `diff` | Runs compared | Write failed | Invalid args or bad `--segments` | — | Unreadable run or `--settings` | — | — | `4 → 2 → 1` |
| `align` | Aligned (start or offset) | Drift, uncertain, no match, raw stream, or write error | Invalid args or bad FFmpeg | — | Unreadable video or `--settings` | — | Canceled | First found: `2 → 4 → 1` |
| `stills` | All pairs saved | Save/folder error or videos don't align | Invalid/out-of-range time, bad `--at-file`, bad FFmpeg | — | Unreadable video or `--settings` | — | Canceled | First found: `2 → 1 → 2 → 4 → 2 → 1` |
| `inspect` | All videos read | Write failed | Invalid args or bad FFmpeg | — | Unreadable video or `--settings` | — | Canceled | `4 → 1` |
| `describe` | Described | Write failed | Invalid args | — | — | — | — | — |
| `settings` | Done | Write/save failed | Invalid args or profile name conflict without `--on-conflict` | — | Unreadable file, unknown profile, or bad `--settings` | — | — | `4 → 1` |

> **Note on `compare`:** A metric that doesn't apply to a video (such as `vmaf_hdr` on SDR) or a default-enabled metric that cannot run (`cvvdp` with `--subsample`) is marked `not applicable` and still returns `0`. Explicitly requesting an incompatible metric (`-m cvvdp --subsample`) returns `1`. When `--json` is given, JSON is written for every exit code except `2` (never overwriting an input file, and for unreadable `--batch`/`--list`, only overwriting an existing file if it already starts with `{`).

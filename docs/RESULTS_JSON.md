# Results File Reference (JSON and CSV)

CLI `--json` and GUI exports with **Results** enabled write the same schema (**format 2**, introduced in v2.5). Exporting as **CSV** writes the same data with one row per video and dot-path column headers (e.g., `settings.scaling.compared_at`, `cvvdp_displays.1.score`); plain arrays are serialized as JSON strings in a single cell.

### Conventions
- **Forward compatibility:** Future versions only add keys; parsers should ignore unknown keys. Applicable keys are always present (missing values are `null`, never omitted).
- **Units:** Timestamps are UTC ISO 8601 (`2026-12-17T21:42:25Z`), durations are in seconds, sizes in bytes, and bitrates in bits per second.
- **Infinity:** JSON does not support `Infinity`, so infinite scores (such as identical-frame XPSNR or PSNR-HVS-M) are written as `"inf"` (or `"-inf"`).

## Contents

- [The format of each file](#the-format-of-each-file)
- [Top-level document (`format: 2`)](#top-level-document-format-2)
- [Each video entry](#each-video-entry)
- [File details](#file-details)
- [Codes](#codes)
- [Per-frame scores as JSON](#per-frame-scores-as-json)
- [Score summary as JSON and CSV](#score-summary-as-json-and-csv)
- [Worst frames as JSON and CSV](#worst-frames-as-json-and-csv)

---

## The format of each file

Every machine-readable JSON file begins with `app` (`"VideoMetricsLab"`), `version`, `commit`, and `format`. Breaking changes bump the format version. Schemas live in [`docs/schemas`](schemas) and are enforced by unit tests.

| `format` | The file | Written by | Schema |
| --- | --- | --- | --- |
| `2` | Full comparison results (this page) | `compare --json`, the window's results exports | `results.schema.json` |
| `"segments-1"` | Per-video weak segments (`<video>.<metrics>.segments.json`) | `compare --segments-dir`, the window's exports | `segments.schema.json` |
| `"segments-report-1"` | Combined weak segments for all videos | `compare --segments-report`, the window's exports | `segments-report.schema.json` |
| `"frames-1"` | Per-frame scores ([below](#per-frame-scores-as-json)) | `compare --frames-json`, the window's exports | `frames.schema.json` |
| `"worst-frames-1"` | Single metric's worst dips ([below](#worst-frames-as-json-and-csv)) | the Worst Frames tab's **Worst frames as JSON...** | `worst-frames.schema.json` |
| `"worst-frames-report-1"` | All metrics' worst dips (`<video> - worst frames.json`) ([below](#worst-frames-as-json-and-csv)) | the window's exports | `worst-frames-report.schema.json` |
| `"bitrate-1"` | Video bitrate statistics | `bitrate --json` | `bitrate.schema.json` |
| `"bdrate-1"` | BD-rate comparison (`anchor`/`test` sources and `anchor_name`/`test_name` labels) | `bdrate --json`, the BD-rate tab's table saved as JSON | `bdrate.schema.json` |
| `"devices-1"` | Active hardware devices and per-metric compute routing | `devices --json` | `devices.schema.json` |
| `"saved-list-1"` | Saved comparison cache index | `saved list --json` | `saved-list.schema.json` |
| `"saved-relocate-1"` | Relocated cache path results | `saved relocate --json` | `saved-relocate.schema.json` |
| `"saved-audit-1"` | Saved cache Health Report (`health`), Report Card (`card`), and time `estimates` | `saved audit --json`, Saved Results' **Reports...** saved as JSON | `saved-audit.schema.json` |
| `"settings-export-1"` | Exported settings (`scrubbed` or `complete`; never includes notification keys) | `settings export`, Settings > General > Export settings | none: its `settings` are settings.json's |
| `"segment-profiles-1"` | Exported weak segment profiles | `settings profiles`, Settings > Weak segments > Export/Import | none |
| `"comparison-list-1"` | Portable comparison recipe ([Comparison Lists](COMPARISON_LIST.md)) | `compare --save-list`, read by `compare --list` | `comparison-list.schema.json` |
| `"target-1"` | Interpolated bitrate/setting to hit a target score | `target --json` | `target.schema.json` |
| `"diff-1"` | Score and weak-segment delta between two runs | `diff --json` | `diff.schema.json` |
| `"score-summary-1"` | Compact per-metric score summary ([below](#score-summary-as-json-and-csv)) | `compare --score-summary`, `saved show --score-summary`, `report --score-summary`, the window's exports | `score-summary.schema.json` |
| `"align-1"` | Content alignment check between reference and test video | `align --json` | `align.schema.json` |
| `"inspect-1"` | Media properties and keyframe metadata | `inspect --json` | `inspect.schema.json` |
| `"describe-1"` | Complete CLI specification (commands, metrics, codes, schemas) | `describe` | `describe.schema.json` |

> **Note:** Portable `.metrics.json` run files use their own internal `format_version` rather than this table. When bitrate data is available at save time, `.metrics.json` preserves `bitrate: {"source": ..., "distorted": ...}`, which `report` restores.

---

## Top-level document (`format: 2`)

With `compare --batch`, the root object wraps one document per reference as `{"batch": [...]}` (unreadable references become `{"reference": path, "error": why, "error_code": code}`).

| Key | Meaning |
| --- | --- |
| `app`, `version`, `commit` | Application name, version, and build commit (`-dirty` if built with uncommitted changes). |
| `url` | Project repository URL (`https://github.com/4KVCD/VideoMetricsLab`). |
| `format` | `2`. |
| `cancelled` | `true` if the run was cancelled (always `false` in GUI exports). Completed scores are preserved. |
| `timed_out` | CLI `--timeout` / `--video-timeout` only: `true` if a timeout stopped the run or a video. |
| `run` | Run timing and interface metadata (below). |
| `machine` | Host OS, CPU, GPUs, and FFmpeg build info (below). |
| `summary_rules` | Statistical conventions and per-metric aggregation rules (below). |
| `reference` | Reference file `path`, media metadata, and `bitrate` ([File details](#file-details)); `null` if no reference is loaded. |
| `videos` | Array of test video result objects (below). |
| `difference` | CLI `--difference` only: frame-by-frame `first − second` delta. |
| `log_file` | CLI `--log-file` only: resolved log file path. |
| `profile` | CLI only: settings source and cache behavior (below). |
| `read_from` | `saved show` and `report` only: `"saved results"` or `"run files"`. |
| `error`, `error_code` | CLI only, when nothing could be compared (`reference_unreadable`, `batch_unreadable`, `list_unreadable`). Never overwrites an input file or a non-JSON existing file. |

### `profile` (CLI)

| Key | Meaning |
| --- | --- |
| `settings` | Settings source: `"profile"` (app's `settings.json`), `"file"` (`--settings`), or `"defaults"` (`--no-settings`). |
| `settings_file` | Path to the settings file read, or `null` when using defaults. |
| `app_data_folder` | Active data directory (`~/.videometricslab` or `VML_HOME`). |
| `options_from_settings` | CLI options inherited from settings (e.g., `--metrics`, `--vship`, `--gpu`, `--segments`, `--notify`). |
| `saved_scores` | `folder` (`null` with `--no-cache`), `read` (bool), and `save` (bool). (`bitrate --json` includes the same structure for bitrate cache.) |

### `run`

| Key | Meaning |
| --- | --- |
| `interface` | `"cli"` or `"gui"`. |
| `command_line` | CLI argument list (`null` in GUI exports). |
| `started_utc`, `finished_utc` | Run start and end timestamps (UTC ISO 8601). |
| `wall_seconds`, `paused_seconds` | Total elapsed time (including pauses) and paused duration (`0` in CLI). |
| `runs` | Count of GUI runs combined in the export (`0` if all entries came from saved results/run files). |

### `machine`

| Key | Meaning |
| --- | --- |
| `os`, `cpu` | OS version string and CPU model name. |
| `gpus` | Vulkan-enumerated GPUs: `name`, `vendor`, `driver_version` (vendor-formatted), `driver_version_number` (raw Vulkan), `driver_name`, `driver_info`. |
| `vship_gpu` | GPU used by Vship (`null` if unavailable). |
| `ffmpeg` | `version` (e.g., `"9.1"`), `build` (full build tag or `null`), and `path`. |

### `summary_rules`

Documents how statistics are computed: `median`, `stdev` (population), `worst_percent` (percentiles using NumPy linear interpolation, not means of the worst slice), `percent_of_frames`, `frames_with_no_score` (excluded; infinite XPSNR/PSNR-HVS-M frames count), plus per-metric aggregation rules (`score` method, `worst_is`: `"low"` or `"high"`, and `bands`).

---

## Each video entry

| Key | Meaning |
| --- | --- |
| `path`, `reference`, `label` | Test video path, reference path, and display label (including variant suffixes like `[without film grain]`). Each video object also includes the media properties listed under [File details](#file-details). |
| `status` | `"ok"`, `"partial"` (some metrics failed), `"failed"`, or `"cancelled"`. |
| `error`, `error_code` | CLI only: reason a video was not compared ([Codes](#codes)). |
| `notes`, `note_codes` | CLI only: parallel arrays of human-readable notes and stable codes. |
| `gate` | CLI `--require` / `--fail-on-segments` only: overall `passed` bool and per-rule `checks` (`rule`, `metric`, `statistic`, `value`, `passed`, `why`). |
| `failed_metrics`, `failed_metric_codes` | Map of failed metrics to human reasons and (CLI) stable codes. |
| `from_saved_scores` | `true` if loaded from cache, `false` if freshly calculated, `null` for imported run files. |
| `alignment` | CLI `--align on` only (when durations differ): `outcome` (`aligned`, `offset`, `drift`, `uncertain`, `no_match`), `message`, `common_length_safe`, `offset`, `end_offset`, `drift_between_test_frames`, frame counts, `common_frames`, `head_frames`, `tail_frames`, `windows`, PSNR `checks`, and `from_saved`. |
| `stills` | CLI `--stills` only: array of `{frame, time, from, metrics, score, segment, reference, test, side_by_side}`. |
| `csv`, `frames_json`, `run_file`, `segment_files` | CLI only: resolved paths written for this video (additional CVVDP displays record their own under `cvvdp_displays`). |
| `film_grain` | Present when stream has film grain: `kinds`, `scored` (`"with"` / `"without"`), and `why_without`. |
| `compared_frames` | Number of frame pairs scored (maximum across metrics when subsampling). |
| `frame_sync` | Frame-sync verification: `status` (`no_mismatch_seen`, `may_be_out_of_sync`, `out_of_sync`, `in_sync`, `not_checked`), `note`, `compared_pairs`, `length_frames`, `reference_frames`, `test_frames`. |
| `vmaf_model` | Recorded VMAF model name. |
| `reference_crop`, `test_crop` | Active crop rectangles (`x`, `y`, `width`, `height`), or `null` for full frame. |
| `metrics` | Per-metric score and statistics objects (below). |
| `lead_frames` | Present when a frame lead is active: `source` and `test` skipped frames. Frame indices stay on the reference timeline (`ref[N]` vs `test[N - source + test]`). |
| `whole_file`, `scored_bit_rate` | `whole_file` indicates whether the entire test video was scored. When `false`, `scored_bit_rate` gives the packet bitrate (bps) of the scored portion for BD-rate. |
| `resolution_test` | For resolution tests: `{label, width, scaler}`; else `null`. |
| `variant_of` | Path of the primary entry when this row is a secondary variant (film grain twin, opposite scale direction, extra CVVDP display); else `null`. |
| `cvvdp_display`, `cvvdp_displays` | Active CVVDP display name and array of all evaluated displays (`display`, `score`, `display_parameters`, `cvvdp`, `from_saved_scores`, `timings`, `error`, `error_code`). |
| `settings`, `black_bars`, `metric_status`, `decode_plan`, `timings` | Recipe and execution provenance (below). `null` when loaded from imported `.metrics.json` run files (`decode_plan`/`timings` also `null` when fully answered from cache). |
| `weak_segments` | CLI `--segments` only: `conditions`, `left_out`, `combine`, `min_frames`, `merge_frames`, `ranges`, `segments` (`first_frame`, `last_frame`, `start_time`, `end_time`, `frames`, per-metric `min`/`max`/`mean`, `weak_by`, `condition_frames`), `segment_count`, `weak_frames`, `weak_seconds`, `weak_percent`, and `condition_counts`. |

### `metrics.<key>`

| Key | Meaning |
| --- | --- |
| `score` | Overall video score (`"inf"` for identical XPSNR / PSNR-HVS-M). |
| `frames` | Count of scored frames (or compared frames for CVVDP). |
| `median`, `stdev`, `min`, `max` | Distribution statistics across frames. |
| `worst_is` | `"low"` or `"high"`. |
| `worst_10_percent`, `worst_5_percent`, `worst_1_percent`, `worst_0.1_percent` | Tail percentiles. |
| `identical_frames` | Count of infinite-score frames (XPSNR / PSNR-HVS-M). |
| `percent_of_frames` | Share of frames (%) in each quality band. |
| `worst_frames` | Top 10 worst dips (1 s suppression): parallel arrays `frame`, `time` (s), `score`. |
| `per_second` | CVVDP only: per-second score statistics and `worst_frames`. |
| `computed_on`, `implementation`, `version` | Actual compute device (`"gpu"` / `"cpu"`), engine name (`libvmaf/vulkan`, `Vship/ssimulacra2`, etc.), and version. |

### `settings`, `black_bars`, `metric_status`, `decode_plan`, `timings`

- **`settings`:** `metrics`, `vmaf_model` / `vmaf_v1_model` / `vmaf_hdr_model` (`choice`, `model`, `id`), `custom_model_path`, `cvvdp` (`display`, `parameters`), `frame_subsample` (`asked`, `every_nth_frame`), `range` (plus `cvvdp_seconds`), `compared_frames` (`first`, `last`, `count`), `frame_pairing` (`"frame number"`), `scaling` (`direction`, `algorithm`, `compared_at`, `source`, `test`, or `resolution_test`), `decoding` (`gpu_decode`, `gpu_maker`, `vvc`), and `calculated_on` (requested compute targets).
- **`black_bars`:** `mode` (`auto`, `source`, `none`, `manual`), plus `source` and `test` objects (`compared`, `detected`, `adjusted`, `found_utc`, `found_before_run`, `detection_seconds`, `previews_decoded`, `previews_judged`, `too_few_judged`, `median_bars`, `shape_changes`, `bars_cut_before_rounding`).
- **`metric_status`:** Per requested metric: `status` (`calculated`, `saved`, `failed`, `cancelled`, `not run`, `not applicable`), plus `why` and code when not scored.
- **`decode_plan`:** Per pass: `metrics` and `decoders` (`source`, `test`: `cuda`, `d3d11va`, `videotoolbox`, `vulkan`, `vvdec`, or `software`, plus `source_why`/`test_why` when software).
- **`timings`:** `started_utc`, `seconds`, `paused_seconds`, and `passes` (`task`, `metrics`, `together`, `on`, `seconds`, `paused_seconds`, `setup_seconds`, `frames`, `fps`, `end`).

---

## File details

Included on `reference` and each entry in `videos`:

| Key | Meaning |
| --- | --- |
| `width`, `height`, `fps`, `codec`, `pixel_format`, `duration` | Video stream properties from FFmpeg. |
| `file_size`, `container` | File size in bytes and FFmpeg container name (e.g., `matroska,webm`). |
| `bit_rate`, `bit_rate_of`, `stream_bytes` | Video bitrate (bps) and source (`"video"`, `"estimate"` after subtracting other tracks/overhead, or `"file"`), plus container-recorded stream size. |
| `profile`, `level`, `bit_depth`, `chroma_subsampling` | Stream profile/level, bit depth, and chroma layout (e.g., `4:2:0`). |
| `colour` | Effective `range`, `matrix`, `transfer`, `primaries`, and `chroma_location`. |
| `writing_library`, `encoder`, `encoder_settings` | Container/stream encoder metadata tags when present. |
| `bitrate` | Whole-stream packet bitrate stats matching `bitrate --json`: `duration_s`, `frames`, `bytes`, `average_kbps`, `minimum_kbps`, `maximum_kbps` (`null` when disabled via `--bitrate-stats off`, cancelled, resolution test, raw YUV, or unread). |

---

## Codes

Every JSON error, metric failure, and note carries a stable machine-readable code alongside its human-readable text. Codes keep their meaning across versions; parsers should treat unknown future codes by their general category. `VideoMetricsLab-cli describe` exports this complete list as JSON.

Code kinds group issues for automated handling:
- `input` — Missing/unreadable file, truncated stream, or internal decoder failure.
- `request` — Invalid or unsupported combination of inputs and options.
- `alignment` — Auto-alignment failed, drifted, or did not match.
- `scoring` — Failure during calculation (`run_failed` / `calculation_failed`).
- `limit` — Stopped by `--video-timeout`.
- `hardware` — Missing required GPU (runtime GPU errors use `scoring` or `gpu_fallback`).
- `not run`, `not applicable` — Metric intentionally skipped (not a failure).
- `note` — Informational detail about fallbacks, guesses, or adjustments.

| Code | Kind | Where | Meaning |
| --- | --- | --- | --- |
| `no_match` | input | `error_code` | A pattern found no file. |
| `unreadable` | input | `error_code` | FFmpeg could not read the video (no such file, or not a video). |
| `no_metric` | request | `error_code` | None of the metrics asked for can be calculated for the video. Each metric's own code in `failed_metric_codes` says why (`no_gpu`, `needs_every_frame`, ...). |
| `not_comparable` | request | `error_code` | The two videos cannot be compared as asked: their lengths differ with `--align` off (with `--align on`, that is `not_aligned`), their frame rates differ, the range or leads are outside them, or a custom model file is missing, say. |
| `not_aligned` | alignment | `error_code` | Its length differs from the reference's and, lined up by content (`--align on`), it does not line up from the start: offset, drifting, not sure or not found (`alignment` says which), or the check failed or was stopped. |
| `run_failed` | scoring | `error_code` | The video's run failed as a whole, for a cause without a code of its own (`cut_short`, `decode_failed`): FFmpeg not usable or failing (a video FFmpeg could not decode among them), a setting refused at run time, a GPU failing with no fallback left. A video cut short is `run_failed` too where something else fails first: black-bar detection that finds no pictures in it, or a range wholly past its end. `error` says which. |
| `cut_short` | input | `error_code` | A video's pictures end long before the length its file states, so it was not compared: it may have been cut short when it was made or copied. With a range, fewer frames came back than the range holds, which a variable frame rate or a decoder that drops frames can cause too. Also where both videos run to their ends but fewer frames were compared than the frame counts both files state: no picture could be decoded for some of them, so one of the files may be damaged. `error` says how many frames could be compared. |
| `decode_failed` | input | `error_code` | VideoMetricsLab's own decoder, the only route left for the video's pictures (film grain FFmpeg cannot add, or a codec FFmpeg does not decode), began decoding them and failed: `error` says what it said. Where it failed otherwise (its process crashed or did not start), or failed while finding black bars, the video is `run_failed`. |
| `timed_out` | limit | `error_code`, `failed_metric_codes`, `metric_status` | `--video-timeout` stopped the video's run: what it had not finished. |
| `reference_unreadable` | input | `error_code` | The reference could not be read. |
| `no_test_video` | request | `error_code` | `--batch`: the reference's rows find only it. |
| `batch_unreadable` | input | `error_code` | The `--batch` list could not be read. |
| `list_unreadable` | input | `error_code` | The `--list` file could not be read, or says what this version cannot compare. |
| `settings_unreadable` | input | `error_code` | The `--settings` file could not be read, or the profile's own settings.json is there but could not be opened. |
| `calculation_failed` | scoring | `failed_metric_codes`, `metric_status`, `error_code` | The metric failed while it was calculated. |
| `needs_every_frame` | request | `failed_metric_codes` | CVVDP asked for with `--subsample` above 1. |
| `no_gpu` | hardware | `failed_metric_codes` | A metric calculated on the GPU only, and no GPU for it. |
| `not_planned` | not run | `metric_status` | Not run: no task was planned to calculate it. |
| `no_saved_score` | not run | `metric_status` | Window only, not run: a video shown from saved scores that has none for the metric. |
| `hdr_vmaf_colours` | not applicable | `metric_status` | Not applicable: HDR VMAF scores PQ (HDR10) video, with colours libvmaf converts, only. |
| `hdr_vmaf_resolution_test` | not applicable | `metric_status` | Not applicable: HDR VMAF is not calculated in resolution tests. |
| `aligned_by_content` | note | `note_codes` | Its length differs from the reference's, it lines up from the start (`alignment`), and its common length was compared. |
| `gpu_fallback` | note | `note_codes` | A GPU metric fell back, to the CPU or to stock Vship; or GPU decoding was turned off for the rest of the run after a GPU decoder failed, and the videos were decoded on the CPU. |
| `decoder_fallback` | note | `note_codes` | The app's own decoder (a GPU decoder, its software decoder or vvdec-vulkan) failed on the video once it was reading it, and the pass decoded it another way: through FFmpeg, or VVC with the app's VVdeC on the CPU. The decoder may have failed, its pictures may have failed its checks, or it may have refused what it found (interlaced video on the GPU, an error in the stream). The note says why. A decoder that declines a video before reading it (none for the codec, say) gives no note: FFmpeg decoding it is the usual path. |
| `wrong_scores_saved` | note | `note_codes` | The GPU's decoder was found wrong after scores of its pictures were saved, and their file could not be deleted, as another program may have it open: the note names the metrics. Calculate them again (`--recalculate`), as they would be taken for good. |
| `metric_left_out` | note | `note_codes` | A metric ticked by default in the app cannot be calculated, and was left out. |
| `not_applicable` | not applicable, note | `note_codes`, `metric_status` | A metric does not apply to the videos (its `metric_status` says why, with a more precise code such as `hdr_vmaf_colours` where there is one). |
| `colours_taken` | note | `note_codes` | A video with no colour tags is read with the other video's. |
| `colours_guessed` | note | `note_codes` | A video's colours were guessed (no tags, and none to take). |
| `film_grain_unknown` | note | `note_codes` | Whether a video has film grain could not be found out. |
| `film_grain_left_out` | note | `note_codes` | A video's film grain was left out of its score. |
| `sdr_display` | note | `note_codes` | HDR video, CVVDP modelled the app's default SDR display. |
| `near_miss_crop` | note | `note_codes` | The two videos' pictures were a few lines apart, and one was scaled to the other. |
| `shifted_crop` | note | `note_codes` | The test video was cut a few lines off the reference's picture when it was encoded (keeping lines of its black bars, lacking lines of its picture): only the picture both show was compared. |
| `frame_counts` | note | `note_codes` | Fewer frames were compared than the videos' length should have (`frame_sync` says more). |
| `resolution_test_width` | note | `note_codes` | A `--resolution-test` width is tested at another one: made even and kept within the widths the reference can have. |
| `long_cpu_run` | note | `note_codes` | SSIMULACRA2 or Butteraugli is calculated on the CPU (no GPU for them) over more than 10 minutes of video: many hours. The window asks first; the command line goes on. |
| `bitrate_unreadable` | note | `note_codes` | A video's or its reference's bitrate could not be read for its statistics (`bitrate` is null); the note says why. Its scores stand. |

**Additional command-specific codes:**
- `bitrate`: `no_match`, `unreadable`, `no_packets` (raw YUV; kind `input`).
- `bdrate`: `rates_unreadable` (`input`), `no_common_metric`, `no_common_sequence` (`request`).
- `target`: `rates_unreadable` (`input`), `no_metric_scores`, `no_sequence` (`request`); per-sequence `why_code`: `too_few_encodes`, `tied_scores`, `bad_number`.
- `diff`: `run_unreadable` (`input`).

---

## Per-frame scores as JSON

Written by `--frames-json` and GUI per-frame JSON exports (`format: "frames-1"`). Mirrors the per-frame CSV layout so you can load it directly with `pandas.DataFrame(doc["rows"], columns=doc["columns"])`.

| Key | Meaning |
| --- | --- |
| `app`, `version`, `commit`, `format` | Standard header (`format: "frames-1"`). |
| `reference`, `test`, `fps` | Input paths and comparison frame rate. |
| `columns` | Header list: `frame`, `time_s`, per-frame metric keys (`vmaf`, `vmaf_neg`, `psnr`, `ssim`, `xpsnr` first), plus `cvvdp_second_jod` and `cvvdp_video_jod` if scored. |
| `rows` | One array per frame in column order (`null` for blank cells, `"inf"` for infinite scores, `time_s` rounded to microseconds). |

---

## Score summary as JSON and CSV

Compact per-metric summary (`format: "score-summary-1"`) written by `--score-summary FOLDER` (`compare`, `saved show`, `report`) and GUI **Score summary** exports as `<reference>.score-summary.json` and `.csv`. Active columns match **Settings > Saved Results**.

| Key | Meaning |
| --- | --- |
| `app`, `url`, `version`, `commit`, `format` | Standard header (`format: "score-summary-1"`). |
| `columns` | Enabled columns in order (`median`, `stdev`, `min`, `max`, `worst_10`–`worst_0_1`, `bands`, `model`, `made`, `device`, `saved`). |
| `comparisons` | Array of `{label, test, reference, bitrate, scores}` where each score entry has `metric`, `label`, `score`, and the active columns. |

The CSV writes one row per metric (`Comparison`, `Metric`, `Score`, enabled columns, plus test bitrate columns).

---

## Worst frames as JSON and CSV

- **Single metric (`format: "worst-frames-1"`):** Written from the Worst Frames tab (**Save frames**). Contains `metric`, `dips` (requested count, up to 999), `ranges` (empty for whole video), and `worst_frames` (array of `{rank, frame, time, scores}`). CSV writes `rank`, `frame`, `time`, and one column per scored metric.
- **All metrics (`format: "worst-frames-report-1"`):** Written by full video exports (`<video> - worst frames.json` / `.csv`). Contains `dips` and `metrics` (array of `{metric, worst_frames}` in app metric order). CSV prepends a `metric` column.

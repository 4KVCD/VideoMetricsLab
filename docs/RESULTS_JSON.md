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
| `cancelled` | `true` if the run was canceled (always `false` in GUI exports). Completed scores are preserved. |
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
| `gate` | CLI `--require` / `--fail-on-segments` only: overall `passed` indicates that no rule failed under the selected policy. Check `evaluation` (`none`, `partial` or `complete`) to see how much was measured. Inapplicable checks have a null verdict unless `--require-evaluated` makes them fail. See per-rule `checks` (`rule`, `metric`, `statistic`, `value`, `passed`, `why`). For multiple CVVDP displays, each CVVDP check also includes `display` with the preset name. |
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
| `start_offset_frames` | Present when a start offset is active: `source` and `test` skipped frames. Frame indices stay on the reference timeline (`ref[N]` vs `test[N - source + test]`). |
| `whole_file`, `scored_bit_rate` | `whole_file` indicates whether the entire test video was scored. When `false`, `scored_bit_rate` gives the packet bitrate (bps) of the scored portion for BD-rate. |
| `resolution_test` | For resolution tests: `{label, width, scaler}`; else `null`. |
| `variant_of` | Path of the primary entry when this row is a secondary variant (film grain twin, opposite scale direction, extra CVVDP display); else `null`. |
| `cvvdp_display`, `cvvdp_displays` | Active CVVDP display name and array of all evaluated displays (`display`, `score`, `display_parameters`, `cvvdp`, `from_saved_scores`, `timings`, `error`, `error_code`). |
| `settings`, `black_bars`, `metric_status`, `decode_plan`, `timings` | Recipe and execution provenance (below). `null` when loaded from imported `.metrics.json` run files (`decode_plan`/`timings` also `null` when fully answered from cache). |
| `weak_segments` | CLI `--segments` only: `conditions`, `conditions_attempted`, `conditions_evaluated`, `frames_evaluated`, `left_out`, `combine`, `min_frames`, `merge_frames`, `ranges`, `segments` (`first_frame`, `last_frame`, `start_time`, `end_time`, `frames`, per-metric `min`/`max`/`mean`, `weak_by`, `condition_frames`), `segment_count`, `weak_frames`, `weak_seconds`, `weak_percent`, and `condition_counts`. |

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

- **`settings`:** `metrics`, `vmaf_model` / `vmaf_v1_model` / `vmaf_hdr_model` (`choice`, `model`, `id`), `custom_model_path`, `cvvdp` (`display`, `parameters`), `frame_subsample` (`asked`, `every_nth_frame`), `range` (plus `cvvdp_seconds`), `compared_frames` (`first`, `last`, `count`), `frame_pairing` (`"frame number"`), `scaling` (`direction`, `algorithm`, `compared_at`, `source`, `test`, or `resolution_test`), `decoding` (`gpu_decode`, `gpu_maker`, `vvc`), and `calculated_on` (requested compute targets; `vship` and `vship_in_use` name the Vship of SSIMULACRA2, Butteraugli, and CVVDP, or say `mixed`, and `vship_versions` names the one used for each).
- **`black_bars`:** `mode` (`auto`, `source`, `none`, `manual`), plus `source` and `test` objects (`compared`, `detected`, `adjusted`, `found_utc`, `found_before_run`, `detection_seconds`, `previews_decoded`, `previews_judged`, `too_few_judged`, `median_bars`, `shape_changes`, `bars_cut_before_rounding`).
- **`metric_status`:** Per requested metric: `status` (`calculated`, `saved`, `failed`, `cancelled`, `not run`, `not applicable`), plus `why` and code when not scored.
- **`decode_plan`:** Per pass: `metrics` and `decoders` (`source`, `test`: `cuda`, `d3d11va`, `videotoolbox`, `vulkan`, `vvdec`, or `software`, plus `source_why`/`test_why` when software).
- **`timings`:** `started_utc`, `seconds`, `paused_seconds`, and `passes` (`task`, `metrics`, `together`, `on`, `seconds`, `paused_seconds`, `setup_seconds`, `frames`, `fps`, `fps_basis`, `end`).
  `fps_basis` is `after_first_report` when at least 100 ms of active time and additional frames were observed after the first progress report. Short passes use `whole_pass`, including setup. A missing rate is `unavailable`. Neither rate isolates GPU kernel time. Older runs omit this field.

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
| `bitrate` | Whole-stream packet bitrate stats matching `bitrate --json`: `duration_s`, `frames`, `bytes`, `average_kbps`, `minimum_kbps`, `maximum_kbps` (`null` when disabled via `--bitrate-stats off`, canceled, resolution test, raw YUV, or unread). |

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
| `no_match` | input | `error_code` | Glob pattern matched no files. |
| `unreadable` | input | `error_code` | FFmpeg could not read the video (missing file or unsupported/corrupt media). |
| `no_metric` | request | `error_code` | None of the requested metrics can run on this video (see `failed_metric_codes` for per-metric reasons). |
| `not_comparable` | request | `error_code` | Videos cannot be compared as requested (mismatched duration with `--align off`, mismatched frame rate, out-of-bounds range/lead, or missing custom model). |
| `not_aligned` | alignment | `error_code` | Duration differs from the reference and content alignment (`--align on`) did not align cleanly (drift, uncertain, no match, or check canceled/failed; see `alignment`). |
| `run_failed` | scoring | `error_code` | Video scoring failed as a whole without a more specific code (e.g., FFmpeg failure, runtime setting rejection, or GPU failure with no fallback; see `error`). |
| `cut_short` | input | `error_code` | Decoded frames ended well before the stated duration, fewer frames returned than the range required, or fewer frames were compared than stored frame counts (possible truncated or damaged file). |
| `decode_failed` | input | `error_code` | VideoMetricsLab's built-in decoder (required for film grain or AV2) failed during decoding (see `error`). |
| `timed_out` | limit | `error_code`, `failed_metric_codes`, `metric_status` | Stopped by `--video-timeout` before completing. |
| `reference_unreadable` | input | `error_code` | Reference video could not be read. |
| `no_test_video` | request | `error_code` | `--batch`: rows for this reference matched only the reference itself. |
| `batch_unreadable` | input | `error_code` | `--batch` CSV file could not be read. |
| `list_unreadable` | input | `error_code` | `--list` file could not be read or uses features unsupported by this version. |
| `settings_unreadable` | input | `error_code` | `--settings` file or profile `settings.json` could not be read. |
| `calculation_failed` | scoring | `failed_metric_codes`, `metric_status`, `error_code` | Metric calculation failed during the run. |
| `needs_every_frame` | request | `failed_metric_codes` | CVVDP requested with `--subsample` > 1. |
| `no_gpu` | hardware | `failed_metric_codes` | GPU-only metric requested with no compatible GPU available. |
| `not_planned` | not run | `metric_status` | Not run: no task was planned for this metric. |
| `no_saved_score` | not run | `metric_status` | GUI only, not run: video loaded from cache has no saved score for this metric. |
| `hdr_vmaf_colours` | not applicable | `metric_status` | Not applicable: HDR VMAF only supports PQ (HDR10) video. |
| `hdr_vmaf_resolution_test` | not applicable | `metric_status` | Not applicable: HDR VMAF is not run for resolution tests. |
| `aligned_by_content` | note | `note_codes` | Duration differed from the reference; auto-aligned by content and scored over the common range. |
| `gpu_fallback` | note | `note_codes` | A GPU metric fell back to CPU or stock Vship, or GPU decoding was disabled for the rest of the run after a decoder error. |
| `decoder_fallback` | note | `note_codes` | An in-process decoder failed or rejected the stream mid-read (e.g., interlaced GPU video or stream error) and fell back to FFmpeg or CPU VVdeC. |
| `wrong_scores_saved` | note | `note_codes` | A GPU decoder produced bad frames after scores were cached and the cache file was locked; re-run with `--recalculate`. |
| `metric_left_out` | note | `note_codes` | A default-enabled metric could not run on this video and was skipped. |
| `not_applicable` | not applicable, note | `note_codes`, `metric_status` | Metric does not apply to these videos (see `metric_status` for the specific code). |
| `colours_taken` | note | `note_codes` | Untagged video inherited color metadata from the other video. |
| `colours_guessed` | note | `note_codes` | Neither video had color tags; default color metadata was assumed. |
| `film_grain_unknown` | note | `note_codes` | Could not determine whether the stream contains film grain synthesis. |
| `film_grain_left_out` | note | `note_codes` | Stream film grain was excluded from scoring. |
| `sdr_display` | note | `note_codes` | HDR video was scored with CVVDP using the default SDR display. |
| `near_miss_crop` | note | `note_codes` | Cropped dimensions differed by a few lines; one video was scaled to match. |
| `shifted_crop` | note | `note_codes` | Test video was cropped at a shifted offset relative to the reference; only the overlapping picture area was compared. |
| `frame_counts` | note | `note_codes` | Fewer frames were compared than expected from duration (see `frame_sync`). |
| `resolution_test_width` | note | `note_codes` | `--resolution-test` width was adjusted to an even value within the reference's valid bounds. |
| `long_cpu_run` | note | `note_codes` | CPU SSIMULACRA2 or Butteraugli over >10 minutes of video (will take hours; GUI prompts first, CLI proceeds). |
| `bitrate_unreadable` | note | `note_codes` | Bitrate stats could not be read (`bitrate` is `null`); metric scores are unaffected. |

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

# Architecture

Design boundaries, execution pipeline, persistence contracts, and UI rules for VideoMetricsLab (`cpp/`).

## Contents

- [Layer Boundaries](#layer-boundaries)
- [Metric Lifecycle](#metric-lifecycle)
- [Persistence Contracts](#persistence-contracts)
- [Playback and Threading](#playback-and-threading)
- [The window's interface](#the-windows-interface)
- [Asking and telling the user](#asking-and-telling-the-user)
- [Removing and deleting](#removing-and-deleting)
- [Exports](#exports)
- [Performance Rules](#performance-rules)

---

## Layer Boundaries

The C++ codebase is divided into five CMake targets:

| Target | Directory | Responsibility |
| --- | --- | --- |
| `vml_platform` | `cpp/platform` | OS-specific abstractions behind platform-neutral headers: subprocesses/pipes, dynamic libraries, console I/O, `PATH`, and GPU enumeration. |
| `vml_core` | `cpp/core` | Core engine: media probing, task planning, metric execution, cache/run persistence, and statistics. Links only `vml_platform` and `cpp/third_party` (no Qt or OS headers). |
| `vml_application` | `cpp/application` | Shared GUI/CLI orchestration above the engine: `video_reader.cpp`, `comparison_run.cpp`, comparison lists, stills, quality gates, background session threads, and file writes. |
| `vml_cli` | `cpp/cli` | Command-line frontend (`vml-cli` / `VideoMetricsLab-cli.exe`). |
| `vml_app` | `cpp/app` | Qt 6 desktop GUI (`VideoMetricsLab`) and Video Compare's native playback. |

**Enforced boundaries:**
- Shared rules belong in `vml_application` or `vml_core`, never duplicated in front ends. `SourceRules.ProjectSources` (`cpp/tests/unit/source_rules_test.cpp`) checks the exact list of direct includes of six engine headers in top-level `app` and `cli` sources (`ffprobe.h`, `crop_detect.h`, `metric_cache.h`, `saved_index.h`, `job_runner.h`, `film_grain_detect.h`).
- OS-specific code lives in `cpp/platform/*_{windows,posix,mac}.*` and vendor capabilities in `core/src/gpu_decoders.cpp`. `decoder_detection.cpp` probes the machine, and `hardware_decoding.cpp` chooses a route for each stream. Keep route names stable across platforms. `ffmpeg_decoder.cpp` translates routes into input options and the frame format used by the filter graph.
- `resources.cpp` resolves the resource root and shared library paths. Discovery, capability checks and loading must use the same paths. FFmpeg command-line tools have an independent search order in `ffmpeg_tools.cpp`.
- The FFmpeg decoder builds share their codec, parser and demuxer lists in `scripts/pins.json`. Hardware accelerators stay platform-specific. `cpp/ffmpeg.cmake` checks the library majors there against the vendored headers and supplies the filenames to both the linker and the runtime loader.
- Native helper DLLs (`native/` → `resources/native/`, sharing `native/decoder_abi.h`) and bundled libraries (`resources/tools/`) are loaded lazily at runtime.

### Dependencies at the engine boundary

Task planning, job results and CLI descriptions exchange device capabilities through `backend_facts.h`. These records have no dependency on the libraries used for probing. Targets that directly call a scorer opt into `vml_metric_abi` privately. Only decoder consumers link the `vml_decoder_contracts` include target. The two contracts carry include directories only. Keep decoder headers, in particular splot's call table, out of the frontend public include graph.

### Key module map (`cpp/core/src` unless noted)

| Concern | Main Files |
| --- | --- |
| Media metadata & geometry | `ffprobe.cpp`, `ffprobe_json.cpp`, `raw_probe.cpp`, `frame_counts.cpp`, `video.cpp`, `geometry.cpp`, `crop_detect.cpp`, `crop_sampling.cpp`, `crop_previews.cpp`, `crop_raw_previews.cpp`, `crop_keyframes.h`, `crop_placement.cpp`, `crop_boxes.cpp`, `model_select.cpp`, `resources.cpp` |
| Metric requests & planning | `analysis_request.cpp`, `options.cpp`, `task_plan.cpp`, `planned_gpu_checks.cpp`, `metrics.cpp` |
| Run execution | `job_runner.cpp` (`JobScheduler`), `job_run.cpp`, `job_result.cpp`, `yuv_scores.cpp`, `run_events.h` |
| Video state & progress | `video_state.cpp`, `state_writer.cpp`, `video_progress.cpp`, `typical_speeds.cpp`, `speed_history.cpp`, `video_view.cpp`, `video_words.cpp`, `wording.cpp`, `app/video_lines.cpp` |
| FFmpeg & routing | `ffmpeg_run.cpp`, `ffmpeg_process.cpp`, `watched_ffmpeg.h`, `gpu_pass.cpp`, `plan_routing.cpp`, `metric_places.cpp`, `ffmpeg_commands.cpp`, `run_checks.cpp`, `run_status.cpp`, `ffmpeg_tools.cpp`, `hardware_decoding.cpp`, `decoder_detection.cpp`, `gpu_decoders.cpp`, `ffmpeg_decoder.cpp` |
| Seeking & film grain | `range_seek.cpp`, `range_seek_proof.cpp`, `film_grain_detect.cpp`, `film_grain_scoring.cpp`, `grain_feed.cpp`, `native/grain/grain_decoding.h` |
| In-app metrics & GPU decode | `libvmaf.cpp`, `libvmaf_cpu.cpp`, `gpu_plan.cpp`, `gpu_vmaf_backend.cpp`, `gpu_vmaf.cpp`, `gpu_attempt.cpp`, `stream_reader.cpp`, `beside_scorer.cpp`, `vmaf_cuda.cpp`, `vmaf_vulkan.cpp`, `vmaf_v1_gpu.cpp` (+ `vmaf_v1_*.cpp`), `gpu_frames.cpp` (+ `decode_plan.cpp`, `decoder_choice.cpp`, `decoding_trust.cpp`, `decoder_library.cpp`, `packet_reader.cpp`, `keyframe_previews.cpp`, `annex_b.cpp`, `pair_pass.cpp`), `isolated.cpp` (+ `isolated_tasks.cpp`, `children_ahead.cpp`, `isolated_notes.cpp`, `child_errors.cpp`) |
| Perceptual metrics | `vship.cpp`, `vulkan_loader.cpp`, `vship_run.cpp`, `vship_pass.cpp`, `vship_pass_parts.cpp`, `perceptual_routing.cpp`, `perceptual_cpu.cpp`, `cpu_pair_scorer.cpp`, `ssimulacra2.cpp`, `butteraugli.cpp`, `perceptual.cpp`, `cvvdp.cpp` |
| Persistence & exports | `results.cpp`, `metric_cache*.cpp`, `saved_score_files.cpp`, `saved_context.cpp`, `score_validity.cpp`, `run_file.cpp`, `result_json.cpp`, `export_csv.cpp`, `output_names.cpp`, `settings.cpp` |
| Statistics & graphs | `stats.cpp`, `app/graph_panel.cpp`, `app/statistics_table.cpp`, `app/metric_page.cpp`, `app/readout_layout.cpp`, `app/floating_readout.cpp`, `app/metric_graph.cpp`, `app/graph_lines.cpp`, `app/line_statistics.cpp`, `app/chart.cpp`, `app/chart_drawing.cpp`, `app/hover_pacer.cpp`, `app/export_image.cpp` |
| Videos list & GUI runs | `app/rows_model.cpp`, `app/videos_table.cpp`, `app/row_cells.cpp`, `app/row_metrics.cpp`, `comparison_run.cpp`, `app/window_run.cpp`, `app/main_window_run.cpp`, `app/run_status.cpp`, `app/run_badge.cpp` |
| Video Compare & bitrate | `frame_extract.cpp`, `seek_timing.cpp`, `app/frame_compare_panel.cpp`, `native_playback.cpp`, `soundtrack_clock.cpp`, `app/native_pool.cpp`, `native_decoder.cpp`, `seek_skipping.cpp`, `decoder_mailbox.cpp`, `native_device.cpp`, `native_presentation.cpp`, `native_soundtrack.cpp`, `native_dav1d.cpp`, `video_playback.cpp`, `app/playback_worker.cpp`, `app/playback_status.cpp`, `bitrate.cpp`, `app/bitrate_panel.cpp` |
| Processes & cancellation | `cpp/platform/process.h`, `cancel.cpp` |

---

## Metric Lifecycle

1. **Media probing:** Videos are probed off the UI thread (`app/window_reads.cpp` → `video_reader.h` / `ffprobe.cpp`) and validated for comparability.
2. **Job planning:** Each row's options are snapshotted into a `VmafJob` (`vmaf_job.h`) and split into execution tasks (`plan_tasks`). When the app decodes frames internally and can share them without altering results, CPU PSNR/SSIM/XPSNR attach to the GPU VMAF pass (`pass_feeds_cpu_metrics` → `MetricTask::cpu_beside`) and GPU Vship/Vulkan metrics share VMAF's GPU decode pass (`feeds_vship`) to avoid decoding twice. Slow CPU-routed metrics (CPU MS-SSIM, CAMBI, CIEDE2000, SSIMULACRA2, Butteraugli) always run in separate CPU tasks so GPU passes never block on them.
3. **Cache lookup:** Saved scores are matched by comparison recipe and scientific metric parameters (`metric_cache.h`), independent of execution backend when implementations are equivalent. Tasks whose metrics are all cached are skipped.
4. **Queued execution:** The CPU queue runs one task at a time (each saturates CPU cores). The GPU queue packs compatible tasks within the GPU's memory and weight budget (`gpu_share.h`; doubled when *more GPU metrics at the same time* is enabled; serialized on integrated GPUs). All GPU scoring runs inside an isolated child process (`isolated.h`, launched with `--vml-isolated`) so driver/library crashes fall back cleanly to CPU without taking down the app.
5. **Results & UI:** Each task returns a `MetricResultSet` (`results.h`) with provenance. A set holds immutable series in insertion order. Copies share the arrays, and replacing or clearing a score leaves older graph snapshots intact. The GUI updates live, writes cache files on a dedicated writer thread (`app/file_writes.cpp`), and refreshes graphs.

Because runs snapshot row options at start, editing a row mid-run affects only the next run.

### Cache identity

Build the pair recipe once. Use `metric_spec` for the identity of an individual score. The GUI can enumerate available scores without opening a pair. The CLI asks for missing exact luma scores during lookup and adds companion planes to the save set only when it queues work.

Classify each new option before storing it. Check the on-disk hit and miss behavior in MetricCache as well as the serialized identity.

- **Score inputs** change the comparison recipe (active crop, resolved leads, range, scaling, grain) or metric request (model, sampling coverage, display, score-affecting implementation).
- **Execution settings** such as worker count, decoder vendor, GPU decode and VVC acceleration select how to produce the requested frames.
- **Derived state** such as verified range seeks, approximate alignment hints, inactive crop values, internal SSIM cadence and attached side scorers is specific to an attempt. Only the resolved score inputs belong in the cache key.

### Attempt ownership

1. The scheduler reserves work from requested keys. `PassSampling` keeps a full-rate input requirement distinct from each metric's exported samples. A CPU XPSNR lane needs every picture even when SSIM retains a longer interval.
2. Before each attempt, `GpuPlan::with_sides` selects the active participants without changing the requested plan. `PassRoster` snapshots the remaining keys for memory accounting and decoding. A transport retry keeps the roster. Removing a side scorer starts a different attempt.
3. A worker's frame count and column names must describe the complete binary file. `ScorePayload` validates names, exact-column membership and remaining bytes before allocating score vectors.
4. `job_retry.cpp` retains the pass history when an attempt fails. A decoder replacement also withdraws derived results, removes the stale failure and republishes any saved result that became visible. Cancellation never schedules replacement work.
5. `SubmissionFence` tracks both feeders before redirecting the first one and records an index only after successful queue submission. Recycle a direct slot on fence completion, including the last drain. A failed wait cannot authorize recycling. A copied input may be returned once both copies finish. If a feeder cannot be joined, keep its storage alive until the worker exits.

### Adding a metric

See [ADDING_A_METRIC.md](ADDING_A_METRIC.md) for the step-by-step checklist. Core principles:
- **Single source of truth (`core/src/metrics.cpp`):** Keys, labels, units, directions, sections, scorer types, chroma/temporal flags, and tooltip text live in the registry. `AddingAMetric.EveryMetricHasWhatItNeeds` enforces completeness across tables.
- **Default visibility:** New metrics default to **Specialized** (ticked but hidden on new and existing installs) unless approved as **General Purpose**.
- **Calibrated ranges only:** Tooltip score bands require a documented source (app calibration or authors' published scale).
- **Full integration in one change:** Y/U/V plane entries (if applicable), Saved Results, CLI `-m`/`all`/`--help`, `docs/RESULTS_JSON.md`, exports, graphs, Worst Frames, BD-rate, and all 20 translation catalogs (`scripts/i18n_catalog.py check`).

---

## Persistence Contracts

User data lives in `~/.videometricslab/` (or `VML_HOME`). Backward compatibility with v2.0 and earlier saved scores, run files, and settings is preserved (with `score_identity.h` invalidating only scores affected by real calculation fixes, and stock Vship vs. Vship-fast cached separately).

- **Run files (`.metrics.json`, format v2, `run_file.h`):** Store each metric independently with its own axis, values (`null` for missing frames), and provenance so differently sampled metrics round-trip accurately.
- **Per-metric score cache:**
  ```text
  <cache>/v2/<sha256 recipe hash>/context.json
  <cache>/v2/<sha256 recipe hash>/<metric>_<sha256 request hash>.npz
  ```
  Recipe hash covers file identities and comparison settings; request hash covers metric key, scientific parameters, frame coverage, and compatibility ID (excluding hardware/thread choices). Provenance fields (`made_by`, `saved_by`, `implementation_build`) are informational only.
- **SQLite cache index (`<cache>/saved_results.sqlite`, `saved_index.h`):** Accelerates Saved Results listings and moved/renamed/remuxed lookups (`recipe_directory`). The folders on disk remain the source of truth—corrupted or stale indices are safely rebuilt (`saved_results.stale` marker or **Rebuild index**). Uses a rollback journal (not WAL) so network-shared caches work safely across machines; waits up to 30 s for cross-process locks (2 s for quick lookups).
- **Settings (`settings.json`):** Edits funnel through `MainWindow::settings_changed`, which saves only changed keys off the UI thread (`SettingsWriter` → `Settings::save_changes`) by merging into the on-disk file so concurrent windows or CLI `settings import` preserve independent edits and unknown future keys.

---

## Playback and Threading

- **Video Compare:** Native playback (`app/native_pool.h`) runs one decoder per video (source + selected encode + neighbors), locks test frames to matching source frame numbers, syncs to the source audio clock, and presents natively in HDR (on HDR displays) or tone-mapped SDR. Unsupported streams fall back to FFmpeg.
- **UI thread responsiveness:** Probing, scoring, file writes (single serialized writer thread), and decoding run off the UI thread and deliver events via queued signals. Blocking calls are instrumented with `platform::blocking_call` (`vml/platform/blocking_calls.h`), logging `"Blocking call on the window's thread"` if accidentally invoked on the main thread (excluding intentional shutdown waits).

---

The window owns widget updates. `ReadBatches` tracks work that still blocks a comparison separately from background bitrate reads. It retires the reference batch before cancellation and checks each callback against the current batch ID even when the same path is selected twice. Video Compare owns the list of videos and selects the last common frame for playback. Native playback and the FFmpeg fallback share frame selection and a monotonic clock. Native playback can also follow the audio device clock.

### Native playback ownership

- `vml_native_player` builds one set of platform sources with the shared timeline, decoder, presentation queue and soundtrack. The app and native tests use the same FFmpeg headers. Playback checks the ABI of all five libraries before opening a stream.
- `NativeDevice` owns the GPU context. `NativeCodec` describes the decoder attached to that context, including format negotiation and seek behavior. The active decoder can change after opening a video. The pool gets the presenter name from the output and reports each stream's decoder separately.
- Each decoder owns one `NativeSurfaces`. It either retains a hardware picture or uploads a software picture. A hardware surface must keep its decoder slot until the last GPU read finishes. Both playback paths store a delayed video's first picture once at its actual reference frame number. Earlier reference frames reuse that picture, including during a seek. Failed scaling keeps the original surface. Failed import takes the decoder retry path.
- `NativePresentation` starts its thread after attaching to the host widget. The presenter waits for display capacity outside the device lock. Shutdown joins the thread before retiring platform state. Metal completion handlers retain submitted frames independently, and AppKit view removal runs on the main queue.
- The soundtrack worker owns its `SoundOutput`. The device reports elapsed time heard since the last reset. The shared player adds the file position and handles preroll, mute, seeking, and resampling. A pause keeps buffered sound. A seek discards it. If the speaker layout changes, an outstanding user seek wins over restoring the old position.

## The window's interface

The desktop UI uses **VML Modern** (`app/theme.h`, `theme.cpp`, `theme_colours.cpp`, `style_sheet.cpp`, `modern_style.cpp`), built on Qt Fusion with a theme-generated palette and application stylesheet. (Legacy VML Classic was retired in #249.)

Assign visual styling via `theme::set_role` rather than hardcoding styles or colors:

| Role | Purpose | Appearance |
| --- | --- | --- |
| `primary` | Main action of a tab (at most one per tab) | Accent fill |
| `danger` | Destructive action (delete/clear) | Danger color |
| `quiet` | Secondary text-only action | Frameless |
| `card` | Grouped box of controls (`theme::container`) | Framed card |
| `tile` | Metric score figure in a card | Raised rounded tile |
| `toolbar` | Control strip above/below a view | Raised strip |
| `separator` | Divider between toolbar groups (`theme::separator()`) | Border-colored rule |
| `segmented` | Pill tab bar (Settings sub-tabs, metric pills) | Accent active pill |
| `notice` | Inline banner (e.g., locked settings during run) | Tinted strip |
| `unboxed` | Group box containing cards | No outer frame/title |
| `footer` | Bottom action strip inside a card | Alternate surface |
| `title`, `hint` | Card heading / helper text | Semibold / muted |
| `choice` | Selectable option card (`checked` property) | Tinted + accent border |
| `segments` | Mutually exclusive toggle strip (e.g., Theme) | Sunken strip, raised active |

**Platform & accessibility rules:**
- **Windows High Contrast:** `theme::in_contrast_theme` maps every color to the 8 system contrast colors (`contrast_table`; verified by `Theme.EveryColourHasAContrastThemesColour`) and restores custom looks when disabled.
- **Custom Windows title bar (`app/title_bar_windows.h`):** Uses `Qt::ExpandedClientAreaHint` while preserving native frame shadow, snap layouts (`HTMAXBUTTON`), and system menu (`Alt+Space`). Handles `WM_NCHITTEST` for all coordinates to avoid Qt 6.12's `QTBUG-152532` double-click bug. Houses `TitleButtons` (progress `RunBadge` + hover `ProgressPanel`, theme menu, update badge); on macOS and in contrast themes, these sit at the right of the tab bar before **Export**.
- **Windows Text Size scaling:** `theme::apply_text_size()` scales application and per-class Qt fonts to match Windows Accessibility Text Size, and `theme::scaled(n)` scales pixel sizes ≥3 px (keeping 1–2 px borders crisp).
- **Screen readers:** Every interactive control must have an accessible name and role (`set_accessible_role` for custom-painted widgets, checked by `Appearance.ControlsHaveAccessibleNamesAndRolesOnEveryTab`).
- **UI checklist:** Use existing roles (or add stylesheet rules first—checked by `vml_appearance_tests`), build containers with `theme::container`, never hardcode colors, and verify both light and dark themes (`VML_UI_SNAPSHOTS`).

### Buttons that open a panel

Buttons that open menus (`setMenu`) or panels (`PopupPanel`, `app/popup_panel.h`—e.g., `MetricsPanel`, `ExportPanel`) must behave identically:

1. **Open on press** (`PopupPanel::open_on_press` connects `pressed`, not `clicked`) to eliminate release-click lag (~28 ms vs. ~135 ms).
2. **Stay visually pressed while open** (`PopupPanel::set_anchor`).
3. **Close cleanly** on a second press on the button (suppressing mouse replay even after `Esc`), an outside click (which still delivers to the clicked target), or `Esc`.

Never use a `QDialog` or ad-hoc popup for anchored panels. Non-user-triggered notices (like `UpdateNotice`) use an inline window frame so they don't steal keyboard focus. Register new panel buttons in `MetricsPanelInWindow.APressOpensThePanelAtOnce`.

---

## Asking and telling the user

Modal dialogs are a last resort. Follow these rules:

- **Status line & indicator:** One global status bar sits at the bottom of the window. Ongoing states go on the left (`show_status`), shown on the Videos tab only and empty when nothing is going on; action outcomes go on the right via `ExportIndicator` (`MainWindow::notify_done` / `notify_failed`). Successes fade (keeping layout space via `retainSizeWhenHidden`); failures and restart prompts stay until clicked. Never open a dialog just to say an action succeeded.
- **Restart-required settings (e.g., Language):** Prompt immediately with **Restart now** / **Later** (or show a persistent indicator note during an active run).
- **Disable impossible actions:** Disable unavailable buttons with an explanatory tooltip rather than letting users click into an error dialog.
- **Inline callouts (`Callout`, `app/callout.h`):** When a click cannot proceed (e.g., missing reference, no checked videos, no metrics), show a non-blocking callout pointing at the button with a direct fix action. `Callout::Sign::information` is for a one-time hint (more metrics under **Add/remove metrics**).
- **Queue early clicks (`WaitingNote`):** Clicking **Calculate metrics** while videos or GPU checks are still loading queues the run automatically instead of rejecting the click.
- **Two-click confirmation (`ClickTwice`, `app/click_twice.h`):** Reversible destructive actions (**Start over**, **Delete profile**, **Delete preset**) arm in the danger color on the first click and execute on the second.
- **Modals only when required:** Mid-action decisions, closing during a run, required input forms (raw stream FPS), irreversible disk deletion (`saved_deletion_message` with `Cancel` as default), and OS file dialogs.
- **Unified dialog layer (`Dialogs`, `AppDialog`):** Every modal goes through `app/dialogs.h` / `app/app_dialog.h` (enforced by `SourceRules.ProjectSources`). Never instantiate `QMessageBox`, `QInputDialog`, `QProgressDialog`, `QColorDialog`, `QErrorMessage`, `QFileDialog`, or raw `QDialog` directly.

---

## Removing and deleting

Use **"Remove"** for UI/session items and **"Delete"** strictly for files on disk:

- **Remove from view:** Uses the neutral circled **✕** (`RemoveMarkDelegate`, `app/table_widgets.h`) or **Remove selected** / **Remove all**—single click, no confirmation, never danger-colored (saved scores remain on disk). In Metric Graphs, only non-Videos rows (imported or from Saved Results) show **✕**.
- **Clear session (Start over):** Danger role with `ClickTwice` confirmation (deletes nothing on disk).
- **Delete files (saved results):** Danger role + danger confirmation dialog naming how many comparisons cannot be recalculated (`Cancel` default). Active-run items are disabled with an explanatory tooltip.

---

## Exports

All exports follow a two-door architecture (`issue #224`) with unified confirmation in `ExportIndicator` and collision-free numbering (`unique_output_names`—never silently overwriting existing files):

1. **Card quick save (`SaveButton`, `quick_save.h`):** Top-right corner of every exportable card. One click saves exactly what that card displays to the Export folder using **Quick saves** formats (JSON/CSV for data, PNG for graphs). Labels never name formats (`Save graph`, `Save statistics`) and collapse cleanly to icon+arrow in narrow windows. Its arrow / `Alt+Down` / right-click opens individual `{What} as {FORMAT}...` Save dialogs (`PanelExports`, JSON before CSV).
2. **Archive export (`ExportPanel`, `export_panel.h`):** Tab bar's **Export** button (and list right-click `Export this video's / the selected videos'...` plus optional after-run auto-export). Directly edits **Settings > Storage > Exports include** (`export_items`, `export_formats`, `export_zip`). Single-video exports write flat files; multi-video exports place per-video files in `<video>/` subfolders (`in_video_folders`) with combined reports/graphs at the top level.

### Adding an export

- **New data card:** Add a `SaveButton` (snapshotting state on click and writing on the file-writer thread via `QuickSaves::save`) plus `SaveButton::offer_on` Save-as items. Non-exportable lists must be explicitly marked `not_exported` (`Appearance.WindowRolesAndDataCards`).
- **New data kind or format:** Register in `export_item_keys` / `export_format_keys` (new formats default to ticked only for fresh installs, staying off in existing saved settings until enabled), share one core writer between GUI and CLI, add `vml-cli` support in the same change, document in `docs/RESULTS_JSON.md` and `docs/USER_GUIDE.md`, and update all 20 translation catalogs.
- Clipboard actions (*Copy as markdown*), diagnostic logs (*Export log*), and *Import run file...* are not exports.

---

## Performance Rules

- Store per-frame scores in flat `float` (32-bit) arrays, not per-frame objects.
- Downsample graph curves to one min/max pair per horizontal pixel column.
- Bound decode queues; never pre-decode an entire series of encodes ahead of playback.
- Choose hardware vs. software decoding per video independently.
- Measure CPU, RAM, GPU, and I/O separately before optimizing.
- No optimization may alter metric scores.

### Checking scoring changes

- Use `golden.py parity A B --strict` to require the full case manifest, or repeat `--require CASE` for a selected hardware matrix. No common cases or missing required cases return 2. Unexplained route changes return 1. Inspect score comparisons separately.
- For a structural smoke check, run the same full-rate 4K PQ comparison with `-m 3ssim,hdr_psnr,hdr_ssim,hdr_ms_ssim --frames 0-2 --no-cache`. Give each run a fresh folder with `--log-file FOLDER/route.log --frames-json FOLDER/out`. Check both with `python cpp/tests/structural_check.py A B --frames 3 --route "decoder writes Vulkan slots"` or `--route "mapped YUV420"`. The checker requires one complete export per folder. It compares the logged requests, decoder and scorer routes, adapter labels, frame positions, timestamps and scores. Two adapters with the same name need an independent device check.
- For Windows production measurements use MSVC builds, Python 3.11+ and psutil. Run
  `python cpp/tests/structural_run.py capture A CLI REF TEST --gpu nvidia --route "decoder writes Vulkan slots"`
  and repeat with a fresh directory B and the other CLI build. Use `--gpu intel --route "mapped YUV420"` for a mapped comparison.
  Run `python cpp/tests/structural_run.py compare A B`. Only change the CLI build within a pair. A smoke check
  (`--frames 3`) verifies routing but cannot produce a performance comparison. Use at least 512 frames per build.
  Launch to first pair uses the CLI's QPC marker. Whole-job FPS includes launch, decode and export. Input hashing
  warms the filesystem before launch. The collector samples the process tree about every 50 ms plus query overhead.
  CPU totals may miss short processes and final work, summed RSS may count shared pages twice and dedicated GPU
  bytes include all adapters for those processes. Peaks can be missed. Compare repeated alternating pairs with equal
  warm-up and background load. These are monitored application runs, separate from steady-state scoring.
- For RGB48 scoring throughput, append `--strict` to `vml_structural_bench` and capture stdout and stderr together. Require a successful exit. The developer check allows an absolute CPU/GPU difference of 0.00001 dB for HDR PSNR and 0.000001 for each similarity score. These thresholds do not affect application scores. Use identical lossy inputs, device, mask and batching for both builds. The first batch warms the scorer. `python cpp/tests/structural_check.py A.log B.log` compares at least 512 timed pairs and reports percentage changes. Its timer includes RGB upload and draining results. It excludes decoding and pipeline initialization. Keep launch-to-first-pair, whole-job time and GPU kernel timing separate.

- For CPU-only validation, use `--cpu --strict` with one to eight workers. The checker requires identical worker counts, SIMD targets and per-batch score hashes. It reports CPU seconds and scratch storage per worker separately. Scratch is not resident memory. Use process-tree RSS and device-specific allocation counters for actual memory comparisons.
- Run `python cpp/tests/verification_test.py` to exercise negative controls. Run `node scripts/embed_structural.cjs --check` with the pinned dependency on NODE_PATH to check both shaders without writing files.
- ETA uses observations for the same pass and device when available. Solo history has priority over estimated shares. A shared observation cannot evict the last real measurement. Legacy three-field metric records remain available for gap reports. Only explicit solo records and matching whole passes inform live ETA. Never present an inferred share as measured metric throughput.

# Architecture

## Boundaries

The app is C++ (`cpp`), in five parts, each a CMake target:

| Part | What it holds |
| --- | --- |
| `vml_platform` (`cpp/platform`) | What differs between systems: starting programs and their pipes, loading libraries, the console, the PATH, the GPUs. Its headers are the same on every system. |
| `vml_core` (`cpp/core`) | The engine: reading videos, planning and running the metrics, the saved scores and saved runs, statistics. |
| `vml_application` (`cpp/application`) | What the window and the command line share above the engine: reading videos (`video_reader.cpp`), a run (`comparison_run.cpp`), comparison lists, stills, quality gates, the session's threads and file writes. |
| `vml_cli` (`cpp/cli`) | The command line, `vml-cli` (`VideoMetricsLab-cli.exe` in the package). |
| `vml_app` (`cpp/app`) | The window, `VideoMetricsLab` (Qt 6), with Video Compare's native playback, which only the window uses. |

The window and the command line use the application layer and the engine;
neither of those uses a front end, and they link no Qt and no
operating-system headers, so the same code runs under both and on every
system. CMake holds that boundary: `vml_core` links only `vml_platform` and
its vendored libraries (`cpp/third_party`). A rule both programs follow
belongs in `vml_application` or `vml_core`, not in a front end: the test
`engine_includes` (`cpp/tests/check_engine_includes.cmake`) lists every
front-end include of the engine's lower-level headers (`ffprobe.h`,
`crop_detect.h`, `metric_cache.h`, `saved_index.h`, `job_runner.h`,
`film_grain_detect.h`) and fails on a new one. What one operating system or
GPU maker does goes behind `cpp/platform`, in a file of its own
(`*_windows.cpp`, `*_posix.cpp`, `*_mac.mm`) or in the decoder table
(`core/src/gpu_decoders.cpp`), so that a feature written once reaches every
system and maker: `OsBranches` (`cpp/tests/unit/os_branches_test.cpp`) lists
how often each file of the shared code branches on the OS (`#if _WIN32`,
`__APPLE__`, ...) or names a maker, and fails on a new branch.

The native libraries in `native` (C++ with a C API, built by the
`scripts/build_*.ps1` into `resources/native`) are loaded when first needed:
the GPU frame decoders and the software decoder (`native/decoder_abi.h`, which both sides include) and
Video Compare's Direct3D 11 presenter (`d3d11_tonemap.dll`). The bundled
libvmaf, Vship and FFmpeg's libraries are loaded the same way, from
`resources/tools`.

| Concern | Main files (`cpp/core/src` unless named) |
| --- | --- |
| Media metadata and geometry | `ffprobe.cpp`, `ffprobe_json.cpp`, `raw_probe.cpp`, `frame_counts.cpp`, `video.cpp`, `geometry.cpp`, `crop_detect.cpp` (the black bars found), `crop_sampling.cpp`, `crop_previews.cpp`, `crop_raw_previews.cpp` and `crop_keyframes.h` (the pictures they are found from), `crop_placement.cpp` (the test video's place), `crop_boxes.cpp` (their boxes' arithmetic), `model_select.cpp` |
| Metric requests and planning | `analysis_request.cpp`, `options.cpp`, `task_plan.cpp` (`plan_tasks`), `planned_gpu_checks.cpp` (the GPU checks a plan reads) |
| A run of the planned videos | `job_runner.cpp` (`run_jobs`, `JobScheduler`: the CPU's and the GPU's queues), `job_run.cpp` (one video's tasks), `job_result.cpp` (the result they make), `yuv_scores.cpp`, `run_events.h` (what it reports) |
| What a running video does, and what is said of it | `video_state.cpp` (its state: passes and metrics), `state_writer.cpp` (its only writer), `video_progress.cpp` with `typical_speeds.cpp` and `speed_history.cpp` (its percent and time left), `video_view.cpp` (what is shown of it, as facts), `video_words.cpp` and `wording.cpp` (its words); `app/video_lines.cpp` (its lines in the window) |
| FFmpeg's runs | `ffmpeg_run.cpp`, `ffmpeg_process.cpp` (FFmpeg's processes, each a `WatchedFfmpeg`, `watched_ffmpeg.h`), `gpu_pass.cpp` (the GPU's pass, here or in a process of its own), `plan_routing.cpp` (which pass scores each metric), `metric_places.cpp` (which the app scores itself, and which follow VMAF's place), `ffmpeg_commands.cpp` (FFmpeg's commands and filter graphs), `run_checks.cpp` (the pair checks, a run's range and frames, short runs), `run_status.cpp` (status texts and JSON), `ffmpeg_tools.cpp`, `hardware_decoding.cpp` |
| What each GPU maker's decoder can do | `gpu_decoders.cpp`: one row per decoder, which features ask rather than compare a maker's name |
| A range late in a video | `range_seek.cpp`, `range_seek_proof.cpp` (`plan_range_seek`): seeks only where the file proves its frames' numbers (`VML_RANGE_SEEK=0` turns it off) |
| Film grain | `film_grain_detect.cpp` (what a stream describes), `film_grain_scoring.cpp` (scored with or without it), `grain_feed.cpp` (a video's pictures decoded by the app and fed to FFmpeg); `native/grain/grain_decoding.h` (which decoder adds it) |
| Metrics calculated in the app | `libvmaf.cpp` (the bundled libvmaf), `libvmaf_cpu.cpp` (PSNR, SSIM, XPSNR), `gpu_plan.cpp` (what a pass scores), `gpu_vmaf_backend.cpp` (which code scores VMAF on this PC's GPU), `gpu_vmaf.cpp` (the passes the app decodes), `gpu_attempt.cpp` (the pass FFmpeg decodes, its frames read by `stream_reader.cpp`), `beside_scorer.cpp` (the metrics scored beside a pass's own), `vmaf_cuda.cpp`, `vmaf_vulkan.cpp`, `vmaf_v1_gpu.cpp` (VMAF on the GPU; VMAF v1's with `vmaf_v1_model_options.cpp`, `vmaf_v1_features.cpp`, `vmaf_v1_pass.cpp`, the pass over a pair, and `vmaf_v1_check.cpp`, the check of the GPU), `gpu_frames.cpp` (decoding, with `decode_plan.cpp`, `decoder_choice.cpp`, `decoding_trust.cpp`, `decoder_library.cpp`, `packet_reader.cpp`, `keyframe_previews.cpp`, `annex_b.cpp` and `pair_pass.cpp`, the pass over a pair), `isolated.cpp` (the process of its own they run in: the parent's side; `isolated_tasks.cpp` the child's, `children_ahead.cpp` the ones started ahead of their passes, `isolated_notes.cpp` what the two sides tell each other of the videos, `child_errors.cpp` a child's error) |
| SSIMULACRA2, Butteraugli, CVVDP | `vship.cpp`, `vulkan_loader.cpp` (which GPUs Vulkan lists), `vship_run.cpp`, `vship_pass.cpp` (on the GPU; `vship_pass_parts.cpp`: which frames and layouts it scores, and its results), `perceptual_routing.cpp` (where each is calculated), `perceptual_cpu.cpp`, `cpu_pair_scorer.cpp`, `ssimulacra2.cpp`, `butteraugli.cpp` (on the CPU, the app's own engines), `perceptual.cpp`, `cvvdp.cpp` |
| Metric registry | `metrics.cpp` |
| Results and persistence | `results.cpp`, `metric_cache.cpp` (with `metric_cache_load.cpp`, `metric_cache_lookup.cpp`, `metric_cache_maintenance.cpp`; `saved_score_files.cpp`: a score's own file; `saved_context.cpp`: a comparison's `context.json`; `score_validity.cpp`: which saved scores still hold), `run_file.cpp`, `result_json.cpp`, `export_csv.cpp`, `output_names.cpp` (what exported files are called), `settings.cpp` |
| Statistics and graphs | `stats.cpp`; `app/graph_panel.cpp`, `app/statistics_table.cpp`, `app/metric_page.cpp` (a metric's page), `app/readout_layout.cpp` and `app/floating_readout.cpp` (its readout's text and panel), `app/metric_graph.cpp` (a result's line, and an export's graphs, drawn without the tab), `app/graph_lines.cpp` (its lines' frames, times and figures), `app/line_statistics.cpp`, `app/statistics_table.cpp`, `app/chart.cpp`, `app/chart_drawing.cpp`, `app/hover_pacer.cpp`, `app/export_image.cpp` (Graph as PNG) |
| The Videos list | `app/rows_model.cpp` (the rows and the reference), `app/videos_table.cpp` (the table, the only code that changes the rows), `app/row_cells.cpp` (what each cell shows), `app/row_metrics.cpp` (the rows' metric rules) |
| The window's runs | `comparison_run.cpp` (the run, as the command line's), `app/window_run.cpp` (its bookkeeping: jobs, counts, clock, progress), `app/main_window_run.cpp` (its events on the rows, graph and status line), `app/run_status.cpp` (what is shown of it), `app/run_badge.cpp` (the progress button) |
| Still comparison | `frame_extract.cpp`, `seek_timing.cpp` (where a frame is sought), `app/frame_compare_panel.cpp` |
| Native playback | `native_playback.cpp`, `soundtrack_clock.cpp`; `app/native_pool.cpp`, `native_decoder.cpp`, `decoder_mailbox.cpp` (what passes between a decoder's thread and the window), `native_device.cpp`, `native_presentation.cpp`, `native_soundtrack.cpp`, `native_dav1d.cpp` |
| FFmpeg playback fallback | `video_playback.cpp`, `app/playback_worker.cpp` |
| What playback is doing, and its texts | `app/playback_status.cpp` |
| Bitrate analysis | `bitrate.cpp`, `app/bitrate_panel.cpp` |
| Processes and cancelling | `cpp/platform` (`process.h`), `cancel.cpp` |

## Metric lifecycle

1. The window reads the reference and the test videos off its thread
   (`app/window_reads.cpp` on the Session's `video_reader.h`, `ffprobe.cpp`)
   and checks they can be compared.
2. A run takes each row's options as they are into a `VmafJob`
   (`vmaf_job.h`): the two videos, the options, the metrics asked for, and
   the tasks that calculate them (`plan_tasks`). A task is the part of a
   video's metrics one program calculates in one place: FFmpeg's metrics on
   the CPU (PSNR, SSIM and XPSNR in the app where it decodes the videos
   itself), VMAF, NEG and v1 on the GPU, Vship's metrics on the GPU, and
   SSIMULACRA2 and Butteraugli set to the CPU, by the app's engines. Where
   the app decodes a video on the CPU, or both on a GPU whose pictures reach
   them as in their own run (`pass_feeds_cpu_metrics`), PSNR, SSIM and XPSNR
   join the GPU's VMAF task (`MetricTask::cpu_beside`) and are scored from
   its frames. Metrics with a GPU route that run on the CPU (MS-SSIM, CAMBI,
   CIEDE2000, SSIMULACRA2 and Butteraugli; HDR VMAF and VMAF YUV's U and V
   without the Vulkan engine) never do: they are slow there, so they have
   tasks and decoders of the CPU's, and the GPU's passes do not wait for them.
3. Saved scores are looked up by the request's identity (`metric_cache.h`):
   the comparison recipe and each metric's request, not where or how it is
   calculated. A saved score fills in its metric, and a task whose metrics
   are all saved is left out.
4. The CPU's queue runs one task at a time (a task on the CPU already uses
   every core). The GPU's runs a video's tasks side by side while the
   weights beside the heaviest and the memory of all fit one GPU pass
   (`gpu_share.h`; twice the weight with Settings' "more GPU metrics at the
   same time", one task at a time on an integrated GPU); each scores as it
   would alone. GPU work runs in a process of its own (`isolated.h`): a
   crash in libvmaf, Vship or the GPU's driver ends that process, not the
   run, and FFmpeg's filters then calculate VMAF and the others on the CPU,
   and the app's engines SSIMULACRA2 and Butteraugli.
5. Each task's scores come back as a `MetricResultSet` (`results.h`): each
   metric's frame or sequence result, with its provenance.
6. The window shows each result as it arrives, saves its scores off its
   thread (`app/file_writes.cpp`), and draws the graphs.

A run works on its own copy of each row's options: a row edited while it
runs changes the next run, not this one. A finished result is attached only
to the row, source and settings it was calculated for.

### Adding a metric

The steps, in order: [ADDING_A_METRIC.md](ADDING_A_METRIC.md). The rules
behind them:

**How a metric is scored is in its registry entry** too: what can score it
(`MetricScorer`), the GPU/CPU choice it follows, whether it reads the frames
around a frame and the U and V planes. The functions that ask
(`is_cpu_metric`, `scored_in_app`, `follows_vulkan_engine`,
`is_perceptual_metric`...) read the entry; none lists metrics by name, but
for VMAF YUV, made of VMAF's and its own U and V's scores. Measured numbers
and orders stay in tables of their own (`metric_costs`, `cpu_features`,
`column_keys`), and `AddingAMetric.EveryMetricHasWhatItNeeds` names each one
a metric is missing in.

**The registry entry is the only source** (`metrics.cpp`) of its key, labels,
column header, unit, direction and bands, and in `guides` of the few words
beside its name and its tooltip text (`metric_guide`). Add/remove metrics,
Settings > Metrics' Default metrics (`MetricList`) and the column header's
tooltip (`metric_tip`) read them, and the user guide says the same; nothing
is written twice.

**Its section and first state come from its entry** (`section`). A new
metric is Specialized unless the maintainer agrees it is general purpose.
Specialized metrics start ticked but hidden, in new settings and in saved
ones (`metrics_hidden_at_first`; `hide_new_metrics`, by `listed_metrics`),
so showing it is enough to calculate it. A general-purpose metric starts
shown, ticked by its `default_compute_<key>`: unticked where most videos
would fail it, as HDR VMAF is (PQ videos only).

**Ranges only with a source:** the app's own calibrated bands (its
thresholds) or the metric's authors' published scale, with the source named
in `ranges_source` and in a comment beside the numbers. Without one, the
tooltip says what it measures, its unit and which way is better, and gives
no ranges. The line on grainy film against clean content, the lists'
footer, applies to every metric.

**A plane-weighted (YUV) metric** also gets its Y, U and V entries
(`plane_of`), shown with *Y, U and V of the YUV metrics*: no tick of their
own, outside the count and Settings' default metrics, their headers'
tooltips from their metric's text. They are entries of `metrics()` too: a
count or list made from it says whether it wants them.

**Saved Results takes it with nothing to add:** its scores' column shows
every metric a comparison has saved (never a plane, which is saved in its
metric's file), and scrolls where they are more than it holds
(`SavedResultsPanel.TheScoresColumnHoldsEveryScoreThreeCardsARow`).

**The command line by default:** its `-m` key and its place in `all` (or
why it is left out, as HDR VMAF is), `--help`'s text, and its JSON key in
`docs/RESULTS_JSON.md`, in the same change.

**Everywhere else it shows,** in the same change: exports, Metric Graphs
and Worst Frames, Weak segments' conditions (its thresholds), BD-rate, and
its text in all 20 catalogs (`scripts/i18n_catalog.py check`).

## Persistence contracts

A user's saved scores, saved runs and settings carry over from earlier
versions: files of v2.0 and before are read too, and the format is still
theirs. (SSIMULACRA2, Butteraugli and CVVDP scores saved on
the GPU by earlier versions, with Vship 5.1, are kept for videos set to stock
Vship (the window's "Vship Vulkan", "Vship HIP" and "Vship CUDA", which share their scores), as its own; videos set to the
app's own Vship ("GPU"), whose scores differ a little, calculate theirs. Those of a pair a later colour fix reads
otherwise are calculated again: score_identity.h.)

Saved runs are `.metrics.json` files (format v2, `run_file.h`): each metric
serialized on its own, with its kind, its frame or time axis where it has
one, its values and its provenance, so that metrics sampled differently
round-trip without being flattened into one table. A missing frame value is
JSON null.

The saved scores are kept per metric:

```text
<cache>/v2/<sha256 recipe hash>/context.json
<cache>/v2/<sha256 recipe hash>/<metric>_<sha256 request hash>.npz
```

The recipe hash takes both files' identities (full path, size and
modification time: `file_identity`) and the comparison recipe; the request
hash the metric's key, its scientific parameters, its frame coverage and its
implementation compatibility ID. Where and how a metric is calculated (GPU
or CPU, the GPU's maker, threads) is left out, so a score calculated one way
stands for the other wherever the implementations declare themselves the
same. A damaged file is a miss for its metric only.

Each score's provenance says which build of the app calculated it
(`made_by`, "2.4 (0123456789ab)": the version and the commit,
`vml/build_info.h`), kept as it was when the score is saved again; a
`context.json`, a saved run and the JSON exports say which build saved them
(`saved_by`, `commit`). A score FFmpeg made also names FFmpeg's build as it
prints it (`implementation_build`, "9.1-full_build-www.gyan.dev"), since
`implementation_version` ("ffmpeg 9.1") is the same for every 9.1 build. They
are history only: no lookup reads them, so an older app reads these files as
before.

The saved comparisons are listed (the Saved Results tab, Settings > Saved
Results, `vml-cli saved`) from an index beside them, `<cache>/saved_results.sqlite`
(`saved_index.h`; SQLite, vendored in `cpp/third_party/sqlite`): each
comparison's folder name, label, videos, time, size and score files, and
what its `identity.json` and `context.json` recorded of its files and
recipe. The lookups for files renamed, moved or remuxed (`recipe_directory`)
take those records from it once it exists, rather than reading both files
of every folder once a session (before the first listing makes it, they
read the files). A lookup only reads the index, waiting at most 2 s for
another process's lock: a folder it does not have yet, or one with a
change begun and not yet told (or not read whole), is read from its files,
and all of them are while a change the index could not take is not yet
read in. It is an index, not a store: the folders stay what the scores are, and the index can always be
made again from them (a damaged file, an index of another form, Settings >
Saved Results > Rebuild index; damage found by any read or write deletes
the file). Every writer in core marks a folder before changing it and
updates the index after (`changing`, `changed`, which reads the folder under
the write lock; Delete and Delete all mark too); a change the index cannot
take (a read-only file, one held open, a disk all but full) leaves an empty
`saved_results.stale` beside it, and the next listing that can use it reads
every folder; a mark left by a crash has the folder read again at every
listing (for a day). Each folder's changes are counted, and a listing,
which reads folders outside the lock, writes a folder only where none
was counted since it read it, so a change made meanwhile is never
overwritten by its older reading (a listing loads only the folders with a
change going on; a Delete forgets the rest of a folder's count). Each listing reads the cache folder's names once, to
read in folders made by other programs and drop those deleted (a cache
folder it cannot open or reach, as a junction whose target is away, leaves
the index as it is; the window's listings and Settings' count can be
stopped, and are when the window closes); a folder with a file
that could not be read (held open by another program) is read again at the
next listing, even after a reading of every folder for the marker; a change another program makes *inside* a folder is seen
only after a rebuild. Each use of the index waits 30 s in all for other
processes' locks, SQLite's waits and the retries at opening together. A
rollback journal wherever the index is used from,
with every commit on the disk before it returns: SQLite's write-ahead log
cannot be shared over a network, and a cache can be used both on the PC
that holds it and from another over the network.

User data lives under `~/.videometricslab/` (settings, the saved scores by
default, the log), whatever folder the app runs from.

Every edit of the window's settings, in any tab or in Settings itself, ends
in `MainWindow::settings_changed`: it has the settings saved where they differ
from those last saved (`changed_settings`, by the file's keys), and shows the
change again in each view that shows those keys (the Worst
Frames tab's profiles, the video names, Saved Results' scores, the Settings
panel's controls for an edit made elsewhere). A view showing a setting reacts
to its keys there, not at the place that edited it.

The save runs off the window's thread (`SettingsWriter`): what has changed since
the writer's last save is put into `settings.json` as it is on the disk now
(`Settings::save_changes`), so that a second window or the command line's
`settings import` beside it keeps its own changes. The same setting changed in
both is the last one's, and a list is one setting: of two weak segment profiles
added in two windows, the one saved first is lost. An import writes every
setting it takes. What this version does not know, or can't read, stays in the
file. There is no lock: the file is read again before each try of taking its
place, but two saves within the same few milliseconds can still lose one. A
version before this one writes all its settings at each save and at its close,
and drops those it does not know. Edits made during a write
are saved together after it. What says that an edit was saved, or that it was
not, waits for the writer (`when_settings_saved`); the close and the import of a
settings file wait for it too. A `settings.json` another program holds open takes
up to 4 seconds (1 to read it, 3 to replace it), with the window shown as
"Finishing up" where it is closing. A close that could not save says so, unless
only the window's place was lost; each failed save is in the log.

## Playback and threading

Video Compare plays a pair natively where it can: one decoder per video
(the source, and the selected test video with its neighbours), each test
frame paired with the source frame of the same number before the one
presenter draws either, in time with the source's soundtrack
(`app/native_pool.h`). Where native playback cannot play a pair, the frames
come from `ffmpeg.exe`. HDR shows as HDR on a display in HDR mode, and is
tone mapped to SDR on any other, or when the user chooses HDR to SDR.

Work that takes time (reading videos, runs, file writes, playback's decoding)
runs off the window's thread and reports with queued signals, so the window
sees events on its own thread, in the order they were sent. File writes run
on one thread of their own, in the order they were asked for, and closing
the window ends the run and waits for them.

A call that waits for something else on the window's thread freezes the
window. The calls that wait (a program run to its end or read to its end,
an HTTP request, the waits for video reads, file writes, a run or a frame
step's side thread) say so with `platform::blocking_call`
(`vml/platform/blocking_calls.h`), and the window's `main` logs each kind
made on its thread once, as "Blocking call on the window's thread". The
destructors' waits and closing's timed wait for file writes are not told:
they wait on purpose. Work done on the thread itself (a database query, a
file parsed) is not labelled, so it is not caught.

## The window's interface

The window's interface is VML Modern (`app/theme.h`; `app/theme.cpp` applies
it, with the colours and looks in `theme_colours.cpp`, the style sheet in
`style_sheet.cpp` and the style in `modern_style.cpp`): Fusion, with a
palette and one application style sheet made from Modern's colours and the
accent. It follows light and dark. (VML Classic, the system's own style,
was retired in #249; a setting saved as Classic opens in Modern.) What a
widget is drawn as comes from the style sheet, from a role it is given
with `theme::set_role`:

| Role | For | In Modern |
| --- | --- | --- |
| `primary` | the one action a tab is for (Calculate metrics, Play) | the accent |
| `danger` | an action that removes something | the danger colour |
| `quiet` | a lesser action, read as text | no frame |
| `card` | a box of controls that belong together | a card, as group boxes are |
| `tile` | a figure in a card, such as a saved score | a raised, rounded tile |
| `toolbar` | a strip of controls above or below a view | a raised strip |
| `separator` | a line between a toolbar's groups (`theme::separator()`) | a line of the border colour |
| `segmented` | a tab bar of a few choices, and its tab widget (Settings' sections, Metric Graphs' metrics) | a row of pills, the current one in the accent |
| `notice` | a label set apart: what a run locks, say | a tinted strip |
| `unboxed` | a group box that only holds cards | no box, no title: its cards are the boxes |
| `footer` | a strip of buttons along a card's bottom | a strip of the card's alternate colour |
| `title`, `hint` | a card's title and the line beside it | semibold; muted |
| `choice` | a frame picked as a whole, with a `checked` property (Settings' interface cards) | a raised card, the one picked tinted and edged in the accent |
| `segments` | a row of checkable buttons, one of a few (Settings' Theme) | a sunken strip, the one picked raised |


In a Windows contrast theme (Settings > Accessibility > Contrast themes),
VML Modern draws in the theme's colours alone (`theme::system_contrast`,
`theme::in_contrast_theme`): every colour name of `modern_colour`,
`theme::color`, the charts and the style sheet maps to one of the eight
the theme sets (`contrast_table` in `app/theme_colours.cpp`: surfaces the
background, edges and text the text, disabled things gray text, what is
pointed at or selected the highlight and its text, links the link,
buttons the button colours). Settings' theme, looks and accent are kept
for when it is off. A colour name added later needs a row there:
`Theme.EveryColourHasAContrastThemesColour` fails without one. Turning a
contrast theme on or off while the app runs restyles the window
(`MainWindow::apply_theme_colours`, on the `ThemeChange` Windows sends).

VML Modern on Windows draws the window's title bar itself (`app/title_bar_windows.h`,
`TitleBar`, the window's menu widget). Qt's `Qt::ExpandedClientAreaHint`,
asked for with no title or buttons of Qt's own, gives the app the window's
area up to its top edge while the system's frame stays: its shadow, rounded
corners and resize edges. `TitleBar::attach` gives back the window styles
Windows' own behaviours look for (double-click to maximize, snapping, the
taskbar's minimize), and the window's `nativeEvent` hands its messages to
`TitleBar::native_event`. That answers `WM_NCHITTEST` for every point of the
window: the edges resize (unless maximized), the maximize button is
`HTMAXBUTTON` (so Windows 11 shows its snap layouts over it, and the button's
hover comes as non-client messages), the bar's other buttons are client, the
rest of the bar is caption, and the window's contents are client. It must
answer everywhere: left to Qt, `QWindowsWindow::handleNonClientHitTest`
makes a mouse press or release of its own for such a window whenever the
buttons' state has changed (Qt 6.12, QTBUG-152532), so every click came twice, a button's
menu closed as it opened and double clicks went unseen. It also shows the system menu for
Alt+Space, the icon and a right-click, with Minimize and Maximize enabled
(Qt's own menu for Alt+Space would have them off). The bar is made when the
window is built, and not in a contrast theme, where the system's colours
belong. Its three buttons
(`TitleButtons`: a run's progress, the theme, an update) are there on
every system: in the bar, or at the tab bar's right end where there is none,
before the Export button, which is the tab bar's last. The progress button is
always there; what it shows (Ready, the run's progress, Done or Cancelled
until the ticks change) is `RunBadge`'s (`app/run_badge.h`). Its details
are in a panel of the app's own under it (`ProgressPanel`,
`app/progress_panel.h`), not a QToolTip: it opens as a tooltip does, stays
while the pointer is on the button or on it, never times out, and is sized
to each update's text.

The window follows Windows' Text size (Settings > Accessibility > Text
size). Windows does not enlarge the system font Qt gives the app with it,
so `theme::apply_text_size()` reads it (`system_text_scale`) and sets the
application font, and Qt's per-class fonts for tables, headings, menus and
tooltips, at that scale: once the style is set, after each style sheet is
set (setting one reads Windows' class fonts again), and on a ThemeChange.
VML Modern's own sizes follow: `theme::text_scale()` is the application
font against the system's own (the font Qt gave the app at the start, so
100 % is whatever the system uses), and `theme::scaled()` multiplies a
size by it. The style sheet is
made at that scale (`scaled_sheet`: sizes of 3 pixels or more; thin lines
stay thin), as are containers' margins, tick boxes, the title bar and the
row marks. A size the app sets in pixels for something that holds text is
written `theme::scaled(n)`. A new text size while the app runs is a font
change, which restyles the window as a theme change does.

When you add to the window:

- **Give a new control its role where one fits.** Most controls need none.
  A tab has at most one `primary`.
- **A role is one of the table's.** A new one needs its rule in
  `modern_style_sheet` first. `vml_appearance_tests` fails on a role the
  style sheet doesn't style: misspelt, or added without its rule.
- **Room by role.** A card, a toolbar or a footer is built with
  `theme::container`, whose margins are the role's at the text size in use.
- **Colour nothing in a panel by hand.** A colour comes from the palette, from
  `theme::color`, or from a role. Anything else misses the looks and the
  contrast themes.
- **Look at the change in light and dark.** `vml_appearance_tests` saves
  every tab in each when `VML_UI_SNAPSHOTS` names a folder
  (`CONTRIBUTING.md`).

### Buttons that open a panel

A button that opens a menu or a panel behaves as a Qt button's menu does,
whichever it opens. A menu set with `QPushButton::setMenu` or
`QToolButton::setMenu` does all of this already (the title bar's theme
button). A panel is a `PopupPanel` (`app/popup_panel.h`; Add/remove metrics'
`MetricsPanel`, the tab bar's `ExportPanel`), which does it given its button:

- **It opens on the press**, not on the click's release a whole press later,
  which reads as lag (130-140 ms against a menu's 28, measured).
  `PopupPanel::open_on_press` connects the button's `pressed`, which a mouse
  press, Space and a `click()` (UI Automation's Invoke) all emit, each
  opening the panel once. Not `clicked`.
- **The button is drawn pressed while its panel is open**, and up once it
  closes, however it opened (a press, Space, `click()`, a right-click
  elsewhere) and however it closed. `PopupPanel::set_anchor` gives the panel
  its button, which it holds down from its show to its hide. Drawn up at the
  press instead, the button flashed pressed for as long as the panel took to
  build.
- **It closes on a second press on its button, a press outside it, or Esc.**
  The second press closes it without reaching the button, which would open it
  again at once: the panel asks Qt not to replay it (`Qt::WA_NoMouseReplay`,
  `set_anchor` again), and since Qt replays it anyway once any popup has been
  closed with Esc, later and with the press's own time, the button's filter
  from `open_on_press` drops a press of that time. A press anywhere else
  closes it and still lands (a tab clicked is switched to).

A new button that opens a panel takes all three: a `PopupPanel` given its
button with `set_anchor`, opened with `open_on_press`. Not a `QDialog`, not a
popup of its own, not `clicked`. (What opens by itself is no popup, which
would take the keyboard from the user: a recommended update's
`UpdateNotice`, `app/update_notice.h`, is a frame of the window.)
`MetricsPanelInWindow.APressOpensThePanelAtOnce`
checks each such button; add a new one to it.

Every control a click or Tab reaches says what it is to a screen reader: a
name (its text, the label beside it as its buddy, or `setAccessibleName`
where there is neither) and a role. A widget the app draws itself, which
Qt would read as a plain pane, is given its role with
`set_accessible_role` (`app/widgets.h`): the export indicator a status
line that is announced as it changes, Video Compare's frame a picture,
Metric Graphs' metric pills a row of tabs. A row's drawn mark (the ✕, the
send-to-graph arrow) has an item whose accessible text is the delegate's
tooltip (`RemoveMarkDelegate::new_item`), and a saved score's tile is
read as its metric and score. `Appearance.EveryControlInModernHasANameAndARole`
lists any control on any tab without one.

## Asking and telling the user

A window that stops the user is the last way to tell or ask them anything,
not the first. Each rule here is one a reviewer can check.

- **What an action did goes up; what is going on stays.** An outcome (a
  setting saved, rows added, a preset deleted, an export written, a write
  that failed) goes to the indicator, at the right of the window's status
  line under the tabs (`ExportIndicator::show_note`, `MainWindow::notify_done`
  and `notify_failed`): a line at a tab's foot was missed. Done fades; a
  failure, and what must not be missed (a restart a setting needs), stays
  until clicked. A run's end is the run badge's (its panel says how each
  video ended) and the status line's left part (`show_status`), not the
  indicator's. The status line is the window's one place for status (issue
  #262), seen from every tab; nothing is said beside Export. A state (a run's progress, "Reading...", a
  count, a preview, a warning about the table) stays on the line beside
  what it describes; so does what a control's own row says of a click on
  it (Delete...'s result, drawn bold, then faded to its muted line; Remove
  all's "click again"). No window opens to say something worked.
- **A setting that shows only after a restart** (the language) asks at
  once, in the app's own question: Restart now or Later.
  Later, and any change during a run (a restart would stop it), leaves a
  note in the indicator until clicked.
- **A line in the indicator** (`ExportIndicator`: an export's outcome,
  `show_note`'s line of what a click did) goes through that one widget,
  never a label of its own beside it. It fades by its opacity and then
  hides keeping its room (`retainSizeWhenHidden`), so the status line is
  never laid out again as it goes. A failure stays until clicked; a note
  never replaces one, except a note from the same sender (`note_from`: a
  notification service, the settings' save, the run), which is the latest
  word on it. Neither part of the status line widens the window: a
  line too long for it is cut, all of it in its tooltip (`ElidedLabel` on
  the left, the indicator's own limit on the right).
- **An action that can't run yet is disabled**, its tooltip saying why, rather
  than enabled and then refusing in a window.
- **A click that can't do what it asks is answered where it was made**
  (issue #239): a `Callout` (`app/callout.h`) over the control clicked, its
  arrow pointing at it, says why in a bold line and a line of text and offers
  the fix as its button where there is one (Browse..., Check all, Add/remove
  metrics). The control that needs attention is edged in the accent while it
  is open. It is a popup: a click elsewhere or Esc closes it, and nothing
  waits on it. Calculate metrics' "no reference", "no test video checked"
  and "no metrics", Add resolution test's and Test both's are said so.
- **A click that only came too early is kept** (issue #239): Calculate
  metrics while the reference or a checked video is still being read waits
  for them, as it waits for the GPU checks and the saved scores: the button
  grayed, Cancel dropping the run asked for, and a line beside the buttons
  (`WaitingNote`, `app/waiting_note.h`) counting the videos left. The run
  then starts by itself, a video that could not be read left out as it is
  at any start.
- **A destructive action that can be redone is clicked twice**
  (`ClickTwice`, `app/click_twice.h`): the first click arms the button in the
  danger colour and puts a line beside it saying what the second click does;
  the second, while armed, does it (Start over, Delete profile,
  Delete preset). Saved scores are kept by such actions, so they can be had
  again; a profile or a preset is made again from its values.
- **A modal only where the action can't go on without an answer:** a
  decision partway through an action (Calculate the rest?), closing the
  window during a run, a form whose values the action needs (the frame rate
  of a raw stream), and what can't be undone at all (deleting saved
  results: one `danger` message for every way of doing it,
  `saved_deletion_message` in `app/saved_deletion.h`, saying what goes and
  what can't be scored again, its headline in the danger colour, Cancel
  Enter's answer). And the system's own file dialogs.
- **Every modal goes through `Dialogs`** (`app/dialogs.h`), which the
  window's tests answer, and is built on `AppDialog` (`app/app_dialog.h`): in
  VML Modern on Windows the app's own title bar (`TitleBar`, as the main
  window's), elsewhere the system's; a message's icon drawn by the app in
  the theme's colours (`message_icon`), never the system's. Not
  `QMessageBox`, `QInputDialog`, `QProgressDialog`, `QColorDialog` or a bare
  `QDialog`: `show_message`, `ask_line`, `ProgressDialog`, `choose_color` and
  `AppDialog` take their places. `QFileDialog` is called in `dialogs.cpp`
  alone. `DialogRules.EveryDialogIsTheAppsOwn` fails on any other.

## Removing and deleting

What a control takes away decides how it looks and what it asks. "Remove"
takes something out of the window; "Delete" takes files off the disk. A
control's words, colour and question follow from which of the three it is:

- **Takes a row out of a view** (a line from Metric Graphs, a video from
  the Videos table): nothing is lost; its scores are saved and it can be
  added again. Its control is the circled ✕ that starts the row
  (`RemoveMarkDelegate`, `app/table_widgets.h`), drawn in the text's colour,
  heavier under the pointer, never in the danger colour; one click removes
  it, with no question. Remove selected, under the Videos table, is the same
  for the rows selected. In Metric Graphs' statistics only a line with no
  Videos row (imported there, or opened from Saved Results) has the ✕
  (issue #257); a Videos row's line is hidden with its tick box and goes
  with its row. Its cell is drawn empty (`RemoveMarkDelegate::absent`), so
  the column keeps its width and place. Remove all is the same for every
  test video, one click too (the user, 2026-12-01): the scores stay saved,
  so a video added again shows them at once.
- **Clears the session** (Start over): everything in the window, the
  reference too, at once, still nothing on disk. The `danger` role, clicked
  twice (`ClickTwice`, "Asking and telling the user").
- **Deletes files** (saved results): what is deleted must be scored again,
  and some can't be (their reference video is gone). The `danger` role on
  every such button, and a `danger` message before it runs, Cancel Enter's
  answer.

A control locked during a run says so in its tooltip and is drawn disabled,
the row's ✕ with Remove selected.

## Exports

The window offers two kinds of export, through two doors (issue #224), and
says how each went in one place. A new export is one of the two.

**A quick save saves what a card shows.** Every card that shows something
exportable (a table or list, a graph, the statistics, BD-rate's table and
chart, the Bitrate Viewer's graph, Video Compare's frame pair) has a save
button (`SaveButton`, quick_save.h) in its top-right corner (issue #261): a
glyph for its kind (a picture for a PNG, a small table for data), words
saying what it saves ("Save graph", "Save statistics"), and an arrow.
- One click saves what the card shows (its metric, conditions, dips, range
  and videos) into the export folder (Settings' Export folder, Documents
  where it is blank), in the formats Settings > Storage > *Quick saves*
  names: JSON and/or CSV for data, PNG for a graph. Its files are named as
  the Save dialog suggests them (`suggested_file_name`).
- One button saves one thing: a picture or data, never both, and nothing
  else changes what a click saves. Anything more (the difference the band
  shows, a graph's data) is its own Save as... item.
- Its words never name a format, so they don't change with *Quick saves*.
  Its minimum width is its glyph and arrow: where its row has no room for
  its words (a narrow window, a long translation) it shows those alone, so
  it never widens the window. Its accessible name is its words.
- Its tooltip says what it will save, in which formats, and where. Where it
  can't save, it is grayed and its tooltip says why: before the click, not
  in a window after it.
- Its arrow (on the press, as a menu opens), Alt+Down, the menu key, or a
  right-click on it or on the card's view, offers Save as...: the same
  saves one at a time, each with the Save dialog (`Dialogs::save_file`).
  Items read "{What} as {FORMAT}...": "Graph as PNG...", "Worst frames as
  CSV...", JSON before CSV; "..." (three ASCII dots) ends every item that
  opens a dialog.
- It ignores Settings' *Exports include* and zip choice; it uses the export
  folder and, for a graph, Settings' *Exported graphs* colors.

**The archive exports the saved recipe.** "Everything for these encodes":
the tab bar's Export button, at its right end in both interfaces, opens a
panel (`ExportPanel`, export_panel.h).
- Which videos: the open tab's selection where it lists videos (Videos,
  Metric Graphs' statistics, Saved Results), else every scored video, with
  every scored video the other choice.
- What: Settings > Storage > *Exports include* itself, not a copy (a change
  in the panel is saved there): the items (results, per-frame scores,
  graphs, worst frames, weak segments), the formats (JSON, CSV or both, for
  data; graphs are always PNG), a .zip or loose files; the weak segment
  rules picked in the panel (the profile in use until another is); the
  Worst Frames tab's number of dips; the whole videos.
- Where: the export folder, with Change...; no dialog.
- The panel also links to the open tab's own quick save, for the one-off.
- A right-click on a list of videos (the Videos table, Metric Graphs'
  statistics, Saved Results) keeps "Export {this video's | the selected
  videos'} {contents}..." (`export_action_text`), the same archive with a
  dialog, for those who select first. It is the only archive item outside
  the panel. After each run, when Settings asks for it, each video's own.
- One video's files are at the top. With several, each video's own files
  (`"<video> - ..."`) are in a folder of its name (`in_video_folders`), and
  the files of all of them together (results, the weak segments report,
  "All test videos - ..." graphs) at the top.

**Nothing is replaced.** Where a name is taken, every file of the export is
numbered alike (`unique_output_names`). The user's own choice in a save
dialog is the exception: they were asked.

**Confirmation is the indicator** (`ExportIndicator`, export_indicator.h)
at the right of the status line: "Saving..." while an export is written, "Saved 2
files · Open folder" once it is (it fades), "Not saved: {why} · Details"
where it failed (kept until clicked). No export opens a window to say it
worked, or a status line to say where; a refusal is said on the grayed
control before the click. The after-run export says only where it fails.

### Adding an export

**A new tab or card that shows data** gets, in the same change:
- a `SaveButton` in the card's top-right corner, its words ("Save
  {what}", never a format) and kind (`SaveKind`: picture or data), its
  `why_not` and
  `describe` saying what it saves or why it can't (grayed), its `save`
  going through `QuickSaves::save`: what it reads of the card is taken at
  the click, and its files are made and written on the file writer, so the
  window answers meanwhile;
- its Save as... items on its arrow and a right-click on what it saves
  (`SaveButton::offer_on`), "{What} as {FORMAT}...", JSON before CSV, saving
  through `PanelExports::save_data_as` and `save_picture_as`: what is saved is
  taken at the click, before a dialog, behind which the tab goes on changing.

A table, list or chart that is not data to save (a list of files to read,
one to pick from) is marked `not_exported`, with why. The appearance tests
(`EveryCardThatShowsDataHasASaveIcon`) fail on any other without a save
button on its card.

**A new kind of data** decides, and says in its change:
- whether it is an archive item: then a key in `export_item_keys`, which
  makes it a tick in Settings' *Exports include* and in the Export panel
  (`export_item_title`), and is written after each run too (`export_files`);
- where its files go in the archive: a video's own (`"<video> - ..."`, in
  its folder with several videos, `in_video_folders`) or all the videos'
  together (`shared_stems`);
- its file names: `suggested_file_name`, numbered alike with the rest of
  its export where taken (`unique_output_names`).

**Settings say what is written**, and nothing else does: *Exports include*
(`Settings::export_items`, `export_formats`, `export_zip`) for the archive,
*Quick saves* (`Settings::quick_save_formats`) for the save buttons, each a
settings.json key. A new file format is:
- a key in `export_format_keys`, in the order everything lists it (JSON,
  CSV, then the new one), with its tooltip in *Exports include*'s row
  (`SettingsPanel::build_export_choices`); the *Quick saves* row, the
  Export panel and `quick_formats` take it from there;
- ticked by default only for new settings: in settings already saved it
  starts off, until the user ticks it;
- written by every quick save and archive item whose data it can hold, and
  refused (grayed, with why) by those it can't;
- written by the command line too (below).

Graphs stay PNG: a graph format is added the same way, as its own setting.

**The command line by default.** A new export, kind of data or file format
comes with its `vml-cli` support in the same change: the same file written
by the same option where one exists (`--json`, `--csv`, `--frames-json`,
`--run-dir`...), else a new one, with its test, and the command line's own
docs. It is left out only where the data needs the window (what is on
screen, such as Video Compare's frame pair as shown), or where the
maintainer has agreed to leave it out; the change says which and why.

**One writer for each kind of file**, in core, shared by the window and the
command line (as `bd_rate_json`), so that both write the same file. A new
file kind or key is documented in `docs/RESULTS_JSON.md`, a new control in
`docs/USER_GUIDE.md`, and its text is in all 20 catalogs
(`scripts/i18n_catalog.py check`).

Not exports, and so not in these menus: *Copy as markdown* (the clipboard),
*Export log* (Settings, for diagnosis) and *Import run file...*.

## Performance rules

- Keep frame scores in arrays (32-bit floats, as libvmaf and FFmpeg give
  them), not per-frame objects.
- Graphs reduce each line to one min/max pair per pixel column.
- Bound decode queues; do not decode every encode of a series ahead.
- Decide hardware decoding per video, with software as the fallback.
- Measure CPU, memory, GPU and I/O separately before naming a bottleneck.
- A speedup must not change any score.

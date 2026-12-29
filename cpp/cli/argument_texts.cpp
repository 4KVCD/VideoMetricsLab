#include "argument_texts.h"

namespace vml::cli::argument_texts {

// ------------------------------------------------------------------ the texts
//
// Formatted at 80 columns after expansion. CommandRow::render resolves
// @use:FLAG@ to the primary spelling, @names:FLAG@ to the alias list,
// @--FLAG@ to a flag with its choices and @choices:FLAG@ to choices only.
// The shared examples and top-level text are literal.

const char* const top_usage = "usage: VideoMetricsLab-cli [-h] [--version] COMMAND ...\n";

const char* const compare_usage = R"(usage: VideoMetricsLab-cli compare [@use:-h@] [@use:-m@ LIST] [@use:--model@ MODEL]
                                   [@use:--model-v1@ MODEL] [@use:--model-hdr@ MODEL]
                                   [@--black-bars@]
                                   [@use:--source-crop@ T:B:L:R] [@use:--test-crop@ T:B:L:R]
                                   [@--scale-to@]
                                   [@--scaler@]
                                   [@use:--resolution-test@ WIDTH[:SCALER]]
                                   [@use:--duration@ SECONDS | @use:--range@ START-END |
                                   @use:--frames@ FIRST-LAST] [@--align@]
                                   [@--align-whole-video@]
                                   [@use:--source-offset@ OFFSET] [@use:--test-offset@ OFFSET]
                                   [@--color@]
                                   [@--film-grain@]
                                   [@use:--fps@ RATE]
                                   [@use:--size@ WIDTHxHEIGHT] [@use:--pix-fmt@ FORMAT]
                                   [@use:--cvvdp-display@ PRESET] [@use:--cvvdp-fill@]
                                   [@use:--subsample@ N] [@use:--threads@ N]
                                   @devices@
                                   [@--vship@]
                                   [@--vship-pass@] [@use:--cpu@]
                                   [@--more-gpu-at-once@]
                                   [@use:--no-gpu-decode@ |
                                   @--gpu-decode@]
                                   [@--vvc-decoder@] [@use:--gpu@ NAME]
                                   [@--frame-counts@] [@use:--recalculate@]
                                   [@use:--difference@] [@--test-remuxes@]
                                   [@--bitrate-stats@]
                                   [@use:--csv@ FOLDER] [@use:--json@ FILE]
                                   [@use:--frames-json@ FOLDER] [@use:--batch@ CSV]
                                   [@use:--list@ FILE] [@use:--save-list@ FILE]
                                   [@use:--score-summary@ FOLDER]
                                   [@use:--scores-csv@ FILE] [@use:--worst@ N]
                                   [@use:--segments@ CONDITIONS]
                                   [@use:--segments-all@ | @use:--segments-any@]
                                   [@use:--segment-min-frames@ N]
                                   [@use:--segment-merge-frames@ N]
                                   [@use:--segments-dir@ FOLDER]
                                   [@use:--segments-report@ FILE] [@use:--require@ RULES]
                                   [@use:--fail-on-segments@] [@use:--require-evaluated@]
                                   [@use:--stills@ FOLDER]
                                   [@--stills-from@]
                                   [@use:--stills-count@ N] [@use:--run-dir@ FOLDER]
                                   [@use:--log-file@ FILE] [@use:--name@ TEMPLATE]
                                   [@use:--interactive@] [@use:--plan@] [@use:--controls@]
                                   [@use:--benchmark@] [@use:--rank@] [@use:--detailed@]
                                   [@use:--notify@] [@use:-q@] [@use:-v@] [@--progress@]
                                   [@use:--timeout@ SECONDS] [@use:--video-timeout@ SECONDS]
                                   [@use:--cancel-on-stdin-eof@]
                                   [@use:--settings@ FILE | @use:--no-settings@]
                                   [@use:--cache-dir@ FOLDER] [@use:--no-save@ | @use:--no-cache@]
                                   [REFERENCE] [TEST ...]
)";

const char* const devices_usage = R"(usage: VideoMetricsLab-cli devices [@use:-h@] [@use:--diagnose@] [@use:--json@ FILE]
                                   [@use:--settings@ FILE | @use:--no-settings@]
)";

const char* const bitrate_usage = R"(usage: VideoMetricsLab-cli bitrate [@use:-h@] [@use:--fps@ RATE] [@use:--csv@ FOLDER]
                                   [@use:--no-adjust-start@] [@use:--difference@]
                                   [@use:--json@ FILE] [@use:-q@]
                                   [@use:--settings@ FILE | @use:--no-settings@]
                                   [@use:--cache-dir@ FOLDER] [@use:--no-save@ | @use:--no-cache@]
                                   VIDEO [VIDEO ...]
)";

const char* const describe_usage = R"(usage: VideoMetricsLab-cli describe [@use:-h@] [@use:--json@ FILE]
)";

const char* const describe_sections = R"(
Outputs a machine-readable JSON specification of the entire CLI so scripts and
wrappers never have to parse help text. Includes every command (usage, options,
choices, validation rules, and exit codes), all metrics, all JSON error/note
codes, and all output document schemas. Schema: docs/schemas/describe.schema.json.

options:
  @names:-h@            show this help message and exit
  @names:--json@ FILE           write the JSON to FILE instead of stdout (- prints to
                        stdout)

)";

const char* const inspect_usage = R"(usage: VideoMetricsLab-cli inspect [@use:-h@] [@use:--keyframes@ N] [@use:--json@ FILE]
                                   [@use:--settings@ FILE | @use:--no-settings@]
                                   VIDEO [VIDEO ...]
)";

const char* const inspect_sections = R"(
Prints the media properties VideoMetricsLab uses to decode and score each VIDEO:
codec, dimensions, pixel format, frame rate (stated, average, variable, soft 3:2
pulldown), interlacing, HDR type, repeated packet timestamps, and the first N
keyframes (copied without decoding: idr, recovery_point, cra, bla, gdr, other,
or keyframe). Useful for bug reports and building matching test clips.

positional arguments:
  VIDEO                 video file or glob pattern (e.g., encodes\*.mkv)

options:
  @names:-h@            show this help message and exit
  @names:--keyframes@ N         list the first N keyframes per video (default: @keyframes@; 0 to
                        skip)
  @names:--json@ FILE           also write JSON to FILE (- prints JSON to stdout)
  @names:--settings@ FILE       read settings (FFmpeg folder) from FILE instead of the
                        app profile
  @names:--no-settings@         use factory default settings

)";

const char* const align_usage = R"(usage: VideoMetricsLab-cli align [@use:-h@] [@--black-bars@]
                                 [@--align-whole-video@]
                                 [@use:--source-offset@ OFFSET | @use:--test-offset@ OFFSET]
                                 [@use:--json@ FILE] [@use:-q@]
                                 [@use:--settings@ FILE | @use:--no-settings@]
                                 [@use:--cache-dir@ FOLDER] [@use:--no-save@ | @use:--no-cache@]
                                 REFERENCE TEST
)";

const char* const align_sections = R"(
Checks how TEST aligns with REFERENCE by content (the same check used by
compare --align on). Searches offsets up to +/-30 s across multiple windows with
PSNR confirmation, excludes mismatched intros/outros, and reports whether the
pair aligns from frame 0, aligns at an offset, drifts, is uncertain, or does not
match. Results are cached so each pair is checked only once.

positional arguments:
  REFERENCE             reference video
  TEST                  test video

options:
  @names:-h@            show this help message and exit
  @--black-bars@
                        black-bar cropping mode before comparing (default: @crop@)
  @--align-whole-video@
                        on: allow decoding from frame 0 for codecs that cannot
                        seek cleanly by frame number (non-H.264/HEVC/VVC or
                        non-MKV/MP4); off: reject those pairs (default: app
                        setting, @whole@)
  @names:--source-offset@ OFFSET
                        approximate start of TEST inside REFERENCE (time like
                        8:00 or 480.0, or frame number); searches +/-30 s around
                        that point
  @names:--test-offset@ OFFSET
                        same as --source-offset, when REFERENCE starts later in
                        TEST
  @names:--json@ FILE           also write JSON to FILE (- prints JSON to stdout)
  @names:-q@           suppress progress output
  @names:--settings@ FILE       read settings from FILE instead of the app profile
  @names:--no-settings@         use factory default settings
  @names:--cache-dir@ FOLDER    override the saved-results cache folder
  @names:--no-save@             read cached alignment without saving new results
  @names:--no-cache@            neither read nor save cached alignment

)";

const char* const stills_usage = R"(usage: VideoMetricsLab-cli stills [@use:-h@] [@use:--at@ TIMES] [@use:--at-file@ FILE] @use:--out@
                                  FOLDER [@--align@]
                                  [@--align-whole-video@]
                                  [@use:--source-offset@ FRAMES] [@use:--test-offset@ FRAMES]
                                  [@--size@]
                                  [@--black-bars@] [@use:-q@]
                                  [@use:--settings@ FILE | @use:--no-settings@]
                                  [@use:--cache-dir@ FOLDER] [@use:--no-save@ | @use:--no-cache@]
                                  REFERENCE TEST
)";

const char* const stills_sections = R"(
Saves matching PNG frame pairs from REFERENCE and TEST at specified reference
timestamps without calculating metrics (same as Video Compare's Frame pairs at
times). Auto-aligns videos of different durations by default. Output filenames:
"<name> - frame 000123 - 0h12m03.125s - reference.png" and "... - test.png".

positional arguments:
  REFERENCE             reference video
  TEST                  test video

options:
  @names:-h@            show this help message and exit
  @names:--at@ TIMES            comma-separated reference timestamps (seconds, M:SS, or
                        H:MM:SS.sss; repeatable)
  @names:--at-file@ FILE        text file of reference timestamps (one per line or
                        comma-separated)
  @names:--out@ FOLDER          output folder (created if missing)
  @--align@      @align-stills@ (default): auto-align differing durations by content;
                        off: pair from frame 0
  @--align-whole-video@
                        on: allow decoding from frame 0 for non-seekable codecs;
                        off: reject those pairs (default: app setting, @whole@)
  @names:--source-offset@ FRAMES
                        skip the first FRAMES of REFERENCE before pairing
                        (disables auto-alignment)
  @names:--test-offset@ FRAMES
                        skip the first FRAMES of TEST before pairing (disables
                        auto-alignment)
  @--size@
                        @size@ (default): crop and scale both to one size;
                        native: crop black bars without scaling
  @--black-bars@
                        black-bar cropping mode (default: @crop@)
  @names:-q@           suppress progress output (errors only)
  @names:--settings@ FILE       read settings from FILE instead of the app profile
  @names:--no-settings@         use factory default settings
  @names:--cache-dir@ FOLDER    override the saved-results cache folder
  @names:--no-save@             read cached alignment without saving new results
  @names:--no-cache@            neither read nor save cached alignment

Compared stills scale the reference to the test video's size using the default
scaler. Raw YUV (.yuv) inputs are not supported by stills yet.

)";

const char* const saved_usage = R"(usage: VideoMetricsLab-cli saved [@use:-h@] [@use:--filter@ TEXT] [@use:--dry-run@]
                                 [@use:--json@ FILE]
                                 [@use:--csv@ FOLDER] [@use:--frames-json@ FOLDER]
                                 [@use:--score-summary@ FOLDER]
                                 [@use:--run-dir@ FOLDER] [@use:--worst@ N]
                                 [@use:--segments@ CONDITIONS]
                                 [@use:--segments-all@ | @use:--segments-any@]
                                 [@use:--segment-min-frames@ N]
                                 [@use:--segment-merge-frames@ N]
                                 [@use:--segments-dir@ FOLDER]
                                 [@use:--segments-report@ FILE] [@use:--stills@ FOLDER]
                                 [@--stills-from@]
                                 [@use:--stills-count@ N]
                                 [@--report@]
                                 [@use:-m@ METRICS] [@use:-q@]
                                 [@use:--settings@ FILE | @use:--no-settings@]
                                 [@use:--cache-dir@ FOLDER]
                                 {list,show,delete,rebuild,relocate,audit}
                                 [ITEM ...]
)";

const char* const report_usage = R"(usage: VideoMetricsLab-cli report [@use:-h@] [@use:--json@ FILE] [@use:--csv@ FOLDER]
                                  [@use:--frames-json@ FOLDER] [@use:--run-dir@ FOLDER]
                                  [@use:--score-summary@ FOLDER]
                                  [@use:--worst@ N] [@use:--segments@ CONDITIONS]
                                  [@use:--segments-all@ | @use:--segments-any@]
                                  [@use:--segment-min-frames@ N]
                                  [@use:--segment-merge-frames@ N]
                                  [@use:--segments-dir@ FOLDER]
                                  [@use:--segments-report@ FILE] [@use:--stills@ FOLDER]
                                  [@--stills-from@]
                                  [@use:--stills-count@ N] [@use:-q@]
                                  [@use:--settings@ FILE | @use:--no-settings@]
                                  RUNFILE [RUNFILE ...]
)";

const char* const settings_usage = R"(usage: VideoMetricsLab-cli settings [@use:-h@] [@use:--complete@]
                                    [@use:--profiles-only@]
                                    [@--on-conflict@]
                                    [@use:--settings@ FILE | @use:--no-settings@]
                                    {export,profiles,import} FILE [NAME ...]
)";

const char* const target_usage = R"(usage: VideoMetricsLab-cli target [@use:-h@] @use:--scores@ FILE @use:--metric@ KEY @use:--value@ N
                                  [@use:--by@ COLUMN] [@use:--stat@ STAT]
                                  [@use:--sequence@ NAME] [@use:--json@ FILE] [@use:-q@]
)";

const char* const diff_usage = R"(usage: VideoMetricsLab-cli diff [@use:-h@] [@use:--segments@ CONDITIONS]
                                [@use:--segments-all@ | @use:--segments-any@]
                                [@use:--segment-min-frames@ N]
                                [@use:--segment-merge-frames@ N] [@use:--json@ FILE] [@use:-q@]
                                [@use:--settings@ FILE | @use:--no-settings@]
                                [@use:--cache-dir@ FOLDER]
                                OLD NEW
)";

const char* const bdrate_usage = R"(usage: VideoMetricsLab-cli bdrate [@use:-h@] @use:--anchor@ FILE @use:--test@ FILE [@use:-m@ LIST]
                                  [@use:--group-by@ COLUMN] [@use:--json@ FILE] [@use:-q@]
)";

const char* const examples = R"(examples:
  VideoMetricsLab-cli compare reference.mkv encode.mkv
      score one encode with the app's default metrics
  VideoMetricsLab-cli compare reference.mkv encodes\*.mkv -m vmaf,ssimulacra2
      score two metrics across a folder with a side-by-side summary
  VideoMetricsLab-cli compare reference.mkv a.mkv b.mkv -m all --csv results
      score all standard metrics and save per-frame CSVs in results\
  VideoMetricsLab-cli compare reference.mkv a.mkv b.mkv --difference --csv results
      also compute a.mkv minus b.mkv frame by frame (results\a_minus_b.csv)
  VideoMetricsLab-cli compare reference.mkv encode.mkv --duration 30 --cpu
      score the first 30 seconds on CPU only
  VideoMetricsLab-cli compare reference.mkv encode.mkv -m vmaf --json - -q
      print JSON only to stdout for scripting
  VideoMetricsLab-cli compare reference.y4m encode.y4m -m cvvdp --color pq-bt2020 --duration 2
      score untagged HDR10 y4m inputs for the first 2 seconds
  VideoMetricsLab-cli compare reference.mkv encode.mkv --range 1:00:00-1:02:00
      score a 2-minute window starting 1 hour in
  VideoMetricsLab-cli compare reference.y4m encode.266
      score a raw VVC bitstream using its header frame rate
  VideoMetricsLab-cli compare reference.yuv encode.266 --size 1920x1080 --pix-fmt yuv420p10le --fps 24000/1001
      score a raw 1080p 10-bit 4:2:0 YUV reference against a raw VVC stream
  VideoMetricsLab-cli compare reference.mkv encode.mkv -m cvvdp --cvvdp-display "30-inch 4K HDR monitor, dim room"
      score CVVDP on a specific display preset (repeatable)
  VideoMetricsLab-cli compare --batch clips.csv -m vmaf --scores-csv x264.csv
      batch-score clips and export a bdrate-compatible CSV
  VideoMetricsLab-cli bitrate encodes\*.mkv
      print duration, frames, and bitrate stats (same as Bitrate Viewer)
  VideoMetricsLab-cli bitrate encode.266 --csv bitrate
      export per-frame, per-second, and per-GOP bitrate CSVs
  VideoMetricsLab-cli bitrate a.mkv b.mkv --difference --csv bitrate
      compare bitrates of two videos (bitrate\a_minus_b_bitrate_*.csv)
  VideoMetricsLab-cli bdrate --anchor anchor.csv --test test.csv
      calculate per-sequence and average BD-rates
  VideoMetricsLab-cli bdrate --anchor anchor.csv --test test.csv --json - -q
      print BD-rate JSON only to stdout
  VideoMetricsLab-cli devices
      show FFmpeg version and active GPU/CPU routing per metric
  VideoMetricsLab-cli inspect clip.mkv --json -
      print media metadata and keyframe info as JSON
  VideoMetricsLab-cli saved list --filter encode
      list cached comparisons matching "encode"
  VideoMetricsLab-cli saved show 3fa9c1 --segments "vmaf<90" --json -
      inspect cached scores and weak segments by ID prefix
  VideoMetricsLab-cli report runs\*.metrics.json --worst 5
      summarize portable run files and their 5 worst dips per metric
  VideoMetricsLab-cli target --scores x264.csv --metric vmaf --value 95
      estimate the bitrate needed to reach VMAF 95
  VideoMetricsLab-cli diff old.metrics.json new.metrics.json --segments "vmaf<90"
      compare score deltas and fixed/remaining/new weak segments
  VideoMetricsLab-cli settings export settings.json
      export portable settings (excluding machine-specific paths and keys)
  VideoMetricsLab-cli settings import settings.json --on-conflict keep-both
      import settings and keep conflicting weak-segment profiles as duplicates
)";

const char* const top_sections = R"(
positional arguments:
  COMMAND
    compare   calculate quality metrics for test videos against a reference
    devices   show FFmpeg version and GPU/CPU routing for each metric
    bitrate   analyze video bitrates (same as Bitrate Viewer)
    bdrate    calculate BD-rates from anchor and test encoder scores
    saved     list, inspect, delete, relocate, or audit cached comparisons
    report    generate tables and exports from portable .metrics.json run files
    target    interpolate the bitrate or CRF needed to reach a target score
    diff      compare scores and weak segments between two runs
    align     check content alignment between a reference and test video
    stills    save matching PNG frame pairs at specified timestamps
    inspect   show media properties and keyframe info used by the app
    describe  output the full CLI specification and schemas as JSON
    settings  export or import app settings and weak-segment profiles
    metrics   list metrics or explain one key
    completion  generate PowerShell, Bash or Zsh completions

options:
  -h, --help  show this help message and exit
  --version   show program's version number and exit

)";

// The two -m entries use different continuation columns. Preserve their printed layout.
// These lists have the same keys and wrapping. Only the continuation indent differs.
#define VML_METRIC_KEYS(indent)                                                 \
    "vmaf, vmaf_neg, vmaf_v1, vmaf_hdr,\n" indent                               \
    "psnr, ssim, xpsnr, 3ssim, hdr_psnr, hdr_ssim, hdr_ms_ssim,\n" indent      \
    "ssimulacra2, butteraugli, cvvdp,\n" indent                                \
    "psnr_yuv, psnr_yuv_mse, ssim_yuv, ms_ssim, ms_ssim_yuv,\n" indent         \
    "psnr_hvs, cambi, ciede2000, vmaf_yuv"

const char* const compare_sections = R"(
Calculates quality metrics for each TEST video against REFERENCE. Omitted
options inherit the app's saved settings (override with --settings FILE or
--no-settings). Cached scores are reused automatically unless --recalculate or
--no-cache is given.

positional arguments:
  REFERENCE             reference video (not used with --batch or --list)
  TEST                  test video or glob pattern (e.g., encodes\*.mkv; the
                        reference is excluded automatically; not used with
                        --batch or --list)

options:
  @names:-h@            show this help message and exit
  @names:-m@ LIST    comma-separated keys: )" VML_METRIC_KEYS("                        ") R"(; individual planes
                        via _y, _u, _v (e.g., psnr_yuv_u). Mix keys and presets
                        (fast, perceptual, hdr, comprehensive, all). "all" skips
                        vmaf_hdr and planes. Use "select" alone for the picker
                        or --help metrics for details (default: app setting).
  @names:--interactive@         choose metrics with arrows, Space and Enter (Esc cancels)
  @names:--plan@                preview inputs, cache and expected passes without scoring
  @names:--controls@            pause or resume with P or Space in a terminal
  @names:--benchmark@           show timing and resource measurements for the run
  @names:--rank@                rank successful videos by metric
  @names:--detailed@            include detailed scores and distributions
  @names:--model@ MODEL         VMAF v0.6.1 model: auto (4K model for 4K), standard, 4k,
                        or custom .json path (default: @model@)
  @names:--model-v1@ MODEL      VMAF v1 model: auto, vmaf_v1_3d0h, vmaf_v1_5d0h (1080p),
                        vmaf_v1_1d5h_2160, vmaf_v1_3d0h_2160 (4K), or HFR
                        variants vmaf_v1_hfr_3d0h, vmaf_v1_hfr_5d0h,
                        vmaf_v1_hfr_1d5h_2160, vmaf_v1_hfr_3d0h_2160 (default:
                        @model-v1@)
  @names:--model-hdr@ MODEL     HDR VMAF model: auto, hdr_vmaf_3d0h, hdr_vmaf_5d0h
                        (1080p), hdr_vmaf_1d5h_2160, hdr_vmaf_3d0h_2160 (4K), or
                        HFR variants hdr_vmaf_hfr_3d0h, hdr_vmaf_hfr_5d0h,
                        hdr_vmaf_hfr_1d5h_2160, hdr_vmaf_hfr_3d0h_2160 (default:
                        @model-hdr@)
  @--black-bars@
                        auto: detect and crop black bars on both videos; source:
                        crop reference only (for already-cropped encodes); none:
                        full frame (default: @crop@)
  @names:--source-crop@ T:B:L:R
                        manual even-pixel crop on REFERENCE (top:bottom:left:
                        right); disables automatic black-bar detection
  @names:--test-crop@ T:B:L:R   manual even-pixel crop on TEST videos
  @--scale-to@
                        target resolution when dimensions differ (default:
                        @scale-to@); both scores both directions, labeling the second
                        "[upscale-distorted-to-source]"
  @--scaler@
                        resampling filter (default: @scaler@)
  @names:--resolution-test@ WIDTH[:SCALER]
                        compare REFERENCE against itself downscaled to WIDTH and
                        upscaled back (default scaler: --scaler); repeatable,
                        and TEST may be omitted
  @names:--duration@ SECONDS    score only the first SECONDS (seconds or H:MM:SS.zzz,
                        e.g., 90, 1.5, 1:30.25)
  @names:--range@ START-END     score from START to END (e.g., 1:00-1:30.5; omit END for
                        end of video)
  @names:--frames@ FIRST-LAST   score 0-based reference frames FIRST through LAST
                        inclusive (omit LAST for end of video; CVVDP rounds to
                        whole seconds)
  @--align@      on: auto-align differing durations by content (same CFR)
                        and score the common range. With an explicit range,
                        use --align on to align before selecting frames.
                        off: reject mismatched durations for whole videos
                        (default: app setting, @alignment@; "auto" accepted as "on")
  @--align-whole-video@
                        on: allow decoding from frame 0 for non-seekable codecs
                        during alignment; off: reject those pairs (default: app
                        setting, @whole@)
  @names:--source-offset@ OFFSET
                        reference start offset: an integer skips OFFSET frames
                        (disables auto-align); a timestamp (8:00, 480.0)
                        searches +/-30 s around that point. Frame numbers stay
                        on REFERENCE's timeline
  @names:--test-offset@ OFFSET
                        same as --source-offset for TEST videos
  @names:--color@ @choices:--colour@
                        color space for untagged inputs (e.g., .y4m/.yuv):
                        pq-bt2020 (HDR10), hlg-bt2020, or bt709 (SDR). Tagged
                        videos keep their own. Forced-color scores are not
                        cached
  @--film-grain@
                        score with or without stream film grain synthesis
                        (default: app setting); both runs both variants ("[with
                        film grain]" / "[without film grain]")
  @names:--fps@ RATE            frame rate for raw bitstreams (.264, .265, .266, .obu)
                        or raw .yuv files (e.g., 24000/1001, 23.976, 60); raw
                        reference scores are not cached
  @names:--size@ WIDTHxHEIGHT   frame dimensions for raw .yuv inputs (e.g., 1920x1080;
                        required with --pix-fmt and --fps)
  @names:--pix-fmt@ FORMAT      FFmpeg pixel format for raw .yuv inputs (e.g., yuv420p,
                        yuv420p10le)
  @names:--cvvdp-display@ PRESET
                        CVVDP display preset name (default: app setting;
                        repeatable for multiple displays). Built-in presets:
                        '30-inch 4K monitor, office', '24-inch 1080p monitor,
                        office', '30-inch 4K HDR monitor, dim room', '30-inch
                        4K HDR monitor, dark room', '65-inch 4K HDR TV, 1000
                        nits, living room', '65-inch 4K HDR TV, 2000 nits,
                        living room', '65-inch 4K HDR TV, 4000 nits, living
                        room', '6-inch phone', or any custom preset saved in the
                        app
  @names:--cvvdp-fill@          scale compared frames to fill the CVVDP display (aspect
                        kept; default: @fill@, matching the official tool). Cached
                        separately
  @names:--subsample@ N         score every N-th frame (default: @step@). XPSNR always
                        scores every frame. For N > 1, CVVDP is skipped if
                        enabled by default and rejected if explicitly requested
  @names:--threads@ N           CPU threads for each metric calculated on the CPU
                        (default: automatic)
  @vmaf@   compute device for VMAF v0.6.1 and, without an option
                        of their own, for the metrics of the next four entries
                        (default: --cpu, else app setting)
  @vmaf_neg@, @vmaf_v1@, @vmaf_hdr@, @vmaf_yuv@
                        compute device for VMAF NEG, VMAF v1, HDR VMAF, and the
                        U and V of VMAF YUV (its Y is VMAF v0.6.1's score)
                        (default: --vmaf-on / --cpu, else app setting)
  @psnr@, @ssim@, @ms_ssim@
                        compute device for PSNR, SSIM, and MS-SSIM (default:
                        --vmaf-on / --cpu, else app setting)
  @psnr_yuv@, @psnr_yuv_mse@, @ssim_yuv@, @ms_ssim_yuv@
                        compute device for the YUV versions of PSNR, SSIM, and
                        MS-SSIM (default: --psnr-on, --ssim-on, or --ms-ssim-on,
                        then --vmaf-on / --cpu, else app setting)
  @xpsnr@, @psnr_hvs@, @cambi@, @ciede2000@
                        compute device for XPSNR, PSNR-HVS-M, CAMBI, and
                        CIEDE2000 (default: --vmaf-on / --cpu, else app setting)
  @3ssim@, @hdr_psnr@, @hdr_ssim@, @hdr_ms_ssim@
                        compute device for 3-SSIM, HDR PSNR, HDR SSIM, and HDR
                        MS-SSIM (default: --cpu, else app setting)
  @ssimulacra2@
                        what calculates SSIMULACRA2: gpu is Vship-fast
                        (fastest); vship (Vulkan), vship-hip (AMD), and
                        vship-cuda (NVIDIA) are the original Vship. The CPU, the
                        original Vship, and Vship-fast give slightly different
                        scores, saved apart (default: --vship / --cpu, else app
                        setting)
  @butteraugli@
                        what calculates Butteraugli (see --ssimulacra2-on;
                        default: --vship / --cpu, else app setting)
  @cvvdp@
                        what calculates CVVDP, which needs a GPU (see
                        --ssimulacra2-on; default: --vship, else app setting)
  @--vship@
                        the Vship for each of SSIMULACRA2, Butteraugli, and
                        CVVDP that is not on the CPU and has no option of its
                        own (default: app setting)
  @--vship-pass@
                        one: combine Vship metrics in one pass (needs more
                        VRAM); each: separate pass per metric (default: @pass@)
  @--more-gpu-at-once@
                        on: double GPU concurrency budget (only faster on
                        high-end GPUs with ample VRAM; ignored on iGPUs); off:
                        typical discrete GPU budget (default: app setting)
  @names:--cpu@                 run every metric without an option of its own on the
                        CPU (CVVDP remains GPU-only)
)"
// Split into two string literals because MSVC limits a single literal to 16,380 bytes (C2026).
R"(  --no-gpu-decode       decode all videos on CPU (including VVC)
  @--gpu-decode@
                        enable GPU decoding with automatic or vendor-specific
                        selection (macOS uses VideoToolbox; default: app
                        setting)
  @--vvc-decoder@
                        decode VVC on GPU (vvdec-vulkan, experimental) or CPU
                        (VVdeC, default: app setting)
  @names:--gpu@ NAME            select GPU by full or partial name (e.g., "radeon",
                        "rtx 5090 #2") or auto (prefers discrete) (default: app
                        setting)
  @--frame-counts@
                        on: scan files lacking container frame counts when a
                        sync mismatch is suspected (can take minutes); off:
                        check stored counts only (default: app setting; check /
                        skip accepted as aliases)
  @names:--recalculate@         ignore cached scores and recalculate all metrics
  @--test-remuxes@
                        on: hash coded video streams so remuxed files reuse
                        cached scores; off: match by file identity only
                        (default: app setting, @remux@)
  @--bitrate-stats@
                        @bitrate@ (default): read/cache bitrate stats for --json,
                        --score-summary, and --run-dir; off: leave as null
  @names:--difference@          with two test videos, also compute first minus second
                        frame by frame (CVVDP per second; written to
                        <first>_minus_<second>.csv with --csv)
  @names:--csv@ FOLDER          write per-frame CSVs to FOLDER (<video>.csv; extra CVVDP
                        displays as <video>_<display>.csv; auto-numbered on
                        collision)
  @names:--json@ FILE           also write results JSON to FILE (- prints JSON to
                        stdout)
  @names:--frames-json@ FOLDER  write per-frame JSON to FOLDER (<video>.frames.json)
  @names:--score-summary@ FOLDER
                        write <reference>.score-summary.json and .csv using
                        Settings > Saved Results columns
  @names:--batch@ CSV           batch-score multiple references from a CSV with
                        reference and test columns (plus optional sequence and
                        extra columns for --scores-csv); writes {"batch": [...]}
                        in JSON
  @names:--list@ FILE           run a saved comparison list (docs/COMPARISON_LIST.md)
                        instead of REFERENCE, TEST, and recipe options
  @names:--save-list@ FILE      save the resolved comparison list to FILE before scoring
                        (not valid with --batch)
  @names:--scores-csv@ FILE     write a bdrate-compatible CSV (sequence, kbps, scores)
  @names:--worst@ N             print the top N worst dips per metric (1 s suppression)
  @names:--segments@ CONDITIONS
                        find weak segments using comma-separated thresholds
                        (quote in shell, e.g., "vmaf<90,ssimulacra2<70",
                        "butteraugli>2"), or "saved", "profile:NAME", or
                        "preset:KEY" (animation, cgi, digital, grainy-film, hdr,
                        preview), optionally with overrides
  @names:--segments-all@        require all --segments conditions to hold on a frame
  @names:--segments-any@        require any --segments condition to hold (overrides
                        profile/preset setting; default otherwise)
  @names:--segment-min-frames@ N
                        exclude weak segments shorter than N frames (default: @minimum@)
  @names:--segment-merge-frames@ N
                        merge weak segments separated by at most N frames
                        (default: @merge@)
  @names:--segments-dir@ FOLDER
                        write per-video <video>.<metrics>.segments.json and .csv
                        to FOLDER
  @names:--segments-report@ FILE
                        write a combined weak-segments report (JSON, or CSV if
                        FILE ends in .csv)
  @names:--require@ RULES       quality gate: comma-separated thresholds (e.g.,
                        "vmaf>=95,vmaf.worst_1_percent>=90"; stats: score,
                        median, min, max, worst_10_percent, worst_5_percent,
                        worst_1_percent, worst_0.1_percent; repeatable). Failing
                        exits with code 3
  @names:--fail-on-segments@    quality gate: exit with code 3 if any video has weak
                        segments under --segments
  @names:--require-evaluated@   fail the gate if a --require rule or a condition
                        under --fail-on-segments could not be evaluated
  @names:--stills@ FOLDER       save PNG frame pairs (.reference.png, .test.png,
                        .side-by-side.png; HDR tone-mapped to SDR) to FOLDER
  @--stills-from@
                        choose stills from @from@ dips (default) or weak segments
  @names:--stills-count@ N      number of dips per metric or segments to capture
                        (default: @stills@)
  @names:--run-dir@ FOLDER      write portable <video>.metrics.json run files to FOLDER
  @names:--log-file@ FILE       append the full application log to FILE (supports
                        {version}, {date}, {time}, and {test}/{reference} for
                        single-video runs)
  @names:--name@ TEMPLATE       filename template for --csv, --segments-dir, and
                        --run-dir (fields: {test}, {reference}, {version},
                        {date}, {time}, {sequence}; {{ / }} for literal braces;
                        also expanded in --json and --scores-csv paths)
  @names:--notify@              send run-end notifications using Settings >
                        Notifications
  @names:-q@           suppress progress output; print results only
  @names:-v@         print full application log lines
  @--progress@
                        stderr progress format: human-readable text (default) or
                        machine-readable jsonl (events: run_started,
                        video_started, progress, note, message, problem,
                        video_done, run_done)
  @names:--timeout@ SECONDS     cancel the run after SECONDS (or H:MM:SS); saves
                        completed videos and exits with code 124
  @names:--video-timeout@ SECONDS
                        stop any single video exceeding SECONDS (code timed_out,
                        exit code 124) while continuing others
  @names:--cancel-on-stdin-eof@
                        cancel cleanly when stdin closes (for parent scripts
                        that cannot send Ctrl+C)
  @names:--settings@ FILE       read settings from FILE instead of the app profile
                        (never modified)
  @names:--no-settings@         use factory default settings
  @names:--cache-dir@ FOLDER    override the saved-results cache folder
  @names:--no-save@             read cached scores without saving new results
  @names:--no-cache@            neither read nor write cached scores

)";

const char* const devices_sections = R"(
Shows the detected FFmpeg version and where each metric will run (GPU or CPU)
on this machine.

options:
  @names:--diagnose@       explain probes and fallbacks
  @names:-h@       show this help message and exit
  @names:--json@ FILE      also write JSON to FILE (- prints JSON to stdout)
  @names:--settings@ FILE  read settings (FFmpeg folder, GPU choice) from FILE instead
                   of the app profile
  @names:--no-settings@    use factory default settings
)";

const char* const bitrate_sections = R"(
Analyzes each VIDEO's video stream with ffprobe (same as Bitrate Viewer) and
prints duration, frame count, and average/min/max 1-second bitrates (Mb/s).

positional arguments:
  VIDEO                 video file or glob pattern (e.g., encodes\*.mkv)

options:
  @names:-h@            show this help message and exit
  @names:--fps@ RATE            frame rate for raw bitstreams (.266, .265, .264, .obu)
                        without a header rate (e.g., 24000/1001)
  @names:--csv@ FOLDER          export <video>_bitrate_frames.csv, _seconds.csv, and
                        _gops.csv to FOLDER
  @names:--no-adjust-start@     with --csv, keep container timestamps instead of
                        shifting stream start to 0
  @names:--difference@          with two videos, also compute first minus second
                        (written to <first>_minus_<second>_bitrate_*.csv with
                        --csv)
  @names:--json@ FILE           also write JSON to FILE (- prints JSON to stdout)
  @names:-q@           suppress progress output
  @names:--settings@ FILE       read settings from FILE instead of the app profile
  @names:--no-settings@         use factory default settings
  @names:--cache-dir@ FOLDER    override the saved-results cache folder
  @names:--no-save@             read cached bitrates without saving new results
  @names:--no-cache@            neither read nor write cached bitrates

)";

// Rendered with the options of the command that includes them.
const char* const segment_rules_help = R"(  @names:--segments-all@        require all --segments conditions to hold
  @names:--segments-any@        require any --segments condition to hold
  @names:--segment-min-frames@ N
                        exclude segments shorter than N frames (default: @minimum@)
  @names:--segment-merge-frames@ N
                        merge segments separated by at most N frames (default:
                        @merge@))";

const char* const saved_output_help = R"(  @names:--worst@ N             print the top N worst dips per metric
  @names:--segments@ CONDITIONS
                        find weak segments (threshold rules, "saved",
                        "profile:NAME", or "preset:KEY")
@segment-rules@
  @names:--segments-dir@ FOLDER
                        write per-video weak-segment JSON/CSV files to FOLDER
  @names:--segments-report@ FILE
                        write a combined weak-segments report
  @names:--stills@ FOLDER       save worst-frame PNG pairs to FOLDER (videos must exist)
  @--stills-from@
                        choose stills from @from@ dips (default) or weak segments
  @names:--stills-count@ N      number of dips per metric or segments (default: @stills@))";

const char* const saved_sections = R"(
Lists, inspects, exports, relocates, audits, or deletes cached comparisons
(Settings > Saved Results > Folder) without requiring the original videos.

positional arguments:
  {list,show,delete,rebuild,relocate,audit}
                        list: list cached comparisons newest first with IDs;
                        show: inspect or export comparisons matching ITEM;
                        delete: delete comparisons matching ITEM (no prompt);
                        rebuild: rebuild the SQLite cache index; relocate FROM
                        TO: rewrite cached paths from folder FROM to TO after
                        verifying files; audit: generate Health Report and
                        Report Card (same as Saved Results > Reports)
  ITEM                  comparison ID prefix (>=6 hex chars; >=12 for delete),
                        test video path (for show), or FROM TO folders (for
                        relocate)

options:
  @names:-h@            show this help message and exit
  @names:--filter@ TEXT         list/audit: filter by label, test path, or reference
                        path
  @names:--dry-run@             relocate: preview path changes without modifying cache
  @names:--json@ FILE           also write JSON to FILE (- prints JSON to stdout)
  @names:--csv@ FOLDER          write per-frame CSVs to FOLDER (audit: write
                        saved-audit-<report>.csv or a .csv file)
  @names:--frames-json@ FOLDER  write per-frame JSON to FOLDER (<video>.frames.json)
  @names:--score-summary@ FOLDER
                        write <reference>.score-summary.json and .csv
  @names:--run-dir@ FOLDER      write portable <video>.metrics.json run files to FOLDER
@saved-output@
  @--report@
                        audit: report type to generate (default: @audit@)
  @names:-m@ METRICS
                        audit: wanted metrics for Report Card's Missing column
                        (comma-separated keys and presets, e.g., fast,vmaf;
                        default: app default metrics)
  @names:-q@           suppress progress output
  @names:--settings@ FILE       read settings from FILE instead of the app profile
  @names:--no-settings@         use factory default settings
  @names:--cache-dir@ FOLDER    override the saved-results cache folder
)";

const char* const settings_sections = R"(
Exports or imports app settings and weak-segment profiles (same as Settings >
General > Settings file and Settings > Weak segments > Export/Import).
Notification credentials are never exported or imported. Close the GUI before
importing from the CLI.

positional arguments:
  {export,profiles,import}
                        export: save settings to FILE (scrubbed by default;
                        --complete keeps machine-specific paths/GPU/window);
                        profiles: export named weak-segment profiles (or all if
                        none named) to FILE; import: load settings or profiles
                        from FILE
  FILE                  JSON file to read or write
  NAME                  profiles: weak-segment profile name(s) to export

options:
  @names:-h@            show this help message and exit
  @names:--complete@            export: include machine-specific folders, FFmpeg path,
                        GPU, and window geometry
  @names:--profiles-only@       import: import only weak-segment profiles from a
                        settings file
  @--on-conflict@
                        import: how to handle conflicting profile names
                        (replace, keep-both as Name (2), or skip)
  @names:--settings@ FILE       read or write FILE instead of the app profile
  @names:--no-settings@         export: export factory default settings
)";

const char* const report_sections = R"(
Prints score tables and exports from portable .metrics.json run files without
requiring the original videos.

positional arguments:
  RUNFILE               portable .metrics.json run file

options:
  @names:-h@            show this help message and exit
  @names:--json@ FILE           also write results JSON (format 2) to FILE (- prints to
                        stdout)
  @names:--csv@ FOLDER          write per-frame CSVs to FOLDER (<video>.csv)
  @names:--frames-json@ FOLDER  write per-frame JSON to FOLDER (<video>.frames.json)
  @names:--score-summary@ FOLDER
                        write <reference>.score-summary.json and .csv
  @names:--run-dir@ FOLDER      write <video>.metrics.json run files to FOLDER
@saved-output@
  @names:-q@           suppress progress output
  @names:--settings@ FILE       read settings (score summary columns) from FILE instead
                        of the app profile
  @names:--no-settings@         use factory default settings
)";

const char* const target_sections = R"(
Estimates the bitrate (or another numeric column such as crf) where each
sequence's encodes reach --value, using PCHIP interpolation of ln(kbps) vs.
score. Values outside the scored range are linearly extrapolated and flagged.

options:
  @names:-h@       show this help message and exit
  @names:--scores@ FILE    input scores: CSV (from compare --scores-csv), compare --json,
                   or .metrics.json run files (repeatable; supports globs)
  @names:--metric@ KEY     target metric: vmaf, vmaf_neg, vmaf_v1, vmaf_hdr, psnr, ssim,
                   psnr_yuv, psnr_yuv_mse, ssim_yuv, xpsnr, ms_ssim,
                   ms_ssim_yuv, psnr_hvs, cambi, ciede2000, vmaf_yuv,
                   3ssim, hdr_psnr, hdr_ssim, hdr_ms_ssim,
                   ssimulacra2, butteraugli, cvvdp
  @names:--value@ N        target score value
  @names:--by@ COLUMN      column to solve for: @by@ (default) or a numeric CSV column
                   such as crf
  @names:--stat@ STAT      statistic to target (JSON inputs only): @stat@ (default),
                   median, min, max, worst_10_percent, worst_5_percent,
                   worst_1_percent, worst_0.1_percent
  @names:--sequence@ NAME  restrict output to one sequence (reference stem)
  @names:--json@ FILE      also write JSON to FILE (- prints JSON to stdout)
  @names:-q@      suppress warnings

)";

const char* const diff_sections = R"(
Compares two runs (overall scores, worst 1%, and all stats in JSON) for
iterative encoding loops. With --segments, classifies weak segments as fixed,
remaining, or appeared.

positional arguments:
  OLD                   baseline run (.metrics.json file or saved ID >=6 hex
                        chars)
  NEW                   new run (.metrics.json file or saved ID >=6 hex chars)

options:
  @names:-h@            show this help message and exit
  @names:--segments@ CONDITIONS
                        weak-segment rules (threshold rules, "saved",
                        "profile:NAME", or "preset:KEY")
@segment-rules@
  @names:--json@ FILE           also write JSON to FILE (- prints JSON to stdout)
  @names:-q@           suppress warnings
  @names:--settings@ FILE       read settings from FILE instead of the app profile
  @names:--no-settings@         use factory default settings
  @names:--cache-dir@ FOLDER    override the saved-results cache folder for ID lookups

)";

const char* const bdrate_sections = R"(
Calculates Bjontegaard Delta Rate (BD-rate) per sequence and metric: how much
more (+) or less (-) bitrate the test encoder needs than the anchor for the same
quality (%), plus overall mean and median. Uses PCHIP interpolation of ln(kbps)
vs. score; provide at least 4 encodes per sequence for accurate curves.

options:
  @names:-h@          show this help message and exit
  @names:--anchor@ FILE       anchor encoder scores: CSV (sequence, kbps, metric keys,
                      optional group columns) or JSON (compare --json or
                      .metrics.json)
  @names:--test@ FILE         test encoder scores (CSV or JSON; paired by sequence name)
  @names:-m@ LIST  comma-separated keys: )" VML_METRIC_KEYS("                      ") R"(; individual planes
                      via _y, _u, _v (e.g., psnr_yuv_u). Mix keys and presets
                      (fast, perceptual, hdr, comprehensive, all). "all" skips
                      vmaf_hdr and planes (default: all metrics present).
  @names:--group-by@ COLUMN   add per-group mean and median rows for this anchor CSV
                      column (e.g., class)
  @names:--json@ FILE         also write JSON to FILE (- prints JSON to stdout)
  @names:-q@         suppress warnings

)";

#undef VML_METRIC_KEYS

const std::string version_text = std::string("VideoMetricsLab ") + VML_VERSION;

}  // namespace vml::cli::argument_texts

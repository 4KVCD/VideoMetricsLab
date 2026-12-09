#include "argument_texts.h"

namespace vml::cli::argument_texts {

// ------------------------------------------------------------------ the texts
//
// As Python's argparse prints them where its output is not a terminal (80
// columns wide). The reference test holds them to the Python app's.

const char* const top_usage = "usage: VideoMetricsLab-cli [-h] [--version] COMMAND ...\n";

const char* const compare_usage = R"(usage: VideoMetricsLab-cli compare [-h] [-m LIST] [--model MODEL]
                                   [--model-v1 MODEL] [--model-hdr MODEL]
                                   [--black-bars {auto,source,none}]
                                   [--source-crop T:B:L:R] [--test-crop T:B:L:R]
                                   [--scale-to {test,reference,both}]
                                   [--scaler {bicubic,lanczos,bilinear,spline}]
                                   [--resolution-test WIDTH[:SCALER]]
                                   [--duration SECONDS | --range START-END |
                                   --frames FIRST-LAST] [--align {on,off}]
                                   [--align-whole-video {on,off}]
                                   [--source-lead LEAD] [--test-lead LEAD]
                                   [--colour {pq-bt2020,hlg-bt2020,bt709}]
                                   [--film-grain {with,without,both}]
                                   [--fps RATE]
                                   [--size WIDTHxHEIGHT] [--pix-fmt FORMAT]
                                   [--cvvdp-display PRESET] [--cvvdp-fill]
                                   [--subsample N] [--threads N]
                                   [--vmaf-on {gpu,cpu}] [--cambi-on {gpu,cpu}]
                                   [--ciede2000-on {gpu,cpu}]
                                   [--ms-ssim-on {gpu,cpu}]
                                   [--vship {vship-fast,vship,vship-hip,vship-cuda}]
                                   [--vship-pass {one,each}] [--cpu]
                                   [--more-gpu-at-once {on,off}]
                                   [--no-gpu-decode |
                                   --gpu-decode {auto,nvidia,intel,amd}]
                                   [--vvc-decoder {gpu,cpu}] [--gpu NAME]
                                   [--frame-counts {on,off}] [--recalculate]
                                   [--difference] [--test-remuxes {on,off}]
                                   [--bitrate-stats {on,off}]
                                   [--csv FOLDER] [--json FILE]
                                   [--frames-json FOLDER] [--batch CSV]
                                   [--list FILE] [--save-list FILE]
                                   [--score-summary FOLDER]
                                   [--scores-csv FILE] [--worst N]
                                   [--segments CONDITIONS]
                                   [--segments-all | --segments-any]
                                   [--segment-min-frames N]
                                   [--segment-merge-frames N]
                                   [--segments-dir FOLDER]
                                   [--segments-report FILE] [--require RULES]
                                   [--fail-on-segments] [--stills FOLDER]
                                   [--stills-from {worst,segments}]
                                   [--stills-count N] [--run-dir FOLDER]
                                   [--log-file FILE] [--name TEMPLATE]
                                   [--notify] [-q] [-v] [--progress {text,jsonl}]
                                   [--timeout SECONDS] [--video-timeout SECONDS]
                                   [--cancel-on-stdin-eof]
                                   [--settings FILE | --no-settings]
                                   [--cache-dir FOLDER] [--no-save | --no-cache]
                                   [REFERENCE] [TEST ...]
)";

const char* const devices_usage = R"(usage: VideoMetricsLab-cli devices [-h] [--json FILE]
                                   [--settings FILE | --no-settings]
)";

const char* const bitrate_usage = R"(usage: VideoMetricsLab-cli bitrate [-h] [--fps RATE] [--csv FOLDER]
                                   [--no-adjust-start] [--difference]
                                   [--json FILE] [-q]
                                   [--settings FILE | --no-settings]
                                   [--cache-dir FOLDER] [--no-save | --no-cache]
                                   VIDEO [VIDEO ...]
)";

const char* const describe_usage = R"(usage: VideoMetricsLab-cli describe [-h] [--json FILE]
)";

const char* const describe_sections = R"(
Describes the command line as JSON, for a program that builds its commands or reads its results without parsing help text: each command (its summary, usage, description, exit codes, and arguments as its parser reads them: their names, whether each takes a value and the words it takes, whether it is required, repeatable or hidden, and their help; the options that cannot be given together, those of which one must be, and the rules checked once they are read: an option only with another or only with some actions, one not with another or not with an action, a positional required unless an option gives it, and how many items an action takes), the metrics (key, label, per frame or per video, which way is better, decimals, unit, the metric a plane is of), every code of the JSON's errors, failures, notes and reasons (its kinds, the keys and documents it is given in, its meaning), and the JSON documents (format, what writes them, schema). Its own schema is docs/schemas/describe.schema.json.

options:
  -h, --help            show this help message and exit
  --json FILE           write the JSON to FILE instead of printing it; -
                        prints it

)";

const char* const inspect_usage = R"(usage: VideoMetricsLab-cli inspect [-h] [--keyframes N] [--json FILE]
                                   [--settings FILE | --no-settings]
                                   VIDEO [VIDEO ...]
)";

const char* const inspect_sections = R"(
Shows the facts of each VIDEO that decide how the app reads it, as its own checks find them: the codec, size, pixel format, frame rate (stated, average, whether it varies, soft 3:2 pulldown), interlacing, HDR, whether its packets repeat timestamps (as scoring asks it), and what kind its first keyframes are, with their times on the file's own timeline: idr, recovery_point (H.264: an I picture with an exact recovery point, as a Blu-ray's), cra (HEVC and VVC: an open GOP's), bla, gdr, other (flagged a keyframe by FFmpeg, but none of those), or keyframe (other codecs). The keyframes are copied, not decoded. A raw stream has no times, so its rates are not called varying and its keyframes have no times. For a bug report, or a program making a clip that has the same facts.

positional arguments:
  VIDEO                 a video, or a pattern such as encodes\*.mkv

options:
  -h, --help            show this help message and exit
  --keyframes N         list each video's first N keyframes (default 8; 0:
                        none)
  --json FILE           also write the facts as JSON to FILE; - prints the
                        JSON instead of the lines
  --settings FILE       read the settings (FFmpeg's folder) from FILE in place
                        of the app's
  --no-settings         every setting at its default, whatever the app's say

)";

const char* const align_usage = R"(usage: VideoMetricsLab-cli align [-h] [--black-bars {auto,source,none}]
                                 [--align-whole-video {on,off}]
                                 [--source-lead LEAD | --test-lead LEAD]
                                 [--json FILE] [-q]
                                 [--settings FILE | --no-settings]
                                 [--cache-dir FOLDER] [--no-save | --no-cache]
                                 REFERENCE TEST
)";

const char* const align_sections = R"(
Lines TEST up with REFERENCE by their content, as compare --align on does for a pair whose lengths differ: a window near each end of TEST is looked for in REFERENCE, offsets up to 30 s either way, past black and still frames, further windows by a share of the running time where an end says nothing sure, and each offset found confirmed by PSNR; where every window agrees, a clear PSNR peak confirms it below an encode's PSNR (another release of the film: the scores then compare the two masters, and it says so). The opening and the ending are then looked at frame by frame: other pictures there (another logo, a card, frames out of step near an end) are left out and the rest is scored. Says whether they line up from the start (their common length can be scored), are offset (the lead compare --align on passes over, and the common length after it), have a part left out, drift (frames dropped or added partway), or are not found, in a plain sentence and a table of the windows. The result is saved with the saved scores, so a pair is checked once.

positional arguments:
  REFERENCE             the reference video
  TEST                  the test video

options:
  -h, --help            show this help message and exit
  --black-bars {auto,source,none}
                        how black bars are cut before comparing, as compare's
                        (default auto)
  --align-whole-video {on,off}
                        on: videos that can't be read from the middle (only
                        H.264, HEVC and VVC in an MKV or MP4 file can be) are
                        decoded from their start to each part checked,
                        minutes for a film; off: such a pair is not lined up
                        (default: the app's, on unless changed)
  --source-lead LEAD    where TEST starts in REFERENCE, roughly: a time (8:00,
                        480.0) or the reference's frame; looked for around
                        there, offsets up to 30 s either way. Without it, a
                        TEST far shorter than REFERENCE that isn't found near
                        the start is looked for in the whole of REFERENCE
                        (read whole: --align-whole-video on)
  --test-lead LEAD      the same where REFERENCE starts later in TEST
  --json FILE           also write the result as JSON to FILE; - prints the
                        JSON instead of the text
  -q, --quiet           no progress, only the result
  --settings FILE       read the settings (FFmpeg's folder, the saved results'
                        folder) from FILE in place of the app's
  --no-settings         every setting at its default, whatever the app's say
  --cache-dir FOLDER    the saved results' folder, in place of the settings'
  --no-save             a saved result is read, a new one not saved
  --no-cache            no saved result is read or saved

)";

const char* const stills_usage = R"(usage: VideoMetricsLab-cli stills [-h] [--at TIMES] [--at-file FILE] --out
                                  FOLDER [--align {on,off}]
                                  [--align-whole-video {on,off}]
                                  [--source-lead FRAMES] [--test-lead FRAMES]
                                  [--size {compared,native}]
                                  [--black-bars {auto,source,none}] [-q]
                                  [--settings FILE | --no-settings]
                                  [--cache-dir FOLDER] [--no-save | --no-cache]
                                  REFERENCE TEST
)";

const char* const stills_sections = R"(
Saves the frame pairs of REFERENCE and TEST at the times given, as PNGs, as Video Compare's Frame pairs at times... does, without calculating any metric: the reference's frame at each time, on the reference's own clock, and the test video's frame paired with it. A test video whose length differs is first lined up with the reference by content, as the align command does, so that the pairs are the same pictures. Each file is named after its own video, its own frame and its own time: "<name> - frame 000123 - 0h12m03.125s - reference.png", and the test video's "... - test.png".

positional arguments:
  REFERENCE             the reference video
  TEST                  the test video

options:
  -h, --help            show this help message and exit
  --at TIMES            the times, on the reference's own clock: seconds,
                        M:SS or H:MM:SS.sss, separated by commas (can be
                        given more than once)
  --at-file FILE        the times in a text file: one per line, or separated
                        by commas
  --out FOLDER          the folder the stills are saved in (made if it is not
                        there)
  --align {on,off}      with on (the default), a test video whose length
                        differs from the reference's is first lined up with
                        it by content, as the align command does; with off,
                        the pairs are taken from the two videos' starts
  --align-whole-video {on,off}
                        on: videos that can't be read from the middle (only
                        H.264, HEVC and VVC in an MKV or MP4 file can be) are
                        decoded from their start to each part checked,
                        minutes for a film; off: such a pair is not lined up
                        (default: the app's, on unless changed)
  --source-lead FRAMES  pass over the reference's first FRAMES frames before
                        the two are paired, as compare's; given, no alignment
                        check is made
  --test-lead FRAMES    the same for the test video
  --size {compared,native}
                        compared (the default): both frames cropped and
                        scaled to one size, as the metrics compare them;
                        native: each frame at its own video's size, its black
                        bars cropped as compared, not scaled
  --black-bars {auto,source,none}
                        how black bars are cut, as compare's (default auto)
  -q, --quiet           no progress, only errors
  --settings FILE       read the settings (FFmpeg's folder, the saved results'
                        folder) from FILE in place of the app's
  --no-settings         every setting at its default, whatever the app's say
  --cache-dir FOLDER    the saved results' folder, in place of the settings'
  --no-save             a saved alignment is read, a new one not saved
  --no-cache            no saved alignment is read or saved

Compared stills scale the reference to the test video's size with the
default scaler, as compare does by default. A raw video stream (.yuv) can't
be read by stills yet.

)";

const char* const saved_usage = R"(usage: VideoMetricsLab-cli saved [-h] [--filter TEXT] [--dry-run]
                                 [--json FILE]
                                 [--csv FOLDER] [--frames-json FOLDER]
                                 [--score-summary FOLDER]
                                 [--run-dir FOLDER] [--worst N]
                                 [--segments CONDITIONS]
                                 [--segments-all | --segments-any]
                                 [--segment-min-frames N]
                                 [--segment-merge-frames N]
                                 [--segments-dir FOLDER]
                                 [--segments-report FILE] [--stills FOLDER]
                                 [--stills-from {worst,segments}]
                                 [--stills-count N]
                                 [--report {health,card,both}]
                                 [-m METRICS] [-q]
                                 [--settings FILE | --no-settings]
                                 [--cache-dir FOLDER]
                                 {list,show,delete,rebuild,relocate,audit}
                                 [ITEM ...]
)";

const char* const report_usage = R"(usage: VideoMetricsLab-cli report [-h] [--json FILE] [--csv FOLDER]
                                  [--frames-json FOLDER] [--run-dir FOLDER]
                                  [--score-summary FOLDER]
                                  [--worst N] [--segments CONDITIONS]
                                  [--segments-all | --segments-any]
                                  [--segment-min-frames N]
                                  [--segment-merge-frames N]
                                  [--segments-dir FOLDER]
                                  [--segments-report FILE] [--stills FOLDER]
                                  [--stills-from {worst,segments}]
                                  [--stills-count N] [-q]
                                  [--settings FILE | --no-settings]
                                  RUNFILE [RUNFILE ...]
)";

const char* const settings_usage = R"(usage: VideoMetricsLab-cli settings [-h] [--complete]
                                    [--profiles-only]
                                    [--on-conflict {replace,keep-both,skip}]
                                    [--settings FILE | --no-settings]
                                    {export,profiles,import} FILE [NAME ...]
)";

const char* const target_usage = R"(usage: VideoMetricsLab-cli target [-h] --scores FILE --metric KEY --value N
                                  [--by COLUMN] [--stat STAT]
                                  [--sequence NAME] [--json FILE] [-q]
)";

const char* const diff_usage = R"(usage: VideoMetricsLab-cli diff [-h] [--segments CONDITIONS]
                                [--segments-all | --segments-any]
                                [--segment-min-frames N]
                                [--segment-merge-frames N] [--json FILE] [-q]
                                [--settings FILE | --no-settings]
                                [--cache-dir FOLDER]
                                OLD NEW
)";

const char* const bdrate_usage = R"(usage: VideoMetricsLab-cli bdrate [-h] --anchor FILE --test FILE [-m LIST]
                                  [--group-by COLUMN] [--json FILE] [-q]
)";

const char* const examples = R"(examples:
  VideoMetricsLab-cli compare reference.mkv encode.mkv
      the app's default metrics for one encode
  VideoMetricsLab-cli compare reference.mkv encodes\*.mkv -m vmaf,ssimulacra2
      two metrics for every .mkv in a folder, with a summary side by side
  VideoMetricsLab-cli compare reference.mkv a.mkv b.mkv -m all --csv results
      every metric, and each video's per-frame scores in results\a.csv, b.csv
  VideoMetricsLab-cli compare reference.mkv a.mkv b.mkv --difference --csv results
      a.mkv minus b.mkv frame by frame as well, in results\a_minus_b.csv
  VideoMetricsLab-cli compare reference.mkv encode.mkv --duration 30 --cpu
      the first 30 seconds only, everything calculated on the CPU
  VideoMetricsLab-cli compare reference.mkv encode.mkv -m vmaf --json - -q
      only JSON on the output, for a script to read
  VideoMetricsLab-cli compare reference.y4m encode.y4m -m cvvdp --colour pq-bt2020 --duration 2
      HDR10 video in files with no colour tags, the first 2 seconds
  VideoMetricsLab-cli compare reference.mkv encode.mkv --range 1:00:00-1:02:00
      two minutes, an hour into the videos
  VideoMetricsLab-cli compare reference.y4m encode.266
      a raw VVC stream from an encoder, at the frame rate it stores
  VideoMetricsLab-cli compare reference.yuv encode.266 --size 1920x1080 --pix-fmt yuv420p10le --fps 24000/1001
      a raw YUV reference, 1080p 10-bit 4:2:0, and a raw VVC stream
  VideoMetricsLab-cli compare reference.mkv encode.mkv -m cvvdp --cvvdp-display "30-inch 4K HDR monitor, dim room"
      CVVDP on a display other than the app's default (repeat it for several)
  VideoMetricsLab-cli compare --batch clips.csv -m vmaf --scores-csv x264.csv
      every clip's encodes in one run, their rates and scores for bdrate
  VideoMetricsLab-cli bitrate encodes\*.mkv
      each encode's length, frames and bitrate, as the Bitrate Viewer tab
  VideoMetricsLab-cli bitrate encode.266 --csv bitrate
      a raw VVC stream's bitrate, and its graphs' figures as CSV files
  VideoMetricsLab-cli bitrate a.mkv b.mkv --difference --csv bitrate
      a.mkv's bitrate minus b.mkv's as well, in bitrate\a_minus_b_bitrate_*.csv
  VideoMetricsLab-cli bdrate --anchor anchor.csv --test test.csv
      each sequence's BD-rate for each metric the files have, and their mean
  VideoMetricsLab-cli bdrate --anchor anchor.csv --test test.csv --json - -q
      only JSON on the output, for a script to read
  VideoMetricsLab-cli devices
      what would calculate each metric on this PC
  VideoMetricsLab-cli inspect clip.mkv --json -
      the facts that decide how the app reads a video, for a bug report
  VideoMetricsLab-cli saved list --filter encode
      the saved comparisons of videos named encode..., with their IDs
  VideoMetricsLab-cli saved show 3fa9c1 --segments "vmaf<90" --json -
      a saved comparison's scores and weak segments, its videos gone or not
  VideoMetricsLab-cli report runs\*.metrics.json --worst 5
      the scores of run files, and each metric's 5 worst dips
  VideoMetricsLab-cli target --scores x264.csv --metric vmaf --value 95
      the rate at which each sequence's encodes reach VMAF 95
  VideoMetricsLab-cli diff old.metrics.json new.metrics.json --segments "vmaf<90"
      each score's change, and which weak segments were fixed or are new
  VideoMetricsLab-cli settings export settings.json
      the settings for another PC, without this PC's folders, GPU and window
  VideoMetricsLab-cli settings import settings.json --on-conflict keep-both
      another PC's settings taken in; a profile name taken here kept twice
)";

const char* const top_sections = R"(
positional arguments:
  COMMAND
    compare   calculate metrics for test videos against a reference
    devices   show FFmpeg and which GPU each metric would use
    bitrate   show videos' bitrate, as the Bitrate Viewer tab
    bdrate    calculate BD-rates from two encoders' rates and scores
    saved     list, show, delete or audit saved comparisons, without the videos
    report    report the scores of run files (.metrics.json)
    target    find the rate or CRF at which encodes reach a score
    diff      how two runs' scores and weak segments differ
    align     whether a test video lines up with its reference, by content
    stills    save the frame pairs of two videos at given times, as PNGs
    inspect   show the facts of videos that decide how the app reads them
    describe  the commands, options, metrics and codes as JSON, for a program
    settings  export the settings or weak segment profiles to a file, or
              import one

options:
  -h, --help  show this help message and exit
  --version   show program's version number and exit

)";

const char* const compare_sections = R"(
Calculates metrics for each TEST video against REFERENCE. Options left out take the app's saved settings (or --settings FILE's, or with --no-settings the defaults); scores already saved by the app or an earlier run are not calculated again (--no-cache: they are).

positional arguments:
  REFERENCE             the reference video (not with --batch or --list)
  TEST                  a test video, or a pattern such as encodes\*.mkv (the
                        reference is left out of what a pattern finds); not
                        with --batch or --list

options:
  -h, --help            show this help message and exit
  -m, --metrics LIST    comma-separated: vmaf, vmaf_neg, vmaf_v1, vmaf_hdr,
                        psnr, ssim, xpsnr, ssimulacra2, butteraugli, cvvdp,
                        psnr_yuv, psnr_yuv_mse, ssim_yuv, ms_ssim,
                        ms_ssim_yuv, psnr_hvs, cambi, ciede2000, vmaf_yuv; a
                        plane of psnr_yuv, ssim_yuv, ms_ssim_yuv, psnr_hvs or
                        vmaf_yuv with _y, _u or _v (psnr_yuv_u); or all (every
                        one but vmaf_hdr, which scores PQ (HDR10) videos only,
                        and the planes) (default: the app's)
  --model MODEL         VMAF v0.6.1's model: auto (4K model for a 4K
                        comparison), standard, 4k, or a model .json file
                        (default: auto)
  --model-v1 MODEL      VMAF v1's model: auto (the one for the size frames are
                        compared at), or a bundled one: vmaf_v1_3d0h or
                        vmaf_v1_5d0h (1080p, 3 or 5 picture heights away),
                        vmaf_v1_1d5h_2160 or vmaf_v1_3d0h_2160 (4K, 1.5 or 3),
                        or their high frame rate models vmaf_v1_hfr_3d0h,
                        vmaf_v1_hfr_5d0h, vmaf_v1_hfr_1d5h_2160,
                        vmaf_v1_hfr_3d0h_2160 (default: auto)
  --model-hdr MODEL     HDR VMAF's model: auto (the one for the size frames
                        are compared at), or a bundled one: hdr_vmaf_3d0h or
                        hdr_vmaf_5d0h (1080p, 3 or 5 picture heights away),
                        hdr_vmaf_1d5h_2160 or hdr_vmaf_3d0h_2160 (4K, 1.5 or
                        3), or their high frame rate models hdr_vmaf_hfr_3d0h,
                        hdr_vmaf_hfr_5d0h, hdr_vmaf_hfr_1d5h_2160,
                        hdr_vmaf_hfr_3d0h_2160 (default: auto)
  --black-bars {auto,source,none}
                        auto: detect and cut black bars; source: detect and
                        cut the source's black bars only, the test video
                        compared at its full frame (an encode cropped when it
                        was made); none: compare the whole pictures (default:
                        auto)
  --source-crop T:B:L:R
                        cut these numbers of lines from the reference's top,
                        bottom, left and right (even numbers, HandBrake's
                        order) in place of finding its black bars; with it
                        or --test-crop, no bars are detected and a video
                        given no crop is compared at its full frame (less
                        an odd-sized frame's odd line)
  --test-crop T:B:L:R   the same for the test videos
  --scale-to {test,reference,both}
                        which video's size the other is scaled to when they
                        differ (default: test); both: a test video of
                        another size is compared both ways, the second
                        named "[upscale-distorted-to-source]"
  --scaler {bicubic,lanczos,bilinear,spline}
                        scaling algorithm (default: bicubic)
  --resolution-test WIDTH[:SCALER]
                        compare the reference with itself scaled down to
                        WIDTH and back up, as the window's resolution test,
                        scaled by SCALER (bicubic, lanczos, bilinear or
                        spline; default: --scaler's). It may be given more
                        than once; with it, TEST may be left out
  --duration SECONDS    compare only the first SECONDS of each video, in
                        seconds or H:MM:SS, to the millisecond (90, 1.5,
                        1:30.25)
  --range START-END     compare only that part of each video, from START to
                        END, each as --duration reads it (1:00-1:30.5);
                        without END, to the videos' end
  --frames FIRST-LAST   compare only frames FIRST to LAST of each video, both
                        included, counted from 0; without LAST, to the
                        videos' end. CVVDP scores whole seconds: its part of
                        frames, or of a time not in whole seconds, is rounded
                        to the nearest seconds
  --align {on,off}      with on, a test video whose length differs from the
                        reference's (and nothing else: frame rates equal) is
                        first lined up with it by content, as the align
                        command does: lined up from the start or at an
                        offset, their common length is compared (a range of
                        frames, after a lead of the offset's frames);
                        drifting, not sure or not found, it is not compared,
                        and its error says what was found. With off, such a
                        pair is refused as before (default: the app's, on
                        unless changed; auto, as before, is on)
  --align-whole-video {on,off}
                        with --align on: on, a pair whose videos can't be
                        read from the middle (only H.264, HEVC and VVC in an
                        MKV or MP4 file can be) is lined up by decoding them
                        from their start, minutes for a film; off, such a
                        pair is not lined up, and its error says why
                        (default: the app's, on unless changed)
  --source-lead LEAD    the reference's lead. In frames (a whole number): its
                        first LEAD frames are passed over before the two are
                        paired, so its frame LEAD is compared with the test
                        video's first, and no alignment check is made. As a
                        time (8:00, 1:02:03.5, or seconds with a decimal
                        point: 480.0): where the test video starts in the
                        reference, roughly (a sample cut from it); the two are
                        lined up by content around it, which finds the frame.
                        Frames, a range and the scores' frame numbers stay the
                        reference's. Without a range, the frames both have
                        after the leads are compared. A time goes with no other
                        lead, no range and no --resolution-test
  --test-lead LEAD      the same for the test videos: a test video that starts
                        LEAD frames (or about that time) later than the
                        reference
  --colour, --color {pq-bt2020,hlg-bt2020,bt709}
                        the colours of a video with no colour tags (y4m, say):
                        pq-bt2020 (HDR10), hlg-bt2020 or bt709 (SDR). A tagged
                        video keeps its own. Without it such a video takes the
                        other video's tags, if that one has them, and is
                        otherwise taken as SDR, which changes CVVDP,
                        SSIMULACRA2 and Butteraugli. Scores with colours given
                        are neither read from nor saved to the saved scores
  --film-grain {with,without,both}
                        the film grain a video's stream asks the player to
                        add: with, as players show the video, or without, the
                        coded pictures only (default: the app's; with where it
                        asks); both: a test video with grain is compared
                        with it and without it, the second named "[with
                        film grain]" or "[without film grain]". Grain no
                        decoder here adds as it should (H.274's outside
                        VVC, AFGS1 in H.264) is always left out
  --fps RATE            the frame rate of a raw video stream (a .264, .265,
                        .266 or .obu file, with no container), such as
                        24000/1001, 23.976 or 60, in place of the one it
                        stores: required for one that stores none, and for a
                        raw YUV file (.yuv), which records none. These scores
                        are neither read from nor saved to the saved scores
  --size WIDTHxHEIGHT   the picture size of a raw YUV file (.yuv), which
                        records none, such as 1920x1080: required for one,
                        with --pix-fmt and --fps
  --pix-fmt FORMAT      the pixel format of a raw YUV file (.yuv), as FFmpeg
                        names it, such as yuv420p or yuv420p10le: required for
                        one
  --cvvdp-display PRESET
                        the display CVVDP models, by preset name (default: the
                        app's). Repeat it for a CVVDP score on each display;
                        each extra one decodes the videos again. Presets:
                        '30-inch 4K monitor, office', '24-inch 1080p monitor,
                        office', '30-inch 4K HDR monitor, dim room', '30-inch
                        4K HDR monitor, dark room', '65-inch 4K HDR TV, 1000
                        nits, living room', '65-inch 4K HDR TV, 2000 nits,
                        living room', '65-inch 4K HDR TV, 4000 nits, living
                        room', '6-inch phone', or one saved in the app
  --cvvdp-fill          scale the compared frames up to fill CVVDP's display,
                        aspect kept (default: off, as the official tool: a
                        1080p video covers a quarter of a 4K display). These
                        scores are saved apart
  --subsample N         score every N-th frame (default: 1, every frame; CVVDP
                        needs every frame)
  --threads N           libvmaf threads (default: automatic)
  --vmaf-on {gpu,cpu}   where VMAF v0.6.1, VMAF NEG and VMAF v1 is calculated
                        (default: the app's)
  --cambi-on {gpu,cpu}, --ciede2000-on {gpu,cpu}, --ms-ssim-on {gpu,cpu}
                        where CAMBI, CIEDE2000 and MS-SSIM (with MS-SSIM YUV)
                        are calculated, each apart from VMAF: on the GPU where
                        it can, or on the CPU. Their scores agree, so saved
                        scores are kept either way (default: as --vmaf-on or
                        --cpu say, else the app's)
  --vship {vship-fast,vship,vship-hip,vship-cuda}
                        the Vship build that calculates SSIMULACRA2,
                        Butteraugli and CVVDP on the GPU: vship-fast (the
                        app's own; the window's GPU), or stock Vship: vship
                        (the window's Vship Vulkan), or if Vulkan has problems
                        vship-hip (AMD) or vship-cuda (NVIDIA). Stock Vship's
                        three share their scores, which differ slightly from
                        vship-fast's and are saved apart (default: the app's)
  --vship-pass {one,each}
                        one: SSIMULACRA2, Butteraugli and CVVDP in one pass
                        per video, which decodes it once (faster only on a
                        very powerful GPU, and needs much GPU memory); each: a
                        pass for each. The scores are the same (default: each)
  --more-gpu-at-once {on,off}
                        on: twice as much GPU work shares the GPU at once,
                        faster only on a very powerful GPU (on most GPUs the
                        metrics slow each other down, and need more GPU
                        memory); off: only as much as a typical GPU has room
                        for. An integrated GPU always calculates one metric
                        at a time. The scores are the same (default: the
                        app's)
  --cpu                 calculate on the CPU every metric that can be (CVVDP
                        is GPU only): VMAF, CAMBI, CIEDE2000 and MS-SSIM as
                        with --vmaf-on cpu and --cambi-on, --ciede2000-on and
                        --ms-ssim-on cpu, unless those options say otherwise,
                        and SSIMULACRA2 and Butteraugli rather than on the GPU
                        where one can
)"
// (Two literals: MSVC takes at most 16,380 bytes in one, error C2026. The
// test SourceLimits.StringLiteralsFitMsvc holds every literal under it.)
R"(  --no-gpu-decode       decode the videos on the CPU
  --gpu-decode {auto,nvidia,intel,amd}
                        decode the videos on the GPU: auto, the first GPU
                        whose decoder takes each video (NVIDIA, Intel, then
                        AMD), or that maker's, which this PC must have; a Mac
                        uses its own (default: the app's)
  --vvc-decoder {gpu,cpu}
                        decode a VVC video on the GPU (vvdec-vulkan,
                        experimental), else on the CPU (VVdeC); the scores are
                        the same, and --no-gpu-decode decodes it on the CPU too
                        (default: the app's)
  --gpu NAME            the GPU that calculates VMAF, VMAF v1, SSIMULACRA2,
                        Butteraugli and CVVDP, by its name or a part of it
                        ("radeon"), on a PC with more than one; its maker's
                        decoder is tried first. auto: a discrete GPU first
                        (default: the app's)
  --frame-counts {on,off}
                        when a video may be out of sync with the reference
                        (fewer frames were compared than its length should
                        have), the frame counts stored in the files are
                        checked. on: also read a file that doesn't store one
                        from start to finish to count its frames, which can
                        add minutes per video; off: don't (default: the
                        app's; check and skip, as before, are on and off)
  --recalculate         calculate every metric again instead of using saved
                        scores
  --test-remuxes {on,off}
                        on: read each test video calculated, and its
                        reference, once more after the run, so that a remux
                        of either (raw, MKV, MP4) keeps its saved scores,
                        and check a video whose stream begins as a saved
                        one's, or a reference whose pictures match, by
                        reading its stream; off: neither (default: the
                        app's, off unless changed)
  --bitrate-stats {on,off}
                        on: read the bitrate of each video compared and of
                        its reference, as the Bitrate Viewer does (its saved
                        packets first), for the bitrate statistics --json,
                        --score-summary and --run-dir write; off: don't, and
                        they are null (default: on)
  --difference          with two test videos: the first minus the second as
                        well, frame by frame (CVVDP second by second); with
                        --csv also in FOLDER as <first>_minus_<second>.csv
  --csv FOLDER          write each video's per-frame scores to FOLDER as
                        <video>.csv (further --cvvdp-display scores as
                        <video>_<display>.csv); nothing is overwritten: a
                        name taken gets a number, <video>_2.csv, which is
                        said, and is in the --json
  --json FILE           also write the results as JSON to FILE; - prints the
                        JSON instead of the tables
  --frames-json FOLDER  write each video's per-frame scores to FOLDER as JSON,
                        <video>.frames.json, as --csv's but JSON (further
                        --cvvdp-display scores as <video>_<display>.frames.json)
  --score-summary FOLDER
                        write the videos' score summary to FOLDER: each
                        metric's score with the statistics and how it was
                        made that Settings > Saved Results picks, as
                        <reference>.score-summary.json and .csv
  --batch CSV           compare the videos a CSV file lists, in place of
                        REFERENCE and TEST, in one run: a row per test video,
                        with the columns reference and test (a file or a
                        pattern), and if wanted sequence and any others
                        (kept for --scores-csv). Paths are relative to the
                        CSV file's folder. The tables come per reference;
                        --json writes {"batch": [the results of each
                        reference]}
  --list FILE           compare what a comparison list (docs/COMPARISON_LIST.md)
                        holds, in place of REFERENCE and TEST: its videos, and
                        for each the metrics, models, crops, scaling, range,
                        film grain and CVVDP display it is measured with, so
                        those options are not given with it. Where it runs
                        (threads, GPUs, decoders) is this command's
  --save-list FILE      write the comparison list of what this command
                        compares to FILE before it runs, for --list to
                        compare it again (not with --batch)
  --scores-csv FILE     write each test video's bitrate (kbps) and scores to
                        FILE, a row per video, as bdrate's --anchor and
                        --test read them
  --worst N             after the tables, each metric's N worst dips: the
                        worst frame of each (a frame within 1 s of a worse
                        one is part of its dip), with every metric's score
                        there
  --segments CONDITIONS
                        list the stretches where scores fall past a
                        threshold, such as "vmaf<90,ssimulacra2<70" (quoted:
                        < and > are the shell's; Butteraugli's worst are
                        high: "butteraugli>2"); a frame is weak where any of
                        them holds. Frames are numbered from the video's
                        first, as its encoder numbers them; a subsample's
                        frames between two weak ones are weak, and CVVDP is
                        judged second by second. "saved" takes the
                        conditions of the weak segment profile in use in the
                        app's Settings > Weak segments, "profile:NAME" those
                        of profile NAME, "preset:KEY" those of a preset
                        (animation, cgi, digital, grainy-film, hdr,
                        preview); those on metrics not compared are left
                        out, and its options apply where none are given
                        here. Conditions after it change it:
                        "preset:grainy-film,vmaf<80" replaces the preset's
                        VMAF condition, and a metric it has none for is
                        added
  --segments-all        a frame is weak only where every condition holds
  --segments-any        a frame is weak where any condition holds, also where
                        the profile or preset says every one must (the
                        default otherwise)
  --segment-min-frames N
                        leave out segments shorter than N frames (default 1)
  --segment-merge-frames N
                        join segments at most N frames apart (default 0)
  --segments-dir FOLDER
                        write each video's segments to FOLDER as
                        <video>.<metrics>.segments.json and .csv, <metrics>
                        the conditions' metrics joined by + (such as
                        <video>.vmaf+ssimulacra2.segments.json)
  --segments-report FILE
                        write every test video's segments to FILE as one
                        report: JSON, or CSV where FILE ends in .csv (a row
                        per segment, led by its video and reference). The
                        fields of --json's path are replaced in it
  --require RULES       a quality gate: the bars each test video's scores
                        must reach, such as "vmaf>=95,vmaf.worst_1_percent>=90"
                        (quoted: < and > are the shell's); a statistic after
                        the metric: score (the default), median, min, max,
                        worst_10_percent, worst_5_percent, worst_1_percent or
                        worst_0.1_percent (CVVDP's but its score: of its
                        seconds). Repeat it to add rules. A video below a bar
                        makes the exit code 3; a metric that does not apply
                        to a video (HDR VMAF of SDR) is left out of its gate
  --fail-on-segments    a quality gate: a test video with a weak segment, by
                        --segments, makes the exit code 3
  --stills FOLDER       write PNGs of the worst frames to FOLDER, as Video
                        Compare's Export frame as PNG makes them (HDR as SDR):
                        <video>.frame<N>.reference.png, .test.png and
                        .side-by-side.png; the JSON lists them
  --stills-from {worst,segments}
                        worst: each metric's worst dips (default); segments:
                        the worst frame of each weak segment (--segments)
  --stills-count N      how many dips of each metric, or segments, the
                        weakest first (default 5)
  --run-dir FOLDER      write each video's result to FOLDER as
                        <video>.metrics.json, the file the app's Save
                        analysis results writes and Metric Graphs' Add saved
                        run opens (further --cvvdp-display results as
                        <video>_<display>.metrics.json)
  --log-file FILE       write the app's log to FILE as well, as the app writes
                        its own: the run in full, whatever -v says (added to
                        if FILE is there; {version}, {date} and {time} are
                        replaced in its path, and with one test video {test}
                        and {reference})
  --name TEMPLATE       name each test video's files (--csv, --segments-dir,
                        --run-dir) after TEMPLATE in place of <video>, with
                        {test} and {reference} (the files' names without
                        extension), {version} (the app's), {date} and {time}
                        (the run's start, YYYYMMDD and HHMMSS), and
                        {sequence} (--batch's); {{ and }} are braces. The same
                        fields are replaced in --json's and --scores-csv's
                        paths
  --notify              send a notification as the run ends, as the app's
                        Settings > Notifications say: to the services on
                        there, with its message, for the outcomes and run
                        lengths it is on for. Whether it was sent is said on
                        the progress lines; the exit code is the run's
  -q, --quiet           no progress, only the results
  -v, --verbose         the app's log as well
  --progress {text,jsonl}
                        text: progress lines for a person; jsonl: a JSON
                        object a line on stderr for a program to read (events
                        run_started, video_started, progress, note, message,
                        problem, video_done, run_done), with -q too
                        (default: text)
  --timeout SECONDS     cancel the run after SECONDS (whole seconds or
                        H:MM:SS) from the command's start, as Ctrl+C does:
                        what finished is given, and the exit code is 124
  --video-timeout SECONDS
                        stop a video whose run takes more than SECONDS from
                        its start; the others go on. It fails with the code
                        timed_out, and the exit code is 124
  --cancel-on-stdin-eof
                        cancel the run, as Ctrl+C does, when standard input
                        ends: for a program that starts this one and cannot
                        send Ctrl+C, closing its end of the pipe
  --settings FILE       read the settings from FILE (a settings.json, such as
                        a copy of the app's) in place of the app's; options
                        left out take its settings, and it is never written
  --no-settings         every setting at its default, as a new install has
                        them, whatever the app's settings say
  --cache-dir FOLDER    read and save the saved scores in FOLDER, in place of
                        the folder the settings name
  --no-save             read the saved scores, but save nothing: no scores,
                        black bars or remux records are written to them
  --no-cache            neither read nor save the saved scores: every metric
                        is calculated, and nothing is kept

)";

const char* const devices_sections = R"(
Shows FFmpeg's version and what would calculate each metric on this PC.

options:
  -h, --help       show this help message and exit
  --json FILE      also write what it finds as JSON to FILE; - prints the JSON
                   instead of the lines
  --settings FILE  read the settings (FFmpeg's folder, the GPU chosen) from
                   FILE in place of the app's
  --no-settings    every setting at its default, whatever the app's say
)";

const char* const bitrate_sections = R"(
Reads each VIDEO's video stream with ffprobe, as the app's Bitrate Viewer tab does, and prints its length, frames and bitrate: the average, and the lowest and highest one-second bitrate (Mb/s).

positional arguments:
  VIDEO                 a video file, or a pattern such as encodes\*.mkv

options:
  -h, --help            show this help message and exit
  --fps RATE            a raw stream's frame rate (.266, .265, .264, .obu),
                        such as 24000/1001, in place of the one it stores:
                        required for one that stores none
  --csv FOLDER          also write each video's frames, seconds and groups of
                        pictures to FOLDER as <video>_bitrate_frames.csv,
                        _seconds.csv and _gops.csv
  --no-adjust-start     with --csv: times from the file's start, not from the
                        stream's first frame
  --difference          with two videos: the first one's bitrate minus the
                        second's as well, from each stream's start: the
                        averages and the seconds both have (paired by number);
                        with --csv also in FOLDER as
                        <first>_minus_<second>_bitrate_frames.csv (at the
                        first's frames), _seconds.csv and _gops.csv
  --json FILE           also write the results as JSON to FILE; - prints the
                        JSON instead of the table
  -q, --quiet           no progress, only the results
  --settings FILE       read the settings (FFmpeg's folder, the saved
                        bitrate's folder) from FILE in place of the app's
  --no-settings         every setting at its default, whatever the app's say
  --cache-dir FOLDER    read and save the saved bitrate in FOLDER, in place of
                        the folder the settings name
  --no-save             read the saved bitrate, but save none
  --no-cache            neither read nor save the saved bitrate

)";

const char* const saved_sections = R"(
The comparisons the app has saved (Settings > Saved Results > Folder, the
Saved Results tab), without their videos: their files may be gone.

positional arguments:
  {list,show,delete,rebuild,relocate,audit}
                        list: every saved comparison, newest first, with its
                        ID; show: the scores of those ITEM names, as compare
                        gives them; delete: those ITEM names (asks nothing);
                        rebuild: read every saved comparison's folder into
                        the index again (Settings > Saved Results > Rebuild
                        index); relocate FROM TO: the saved paths under the
                        folder FROM rewritten to TO, where the file there is
                        the one the scores were made from (Saved Results >
                        Relocate files); audit: the Health Report (files
                        there, stale or lost, older formats, duplicates, how
                        each was scored) and the Report Card (scores, worst
                        1 %, weak segments, metrics missing) of every saved
                        comparison, as Saved Results > Reports...
  ITEM                  a saved comparison's ID, or the first hex digits of
                        it (at least 6; 12 to delete), or for show a test
                        video's path: every comparison of that video; for
                        relocate, the folders FROM and TO

options:
  -h, --help            show this help message and exit
  --filter TEXT         list and audit: only those whose label, test
                        video's or reference's path has TEXT in it (as the
                        Saved Results tab's Filter)
  --dry-run             relocate: say what would be rewritten, and rewrite
                        nothing
  --json FILE           also write the results as JSON to FILE (compare's,
                        format 2; audit's: saved-audit-1); - prints the JSON
                        instead of the tables
  --csv FOLDER          write each video's per-frame scores to FOLDER as
                        <video>.csv; audit: the reports as CSV to FOLDER
                        (saved-audit-<report>.csv) or to a FILE ending .csv
  --frames-json FOLDER  write them as JSON, <video>.frames.json
  --score-summary FOLDER
                        write their score summary,
                        <reference>.score-summary.json and .csv (the
                        columns Settings > Saved Results picks)
  --run-dir FOLDER      write each video's result as <video>.metrics.json
  --worst N             after the tables, each metric's N worst dips
  --segments CONDITIONS
                        the weak segments where scores fall past these, such
                        as "vmaf<90,ssimulacra2<70"; or saved, profile:NAME or
                        preset:KEY, as compare takes them
  --segments-all        a frame is weak only where every condition holds
  --segments-any        a frame is weak where any condition holds
  --segment-min-frames N
                        leave out segments shorter than N frames (default 1)
  --segment-merge-frames N
                        join segments at most N frames apart (default 0)
  --segments-dir FOLDER
                        write each video's segments to FOLDER, as compare's
  --segments-report FILE
                        write every video's segments to FILE as one report
  --stills FOLDER       write PNGs of the worst frames to FOLDER, as compare's
                        (the videos must still be there)
  --stills-from {worst,segments}
                        worst: each metric's worst dips (default); segments:
                        the worst frame of each weak segment
  --stills-count N      how many dips of each metric, or segments (default 5)
  --report {health,card,both}
                        audit: which report (default both)
  -m, --metrics METRICS
                        audit: the metrics the Report Card's Missing is
                        against, comma-separated, or all (default: the
                        settings' default metrics)
  -q, --quiet           only the results
  --settings FILE       read the settings (the saved results' folder, the
                        weak segment profiles) from FILE in place of the app's
  --no-settings         every setting at its default, whatever the app's say
  --cache-dir FOLDER    the saved results in FOLDER, in place of the
                        settings' folder (compare --cache-dir's)
)";

const char* const settings_sections = R"(
Carries the settings to another PC or profile, as Settings > General >
Export settings and Import settings do, and the weak segment profiles alone,
as Settings > Weak segments' Export and Import do. No export holds a
notification service's key, webhook or token: enter them again after an
import. Close the window before importing: it saves its own settings over
an import made while it is open.

positional arguments:
  {export,profiles,import}
                        export: the settings to FILE, without this PC's
                        folders, FFmpeg's folder, GPU and window (--complete:
                        with them); profiles: the weak segment profiles NAME
                        names (Default for Default; every one where none is
                        named) to FILE; import: FILE's settings or profiles
                        into the app's settings (or --settings FILE's)
  FILE                  the file to write or read (.json)
  NAME                  profiles: a weak segment profile's name

options:
  -h, --help            show this help message and exit
  --complete            export: this PC's folders, GPU and window too, for
                        PCs that share their storage and FFmpeg's place
  --profiles-only       import: a settings file's weak segment profiles
                        alone, its other settings left out (Import
                        profiles... in Settings > Weak segments)
  --on-conflict {replace,keep-both,skip}
                        import: what to do with a profile whose name is
                        taken here with other rules (asked for when there
                        is one): replace it, keep both (the file's renamed
                        as Name (2)) or skip it
  --settings FILE       read the settings from FILE in place of the app's;
                        import writes FILE
  --no-settings         export: every setting at its default
)";

const char* const report_sections = R"(
Reports the scores of run files (.metrics.json: compare --run-dir, the
window's Export > Run file) as compare reports them, without their videos.

positional arguments:
  RUNFILE               a run file

options:
  -h, --help            show this help message and exit
  --json FILE           also write the results as JSON to FILE (compare's,
                        format 2); - prints the JSON instead of the tables
  --csv FOLDER          write each video's per-frame scores to FOLDER as
                        <video>.csv
  --frames-json FOLDER  write them as JSON, <video>.frames.json
  --score-summary FOLDER
                        write their score summary,
                        <reference>.score-summary.json and .csv (the
                        columns Settings > Saved Results picks)
  --run-dir FOLDER      write each video's result as <video>.metrics.json
  --worst N             after the tables, each metric's N worst dips
  --segments CONDITIONS
                        the weak segments where scores fall past these, such
                        as "vmaf<90,ssimulacra2<70"; or saved, profile:NAME or
                        preset:KEY, as compare takes them
  --segments-all        a frame is weak only where every condition holds
  --segments-any        a frame is weak where any condition holds
  --segment-min-frames N
                        leave out segments shorter than N frames (default 1)
  --segment-merge-frames N
                        join segments at most N frames apart (default 0)
  --segments-dir FOLDER
                        write each video's segments to FOLDER, as compare's
  --segments-report FILE
                        write every video's segments to FILE as one report
  --stills FOLDER       write PNGs of the worst frames to FOLDER, as compare's
                        (the videos must still be there)
  --stills-from {worst,segments}
                        worst: each metric's worst dips (default); segments:
                        the worst frame of each weak segment
  --stills-count N      how many dips of each metric, or segments (default 5)
  -q, --quiet           only the results
  --settings FILE       read the settings (the score summary's columns) from
                        FILE in place of the app's
  --no-settings         every setting at its default, whatever the app's say
)";

const char* const target_sections = R"(
Where each sequence's encodes reach a score: the rate (or another column,
such as crf) at which the curve bdrate integrates, the log of the rate
against the score interpolated with PCHIP, reaches --value. Beyond the
scores the encodes have, the straight line through the two nearest goes on
to it, marked as extrapolated.

options:
  -h, --help       show this help message and exit
  --scores FILE    the encodes: a CSV file with a row per encode (compare
                   --scores-csv: the columns sequence, kbps and the
                   metrics' scores), compare's --json, or run files
                   (.metrics.json); repeat it, or give a pattern, for more
  --metric KEY     the metric: vmaf, vmaf_neg, vmaf_v1, vmaf_hdr, psnr,
                   ssim, psnr_yuv, psnr_yuv_mse, ssim_yuv, xpsnr, ms_ssim,
                   ms_ssim_yuv, psnr_hvs, cambi, ciede2000, vmaf_yuv,
                   ssimulacra2, butteraugli, cvvdp
  --value N        the score to reach
  --by COLUMN      kbps (default), or a CSV file's column of numbers, such
                   as crf from compare --batch's extra columns
  --stat STAT      the statistic to reach, from JSON files only: score (the
                   default, the one the app shows), median, min, max,
                   worst_10_percent, worst_5_percent, worst_1_percent,
                   worst_0.1_percent
  --sequence NAME  only this sequence (its reference's name without the
                   extension)
  --json FILE      also write the answers as JSON to FILE; - prints the
                   JSON instead of the table
  -q, --quiet      no warnings, only the results

)";

const char* const diff_sections = R"(
How a run's scores differ from an earlier one's, for an encoding loop: each
statistic of each metric both have (old, new and the change), and with
--segments, which of the old run's weak segments are fixed, which remain
(overlapping a new one) and which new ones appeared.

positional arguments:
  OLD                   the earlier run: a run file (.metrics.json), or a
                        saved comparison's ID (at least 6 hex digits, saved
                        list gives them)
  NEW                   the later run, in either form

options:
  -h, --help            show this help message and exit
  --segments CONDITIONS
                        the weak segments where scores fall past these, such
                        as "vmaf<90,ssimulacra2<70"; or saved, profile:NAME or
                        preset:KEY, as compare takes them
  --segments-all        a frame is weak only where every condition holds
  --segments-any        a frame is weak where any condition holds
  --segment-min-frames N
                        leave out segments shorter than N frames (default 1)
  --segment-merge-frames N
                        join segments at most N frames apart (default 0)
  --json FILE           also write the differences as JSON to FILE; - prints
                        the JSON instead of the table
  -q, --quiet           no warnings, only the results
  --settings FILE       read the settings (the saved results' folder, the
                        weak segment profiles) from FILE in place of the app's
  --no-settings         every setting at its default, whatever the app's say
  --cache-dir FOLDER    a saved comparison's ID is looked for in FOLDER, in
                        place of the settings' folder (compare --cache-dir's)

)";

const char* const bdrate_sections = R"(
Calculates each sequence's BD-rate (Bjontegaard delta rate) for each metric: how much more (+) or less (-) bitrate the test encoder needs than the anchor for the same score, in %, over the scores both reach; then their mean and median. Each encoder's rate curve is the log of its rate against the score, interpolated with PCHIP; give each sequence at least 4 encodes.

options:
  -h, --help          show this help message and exit
  --anchor FILE       the anchor's encodes: a CSV file with a row per encode
                      and the columns sequence, kbps, and the scores of any
                      metrics by key (vmaf, psnr, ...; empty where not
                      scored), other columns only read for --group-by; or a
                      JSON file, compare's --json (an encode per video) or a
                      run file (.metrics.json)
  --test FILE         the test encoder's encodes, in either form; sequences
                      are paired by name
  -m, --metrics LIST  comma-separated: vmaf, vmaf_neg, vmaf_v1, vmaf_hdr,
                      psnr, ssim, xpsnr, ssimulacra2, butteraugli, cvvdp,
                      psnr_yuv, psnr_yuv_mse, ssim_yuv, ms_ssim, ms_ssim_yuv,
                      psnr_hvs, cambi, ciede2000, vmaf_yuv; a plane of
                      psnr_yuv, ssim_yuv, ms_ssim_yuv, psnr_hvs or vmaf_yuv
                      with _y, _u or _v (psnr_yuv_u); or all but vmaf_hdr and
                      the planes (default: those the files have columns for)
  --group-by COLUMN   a column of the anchor's file, such as class: a mean and
                      median for each of its values as well
  --json FILE         also write the results as JSON to FILE; - prints the
                      JSON instead of the table
  -q, --quiet         no warnings, only the results

)";

const std::string version_text = std::string("VideoMetricsLab ") + VML_VERSION;

}  // namespace vml::cli::argument_texts

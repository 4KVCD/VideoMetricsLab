# Comparison lists

A comparison list is a file that says what is compared and how each
comparison is measured. `compare --save-list FILE` writes the list of what
a command compares; `compare --list FILE` compares what a list holds, in
place of REFERENCE, TEST and the options that say how videos are measured.
The same list gives the same comparisons on any computer, with any saved
settings.

```powershell
# Plan once, with every option, and save what is compared:
.\VideoMetricsLab-cli.exe compare ref.mkv x265\*.mkv -m vmaf,psnr,cvvdp --frames 0-999 `
    --scale-to both --cvvdp-display "65-inch 4K HDR TV, 1000 nits, living room" --save-list x265.comparison.json
# Compare it again later, or on another computer:
.\VideoMetricsLab-cli.exe compare --list x265.comparison.json --json x265.json
```

## What a list holds, and what it does not

A list holds, for each comparison, its test video and how it is measured:
the metrics, the VMAF models, the subsampling, the scaler and which video is
scaled, the range compared, the black bars and crops, a resolution test's
width, the film grain choice and the CVVDP display. The variants a command
makes are entries of their own: the other scaling direction (`--scale-to
both`), the film grain twin (`--film-grain both`), CVVDP on each further
display (`--cvvdp-display`), and each resolution test.

Where and with what the comparisons run is not in the list. It comes from
the command that runs the list and its settings: threads, GPU decoding and
which GPU, the VVC decoder, CPU or GPU for each metric, and Vship's build.
So these options are given with `--list`, as are those that say how videos
are read (`--colour`, `--fps`, `--size`, `--pix-fmt`), what is written
(`--json`, `--csv`, `--frames-json` and the others) and how the run goes
(`--recalculate`, `--timeout`, the quality gates). The options a list holds
are refused with it: `-m`, `--model`, `--model-v1`, `--model-hdr`,
`--black-bars`, `--source-crop`, `--test-crop`, `--scale-to`, `--scaler`,
`--resolution-test`, `--duration`, `--range`, `--frames`, `--film-grain`,
`--cvvdp-display`, `--cvvdp-fill`, `--subsample`, `--batch` and
`--save-list`.

`--save-list` writes the list after the videos are read and before they are
compared, so a run that is cancelled or fails still leaves it. A test video
that could not be read is written as a plain entry: compared from the list,
it is refused again. Paths are written absolute; a path in a list that is
not absolute is taken from the list's folder. `--save-list` is not used
with `--batch`.

## In the window

The Videos tab's **Comparison file** button saves and opens the same files.
**Save comparison...** writes the reference and every row of the list, ticked
or not, each with the options, metrics, film grain choice and CVVDP display
it has, in the table's order; `compare --list` then compares exactly them,
and finds the scores the window saved. It waits until the videos are read,
as a video's film grain choice is only known then. A row the file cannot
hold is left out and named: one with no metrics ticked, a variant whose video
was removed, and a row imported from a run file that the command line would
not compare as it was. **Open comparison...** replaces the reference and the
rows with a file's (the window's or `--save-list`'s), reads the videos, and
adds the variants and resolution tests once their videos are read. Where and
with what it runs is this computer's, as with `--list`.

A list that cannot be read, or says what this version cannot compare,
ends the command with exit code 4 and the code `list_unreadable` before
anything is read or run; the message says what is wrong and where.

## The file

The file is JSON, led by `app`, `version`, `commit` and `format`
(`"comparison-list-1"`) as every file the app writes
([The results file](RESULTS_JSON.md#the-format-of-each-file)). Its schema is
[`schemas/comparison-list.schema.json`](schemas/comparison-list.schema.json).
Every field of an entry is written, defaults included, so that a later
version's defaults do not change what a list compares. A field the format
does not have is refused rather than ignored.

| Key | Meaning |
| --- | --- |
| `reference` | The reference video. |
| `reference_film_grain` | `"with"` or `"without"`: the film grain choice the reference is read with, where it has one. |
| `metrics_named` | Whether the metrics were named (`-m`): a metric named that cannot be calculated for a video is then a failure, else a note. |
| `entries` | The comparisons, in the order they are compared (below). |

Each entry:

| Key | Meaning |
| --- | --- |
| `id` | The entry's number, which the entries after it link to. |
| `video` | The test video's file (a resolution test's: the reference). |
| `other_direction` | `true`: the other scaling direction of the entry before it of the same video. |
| `film_grain_twin_of` | The `id` of the entry it is the film grain twin of: the same video, with the other choice. |
| `cvvdp_display_of` | The `id` of the entry whose CVVDP it scores on another display: its metrics are `["cvvdp"]`. |
| `metrics` | The metrics' keys, as `-m` takes them. |
| `model`, `model_v1`, `model_hdr` | The VMAF models, as `--model`, `--model-v1` and `--model-hdr` name them; `model` may be a model file's path. |
| `subsample` | `--subsample`: every Nth frame. |
| `scaler`, `scale_to` | `--scaler`, and `--scale-to`'s `test` or `reference`. |
| `range` | `start`, `end` and `unit` (`seconds`, `frames` or `milliseconds`); `end` 0 is the videos' end, both 0 the whole videos. |
| `lead_frames` | Optional: `source` and `test`, the frames passed over at the start of the reference and of the test video before the two are paired (the Options panel's **Lead**, `--source-lead`, `--test-lead`; a pair lined up at an offset has one). The range counts the reference's frames. Left out: no lead. |
| `lead_seconds` | Optional: `source` or `test` (one of them), a lead given as a time, in seconds (`--source-lead 8:00` is `{"source": 480}`): where the test video starts in the reference (or the reference in the test video), roughly. The pair is lined up by content around it when the list runs, as the command line does. As on the command line, it goes with no `lead_frames`, no range (`range` of the whole videos) and no `resolution_test`. Left out: no lead given as a time; a row lined up already keeps the `lead_frames` and `range` found instead. |
| `black_bars`, `source_crop`, `test_crop` | `--black-bars` (`manual` where crops are given), and the crops as `top:bottom:left:right`. |
| `resolution_test` | A resolution test's `width` and `scaler`. |
| `cvvdp` | `{"automatic": true, "fill": ...}`: the display that suits each video; or `{"preset": NAME, "settings": {...}}`: the display, as the app's CVVDP presets save it. |
| `film_grain` | `"with"` or `"without"`, where the video has a film grain choice. |

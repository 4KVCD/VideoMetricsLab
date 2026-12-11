# Contributing

Thanks for helping improve VideoMetricsLab. Start with an issue for
large changes, new playback backends, or changes to metric definitions.

## Development setup

The app is C++ (`cpp`), for Windows and macOS (Apple silicon); on Linux it
builds for its tests, without a package. On Windows you need Visual Studio
2022 or its Build Tools with the C++ tools, CMake 3.25 or newer, Qt 6.12's
MSVC 2022 build with Qt's translations, and MinGW-w64's `g++` for the native
libraries. From the repository root:

```powershell
cd cpp
cmake --preset windows -DCMAKE_PREFIX_PATH=C:/Qt/6.12.0/msvc2022_64
cmake --build --preset windows-release
build\windows\app\Release\VideoMetricsLab.exe
```

The build makes the native libraries (`resources/native`) too, the first time
and whenever their source changed.

[cpp/README.md](cpp/README.md) has the rest: the other systems' presets, the
layout, and how the app is checked. Install FFmpeg 9 or newer with `libvmaf`
and `xpsnr`, and put its `bin` directory on PATH, with `ffprobe` beside it.
See [known limitations](docs/KNOWN_ISSUES.md).

The repository's scripts are Python (3.11 or newer):

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## Tests and style

From `cpp`, after building Release and Debug:

```powershell
ctest --preset windows-release
ctest --preset windows-debug
```

These are the tests, at most 100 ms each. Real videos are scored by the
golden suite (`cpp/README.md`). Tests that need a GPU, or FFmpeg, skip
themselves without it. The golden suite's synthetic cases need only FFmpeg:
`golden.py clips --synthetic` makes their clips, and a run with your build
compared to one with the build before your change shows what it changed.

The macOS build makes clang's warnings errors, and clang warns about things
MSVC does not (a brace list that leaves out a field). To find them on
Windows, `scripts\check_clang.ps1` compiles everything with clang-cl and the
Mac's warnings (`cpp/README.md`).

From the repository root, after changing a script or the window's text:

```powershell
.venv\Scripts\python.exe -m ruff check scripts cpp/tests
.venv\Scripts\python.exe scripts\i18n_catalog.py check
git diff --check
```

The catalogs are also checked as the tests are built: while one lacks a text
of the window or keeps one it no longer has,
`I18n.EveryCatalogHasTheWindowsTextsAndNoOthers` fails and lists them (with
no Python 3 found by CMake, it skips).

`vml_appearance_tests` draws the window in VML Modern, light and dark. It
checks that every widget's role is one the style sheet styles. Dark needs a
platform that takes the app's dark, so offscreen it is skipped. To save
every tab in each look as PNGs for a review, from `cpp`:

```powershell
$env:VML_TEST_ON_SCREEN = '1'; $env:VML_UI_SNAPSHOTS = 'C:\path\to\snapshots'
build\windows\tests\Release\vml_appearance_tests.exe
```

Tests run offscreen and isolate settings and saved scores. Preserve that
isolation in new tests. Some tests run actual FFmpeg encodes; do not replace
those with mocked success merely to make CI green. Hardware playback, HDR,
audio sync and performance still need interactive testing on real hardware.

Follow `cpp/README.md`'s rules for the code and nearby code: warnings are
errors, keep per-frame work in arrays, keep expensive work off the window's
thread, and start programs through `vml_platform` (`process.h`). Read [the
architecture guide](docs/ARCHITECTURE.md).

## Pull requests

- One bug fix per commit, with its test in the same commit where a test can
  catch the bug coming back.
- Explain the symptom, cause, fix and verification in the commit body.
- Keep refactors separate from behavior changes. Avoid unrelated formatting.
- For bug fixes, check that the new test fails without the fix.
- Treat persistence/cache changes as deliberate behavior changes and document them.
- Document new settings and any changes to score interpretation.
- Include screenshots for UI changes, using generated or shareable media:
  before and after, in light and dark. Give new controls their role
  ([the window's interface](docs/ARCHITECTURE.md#the-windows-interface)).
- Report skipped tests and hardware-dependent checks you could not perform.

Do not commit private media, user result caches, local settings, binaries or
secrets. A result export can contain absolute media paths. Never clear real
user caches as test setup. Do not silently upgrade a contributor's runtime.

## Contributing from a program

A program can build the app, run its tests and check what a change does to
the scores with no GPU, no screen and no video of yours: everything below
needs only the setup above (its FFmpeg with libx264, for the clips). The
same steps serve a person.

**Check a change against its base branch.** Build the commit your change
started from beside it, in a worktree of its own, then run the golden
suite's synthetic cases with each build and compare. From the repository
root (`origin` is the main repository here; in a clone of a fork, its
remote for the main one):

```powershell
git fetch origin
git worktree add ..\vml-base (git merge-base HEAD origin/release/v3.1)   # the branch your change is based on
pushd ..\vml-base
cd cpp; cmake --preset windows -DCMAKE_PREFIX_PATH=C:/Qt/6.12.0/msvc2022_64; cmake --build --preset windows-release
popd
.venv\Scripts\python.exe cpp\tests\golden\golden.py clips --synthetic
.venv\Scripts\python.exe cpp\tests\golden\golden.py run --synthetic --out ..\golden-base --app ..\vml-base\cpp\build\windows\cli\Release\vml-cli.exe
.venv\Scripts\python.exe cpp\tests\golden\golden.py run --synthetic --out ..\golden-change --app cpp\build\windows\cli\Release\vml-cli.exe
.venv\Scripts\python.exe cpp\tests\golden\golden.py compare ..\golden-base ..\golden-change
```

- Each checkout's `resources\native` must hold the native libraries
  (`nvdec_frames`, `vpl_frames`, `amf_frames`, `mf_frames`,
  `software_frames`, `d3d11_tonemap`) before its run. A build without them
  still runs, decodes through FFmpeg and gives the same scores, so the
  comparison would say `same` without the app's decoders having been used.
- `clips --synthetic` makes the clips from FFmpeg's test sources, once, in
  the folder `VML_GOLDEN_CLIPS` names, or `Documents\VideoMetricsLab-golden\clips`.
- `run` exits 2 when a clip is missing or a case named with `--case` is
  not one, and 1 when a case's saved scores could not be made first. It
  exits 0 even when a case failed: each case's line says `exit N`. Every
  synthetic case exits 0; check that before comparing, as two runs that
  failed alike compare as the same. On a machine with no GPU the app can
  use, give both runs `--without cvvdp`: CVVDP is calculated on a GPU only.
- Each case's folder holds its exit code (`exit_code.txt`), its tables
  (`stdout.txt`), `results.json`, the per-frame CSV files (`csv`) and what
  it saved (`saved_scores.json`); `stderr.txt` holds what it said of
  problems, empty when there were none, and is not compared.
- `compare` prints each case as `same` or `DIFFERENT` with every metric
  that differs, then "N of M cases the same", and exits 0 when every case
  is the same, 1 otherwise; check that it counted every case (16). It passes
  over what differs between any two runs (times, places, the version and
  commit, which build saved a score) and holds the exit codes, the tables,
  the CSV files and the JSON exactly. `--digits N` holds the JSON's numbers
  to N significant digits; the tables and CSV files are still held
  character for character.
- Run both builds on one machine, with the same clip files (do not make
  them again between the runs), the same FFmpeg, no `VML_` variables set,
  and each into a new folder. Two such runs of one build are identical: if
  they are not, that is a bug to report. Two machines can differ: a metric
  calculated on a GPU on one may be calculated on the CPU on the other, or
  the clips come from another FFmpeg.

A change that means to change a score says which cases differ, and why
each difference is the one meant.

**Read a run's results.** For a run of your own, `vml-cli compare ...
--no-settings --no-cache --json out.json` uses the default settings, not
the app's saved ones, and calculates every score again rather than reading
saved ones. It still keeps its GPU checks and its metric times
(`speeds.json`) in the app's folder: set `VML_HOME` to an empty folder for
a run wholly apart.

- The exit code says how the run went ([the user guide](docs/USER_GUIDE.md#command-line):
  0 done, 1 a video or metric failed or a file could not be written, 2 a
  wrong command, 3 a quality gate missed, 4 an input not read, 124 timed
  out, 130 cancelled; when more than one applies, 130 comes first, then
  124, 4, 1 and 3). With 2 no JSON is written: do not read an `out.json`
  left from an earlier run.
- The JSON follows `docs/schemas/results.schema.json`. Every error,
  failure, note and reason in it has a code that does not change from
  version to version ([the results file](docs/RESULTS_JSON.md#codes));
  read the codes, not the text beside them.
- `--progress jsonl` writes the run's progress as JSON lines, one event a
  line, ending with `run_done` and the exit code, for a program that
  follows a long run.
- `vml-cli devices --json -` says FFmpeg's version and what would
  calculate each metric on the machine.

**What a pull request's Verification shows.** What you ran and what it
gave, so that a reviewer can tell what was checked without running it.
Put it under the template's "Tests run, hardware used, and checks not
performed":

- the tests: Release and Debug, how many passed, and any skipped;
- the golden suite's compare: "N of M cases the same", or the cases that
  differ and why;
- for a change to how a video is read or scored, a run on a video that
  shows it, with the command, its exit code and the scores before and
  after;
- the machine: the system, the GPU and its driver (or none) and FFmpeg's
  version;
- what was not checked: the window, a GPU maker's route, real videos. A
  change to the window needs a person to look at it, in light and dark.

Say when a program made the change or ran the checks, and which of them a
person looked at. Media you made to show a bug is described by how it was
made (an FFmpeg command line), not attached.

## Reporting problems

Use the bug report form with exact steps, expected/actual behavior,
versions and sanitized diagnostics. Prefer a small generated reproducer over
a feature film. The environment switches in
[TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md#switches-for-narrowing-a-problem-down)
turn one part of the app off or another way at a time (seeking, the app's
decoders, its CPU metrics, a GPU maker): say which ones change what you
see.

A program filing an issue through GitHub's API (or `gh issue create`) does
not pass through the form, so it writes the form's layout itself: each
field as a `### ` heading with the form's label (`### What happened`), a
blank line, then its value, or `_No response_` for one left empty; and the
two checkboxes under `### Before posting` as `- [X] ` and their text. A
program reading an issue finds the fields by those headings. Send suspected vulnerabilities through [SECURITY.md](SECURITY.md).
Keep discussion respectful and focused on the code; see
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

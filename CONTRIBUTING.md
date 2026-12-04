# Contributing

Thanks for helping improve VideoMetricsLab. Start with an issue for
large changes, new playback backends, or changes to metric definitions.

## Development setup

The app is C++ (`cpp`), built on Windows for now; macOS and Linux come
later. You need Visual Studio 2022 or its Build Tools with the C++ tools,
CMake 3.25 or newer, Qt 6.12's MSVC 2022 build with Qt's translations, and
MinGW-w64's `g++` for the native libraries. From the repository root:

```powershell
./scripts/build_gpu_frames.ps1
./scripts/build_d3d11_tonemap.ps1
cd cpp
cmake --preset windows -DCMAKE_PREFIX_PATH=C:/Qt/6.12.0/msvc2022_64
cmake --build --preset windows-release
build\windows\app\Release\VideoMetricsLab.exe
```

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

From the repository root, after changing a script or the window's text:

```powershell
.venv\Scripts\python.exe -m ruff check scripts cpp/tests
.venv\Scripts\python.exe scripts\i18n_catalog.py check
git diff --check
```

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

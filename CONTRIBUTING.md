# Contributing to VideoMetricsLab

Thanks for helping improve VideoMetricsLab. For large changes, new playback backends, or changes to metric definitions, please open an issue first to align on design.

## Development Setup

VideoMetricsLab is a C++20/Qt 6 application (`cpp/`) targeting Windows and macOS (Apple Silicon); Linux builds are supported for running tests.

**Windows prerequisites:**
- Visual Studio 2022 (or Build Tools) with C++ Desktop Development
- CMake 3.25+
- Qt 6.12 (MSVC 2022 build, including `qttranslations`)
- MinGW-w64 `g++` on `PATH` (for building the native helper DLLs)
- FFmpeg 9+ with `libvmaf` and `xpsnr` (`ffmpeg` and `ffprobe` on `PATH`)

```powershell
cd cpp
cmake --preset windows -DCMAKE_PREFIX_PATH=C:/Qt/6.12.0/msvc2022_64
cmake --build --preset windows-release
build\windows\app\Release\VideoMetricsLab.exe
```

The CMake build automatically compiles the native helper libraries into `resources/native/` on the first build and whenever their sources change. See [cpp/README.md](cpp/README.md) for macOS/Linux presets, repository layout, and testing details, and [Known Limitations](docs/KNOWN_ISSUES.md) for current platform caveats.

**Python environment (for repository scripts & golden tests, Python 3.11+):**

```powershell
py -3 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

## Tests, Linting & Style

Build both Release and Debug presets and run the unit tests from `cpp/`:

```powershell
ctest --preset windows-release
ctest --preset windows-debug
```

- **Fast unit tests (≤100 ms each):** Tests run offscreen with isolated settings and caches. Hardware- or FFmpeg-dependent tests skip automatically when unavailable. Do not mock out real FFmpeg encodes just to turn CI green.
- **Clang warning parity:** macOS treats Clang warnings as errors (catching issues MSVC ignores, such as missing struct initializers). On Windows, run `scripts\check_clang.ps1` before opening a pull request to verify with `clang-cl`. It cannot see Mac-only code or differences in the Mac's standard library (such as `std::to_string` of a file time's count); those show when the release branch is built on a Mac.
- **Scripts & translations (from repo root):**

```powershell
.venv\Scripts\python.exe -m ruff check scripts cpp/tests
.venv\Scripts\python.exe scripts\i18n_catalog.py check
git diff --check
```

`I18n.EveryCatalogHasTheWindowsTextsAndNoOthers` also verifies translation catalogs during `ctest` (skipped if CMake cannot find Python 3).

- **UI appearance checks:** `vml_appearance_tests` verifies widget style roles in VML Modern (light mode offscreen; dark mode requires a real display). To capture light and dark screenshots of every tab for UI review:

```powershell
$env:VML_TEST_ON_SCREEN = '1'
$env:VML_UI_SNAPSHOTS = 'C:\path\to\snapshots'
build\windows\tests\Release\vml_appearance_tests.exe
```

Follow the coding rules in [cpp/README.md](cpp/README.md) and [Architecture](docs/ARCHITECTURE.md): warnings are errors, keep per-frame loops array-backed, keep heavy work off the UI thread, and spawn subprocesses through `vml_platform` (`process.h`).

## Pull Request Guidelines

- **Focused commits:** One bug fix or feature per commit, with its regression test included when feasible. Keep refactors separate from behavior changes, and avoid unrelated formatting noise.
- **Clear commit bodies:** Explain symptom, root cause, fix, and verification. Confirm that new bug-fix tests fail before the fix.
- **Document visible changes:** Document new settings, persistence/cache changes, and score interpretation changes.
- **UI changes:** Include before/after screenshots in both light and dark themes using generated or shareable media, and assign proper widget roles ([The window's interface](docs/ARCHITECTURE.md#the-windows-interface)).
- **Hardware checks:** Hardware playback, HDR output, audio sync, and performance require testing on real hardware. Explicitly report any skipped tests or unchecked hardware paths.
- **Never commit** private media, user caches, local settings, build artifacts, or secrets. Exported results can contain absolute paths—sanitize before sharing. Never clear real user caches in tests or silently upgrade a contributor's runtime.

## Verifying Score Parity (Golden Suite & Automated Runs)

Anyone—or any automated agent—can verify that a change does not alter scores using only FFmpeg (with `libx264`) and no GPU or private test media.

### Compare against the base branch

Build the base commit in a separate worktree and run the synthetic golden suite on both builds:

```powershell
git fetch origin
git worktree add ..\vml-base (git merge-base HEAD origin/release/v3.2)
pushd ..\vml-base\cpp
cmake --preset windows -DCMAKE_PREFIX_PATH=C:/Qt/6.12.0/msvc2022_64
cmake --build --preset windows-release
popd

.venv\Scripts\python.exe cpp\tests\golden\golden.py clips --synthetic
.venv\Scripts\python.exe cpp\tests\golden\golden.py run --synthetic --out ..\golden-base --app ..\vml-base\cpp\build\windows\cli\Release\vml-cli.exe
.venv\Scripts\python.exe cpp\tests\golden\golden.py run --synthetic --out ..\golden-change --app cpp\build\windows\cli\Release\vml-cli.exe
.venv\Scripts\python.exe cpp\tests\golden\golden.py compare ..\golden-base ..\golden-change
```

Key details:
- Ensure `resources\native\` is populated in both worktrees (`nvdec_frames`, `vpl_frames`, `amf_frames`, `mf_frames`, `software_frames`, `d3d11_tonemap`); otherwise the app silently falls back to FFmpeg decoding and won't exercise the native decoders.
- `clips --synthetic` generates test clips once in `VML_GOLDEN_CLIPS` (default `Documents\VideoMetricsLab-golden\clips`).
- On a machine without a supported GPU, pass `--without cvvdp` to both `run` commands.
- Check that every synthetic case exited `0` (two identically failing runs would compare as `same`). `compare` verifies all 16 cases across exit codes, tables, per-frame CSVs, and JSON (ignoring volatile timestamps/paths; pass `--digits N` to relax JSON precision if needed).
- Run both builds on the same machine with the same clips, same FFmpeg, and no `VML_*` environment overrides. If a change intentionally alters scores, list which cases changed and why.

### Scripted CLI checks

For isolated CLI runs, use `--no-settings --no-cache --json out.json` (and set `VML_HOME` to a temporary directory to isolate GPU checks and `speeds.json`):

- Check [CLI Exit Codes](docs/CLI.md#exit-codes) (`0` success, `1` failure/write error, `2` bad CLI args with no JSON written, `3` quality gate failed, `4` unreadable input, `124` timeout, `130` canceled).
- Match on stable JSON error/note codes ([RESULTS_JSON.md](docs/RESULTS_JSON.md#codes)), not human-readable messages.
- Use `--progress jsonl` for machine-readable progress and `vml-cli devices --json -` to inspect detected hardware.

### PR Verification section

Under **"Tests run, hardware used, and checks not performed"** in the PR template, report:
1. Release and Debug `ctest` pass/skip counts.
2. Golden suite comparison result (`N of M cases the same`, or which cases differed and why).
3. For media/scoring changes, a concrete command, exit code, and before/after scores.
4. Host OS, GPU and driver version (or none), and FFmpeg version.
5. Anything not checked (UI visual check in light/dark, other GPU vendors, real-world videos), plus whether an automated tool authored or verified the change. Describe synthetic reproducers via their FFmpeg command instead of attaching media.

## Reporting Problems

Use the GitHub bug report template with exact steps, versions, and sanitized logs. Prefer a short FFmpeg-generated reproducer over a full movie. Use the diagnostic environment switches in [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md#switches-for-narrowing-a-problem-down) to note which subsystem toggle changes the behavior.

When filing issues via the GitHub API or `gh issue create`, preserve the issue form headings (`### What happened`, etc., with `_No response_` for empty fields and `- [X] ` checkboxes under `### Before posting`) so automated tooling can parse them.

Report suspected security vulnerabilities privately via [SECURITY.md](SECURITY.md). Please follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

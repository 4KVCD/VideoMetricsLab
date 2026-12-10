"""Holds the app's command line to an earlier run of it, on real videos.

Five commands:

    golden.py clips [--synthetic]      makes the short clips cases.json uses
                                       (--synthetic: those made from FFmpeg's
                                       own test sources, which need no video)
    golden.py run --out DIR --app EXE [--case NAME ...] [--synthetic]
                  [--seed-app EXE] [--jobs N]
                                       runs every case (or those named, or
                                       the synthetic ones) with an app's
                                       vml-cli (--seed-app: the one that saves
                                       scores first, in the cases that need
                                       saved scores)
    golden.py compare DIR_A DIR_B [--digits N]
                                       holds two runs' results to each other
    golden.py facts DIR --out FILE [--label "OS MAKER"]
                                       writes a run's routes (see parity) to
                                       a small file, to bring a run made on
                                       another machine
    golden.py parity A B [--label "OS MAKER"] [--first-label TEXT]
                  [--exceptions FILE]  holds run B's routes to run A's (each
                                       a run's folder or its facts file)

Each case runs with a fresh profile (no saved scores, and no settings but
the case's own "settings"; a case with "seeds" has scores saved in it
first) and keeps the app's exit code, its output (the tables), its --json
results, its --csv per-frame scores, what it saved in the saved scores and
its log (--log-file, app.log). `compare` asks for the same exit codes, the
same tables, the same CSV files character for character, the same JSON
results and saved scores: exactly, or with --digits N, numbers to N
significant digits (for results made on another PC or system), but for what
differs between any two runs (VOLATILE: timings, when, where the files
went, which build saved a score); and the same transport lines in the logs
(TRANSPORT_WORDS: how the pictures went from the decoders to the metrics,
which the scores do not show), counted, without their times, threads,
folders and numbers. A first run made before the cases kept their logs (no
app.log, no log_file in its results) gets a note there instead.

`parity` holds a run made on another OS or with another GPU maker's
decoder (B) to one made on Windows with NVIDIA's (A), where the scores may
differ by design: per case, video and metric, only the route (where the
metric was calculated, CPU or GPU; where each video was decoded for it;
its status) and the case's exit code. Each difference is a gap unless
parity_exceptions.json explains it for B's label ("macos apple", "windows
intel": --label, or the OS and maker of B's machine's only GPU): an entry
names the cases and subjects it covers (globs), where it holds (words of
the label) and its kind: hardware (the maker cannot), decided (a decision
not to) or todo (not built yet). Gaps not explained fail it; the todo ones
are listed, the others only counted; entries that explain nothing are
listed to be removed. Not told apart: a VVC video's decoding, which the
results record as the software decoder's whether VVdeC decodes it on the
CPU or vvdec-vulkan on the GPU.

The clips live outside the repository, in the folder VML_GOLDEN_CLIPS names,
or Documents/VideoMetricsLab-golden/clips. Most are cut from videos on the
maintainer's PC; the synthetic ones ("synthetic" in clips.json, the cases
marked "synthetic" in cases.json) are made from FFmpeg alone, so that anyone
can run them: a contributor, or a program checking a change. Run from the
repository's root, with Python 3.9 or newer (the Mac's .venv has 3.9) and
numpy:

    .venv\\Scripts\\python.exe cpp\\tests\\golden\\golden.py run --out run1 --app path\\to\\vml-cli.exe
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fnmatch
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[2]


def clips_folder() -> Path:
    """Where the clips are (or will be made)."""
    named = os.environ.get("VML_GOLDEN_CLIPS")
    return Path(named) if named else Path.home() / "Documents" / "VideoMetricsLab-golden" / "clips"


def load(name: str) -> dict:
    return json.loads((HERE / name).read_text(encoding="utf-8"))


# -------------------------------------------------------------------- clips

def make_clips() -> int:
    """Cuts each clip in clips.json from its source: the first `seconds`,
    video only, by stream copy, or encoded as the clip's "encode" says; or,
    for a clip "as_is", copies the whole source (already a short clip).
    Clips already made are kept."""
    spec = load("clips.json")
    folder = clips_folder()
    folder.mkdir(parents=True, exist_ok=True)
    for clip in spec["clips"]:
        target = folder / clip["name"]
        if target.exists():
            print(f"{target.name}: already made")
            continue
        if clip.get("as_is"):
            # Copied under another name first, so that a copy cut short is never taken for a clip.
            partial = target.with_name(target.name + ".part")
            try:
                shutil.copyfile(clip["source"], partial)
                partial.replace(target)
            except OSError as error:
                partial.unlink(missing_ok=True)
                print(f"{target.name}: FAILED\n{error}")
                return 1
            print(f"{target.name}: copied from {clip['source']}")
            continue
        command = ["ffmpeg", "-hide_banner", "-v", "error", "-y", *clip.get("input_options", []),
                   "-i", clip["source"], "-map", "0:v:0", "-t", str(spec["seconds"]),
                   *clip.get("encode", ["-c", "copy"]), str(target)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            target.unlink(missing_ok=True)  # not a clip: made again next time
            print(f"{target.name}: FAILED\n{result.stderr}")
            return 1
        print(f"{target.name}: made from {clip['source']}")
    return 0


def make_synthetic() -> int:
    """Makes each clip in clips.json's "synthetic" list, in its order: from a
    filter graph of FFmpeg's test sources ("lavfi", "seconds" long), or from
    a clip made before it ("from"): frames FIRST to LAST of it ("frames"),
    encoded as "encode" says, or it copied through a bitstream filter
    ("bsf"). Clips already made are kept."""
    spec = load("clips.json")
    folder = clips_folder()
    folder.mkdir(parents=True, exist_ok=True)
    for clip in spec["synthetic"]:
        target = folder / clip["name"]
        if target.exists():
            print(f"{target.name}: already made")
            continue
        # Made under another name first, so that a clip cut short is never taken for one.
        partial = target.with_name(target.stem + ".part" + target.suffix)
        if "lavfi" in clip:
            source = ["-f", "lavfi", "-i", clip["lavfi"], "-t", str(clip["seconds"])]
        else:
            source = ["-i", str(folder / clip["from"]), "-map", "0:v:0"]
        if "frames" in clip:
            first, last = clip["frames"]
            source += ["-vf", f"trim=start_frame={first}:end_frame={last + 1},setpts=PTS-STARTPTS"]
        encode = clip.get("encode", ["-c", "copy"])
        if "-vf" in encode and "frames" in clip:
            # One chain: the trim, then the clip's own filters.
            at = encode.index("-vf")
            source[-1] += "," + encode[at + 1]
            encode = encode[:at] + encode[at + 2:]
        if "bsf" in clip:
            encode = [*encode, "-bsf:v", clip["bsf"]]
        command = ["ffmpeg", "-hide_banner", "-v", "error", "-y", *source, *encode, str(partial)]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            partial.unlink(missing_ok=True)
            print(f"{target.name}: FAILED\n{result.stderr}")
            return 1
        partial.replace(target)
        print(f"{target.name}: made" + (f" from {clip['from']}" if "from" in clip else " from FFmpeg's test sources"))
    return 0


# ---------------------------------------------------------------------- run

def has_resources(program: Path) -> bool:
    """Whether `program` finds the app's own files as resource_folder()
    (model_select.cpp) looks for them: named, packaged, or the repository's."""
    folder = program.resolve().parent
    return bool(os.environ.get("VML_RESOURCES")) or any(
        (place / "models").is_dir() for place in (folder / "resources", folder.parent / "Resources/resources")) or any(
        (above / "cpp/CMakeLists.txt").is_file() and (above / "resources/models").is_dir() for above in folder.parents)


def run_cases(out: Path, app: Path, names: list[str], seed_app: Path | None = None, jobs: int = 1,
              synthetic: bool = False) -> int:
    """Runs the cases with `app`, a vml-cli, and keeps what each gives in
    out/<case>.

    A case with "seeds" has runs before its own, in the same profile, to
    save scores that its own run finds: each with a seed's "tests" and
    "args", the case's own where not given, and with `seed_app` (`app` if
    None), so that one version can be held to reading another's saved
    scores."""
    # Named cases, or the synthetic ones, or every one but those (whose clips are made apart).
    cases = [case for case in load("cases.json")["cases"]
             if (case["name"] in names if names else case.get("synthetic", False) == synthetic)]
    missing = set(names) - {case["name"] for case in cases}
    if missing:
        print(f"no case called {', '.join(sorted(missing))}")
        return 2
    seeder = str(seed_app or app)
    for program in (app, Path(seeder)):
        if not has_resources(program):
            print(f"{program} was copied out of its package or repository: name a resources folder in VML_RESOURCES")
            return 2
    # Whole: the app runs from the repository's root, and would write a relative folder's files there.
    out = out.resolve()
    clips = clips_folder()
    # A clip not made yet: without it a case exits 4 with either build, and two such runs compare the same.
    # (A case's other names, a pattern or a file meant to be missing, are not clips.)
    spec = load("clips.json")
    made_by = {clip["name"]: "clips --synthetic" if kind == "synthetic" else "clips"
               for kind in ("clips", "synthetic") for clip in spec[kind]}
    absent = sorted({name for case in cases
                     for name in (case["reference"], *case["tests"],
                                  *(test for seed in case.get("seeds", ()) for test in seed.get("tests", ())))
                     if name in made_by and not (clips / name).exists()})
    if absent:
        print(f"not in {clips}: {', '.join(absent)}\nmake them first: golden.py "
              + " and golden.py ".join(sorted({made_by[name] for name in absent})))
        return 2

    def run_case(case: dict) -> tuple[list[str], int]:
        """Runs one case: what to print, and how many of its seeds failed."""
        lines = []
        seeds_failed = 0
        folder = out / case["name"]
        folder.mkdir(parents=True, exist_ok=True)
        videos = [str(clips / case["reference"]), *(str(clips / name) for name in case["tests"])]
        log = folder / "app.log"
        log.unlink(missing_ok=True)  # --log-file adds to a log that is there already
        options = [*case["args"], "--json", str(folder / "results.json"), "--csv", str(folder / "csv"),
                   "--log-file", str(log), "-q"]
        command = [str(app), "compare", *videos, *options]
        with tempfile.TemporaryDirectory(prefix="vml-golden-profile-") as profile:
            # A fresh home: no saved scores, no black bars kept, and no
            # settings but the case's own, in the app's settings.json.
            if "settings" in case:
                data = Path(profile) / ".videometricslab"
                data.mkdir()
                (data / "settings.json").write_text(json.dumps(case["settings"]), encoding="utf-8")
            # (VML_HOME empty: a profile named there would take the place of the home's)
            environment = {**os.environ, "USERPROFILE": profile, "HOME": profile, "VML_HOME": "",
                           **case.get("environment", {})}
            for number, seed in enumerate(case.get("seeds", ()), 1):
                seed_videos = [str(clips / case["reference"]), *(str(clips / name)
                                                                 for name in seed.get("tests", case["tests"]))]
                seeded = subprocess.run([seeder, "compare", *seed_videos, *seed.get("args", case["args"]), "-q"],
                                        cwd=REPOSITORY, env=environment, capture_output=True,
                                        text=True, encoding="utf-8")
                (folder / f"seed{number}_stderr.txt").write_text(seeded.stderr, encoding="utf-8")
                if seeded.returncode != 0:
                    seeds_failed += 1
                    lines.append(f"{case['name']}: run {number} before it, which saves scores, exited with "
                                 f"{seeded.returncode}")
            started = time.perf_counter()
            result = subprocess.run(command, cwd=REPOSITORY, env=environment, capture_output=True,
                                    text=True, encoding="utf-8")
            seconds = time.perf_counter() - started
            (folder / "saved_scores.json").write_text(json.dumps(saved_scores(Path(profile)), indent=1),
                                                      encoding="utf-8")
        (folder / "stdout.txt").write_text(result.stdout, encoding="utf-8")
        (folder / "stderr.txt").write_text(result.stderr, encoding="utf-8")
        (folder / "exit_code.txt").write_text(f"{result.returncode}\n", encoding="utf-8")
        lines.append(f"{case['name']}: exit {result.returncode}, {seconds:.1f} s")
        return lines, seeds_failed

    # The cases are apart from each other (each its own profile and folder,
    # and scores that do not depend on time), so `jobs` of them run at once;
    # what they print comes in the cases' order.
    seeds_failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for lines, failed in pool.map(run_case, cases):
            for line in lines:
                print(line, flush=True)
            seeds_failed += failed
    # A case's own exit code may be meant to fail; a run before it never is.
    return 1 if seeds_failed else 0


def saved_scores(profile: Path) -> dict:
    """What the runs saved in the profile's saved scores: each file by its
    path in the folder, a JSON file as its data and an .npz file as its
    arrays (the metadata's JSON as its data), so that two runs' files
    compare whatever compressed them."""
    folder = profile / ".videometricslab" / "results_cache"
    found = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue
        name = path.relative_to(folder).as_posix()
        if path.suffix == ".npz":
            with np.load(path) as arrays:
                found[name] = {key: _array(arrays[key]) for key in arrays.files}
        elif path.suffix == ".json":
            found[name] = json.loads(path.read_text(encoding="utf-8"))
            if name == "black_bars.json":
                # In the order the detections finished, which runs at once
                # for the two videos.
                found[name]["boxes"].sort()
        else:
            found[name] = f"{path.stat().st_size} bytes"
    return found


def _array(array: np.ndarray):
    if array.dtype.kind == "U":
        return json.loads(str(array))
    return {"dtype": array.dtype.str, "shape": list(array.shape), "values": array.tolist()}


# ------------------------------------------------------------------ compare

def same_number(a: float, b: float, digits: int | None) -> bool:
    """Equal, NaN to NaN; with `digits`, equal to that many significant
    digits."""
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if a == b:
        return True
    if digits is None or math.isinf(a) or math.isinf(b):
        return False
    return abs(a - b) <= 10.0 ** -digits * max(abs(a), abs(b))


#: What differs between any two runs, whatever the app does: when and how
#: long each step took, where its files went (each run its own folder and
#: profile), which build ran or saved a score, and whether a video's black
#: bars were found before its run began (seen to change between two runs
#: of one case: it depends on timing). Passed over by `compare`, in the
#: results JSON and in the saved scores; everything else is held.
VOLATILE = re.compile(
    r"^/commit$"
    r"|^/run/(command_line|started_utc|finished_utc|wall_seconds)(\[|$)"
    r"|^/profile/(app_data_folder|saved_scores/folder|settings_file)$"
    # A video's own, and each of its extra CVVDP displays'
    r"|^/videos\[\d+\](/cvvdp_displays\[\d+\])?/csv$"
    r"|^/videos\[\d+\](/cvvdp_displays\[\d+\])?/timings/(started_utc|seconds|paused_seconds"
    r"|passes\[\d+\]/(seconds|paused_seconds|setup_seconds|fps))$"
    r"|/black_bars/(source|test)/(found_utc|detection_seconds|found_before_run)$"
    r"|^/black_bars\.json/boxes\[\d+\]\[\d+\]/(found_utc|seconds)$"
    r"|/(saved_by|made_by)$"
    r"|^/log_file$")


def json_differences(a, b, digits: int | None, where: str = "") -> list[str]:
    """Where two JSON values differ, as "path: a != b" lines, but for the
    VOLATILE ones."""
    if VOLATILE.search(where):
        return []
    if isinstance(a, dict) and isinstance(b, dict):
        def held(key: str) -> bool:
            # Not the apps' own versions, which differ, nor the volatile keys,
            # which one run may have and the other not (/log_file).
            return not ((where == "" and key == "version") or VOLATILE.search(f"{where}/{key}"))

        lines = []
        for key in filter(held, dict.fromkeys([*a, *b])):
            if key not in a or key not in b:
                lines.append(f"{where}/{key}: only in {'the second' if key not in a else 'the first'}")
            else:
                lines += json_differences(a[key], b[key], digits, f"{where}/{key}")
        if list(filter(held, a)) != list(filter(held, b)) and not lines:
            lines.append(f"{where}: the same keys in another order")
        return lines
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{where}: {len(a)} items != {len(b)}"]
        return [line for i, (x, y) in enumerate(zip(a, b))  # of one length, checked above
                for line in json_differences(x, y, digits, f"{where}[{i}]")]
    numbers = (int, float)
    if isinstance(a, numbers) and isinstance(b, numbers) and not isinstance(a, bool) and not isinstance(b, bool):
        if isinstance(a, int) and isinstance(b, int):
            return [] if a == b else [f"{where}: {a} != {b}"]
        return [] if same_number(float(a), float(b), digits) else [f"{where}: {a!r} != {b!r}"]
    return [] if a == b and type(a) is type(b) else [f"{where}: {a!r} != {b!r}"]


def text_differences(a: str, b: str, what: str) -> list[str]:
    """The first line where two texts differ."""
    if a == b:
        return []
    # Not strict: when one text is a beginning of the other, the loop ends
    # without a difference and the line after it says so.
    for number, (x, y) in enumerate(zip(a.splitlines(keepends=True), b.splitlines(keepends=True)), 1):
        if x != y:
            return [f"{what}, line {number}: {x!r} != {y!r}"]
    return [f"{what}: one ends sooner ({len(a)} != {len(b)} characters)"]


#: The words of the log's transport lines: how each pass's pictures went
#: from the decoders to the metrics (handed over or copied on the GPU, or
#: through system memory, and into what memory; converted where; the
#: metrics beside a pass read from its frames) and what decoded each video.
#: A slower route gives the same scores, so only these lines show it.
TRANSPORT_WORDS = ("VMAF with Vulkan:", "VMAF v1 with the GPU:", "Vship: the ", "decoded by", "page-locked",
                   "imported by vvdec-vulkan", "go through system memory", "copied", "converted on the GPU",
                   "from the same frames", "GPU decode:")

#: A log record's head, "2026-10-14 10:21:36.123 INFO    [Thread-3] ": its
#: level is kept, its time and its thread are not (threads are numbered in
#: the order they first log, which timing decides).
_RECORD_HEAD = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} (\S+) +\[[^\]]*\] ")
#: A path's folders, up to its file's name: each run has its own results
#: folder and profile, and two builds their own app folder. A folder's name
#: may hold spaces, never : * ? " < > |
_FOLDERS = re.compile(r'(?:[A-Za-z]:[\\/]|\\\\)(?:[^\\/:*?"<>|\r\n]*[\\/])*')
_NUMBER = re.compile(r"\d+")


def transport_lines(log: str) -> Counter[str]:
    """The transport lines of a log (--log-file's), each a whole record (its
    text may run over several lines) without what differs between two runs
    of one build: its time and thread, its paths' folders and its numbers
    (process ids, counts, sizes; the file names stay). Counted, in no order:
    the scoring process's lines reach the log between the app's own, as its
    pipe is read."""
    records = []
    for line in log.splitlines():
        head = _RECORD_HEAD.match(line)
        if head:
            records.append(f"{head[1]} {line[head.end():]}")
        elif records:  # the record's text goes on
            records[-1] += "\n" + line
    return Counter(_NUMBER.sub("#", _FOLDERS.sub("<folder>/", record)) for record in records
                   if any(word in record for word in TRANSPORT_WORDS))


def transport_differences(a: Path, b: Path) -> tuple[list[str], str | None]:
    """The transport lines one case's log (its folder's app.log) has more of
    than the other's; and a note where they are not compared because the
    first run was made before the cases kept their logs (no log, and no
    /log_file in its results). A log missing from a run that names one, or
    from the second run, is a difference."""
    first_log, second_log = a / "app.log", b / "app.log"
    if not (first_log.exists() or second_log.exists()):
        return [], None  # both runs made before the cases kept their logs
    if not first_log.exists() and "log_file" not in (_json(a / "results.json") or {}):
        return [], "the first run kept no log (made before the cases kept theirs): transport lines not compared"
    if not (first_log.exists() and second_log.exists()):
        return [f"log: only in {'the first' if first_log.exists() else 'the second'} run"], None
    first, second = (transport_lines(path.read_text(encoding="utf-8", errors="replace"))
                     for path in (first_log, second_log))
    return ([f"transport line only in the first (x{count}): {line!r}" for line, count in sorted((first - second).items())]
            + [f"transport line only in the second (x{count}): {line!r}"
               for line, count in sorted((second - first).items())]), None


def compare_runs(first: Path, second: Path, digits: int | None) -> int:
    """Holds each case's results in `second` to those in `first`."""
    cases = sorted({path.name for path in first.iterdir() if path.is_dir()}
                   | {path.name for path in second.iterdir() if path.is_dir()})
    failed = 0
    for case in cases:
        a, b = first / case, second / case
        if not (a.is_dir() and b.is_dir()):
            print(f"{case}: only in {'the first' if a.is_dir() else 'the second'} run")
            failed += 1
            continue
        lines = text_differences(_read(a / "exit_code.txt"), _read(b / "exit_code.txt"), "exit code")
        lines += text_differences(_read(a / "stdout.txt"), _read(b / "stdout.txt"), "tables")
        if (a / "results.json").exists() or (b / "results.json").exists():
            lines += json_differences(_app_relative(_json(a / "results.json")),
                                      _app_relative(_json(b / "results.json")), digits)
        lines += [f"saved scores: {line}"
                  for line in json_differences(_app_relative(_json(a / "saved_scores.json")),
                                               _app_relative(_json(b / "saved_scores.json")), digits)]
        csv_names = sorted({p.name for p in (a / "csv").glob("*.csv")} | {p.name for p in (b / "csv").glob("*.csv")})
        for name in csv_names:
            lines += text_differences(_read(a / "csv" / name), _read(b / "csv" / name), f"csv/{name}")
        transport, note = transport_differences(a, b)
        lines += transport
        if lines:
            failed += 1
            print(f"{case}: DIFFERENT")
            for line in lines[:12]:
                print(f"  {line}")
            if len(lines) > 12:
                print(f"  ... and {len(lines) - 12} more")
        else:
            print(f"{case}: same")
        if note:
            print(f"  note: {note}")
    print(f"{len(cases) - failed} of {len(cases)} cases the same"
          + ("" if digits is None else f" (numbers to {digits} significant digits)"))
    return 1 if failed else 0


#: A bundled model's path as a saved score and the results' settings
#: record it, "path=" and the path to the app's models folder
#: (resources/models): each copy of the app writes its own, and the two runs
#: compared here may be of copies in different folders (a package and a
#: build, or two worktrees).
_BUNDLED_MODEL = re.compile(r"path=.*?resources[\\/]models[\\/]")


def _app_relative(value):
    """`value` with each bundled model's path from the app's own folder on."""
    if isinstance(value, str):
        return _BUNDLED_MODEL.sub("path=<app>/models/", value)
    if isinstance(value, dict):
        return {key: _app_relative(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_app_relative(item) for item in value]
    return value


# ------------------------------------------------------------------- parity

def run_facts(run: Path, label: str | None) -> dict:
    """What `parity` holds of a run: per case its exit code and, per video
    and per metric, its route: where the pass that calculated it ran ("on":
    cpu or gpu), where each video was decoded for it (gpu: any decoder but
    the software one; none: nothing decoded) and its status. Routes, not
    passes: how metrics are grouped into passes is a matter of speed, and
    differs between makers. A metric answered by saved scores has a status
    only; a case that wrote no results, its exit code only. `label` says
    where the run was made ("macos apple"); without it, the OS and the maker
    of the machine's GPU, when it has only one."""
    cases, machine = {}, None
    for folder in sorted(path for path in run.iterdir() if path.is_dir()):
        results = _json(folder / "results.json") or {}
        machine = machine or results.get("machine")
        videos = {}
        for video in results.get("videos", []):
            routes = {key: {"status": value.get("status")}
                      for key, value in (video.get("metric_status") or {}).items()}
            plans = video.get("decode_plan") or []
            for number, done in enumerate((video.get("timings") or {}).get("passes", [])):
                decoders = (plans[number].get("decoders") if number < len(plans) else None) or {}
                route = {"on": done.get("on"),
                         **{f"{side} decoded on": _decoder_kind(decoders.get(side)) for side in ("source", "test")}}
                for metric in done.get("metrics", []):
                    routes.setdefault(metric, {}).update(route)
            videos[_video_key(video)] = routes
        cases[folder.name] = {"exit": _read(folder / "exit_code.txt").strip(), "videos": videos}
    if label is None:
        gpus = (machine or {}).get("gpus") or []
        if len(gpus) != 1:
            raise SystemExit(f"{run}: say with --label where the run was made, its OS and its GPU's maker "
                             f"(\"macos apple\", \"windows intel\"): its machine lists {len(gpus)} GPUs")
        label = f"{_os_family((machine or {}).get('os', ''))} {gpus[0].get('vendor', '').lower()}"
    return {"label": label, "cases": cases}


def _decoder_kind(name: str | None) -> str:
    # Any name but "software" is a GPU's, whichever maker's or route's (a
    # -hwaccel, or one of the app's own GPU decoders).
    return "none" if name is None else "cpu" if name == "software" else "gpu"


def _video_key(video: dict) -> str:
    """A video's name in a case: its file's, and the resolution test or the
    variant it is (one file may be scored more than once)."""
    key = Path(video["path"]).name
    if video.get("resolution_test"):
        key += f" at {video['resolution_test'].get('label')}"
    if video.get("variant_of") is not None:
        key += f" (variant of {video['variant_of']})"
    return key


def _os_family(system: str) -> str:
    lowered = system.lower()
    return next((family for family, words in (("windows", ("windows",)), ("macos", ("macos", "darwin")),
                                              ("linux", ("linux",)))
                 if any(word in lowered for word in words)), "unknown")


def facts_of(path: Path, label: str | None) -> dict:
    """A run folder's facts, or those `facts` wrote to a file (which carry
    their label)."""
    if path.is_dir():
        return run_facts(path, label)
    facts = json.loads(path.read_text(encoding="utf-8"))
    return {**facts, "label": label} if label else facts


def route_differences(a: dict, b: dict) -> tuple[list[tuple[str, str, str]], list[str]]:
    """(case, subject, "first vs second") for each route that differs in a
    case both runs have; and the cases only one has."""
    found = []
    for case in sorted(set(a["cases"]) & set(b["cases"])):
        x, y = a["cases"][case], b["cases"][case]
        if x["exit"] != y["exit"]:
            found.append((case, "exit code", f"{x['exit']} vs {y['exit']}"))
        for video in sorted(set(x["videos"]) | set(y["videos"])):
            p, q = x["videos"].get(video), y["videos"].get(video)
            if p is None or q is None:
                found.append((case, f"video {video}", "only in the first" if q is None else "only in the second"))
                continue
            for metric in sorted(set(p) | set(q)):
                one, two = p.get(metric, {}), q.get(metric, {})
                for fact in sorted(set(one) | set(two)):
                    if one.get(fact) != two.get(fact):
                        found.append((case, f"{video}: {metric} {fact}", f"{one.get(fact)} vs {two.get(fact)}"))
    return found, sorted(set(a["cases"]) ^ set(b["cases"]))


def where_matches(where: str, label: str) -> bool:
    """Whether an exception's "where" ("intel", "macos apple") names a run
    of this label: each of its words is one of the label's."""
    return set(where.split()) <= set(label.split())


def compare_parity(first: Path, second: Path, first_label: str | None, label: str | None,
                   exceptions_file: Path) -> int:
    """Holds the second run's routes to the first's: each difference is a
    gap unless the exceptions file explains it for the second run's label."""
    # The first run's label only names it in what is printed.
    a = facts_of(first, first_label or ("the first run" if first.is_dir() else None))
    b = facts_of(second, label)
    exceptions = [entry for entry in json.loads(exceptions_file.read_text(encoding="utf-8"))["exceptions"]
                  if where_matches(entry["where"], b["label"])]
    used = [False] * len(exceptions)
    unexplained, todo, known = [], [], 0
    differences, alone = route_differences(a, b)
    for case, subject, values in differences:
        match = next((number for number, entry in enumerate(exceptions)
                      if fnmatch.fnmatchcase(case, entry["case"]) and fnmatch.fnmatchcase(subject, entry["subject"])),
                     None)
        if match is None:
            unexplained.append(f"  {case}: {subject}: {values}")
            continue
        used[match] = True
        if exceptions[match]["kind"] == "todo":
            todo.append(f"  {case}: {subject}: {exceptions[match]['why']}")
        else:
            known += 1  # a hardware limit or a decision: never listed
    print(f"{b['label']} against {a['label']}: {len(differences)} routes differ in "
          f"{len(set(a['cases']) & set(b['cases']))} cases")
    if alone:
        print(f"not compared, in one run only: {', '.join(alone)}")
    if unexplained:
        print(f"{len(unexplained)} not explained (a gap, or an exception to add to {exceptions_file.name}):")
        print("\n".join(unexplained))
    if todo:
        print(f"{len(todo)} still to build:")
        print("\n".join(todo))
    if known:
        print(f"{known} by a hardware limit or a decision")
    stale = [f"  {entry['case']}: {entry['subject']}" for entry, hit in zip(exceptions, used) if not hit]
    if stale:
        print(f"{len(stale)} exceptions for {b['label']} explain nothing now (remove them):")
        print("\n".join(stale))
    return 1 if unexplained else 0


def _read(path: Path) -> str:
    # newline="": CR LF stays CR LF, so line endings are compared too (open's,
    # as Path.read_text takes newline= only from Python 3.13).
    if not path.exists():
        return ""
    with open(path, encoding="utf-8", newline="") as file:
        return file.read()


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    clips = commands.add_parser("clips", help="make the clips")
    clips.add_argument("--synthetic", action="store_true",
                       help="make the clips made from FFmpeg's test sources, which need no video")
    run = commands.add_parser("run", help="run the cases")
    run.add_argument("--out", type=Path, required=True, help="the folder for the results")
    run.add_argument("--app", type=Path, required=True, help="the app's vml-cli")
    run.add_argument("--seed-app", type=Path, help="the vml-cli that saves scores first, in the cases that need "
                                                   "saved scores (default: --app)")
    run.add_argument("--case", action="append", default=[], help="run only this case (repeatable)")
    run.add_argument("--synthetic", action="store_true", help="run the cases of the synthetic clips")
    run.add_argument("--jobs", type=int, default=4, help="cases run at once (default: 4)")
    compare = commands.add_parser("compare", help="hold two runs to each other")
    compare.add_argument("first", type=Path)
    compare.add_argument("second", type=Path)
    compare.add_argument("--digits", type=int, help="numbers need only agree to this many significant digits")
    label_help = "where the run was made, its OS and its GPU's maker (\"macos apple\", \"windows intel\")"
    facts = commands.add_parser("facts", help="write a run's routes to a file, for parity on another machine")
    facts.add_argument("run", type=Path)
    facts.add_argument("--out", type=Path, required=True, help="the file to write")
    facts.add_argument("--label", help=label_help)
    parity = commands.add_parser("parity", help="hold run B's routes to run A's")
    parity.add_argument("first", type=Path, help="A: a run's folder or facts file (Windows, NVIDIA)")
    parity.add_argument("second", type=Path, help="B: a run's folder or facts file")
    parity.add_argument("--label", help=f"B's label: {label_help} (a facts file carries its own)")
    parity.add_argument("--first-label", help="A's name in what is printed")
    parity.add_argument("--exceptions", type=Path, default=HERE / "parity_exceptions.json",
                        help="the differences explained (default: parity_exceptions.json beside this script)")
    args = parser.parse_args()
    if args.command == "clips":
        return make_synthetic() if args.synthetic else make_clips()
    if args.command == "run":
        return run_cases(args.out, args.app, args.case, args.seed_app, args.jobs, args.synthetic)
    if args.command == "facts":
        args.out.write_text(json.dumps(run_facts(args.run, args.label), separators=(",", ":")), encoding="utf-8")
        return 0
    if args.command == "parity":
        return compare_parity(args.first, args.second, args.first_label, args.label, args.exceptions)
    return compare_runs(args.first, args.second, args.digits)


if __name__ == "__main__":
    sys.exit(main())

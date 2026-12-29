"""Holds the app's command line to an earlier run of it, on real videos.

Six commands:

    golden.py structural --app EXE --out DIR --maker MAKER [--speed-clips DIR]
                                       checks native CPU and GPU structural inputs

    golden.py clips [--synthetic]      makes the short clips cases.json uses
                                       (--synthetic: those made from FFmpeg's
                                       own test sources, which need no video)
    golden.py run --out DIR --app EXE [--case NAME ...] [--synthetic]
                  [--without METRIC ...] [--seed-app EXE] [--jobs N]
                                       runs every case (or those named, or
                                       the synthetic ones) with an app's
                                       vml-cli (--seed-app: the one that saves
                                       scores first, in the cases that need
                                       saved scores; --without: every case
                                       without this metric)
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
the case's own "settings"; a case with "seeds" has scores saved in it first)
and keeps the app's exit code, its output (the tables), its --json results,
its --csv per-frame scores, what it saved in the saved scores and its log
(--log-file, app.log). A rerun replaces only the selected cases. golden-run.json
records that selection so old folders are ignored and interrupted runs are
rejected. Older runs without this file still use all case folders.
The GPU checks, seconds at each start of the app, run
once for all cases, and each profile starts with their answers; but for the
cases marked "cold", which check the GPU themselves, as do those whose
environment steers the GPUs. `compare` asks for the same exit codes, the
same tables, the same CSV files character for character, the same JSON
results and saved scores: exactly, or with --digits N, numbers to N
significant digits (for results made on another PC or system), but for what
differs between any two runs (VOLATILE: timings, when, where the files went,
which build saved a score); and the same transport lines in the logs
(TRANSPORT_WORDS: how the pictures went from the decoders to the metrics,
which the scores do not show), counted, without their times, threads,
folders and numbers. For a case that differs it names each metric with the
frames that do and the largest difference, every transport line and every
saved file. Scores, devices and metadata have separate sections and case
counts. A case can appear in more than one count. A first run made before
the cases kept their logs (no app.log, no log_file in its results) gets a
note there instead.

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
maintainer's PC; the synthetic ones ("synthetic" in clips.json) are made
from FFmpeg alone, so that anyone can run the cases that use no others: a
contributor, or a program checking a change. Run from the repository's root,
with Python 3.9 or newer (the Mac's .venv has 3.9) and numpy:

    .venv\\Scripts\\python.exe cpp\\tests\\golden\\golden.py run --out run1 --app path\\to\\vml-cli.exe
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import fnmatch
import io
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
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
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

#: mkvmerge where MKVToolNix's installer puts it on Windows, which leaves it off the PATH.
MKVMERGE_ON_WINDOWS = Path("C:/Program Files/MKVToolNix/mkvmerge.exe")


def make_clip(target: Path, command: list[str], made_from: str) -> bool:
    """Makes a clip with `command`, which ends with the option or the place
    its output's name goes in, unless it is made already. It is written
    under another name and renamed once whole, so that a clip cut short (a
    failure, Ctrl+C) is never taken for one."""
    if target.exists():
        print(f"{target.name}: already made")
        return True
    # The suffix stays last: FFmpeg takes the container from it.
    partial = target.with_name(target.stem + ".part" + target.suffix)
    try:
        result = subprocess.run([*command, str(partial)], capture_output=True, text=True, encoding="utf-8",
                                errors="replace")
        if result.returncode != 0:
            print(f"{target.name}: FAILED\n{result.stderr or result.stdout}")
            return False
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    print(f"{target.name}: made from {made_from}")
    return True


def cut_command(clip: dict) -> list[str]:
    """mkvmerge's command that copies the part "cut" (from, to) names of the
    source's video, from keyframe to keyframe."""
    mkvmerge = shutil.which("mkvmerge") or str(MKVMERGE_ON_WINDOWS)
    return [mkvmerge, "-q", "--no-audio", "--no-subtitles", "--no-chapters", "--no-attachments", "--no-global-tags",
            "--no-track-tags", "--split", "parts:" + "-".join(clip["cut"]), clip["source"], "-o"]


def real_clip_command(clip: dict, seconds: float) -> list[str]:
    """FFmpeg's command that makes a clip from the first `seconds` of its
    source, video only: copied, or encoded as "encode" says; or mkvmerge's,
    for a clip with a "cut"."""
    if "cut" in clip:
        return cut_command(clip)
    return ["ffmpeg", "-hide_banner", "-v", "error", "-y", *clip.get("input_options", []), "-i", clip["source"],
            "-map", "0:v:0", "-t", str(seconds), *clip.get("encode", ["-c", "copy"])]


def synthetic_clip_command(clip: dict, folder: Path) -> list[str]:
    """FFmpeg's command that makes a synthetic clip: from a filter graph of
    its test sources ("lavfi", "seconds" long), or from a clip made before it
    ("from"): frames FIRST to LAST of it ("frames"), encoded as "encode"
    says, or it copied through a bitstream filter ("bsf")."""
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
    return ["ffmpeg", "-hide_banner", "-v", "error", "-y", *source, *encode]


def make_clips(synthetic: bool) -> int:
    """Makes the clips of clips.json's "clips" or "synthetic" list, in its
    order. Clips already made are kept."""
    spec = load("clips.json")
    folder = clips_folder()
    folder.mkdir(parents=True, exist_ok=True)
    for clip in spec["synthetic" if synthetic else "clips"]:
        command = synthetic_clip_command(clip, folder) if synthetic else real_clip_command(clip, spec["seconds"])
        made_from = clip.get("source") or clip.get("from") or "FFmpeg's test sources"
        if not make_clip(folder / clip["name"], command, made_from):
            return 1
    return 0


# ------------------------------------------------------------------- cases

def load_cases() -> list[dict]:
    """cases.json's cases, each with its "reference" and "tests": its own,
    or those of the pair of videos it names ("videos")."""
    spec = load("cases.json")
    cases = []
    for case in spec["cases"]:
        if "videos" in case:
            pair = spec["pairs"].get(case["videos"])
            if pair is None:
                raise SystemExit(f"{case['name']}: no pair of videos called {case['videos']}")
            case = {**case, "reference": pair["reference"], "tests": pair["tests"]}
        cases.append(case)
    return cases


def videos_of(case: dict) -> set[str]:
    """Every video a case names, its seeds' too."""
    return {case["reference"], *case["tests"], *(test for seed in case.get("seeds", ()) for test in seed.get("tests", ()))}


#: The options that only concern a metric, and how many values each takes: they go with it (without_metrics).
METRIC_OPTIONS = {"cvvdp": {"--cvvdp-display": 1, "--cvvdp-fill": 0}}


def without_metrics(args: list[str], dropped: set[str]) -> list[str] | None:
    """A run's arguments without the `dropped` metrics and the options that
    only concern them; None where no metric is left."""
    at = args.index("-m") + 1
    left = [metric for metric in args[at].split(",") if metric not in dropped]
    if not left:
        return None
    options = {name: values for metric in dropped for name, values in METRIC_OPTIONS.get(metric, {}).items()}
    kept, skip = [], 0
    for place, arg in enumerate(args):
        if skip:
            skip -= 1
        elif arg in options:
            skip = options[arg]
        else:
            kept.append(",".join(left) if place == at else arg)
    return kept


def case_without_metrics(case: dict, dropped: set[str]) -> dict | None:
    """A case without the `dropped` metrics, in its own run and in those
    before it; a run left without a metric goes, and None stands for a case
    whose own run does."""
    args = without_metrics(case["args"], dropped)
    if args is None:
        return None
    seeds = [{**seed, "args": seed_args} for seed in case.get("seeds", ())
             if (seed_args := without_metrics(seed.get("args", case["args"]), dropped)) is not None]
    return {**case, "args": args, **({"seeds": seeds} if "seeds" in case else {})}


# ---------------------------------------------------------------------- run

class CaseRun(NamedTuple):
    """One case's run: what to print, its seconds (those of the runs before
    it, which save scores, too), how many of those failed, and whether the
    app split its passes because memory was short."""
    lines: list[str]
    seconds: float
    seeds_failed: int
    memory_short: bool
    failed: bool


#: What the log says when the app scores a pass's metrics in two passes, for lack of memory: what else ran on the PC
#: decided the route, so the case says nothing about the app.
MEMORY_SHORT = "Not enough memory for all the metrics at once"


def profile_environment(profile: str) -> dict[str, str]:
    """This environment with `profile` as the home. (VML_HOME empty: a
    profile named there would take the place of the home's.)"""
    return {**os.environ, "USERPROFILE": profile, "HOME": profile, "VML_HOME": ""}


def gpu_checks_of(apps: list[str]) -> str:
    """The text of a gpu_checks.json with the answers of the GPU checks, made
    by each app's `devices` command in a profile of its own. An answer holds
    for the app that gave it, so two apps' stand side by side."""
    answers = []
    for app in dict.fromkeys(apps):
        with tempfile.TemporaryDirectory(prefix="vml-golden-checks-") as profile:
            subprocess.run([app, "devices"], cwd=REPOSITORY, env=profile_environment(profile), capture_output=True)
            answers += (_json(Path(profile) / ".videometricslab" / "gpu_checks.json") or {}).get("answers", [])
    return json.dumps({"answers": answers})


def run_case(case: dict, out: Path, app: str, seeder: str, gpu_checks: str) -> CaseRun:
    """Runs one case in a fresh profile, which holds nothing but the case's
    "settings" and, unless it is "cold", the GPU checks' answers: no saved
    scores and no black bars found before."""
    lines = []
    seeds_failed = 0
    clips = clips_folder()
    folder = out / case["name"]
    # Nothing of a run before this one: the app would add to its log, and write its CSV files under other names.
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    reference = str(clips / case["reference"])
    log = folder / "app.log"
    command = [app, "compare", reference, *(str(clips / name) for name in case["tests"]), *case["args"],
               "--json", str(folder / "results.json"), "--csv", str(folder / "csv"), "--log-file", str(log), "-q"]
    with tempfile.TemporaryDirectory(prefix="vml-golden-profile-") as profile:
        data = Path(profile) / ".videometricslab"
        data.mkdir()
        if "settings" in case:
            (data / "settings.json").write_text(json.dumps(case["settings"]), encoding="utf-8")
        if not case.get("cold"):
            (data / "gpu_checks.json").write_text(gpu_checks, encoding="utf-8")
        environment = {**profile_environment(profile), **case.get("environment", {})}
        started = time.perf_counter()
        for number, seed in enumerate(case.get("seeds", ()), 1):
            tests = [str(clips / name) for name in seed.get("tests", case["tests"])]
            seeded = subprocess.run([seeder, "compare", reference, *tests, *seed.get("args", case["args"]), "-q"],
                                    cwd=REPOSITORY, env=environment, capture_output=True, text=True, encoding="utf-8")
            (folder / f"seed{number}_stderr.txt").write_text(seeded.stderr, encoding="utf-8")
            if seeded.returncode != 0:
                seeds_failed += 1
                lines.append(f"{case['name']}: run {number} before it, which saves scores, exited with "
                             f"{seeded.returncode}")
        own_start = time.perf_counter()
        result = subprocess.run(command, cwd=REPOSITORY, env=environment, capture_output=True, text=True,
                                encoding="utf-8")
        ended = time.perf_counter()
        (folder / "saved_scores.json").write_text(json.dumps(saved_scores(Path(profile)), indent=1), encoding="utf-8")
    (folder / "stdout.txt").write_text(result.stdout, encoding="utf-8")
    (folder / "stderr.txt").write_text(result.stderr, encoding="utf-8")
    (folder / "exit_code.txt").write_text(f"{result.returncode}\n", encoding="utf-8")
    before = f" + {own_start - started:.1f} s of runs before it" if case.get("seeds") else ""
    lines.append(f"{case['name']}: exit {result.returncode}, {ended - own_start:.1f} s{before}")
    memory_short = log.exists() and MEMORY_SHORT in log.read_text(encoding="utf-8", errors="replace")
    _, problem = case_output(folder, _read(folder / "results.json"))
    if problem:
        lines.append(f"{case['name']}: {problem}")
    return CaseRun(lines, ended - started, seeds_failed, memory_short, bool(problem))


def has_resources(program: Path) -> bool:
    """Whether `program` finds the app's own files as resource_folder()
    (model_select.cpp) looks for them: named, packaged, or the repository's."""
    folder = program.resolve().parent
    return bool(os.environ.get("VML_RESOURCES")) or any(
        (place / "models").is_dir() for place in (folder / "resources", folder.parent / "Resources/resources")) or any(
        (above / "cpp/CMakeLists.txt").is_file() and (above / "resources/models").is_dir() for above in folder.parents)


RUN_FILE = "golden-run.json"


def run_names(root: Path) -> set[str]:
    """Only this invocation counts, including when reusing a previous output directory."""
    path = root / RUN_FILE
    if not path.exists():
        return {folder.name for folder in root.iterdir() if folder.is_dir()}
    record = _json(path)
    if not isinstance(record, dict) or record.get("complete") is not True or not record.get("cases"):
        raise ValueError(f"{root}: incomplete golden run")
    cases = record["cases"]
    if not isinstance(cases, list) or not all(isinstance(name, str) and name.strip() for name in cases):
        raise ValueError(f"{root}: invalid case names")
    names = set(cases)
    if len(names) != len(cases):
        raise ValueError(f"{root}: duplicate case names")
    for name in names:
        if not (root / name).is_dir():
            raise ValueError(f"{root}: missing case {name}")
    return names


def run_cases(out: Path, app: Path, names: list[str], seed_app: Path | None = None, jobs: int = 1,
              synthetic: bool = False, without: list[str] | None = None) -> int:
    """Runs every case, those named, or the synthetic ones (whose videos are
    all synthetic clips), with `app`, a vml-cli, and keeps what each gives in
    out/<case>; without the metrics `without` names.

    A case with "seeds" has runs before its own, in the same profile, to
    save scores that its own run finds: each with a seed's "tests" and
    "args", the case's own where not given, and with `seed_app` (`app` if
    None), so that one version can be held to reading another's saved
    scores."""
    spec = load("clips.json")
    made_by = {clip["name"]: kind for kind in ("clips", "synthetic") for clip in spec[kind]}
    cases = load_cases()
    missing = set(names) - {case["name"] for case in cases}
    if missing:
        print(f"no case called {', '.join(sorted(missing))}")
        return 2
    if names:
        cases = [case for case in cases if case["name"] in names]
    if synthetic:
        cases = [case for case in cases if all(made_by.get(name) == "synthetic" for name in videos_of(case))]
    if without:
        whole, cases = cases, []
        for case in whole:
            left = case_without_metrics(case, set(without))
            if left is None:
                print(f"{case['name']}: left out, no metric without {', '.join(without)}")
            else:
                cases.append(left)
    if not cases:
        print("No cases selected")
        return 2
    # A clip not made yet: without it a case exits 4 with either build, and two such runs compare the same.
    # (A pattern stands for the clips it finds; a file meant to be missing is none.)
    clips = clips_folder()
    named = set().union(*map(videos_of, cases))
    absent = sorted(clip for clip in made_by if not (clips / clip).exists()
                    and any(fnmatch.fnmatchcase(clip, name) for name in named))
    if absent:
        commands = {"golden.py clips" + (" --synthetic" if made_by[name] == "synthetic" else "") for name in absent}
        print(f"not in {clips}: {', '.join(absent)}\nmake them first: {' and '.join(sorted(commands))}")
        return 2

    # Whole: the app runs from the repository's root, and would write a relative folder's files there.
    out = out.resolve()
    seeder = str(seed_app or app)
    for program in (app, Path(seeder)):
        if not has_resources(program):
            print(f"{program} was copied out of its package or repository: name a resources folder in VML_RESOURCES")
            return 2
    # A previous result may still exist for every pending case when interrupted.
    out.mkdir(parents=True, exist_ok=True)
    record = {"cases": [case["name"] for case in cases], "complete": False}
    manifest = out / RUN_FILE
    manifest.write_text(json.dumps(record), encoding="utf-8")
    started = time.perf_counter()
    gpu_checks = gpu_checks_of([str(app), seeder]) if not all(case.get("cold") for case in cases) else ""
    total = time.perf_counter() - started
    print(f"the GPU checks, once for every case that is not cold: {total:.1f} s", flush=True)
    failures = 0

    def report(done: CaseRun) -> None:
        nonlocal total, failures
        print("\n".join(done.lines), flush=True)
        total += done.seconds
        failures += done.seeds_failed + done.failed + done.memory_short

    # The cases are apart from each other (each its own profile and folder,
    # and scores that do not depend on time), so `jobs` of them run at once;
    # what they print comes in the cases' order.
    short = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        for case, done in zip(cases, pool.map(lambda case: run_case(case, out, str(app), seeder, gpu_checks), cases)):
            if done.memory_short:
                short.append(case)
                print(f"{case['name']}: the PC ran short of memory, which changes the route: run again alone below",
                      flush=True)
            else:
                report(done)
    for case in short:
        done = run_case(case, out, str(app), seeder, gpu_checks)
        report(done)
        if done.memory_short:
            print(f"{case['name']}: short of memory alone too: its result says nothing, run it on a PC with more free")
    # (Without the runs thrown away for lack of memory: they say how full the PC was.)
    print(f"{len(cases)} cases: {total / 60:.1f} min in all, {(time.perf_counter() - started) / 60:.1f} min by the clock")
    if failures:
        return 1
    record["complete"] = True
    manifest.write_text(json.dumps(record), encoding="utf-8")
    return 0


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
            import numpy as np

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


#: The metric libraries the app bundles, with their version: with every score, saved score and some log lines. Another
#: one is said once for the two runs (compare_runs), as a release mostly brings a new one, and its scores are held.
_LIBRARY = re.compile(r"(libvmaf-fast|Vship-fast) v?[0-9][0-9.]*(?:-[0-9]+-g[0-9a-f]+)?(?:-dirty)?")


#: The words of the log's transport lines: how each pass's pictures went
#: from the decoders to the metrics (handed over or copied on the GPU, or
#: through system memory, and into what memory; converted where; the
#: metrics beside a pass read from its frames) and what decoded each video.
#: A slower route gives the same scores, so only these lines show it.
TRANSPORT_WORDS = ("VMAF with Vulkan:", "VMAF v1 with the GPU:", "Vship: the ", "decoded by", "page-locked",
                   "imported by vvdec-vulkan", "go through system memory", "copied", "converted on the GPU",
                   "from the same frames", "GPU decode:")

#: From here on, a record quotes what FFmpeg wrote before it ended: its own text (memory addresses, times, its
#: version's wording), no route of the app's.
_QUOTED_OUTPUT = " Last output:"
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
    records = [record.partition(_QUOTED_OUTPUT)[0] for record in records]
    return Counter(_NUMBER.sub("#", _FOLDERS.sub("<folder>/", _LIBRARY.sub(r"\1", record))) for record in records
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


def csv_differences(a: str, b: str, name: str) -> list[str]:
    """A line per metric whose scores differ between two per-frame CSV files,
    with how many frames do, the first, and the largest difference; or where
    the files differ otherwise."""
    if a == b:
        return []
    first, second = (list(csv.DictReader(io.StringIO(text))) for text in (a, b))
    lines = [] if len(first) == len(second) else [f"{name}: {len(first)} rows != {len(second)}"]
    for column in dict.fromkeys([*(first[0] if first else ()), *(second[0] if second else ())]):
        pairs = [(x.get("frame"), x.get(column), y.get(column)) for x, y in zip(first, second)
                 if x.get(column) != y.get(column)]
        if not pairs:
            continue
        sizes = [abs(float(x) - float(y)) for _, x, y in pairs if x and y]
        largest = f", largest difference {max(sizes):.6g}" if sizes else ""
        frame, x, y = pairs[0]
        lines.append(f"{name}: {column}: {len(pairs)} of {min(len(first), len(second))} rows differ{largest}, "
                     f"the first at frame {frame}: {x} != {y}")
    return lines or text_differences(a, b, name)


#: The place of one of a metric's values in a results JSON.
_METRIC_VALUE = re.compile(r"^(/videos\[\d+\](?:/cvvdp_displays\[\d+\])?)/metrics/([^/:]+)")
#: A file of the saved scores, which names its metric: "/v2/<the videos>/ssimulacra2_<its options>.npz".
_SAVED_FILE = re.compile(r"^/(.*?\.(?:npz|json))")


def grouped(lines: list[str], place: re.Pattern) -> tuple[list[str], list[str]]:
    """json_differences' lines: those that begin with `place` as one line for
    each such place, its first difference with how many more there are; and
    the others."""
    found: dict[str, list[str]] = {}
    others = []
    for line in lines:
        begins = place.match(line)
        if begins:
            found.setdefault(" ".join(begins.groups()), []).append(line[begins.end():].lstrip("/: "))
        else:
            others.append(line)
    return [f"{name}: {first}" + (f" (and {len(more)} more values)" if more else "")
            for name, (first, *more) in found.items()], others


#: The lines `compare` prints of a case's results beyond those of its metrics.
SHOWN_LINES = 12


def shortened(lines: list[str]) -> list[str]:
    return lines[:SHOWN_LINES] + ([f"... and {len(lines) - SHOWN_LINES} more"] if len(lines) > SHOWN_LINES else [])


_DEVICE_FIELD = re.compile(
    r"^/machine/(?:cpu|gpus|vship_gpu)(?:/|\[|$)"
    r"|/(?:computed_on|compute_backend|calculated_on|decoding|decode_plan|adapter|device)(?:/|\[|$)"
    r"|/timings/passes\[\d+\]/on$")
_SAVED_VALUES = re.compile(r"\.npz/(?:score|values|frame|time)(?:/values(?:\[|$)|$)")


def difference_kind(line: str) -> str:
    """Classify JSON paths before grouping, so provenance cannot hide a changed score."""
    path = line.partition(": ")[0]
    if _DEVICE_FIELD.search(path):
        return "devices"
    if _METRIC_VALUE.match(path) and not path.endswith(("/implementation", "/version")):
        return "scores"
    if _SAVED_VALUES.search(path):
        return "scores"
    return "metadata"


def case_differences(a: Path, b: Path, first: dict, second: dict, digits: int | None) -> tuple[dict[str, list[str]], str | None]:
    """Keep each metric, transport line and saved file visible within its own category."""
    transport, note = transport_differences(a, b)
    groups = {"scores": [], "devices": transport, "metadata": []}
    for name in sorted({path.name for folder in (a, b) for path in (folder / "csv").glob("*.csv")}):
        groups["scores"] += csv_differences(_read(a / "csv" / name), _read(b / "csv" / name), f"csv/{name}")
    groups["metadata"] += text_differences(_read(a / "exit_code.txt"), _read(b / "exit_code.txt"), "exit code")
    groups["metadata"] += text_differences(_read(a / "stdout.txt"), _read(b / "stdout.txt"), "tables")

    def add_json(left, right, pattern: re.Pattern, prefix: str = "") -> None:
        by_kind = {kind: [] for kind in groups}
        for line in json_differences(_app_relative(left), _app_relative(right), digits):
            by_kind[difference_kind(line)].append(line)
        for kind, lines in by_kind.items():
            named, others = grouped(lines, pattern)
            groups[kind].extend(prefix + line for line in named + shortened(others))

    add_json(first, second, _METRIC_VALUE)
    add_json(_json(a / "saved_scores.json"), _json(b / "saved_scores.json"), _SAVED_FILE, "saved scores: ")
    return {kind: lines for kind, lines in groups.items() if lines}, note


def csv_has_score(path: Path) -> bool:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if not (row.get("frame") or "").isdigit():
                return False
            for key, value in row.items():
                if key not in ("frame", "time_s") and value and (value == "inf" or math.isfinite(float(value))):
                    return True
    return False


def score_evidence(folder: Path, video: dict) -> str | None:
    """Each calculated or restored metric must have its own score, even in matching runs."""
    if folder.name == "cpu-vmaf-options-and-an-unreadable-video" and _video_key(video) == "missing.mkv":
        return None  # incomplete_case has verified the intended error.
    metrics = video.get("metrics") or {}
    if not metrics:
        return "no scores"
    expected = {key for key, item in (video.get("metric_status") or {}).items()
                if item.get("status") in ("calculated", "saved")}
    for key in sorted(expected.union(metrics)):
        score = (metrics.get(key) or {}).get("score")
        if score != "inf" and not (type(score) in (int, float) and math.isfinite(score)):
            return f"missing or invalid score for {key}"
    # The first display shares the main export. Additional displays run separately.
    current = (folder.parent / RUN_FILE).exists()
    displays = video.get("cvvdp_displays") or []
    for entry in (video, *displays[1:]):
        if entry is not video and entry.get("error"):
            continue
        path = entry.get("csv")
        if not path:
            if current:
                return "missing CSV path"
            continue
        # A run may have moved between operating systems since the CLI wrote the absolute path.
        export = folder / "csv" / Path(path.replace("\\", "/")).name
        if not export.is_file() or not csv_has_score(export):
            return f"missing CSV or no scores in {export.name}"
    return None


def case_output(folder: Path, raw: str) -> tuple[dict, str | None]:
    """Use the same verdict while collecting the run and comparing it later."""
    try:
        results = json.loads(raw) if raw else {}
        problem = incomplete_case(folder.name, case_facts(folder, results))
        if not problem:
            for video in results["videos"]:
                if reason := score_evidence(folder, video):
                    return results, f"{_video_key(video)}: {reason}"
        return results, problem
    except (KeyError, TypeError, ValueError, AttributeError, OSError, csv.Error) as error:
        return {}, f"invalid result ({error})"


def compare_runs(first: Path, second: Path, digits: int | None) -> int:
    """Compare complete runs. Matching failures or missing artifacts are not evidence of parity."""
    libraries = (set(), set())
    invalid = False
    try:
        left_cases, right_cases = run_names(first), run_names(second)
    except (OSError, ValueError) as error:
        print(error)
        return 2
    if left_cases != right_cases:
        print("Cases in only one run: " + ", ".join(sorted(left_cases ^ right_cases)))
        return 2
    cases = sorted(left_cases)
    failed = 0
    changed = {"scores": [], "devices": [], "metadata": []}
    for case in cases:
        outputs = []
        for root, versions in zip((first, second), libraries):
            folder = root / case
            raw = _read(folder / "results.json")
            versions.update(found[0] for found in _LIBRARY.finditer(raw))
            results, reason = case_output(folder, raw)
            if reason:
                print(f"{folder}: {reason}")
                invalid = True
            else:
                outputs.append(results)
        if len(outputs) != 2:
            failed += 1
            continue
        groups, note = case_differences(first / case, second / case, *outputs, digits)
        failed += bool(groups)
        print(f"{case}: {'DIFFERENT' if groups else 'same'}")
        for kind, lines in groups.items():
            changed[kind].append(case)
            print(f"  {kind}:")
            for line in lines:
                print(f"    {line}")
        if note:
            print(f"  note: {note}")
    if not cases:
        print("No cases to compare")
        return 2
    if libraries[0] != libraries[1]:
        left, right = (", ".join(sorted(items)) or "none" for items in libraries)
        print(f"note: the first run has {left}; the second {right}")
    print("Cases with differences: " + ", ".join(f"{kind} {len(names)}" for kind, names in changed.items()))
    if changed["scores"]:
        print("Changed scores: " + ", ".join(changed["scores"]))
    print(f"{len(cases) - failed} of {len(cases)} cases the same"
          + ("" if digits is None else f" (numbers to {digits} significant digits)"))
    return 2 if invalid else int(bool(failed))


#: A bundled model's path as a saved score and the results' settings
#: record it, "path=" and the path to the app's models folder
#: (resources/models): each copy of the app writes its own, and the two runs
#: compared here may be of copies in different folders (a package and a
#: build, or two worktrees).
_BUNDLED_MODEL = re.compile(r"path=.*?resources[\\/]models[\\/]")


def _app_relative(value):
    """`value` with each bundled model's path from the app's own folder on, and no bundled library's version
    (compare_runs says those)."""
    if isinstance(value, str):
        return _LIBRARY.sub(r"\1", _BUNDLED_MODEL.sub("path=<app>/models/", value))
    if isinstance(value, dict):
        return {key: _app_relative(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_app_relative(item) for item in value]
    return value


# ------------------------------------------------------------------- parity

@cache
def gpu_cases() -> dict[str, dict]:
    # Intentional fallbacks (including CUDA-only runs on other makers) are separate.
    return {case["name"]: case for case in load_cases() if case.get("require_gpu")}


def gpu_route_error(case: dict, results: dict) -> str | None:
    """Require actual GPU scores even if both builds fell back to identical CPU results."""
    args = case["args"]
    requested = set(args[args.index("-m") + 1].split(","))
    command = (results.get("run") or {}).get("command_line") or []
    if "-m" in command[:-1]:  # --without can drop metrics, notably CVVDP on Intel.
        requested.intersection_update(command[command.index("-m") + 1].split(","))
    cpu = {flag[2:-3] for i, flag in enumerate(args[:-1]) if flag.endswith("-on") and args[i + 1] == "cpu"}
    expected = sorted(requested - cpu)
    videos = results.get("videos") or []
    if len(videos) != len(case["tests"]):
        return f"expected {len(case['tests'])} GPU case videos, got {len(videos)}"
    system = _os_family((results.get("machine") or {}).get("os", ""))
    vvc_gpu = "--vvc-decoder" in args and args[args.index("--vvc-decoder") + 1] == "gpu"
    if vvc_gpu and system == "unknown":
        return "missing platform for GPU VVC check"
    for video in videos:
        metrics = video.get("metrics") or {}
        for key in expected:
            value = metrics.get(key) or {}
            if value.get("computed_on") != "gpu" or value.get("score") is None:
                return f"{_video_key(video)}: expected GPU score for {key}, got {value.get('computed_on')}"
        if vvc_gpu and system == "windows":
            plans = video.get("decode_plan") or []
            for key in expected:
                passes = [plan for plan in plans if key in plan["metrics"]]
                if not passes or any((plan.get("decoders") or {}).get(side) != "vvdec"
                                     for plan in passes for side in ("source", "test")):
                    return f"{_video_key(video)}: expected two vvdec-vulkan decoders for {key}"
    return None


def case_facts(folder: Path, results: dict) -> dict:
    if (spec := gpu_cases().get(folder.name)) and (problem := gpu_route_error(spec, results)):
        return {"exit": _read(folder / "exit_code.txt").strip(), "invalid": problem}
    videos, errors = {}, {}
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
        key = _video_key(video)
        if key in videos:
            return {"exit": "", "invalid": f"duplicate video {key}"}
        videos[key] = routes
        # Errors before scoring (unreadable input, refused CVVDP) have no metric_status.
        if codes := {field: video[field] for field in ("error_code", "failed_metric_codes") if field in video}:
            errors[key] = codes
    case = {"exit": _read(folder / "exit_code.txt").strip(), "videos": videos}
    if folder.name in ("cpu-vmaf-options-and-an-unreadable-video", "without-a-gpu"):
        case["errors"] = errors
        command = (results.get("run") or {}).get("command_line") or []
        if "-m" in command[:-1]:
            case["requested"] = command[command.index("-m") + 1].split(",")
    return case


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
    for name in sorted(run_names(run)):
        folder = run / name
        results = _json(folder / "results.json") or {}
        machine = machine or results.get("machine")
        cases[folder.name] = case_facts(folder, results)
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
    key = Path(video["path"].replace("\\", "/")).name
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
    # Run folders supply text. Keep integer exit codes in older facts comparable
    # without accepting False or 0.0 as successful exits.
    for case in facts["cases"].values():
        case["exit"] = str(case.get("exit", ""))
    return {**facts, "label": label} if label else facts


def route_differences(a: dict, b: dict) -> tuple[list[tuple[str, str, str]], list[str]]:
    """(case, subject, "first vs second") for each route that differs in a
    case both runs have; and the cases only one has."""
    found = []
    for case in sorted(set(a["cases"]) & set(b["cases"])):
        x, y = a["cases"][case], b["cases"][case]
        if x["exit"] != y["exit"]:
            found.append((case, "exit code", f"{x['exit']} vs {y['exit']}"))
        left, right = x.get("videos") or {}, y.get("videos") or {}
        for video in sorted(set(left) | set(right)):
            p, q = left.get(video), right.get(video)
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


def incomplete_case(case: str, result: dict) -> str | None:
    """Even the two intentional errors must leave their other metrics scored."""
    if "invalid" in result:
        return result["invalid"]
    code = result["exit"]
    videos = result.get("videos") or {}
    if case == "cpu-vmaf-options-and-an-unreadable-video":
        if code != "4" or videos.get("missing.mkv") != {}:
            return "expected exit 4 and an unreadable missing.mkv"
        videos = {key: routes for key, routes in videos.items() if key != "missing.mkv"}
        expected = {"missing.mkv": {"error_code": "unreadable"}}
        metrics = {"vmaf", "vmaf_neg", "xpsnr"}
    elif case == "without-a-gpu":
        # --without cvvdp exits 0. A difference still needs a matching label exception.
        if code not in ("0", "1") or len(videos) != 1:
            return "expected one video and exit 1 (0 without CVVDP)"
        expected = {next(iter(videos)): {"failed_metric_codes": {"cvvdp": "no_gpu"}}} if code == "1" else {}
        metrics = {"vmaf", "ssimulacra2"}
        if code == "1":
            metrics.add("cvvdp")
    else:
        if code != "0":
            return f"exit code {code or 'missing'}"
        return None if videos and all(videos.values()) else "no videos or empty metrics"

    # Older facts contain only exit codes and routes. New runs also prove the cause.
    if "errors" in result and result["errors"] != expected:
        return f"expected errors {expected}, got {result['errors']}"
    if len(videos) != 1:
        return "expected one scored video"
    routes = next(iter(videos.values()))
    requested = set(result.get("requested", metrics))
    if not requested <= metrics or ("cvvdp" in requested) != (code == "1"):
        return "exit code does not match requested metrics"
    metrics = requested - {"cvvdp"}
    if not metrics or set(routes) != metrics or any(routes[key].get("status") != "calculated" for key in metrics):
        return f"expected calculated metrics: {', '.join(sorted(metrics))}"
    return None


def compare_parity(first: Path, second: Path, first_label: str | None, label: str | None,
                   exceptions_file: Path, required: tuple[str, ...] = ()) -> int:
    """Holds the second run's routes to the first's: each difference is a
    gap unless the exceptions file explains it for the second run's label."""
    # The first run's label only names it in what is printed.
    try:
        a = facts_of(first, first_label or ("the first run" if first.is_dir() else None))
        b = facts_of(second, label)
    except (OSError, ValueError) as error:
        print(error)
        return 2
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
    common = set(a["cases"]) & set(b["cases"])
    missing = sorted(set(required) - common)
    for case in sorted(common):
        for run in (a, b):
            if why := incomplete_case(case, run["cases"][case]):
                missing.append(f"{case} ({run['label']}: {why})")
    if missing or not common:
        print("Incomplete route comparison: " + (", ".join(missing) if missing else "no common cases"))
        return 2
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


# Standalone hardware goldens: preserve the historical, CPU-only structural-4k case.
# The JSON's computed_on proves the scorer, but only the Vulkan log identifies
# its input. The same GPU can also score FFmpeg's RGB48 or gray16 output.
STRUCTURAL = ("3ssim", "hdr_psnr", "hdr_ssim", "hdr_ms_ssim")
ADAPTERS = {"nvidia": r"NVIDIA|GeForce|Quadro", "amd": r"AMD|Radeon", "intel": "Intel", "apple": "Apple"}
DECODERS = {"nvidia": "cuda", "amd": "d3d11va", "intel": "qsv", "apple": "videotoolbox"}
SAMPLES = 5


def structural_route(log: str, maker: str, metrics: tuple[str, ...]) -> str:
    if re.search(r"Structural (?:Vulkan failed|native planes unavailable)|retrying on CPU|falling back to CPU",
                 log, re.I):
        raise ValueError("structural fallback or retry")
    gpu = re.findall(r"Structural Vulkan scoring on (.+?) for ([^\r\n]+)", log)
    cpu = re.findall(r"Structural CPU native YUV420: ([^\r\n]+)", log)
    if maker == "cpu":
        if gpu or len(cpu) != 1 or not cpu[0].startswith("software / software,"):
            raise ValueError(f"expected native CPU scoring and software decoding, got {cpu}, {gpu}")
        return "CPU native YUV420"
    if cpu or len(gpu) != 1 or sorted(gpu[0][1].split(", ")) != sorted(metrics):
        raise ValueError(f"expected one Vulkan pass for {metrics}, got {gpu}, {cpu}")
    device = gpu[0][0]
    transport = "GPU-resident YUV420" if maker == "nvidia" else "mapped YUV420"
    adapter, marker, _ = device.partition(f" ({transport})")
    if not marker or not re.search(ADAPTERS[maker], adapter, re.I):
        raise ValueError(f"expected {maker} with {transport}, got {device}")
    return device


def structural_result(folder: Path, maker: str, mixed: bool) -> str:
    metrics = STRUCTURAL[:1] if mixed else STRUCTURAL
    if _read(folder / "exit_code.txt").strip() != "0":
        raise ValueError(f"comparison failed, see {folder / 'stderr.txt'}")
    results = _json(folder / "results.json")
    video, = results["videos"]
    expected = "cpu" if maker == "cpu" else "gpu"
    if video["status"] != "ok" or video["from_saved_scores"] is not False:
        raise ValueError("expected a fresh, complete comparison")
    for media, depth, field in ((results["reference"], 8 if mixed else 10, "reference_crop"), (video, 10, "test_crop")):
        if media["bit_depth"] != depth or media["chroma_subsampling"] != "4:2:0":
            raise ValueError(f"expected {depth}-bit 4:2:0, got {media['pixel_format']}")
        crop = (dict(x=8, y=4, width=media["width"] - 16, height=media["height"] - 8) if mixed else None)
        if video[field] != crop:
            raise ValueError(f"expected crop {crop} on {media['path']}")
    if set(video["metrics"]) != set(metrics):
        raise ValueError(f"expected exactly {metrics}")
    for key in metrics:
        score = video["metrics"][key]
        if (video["metric_status"][key]["status"] != "calculated" or score["computed_on"] != expected
                or score["frames"] != SAMPLES or type(score["score"]) not in (int, float)
                or not math.isfinite(score["score"])):
            raise ValueError(f"expected {SAMPLES} fresh {expected} scores for {key}")
    if maker != "cpu":
        plan, = video["decode_plan"]
        decoded = plan["decoders"]
        if any(decoded[side] != DECODERS[maker] for side in ("source", "test")):
            raise ValueError(f"expected {maker} decoding on both inputs, got {decoded}")
    export, = (folder / "csv").glob("*.csv")
    with export.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != SAMPLES or any(row["frame"] != str(i) or
                                   not all(math.isfinite(float(row[key])) for key in metrics)
                                   for i, row in enumerate(rows)):
        raise ValueError("incomplete structural frame export")
    return structural_route(_read(folder / "app.log"), maker, metrics)


def synthetic_structural(folder: Path) -> None:
    """Three short lossy clips, independent of the long synthetic and private sets."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, depth, crf in (("ref8", 8, 16), ("ref10", 10, 16), ("test10", 10, 30)):
        encoder = ["libx264", "-pix_fmt", "yuv420p"] if depth == 8 else [
            "libx265", "-pix_fmt", "yuv420p10le", "-x265-params", "log-level=error"]
        clip = {"lavfi": "testsrc2=size=640x360:rate=24", "seconds": 1,
                "encode": ["-c:v", *encoder, "-preset", "fast", "-crf", str(crf), "-colorspace", "bt2020nc",
                           "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-chroma_sample_location", "left"]}
        if not make_clip(folder / f"structural_{name}.mkv", synthetic_clip_command(clip, folder), "FFmpeg testsrc2"):
            raise ValueError("could not create structural clips")


def structural_cases(app: Path, out: Path, maker: str, speed_clips: Path | None) -> int:
    program = str(app.resolve())
    out = out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError("use an empty output folder to avoid mixing hardware runs")
    if speed_clips:
        folder = speed_clips.resolve()
        pairs = [("videoq_2160p_hdr_ref", "videoq_2160p_hdr_test"), ("bbb_1080p_ref", "bbb_1080p_test")]
    else:
        folder = clips_folder().resolve()
        synthetic_structural(folder)
        pairs = [("structural_ref10", "structural_test10"), ("structural_ref8", "structural_test10")]
    # The CPU control must run even on a machine without the requested GPU.
    for device in ("cpu", maker):
        if device != "cpu":
            with tempfile.TemporaryDirectory(prefix="vml-golden-devices-") as profile:
                result = subprocess.run([program, "devices", "--json", "-"], cwd=REPOSITORY,
                                        env=profile_environment(profile), capture_output=True)
            if result.returncode:
                raise ValueError(f"device check failed: {result.stderr.decode('utf-8', 'replace')}")
            adapters = json.loads(result.stdout)["gpus"]
            # DXGI names are unavailable on other systems. An empty list or
            # failed GPU probe alone is never proof the hardware is absent.
            if sys.platform == "win32" and adapters and not any(re.search(ADAPTERS[maker], gpu, re.I)
                                                               for gpu in adapters):
                print(f"SKIP: no {maker} adapter among {adapters}")
                return 77
        for mixed in (False, True):
            reference, test = pairs[int(mixed)]
            name = ("mixed-crop-" if mixed else "pq-") + device
            args = ["-m", ",".join(STRUCTURAL[:1] if mixed else STRUCTURAL), "--frames", f"0-{SAMPLES - 1}",
                    "--no-cache", "--no-settings", "--bitrate-stats", "off"]
            args += ["--source-crop", "4:4:8:8", "--test-crop", "4:4:8:8"] if mixed else ["--black-bars", "none"]
            if device == "cpu":
                args += ["--cpu", "--no-gpu-decode"]
            elif device != "apple":
                args += ["--gpu", maker, "--gpu-decode", maker]
            case = {"name": name, "args": args, "cold": True, "reference": str(folder / f"{reference}.mkv"),
                    "tests": [str(folder / f"{test}.mkv")]}
            run_case(case, out, program, program, "")
            print(f"{name}: {structural_result(out / name, device, mixed)}", flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    clips = commands.add_parser("clips", help="make the clips")
    clips.add_argument("--synthetic", action="store_true",
                       help="make the clips made from FFmpeg's test sources, which need no video")
    structural = commands.add_parser("structural", help="check native structural inputs against the requested hardware")
    structural.add_argument("--app", type=Path, required=True, help="the app's vml-cli")
    structural.add_argument("--out", type=Path, required=True, help="an empty results folder")
    structural.add_argument("--maker", choices=tuple(ADAPTERS), required=True)
    structural.add_argument("--speed-clips", type=Path, help="use the public VideoQ and Big Buck Bunny speed clips")
    run = commands.add_parser("run", help="run the cases")
    run.add_argument("--out", type=Path, required=True, help="the folder for the results")
    run.add_argument("--app", type=Path, required=True, help="the app's vml-cli")
    run.add_argument("--seed-app", type=Path, help="the vml-cli that saves scores first, in the cases that need "
                                                   "saved scores (default: --app)")
    run.add_argument("--case", action="append", default=[], help="run only this case (repeatable)")
    run.add_argument("--synthetic", action="store_true", help="run only the cases that use no clips but synthetic ones")
    run.add_argument("--without", action="append", default=[], metavar="METRIC",
                     help="run every case without this metric (repeatable), such as cvvdp on an Intel integrated GPU")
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
    parity.add_argument("--strict", action="store_true", help="require every case in cases.json on both sides")
    parity.add_argument("--require", action="append", default=[], metavar="CASE",
                        help="require this case on both sides (repeatable)")
    parity.add_argument("--first-label", help="A's name in what is printed")
    parity.add_argument("--exceptions", type=Path, default=HERE / "parity_exceptions.json",
                        help="the differences explained (default: parity_exceptions.json beside this script)")
    args = parser.parse_args()
    if args.command == "clips":
        return make_clips(args.synthetic)
    if args.command == "structural":
        try:
            return structural_cases(args.app, args.out, args.maker, args.speed_clips)
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"Structural check failed: {error}", file=sys.stderr)
            return 1
    if args.command == "run":
        return run_cases(args.out, args.app, args.case, args.seed_app, args.jobs, args.synthetic, args.without)
    if args.command == "facts":
        try:
            facts = run_facts(args.run, args.label)
        except (OSError, ValueError) as error:
            print(error)
            return 2
        args.out.write_text(json.dumps(facts, separators=(",", ":")), encoding="utf-8")
        return 0
    if args.command == "parity":
        required = list(args.require)
        if args.strict:
            required.extend(case["name"] for case in load_cases())
        return compare_parity(args.first, args.second, args.first_label, args.label, args.exceptions, tuple(required))
    return compare_runs(args.first, args.second, args.digits)


if __name__ == "__main__":
    sys.exit(main())

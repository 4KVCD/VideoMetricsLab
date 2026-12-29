"""routes.py [--build DIR] [--out DIR]: runs the route recorder in each situation and compares
the result with expected-v35/. See routes.cpp for the baseline history. Exit code 0: the same; 1: a difference; 2:
it could not be run.

--build  the CMake build folder that holds vml_routes.exe (cpp/build/windows)
--out    where the texts go, a folder of this script's own (the build folder's "routes"); never a baseline folder

Temporary, as the rest of this folder.
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE.parents[2]
EXPECTED = HERE / "expected-v35"
HISTORICAL = HERE / "expected"
MARK = "made by routes.py"  # the file that says a folder is this script's own

# The GPU the checks find, and the passes that fail.
SITUATIONS = {
    "vulkan": ("vulkan", ""),
    "cuda": ("cuda", ""),
    "no-gpu": ("none", ""),
    "gpu-pass-fails": ("vulkan", "gpu-run"),
    "app-passes-fail": ("vulkan", "gpu-run cpu-metrics"),
}
# What decides a route here without being in git: without one of them the answers are another PC's.
NEEDED = ["native/software_frames.dll", "native/nvdec_frames.dll", "tools/libvmaf/libvmaf.dll"]


class CannotRunError(Exception):
    pass


def own_folder(folder: Path) -> Path:
    """`folder`, emptied: new, empty or made by this script before; never in or around a baseline."""
    folder = folder.resolve()
    for baseline in (EXPECTED, HISTORICAL):
        if folder == baseline or folder in baseline.parents or baseline in folder.parents:
            raise CannotRunError(f"{folder} holds the expected texts, or is in them: they are never written")
    if folder.exists() and any(folder.iterdir()):
        if not (folder / MARK).is_file():
            raise CannotRunError(f"{folder} is not empty, and not this script's")
        shutil.rmtree(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MARK).touch()
    return folder


def record(program: Path, ffmpeg: str, out: Path, name: str) -> str:
    """What the recorder wrote down in situation `name`."""
    gpu, fails = SITUATIONS[name]
    home = out / f"{name}-home"  # of its own: the GPU checks' answers are kept in it
    temporary = out / f"{name}-temp"
    home.mkdir()
    temporary.mkdir()
    notes = out / f"{name}.raw"
    environment = {key: value for key, value in os.environ.items() if not key.upper().startswith(("VML_", "ROUTES_"))}
    environment |= {"VML_HOME": str(home), "TEMP": str(temporary), "TMP": str(temporary), "ROUTES_NOTES": str(notes),
                    "ROUTES_GPU": gpu, "ROUTES_FAIL": fails, "ROUTES_FFMPEG": ffmpeg}
    ended = subprocess.run([program], env=environment, cwd=out, timeout=300, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
    if ended.returncode != 0 or not notes.is_file():
        raise CannotRunError(f"{program.name} ended with code {ended.returncode} in {name}: {ended.stderr[-500:]}")
    return notes.read_text(encoding="utf-8")


def without_this_pc(text: str, program: Path) -> str:
    """`text` with the folders and the library's version, which differ between worktrees, named instead."""
    library = json.loads((TREE / "resources/tools/libvmaf/libvmaf-fast.json").read_text(encoding="utf-8"))["version"]
    text = text.replace(f"libvmaf-fast {library}", "libvmaf-fast <version>")
    for path, name in ((program, "<this program>"), (TREE, "<tree>")):
        plain = str(path)
        in_json = plain.replace("\\", "\\\\")
        for shown in (in_json.replace("\\", "\\\\"), in_json, plain):  # a model's text is JSON in JSON
            text = text.replace(shown, name)
    return text


def flat(value: object, name: str = "") -> dict[str, str]:
    """A request's fields by their full names: {"plan.width": "1920"}; a list is one field."""
    if not isinstance(value, dict) or not value:
        return {name: json.dumps(value, ensure_ascii=False)}
    fields: dict[str, str] = {}
    for key, part in value.items():
        fields |= flat(part, f"{name}.{key}" if name else key)
    return fields


def readable(text: str) -> str:
    """The passes' requests a field a line: the first of each kind whole, then only what differs from that one."""
    first: dict[str, dict[str, str]] = {}
    lines = []
    for line in text.splitlines():
        asked = re.fullmatch(r"    ([a-z-]+) (\{.*\})", line)
        if not line.startswith("    "):
            case = line
        line = re.sub(r"C:[\\/]+no[\\/]+such[\\/]+" + re.escape(case) + r"[\\/]+", "<videos>/", line)
        if not asked:
            lines.append(line)
            continue
        kind = asked[1]
        fields = flat(json.loads(line.split(" ", 5)[5]))
        if kind not in first:
            first[kind] = fields
            lines.append(f"    {kind}, the first, whole:")
            lines += [f"        {name} = {value}" for name, value in sorted(fields.items())]
            continue
        lines.append(f"    {kind}, but for:")
        for name in sorted(first[kind].keys() | fields.keys()):
            if fields.get(name) != first[kind].get(name):
                lines.append(f"        {name} = {fields.get(name, 'not there')}")
    return "\n".join(lines) + "\n"


def differences(name: str, expected: list[str], found: list[str]) -> list[str]:
    """The changed lines, each stretch of them under the comparison it is in."""
    lines = []
    for line in difflib.unified_diff(expected, found, f"{EXPECTED.name}/{name}.txt", f"{name}.txt", n=1, lineterm=""):
        stretch = re.match(r"@@ -(\d+)", line)
        if stretch:
            before = expected[: int(stretch[1])]
            line = "@@ " + next((one for one in reversed(before) if not one.startswith(" ")), "the start")
        lines.append(line)
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build", type=Path, default=TREE / "cpp/build/windows")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    program = (args.build / "tests/Release/vml_routes.exe").resolve()
    ffmpeg = shutil.which("ffmpeg")
    missing = [name for name in NEEDED if not (TREE / "resources" / name).is_file()]
    if not program.is_file():
        raise CannotRunError(f"{program} is not built (cmake --build ... --target vml_routes)")
    if missing or not ffmpeg:
        raise CannotRunError("not here: " + ", ".join([*missing, *([] if ffmpeg else ["ffmpeg on the PATH"])]))
    out = own_folder(args.out or args.build / "routes")
    with ThreadPoolExecutor() as pool:  # side by side: each has its own home, notes and temporary folder
        recorded = {name: pool.submit(record, program, ffmpeg, out, name) for name in SITUATIONS}
    differ = 0
    for name, raw in recorded.items():
        text = readable(without_this_pc(raw.result(), program))
        (out / f"{name}.txt").write_text(text, encoding="utf-8", newline="\n")
        kept = EXPECTED / f"{name}.txt"
        expected = kept.read_text(encoding="utf-8") if kept.is_file() else ""
        changes = differences(name, expected.splitlines(), text.splitlines())
        differ += bool(changes)
        print(f"{name}: {'DIFFERENT' if changes else 'the same'} ({len(text.splitlines())} lines)")
        for line in changes[:40]:
            print("  " + line[:240])
        if len(changes) > 40:
            print(f"  ... {len(changes) - 40} lines more: compare the two files ({out})")
    print(f"{differ} of {len(SITUATIONS)} differ, {time.monotonic() - started:.1f} s")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        sys.exit(main())
    except CannotRunError as error:
        print(f"routes.py: {error}", file=sys.stderr)
        sys.exit(2)

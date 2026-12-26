"""Compare strict structural benchmark logs or verify a production YUV scoring route."""

import argparse
import json
import math
import re
from pathlib import Path


def checked_blocks(log: str, keys: set[str], blocks: int, cpu: bool):
    """Match every warm-up and timed observation to its requested variant."""
    samples = {}
    cpu_time = {}
    hashes = {}
    scratch = {}
    if cpu:
        rows = re.findall(r"^CPU block (\d+) mask (\d+) (\S+) s (\S+) clock scratch (\d+) hash ([a-f0-9]+)$", log, re.M)
        for index, mask, elapsed, clock, size, digest in rows:
            key = (f"mask {mask} variant 0", int(index))
            samples[key] = float(elapsed)
            cpu_time[key] = float(clock)
            hashes[key] = digest
            scratch[key[0]] = max(scratch.get(key[0], 0), int(size))
    else:
        rows = re.findall(r"^block (\d+) (mask \d+ variant \d+) (\S+) s$", log, re.M)
        for index, label, elapsed in rows:
            samples[label, int(index)] = float(elapsed)
        clocks = re.findall(r"^CPU (\d+) (\d+) (\d+) (\S+)$", log, re.M)
        for index, mask, variant, clock in clocks:
            cpu_time[f"mask {mask} variant {variant}", int(index)] = float(clock)
        if len(clocks) != len(cpu_time):
            raise ValueError("duplicate CPU observations")
    expected = {(key, i) for key in keys for i in range(blocks + 1)}
    if len(rows) != len(expected) or samples.keys() != expected or cpu_time.keys() != expected:
        raise ValueError("missing or duplicated benchmark observations")
    if not all(math.isfinite(t) and t > 0 for t in samples.values()) or not all(
        math.isfinite(t) and t >= 0 for t in cpu_time.values()
    ):
        raise ValueError("invalid elapsed time")
    return hashes, scratch, {key: sum(cpu_time[key, i] for i in range(1, blocks + 1)) for key in keys}


def benchmark(path: Path):
    """Keep CPU and GPU timing scopes separate, require complete strict runs."""
    log = path.read_text(encoding="utf-8")
    scope = re.findall(r"^scope .+$", log, re.M)
    if len(scope) != 1 or log.splitlines()[-1] != "strict complete":
        raise ValueError(f"{path}: expected one successful --strict benchmark")
    header = re.fullmatch(
        r"scope (rgb48-cpu-workers|rgb48-upload-through-drain) device (\d+) size (\d+x\d+) "
        r"batch (\d+) blocks (\d+) mask (\d+) mode (\S+)", scope[0])
    if not header:
        raise ValueError("invalid timing scope")
    cpu = header[1] == "rgb48-cpu-workers"
    batch, blocks, mask = map(int, header.group(4, 5, 6))
    if not 1 <= batch <= 64 or batch * blocks < 512 or not 0 <= mask <= 15:
        raise ValueError("need a valid mask and at least 512 timed pairs")
    modes = {"--cpu": [0], "default": [0, 1, 3], "--upload": [0, 4], "--pipeline": [0, 5],
             "--selected": [3, 6], "--overlap": [6, 7, 8], "--kernels": [6, 11]}
    mode = header[7]
    if mode not in modes or cpu != (mode == "--cpu"):
        raise ValueError("inconsistent benchmark mode")
    keys = {f"mask {k} variant {v}" for k in ([mask] if mask else [1, 2, 4, 8, 7, 15])
            for v in modes[mode] if v != 1 or k & 1}
    inputs = re.findall(r"^input (\d+) ([0-9a-f]+)$", log, re.M)
    if len(inputs) != blocks + 1 or any(int(index) != i for i, (index, _) in enumerate(inputs)):
        raise ValueError(f"{path}: missing or repeated input batches")
    if cpu:
        routes = re.findall(r"^CPU (.+), (\d+) workers$", log, re.M)
        if len(routes) != 1 or routes[0][1] != header[2] or not 1 <= int(header[2]) <= 8:
            raise ValueError("CPU worker count mismatch")
    else:
        errors = re.findall(r"^max errors PSNR (\S+) SSIM (\S+) MS (\S+) Three (\S+)$", log, re.M)
        if len(errors) != 1 or any(
            not 0 <= float(error) <= limit
            for error, limit in zip(errors[0], (1e-5, 1e-6, 1e-6, 1e-6), strict=True)
        ):
            raise ValueError(f"{path}: missing or out-of-tolerance CPU/GPU scores")
        routes = sorted(re.findall(r"^(.+ \(.*\)) (mask \d+ variant \d+)$", log, re.M))
        if len(routes) != len(keys) or {key for _, key in routes} != keys:
            raise ValueError("missing or duplicated GPU route")
    rates = re.findall(r"^(mask \d+ variant \d+) ([\d.]+) FPS$", log, re.M)
    fps = {key: float(value) for key, value in rates}
    if fps.keys() != keys or len(rates) != len(keys) or not all(
        value > 0 and math.isfinite(value) for value in fps.values()
    ):
        raise ValueError(f"{path}: incomplete rates")
    hashes, scratch, seconds = checked_blocks(log, keys, blocks, cpu)
    return (scope, inputs, routes, hashes), fps, seconds, scratch


def production(folder: Path, route: str) -> dict:
    log = (folder / "route.log").read_text(encoding="utf-8")
    actual = [line for line in log.splitlines() if "Structural Vulkan scoring on " in line]
    if len(actual) != 1 or route not in actual[0] or "Command line finished: exit code 0" not in log:
        raise ValueError(f"{folder}: missing successful {route} route")
    exports = list((folder / "out").glob("*.frames.json"))
    if len(exports) != 1:
        raise ValueError(f"{folder}: expected a single frame export, found {len(exports)}")
    export = exports[0]
    data = json.loads(export.read_text(encoding="utf-8"))
    columns = [data["columns"].index(key) for key in ("3ssim", "hdr_psnr", "hdr_ssim", "hdr_ms_ssim")]
    if [row[0] for row in data["rows"]] != list(range(len(data["rows"]))):
        raise ValueError(f"{folder}: expected full-rate frames starting at zero")
    if len(data["rows"]) < 3 or any(
        row[column] is None or not math.isfinite(row[column]) for row in data["rows"] for column in columns
    ):
        raise ValueError(f"{folder}: missing structural scores")
    result = {key: data[key] for key in ("reference", "test", "fps", "columns", "rows")}
    result["route"] = actual[0].split("Structural Vulkan scoring on ", 1)[1]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--route", choices=["decoder writes Vulkan slots", "mapped YUV420", "GPU-resident YUV420"],
                        help="check two CLI output folders instead of comparing benchmark logs")
    args = parser.parse_args()
    try:
        if args.route:
            first = production(args.before, args.route)
            if first != production(args.after, args.route):
                parser.error("production inputs, scores or frame positions differ")
            print(f"{len(first['rows'])} rows identical on {args.route}")
            return
        left, right = benchmark(args.before), benchmark(args.after)
        if left[0] != right[0]:
            parser.error("scope, input hashes, hardware, routes or variants differ")
        print(left[0][0])
        for index, unit in enumerate(("FPS", "CPU seconds", "scratch bytes per worker"), start=1):
            for key, old in left[index].items():
                new = right[index][key]
                delta = f"{(new / old - 1) * 100:+.2f}%" if old else "no nonzero baseline"
                print(f"{key}: {old:.3f} -> {new:.3f} {unit} ({delta})")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

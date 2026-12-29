"""Compare strict structural benchmark logs or verify a production YUV scoring route."""

import argparse
import json
import math
import re
import shlex
from pathlib import Path

METRICS = ("3ssim", "hdr_psnr", "hdr_ssim", "hdr_ms_ssim")
ROUTES = ("decoder writes Vulkan slots", "mapped YUV420", "GPU-resident YUV420")
TIMED_PAIRS = 512


def compare(left, right):
    """Only report measurements after the same work gave the same results."""
    identity, values = left
    other, new_values = right
    if identity.keys() != other.keys() or values.keys() != new_values.keys():
        raise ValueError("Different measurement scopes")
    for field, value in identity.items():
        if value != other[field]:
            raise ValueError(f"Runs differ in {field}")
    if "scope" in identity:
        print(identity["scope"] if "routes" in identity else
              "Matching CLI workload. Process tree samples exclude system services.")
    for key, old in values.items():
        new = new_values[key]
        change = f"{(new / old - 1) * 100:+.2f}%" if old else "zero baseline"
        print(f"{key}: {old:.3f} -> {new:.3f} ({change})")


def gpu_adapter(name):
    # The model itself can contain parentheses, as in Intel(R) Graphics (TM).
    # The first transfer label separates it from the variant-specific suffixes.
    match = re.search(r" \((?:mapped (?:device|system) memory|staged|overlapped staging|"
                      r"mapped YUV420|GPU-resident YUV420)\)", name)
    if not match or not name[:match.start()].strip():
        raise ValueError(f"Missing GPU or transfer route in {name}")
    # Older logs contain only the model. A missing UUID cannot match a
    # recorded one, including between variants in a single strict run.
    suffix = name[match.end():]
    ids = re.findall(r"\(UUID ([0-9a-f]{32})\)", suffix)
    if ("(ambiguous adapter)" in suffix or suffix.count("(UUID") != len(ids)
            or len(ids) > 1 or "0" * 32 in ids):
        raise ValueError(f"Ambiguous GPU identity in {name}")
    return name[:match.start()], ids[0] if ids else None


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
        results = re.findall(r"^scores (\d+) (\d+) (\d+) ([0-9a-f]+)$", log, re.M)
        for index, mask, variant, digest in results:
            hashes[f"mask {mask} variant {variant}", int(index)] = digest
        if len(results) != len(hashes):
            raise ValueError("duplicate GPU score hashes")
    expected = {(key, i) for key in keys for i in range(blocks + 1)}
    if len(rows) != len(expected) or samples.keys() != expected or cpu_time.keys() != expected:
        raise ValueError("missing or duplicated benchmark observations")
    if hashes.keys() != expected:
        raise ValueError("missing score hashes")
    if not all(math.isfinite(t) and t > 0 for t in samples.values()) or not all(
        math.isfinite(t) and t >= 0 for t in cpu_time.values()
    ):
        raise ValueError("invalid elapsed time")
    elapsed = {key: math.fsum(samples[key, i] for i in range(1, blocks + 1)) for key in keys}
    return hashes, scratch, elapsed, {key: sum(cpu_time[key, i] for i in range(1, blocks + 1)) for key in keys}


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
    if not all(176 <= int(side) <= 8192 for side in header[3].split("x")):
        raise ValueError("Invalid frame dimensions")
    if not 1 <= batch <= 64 or batch * blocks < TIMED_PAIRS or not 0 <= mask <= 15:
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
        if len({gpu_adapter(route) for route, _ in routes}) != 1:
            raise ValueError("Mixed GPU adapters in one benchmark")
    rates = re.findall(r"^(mask \d+ variant \d+) ([\d.]+) FPS$", log, re.M)
    fps = {key: float(value) for key, value in rates}
    if fps.keys() != keys or len(rates) != len(keys) or not all(
        value > 0 and math.isfinite(value) for value in fps.values()
    ):
        raise ValueError(f"{path}: incomplete rates")
    hashes, scratch, elapsed, seconds = checked_blocks(log, keys, blocks, cpu)
    # Each elapsed block is printed to nanoseconds and the total rate to .001 FPS.
    values = {}
    pairs, error = batch * blocks, 0.5e-9 * blocks
    for key in sorted(keys):
        total = elapsed[key]
        if total <= error or not pairs / (total + error) - .0005 <= fps[key] <= pairs / (total - error) + .0005:
            raise ValueError(f"{path}: rate contradicts timed blocks for {key}")
        values[f"{key} FPS"] = pairs / total
        values[f"{key} CPU seconds"] = seconds[key]
        if cpu:
            values[f"{key} scratch bytes per worker"] = scratch[key]
    identity = {"scope": scope[0], "input hashes": inputs, "routes": routes, "score hashes": hashes}
    return identity, values


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def request(log):
    # compare_outputs.cpp encloses each argument containing spaces in double quotes.
    # Preserve Windows backslashes and literal GPU selectors, including partial names.
    commands = re.findall(r"Command line: (.+)$", log, re.M)
    if len(commands) != 1:
        raise ValueError("Expected one logged comparison")
    words = [word.strip('"') for word in shlex.split(commands[0], posix=False)]
    if not words or words[0] != "compare":
        raise ValueError("Missing comparison command")
    options = []
    args = iter(words[1:])
    gpu = None
    for word in args:
        key, joined, value = word.partition("=")
        if key in {"--frames-json", "--log-file"}:
            if not joined:
                next(args, None)
        elif key == "--gpu":
            if gpu is not None:
                raise ValueError("Repeated GPU selector")
            gpu = value if joined else next(args, "")
            if not gpu.strip() or gpu.startswith("--"):
                raise ValueError("Empty GPU selector")
            options.extend((key, gpu))
        else:
            options.append(word)
    return gpu, options


def production(folder, route, frames, *, log=None):
    if log is None:
        log = (folder / "route.log").read_text(encoding="utf-8")
    if re.search(r"Structural (?:Vulkan failed|CPU |native planes unavailable)|retrying on CPU|falling back to CPU",
                 log, re.I):
        raise ValueError(f"{folder}: fallback during structural scoring")
    decoding = re.findall(r"Calculating perceptual metrics on the GPU as frames are extracted "
                          r"\(GPU decode: (.+)\)", log)
    if len(decoding) != 1:
        raise ValueError(f"{folder}: missing or repeated decoder selection")
    actual = re.findall(r"Structural Vulkan scoring on (.*)$", log, re.M)
    if len(actual) != 1 or re.findall(r"Command line finished: exit code (.*)$", log, re.M) != ["0"]:
        raise ValueError(f"{folder}: expected one successful Vulkan run")
    device, _, metrics = actual[0].rpartition(" for ")
    gpu_adapter(device)
    if route not in ROUTES or f"({route})" not in device or sorted(metrics.split(", ")) != sorted(METRICS):
        raise ValueError(f"{folder}: missing {route} route or structural metrics")
    exports = list((folder / "out").glob("*.frames.json"))
    if len(exports) != 1:
        raise ValueError(f"{folder}: expected a single frame export, found {len(exports)}")
    data = json.loads(exports[0].read_text(encoding="utf-8"))
    columns, rows, fps = data["columns"], data["rows"], data["fps"]
    if not all(isinstance(data[key], str) and data[key].strip() for key in ("reference", "test")):
        raise ValueError("Missing input names")
    if columns[:2] != ["frame", "time_s"] or len(columns) != len(set(columns)):
        raise ValueError("Invalid frame or timestamp columns")
    scores = [columns.index(key) for key in METRICS]
    if type(frames) is not int or frames < 3 or len(rows) != frames or not number(fps) or fps <= 0:
        raise ValueError(f"{folder}: unexpected frame count or rate")
    for i, row in enumerate(rows):
        # direct_builtin.cpp uses frame / max(fps, 1). export_csv.cpp rounds to microseconds.
        timestamp = math.floor(i / max(fps, 1) * 1e6 + 0.5) / 1e6
        if (len(row) != len(columns) or type(row[0]) is not int or row[0] != i
                or not number(row[1]) or row[1] != timestamp or any(not number(row[c]) for c in scores)):
            raise ValueError(f"{folder}: invalid frame, timestamp or scores at row {i}")
    result = {key: data[key] for key in ("reference", "test", "fps", "columns", "rows")}
    result["route"] = actual[0]
    result["decoders"] = decoding[0]
    result["gpu"], result["request"] = request(log)
    return result, {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--route", choices=ROUTES, help="check two CLI output folders instead of comparing benchmark logs")
    parser.add_argument("--frames", type=int, help="expected full-rate production rows, starting at zero")
    args = parser.parse_args()
    if bool(args.route) != (args.frames is not None):
        parser.error("production checks require both --route and --frames")
    try:
        if args.route:
            first = production(args.before, args.route, args.frames)
            second = production(args.after, args.route, args.frames)
            compare(first, second)
            print(f"{args.frames} rows identical on {first[0]['route']}")
        else:
            compare(benchmark(args.before), benchmark(args.after))
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

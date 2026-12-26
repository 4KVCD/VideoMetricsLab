"""Compare strict structural benchmark logs or verify a production YUV scoring route."""

import argparse
import json
import math
import re
from pathlib import Path


def benchmark(path: Path) -> tuple[str, list[str], dict[str, float]]:
    """Only complete RGB48 scorer runs. Never mix CLI elapsed time with scorer FPS."""
    log = path.read_text(encoding="utf-8")
    scope = re.findall(r"^scope rgb48-upload-through-drain .+$", log, re.M)
    if len(scope) != 1 or "CPU/GPU error exceeds" in log or "max errors PSNR" not in log:
        raise ValueError(f"{path}: expected one successful --strict benchmark")
    errors = re.findall(r"^max errors PSNR (\S+) SSIM (\S+) MS (\S+) Three (\S+)$", log, re.M)
    if len(errors) != 1 or any(
        not 0 <= float(error) <= limit
        for error, limit in zip(errors[0], (1e-5, 1e-6, 1e-6, 1e-6), strict=True)
    ):
        raise ValueError(f"{path}: missing or out-of-tolerance CPU/GPU scores")
    batch = re.search(r"batch (\d+) blocks (\d+)", scope[0])
    if not batch or int(batch[1]) * int(batch[2]) < 512:
        raise ValueError(f"{path}: need at least 512 timed pairs")
    inputs = re.findall(r"^input (\d+) ([0-9a-f]+)$", log, re.M)
    if [int(index) for index, _ in inputs] != list(range(int(batch[2]) + 1)):
        raise ValueError(f"{path}: missing or repeated input batches")
    routes = sorted(re.findall(r"^.+ \(.*\) mask \d+ variant \d+$", log, re.M))
    rates = re.findall(r"^(mask \d+ variant \d+) ([\d.]+) FPS$", log, re.M)
    fps = {key: float(value) for key, value in rates}
    if not fps or len(rates) != len(fps) or len(routes) != len(fps) or not all(
        value > 0 and math.isfinite(value) for value in fps.values()
    ):
        raise ValueError(f"{path}: incomplete rates or routes")
    return scope[0], [digest for _, digest in inputs] + routes, fps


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
        if left[:2] != right[:2] or left[2].keys() != right[2].keys():
            parser.error("scope, input hashes, hardware, routes or variants differ")
        for key, old in left[2].items():
            new = right[2][key]
            print(f"{key}: {old:.3f} -> {new:.3f} FPS ({(new / old - 1) * 100:+.2f}%)")
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

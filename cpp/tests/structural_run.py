"""Measure one Windows structural comparison or compare two complete runs.

Uses the CLI's MSVC steady-clock marker (QPC) and Python perf_counter_ns (QPC).
Resource data is sampled, including descendants. It is never a kernel timer.
"""

import argparse
import ctypes as ct
import hashlib
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath
from threading import Event

from structural_check import METRICS, ROUTES, TIMED_PAIRS, compare, number, production


class CounterValue(ct.Union):
    _fields_ = [("large", ct.c_int64), ("real", ct.c_double)]


class CounterItem(ct.Structure):
    _fields_ = [("name", ct.c_wchar_p), ("status", ct.c_uint32), ("value", CounterValue)]


class VideoMemory:
    """Windows per-process dedicated GPU allocation across adapters, in bytes."""

    def __init__(self):
        self.api = ct.WinDLL("pdh")
        self.query, self.counter = ct.c_void_p(), ct.c_void_p()
        if self.api.PdhOpenQueryW(None, None, ct.byref(self.query)):
            raise OSError("Cannot open PDH query")
        path = r"\GPU Process Memory(*)\Dedicated Usage"
        if self.api.PdhAddEnglishCounterW(self.query, path, None, ct.byref(self.counter)):
            self.close()
            raise OSError("Dedicated GPU memory counter unavailable")

    def sample(self, pids):
        if self.api.PdhCollectQueryData(self.query):
            return None
        size, count = ct.c_uint32(), ct.c_uint32()
        args = self.counter, 0x400, ct.byref(size), ct.byref(count)  # PDH_FMT_LARGE
        self.api.PdhGetFormattedCounterArrayW(*args, None)
        if not size.value:
            return None
        buffer = ct.create_string_buffer(size.value)
        if self.api.PdhGetFormattedCounterArrayW(*args, buffer):
            return None  # An instance appeared while allocating. Retry at the next sample.
        items = ct.cast(buffer, ct.POINTER(CounterItem))
        values = []
        for index in range(count.value):
            item = items[index]
            match = re.match(r"pid_(\d+)_", item.name or "", re.I)
            if match and int(match[1]) in pids and item.status in (0, 1):
                values.append(item.value.large)
        return sum(values) if values else None

    def close(self):
        self.api.PdhCloseQuery(self.query)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def observe(root, scope, done, gpu, cpu, rss, dedicated):
    import psutil

    while not done.is_set():
        total, pids = 0, set()
        try:
            processes = [root, *root.children(recursive=True)]
        except psutil.NoSuchProcess:
            break
        for process in processes:
            try:
                with process.oneshot():
                    times = process.cpu_times()
                    cpu[process.pid, process.create_time()] = times.user + times.system
                    total += process.memory_info().rss
                    pids.add(process.pid)
            except psutil.NoSuchProcess:
                continue
        rss.append(total)
        value = gpu.sample(pids)
        if value is not None:
            dedicated.append(value)
        done.wait(scope["period_ms"] / 1000)


def capture_options(frames, gpu):
    if not isinstance(gpu, str) or not gpu.strip():
        raise ValueError("Missing GPU selector")
    return ["-m", ",".join(METRICS), "--frames", f"0-{frames - 1}", "--threads", "4", "--gpu", gpu,
            "--no-cache", "--no-settings", "--black-bars", "none", "--bitrate-stats", "off"]


def capture_identity(folder, scope, *, log=None, inputs=None):
    """Match the collector's fixed positional arguments to the exported pair in order."""
    identity, _ = production(folder, scope["route"], scope["frames"], log=log)
    options = capture_options(scope["frames"], identity["gpu"])
    if scope["options"] != options or identity["request"][2:] != options:
        raise ValueError("Capture options differ from the CLI or requested workload")
    # Captures are made on Windows, but can be reviewed on another host.
    logged = [PureWindowsPath(path) for path in identity["request"][:2]]
    exported = [PureWindowsPath(identity[key]) for key in ("reference", "test")]
    if logged != exported:
        raise ValueError("Exported reference and test differ from the logged inputs")
    if inputs is not None and logged != [PureWindowsPath(path) for path in inputs]:
        raise ValueError("Logged inputs differ from the requested reference and test")
    return identity


def capture(args):
    if os.name != "nt" or "QueryPerformanceCounter" not in time.get_clock_info("perf_counter").implementation:
        raise ValueError("This collector requires Windows QPC and an MSVC build")
    import psutil  # Import before the launch timestamp.

    folder = args.folder.resolve()
    inputs = [args.reference.resolve(), args.test.resolve()]
    options = capture_options(args.frames, args.gpu)
    command = [args.exe.resolve(), "compare", *inputs, *options, "--log-file", folder / "route.log",
               "--frames-json", folder / "out"]
    scope = {"inputs": [digest(p) for p in inputs], "options": options, "period_ms": 50,
             "host": os.environ["COMPUTERNAME"], "clock": "QPC", "frames": args.frames, "route": args.route}
    folder.mkdir(parents=True, exist_ok=False)
    gpu = VideoMemory()
    cpu, rss, dedicated = {}, [], []
    try:
        with (folder / "console.log").open("wb") as log:
            env = dict(os.environ, VML_HOME=str(folder / "home"))
            start = time.perf_counter_ns()
            with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env) as proc:
                done = Event()
                with ThreadPoolExecutor(max_workers=1) as pool:
                    observer = pool.submit(observe, psutil.Process(proc.pid), scope, done, gpu, cpu, rss, dedicated)
                    try:
                        code = proc.wait()
                        end = time.perf_counter_ns()
                    finally:
                        done.set()
                    observer.result()
    finally:
        gpu.close()
    if code:
        raise ValueError(f"CLI failed with exit {code}, see {folder / 'console.log'}")
    capture_identity(folder, scope, inputs=inputs)
    record = dict(scope=scope, exe=digest(args.exe), start=start, end=end, cpu=sum(cpu.values()),
                  rss=max(rss, default=None), dedicated=max(dedicated, default=None),
                  samples=len(rss), gpu_samples=len(dedicated))
    (folder / "measurement.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Verified {args.frames} rows, {len(rss)} process and {len(dedicated)} GPU samples")


def measurements(folder):
    data = json.loads((folder / "measurement.json").read_text(encoding="utf-8"))
    scope = data["scope"]
    frames, inputs, period = scope["frames"], scope["inputs"], scope["period_ms"]
    if type(frames) is not int or frames < TIMED_PAIRS or scope["clock"] != "QPC":
        raise ValueError("Need at least 512 production pairs measured with QPC")
    if (not isinstance(scope["host"], str) or not scope["host"].strip()
            or not number(period) or period <= 0 or not isinstance(inputs, list) or len(inputs) != 2
            or not all(re.fullmatch("[0-9a-f]{64}", digest) for digest in inputs)):
        raise ValueError("Missing host, input hashes or sampling period")
    log = (folder / "route.log").read_text(encoding="utf-8")
    identity = capture_identity(folder, scope, log=log)
    identity["scope"] = scope

    start, end = data["start"], data["end"]
    markers = re.findall(r"Structural first decoded pair ready, steady ns (\d+)$", log, re.M)
    if (type(start) is not int or type(end) is not int or len(markers) != 1
            or not 0 <= start < int(markers[0]) < end):
        raise ValueError("Missing, repeated or out-of-window first-pair marker")
    if (type(data["gpu_samples"]) is not int or type(data["samples"]) is not int
            or not 2 <= data["gpu_samples"] <= data["samples"]):
        raise ValueError("Insufficient resource samples")
    if not all(number(data[key]) and data[key] >= 0 for key in ("cpu", "rss", "dedicated")) or not data["rss"]:
        raise ValueError("Invalid resource data")
    # Startup and whole-job throughput have different endpoints, both relative to launch.
    elapsed = (end - start) / 1e9
    values = {"launch to first pair ms": (int(markers[0]) - start) / 1e6,
              "whole job s": elapsed, "whole job FPS": frames / elapsed,
              "sampled CPU s": data["cpu"], "sampled peak summed RSS MB": data["rss"] / 2**20,
              "sampled peak dedicated GPU MB": data["dedicated"] / 2**20}
    return identity, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("capture")
    for name in ("folder", "exe", "reference", "test"):
        run.add_argument(name, type=Path)
    run.add_argument("--gpu", required=True)
    run.add_argument("--route", required=True, choices=ROUTES)
    run.add_argument("--frames", type=int, default=TIMED_PAIRS)
    report = actions.add_parser("compare")
    report.add_argument("before", type=Path)
    report.add_argument("after", type=Path)
    args = parser.parse_args()
    try:
        if args.action == "compare":
            compare(measurements(args.before), measurements(args.after))
        elif args.frames < 3:
            parser.error("Smoke checks require at least three frames")
        else:
            capture(args)
    except (OSError, ValueError, KeyError, IndexError, TypeError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

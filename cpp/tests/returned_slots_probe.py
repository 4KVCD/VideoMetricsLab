"""Exercise native decoder slot ownership on a complete, reordered Big Buck Bunny GOP."""

import argparse
import ctypes as c
import hashlib
import itertools
import json
import os
import re
import subprocess
import threading
from pathlib import Path

INT, P, I64 = c.c_int, c.c_void_p, c.c_longlong
ABORTED, FRAME, END, TIMEOUT = -2, 1, 0, 2
PAIRS = 32


class Params(c.Structure):
    _fields_ = [
        (key, INT)
        for key in [
            "device",
            "codec",
            "bit_depth",
            "width",
            "height",
            "crop_x",
            "crop_y",
            "crop_w",
            "crop_h",
            "shift",
            "luma_only",
            "pool",
        ]
    ]
    _fields_ += [("extradata", P)]
    _fields_ += [
        (key, INT)
        for key in [
            "extradata_size",
            "out_w",
            "out_h",
            "scaler",
            "widen",
            "cpu_scaling",
            "handover",
            "film_grain",
            "film_grain_kinds",
            "via_w",
            "via_h",
            "rounding",
        ]
    ]


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def fixture(clip):
    ff = ["ffmpeg", "-nostdin", "-v", "error", "-xerror"]
    # The two tee outputs share the exact same compressed packets. No decoded fixture on disk.
    result = subprocess.run(
        [
            *ff,
            "-copyts",
            "-ss",
            "14.300",
            "-i",
            str(clip),
            "-map",
            "0:v:0",
            "-frames:v",
            "128",
            "-c:v",
            "copy",
            "-bsf:v",
            "h264_mp4toannexb",
            "-f",
            "tee",
            "[f=h264]pipe:1|[f=framecrc]pipe:2",
        ],
        capture_output=True,
        timeout=15,
        check=True,
    )
    packets = []
    start = 0
    for line in result.stderr.decode().splitlines():
        if line.startswith("#"):
            continue
        fields = line.split(",")
        pts, length = int(fields[2]), int(fields[4])
        data = result.stdout[start : start + length]
        require(len(data) == length, "short packet")
        start += length
        packets.append((pts, data))
    require(start == len(result.stdout) and len(packets) > PAIRS, "unexpected packet count")
    idrs = [
        i
        for i, (_, packet) in enumerate(packets)
        if any(n[0] & 31 == 5 for n in re.split(b"\x00\x00\x01", packet) if n)
    ]
    candidates = [(a, b) for a, b in itertools.pairwise(idrs) if b - a == PAIRS and packets[a][0] == 14300]
    require(len(candidates) == 1, f"expected a complete closed GOP between IDRs, found {idrs}")
    first, following = candidates[0]
    packets = packets[first:following]
    pts = [stamp for stamp, _ in packets]
    require(len(set(pts)) == PAIRS and sorted(pts) != pts, "expected reordered pictures")
    stream = b"".join(packet for _, packet in packets)
    answer = subprocess.run(
        [
            *ff,
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-map",
            "0:v",
            "-fps_mode",
            "passthrough",
            "-f",
            "framehash",
            "-hash",
            "sha256",
            "pipe:1",
        ],
        input=stream,
        capture_output=True,
        timeout=15,
        check=True,
    )
    rows = [row.split(",") for row in answer.stdout.decode().splitlines() if not row.startswith("#")]
    require(
        len(rows) == PAIRS and all(int(row[4]) == 1920 * 1080 * 3 // 2 for row in rows),
        "wrong frame count or dimensions",
    )
    return packets, list(zip(sorted(pts), [row[-1].strip() for row in rows], strict=True))


def library(path):
    require(c.sizeof(Params) == 104, "wrong ABI layout")
    dll = c.CDLL(str(path))
    for name, out, args in [
        ("params_version", INT, []),
        ("open", P, [c.POINTER(Params), P, INT]),
        ("push", INT, [P, c.c_char_p, INT, I64]),
        ("finish", INT, [P]),
        ("pop", INT, [P, INT, c.POINTER(INT), c.POINTER(I64)]),
        ("download", INT, [P, INT, P]),
        ("release", None, [P, INT]),
        ("abort", None, [P]),
        ("close", None, [P]),
        ("error", INT, [P, P, INT]),
    ]:
        call = getattr(dll, "nvf_" + name)
        call.argtypes = args
        call.restype = out
    require(dll.nvf_params_version() == 6, "wrong DLL ABI")
    return dll


def run(dll, packets, expected, cancel, handover):
    params = Params(
        device=-1,
        codec=4,
        bit_depth=8,
        width=1920,
        height=1080,
        crop_w=1920,
        crop_h=1080,
        pool=2,
        handover=handover,
        film_grain=-1,
    )
    error = c.create_string_buffer(1024)
    handle = dll.nvf_open(c.byref(params), error, len(error))
    require(handle, f"open: {error.value!r}")
    result, held, slots = [], set(), []
    drain = threading.Event()
    frame = c.create_string_buffer(1920 * 1080 * 3 // 2)

    def produce():
        for pts, packet in packets:
            code = dll.nvf_push(handle, packet, len(packet), pts)
            if code:
                result.append(code)
                return
        drain.set()
        result.append(dll.nvf_finish(handle))

    def pop(timeout):
        slot, stamp = INT(), I64()
        status = dll.nvf_pop(handle, timeout, c.byref(slot), c.byref(stamp))
        if status == FRAME:
            require(slot.value in (0, 1) and slot.value not in held, "slot still held or invalid")
            held.add(slot.value)
        return status, slot.value, stamp.value

    def release(index):
        held.remove(index)
        dll.nvf_release(handle, index)

    thread = threading.Thread(target=produce)
    thread.start()
    try:
        count = 2 if cancel else PAIRS
        delayed = 0
        for i in range(count):
            code, slot, stamp = pop(5000)
            if code != FRAME:
                dll.nvf_error(handle, error, len(error))
                raise RuntimeError(f"pop {i} status={code} {error.value!r}")
            slots.append(slot)
            delayed += int(drain.is_set())
            require(dll.nvf_download(handle, slot, frame) == 0, "download")
            require((stamp, hashlib.sha256(frame).hexdigest()) == expected[i], f"PTS/pixels differ at {i}")
            if not cancel:
                release(slot)
        if cancel:
            require(held == {0, 1} and pop(0)[0] == TIMEOUT and thread.is_alive(), "pool was not held full")
            dll.nvf_abort(handle)
            require(pop(0)[0] == ABORTED, "cancel did not reach consumer")
        else:
            require(slots.count(0) > 1 and slots.count(1) > 1, "no slot reuse")
            require(pop(5000)[0] == END and pop(0)[0] == END, "missing EOF")
        thread.join(5)
        require(result == [ABORTED if cancel else 0], f"producer result {result}")
        if cancel:
            for slot in list(held):
                release(slot)
        require(not held, "unreleased frame")
        print(
            json.dumps(
                dict(
                    cancel=cancel, slots=slots, after_finish_started=delayed, producer=result[0], outstanding=len(held)
                )
            ),
            flush=True,
        )
    finally:
        if thread.is_alive():
            dll.nvf_abort(handle)
            thread.join(5)
        if thread.is_alive():
            os._exit(124)  # No destruction while the producer could still be accessing the handle.
        for slot in list(held):
            release(slot)
        dll.nvf_close(handle)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dll", type=Path)
    parser.add_argument("clip", type=Path)
    parser.add_argument("--handover", action="store_true")
    options = parser.parse_args()
    require(options.dll.name in ("amf_frames.dll", "vpl_frames.dll"), "wrong decoder")
    require(not options.handover or options.dll.name == "amf_frames.dll", "AMF only")
    watchdog = threading.Timer(60, os._exit, args=(124,))
    watchdog.daemon = True
    watchdog.start()
    data, reference = fixture(options.clip)
    print("DLL", options.dll.resolve(), "handover", options.handover, "PTS and software hashes", reference, flush=True)
    decoder = library(options.dll.resolve())
    for abort in [False, True, False]:
        run(decoder, data, reference, abort, int(options.handover))
    watchdog.cancel()
    print("PASS", flush=True)

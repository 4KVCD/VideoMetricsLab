"""Offline regression checks for the release verdicts. No videos or hardware needed."""
import contextlib
import io
import json
import re
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from structural_check import benchmark, production
from structural_run import compare, measurements

parity = runpy.run_path(str(Path(__file__).parent / "golden/golden.py"))["compare_parity"]


def log(cpu=False):
    scope = "rgb48-cpu-workers" if cpu else "rgb48-upload-through-drain"
    mode = "--cpu" if cpu else "--selected"
    rows = [f"scope {scope} device 4 size 3840x2160 batch 16 blocks 32 mask 1 mode {mode}"]
    variants = [0] if cpu else [3, 6]
    if cpu:
        rows.append("CPU AVX2, 4 workers")
    else:
        rows.extend(f"adapter (mapped) mask 1 variant {v}" for v in variants)
    for block in range(33):
        rows.append(f"input {block} abcd")
        if cpu:
            rows.append(f"CPU block {block} mask 1 1.000 s 2.000 clock scratch 64 hash dd")
        else:
            for v in variants:
                rows.append(f"block {block} mask 1 variant {v} 1.000 s")
                rows.append(f"scores {block} 1 {v} ff")
                rows.append(f"CPU {block} 1 {v} 0.125")
    rows.extend(f"mask 1 variant {v} 16.000 FPS" for v in variants)
    if not cpu:
        rows.append("max errors PSNR 0 SSIM 0 MS 0 Three 0")
    rows.append("strict complete")
    return chr(10).join(rows)


def parse(text):
    path = Mock()
    path.read_text.return_value = text
    return benchmark(path)


class Verdicts(unittest.TestCase):
    def test_public_consumers_do_not_import_scorer_abi(self):
        root = Path(__file__).resolve().parents[1]
        include = [root / layer / "include" for layer in ("core", "application", "platform")]
        for entry in ("app/main_window.h", "cli/main.cpp", "core/include/vml/task_plan.h",
                      "core/include/vml/job_runner.h", "core/include/vml/backend_probes.h",
                      "app/main.cpp", "app/self_test.cpp", "cli/devices.cpp",
                      "application/src/metric_availability.cpp"):
            pending = [(root / entry, entry)]
            seen = set()
            while pending:
                path, chain = pending.pop()
                if path in seen:
                    continue
                seen.add(path)
                for name in re.findall(r'^\s*#include\s+[<"]([^>"]+)', path.read_text(encoding="utf-8"), re.M):
                    self.assertFalse(name.startswith("libvmaf/") or name in {"grain_decoding.h", "splot_api.h"},
                                     f"{chain} -> {name}")
                    for folder in [path.parent, *include]:
                        if (folder / name).is_file():
                            pending.append((folder / name, f"{chain} -> {name}"))
                            break

    def test_warmup_and_scope(self):
        cpu = parse(log(True))
        gpu = parse(log())
        self.assertNotEqual(cpu[0], gpu[0])
        self.assertEqual(cpu[2]["mask 1 variant 0"], 64)
        self.assertEqual(gpu[2]["mask 1 variant 6"], 4)
        self.assertNotEqual(cpu[0], parse(log(True).replace("hash dd", "hash ee"))[0])

    def test_bad_runs(self):
        for before, after in [("blocks 32", "blocks 31"), ("input 2 ", "input 1 "),
                              ("CPU 1 1 6", "CPU 2 1 6"), ("strict complete", ""),
                              ("16.000 FPS", "999 FPS"), ("scores 2 ", "scores 1 "),
                              ("16.000 FPS", "0 FPS"), ("PSNR 0", "PSNR nan"),
                              ("PSNR 0", "PSNR 0.001"), ("block 1 mask", "block 2 mask")]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                parse(log().replace(before, after))

    def test_production_requires_complete_gpu_run(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / "out").mkdir()
            data = dict(reference="a", test="b", fps=24, columns=["index", "3ssim", "hdr_psnr",
                                                                  "hdr_ssim", "hdr_ms_ssim"],
                        rows=[[i, .9, 48, .9, .9] for i in range(3)])
            (folder / "out/test.frames.json").write_text(json.dumps(data), encoding="utf8")
            route = "mapped YUV420"
            log = f"Structural Vulkan scoring on Apple ({route})\nCommand line finished: exit code 0"
            path = folder / "route.log"
            path.write_text(log, encoding="utf8")
            production(folder, route, 3)
            with self.assertRaises(ValueError):
                production(folder, route, 4)
            path.write_text(log.replace("Command", "Structural Vulkan failed, retrying on CPU\nCommand"), encoding="utf8")
            with self.assertRaises(ValueError):
                production(folder, route, 3)

    def test_whole_job_and_first_pair_have_independent_clocks(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            log = folder / "route.log"
            log.write_text("Structural first decoded pair ready, steady ns 1200000000", encoding="utf8")
            record = folder / "measurement.json"
            scope = dict(frames=512, clock="QPC", route="mapped YUV420")
            data = dict(scope=scope, start=10**9, end=3 * 10**9, cpu=3, rss=2**20,
                        dedicated=2**21, samples=20, gpu_samples=19)
            with patch("structural_run.production", return_value={}):
                record.write_text(json.dumps(data), encoding="utf8")
                _, _, values = measurements(folder)
                self.assertEqual(values["launch to first pair ms"], 200)
                self.assertEqual(values["whole job FPS"], 256)
                self.assertEqual(values["sampled peak dedicated GPU MiB"], 2)
                for invalid in (dict(gpu_samples=1), dict(start=1300000000), dict(cpu=-1),
                                dict(scope=dict(scope, frames=511))):
                    record.write_text(json.dumps(data | invalid), encoding="utf8")
                    with self.assertRaises(ValueError):
                        measurements(folder)
                with patch("structural_run.measurements", side_effect=[
                    (scope, {}, values), (dict(scope, host="different"), {}, values)
                ]), self.assertRaises(ValueError):
                    compare(folder, folder)

    def test_required_cases(self):
        good = {"exit": 0, "videos": {"test": {"vmaf": {"on": "gpu"}}}}
        for cases, required, expected in [
            (({"a": good}, {"b": good}), (), 2),
            (({"a": good}, {"a": good}), ("b",), 2),
            (({"a": good}, {"a": good}), ("a",), 0),
            (({"a": good, "b": good}, {"a": good}), (), 0),
            (({"a": good, "b": good}, {"a": good}), ("b",), 2),
            (({}, {}), (), 2),
            (({"a": {"exit": 2, "videos": {}}},) * 2, (), 2),
            (({"a": {"exit": 2, "videos": {}}},) * 2, ("a",), 2),
        ]:
            facts = Mock(side_effect=[{"cases": case, "label": "test"} for case in cases])
            with patch.dict(parity.__globals__, {"facts_of": facts}), contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(Path, "read_text", return_value='{"exceptions":[]}'):
                self.assertEqual(parity(Path("a"), Path("b"), None, None, Path("exceptions"), required), expected)


if __name__ == "__main__":
    unittest.main()

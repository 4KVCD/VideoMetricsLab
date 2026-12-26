"""Offline regression checks for the release verdicts. No videos or hardware needed."""
import contextlib
import io
import re
import runpy
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from structural_check import benchmark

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
                      "core/include/vml/job_runner.h"):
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
                              ("16.000 FPS", "0 FPS"), ("PSNR 0", "PSNR nan"),
                              ("PSNR 0", "PSNR 0.001"), ("block 1 mask", "block 2 mask")]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                parse(log().replace(before, after))

    def test_required_cases(self):
        good = {"exit": 0, "videos": {"test": {"vmaf": {"on": "gpu"}}}}
        for cases, required, expected in [
            (({"a": good}, {"b": good}), (), 2),
            (({"a": good}, {"a": good}), ("b",), 2),
            (({"a": good}, {"a": good}), ("a",), 0),
            (({"a": good, "b": good}, {"a": good}), (), 0),
            (({"a": good, "b": good}, {"a": good}), ("b",), 2),
            (({}, {}), (), 2),
            (({"a": {"exit": 2, "videos": {}}},) * 2, ("a",), 2),
        ]:
            facts = Mock(side_effect=[{"cases": case, "label": "test"} for case in cases])
            with patch.dict(parity.__globals__, {"facts_of": facts}), contextlib.redirect_stdout(io.StringIO()), \
                    patch.object(Path, "read_text", return_value='{"exceptions":[]}'):
                self.assertEqual(parity(Path("a"), Path("b"), None, None, Path("exceptions"), required), expected)


if __name__ == "__main__":
    unittest.main()

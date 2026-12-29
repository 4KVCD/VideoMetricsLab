"""Offline regression checks for the release verdicts. No videos or hardware needed."""
import contextlib
import io
import json
import re
import runpy
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from structural_check import benchmark, compare, production
from structural_run import capture_identity, capture_options, measurements

golden = runpy.run_path(str(Path(__file__).parent / "golden/golden.py"))


def log(cpu=False):
    scope = "rgb48-cpu-workers" if cpu else "rgb48-upload-through-drain"
    mode = "--cpu" if cpu else "--selected"
    rows = [f"scope {scope} device 4 size 3840x2160 batch 16 blocks 32 mask 1 mode {mode}"]
    variants = [0] if cpu else [3, 6]
    if cpu:
        rows.append("CPU AVX2, 4 workers")
    else:
        rows.append("Intel(R) Graphics (A) (staged) mask 1 variant 3")
        rows.append("Intel(R) Graphics (A) (mapped system memory) mask 1 variant 6")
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


def capture(folder, frames):
    (folder / "out").mkdir()
    export = folder / "out/test.frames.json"
    data = dict(reference="a", test="b", fps=24,
                columns=["frame", "time_s", "vmaf", "3ssim", "hdr_psnr", "hdr_ssim", "hdr_ms_ssim"],
                rows=[[i, round(i / 24, 6), None, .9, 48, .9, .9] for i in range(frames)])
    export.write_text(json.dumps(data), encoding="utf8")
    options = capture_options(frames, "Apple M1 Pro")
    words = " ".join(f'"{arg}"' if " " in arg else arg for arg in options)
    route = (f'Command line: compare a b {words} --log-file "{folder}/route.log" --frames-json "{folder}/out"\n'
             "Calculating perceptual metrics on the GPU as frames are extracted (GPU decode: source Apple GPU, test Apple GPU)\n"
             "Structural first decoded pair ready, steady ns 1200000000\n"
             "Structural Vulkan scoring on Apple M1 Pro (mapped YUV420) (mapped device memory) "
             "for 3ssim, hdr_psnr, hdr_ssim, hdr_ms_ssim\nCommand line finished: exit code 0")
    (folder / "route.log").write_text(route, encoding="utf8")
    scope = dict(frames=frames, clock="QPC", route="mapped YUV420", host="PC", period_ms=50,
                 inputs=["a" * 64, "b" * 64], options=options)
    record = dict(scope=scope, start=10**9, end=3 * 10**9, cpu=3, rss=2**20,
                  dedicated=2**21, samples=20, gpu_samples=19)
    (folder / "measurement.json").write_text(json.dumps(record), encoding="utf8")
    return data, route, record


class Verdicts(unittest.TestCase):
    def test_native_structural_route_requires_the_actual_adapter_and_transport(self):
        check = golden["structural_route"]
        metrics = ("3ssim", "hdr_psnr", "hdr_ssim", "hdr_ms_ssim")
        cpu = "Structural CPU native YUV420: software / software, 4 workers"
        self.assertEqual(check(cpu, "cpu", metrics), "CPU native YUV420")
        for maker, adapter in (("nvidia", "NVIDIA GeForce RTX"), ("amd", "AMD Radeon"),
                               ("intel", "Intel(R) Graphics"), ("apple", "Apple M1 Pro")):
            transport = "GPU-resident YUV420" if maker == "nvidia" else "mapped YUV420"
            device = f"{adapter} ({transport}) (subgroup)"
            line = f"Structural Vulkan scoring on {device} for {', '.join(metrics)}"
            with self.subTest(maker=maker):
                self.assertEqual(check(line, maker, metrics), device)
                for bad in (line.replace(adapter, "Other"), line.replace(transport, "mapped system memory"),
                            line + "\n" + cpu, line.replace("hdr_psnr, ", ""), "Structural Vulkan failed\n" + line):
                    with self.assertRaises(ValueError):
                        check(bad, maker, metrics)

    def test_public_consumers_do_not_import_scorer_abi(self):
        root = Path(__file__).resolve().parents[1]
        include = [root / layer / "include" for layer in ("core", "application", "platform")]
        seen = set()
        for entry in ("app/main_window.h", "cli/main.cpp", "core/include/vml/task_plan.h",
                      "core/include/vml/job_runner.h", "core/include/vml/backend_probes.h",
                      "app/main.cpp", "app/self_test.cpp", "cli/devices.cpp",
                      "application/src/metric_availability.cpp"):
            pending = [(root / entry, entry)]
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
        self.assertEqual(cpu[1]["mask 1 variant 0 CPU seconds"], 64)
        self.assertEqual(gpu[1]["mask 1 variant 6 CPU seconds"], 4)
        for old, new in [(cpu, gpu), (cpu, parse(log(True).replace("hash dd", "hash ee"))),
                         (gpu, parse(log().replace("staged", "overlapped staging"))),
                         (gpu, parse(log().replace("input 1 abcd", "input 1 ffff")))]:
            with self.assertRaises(ValueError):
                compare(old, new)

    def test_same_model_and_selector_but_different_vulkan_adapters(self):
        first, second = "(UUID " + "a" * 32 + ")", "(UUID " + "b" * 32 + ")"
        recorded = log().replace(") mask", f") {first} mask")
        parsed = parse(recorded)
        for other in (log(), recorded.replace(first, second)):
            with self.assertRaises(ValueError):
                compare(parsed, parse(other))
        for invalid in (recorded.replace(first, second, 1), recorded.replace(first, "(ambiguous adapter)")):
            with self.assertRaises(ValueError):
                parse(invalid)
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            _, route, _ = capture(folder, 3)
            def capture_id(tag):
                return production(folder, "mapped YUV420", 3, log=route.replace(") for", f") {tag} for"))
            with self.assertRaises(ValueError):
                compare(capture_id(first), capture_id(second))

    def test_bad_runs(self):
        for before, after in [("3840x2160", "0x0"), ("blocks 32", "blocks 31"), ("input 2 ", "input 1 "),
                              ("(A) (staged)", "(B) (staged)"),
                              ("CPU 1 1 6", "CPU 2 1 6"), ("strict complete", ""),
                              ("16.000 FPS", "999 FPS"), ("scores 2 ", "scores 1 "),
                              ("16.000 FPS", "0 FPS"), ("PSNR 0", "PSNR nan"),
                              ("PSNR 0", "PSNR 0.001"), ("block 1 mask", "block 2 mask")]:
            with self.subTest(before=before), self.assertRaises(ValueError):
                parse(log().replace(before, after))

    def test_production_requires_complete_gpu_run(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            data, log_text, _ = capture(folder, 3)
            route = "mapped YUV420"
            first = production(folder, route, 3)
            with self.assertRaises(ValueError):
                production(folder, route, 4)
            for old, new in [(' --gpu "Apple M1 Pro"', ''), ('"Apple M1 Pro"', '"Apple"'),
                             ("source Apple GPU", "source CPU"),
                             ("device memory", "system memory"), ("on Apple", "on Another")]:
                with self.subTest(old=old, new=new):
                    other = production(folder, route, 3, log=log_text.replace(old, new))
                    with self.assertRaises(ValueError):
                        compare(first, other)
            for old, new in [("Command line finished", "Structural Vulkan failed, retrying on CPU\nCommand line finished"),
                             ('"Apple M1 Pro"', '""'), (route, route + " extra")]:
                with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                    production(folder, route, 3, log=log_text.replace(old, new))
            export = folder / "out/test.frames.json"
            changed = [row.copy() for row in data["rows"]]
            changed[-1][-1] -= .01
            export.write_text(json.dumps(dict(data, rows=changed)), encoding="utf8")
            with self.assertRaises(ValueError):
                compare(first, production(folder, route, 3))
            for column, value in [(0, True), (0, 2), (1, 0), (1, .04), (1, None), (3, None), (4, False)]:
                rows = [row.copy() for row in data["rows"]]
                rows[1][column] = value
                export.write_text(json.dumps(dict(data, rows=rows)), encoding="utf8")
                with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                    production(folder, route, 3)

    def test_capture_keeps_the_requested_reference_and_test_in_order(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            data, log, record = capture(folder, 3)
            inputs = [r"C:\My clips\original\video.mkv", r"C:\My clips\encode\video.mkv"]
            command = log.replace("compare a b ", f'compare "{inputs[0]}" "{inputs[1]}" ')
            export = folder / "out/test.frames.json"
            data.update(reference="c:/My clips/original/video.mkv", test=inputs[1])
            export.write_text(json.dumps(data), encoding="utf8")
            scope = record["scope"]
            capture_identity(folder, scope, log=command, inputs=inputs)

            data["reference"], data["test"] = data["test"], data["reference"]
            export.write_text(json.dumps(data), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Exported reference"):
                capture_identity(folder, scope, log=command)
            swapped = log.replace("compare a b ", f'compare "{inputs[1]}" "{inputs[0]}" ')
            with self.assertRaisesRegex(ValueError, "Logged inputs"):
                capture_identity(folder, scope, log=swapped, inputs=inputs)

    def test_whole_job_and_first_pair_have_independent_clocks(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            _, _, data = capture(folder, 512)
            first = measurements(folder)
            self.assertEqual(first[1]["launch to first pair ms"], 200)
            self.assertEqual(first[1]["whole job FPS"], 256)
            self.assertEqual(first[1]["sampled peak dedicated GPU MB"], 2)
            record = folder / "measurement.json"
            scope = data["scope"]
            for invalid in (dict(gpu_samples=1), dict(start=1300000000), dict(cpu=-1), dict(rss=True),
                            dict(scope=dict(scope, frames=511)), dict(scope=dict(scope, options=[]))):
                record.write_text(json.dumps(data | invalid), encoding="utf8")
                with self.assertRaises(ValueError):
                    measurements(folder)
            for changed in (dict(host="other"), dict(period_ms=75), dict(inputs=["b" * 64] * 2)):
                record.write_text(json.dumps(dict(data, scope=scope | changed)), encoding="utf8")
                with self.assertRaises(ValueError):
                    compare(first, measurements(folder))


class RouteParity(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.exceptions = self.root / "exceptions.json"
        self.exceptions.write_text('{"exceptions":[]}', encoding="utf8")

    def facts(self, label, cases):
        path = self.root / f"{label}.json"
        path.write_text(json.dumps({"label": label, "cases": cases}), encoding="utf8")
        return path

    def check(self, first, second, expected, required=()):
        with contextlib.redirect_stdout(io.StringIO()) as report:
            result = golden["compare_parity"](first, second, None, None, self.exceptions, required)
        self.assertEqual(result, expected, report.getvalue())
        return report.getvalue()

    def run_folder(self, name, code, *videos, request=""):
        run = self.root / "run"
        case = run / name
        case.mkdir(parents=True, exist_ok=True)
        (case / "exit_code.txt").write_text(f"{code}\n", encoding="utf8")
        command = ["compare", "-m", request] if request else []
        result = {"videos": videos, "run": {"command_line": command}}
        (case / "results.json").write_text(json.dumps(result), encoding="utf8")
        return run

    def test_run_verdict_and_membership(self):
        run = self.root / "run"
        name = "structural-4k"
        execute = golden["run_cases"]
        video = {"path": "test.mkv", "metric_status": {"3ssim": {"status": "calculated"}},
                 "metrics": {"3ssim": {"score": 0.83}}}
        for clip in ("videoq_src.mp4", "videoq_4k_h265.mkv"):
            (self.root / clip).touch()

        def invoke(*attempts, synthetic=False, interrupt=False):
            replies = iter(attempts)

            def compare(args, **kwargs):
                code, short = next(replies)
                if short:
                    Path(args[args.index("--log-file") + 1]).write_text(golden["MEMORY_SHORT"], encoding="utf8")
                if not code:
                    exports = Path(args[args.index("--csv") + 1])
                    exports.mkdir()
                    video["csv"] = str(exports / "test.csv")
                    (exports / "test.csv").write_text("frame,time_s,3ssim\n0,0,0.83\n", encoding="utf8")
                    Path(args[args.index("--json") + 1]).write_text(json.dumps({"videos": [video]}), encoding="utf8")
                return subprocess.CompletedProcess(args, code, "", "")

            checks = Mock(side_effect=KeyboardInterrupt if interrupt else None, return_value="")
            with (
                patch.dict(execute.__globals__, clips_folder=lambda: self.root, has_resources=lambda _: True,
                           gpu_checks_of=checks, saved_scores=lambda _: {}),
                patch.object(subprocess, "run", side_effect=compare) as child,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                result = execute(run, Path("unused"), [name], synthetic=synthetic)
            self.assertEqual(child.call_count, len(attempts))
            return result

        self.run_folder("previous", 0, video)
        self.assertEqual(invoke((0, True), (0, False)), 0)
        with self.subTest(selection="empty"):
            self.assertEqual(invoke(synthetic=True), 2)
        with self.subTest(selection="filtered"):
            self.assertEqual(set(golden["run_facts"](run, "here")["cases"]), {name})
        self.assertTrue((run / "previous/results.json").exists())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(golden["compare_runs"](run, run, None), 0)
        # Interrupt before any previous scores are overwritten. Neither reader may use them.
        with self.assertRaises(KeyboardInterrupt):
            invoke(interrupt=True)
        self.assertTrue((run / name / "results.json").exists())
        self.check(run, run, 2)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(golden["compare_runs"](run, run, None), 2)
        for attempts in [((4, False),), ((0, True), (0, True))]:
            with self.subTest(attempts=attempts):
                self.assertEqual(invoke(*attempts), 1)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(golden["compare_runs"](run, run, None), 2)

    def test_compare_requires_evidence_even_for_identical_runs(self):
        video = {"path": "test.mkv", "metric_status": {"vmaf": {"status": "calculated"}},
                 "metrics": {"vmaf": {"score": 0}}}
        run = self.root / "run"
        run.mkdir()

        def compare(expected):
            with contextlib.redirect_stdout(io.StringIO()) as report:
                code = golden["compare_runs"](run, run, None)
            self.assertEqual(code, expected, report.getvalue())

        compare(2)  # No cases.
        for code, videos, expected in [(0, [video], 0), (1, [video], 2), (0, [video, video], 2),
                                       (0, [dict(video, metrics={})], 2), (0, [], 2)]:
            with self.subTest(code=code, videos=videos):
                self.run_folder("sample", code, *videos)
                compare(expected)
        video["metric_status"]["xpsnr"] = {"status": "saved"}
        self.run_folder("sample", 0, video)
        with self.subTest(missing="saved score"):
            compare(2)
        video["metrics"]["xpsnr"] = {"score": "inf"}
        video["csv"] = "old/location/test.csv"
        self.run_folder("sample", 0, video)
        with self.subTest(missing="CSV"):
            compare(2)
        exports = run / "sample/csv"
        exports.mkdir()
        for contents in ("frame,time_s,vmaf\n", "frame,time_s,vmaf\n0,0,\n"):
            with self.subTest(incomplete=contents):
                (exports / "test.csv").write_text(contents, encoding="utf8")
                compare(2)
        (exports / "test.csv").write_text("frame,vmaf,xpsnr\n0,0,inf\n", encoding="utf8")
        compare(0)

    def test_metric_and_saved_values_survive_metadata_and_device_noise(self):
        def result(device, score):
            metric = {"computed_on": device, "version": device, "score": score}
            return {"machine": {"gpus": [device]}, "videos": [{"metrics": {"vmaf": metric}}],
                    "settings": {str(i): device for i in range(20)}}

        first, second = self.root / "a", self.root / "b"
        for folder, value in ((first, 91), (second, 92)):
            folder.mkdir()
            saved = {"v2/pair/vmaf.npz": {"metadata": {"revision": value}, "values": {"values": [value]}}}
            (folder / "saved_scores.json").write_text(json.dumps(saved), encoding="utf8")
        a, b = result("cpu", 91), result("gpu", 92)
        groups, _ = golden["case_differences"](first, second, a, b, None)
        self.assertEqual(len(groups["scores"]), 2)
        self.assertIn("score: 91 != 92", groups["scores"][0])
        self.assertIn("values[0]", groups["scores"][1])
        self.assertIn("computed_on", " ".join(groups["devices"]))
        self.assertIn("revision", " ".join(groups["metadata"]))
        groups, _ = golden["case_differences"](first, first, a, result("gpu", 91), None)
        self.assertEqual(set(groups), {"devices", "metadata"})

    def test_identical_cpu_fallback_is_not_a_gpu_pass(self):
        name = "gpu-hdr-vmaf-beside-cpu-metrics"
        video = {"path": "test.mkv", "metric_status": {"vmaf_hdr": {"status": "calculated"}},
                 "metrics": {"vmaf_hdr": {"score": 94, "computed_on": "cpu"},
                             "psnr": {"score": 41, "computed_on": "cpu"},
                             "ssim": {"score": 0.98, "computed_on": "cpu"}}}
        for backend, expected in (("cpu", 2), ("gpu", 0)):
            video["metrics"]["vmaf_hdr"]["computed_on"] = backend
            run = self.run_folder(name, 0, video)
            with contextlib.redirect_stdout(io.StringIO()) as report:
                code = golden["compare_runs"](run, run, None)
            self.assertEqual(code, expected, report.getvalue())

    def test_gpu_scoring_and_vvc_decoding_are_independent(self):
        case = golden["gpu_cases"]()["two-vvc-on-the-gpu"]
        metrics = ["vmaf", "vmaf_neg", "ssimulacra2"]
        decoders = {"source": "vvdec", "test": "software"}
        video = {"path": "test.mkv", "metrics": {key: {"computed_on": "gpu", "score": 80} for key in metrics},
                 "decode_plan": [{"metrics": metrics, "decoders": decoders}]}
        for system, decoder, valid in (("Windows", "software", False), ("Windows", "vvdec", True),
                                       ("macOS", "software", True)):
            decoders["test"] = decoder
            error = golden["gpu_route_error"](case, {"videos": [video], "machine": {"os": system}})
            self.assertEqual(error is None, valid, error)

    def test_run_folder_against_saved_facts(self):
        video = {"path": "test.mkv", "metric_status": {"vmaf": {"status": "calculated"}},
                 "decode_plan": [{"decoders": {"source": "software", "test": "videotoolbox"}}],
                 "timings": {"passes": [{"on": "gpu", "metrics": ["vmaf"]}]}}
        run = self.run_folder("sample", 0, video)
        route = {"status": "calculated", "on": "gpu", "source decoded on": "cpu", "test decoded on": "gpu"}
        videos = {"test.mkv": {"vmaf": route}}
        for code in ("0", 0):
            with self.subTest(exit=code):
                saved = self.facts("macos apple", {"sample": {"exit": code, "videos": videos}})
                self.check(run, saved, 0, ("sample",))
        route["on"] = "cpu"
        saved = self.facts("macos apple", {"sample": {"exit": 0, "videos": videos}})
        report = self.check(run, saved, 1)
        self.assertIn("sample: test.mkv: vmaf on: gpu vs cpu", report)

    def test_only_the_deliberately_unreadable_video_may_be_empty(self):
        name = "cpu-vmaf-options-and-an-unreadable-video"
        metrics = {key: {"status": "calculated"} for key in ("vmaf", "vmaf_neg", "xpsnr")}
        scored = {"path": "test.mkv", "metric_status": metrics, "metrics": {key: {"score": 91} for key in metrics}}
        missing = {"path": r"C:\clips\missing.mkv", "error_code": "unreadable", "metric_status": None}
        saved = self.facts("first", {name: {"exit": "4", "videos": {"test.mkv": metrics, "missing.mkv": {}}}})
        run = self.run_folder(name, 4, scored, missing)
        self.check(run, saved, 0, (name,))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(golden["compare_runs"](run, run, None), 0)
        self.check(self.run_folder(name, 4, missing), saved, 2)
        self.check(self.run_folder(name, 4, scored, dict(missing, error_code="timed_out")), saved, 2)
        self.check(self.run_folder(name, 0, scored, missing), saved, 2)

    def test_refused_cvvdp_and_intel_omission(self):
        self.exceptions = Path(__file__).parent / "golden/parity_exceptions.json"
        name = "without-a-gpu"
        metrics = {key: {"status": "calculated"} for key in ("vmaf", "ssimulacra2")}
        video = {"path": "test.mkv", "metric_status": metrics, "failed_metric_codes": {"cvvdp": "no_gpu"},
                 "metrics": {key: {"score": 91} for key in metrics}}
        run = self.run_folder(name, 1, video)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(golden["compare_runs"](run, run, None), 0)
        no_cvvdp = {name: {"exit": "0", "videos": {"test.mkv": metrics}}}
        intel = self.facts("windows intel", no_cvvdp)
        self.check(run, intel, 0, (name,))
        self.check(run, self.facts("windows amd", no_cvvdp), 1)
        self.check(run, self.facts("windows amd", {name: {"exit": 1, "videos": {"test.mkv": metrics}}}), 0)
        skipped = {"path": "test.mkv", "metric_status": metrics}
        self.check(self.run_folder(name, 0, skipped, request="vmaf,ssimulacra2"), intel, 0)
        self.check(self.run_folder(name, 0, skipped, request="vmaf,ssimulacra2,cvvdp"), intel, 2)
        wrong = dict(video, failed_metric_codes={"cvvdp": "calculation_failed"})
        self.check(self.run_folder(name, 1, wrong), intel, 2)
        metrics["vmaf"]["status"] = "failed"
        self.check(self.run_folder(name, 1, video), intel, 2)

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
            with self.subTest(cases=cases, required=required):
                self.check(self.facts("first", cases[0]), self.facts("second", cases[1]), expected, required)

    def test_incomplete_results(self):
        videos = {"test": {"vmaf": {"on": "gpu"}}}
        first = self.facts("first", {"a": {"exit": "0", "videos": videos}})
        incomplete = [{"videos": videos}, {"exit": 0}, {"exit": 0, "videos": {}},
                      {"exit": 0, "videos": {"test": {}}}]
        incomplete.extend({"exit": code, "videos": videos} for code in (False, 0.0, "", None, "1", 2))
        for case in incomplete:
            with self.subTest(case=case):
                report = self.check(first, self.facts("second", {"a": case}), 2)
                self.assertIn("a (second:", report)


if __name__ == "__main__":
    unittest.main()

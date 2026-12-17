import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import batched
import bench
import quality


class TestBenchmark(unittest.TestCase):
    def test_abba(self):
        block = [{"tg512": x} for x in (1, 4, 9, 4)]
        cells = bench.summarize([block] * 4)
        self.assertAlmostEqual(cells["tg512"]["ratio"], 3)
        self.assertEqual(bench.verdict(cells, "tg512"), "pass")

    def test_confirm_control(self):
        orders = []

        def sample(block, order):
            orders.append(order)
            ratio = 0.99 if order[0] == "ref" else 1.01
            return [dict(tg=1.04, pp=ratio * (i // 2 + 1)) if arm == "fast" else dict(tg=1, pp=i // 2 + 1)
                    for i, arm in enumerate(order)]

        report = bench.compare_blocks(sample, "tg", speed_slice=True)
        self.assertEqual(orders, [("ref", "fast", "fast", "ref")] * 4 + [("fast", "ref", "ref", "fast")] * 12)
        self.assertEqual(report["initial"]["status"], "regression")
        self.assertEqual(report["repeat"]["status"], "pass")
        self.assertEqual([x["pp"] for x in report["blocks"][4]], [1, 1.01, 2.02, 2])
        self.assertAlmostEqual(report["cells"]["pp"]["ratio"], (0.99 * 1.01 ** 3) ** 0.25)
        self.assertEqual(report["status"], "pass")

    def test_confirm_once(self):
        def sample(block, order):
            rate = [0.90, 1.00, 1.00, 1.00][block] if block < 4 else 0.95
            return [dict(pp=rate if arm == "fast" else 1) for arm in order]

        report = bench.compare_blocks(sample, None, speed_slice=True)
        self.assertEqual(report["initial"]["count"], 12)
        self.assertEqual(report["repeat"]["count"], 12)
        self.assertEqual(len(report["blocks"]), 24)
        self.assertEqual(report["status"], "regression")

    def test_linked_decode_and_wall(self):
        for slow in (None, "tg1024", "wall1024"):
            def sample(block, order):
                def rate(name):
                    return 0.99 if order[0] == "ref" or name == slow else 1.01

                return [dict(wall1024=rate("wall1024"), tg1024=rate("tg1024"), pp1024=1.04) if arm == "fast"
                        else dict(wall1024=1, tg1024=1, pp1024=1) for arm in order]

            report = bench.compare_blocks(sample, "pp1024", speed_slice=True)
            self.assertEqual(report["initial"]["count"], 4)
            self.assertEqual(report["repeat"]["count"], 12)
            self.assertEqual(len(report["blocks"]), 16)
            self.assertEqual(report["status"], "regression" if slow else "pass")

    def test_no_linked_confirmation(self):
        for losses, target, speed in (
            (("tg1024", "wall4096"), None, True),
            (("pp1024", "wall1024"), None, True),
            (("tg1024", "wall1024", "pp1024"), None, True),
            (("tg1024", "wall1024"), "tg1024", True),
            (("tg1024", "wall1024"), None, False),
        ):
            def sample(block, order):
                return [dict.fromkeys(losses, 0.96 if arm == "fast" else 1) for arm in order]

            report = bench.compare_blocks(sample, target, speed_slice=speed)
            self.assertEqual(len(report["blocks"]), 4)
            self.assertNotIn("repeat", report)
            self.assertEqual(report["status"], "regression")

    def test_no_confirmation(self):
        for speed_slice, target, tg in ((False, None, 1), (True, "tg", 1), (True, None, 0.97)):
            def sample(block, order):
                return [dict(pp=0.96, tg=tg) if arm == "fast" else dict(pp=1, tg=1) for arm in order]

            report = bench.compare_blocks(sample, target, speed_slice=speed_slice)
            self.assertEqual(len(report["blocks"]), 4)
            self.assertNotIn("repeat", report)
            self.assertEqual(report["status"], "regression")

    def test_gate(self):
        target = "tg4096"
        cells = {target: dict(low=1.02, high=1.04, ratio=1.03), "pp512": dict(low=0.96, high=0.99, ratio=0.97)}
        self.assertEqual(bench.verdict(cells, target), "inconclusive")
        cells["pp512"]["high"] = 0.979
        self.assertEqual(bench.verdict(cells, target), "regression")
        cells["pp512"] = dict(low=0.994, high=1.002, ratio=0.998)
        self.assertEqual(bench.verdict(cells, "pp512"), "no gain")
        self.assertEqual(bench.verdict(cells, None), "pass")

    def test_speed_slice(self):
        target = "tg4096"
        cells = {target: dict(low=1.02, high=1.04, ratio=1.03), "pp512": dict(low=0.994, high=0.999, ratio=0.997)}
        self.assertEqual(bench.verdict(cells, target), "pass")
        self.assertEqual(bench.verdict(cells, target, speed_slice=True), "regression")
        cells["pp512"] = dict(low=0.96, high=1.01, ratio=0.985)
        self.assertEqual(bench.verdict(cells, target, speed_slice=True), "inconclusive")
        self.assertEqual(bench.verdict(cells, target, speed_slice=True, final=True), "wide interval")
        self.assertEqual(bench.verdict(cells, None, speed_slice=True, final=True), "wide interval")
        self.assertEqual(bench.verdict(cells, target, final=True), "inconclusive")
        cells[target] = dict(low=0.999, high=1.03, ratio=1.015)
        self.assertEqual(bench.verdict(cells, target, speed_slice=True, final=True), "inconclusive")
        cells[target] = dict(low=1.001, high=1.009, ratio=1.005)
        self.assertEqual(bench.verdict(cells, target, speed_slice=True, final=True), "no gain")

    def test_complete_prompt_and_generation(self):
        reply = dict(timings=dict(cache_n=0, prompt_n=2, predicted_n=5, prompt_ms=10, predicted_ms=100))
        prefill = dict(timings=dict(cache_n=0, prompt_n=2, predicted_n=1, prompt_ms=10))
        with patch.object(bench.fast_abba, "post_json", side_effect=[reply, prefill, prefill, reply, reply]):
            rates = bench.measure("", False, [1, 2], 5, False)
            self.assertEqual(rates["pp2"], 200)
            self.assertEqual(rates["tg2"], 40)
            with self.assertRaises(ValueError):
                bench.request("", False, [1, 2], 6)
            reply["timings"]["cache_n"] = 1
            with self.assertRaises(ValueError):
                bench.request("", False, [1, 2], 5)

    def test_invalid_wall_difference(self):
        with patch.object(bench, "request", side_effect=[(0.5, None), (0.3, None)]):
            with self.assertRaises(ValueError):
                bench.measure("", True, [1, 2], 5, True)

    def test_llmp_plain_decode(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bench.fast_abba, "LlmpRuntimeServer") as runtime:
            folder = Path(tmp)
            args = SimpleNamespace(runtime="llmp", artifact=folder / "model", depth=[1024], gen=97, slots=1, kv="f16")
            log = folder / "llmp-runtime.log"
            prefix = "llmp-runtime: model bench: settings context=1121 "
            good = prefix + "speculation=false (derived) draft_rows=3 (fallback) history_rows=0 (override)"
            runtime.return_value.start.return_value = "test"
            log.write_text(good)
            with bench.server(args, None, folder) as url:
                self.assertEqual(url, "test")
            self.assertEqual(runtime.call_args.kwargs["extra_toml"], "history_rows = 0")
            for text in ("", prefix + "speculation=false", prefix + "history_rows=0",
                         good.replace("history_rows=0", "history_rows=15"), good.replace("false", "true"),
                         good.replace("model bench:", "model other:"), good + "\n" + good):
                runtime.return_value.stop.reset_mock()
                log.write_text(text)
                with self.subTest(text=text), self.assertRaises(ValueError):
                    with bench.server(args, None, folder):
                        self.fail("unverified llmp settings")
                runtime.return_value.stop.assert_called_once()

    def test_cross_engine(self):
        with patch.object(bench, "request", side_effect=[(0.5, None), (0.75, None)]) as request:
            rates = bench.measure("", True, [1, 2], 5, True)
            self.assertEqual(rates["pp2"], 4)
            self.assertEqual(rates["tg2"], 16)
            self.assertNotEqual(request.call_args_list[0].args[2][0], request.call_args_list[1].args[2][0])
        details = dict(cached_tokens=1)
        usage = dict(prompt_tokens=2, completion_tokens=5, prompt_tokens_details=details)
        with patch.object(bench.fast_abba, "post_json", return_value=dict(usage=usage)):
            with self.assertRaises(ValueError):
                bench.request("", True, [1, 2], 5)
            details["cached_tokens"] = 0
            bench.request("", True, [1, 2], 5)

    def test_concurrent_requests(self):
        with patch.object(bench, "request", return_value=(1, None)) as request:
            bench.batch_time("", False, [1000, 8, 9], 5, 2)
            self.assertEqual(sorted(call.args[2] for call in request.call_args_list), [[1000, 8, 9], [1001, 8, 9]])
        with patch.object(bench, "batch_time", side_effect=[0.5, 0.75]):
            rates = bench.measure("", False, [1, 2], 5, False, 2)
            self.assertEqual(rates["pp2"], 8)
            self.assertEqual(rates["tg2"], 32)

    def test_batched_decode(self):
        rows = [dict(pp=32, tg=8, pl=n, n_kv=40*n, speed_tg=s, is_pp_shared=0, flash_attn=1,
                     n_batch=2048, n_ubatch=512, n_threads=1, n_threads_batch=1)
                for n, s in ((1, 7), (1, 10), (2, 18), (4, 25))]

        def rates(samples):
            return batched.decode_rates("device log\n" + "\n".join(map(json.dumps, samples)), 32, 8)

        self.assertEqual(rates(rows), {"tg1": 10, "tg2": 18, "tg4": 25})
        for samples in (rows[1:], rows[:-1], list(reversed(rows))):
            with self.assertRaises(ValueError):
                rates(samples)
        for change in (dict(pp=1), dict(tg=1), dict(n_kv=40), dict(speed_tg=0), dict(speed_tg=float("nan")),
                       dict(is_pp_shared=1), dict(flash_attn=0), dict(n_batch=1024), dict(n_ubatch=256),
                       dict(n_threads=4), dict(n_threads_batch=2)):
            with self.assertRaises(ValueError):
                rates([*rows[:-1], {**rows[-1], **change}])

    def test_wrong_artifact_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "m-00001-of-00002.gguf"
            first.write_bytes(b"one")
            (root / "m-00002-of-00002.gguf").write_bytes(b"two")
            sources = [dict(name=first.name, sha256=hashlib.sha256(b"one").hexdigest())]
            (root / "manifest.json").write_text(json.dumps(dict(source=sources)))
            with self.assertRaises(ValueError):
                bench.verify_source(first, root)
            sources.append(dict(name="m-00002-of-00002.gguf", sha256=hashlib.sha256(b"two").hexdigest()))
            (root / "manifest.json").write_text(json.dumps(dict(source=sources)))
            bench.verify_source(first, root)
            with self.assertRaises(ValueError):
                bench.verify_source(root / "m-00002-of-00002.gguf", root)
            transcode = dict(source=sources, transformations=[dict(kind="transcode")])
            (root / "manifest.json").write_text(json.dumps(transcode))
            with self.assertRaises(ValueError):
                bench.verify_source(first, root)

    def test_perplexity(self):
        context = "".join(f"llama_context: {k:<21} = {v}\n" for k, v in
                          (("n_seq_max", 1), ("n_ctx", 8192), ("n_ctx_seq", 8192), ("n_batch", 4096), ("n_ubatch", 2048)))
        header = "calculating perplexity over 4 chunks, n_ctx=8192, batch_size=4096, n_seq=1\n"
        output = context + header + "Final estimate: PPL = 3.1250 +/- 0.2410\n"
        self.assertEqual(quality.read_result(output, 8192, 4, 4096, 2048), (4, 3.125))
        for text in (context + header, output.replace("3.1250", "nan"), output.replace("4 chunks", "3 chunks"),
                     header + "Final estimate: PPL = 3.1250 +/- 0.2410\n", context + output,
                     output.replace("n_ubatch              = 2048", "n_ubatch              = 4096"),
                     output.replace("n_seq=1", "n_seq=2"), output.replace("n_seq_max             = 1", "n_seq_max = 2")):
            with self.assertRaises(ValueError):
                quality.read_result(text, 8192, 4, 4096, 2048)

    def run_quality(self, root, args, ppl):
        runs = []

        def run(cmd, stdout, **kwargs):
            opt = dict(zip(cmd[1::2], cmd[2::2]))
            ctx, batch, ubatch, chunks = (int(opt[k]) for k in ("-c", "-b", "-ub", "--chunks"))
            runs.append((cmd[0].parent.name, ctx, batch, ubatch, chunks))
            if cmd[0].parent.name == "broken":
                raise subprocess.CalledProcessError(1, cmd)
            if "truncated" in ppl:
                stdout.buffer.write(b'tokenizer.ggml.tokens arr[str,129280] = ["<\xef...\n')
            # llama-perplexity and llama_context limits
            seqs = max(1, batch // ctx)
            n_batch = min(batch, seqs * ctx)
            limits = dict(n_seq_max=seqs, n_ctx=seqs * ctx, n_batch=n_batch, n_ubatch=min(ubatch, n_batch))
            for k, v in limits.items():
                stdout.write(f"0.01 I llama_context: {k:<21} = {v}\n")
            stdout.write(f"calculating perplexity over {6 if chunks < 0 else chunks} chunks, n_ctx={ctx}, "
                         f"batch_size={n_batch}, n_seq={seqs}\nFinal estimate: PPL = {ppl[cmd[0].parent.name]} +/- 1\n")

        for name in ppl:
            (root / name).mkdir()
            (root / name / "llama-perplexity").touch(mode=0o755)
        out = io.StringIO()
        argv = ["--model", "m", "--corpus", "c", "--upstream", str(root / "upstream"), "--out", str(root / "out"), *args]
        with patch.object(quality.subprocess, "run", side_effect=run), contextlib.redirect_stdout(out):
            status = quality.main(argv)
        return status, out.getvalue().splitlines(), runs

    def test_quality_single(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status, lines, runs = self.run_quality(root, ["--fast", str(root / "fast"), "--attention", "--decode"],
                                                   dict(upstream=10, fast=10.01))
            self.assertEqual(status, 0)
            self.assertEqual(lines, [f"{tag}, {n} chunks: PPL 10.0000 -> 10.0100, delta NLL +0.0009995 nats/token"
                                     for tag, n in (("ctx512-ub512", 4), ("ctx8192-ub512", 1), ("ctx512-ub1", 1),
                                                    ("ctx8192-ub1", 1))])
            cases = [(512, 512, 512, 4), (8192, 512, 512, 1), (512, 512, 1, 1), (8192, 512, 1, 1)]
            self.assertEqual(runs, [(arm, *case) for case in cases for arm in ("upstream", "fast")])
            logs = sorted(p.name for p in (root / "out").iterdir())
            self.assertEqual(logs, sorted(f"ctx{c}-ub{u}-{arm}.log" for c, _, u, _ in cases for arm in ("upstream", "fast")))
            log = (root / "out" / "ctx8192-ub1-fast.log").read_text().splitlines()[0]
            self.assertTrue(log.startswith(str(root / "fast" / "llama-perplexity")) and "-b 512 -ub 1" in log)

    def test_quality_truncated_token(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            status, _, _ = self.run_quality(root, ["--fast", str(root / "truncated")], dict(upstream=10, truncated=10))
            self.assertEqual(status, 0)
            for name in ("upstream", "fast"):
                self.assertIn(b"<\xef...", (root / "out" / f"ctx512-ub512-{name}.log").read_bytes())

    def test_quality_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = ["--fast", f"a={root / 'a'}", str(root / "b"), f"c={root / 'broken'}",
                    "--full", "--attention", "--decode", "--batch", "4096", "--ubatch", "2048"]
            status, lines, runs = self.run_quality(root, args, dict(upstream=10, a=10, b=9, broken=1))
            self.assertEqual(status, 1)
            self.assertEqual(lines[:3], [f"a: {root / 'a'}", f"fast2: {root / 'b'}", f"c: {root / 'broken'}"])
            tags = ["ctx2048-b2048-ub2048", "ctx8192-b4096-ub2048", "ctx512-ub1", "ctx8192-ub1"]
            self.assertEqual([x.split(",")[0].split(":")[0] for x in lines[3:]],
                             [f"{tag} {label}" for tag in tags for label in ("a", "fast2", "c")])
            self.assertEqual(sum("FAILED" in x for x in lines), 4)
            self.assertIn("ctx2048-b2048-ub2048 fast2, 6 chunks: PPL 10.0000 -> 9.0000", lines[4])
            cases = [(2048, 2048, 2048), (8192, 4096, 2048), (512, 512, 1), (8192, 512, 1)]
            chunks = [-1, 1, 1, 1]
            self.assertEqual(runs, [(arm, *case, n if arm == "upstream" else (6 if n < 0 else n))
                                    for case, n in zip(cases, chunks) for arm in ("upstream", "a", "b", "broken")])
            self.assertTrue((root / "out" / "ctx8192-b4096-ub2048-fast2.log").exists())
            self.assertTrue((root / "out" / "ctx8192-ub1-c.log").exists())

    def test_quality_regression(self):
        for ppl, status in ((10.0101, 1), (10.01, 0)):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                result = self.run_quality(root, ["--fast", f"a={root / 'a'}", f"b={root / 'b'}"],
                                          dict(upstream=10, a=9, b=ppl))
                self.assertEqual(result[0], status)

    def test_quality_repeated_fast_and_single_row(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = ["--fast", f"a={root / 'a'}", "--fast", f"b={root / 'b'}", "--ubatch", "1", "--attention", "--decode"]
            status, _, runs = self.run_quality(root, args, dict(upstream=10, a=10.1, b=10))
            self.assertEqual(status, 1)
            cases = [(512, 4), (8192, 1), (512, 1)]
            self.assertEqual(runs, [(arm, ctx, 512, 1, n) for ctx, n in cases for arm in ("upstream", "a", "b")])
            self.assertEqual(len(list((root / "out").glob("*.log"))), 9)
            self.assertIn("--chunks 4", (root / "out" / "ctx512-prefill-ub1-a.log").read_text())
            self.assertIn("--chunks 1", (root / "out" / "ctx512-ub1-a.log").read_text())

    def test_quality_arguments(self):
        for args in (["--ubatch", "1024"], ["--batch", "1024", "--ubatch", "1024"], ["--batch", "0", "--ubatch", "0"],
                     ["--batch", "8192", "--ubatch", "4096", "--full"], ["--fast", "x={}/a", "x={}/b"],
                     ["--fast", "upstream={}/a"], ["--fast", "{}/missing"]):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                args = [x.format(root) for x in args]
                if "--fast" not in args:
                    args += ["--fast", f"{root}/a"]
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    self.run_quality(root, args, dict(upstream=10, a=10, b=10))
                self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()

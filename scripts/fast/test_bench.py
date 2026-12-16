import hashlib
import json
from pathlib import Path
import tempfile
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
        header = "calculating perplexity over 4 chunks, n_ctx=512, batch_size=512, n_seq=1\n"
        output = header + "Final estimate: PPL = 3.1250 +/- 0.2410\n"
        self.assertEqual(quality.read_result(output, 512, 4), (4, 3.125))
        for text in (header, output.replace("3.1250", "nan"), output.replace("4 chunks", "3 chunks")):
            with self.assertRaises(ValueError):
                quality.read_result(text, 512, 4)


if __name__ == "__main__":
    unittest.main()

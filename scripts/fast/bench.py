#!/usr/bin/env python3
"""Paired local CUDA server runs. Put the pinned llmp tools directory on PYTHONPATH."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import time
import uuid

try:
    fast_abba = importlib.import_module("fast_abba")
    parity_gate = importlib.import_module("parity_gate")
except ModuleNotFoundError as error:
    raise SystemExit("Set PYTHONPATH to the pinned llmp tools directory") from error


def verify_source(model, artifact):
    manifest = json.loads((artifact / "manifest.json").read_text())
    if any(t["kind"] == "transcode" for t in manifest.get("transformations", [])):
        raise ValueError(f"transcoded weights in {artifact}")
    expected = [s["sha256"] for s in manifest["source"] if s["name"].lower().endswith(".gguf")]
    paths = [model]
    match = re.fullmatch(r"(.+)-00001-of-(\d{5})\.gguf", model.name)
    if match:
        paths = [model.with_name(f"{match[1]}-{i:05}-of-{match[2]}.gguf") for i in range(1, int(match[2]) + 1)]
    actual = []
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                digest.update(chunk)
        actual.append(digest.hexdigest())
    if not actual or sorted(actual) != sorted(expected):
        raise ValueError(f"{model} does not match {artifact}")


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def build_env(bin_dir):
    # A copied build can still have the original build directory in RUNPATH.
    path = os.environ.get("LD_LIBRARY_PATH")
    return dict(os.environ, LD_LIBRARY_PATH=str(bin_dir.resolve()) + (os.pathsep + path if path else ""))


def verify_plain_decode(log):
    # llmp can copy history even when speculation is false.
    settings = [line for line in log.read_text().splitlines() if line.startswith("llmp-runtime: model bench: settings ")]
    flags = [word for line in settings for word in line.split() if word.startswith(("history_rows=", "speculation="))]
    if len(settings) != 1 or sorted(flags) != ["history_rows=0", "speculation=false"]:
        raise ValueError(f"expected llmp history_rows=0 and speculation=false in {log}, got {flags}")


@contextlib.contextmanager
def server(args, bin_dir, log_dir):
    port = free_port()
    context = max(args.depth) + args.gen
    log_dir.mkdir(parents=True, exist_ok=True)
    if bin_dir is None:
        llmp = fast_abba.LlmpRuntimeServer(runtime=args.runtime, store=args.artifact.parent, artifact=args.artifact.name,
                                          model="bench", port=port, context=context, slots=args.slots, kv_encoding=args.kv,
                                          extra_toml="history_rows = 0",
                                          runtime_env={"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]})
        try:
            url = llmp.start(log_dir)
            verify_plain_decode(log_dir / "llmp-runtime.log")
            yield url
        finally:
            llmp.stop()
        return

    url = f"http://127.0.0.1:{port}"
    cmd = [bin_dir / "llama-server", "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
           "-c", str(context * args.slots), "-np", str(args.slots), "-t", "1", "-tb", "1", "--threads-http", str(max(2, args.slots)),
           "--device", "CUDA0", "-ngl", "all", "-fa", "on", "--fit", "off",
           "--cache-ram", "0", "-ctk", args.kv, "-ctv", args.kv, "-b", str(args.batch), "-ub", str(args.ubatch)]
    if args.swa_full:
        cmd.append("--swa-full")
    with (log_dir / "server.log").open("ab") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=build_env(bin_dir))
        try:
            fast_abba._wait_http_200(url + "/health", timeout_s=300, poll_alive=lambda: proc.poll() is None, label=str(bin_dir))
            yield url
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def request(url, llmp, prompt, gen):
    start = time.monotonic()
    if llmp:
        body = dict(model="bench", prompt=prompt, max_tokens=gen, temperature=0, ignore_eos=True)
        reply = fast_abba.post_json(url, "/v1/completions", body, extra_headers={"X-Request-Id": uuid.uuid4().hex})
        usage = reply["usage"]
        if usage["prompt_tokens_details"]["cached_tokens"] != 0:
            raise ValueError(f"cached prompt: {usage}")
        counts = usage["prompt_tokens"], usage["completion_tokens"]
    else:
        body = dict(prompt=prompt, n_predict=gen, temperature=0, top_k=1, ignore_eos=True, cache_prompt=False)
        reply = fast_abba.post_json(url, "/completion", body)
        timings = reply["timings"]
        if timings["cache_n"] != 0:
            raise ValueError(f"cached prompt: {timings}")
        counts = timings["prompt_n"], timings["predicted_n"]
    if counts != (len(prompt), gen):
        raise ValueError(f"expected {len(prompt)} prompt and {gen} generated tokens, got {counts}")
    return time.monotonic() - start, reply.get("timings")


def batch_time(url, llmp, prompt, gen, slots):
    if slots == 1:
        return request(url, llmp, prompt, gen)[0]
    with ThreadPoolExecutor(max_workers=slots) as pool:
        start = time.monotonic()
        futures = [pool.submit(request, url, llmp, [prompt[0] + i, *prompt[1:]], gen) for i in range(slots)]
        for future in futures:
            future.result()
        return time.monotonic() - start


def measure(url, llmp, prompt, gen, wall, slots=1):
    # The first generated token is included in the prompt time on both engines.
    if wall or slots > 1:
        # Use distinct initial tokens for the two requests even on servers with automatic prefix reuse.
        prefill = batch_time(url, llmp, [prompt[0] + 1000, *prompt[1:]], 1, slots)
        total = batch_time(url, llmp, prompt, gen, slots)
        decode = total - prefill
    else:
        total, timings = request(url, llmp, prompt, gen)
        prefill = timings["prompt_ms"] / 1000
        decode = timings["predicted_ms"] / 1000
        # Short prefill is sensitive to CPU jitter. Average three complete evaluations per arm.
        if len(prompt) <= 1024:
            times = [prefill]
            for offset in (1000, 2000):
                _, sample = request(url, llmp, [prompt[0] + offset, *prompt[1:]], 1)
                times.append(sample["prompt_ms"] / 1000)
            prefill = statistics.mean(times)
    if not all(math.isfinite(t) and t > 0 for t in (prefill, decode, total)):
        raise ValueError(f"invalid durations: {prefill}, {decode}, {total}")
    n = len(prompt)
    return {f"pp{n}": slots * n / prefill, f"tg{n}": slots * (gen - 1) / decode, f"wall{n}": slots * (n + gen) / total}


def summarize(blocks):
    results = {}
    for cell in blocks[0][0]:
        pairs = []
        for a, b, c, d in blocks:
            pairs.append(parity_gate.BlockSample(ref=(a[cell], d[cell]), llmp=(b[cell], c[cell])))
        stats = parity_gate.evaluate_cell(name=cell, phase=cell.rstrip("0123456789"), metric="throughput", blocks=pairs)
        results[cell] = dict(ref=statistics.geometric_mean(v for pair in pairs for v in pair.ref),
                             fast=statistics.geometric_mean(v for pair in pairs for v in pair.llmp),
                             ratio=stats.ratio, low=stats.ci_low, high=stats.ci_high)
    return results


def verdict(cells, target, *, speed_slice=False, final=False):
    floor = 1.0 if speed_slice else 0.98
    if any(x["high"] < floor for x in cells.values()):
        return "regression"
    if target and cells[target]["high"] < 1.01:
        return "no gain"
    if target and (cells[target]["low"] <= 1 or cells[target]["ratio"] < 1.01):
        return "inconclusive"
    if any(x["low"] < 0.98 for x in cells.values()):
        return "wide interval" if speed_slice and final else "inconclusive"
    return "pass"


def isolated_loss(cells):
    losses = sorted(name for name, cell in cells.items() if cell["high"] < 1)
    if len(losses) != 2:
        return len(losses) == 1

    # Decode and total time come from the same generation request at this depth.
    decode, total = losses
    return re.fullmatch(r"tg[0-9]+", decode) is not None and total == "wall" + decode[2:]


def compare_blocks(sample, target, *, gate=True, speed_slice=False, initial=4):
    limit = 3 * initial if gate else initial
    blocks = []
    for block in range(limit):
        blocks.append(sample(block, ("ref", "fast", "fast", "ref")))
        if gate and len(blocks) == initial and verdict(summarize(blocks), target, speed_slice=speed_slice) != "inconclusive":
            break
    cells = summarize(blocks)
    status = verdict(cells, target, speed_slice=speed_slice, final=len(blocks) == limit) if gate else "measurement"
    report = dict(blocks=blocks, cells=cells, status=status)

    # A missed target cannot qualify through a repeat.
    if not speed_slice or status != "regression" or not isolated_loss(cells):
        return report
    if target and verdict({target: cells[target]}, target, speed_slice=True) != "pass":
        return report

    report["initial"] = dict(count=len(blocks), cells=cells, status=status)
    repeat = []
    for block in range(limit):
        fast0, ref0, ref1, fast1 = sample(block, ("fast", "ref", "ref", "fast"))
        repeat.append([ref0, fast0, fast1, ref1])
    cells = summarize(repeat)
    report["repeat"] = dict(count=len(repeat), cells=cells, status=verdict(cells, target, speed_slice=True, final=True))
    blocks.extend(repeat)
    report["cells"] = summarize(blocks)
    report["status"] = verdict(report["cells"], target, speed_slice=True, final=True)
    for part in ("initial", "repeat"):
        print(part, json.dumps(report[part]), flush=True)
    return report


def run(args, name, ref, ids):
    out = args.out / name
    builds = {"ref": ref, "fast": args.fast}
    target = args.target if name == "before" else None
    speed_slice = args.speed_slice and name == "before"
    with contextlib.ExitStack() as stack:
        current = url = None

        def sample(block, order):
            nonlocal current, url
            rows = []
            for i, arm in enumerate(order):
                llmp = builds[arm] is None
                if arm != current:
                    stack.close()
                    url = stack.enter_context(server(args, builds[arm], out / arm))
                    current = arm
                    for n in args.depth:
                        batch_time(url, llmp, [512, *ids[1 - n:]], min(args.gen, 16), args.slots)

                # Pair the same inputs within each half-block. Change the first token to defeat prefix reuse.
                row = {}
                for j, n in enumerate(args.depth):
                    k = (2 * block + i // 2) * len(args.depth) + j
                    prompt = [1000 + k * args.slots] + ids[k + 1:k + n]
                    row.update(measure(url, llmp, prompt, args.gen, ref is None, args.slots))
                rows.append(row)
            print(name, order[0], block + 1, json.dumps(rows), flush=True)
            return rows

        report = compare_blocks(sample, target, gate=args.gate, speed_slice=speed_slice, initial=args.blocks)
    (out / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for key, x in report["cells"].items():
        print(f"{name} {key}: {x['ref']:.2f} -> {x['fast']:.2f} t/s, {x['ratio']:.5f}x "
              f"[{x['low']:.5f}, {x['high']:.5f}]", flush=True)
    print(name, report["status"], flush=True)
    return report["status"] in ("measurement", "pass", "wide interval")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--fast", required=True, type=Path, help="candidate bin directory")
    parser.add_argument("--upstream", type=Path, help="unmodified bin directory")
    parser.add_argument("--before", type=Path, help="previous fast bin directory")
    parser.add_argument("--runtime", type=Path, help="llmp-runtime executable")
    parser.add_argument("--artifact", type=Path, help="matching llmp artifact directory")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--depth", nargs="+", type=int, default=[1024, 4096])
    parser.add_argument("--gen", type=int, default=97)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--slots", type=int, default=1, help="simultaneous requests per arm")
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--kv", default="f16")
    parser.add_argument("--swa-full", action="store_true")
    parser.add_argument("--gate", action="store_true", help="apply the regression gate to each comparison")
    parser.add_argument("--speed-slice", action="store_true", help="check for significant slowdowns against --before (D-020)")
    parser.add_argument("--target", help="also require a gain against --before in this cell, e.g. tg8192")
    args = parser.parse_args()
    if bool(args.runtime) != bool(args.artifact) or not (args.upstream or args.before or args.runtime):
        parser.error("provide --upstream, --before or both --runtime and --artifact")
    if min(args.depth) < 2 or len(set(args.depth)) != len(args.depth) or args.gen < 2 or args.blocks < 3:
        parser.error("use distinct depths >= 2, at least 2 output tokens and at least 3 blocks")
    if args.gate and args.blocks != 4:
        parser.error("--gate requires four initial blocks")
    if args.speed_slice and not (args.gate and args.before):
        parser.error("--speed-slice requires --gate and --before")
    if args.slots < 1 or 6 * args.blocks * len(args.depth) * args.slots > 1000:
        parser.error("use at least one slot and at most 1000 distinct prompts including repeats")
    if args.target is not None and (not args.gate or not args.before or args.target not in {f"{phase}{n}" for phase in ("pp", "tg") for n in args.depth}):
        parser.error("--target requires --gate, --before and a measured pp or tg cell")
    if args.runtime:
        args.artifact = args.artifact.resolve()
        verify_source(args.model, args.artifact)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    text = args.corpus.read_text()
    with server(args, args.fast, args.out / "tokenize") as url:
        ids = fast_abba.post_json(url, "/tokenize", {"content": text, "add_special": False})["tokens"]
    if len(ids) < max(args.depth) + 6 * args.blocks * len(args.depth):
        parser.error("corpus too short")
    meta = dict(args=vars(args), host=socket.gethostname(), corpus_sha256=hashlib.sha256(text.encode()).hexdigest(),
                tokens_sha256=fast_abba.sha256_ids(ids))
    (args.out / "run.json").write_text(json.dumps(meta, default=str, indent=2) + "\n")
    passed = True
    for name, path in (("before", args.before), ("upstream", args.upstream)):
        if path:
            passed &= run(args, name, path, ids)
    if args.runtime:
        passed &= run(args, "llmp", None, ids)
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())

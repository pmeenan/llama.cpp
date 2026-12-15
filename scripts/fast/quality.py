#!/usr/bin/env python3
"""Compare teacher-forced NLL with upstream on identical weights and tokens."""

import argparse
import math
import os
from pathlib import Path
import re
import subprocess


def read_result(output, context, chunks):
    match = re.search(r"calculating perplexity over (\d+) chunks, n_ctx=(\d+)", output)
    if not match or int(match[2]) != context or (chunks > 0 and int(match[1]) != chunks):
        raise ValueError("unexpected context or chunk count")
    n = int(match[1])
    results = re.findall(r"Final estimate: PPL = (\S+) ", output)
    if n <= 0 or len(results) != 1 or not math.isfinite(float(results[0])) or float(results[0]) < 1:
        raise ValueError("missing or invalid perplexity")
    return n, float(results[0])


def evaluate(args, bin_dir, context, chunks, ubatch, log):
    cmd = [bin_dir / "llama-perplexity", "-m", args.model, "-f", args.corpus, "--device", "CUDA0", "-ngl", "all",
           "-fa", "on", "--fit", "off", "-ctk", args.kv, "-ctv", args.kv, "-c", str(context),
           "-b", "512", "-ub", str(ubatch), "--chunks", str(chunks)]
    if args.swa_full:
        cmd.append("--swa-full")
    path = os.environ.get("LD_LIBRARY_PATH")
    env = dict(os.environ, LD_LIBRARY_PATH=str(bin_dir.resolve()) + (os.pathsep + path if path else ""))
    with log.open("w") as out:
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True, env=env)
    return read_result(log.read_text(), context, chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--fast", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--kv", default="f16")
    parser.add_argument("--swa-full", action="store_true")
    parser.add_argument("--attention", action="store_true", help="also check long contexts")
    parser.add_argument("--decode", action="store_true", help="also force single-row execution")
    parser.add_argument("--full", action="store_true", help="score the entire corpus in 2048-token chunks")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    cases = [(2048, -1, 512)] if args.full else [(512, 4, 512)]
    if args.attention:
        cases.append((8192, 1, 512))
    if args.decode:
        cases.append((512, 1, 1))
        if args.attention:
            cases.append((8192, 1, 1))
    failed = False
    for context, chunks, ubatch in cases:
        tag = f"ctx{context}-ub{ubatch}"
        n, ref = evaluate(args, args.upstream, context, chunks, ubatch, args.out / f"{tag}-upstream.log")
        _, fast = evaluate(args, args.fast, context, n, ubatch, args.out / f"{tag}-fast.log")
        delta = math.log(fast / ref)
        print(f"{tag}, {n} chunks: PPL {ref:.4f} -> {fast:.4f}, delta NLL {delta:+.7f} nats/token", flush=True)
        failed |= delta > 0.001
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Compare teacher-forced NLL with upstream on identical weights and tokens."""

import argparse
import math
import os
from pathlib import Path
import re
import shlex
import subprocess


def read_result(output, context, chunks, batch, ubatch):
    match = re.search(r"calculating perplexity over (\d+) chunks, n_ctx=(\d+), batch_size=(\d+), n_seq=(\d+)", output)
    if not match or int(match[2]) != context or (chunks > 0 and int(match[1]) != chunks):
        raise ValueError("unexpected context or chunk count")
    # llama-perplexity runs batch / context sequences at once and llama_context clamps the microbatch to the batch
    expected = dict(n_seq_max=1, n_ctx=context, n_batch=batch, n_ubatch=ubatch)
    actual = {k: re.findall(rf"llama_context: {k} +=\s*(\d+)$", output, re.M) for k in expected}
    if int(match[3]) != batch or int(match[4]) != 1 or any(actual[k] != [str(v)] for k, v in expected.items()):
        raise ValueError("unexpected batch, microbatch or sequence count")
    n = int(match[1])
    results = re.findall(r"Final estimate: PPL = (\S+) ", output)
    if n <= 0 or len(results) != 1 or not math.isfinite(float(results[0])) or float(results[0]) < 1:
        raise ValueError("missing or invalid perplexity")
    return n, float(results[0])


def evaluate(args, bin_dir, context, chunks, batch, ubatch, log):
    cmd = [bin_dir / "llama-perplexity", "-m", args.model, "-f", args.corpus, "--device", "CUDA0", "-ngl", "all",
           "-fa", "on", "--fit", "off", "-ctk", args.kv, "-ctv", args.kv, "-c", str(context),
           "-b", str(batch), "-ub", str(ubatch), "--chunks", str(chunks), "-lv", "4"]
    if args.swa_full:
        cmd.append("--swa-full")
    path = os.environ.get("LD_LIBRARY_PATH")
    env = dict(os.environ, LD_LIBRARY_PATH=str(bin_dir.resolve()) + (os.pathsep + path if path else ""))
    with log.open("w") as out:
        out.write(shlex.join(map(str, cmd)) + "\n")
        out.flush()
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT, check=True, env=env)
    # The model loader can truncate a token preview in the middle of a UTF-8 character
    return read_result(log.read_text(encoding="utf-8", errors="replace"), context, chunks, batch, ubatch)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path)
    parser.add_argument("--fast", required=True, action="extend", nargs="+", metavar="[LABEL=]DIR",
                        help="one or more candidate binary directories, each compared with one upstream run per case")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--kv", default="f16")
    parser.add_argument("--swa-full", action="store_true")
    parser.add_argument("--attention", action="store_true", help="also check long contexts")
    parser.add_argument("--decode", action="store_true", help="also force single-row execution")
    parser.add_argument("--full", action="store_true", help="score the entire corpus in 2048-token chunks")
    parser.add_argument("--batch", type=int, default=512, help="prefill batch, limited to each context")
    parser.add_argument("--ubatch", type=int, default=512, help="prefill microbatch, limited to each context")
    args = parser.parse_args(argv)

    prefill = [(2048, -1)] if args.full else [(512, 4)]
    if args.attention:
        prefill.append((8192, 1))
    if not 1 <= args.ubatch <= args.batch <= max(c for c, _ in prefill):
        parser.error("need 1 <= --ubatch <= --batch <= the largest prefill context")
    cases = [(c, n, min(args.batch, c), min(args.ubatch, c)) for c, n in prefill]
    if args.decode:
        cases.append((512, 1, 512, 1))
        if args.attention and (8192, 1, 512, 1) not in cases:
            cases.append((8192, 1, 512, 1))

    fast = {}
    for value in args.fast:
        named = re.fullmatch(r"([\w.-]+)=(.+)", value)
        label = named[1] if named else "fast" if len(args.fast) == 1 else f"fast{len(fast) + 1}"
        if label in fast or label == "upstream":
            parser.error(f"duplicate or reserved label {label}")
        fast[label] = Path(named[2] if named else value)
    for bin_dir in [args.upstream, *fast.values()]:
        if not os.access(bin_dir / "llama-perplexity", os.X_OK):
            parser.error(f"no llama-perplexity in {bin_dir}")
    args.out.mkdir(parents=True)
    if len(fast) > 1:
        for label, bin_dir in fast.items():
            print(f"{label}: {bin_dir}", flush=True)

    failed = False
    for context, chunks, batch, ubatch in cases:
        tag = f"ctx{context}-ub{ubatch}" if batch == 512 else f"ctx{context}-b{batch}-ub{ubatch}"
        if batch == 512 and ubatch == 1 and chunks != 1:
            tag = f"ctx{context}-prefill-ub1"
        n, ref = evaluate(args, args.upstream, context, chunks, batch, ubatch, args.out / f"{tag}-upstream.log")
        for label, bin_dir in fast.items():
            name = tag if list(fast) == ["fast"] else f"{tag} {label}"
            log = args.out / f"{tag}-{label}.log"
            try:
                _, result = evaluate(args, bin_dir, context, n, batch, ubatch, log)
            except (subprocess.CalledProcessError, ValueError) as e:
                print(f"{name}: FAILED ({e}), see {log}", flush=True)
                failed = True
                continue
            delta = math.log(result / ref)
            print(f"{name}, {n} chunks: PPL {ref:.4f} -> {result:.4f}, delta NLL {delta:+.7f} nats/token", flush=True)
            failed |= delta > 0.001
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())

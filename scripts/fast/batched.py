"""Compare decode with exactly 1, 2 and 4 independent sequences per step."""

import argparse
import json
import math
from pathlib import Path
import socket
import subprocess

import bench


def decode_rates(output, depth, gen):
    rows = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    # Repeat C1 after warming the first full prompt and generation.
    if [row["pl"] for row in rows] != [1, 1, 2, 4]:
        raise ValueError("expected warmup followed by C1, C2, C4")
    for row in rows:
        if (row["pp"], row["tg"], row["is_pp_shared"], row["flash_attn"]) != (depth, gen, 0, 1):
            raise ValueError("unexpected batched-bench options")
        if (row["n_batch"], row["n_ubatch"], row["n_threads"], row["n_threads_batch"]) != (2048, 512, 1, 1):
            raise ValueError("unexpected batched-bench batch or thread count")
        if row["n_kv"] != row["pl"] * (depth + gen) or not math.isfinite(row["speed_tg"]) or row["speed_tg"] <= 0:
            raise ValueError("invalid batched-bench result")
    return {f"tg{row['pl']}": row["speed_tg"] for row in rows[1:]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--fast", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=4096)
    parser.add_argument("--gen", type=int, default=128)
    parser.add_argument("--kv", default="f16")
    parser.add_argument("--swa-full", action="store_true")
    parser.add_argument("--speed-slice", action="store_true", help="check for significant slowdowns against --before (D-020)")
    parser.add_argument("--target", choices=["tg1", "tg2", "tg4"], help="also require a gain at this concurrency")
    args = parser.parse_args()
    if args.depth < 1 or args.gen < 1:
        parser.error("depth and gen must be positive")
    args.out.mkdir(parents=True)
    ctx = 4 * (args.depth + args.gen)
    blocks = []
    for block in range(12):
        samples = []
        for pos, path in enumerate((args.before, args.fast, args.fast, args.before)):
            cmd = [path / "llama-batched-bench", "-m", args.model, "-c", str(ctx), "-t", "1", "-tb", "1",
                   "--device", "CUDA0", "-ngl", "all", "-fa", "on", "--fit", "off", "-b", "2048", "-ub", "512",
                   "-ctk", args.kv, "-ctv", args.kv, "-npp", str(args.depth), "-ntg", str(args.gen),
                   "-npl", "1,1,2,4", "--output-format", "jsonl"]
            if args.swa_full:
                cmd.append("--swa-full")
            log = args.out / f"{block}-{pos}.log"
            with log.open("w") as out:
                subprocess.run(cmd, env=bench.build_env(path), stdout=out, stderr=subprocess.STDOUT, check=True)
            samples.append(decode_rates(log.read_text(), args.depth, args.gen))
        blocks.append(samples)
        print(block + 1, samples, flush=True)
        if len(blocks) in (4, 12):
            cells = bench.summarize(blocks)
            status = bench.verdict(cells, args.target, speed_slice=args.speed_slice, final=len(blocks) == 12)
            if status != "inconclusive" or len(blocks) == 12:
                break
    report = dict(args=vars(args), host=socket.gethostname(), blocks=blocks, cells=cells, status=status)
    (args.out / "results.json").write_text(json.dumps(report, default=str, indent=2, allow_nan=False) + "\n")
    for name, cell in cells.items():
        slots = int(name[2:])
        a, b = cell["ref"], cell["fast"]
        print(f"C{slots} {a:.2f} -> {b:.2f} t/s, {a/slots:.2f} -> {b/slots:.2f} per sequence, "
              f"{cell['ratio']:.5f}x [{cell['low']:.5f}, {cell['high']:.5f}]")
    print(status)
    return int(status not in ("pass", "wide interval"))


if __name__ == "__main__":
    raise SystemExit(main())

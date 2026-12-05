"""Measure generation speed under different engine settings.

usage: python scripts/benchmark.py [--model gpt2] [-n 32] [--runs 3]

Runs ./build/gpt2 on the same prompt in three setups:
  1. no KV cache, 1 core     (Phase 1)
  2. KV cache, 1 core        (the KV cache alone)
  3. KV cache, all cores     (KV cache + OpenMP)
Prints a Markdown table you can paste into the README, and saves it to
results/benchmark_<model>.md.

Each setup runs --runs times and reports the median, because one run can be
slowed by whatever else your laptop is doing.
"""
import argparse
import os
import platform
import re
import statistics
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPT = "The best thing about Texas A&M is"
DECODE_RE = re.compile(r"generated (\d+) tokens in ([\d.]+)s \(([\d.]+) ms/token, ([\d.]+) tokens/s\)")
PROMPT_RE = re.compile(r"prompt: (\d+) tokens in (\d+) ms")


def run(model, ids, n, threads, cache):
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    models = os.path.join(ROOT, "models")
    cmd = [os.path.join(ROOT, "build", "gpt2"),
           "-m", os.path.join(models, model + ".bin"),
           "-i", " ".join(map(str, ids)), "-n", str(n)]
    if not cache:
        cmd.append("--no-cache")
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    m = DECODE_RE.search(res.stderr)
    if res.returncode != 0 or not m:
        raise SystemExit(f"run failed:\n{res.stderr}")
    return float(m.group(4)), res.stdout.split()[len(ids):]  # tokens/s, generated ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("-n", type=int, default=32, help="tokens to generate per run")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    import tiktoken
    ids = tiktoken.get_encoding("gpt2").encode(PROMPT)
    cores = os.cpu_count() or 1
    setups = [("no KV cache", 1, False), ("KV cache", 1, True),
              (f"KV cache + {cores} threads", cores, True)]

    results, outputs = [], []
    for name, threads, cache in setups:
        speeds = []
        for r in range(args.runs):
            print(f"  {name}: run {r + 1}/{args.runs}...", flush=True)
            tps, out = run(args.model, ids, args.n, threads, cache)
            speeds.append(tps)
        outputs.append(out)
        results.append((name, statistics.median(speeds)))

    # Every setup does greedy decoding of the same prompt, so they must
    # produce the identical tokens. If not, an optimization broke something.
    same = all(o == outputs[0] for o in outputs)

    base = results[0][1]
    lines = [f"Model: `{args.model}` · {args.n} generated tokens · median of {args.runs} runs · "
             f"{platform.machine()} {platform.system()}, {cores} cores", "",
             "| Setup | tokens/s | speedup |", "|---|---:|---:|"]
    for name, tps in results:
        lines.append(f"| {name} | {tps:.2f} | {tps / base:.1f}× |")
    lines += ["", f"Identical output across all setups: {'yes' if same else 'NO — investigate'}"]
    table = "\n".join(lines)
    print("\n" + table)

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    path = os.path.join(ROOT, "results", f"benchmark_{args.model}.md")
    with open(path, "w") as f:
        f.write(table + "\n")
    print(f"\nsaved to {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()

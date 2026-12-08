"""Benchmark speculative decoding: GPT-2 small drafts, a bigger GPT-2 checks.

usage: python scripts/bench_speculative.py [--target gpt2-xl] [--draft gpt2]
                                           [-n 64] [--k-max 7] [--gpu]

Encodes a few varied prompts with tiktoken, runs ./build/bench_speculative,
prints its Markdown table and saves it to results/speculative_<target>.md.
"""
import argparse
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Deliberately different kinds of text: acceptance rates depend a lot on how
# predictable the text is.
PROMPTS = [
    "The best thing about Texas A&M is",
    "In 1969, Neil Armstrong became the first person to",
    "def fibonacci(n):\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n",
    "The stock market fell sharply on Monday after",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="gpt2-xl")
    ap.add_argument("--draft", default="gpt2")
    ap.add_argument("-n", type=int, default=64, help="tokens per prompt")
    ap.add_argument("--k-max", type=int, default=7)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--rep-penalty", type=float, default=1.0, help="1 = off; 1.2 typical")
    ap.add_argument("--no-repeat", type=int, default=0, help="0 = off; 3 typical")
    args = ap.parse_args()

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    models = os.path.join(ROOT, "models")
    cmd = [os.path.join(ROOT, "build", "bench_speculative"),
           "--target", os.path.join(models, args.target + ".bin"),
           "--draft", os.path.join(models, args.draft + ".bin"),
           "-n", str(args.n), "--k-max", str(args.k_max)]
    if args.gpu:
        cmd.append("--gpu")
    cmd += ["--rep-penalty", str(args.rep_penalty), "--no-repeat", str(args.no_repeat)]
    for p in PROMPTS:
        cmd += ["-i", " ".join(map(str, enc.encode(p)))]

    print("loading models and running (GPT-2 XL takes a minute to load)...", flush=True)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"benchmark failed:\n{res.stderr}")
    table = res.stdout.replace(os.path.join(ROOT, "models") + os.sep, "")
    print(table)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    suffix = "_norepeat" if args.rep_penalty != 1.0 or args.no_repeat else ""
    path = os.path.join(ROOT, "results", f"speculative_{args.target}{suffix}.md")
    with open(path, "w") as f:
        f.write(table)
    print(f"saved to {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()

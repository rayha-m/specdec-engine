"""Type a prompt, get text back from the C++ engine.

usage: python scripts/generate.py "The best thing about Texas A&M is" [-n 40] [-t 0.8]
Turns the prompt into token ids with tiktoken, then runs ./build/gpt2.
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("-n", type=int, default=30, help="tokens to generate")
    ap.add_argument("-t", type=float, default=0.0, help="temperature (0 = greedy)")
    args = ap.parse_args()

    import tiktoken
    ids = tiktoken.get_encoding("gpt2").encode(args.prompt)
    models = os.path.join(ROOT, "models")
    cmd = [os.path.join(ROOT, "build", "gpt2"),
           "-m", os.path.join(models, args.model + ".bin"),
           "-k", os.path.join(models, args.model + "_tokenizer.bin"),
           "-i", " ".join(map(str, ids)), "-n", str(args.n), "-t", str(args.t)]
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()

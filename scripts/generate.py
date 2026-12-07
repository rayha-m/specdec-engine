"""Type a prompt, get text back from the C++ engine.

usage: python scripts/generate.py "The best thing about Texas A&M is" [-n 40] [-t 0.8] [--gpu]
       python scripts/generate.py "..." --model gpt2-xl --draft gpt2 --k 4 --gpu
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
    ap.add_argument("--gpu", action="store_true", help="run on the NVIDIA GPU")
    ap.add_argument("--draft", help="draft model for speculative decoding, e.g. gpt2")
    ap.add_argument("--k", type=int, default=4, help="guesses per round (with --draft)")
    args = ap.parse_args()

    import tiktoken
    ids = tiktoken.get_encoding("gpt2").encode(args.prompt)
    models = os.path.join(ROOT, "models")
    cmd = [os.path.join(ROOT, "build", "gpt2"),
           "-m", os.path.join(models, args.model + ".bin"),
           "-k", os.path.join(models, args.model + "_tokenizer.bin"),
           "-i", " ".join(map(str, ids)), "-n", str(args.n), "-t", str(args.t)]
    if args.gpu:
        cmd.append("--gpu")
    if args.draft:
        cmd += ["--draft", os.path.join(models, args.draft + ".bin"), "--k", str(args.k)]
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()

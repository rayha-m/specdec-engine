"""Make tiny random GPT-2 models (a few thousand weights) for fast tests.

The real GPT-2 is 500 MB, too big for quick tests and CI. Tiny models with the
same architecture catch the same bugs in a fraction of a second.

usage: python scripts/make_tiny_model.py OUT_DIR
writes:
  OUT_DIR/tiny.bin        a tiny "target" model
  OUT_DIR/tiny_ref.bin    NumPy's output for it (the reference)
  OUT_DIR/tiny_draft.bin  a noisy copy of tiny.bin: it agrees with the target
                          only some of the time, like a real draft model, so
                          speculative-decoding tests see both accepted and
                          rejected guesses
"""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt2_format import LAYER_ORDER, layer_shapes, write_model, write_ref  # noqa: E402
from reference_numpy import forward  # noqa: E402

CFG = dict(max_seq_len=64, vocab_size=97, n_layer=2, n_head=4, n_embd=32)


def random_model(rng):
    C = CFG["n_embd"]

    def rand(shape, scale=0.2):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    p = {"wte": rand((CFG["vocab_size"], C)), "wpe": rand((CFG["max_seq_len"], C)),
         "lnf_w": 1 + rand((C,), 0.1), "lnf_b": rand((C,), 0.1), "layers": []}
    for _ in range(CFG["n_layer"]):
        L = {}
        for name, shape in layer_shapes(C).items():
            # layernorm scales start near 1, like a real model; the rest is noise
            L[name] = 1 + rand(shape, 0.1) if name in ("ln1_w", "ln2_w") else rand(shape)
        p["layers"].append({n: L[n] for n in LAYER_ORDER})
    return p


def noisy_copy(p, rng, scale):
    q = copy.deepcopy(p)
    noise = lambda a: (a + rng.standard_normal(a.shape) * scale).astype(np.float32)
    for key in ("wte", "wpe", "lnf_w", "lnf_b"):
        q[key] = noise(q[key])
    for L in q["layers"]:
        for name in L:
            L[name] = noise(L[name])
    return q


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    p = random_model(rng)
    tokens = [int(t) for t in rng.integers(0, CFG["vocab_size"], size=11)]
    write_model(os.path.join(out_dir, "tiny.bin"), CFG, p)
    write_ref(os.path.join(out_dir, "tiny_ref.bin"), tokens, forward(CFG, p, tokens))
    write_model(os.path.join(out_dir, "tiny_draft.bin"), CFG, noisy_copy(p, rng, 0.03))
    print(f"wrote tiny target, reference and draft to {out_dir}/")


if __name__ == "__main__":
    main()

"""Make a tiny random GPT-2 (a few thousand weights) plus its expected output.

The real GPT-2 is 500 MB, too big for quick tests and CI. A tiny model with the
same architecture catches the same bugs in a fraction of a second.

usage: python scripts/make_tiny_model.py OUT_DIR
writes OUT_DIR/tiny.bin and OUT_DIR/tiny_ref.bin
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt2_format import LAYER_ORDER, layer_shapes, write_model, write_ref  # noqa: E402
from reference_numpy import forward  # noqa: E402


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "tiny"
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    cfg = dict(max_seq_len=16, vocab_size=97, n_layer=2, n_head=4, n_embd=32)
    C = cfg["n_embd"]

    def rand(shape, scale=0.2):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    p = {"wte": rand((cfg["vocab_size"], C)), "wpe": rand((cfg["max_seq_len"], C)),
         "lnf_w": 1 + rand((C,), 0.1), "lnf_b": rand((C,), 0.1), "layers": []}
    for _ in range(cfg["n_layer"]):
        L = {}
        for name, shape in layer_shapes(C).items():
            # layernorm scales start near 1, like a real model; the rest is noise
            L[name] = 1 + rand(shape, 0.1) if name in ("ln1_w", "ln2_w") else rand(shape)
        p["layers"].append({n: L[n] for n in LAYER_ORDER})

    tokens = [int(t) for t in rng.integers(0, cfg["vocab_size"], size=11)]
    logits = forward(cfg, p, tokens)

    write_model(os.path.join(out_dir, "tiny.bin"), cfg, p)
    write_ref(os.path.join(out_dir, "tiny_ref.bin"), tokens, logits)
    print(f"wrote tiny model + reference to {out_dir}/")


if __name__ == "__main__":
    main()

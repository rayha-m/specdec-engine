"""Download a real GPT-2 from HuggingFace and convert it for the C++ engine.

Run this on your Mac or in Google Colab (it needs internet + PyTorch):
    pip install torch transformers tiktoken numpy
    python scripts/export_gpt2.py                 # GPT-2 small, 124M
    python scripts/export_gpt2.py --model gpt2-xl # GPT-2 XL, 1.5B (Phase 4)
    python scripts/export_gpt2.py --model distilgpt2  # 82M, a fast draft for CPU demos

Writes to models/:
    <name>.bin            the weights
    <name>_tokenizer.bin  token id -> text table
    <name>_ref.bin        HuggingFace's own logits for a test prompt; the
                          C++ test checks that our engine matches these
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt2_format import write_model, write_ref, write_tokenizer  # noqa: E402

TEST_PROMPT = "Hello, my name is Rayha and I study computer science at"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2",
                    choices=["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl", "distilgpt2"])
    ap.add_argument("--out", default="models")
    args = ap.parse_args()

    import tiktoken
    import torch
    from transformers import GPT2LMHeadModel

    os.makedirs(args.out, exist_ok=True)
    print(f"downloading {args.model} from HuggingFace...")
    # low_cpu_mem_usage avoids holding two copies of the weights while loading
    # (matters for gpt2-xl: 6 GB, on a Colab machine with ~12 GB of RAM).
    model = GPT2LMHeadModel.from_pretrained(args.model, low_cpu_mem_usage=True).eval()
    # .numpy() on a float32 CPU tensor shares its memory, so this makes no copy.
    sd = {k: v.detach().float().numpy() for k, v in model.state_dict().items()}
    hc = model.config
    cfg = dict(max_seq_len=hc.n_positions, vocab_size=hc.vocab_size,
               n_layer=hc.n_layer, n_head=hc.n_head, n_embd=hc.n_embd)

    # HuggingFace's GPT-2 stores its linear layers as [in, out] ("Conv1D"),
    # which is exactly the layout our C++ matmul expects, so no transposes.
    pre = "transformer."
    p = {"wte": sd[pre + "wte.weight"], "wpe": sd[pre + "wpe.weight"],
         "lnf_w": sd[pre + "ln_f.weight"], "lnf_b": sd[pre + "ln_f.bias"], "layers": []}
    for i in range(cfg["n_layer"]):
        h = f"{pre}h.{i}."
        p["layers"].append({
            "ln1_w": sd[h + "ln_1.weight"], "ln1_b": sd[h + "ln_1.bias"],
            "attn_w": sd[h + "attn.c_attn.weight"], "attn_b": sd[h + "attn.c_attn.bias"],
            "proj_w": sd[h + "attn.c_proj.weight"], "proj_b": sd[h + "attn.c_proj.bias"],
            "ln2_w": sd[h + "ln_2.weight"], "ln2_b": sd[h + "ln_2.bias"],
            "fc_w": sd[h + "mlp.c_fc.weight"], "fc_b": sd[h + "mlp.c_fc.bias"],
            "fcproj_w": sd[h + "mlp.c_proj.weight"], "fcproj_b": sd[h + "mlp.c_proj.bias"],
        })
    base = os.path.join(args.out, args.model)
    write_model(base + ".bin", cfg, p)
    print(f"wrote {base}.bin ({os.path.getsize(base + '.bin') / 1e6:.0f} MB)")

    enc = tiktoken.get_encoding("gpt2")
    write_tokenizer(base + "_tokenizer.bin",
                    [enc.decode_single_token_bytes(i) for i in range(enc.n_vocab)])
    print(f"wrote {base}_tokenizer.bin")

    tokens = enc.encode(TEST_PROMPT)
    with torch.no_grad():
        logits = model(torch.tensor([tokens])).logits[0].float().numpy()
    write_ref(base + "_ref.bin", tokens, logits)
    print(f"wrote {base}_ref.bin ({len(tokens)} tokens of reference output)")


if __name__ == "__main__":
    main()

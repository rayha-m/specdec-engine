"""Read/write the binary files the C++ engine uses.

Model file  : 256 x int32 header, then all weights as float32 (order below).
Ref file    : int32 magic, T, V, then T int32 token ids, then T*V float32 logits.
Tokenizer   : int32 magic, vocab size, then per token uint32 length + bytes.

Keep PARAM_ORDER in sync with GPT2::GPT2 in src/gpt2.cpp.
"""
import struct

import numpy as np

MODEL_MAGIC, MODEL_VERSION = 0x47505432, 1
REF_MAGIC = 0x52454631  # "REF1"
TOK_MAGIC = 0x544F4B31  # "TOK1"

LAYER_ORDER = ["ln1_w", "ln1_b", "attn_w", "attn_b", "proj_w", "proj_b",
               "ln2_w", "ln2_b", "fc_w", "fc_b", "fcproj_w", "fcproj_b"]


def layer_shapes(C):
    return {"ln1_w": (C,), "ln1_b": (C,), "attn_w": (C, 3 * C), "attn_b": (3 * C,),
            "proj_w": (C, C), "proj_b": (C,), "ln2_w": (C,), "ln2_b": (C,),
            "fc_w": (C, 4 * C), "fc_b": (4 * C,), "fcproj_w": (4 * C, C), "fcproj_b": (C,)}


def write_model(path, cfg, p):
    """cfg: dict(max_seq_len, vocab_size, n_layer, n_head, n_embd).
    p: dict with 'wte', 'wpe', 'lnf_w', 'lnf_b', and 'layers' (list of dicts)."""
    C = cfg["n_embd"]
    header = np.zeros(256, dtype=np.int32)
    header[:7] = [MODEL_MAGIC, MODEL_VERSION, cfg["max_seq_len"], cfg["vocab_size"],
                  cfg["n_layer"], cfg["n_head"], C]
    shapes = layer_shapes(C)
    with open(path, "wb") as f:
        f.write(header.tobytes())

        def put(arr, shape):
            arr = np.ascontiguousarray(arr, dtype=np.float32)
            assert arr.shape == shape, f"expected {shape}, got {arr.shape}"
            f.write(arr.tobytes())

        put(p["wte"], (cfg["vocab_size"], C))
        put(p["wpe"], (cfg["max_seq_len"], C))
        assert len(p["layers"]) == cfg["n_layer"]
        for L in p["layers"]:
            for name in LAYER_ORDER:
                put(L[name], shapes[name])
        put(p["lnf_w"], (C,))
        put(p["lnf_b"], (C,))


def read_model(path):
    raw = open(path, "rb").read()
    header = np.frombuffer(raw[:1024], dtype=np.int32)
    assert header[0] == MODEL_MAGIC and header[1] == MODEL_VERSION, "bad model file"
    cfg = dict(zip(["max_seq_len", "vocab_size", "n_layer", "n_head", "n_embd"],
                   map(int, header[2:7])))
    data = np.frombuffer(raw[1024:], dtype=np.float32)
    pos = 0

    def take(shape):
        nonlocal pos
        n = int(np.prod(shape))
        out = data[pos:pos + n].reshape(shape)
        pos += n
        return out

    C = cfg["n_embd"]
    shapes = layer_shapes(C)
    p = {"wte": take((cfg["vocab_size"], C)), "wpe": take((cfg["max_seq_len"], C))}
    p["layers"] = [{n: take(shapes[n]) for n in LAYER_ORDER} for _ in range(cfg["n_layer"])]
    p["lnf_w"], p["lnf_b"] = take((C,)), take((C,))
    assert pos == data.size, "model file has extra data"
    return cfg, p


def write_ref(path, tokens, logits):
    logits = np.ascontiguousarray(logits, dtype=np.float32)
    T, V = logits.shape
    assert len(tokens) == T
    with open(path, "wb") as f:
        f.write(struct.pack("<iii", REF_MAGIC, T, V))
        f.write(np.asarray(tokens, dtype=np.int32).tobytes())
        f.write(logits.tobytes())


def write_tokenizer(path, pieces):
    """pieces: list of bytes, one per token id."""
    with open(path, "wb") as f:
        f.write(struct.pack("<ii", TOK_MAGIC, len(pieces)))
        for b in pieces:
            f.write(struct.pack("<I", len(b)))
            f.write(b)

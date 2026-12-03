"""A second, independent GPT-2 forward pass written in NumPy (float64).

It exists only to check the C++ engine: same math, different language,
different code. If both agree, the C++ is very likely right.
"""
import numpy as np


def layernorm(x, w, b, eps=1e-5):
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def gelu(x):
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def attention(qkv, n_head):
    T, C3 = qkv.shape
    C = C3 // 3
    hs = C // n_head
    q, k, v = np.split(qkv, 3, axis=-1)
    # [T, C] -> [n_head, T, hs]
    q, k, v = (a.reshape(T, n_head, hs).transpose(1, 0, 2) for a in (q, k, v))
    scores = q @ k.transpose(0, 2, 1) / np.sqrt(hs)
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)  # True = future token
    scores = np.where(mask, -np.inf, scores)
    out = softmax(scores) @ v
    return out.transpose(1, 0, 2).reshape(T, C)


def forward(cfg, p, tokens):
    f = lambda a: np.asarray(a, dtype=np.float64)
    T = len(tokens)
    x = f(p["wte"])[tokens] + f(p["wpe"])[:T]
    for L in p["layers"]:
        L = {k: f(v) for k, v in L.items()}
        h = layernorm(x, L["ln1_w"], L["ln1_b"])
        a = attention(h @ L["attn_w"] + L["attn_b"], cfg["n_head"])
        x = x + a @ L["proj_w"] + L["proj_b"]
        h = layernorm(x, L["ln2_w"], L["ln2_b"])
        x = x + gelu(h @ L["fc_w"] + L["fc_b"]) @ L["fcproj_w"] + L["fcproj_b"]
    x = layernorm(x, f(p["lnf_w"]), f(p["lnf_b"]))
    return x @ f(p["wte"]).T  # [T, V]

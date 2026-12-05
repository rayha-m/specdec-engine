# specdec-engine

A GPT-2 inference engine written from scratch in C++, with no ML libraries.
It is the first stage of a speculative-decoding engine with custom CUDA kernels.

**Status: Phase 2 of 6, KV-cached CPU inference verified against HuggingFace.**

| Phase | What | Status |
|---|---|---|
| 1 | GPT-2 forward pass in C++ (CPU), tested against a reference | ✅ |
| 2 | KV cache with rollback, multi-core CPU, benchmarks | ✅ |
| 3 | CUDA kernels (matmul, softmax, layernorm, fused attention) | next |
| 4 | Speculative decoding: GPT-2 small drafts, GPT-2 XL verifies | |
| 5 | FastAPI streaming server, Docker | |
| 6 | TypeScript/React playground showing accepted/rejected drafts live | |

## How it works

```
token ids ─► embeddings (token + position)
          ─► 12 × [ layernorm → attention → +residual → layernorm → MLP → +residual ]
          ─► final layernorm ─► logits (a score for each of the 50,257 possible next tokens)
```

- `src/ops.cpp`: the math (matmul, layernorm, softmax, GELU, causal attention)
- `src/gpt2.cpp`: loads weights and chains the ops into the model
- `src/main.cpp`: command-line text generation
- `scripts/export_gpt2.py`: converts HuggingFace's GPT-2 into our binary format
- `scripts/reference_numpy.py`: a second implementation, in NumPy, used only for testing

## KV cache

Without a cache, generating token *n* re-runs the model over all *n* tokens,
so each new token gets slower. With it, every layer stores each token's
attention **keys and values** the first time it sees them; a new token then
computes only itself and reads the rest from the cache.

`GPT2::rollback(len)` throws away cached tokens after position `len`.
Speculative decoding (Phase 4) needs this: when the big model rejects the
draft model's guesses, those tokens are rolled back.

## Speed

`python scripts/benchmark.py` runs the same greedy generation under each
setup and checks that all of them produce identical tokens.

Model: `gpt2` · 32 generated tokens · median of 3 runs · arm64 Darwin, 8 cores

| Setup | tokens/s | speedup |
|---|---:|---:|
| no KV cache | 0.69 | 1.0× |
| KV cache | 6.35 | 9.2× |
| KV cache + 8 threads | 10.61 | 15.4× |

Identical output across all setups: yes

## Correctness

Every change is checked by tests that compare outputs value by value:

- **`ops`**: each building block on hand-checkable inputs, plus a check that
  attention never looks at future tokens.
- **`tiny_model_vs_numpy`**: a small random GPT-2 run through both C++ and an
  independent NumPy implementation must agree to within 1e-4. (Changing one
  GELU constant in its 3rd decimal place makes this test fail.)
- **`gpt2_vs_huggingface`**: the real GPT-2 must match HuggingFace's logits
  within 0.001 + 0.01% at every position, and pick the same top token at
  every position (measured max difference: 3.7×10⁻⁴).

Both model tests check three code paths against the reference: the whole
sequence at once, one token at a time through the KV cache, and after a
rollback that discards deliberately wrong tokens.

## Build and run

```bash
cmake -S . -B build && cmake --build build -j
ctest --test-dir build --output-on-failure

pip install torch transformers tiktoken numpy
python scripts/export_gpt2.py            # downloads GPT-2 into models/
cmake -S . -B build                      # picks up the HuggingFace test
ctest --test-dir build --output-on-failure
python scripts/generate.py "The best thing about Texas A&M is" -n 40
```

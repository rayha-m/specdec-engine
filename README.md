# specdec-engine

A GPT-2 inference engine written from scratch in C++, with no ML libraries.
It is the first stage of a speculative-decoding engine with custom CUDA kernels.

**Status: Phase 1 of 6, a CPU forward pass verified against HuggingFace.**

| Phase | What | Status |
|---|---|---|
| 1 | GPT-2 forward pass in C++ (CPU), tested against a reference | ✅ |
| 2 | KV cache + sampling, tokens/sec benchmarks | next |
| 3 | CUDA kernels (matmul, softmax, layernorm, fused attention) | |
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

## Correctness

Every change is checked by tests that compare outputs value by value:

- **`ops`**: each building block on hand-checkable inputs, plus a check that
  attention never looks at future tokens.
- **`tiny_model_vs_numpy`**: a small random GPT-2 run through both C++ and an
  independent NumPy implementation must agree to within 1e-4. (Changing one
  GELU constant in its 3rd decimal place makes this test fail.)
- **`gpt2_vs_huggingface`**: the real GPT-2 must match HuggingFace's logits
  within 0.001 + 0.01% at every position, and pick the same top token at
  every position.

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

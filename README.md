# specdec-engine

A GPT-2 inference engine written from scratch in C++ and CUDA, with no ML
libraries. It is being built up into a speculative-decoding engine.

**Status: Phase 3 of 6, custom CUDA kernels running GPT-2 on an NVIDIA GPU.**

[![Open the GPU notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rayha-m/specdec-engine/blob/master/notebooks/phase3_gpu.ipynb)

| Phase | What | Status |
|---|---|---|
| 1 | GPT-2 forward pass in C++ (CPU), tested against a reference | ✅ |
| 2 | KV cache with rollback, multi-core CPU, benchmarks | ✅ |
| 3 | CUDA kernels (matmul, layernorm, fused attention, ...) | ✅ |
| 4 | Speculative decoding: GPT-2 small drafts, GPT-2 XL verifies | next |
| 5 | FastAPI streaming server, Docker | |
| 6 | TypeScript/React playground showing accepted/rejected drafts live | |

## How it works

```
token ids ─► embeddings (token + position)
          ─► 12 × [ layernorm → attention → +residual → layernorm → MLP → +residual ]
          ─► final layernorm ─► logits (a score for each of the 50,257 possible next tokens)
```

- `include/model.h`: the `LanguageModel` interface both backends implement
- `src/ops.cpp`: the math on the CPU (matmul, layernorm, softmax, GELU, causal attention)
- `src/gpt2.cpp`: loads weights and chains the ops into the model (CPU)
- `src/cuda/kernels.cu`: the same ops as CUDA kernels
- `src/cuda/gpt2_cuda.cu`: the model on the GPU (weights and KV cache stay in GPU memory)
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

## Speed (CPU, MacBook Air)

`python scripts/benchmark.py` runs the same greedy generation under each
setup and checks that all of them produce identical tokens.

Model: `gpt2` · 32 generated tokens · median of 3 runs · arm64 Darwin, 8 cores

| Setup | tokens/s | speedup |
|---|---:|---:|
| no KV cache | 0.69 | 1.0× |
| KV cache | 6.35 | 9.2× |
| KV cache + 8 threads | 10.61 | 15.4× |

Identical output across all setups: yes

## GPU kernels

| Op | Kernel design |
|---|---|
| matmul, 1–8 tokens | **GEMV with split-K**: each block owns 32 output columns, and its 32 warps each sum a different slice of the inputs, so a single token still keeps the GPU busy |
| matmul, many tokens | **Tiled**: 16×16 tiles of the input and weights are staged in shared memory and reused 16 times, cutting global-memory reads 16× |
| output layer (50,257 rows) | **One warp per vocabulary row**, coalesced reads plus a warp-shuffle reduction |
| attention | **Fused**: one block per (token, head) computes scores, softmax and the weighted sum of values without writing the score matrix to global memory |
| layernorm | **One warp per row**, with mean and variance via warp shuffles |

A naive matmul (one thread per output) is kept as a baseline;
`./build/bench_kernels` times every version against the CPU.

### End to end (Google Colab: Tesla T4 GPU, 2-core CPU)

| Setup | tokens/s | speedup | tokens matching row 1 |
|---|---:|---:|---:|
| no KV cache | 0.71 | 1.0× | 32/32 |
| KV cache | 11.07 | 15.6× | 32/32 |
| KV cache + 2 threads | 13.20 | 18.6× | 32/32 |
| **GPU (CUDA kernels)** | **348.35** | **490.6×** | 32/32 |

The GPU model matches HuggingFace to within 1.4×10⁻⁴ and produces exactly
the same tokens as the CPU.

### Per kernel (Tesla T4, GPT-2 small shapes)

| Operation | CPU | GPU naive | GPU split-K GEMV | GPU tiled |
|---|---:|---:|---:|---:|
| QKV projection, 1 token | 695 µs | 37.5 µs | **31.1 µs** | 72.6 µs |
| MLP down, 1 token | 776 µs | 111 µs | **38.5 µs** | 151 µs |
| MLP up, 128-token prompt | 120,103 µs | 1,449 µs | 4,655 µs | **766 µs** |

| Operation | CPU | GPU |
|---|---:|---:|
| Output layer, 1 token (768→50,257) | 11,158 µs | 579 µs |
| Fused attention, 1 token, 512 cached | 337 µs | 37.9 µs |
| Layernorm, 1 token | 3.1 µs | 6.6 µs |

What the numbers show:
- **No single matmul wins everywhere.** Split-K GEMV is fastest for one
  token (2.9× faster than naive on the 3,072-input MLP layer); tiling is
  fastest for a long prompt (157× the CPU) but wastes 15/16 of each tile on
  a single token. The engine picks GEMV for ≤ 8 tokens and tiled above.
- **The output layer is memory-bound.** It reads 154 MB of weights in
  579 µs = 267 GB/s, about 83% of the T4's 320 GB/s peak. Going faster
  needs fewer bytes (e.g. 16-bit weights), not better arithmetic.
- **Tiny ops lose on the GPU.** One-token layernorm is cheaper than the
  cost of launching a kernel.

Full tables: [`results/kernels_t4.md`](results/kernels_t4.md),
[`results/benchmark_gpt2_gpu.md`](results/benchmark_gpt2_gpu.md).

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

On a CUDA build, two more tests run:
- **`cuda_ops`**: every GPU kernel against its CPU twin on random data, at
  GPT-2 shapes and at awkward sizes that don't divide evenly into tiles/warps.
- **`gpt2_gpu_vs_huggingface`**: the full GPU model against HuggingFace,
  through the same three code paths.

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

**GPU:** CMake builds the CUDA backend automatically when it finds `nvcc`.
The easiest way to get an NVIDIA GPU is the Colab notebook linked at the top
(free Tesla T4); then add `--gpu` to `generate.py`, `benchmark.py` or
`test_reference`.

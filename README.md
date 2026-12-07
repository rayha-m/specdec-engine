# specdec-engine

A GPT-2 inference engine written from scratch in C++ and CUDA, with no ML
libraries, featuring **speculative decoding**: GPT-2 small drafts tokens and
GPT-2 XL verifies them in batches, with output identical to XL alone.

**Status: Phase 4 of 6, speculative decoding on the GPU.**

Run it on a free GPU:
[![Phase 4 notebook](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rayha-m/specdec-engine/blob/master/notebooks/phase4_speculative.ipynb)
(speculative decoding) ·
[Phase 3 notebook](https://colab.research.google.com/github/rayha-m/specdec-engine/blob/master/notebooks/phase3_gpu.ipynb) (kernels)

| Phase | What | Status |
|---|---|---|
| 1 | GPT-2 forward pass in C++ (CPU), tested against a reference | ✅ |
| 2 | KV cache with rollback, multi-core CPU, benchmarks | ✅ |
| 3 | CUDA kernels (matmul, layernorm, fused attention, ...) | ✅ |
| 4 | Speculative decoding: GPT-2 small drafts, GPT-2 XL verifies | ✅ |
| 5 | FastAPI streaming server, Docker | next |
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
- `src/speculative.cpp`: speculative decoding on top of any two `LanguageModel`s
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

## Speculative decoding

Generating one token with GPT-2 XL means reading all 6 GB of its weights from
GPU memory, and that memory traffic, not the arithmetic, sets the speed.
Checking 5 tokens in one pass reads the weights once too, so it costs about
the same as generating 1. Speculative decoding exploits this:

```
1. draft  (GPT-2 small, 12x cheaper)  guesses k tokens, one at a time
2. target (GPT-2 XL)                  scores all k guesses in ONE batched pass
3. keep guesses up to the first one XL disagrees with, plus XL's own token
   at that spot (or a free bonus token if all k were right)
4. roll both KV caches back to the kept tokens; repeat
```

Every round yields between 1 and k+1 tokens for a single XL pass.

**Guarantees, each enforced by a test** (`tests/test_speculative.cpp`):

| Guarantee | How it's tested |
|---|---|
| Greedy output is *identical* to XL decoding alone | for every k = 1..7, on 3 prompts × 40 tokens |
| A token's logits don't depend on the batch it was verified in | 8-token batch vs. 8 single steps: 0 logits may differ, CPU and GPU (`test_reference`) |
| With sampling, every token follows XL's own distribution | rejection sampling (accept with prob. min(1, p/q), else sample max(0, p−q)); 40,000 samples, distance from the exact distribution < 0.04 on tokens 1 and 2 |
| The tests can actually catch bugs | three planted bugs (no rollback, always accept, resample from p instead of p−q) each make the suite fail |

Two kernel changes make this work: the GEMV and output-layer kernels read
each weight **once per batch** of up to 8 tokens (instead of once per token),
and each token keeps its own accumulator in a fixed order, so batching
changes no bits.

### Results (Tesla T4, GPT-2 small drafting for GPT-2 XL, greedy, 4 prompts × 64 tokens)

| Setup | tokens/s | speedup vs XL | acceptance rate | tokens per XL pass | identical to XL |
|---|---:|---:|---:|---:|---:|
| GPT-2 XL alone | 24.6 | 1.00× | – | 1.00 | 256/256 |
| speculative, k=1 | 38.3 | 1.56× | 80% | 1.79 | 256/256 |
| speculative, k=2 | 45.4 | 1.84× | 73% | 2.39 | 256/256 |
| speculative, k=3 | 45.6 | 1.85× | 62% | 2.81 | 256/256 |
| speculative, k=4 | 46.1 | 1.87× | 57% | 3.16 | 256/256 |
| **speculative, k=5** | **47.2** | **1.92×** | 54% | 3.51 | 256/256 |
| speculative, k=6 | 46.0 | 1.87× | 49% | 3.71 | 256/256 |
| speculative, k=7 | 45.4 | 1.84× | 45% | 4.00 | 256/256 |

- **1.92× faster with identical output**: every row reproduces XL's own
  256 tokens exactly.
- **Acceptance falls as k grows** (80% → 45%): a guess only counts if every
  guess before it was right. Tokens per XL pass still rise (1.79 → 4.00).
- **The speedup plateaus from k = 2 to 7**: each extra guess costs one more
  draft step (the draft is 11.6× faster than XL, not free), roughly
  cancelling the extra tokens it earns.
- On the real GPU, GPT-2 XL matches HuggingFace to within 2.3×10⁻⁵, and an
  8-token batch gives the same logits as 8 single steps (0 of 402,056 differ).
- With sampling (temperature 0.8), acceptance drops to ~38%: two random
  draws disagree more often than two greedy picks.

Full table: [`results/speculative_gpt2-xl.md`](results/speculative_gpt2-xl.md)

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

`speculative_decoding` checks the guarantees listed under
[Speculative decoding](#speculative-decoding).

On a CUDA build, more tests run:
- **`cuda_ops`**: every GPU kernel against its CPU twin on random data, at
  GPT-2 shapes and at awkward sizes that don't divide evenly into tiles/warps.
- **`gpt2_gpu_vs_huggingface`** / **`gpt2_xl_gpu_vs_huggingface`**: the
  full GPU model (GPT-2 small and XL) against HuggingFace, through the same
  code paths plus the bit-exact batch check.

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

**Speculative decoding:**
```bash
python scripts/export_gpt2.py --model gpt2-xl
python scripts/generate.py "Your prompt" --model gpt2-xl --draft gpt2 --k 4 --gpu
python scripts/bench_speculative.py --gpu
```

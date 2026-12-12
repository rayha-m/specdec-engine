# specdec-engine

A GPT-2 inference engine written from scratch in C++ and CUDA, with no ML
libraries, featuring **speculative decoding**: GPT-2 small drafts tokens and
GPT-2 XL verifies them in batches, with output identical to XL alone.

**Status: all 6 phases complete:** engine, KV cache, CUDA kernels, speculative decoding,
streaming API and a web playground.

**▶ Try it: [specdec-engine.vercel.app](https://specdec-engine.vercel.app/)**: watch GPT-2 XL
proofread GPT-2 small's guesses, replayed from real runs on a Tesla T4.

Run it live on a free GPU:
[![Phase 6 notebook](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rayha-m/specdec-engine/blob/master/notebooks/phase6_playground.ipynb)
(playground + API) ·
[Phase 5 notebook](https://colab.research.google.com/github/rayha-m/specdec-engine/blob/master/notebooks/phase5_api.ipynb) (API server) ·
[Phase 4 notebook](https://colab.research.google.com/github/rayha-m/specdec-engine/blob/master/notebooks/phase4_speculative.ipynb) (speculative decoding) ·
[Phase 3 notebook](https://colab.research.google.com/github/rayha-m/specdec-engine/blob/master/notebooks/phase3_gpu.ipynb) (kernels)

| Phase | What | Status |
|---|---|---|
| 1 | GPT-2 forward pass in C++ (CPU), tested against a reference | ✅ |
| 2 | KV cache with rollback, multi-core CPU, benchmarks | ✅ |
| 3 | CUDA kernels (matmul, layernorm, fused attention, ...) | ✅ |
| 4 | Speculative decoding: GPT-2 small drafts, GPT-2 XL verifies | ✅ |
| 5 | FastAPI streaming server, Docker | ✅ |
| 6 | TypeScript/React playground showing accepted/rejected drafts live | ✅ |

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
- `src/c_api.cpp`: a C interface, built as the shared library `libspecdec`
- `python/specdec/`: Python bindings (ctypes), the generation service, the FastAPI server
- `frontend/`: the playground web page (TypeScript, React, Vite)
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
| Anti-repetition rules don't break any of this | greedy still identical for k = 1..7 with the rules on; no 3-token phrase ever repeats; sampling follows the rule-adjusted distribution; two planted bugs (rules ignoring accepted guesses, bonus token skipping the rules) are caught |

### Anti-repetition rules

Greedy GPT-2 tends to loop (*"It's a great school. It's a great school."*),
a well-known problem with always picking the most likely token. Two standard
rules fix it, both optional (`repetition_penalty`, `no_repeat_ngram` in the
API; on by default in the playground):

- **Repetition penalty** (CTRL, Keskar et al. 2019): every token already in
  the text has its score divided by the penalty (multiplied, if negative).
- **No-repeat n-gram:** a token that would complete an n-token phrase
  already in the text is forbidden.

Each rule depends only on XL's scores and the text so far. When XL checks
guess *i*, the rules see exactly the text XL alone would have seen at that
point (the final tokens plus guesses 0..i−1), so with or without the draft,
XL makes identical choices. The draft applies the same rules to its own
guesses, which keeps its acceptance rate up.

Two kernel changes make this work: the GEMV and output-layer kernels read
each weight **once per batch** of up to 8 tokens (instead of once per token),
and each token keeps its own accumulator in a fixed order, so batching
changes no bits.

### Results (Tesla T4, GPT-2 small drafting for GPT-2 XL, greedy, 4 prompts × 64 tokens, no anti-repetition rules)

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

### Results with the anti-repetition rules (what the playground uses)

Same setup, with a repetition penalty of 1.2 and no repeated 3-token phrases:

| Setup | tokens/s | speedup vs XL | acceptance rate | tokens per XL pass | identical to XL |
|---|---:|---:|---:|---:|---:|
| GPT-2 XL alone | 24.2 | 1.00× | – | 1.00 | 256/256 |
| GPT-2 small alone | 281.7 | 11.62× | – | – | – |
| speculative, k=1 | 32.0 | 1.32× | 51% | 1.51 | 256/256 |
| **speculative, k=2** | **32.5** | **1.34×** | 36% | 1.72 | 256/256 |
| speculative, k=3 | 30.1 | 1.24× | 29% | 1.87 | 256/256 |
| speculative, k=4 | 27.9 | 1.15× | 24% | 1.92 | 256/256 |
| speculative, k=5 | 26.4 | 1.09× | 20% | 1.98 | 256/256 |
| speculative, k=6 | 24.3 | 1.00× | 17% | 1.98 | 256/256 |
| speculative, k=7 | 22.1 | 0.91× | 15% | 1.98 | 256/256 |

- **Still identical to XL** at every k, with the rules on.
- **The speedup drops from 1.92× to 1.34×.** Without the rules, greedy GPT-2
  falls into loops, and a loop is easy for the draft to guess. Varied text
  is harder: tokens per XL pass top out near 2, so only short drafts pay
  off, and k = 2 is fastest. The playground defaults to k = 2 for this reason.
- The table above is an honest upper bound for predictable text; this one
  is the realistic figure for varied text with these two models.

Full table: [`results/speculative_gpt2-xl.md`](results/speculative_gpt2-xl.md)

## API server

```
browser / curl ──HTTP──► FastAPI (python/specdec/server.py)
                            │  events, request checks, one generation at a time
                            ▼
                         GenerationService (service.py)
                            │  ctypes: Python calls C directly, no extra build tools
                            ▼
                         libspecdec (C API over the C++/CUDA engine)
```

| Endpoint | What it does |
|---|---|
| `GET /health` | Loaded models, sizes, device (e.g. `Tesla T4`) |
| `POST /generate` | Generates text. Body: `prompt` (or `prompt_ids`), `max_tokens`, `temperature`, `k`, `mode` (`speculative` / `target` / `draft`), `seed`, `stream` |
| `GET /docs` | Interactive documentation, generated by FastAPI |

With `"stream": true` (the default), the response is a stream of
**Server-Sent Events**, so a web page can show each speculative round as it
happens:

```
event: start   {"mode": "speculative", "prompt_tokens": 9, "target": "gpt2-xl", "draft": "gpt2", "k": 5}
event: round   {"accepted": [{"id": 326, "text": " that"}, ...], "rejected": [...],
                "next": {"id": 484, "text": " they"}, "bonus": false}
...
event: done    {"text": "...", "tokens": [...], "stats": {"tokens_per_second": 47.2,
                "acceptance_rate": 0.54, "tokens_per_target_pass": 3.51, ...}}
```

Design choices:
- **Server-Sent Events** rather than WebSockets: the stream only goes one way
  (server → browser), which SSE does over a plain HTTP response.
- **The engine runs in a worker thread**, so the server keeps answering
  `/health` and queued clients while the GPU works. Requests take turns (a
  lock) because a model's KV cache can't be shared between two generations.
- **A client that disconnects stops its generation** within one token, and
  a client that gives up while queued never starts the engine.
- **Errors stay inside the right layer**: C++ exceptions become error codes
  at the C boundary, then Python exceptions, then HTTP 400/422 responses.

**Tests** (`tests/python`, 42 tests) cover the bindings (speculative output
still identical to the target, early stopping, errors), the service
(events, request checks, cancellation, concurrent requests take turns) and
the server **over real HTTP** with a live uvicorn server (streaming,
validation, disconnects, CORS). Removing the lock makes the concurrency test
fail every time.

### Run it

```bash
pip install -r python/requirements.txt
python scripts/export_gpt2.py --model distilgpt2     # a small draft for CPU
PYTHONPATH=python TARGET_MODEL=gpt2 DRAFT_MODEL=distilgpt2 uvicorn specdec.server:app --port 8000
# open http://localhost:8000/docs, or:
curl -N -X POST localhost:8000/generate -H 'Content-Type: application/json' \
     -d '{"prompt": "The best thing about Texas A&M is", "max_tokens": 40}'
```

**Docker** (model files are mounted, not baked into the image):

```bash
docker build -t specdec .                                   # CPU image
docker run -p 8000:8000 -v "$PWD/models:/models:ro" specdec
docker build -f Dockerfile.gpu -t specdec-gpu .             # CUDA image
docker run --gpus all -p 8000:8000 -v "$PWD/models:/models:ro" specdec-gpu
```

CI builds both images on every push and smoke-tests the CPU one: it starts
the container and generates through the API.

## Playground

A web page that shows speculative decoding as a proofread manuscript: GPT-2
small's accepted guesses underlined in teal, rejected guesses struck through
in red, and XL's own insertions marked with a proofreader's caret (‸). A
strip below shows every XL pass: how many guesses it accepted, and when it
earned a bonus token. Live statistics compare the speed with XL alone.

Live at **[specdec-engine.vercel.app](https://specdec-engine.vercel.app/)**.

- **Recorded mode** replays real runs captured on a Tesla T4
  (`scripts/record_demo.py`) at their original speed, so the page works
  with no server running.
- **Live mode** streams from a running API server. When the server itself
  serves the page (it does whenever `frontend/dist` exists), the page
  connects automatically, so one Colab link gives a live GPU demo.

Built with **TypeScript** (strict), **React** and **Vite**. The stream
parser, the event-to-display logic and the replay timing are plain functions
with unit tests (**Vitest**). The page was also tested end to end in a
headless browser against the real API server: it streams, the text on screen
equals XL-alone's text exactly, errors read as plain sentences, it works on
a phone screen, and keyboard focus is visible.

Recorded on a Tesla T4 (GPT-2 XL with GPT-2 small drafting, k = 2, greedy,
60 tokens each, anti-repetition rules on). These are the runs the live site replays:

| Prompt | With the draft | XL alone | Speedup | Guesses accepted | Same text as XL alone |
|---|---:|---:|---:|---:|---:|
| The best thing about Texas A&M is | 32.02 tok/s | 23.50 tok/s | 1.36× | 35% | ✓ |
| In 1969, Neil Armstrong became the first person to | 35.50 tok/s | 23.40 tok/s | 1.52× | 45% | ✓ |
| def fibonacci(n): ... | 25.69 tok/s | 22.43 tok/s | 1.15× | 21% | ✓ |
| The stock market fell sharply on Monday after | 37.26 tok/s | 23.41 tok/s | **1.59×** | 50% | ✓ |

```bash
cd frontend
npm install
npm test          # unit tests
npm run dev       # development server at http://localhost:5173 (API on :8000)
npm run build     # static site in frontend/dist, served by the API at "/"
```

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

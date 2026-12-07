Device: Tesla T4 · target `gpt2-xl.bin` · draft `gpt2.bin` · greedy · 4 prompts × 64 tokens

| Setup | tokens/s | speedup vs target | acceptance rate | tokens per target pass | identical to target |
|---|---:|---:|---:|---:|---:|
| target alone | 24.6 | 1.00× | – | 1.00 | 256/256 |
| draft alone | 284.4 | 11.55× | – | – | – |
| speculative, k=1 | 38.3 | **1.56×** | 80% | 1.79 | 256/256 |
| speculative, k=2 | 45.4 | **1.84×** | 73% | 2.39 | 256/256 |
| speculative, k=3 | 45.6 | **1.85×** | 62% | 2.81 | 256/256 |
| speculative, k=4 | 46.1 | **1.87×** | 57% | 3.16 | 256/256 |
| speculative, k=5 | 47.2 | **1.92×** | 54% | 3.51 | 256/256 |
| speculative, k=6 | 46.0 | **1.87×** | 49% | 3.71 | 256/256 |
| speculative, k=7 | 45.4 | **1.84×** | 45% | 4.00 | 256/256 |

Model: `gpt2` · 32 generated tokens · median of 1 runs · x86_64 Linux, 2 cores

| Setup | tokens/s | speedup | tokens matching row 1 |
|---|---:|---:|---:|
| no KV cache | 0.71 | 1.0× | 32/32 |
| KV cache | 11.07 | 15.6× | 32/32 |
| KV cache + 2 threads | 13.20 | 18.6× | 32/32 |
| GPU (CUDA kernels) | 348.35 | 490.6× | 32/32 |

Identical output across all setups: yes

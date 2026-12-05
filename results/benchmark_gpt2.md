Model: `gpt2` · 32 generated tokens · median of 3 runs · arm64 Darwin, 8 cores

| Setup | tokens/s | speedup |
|---|---:|---:|
| no KV cache | 0.69 | 1.0× |
| KV cache | 6.35 | 9.2× |
| KV cache + 8 threads | 10.61 | 15.4× |

Identical output across all setups: yes

GPU: Tesla T4 · GPT-2 small shapes · times in microseconds (lower is better)

| Operation | Version | Time (µs) | Speedup vs CPU |
|---|---|---:|---:|
| QKV projection, 1 token (768→2304) | CPU | 695.4 | 1.0× |
| QKV projection, 1 token (768→2304) | GPU naive | 37.5 | 18.5× |
| QKV projection, 1 token (768→2304) | GPU gemv (split-K) | 31.1 | 22.3× |
| QKV projection, 1 token (768→2304) | GPU tiled (shared mem) | 72.6 | 9.6× |
| MLP down, 1 token (3072→768) | CPU | 775.9 | 1.0× |
| MLP down, 1 token (3072→768) | GPU naive | 111.1 | 7.0× |
| MLP down, 1 token (3072→768) | GPU gemv (split-K) | 38.5 | 20.1× |
| MLP down, 1 token (3072→768) | GPU tiled (shared mem) | 150.9 | 5.1× |
| MLP up, 128-token prompt (768→3072) | CPU | 120103.0 | 1.0× |
| MLP up, 128-token prompt (768→3072) | GPU naive | 1449.4 | 82.9× |
| MLP up, 128-token prompt (768→3072) | GPU gemv (split-K) | 4655.2 | 25.8× |
| MLP up, 128-token prompt (768→3072) | GPU tiled (shared mem) | 765.6 | 156.9× |
| Output layer, 1 token (768→50257) | CPU | 11158.0 | 1.0× |
| Output layer, 1 token (768→50257) | GPU warp-per-row | 578.8 | 19.3× |
| Attention, 1 token, 512 cached | CPU | 336.5 | 1.0× |
| Attention, 1 token, 512 cached | GPU fused | 37.9 | 8.9× |
| Layernorm, 1 token | CPU | 3.1 | 1.0× |
| Layernorm, 1 token | GPU warp-per-row | 6.6 | 0.5× |

A kernel launch itself costs a few µs, so tiny ops (layernorm) can be
slower on the GPU than on the CPU; big matrix work is where the GPU wins.

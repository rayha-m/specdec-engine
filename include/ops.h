// ops.h — the math building blocks of a transformer.
//
// Every function here works on plain float arrays laid out row-major:
// a "[T, C]" tensor is T rows of C floats, stored back to back.
//   T = number of tokens (sequence length)
//   C = embedding size ("channels"), 768 for GPT-2 small
//
// These are deliberately kept as separate, simple functions: in Phase 3
// each one gets a CUDA (GPU) version, and the tests compare the two.
#pragma once
#include <cstddef>

namespace gpt {

// out[T,C] = (inp - mean) / sqrt(var + eps) * w + b, normalized per row.
void layernorm(float* out, const float* inp, const float* w, const float* b,
               int T, int C, float eps = 1e-5f);

// out[T,OC] = inp[T,IC] @ W[IC,OC] + bias[OC]. bias may be nullptr.
// W is stored [in, out], the same layout HuggingFace's GPT-2 uses.
void matmul(float* out, const float* inp, const float* W, const float* bias,
            int T, int IC, int OC);

// out[T,V] = inp[T,C] @ E[V,C]^T. GPT-2 reuses the token-embedding table E
// as its output layer ("weight tying"), so E is read transposed.
void matmul_transposed(float* out, const float* inp, const float* E,
                       int T, int C, int V);

// GELU activation (tanh approximation, the version GPT-2 was trained with).
void gelu(float* x, size_t n);

// In-place softmax over n values: exp(x - max) / sum.
void softmax_inplace(float* x, int n);

// Causal multi-head self-attention over a KV cache.
//
// We are processing n NEW tokens that sit at positions start .. start+n-1.
//   q        [n, q_stride]  query vectors of the new tokens (first C floats
//                           of each row are used; q_stride lets us point
//                           straight into the [n, 3C] qkv buffer)
//   k_cache  [start+n, C]   keys for EVERY token so far, including the new ones
//   v_cache  [start+n, C]   values, same layout
//   out      [n, C]         attention output for the new tokens
// "Causal" = the token at position t only looks at positions 0..t.
void attention(float* out, const float* q, int q_stride,
               const float* k_cache, const float* v_cache,
               int start, int n, int C, int n_head);

// x[i] += y[i]  (the "residual connection" around each block).
void residual_add(float* x, const float* y, size_t n);

}  // namespace gpt

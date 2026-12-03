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

// Causal multi-head self-attention.
// qkv[T, 3C] holds the query, key and value vectors for every token, side by
// side. out[T, C] gets the attention output. "Causal" = token t can only look
// at tokens 0..t, never the future.
void attention(float* out, const float* qkv, int T, int C, int n_head);

// x[i] += y[i]  (the "residual connection" around each block).
void residual_add(float* x, const float* y, size_t n);

}  // namespace gpt

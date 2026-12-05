// kernels.cuh — GPU versions of the ops in include/ops.h.
//
// Every function takes DEVICE pointers (memory on the GPU) and launches one
// or more CUDA kernels. Each mirrors a CPU op so the tests can compare them.
//
// Quick CUDA vocabulary used in the comments:
//   thread  one tiny worker; thousands run at once
//   warp    32 threads that execute in lockstep; they can swap values
//           directly with __shfl_xor_sync (no memory needed)
//   block   up to 1024 threads that share fast "shared memory" and can
//           wait for each other with __syncthreads()
//   grid    all the blocks of one launch
//   coalesced  neighbouring threads read neighbouring addresses, so the
//           GPU fetches them in one wide memory transaction (fast)
#pragma once
#include <cstddef>

namespace gpt {
namespace cuda {

// x[n, C] = wte[tokens[i]] + wpe[start + i]   (tokens is a device array)
void embed(float* x, const int* tokens, const float* wte, const float* wpe,
           int start, int n, int C);

void layernorm(float* out, const float* inp, const float* w, const float* b,
               int T, int C, float eps = 1e-5f);

// out[T,OC] = inp[T,IC] @ W[IC,OC] + bias. Three implementations, from
// simplest to fastest for their use case; matmul() picks one.
void matmul_naive(float* out, const float* inp, const float* W, const float* bias,
                  int T, int IC, int OC);
void matmul_gemv(float* out, const float* inp, const float* W, const float* bias,
                 int T, int IC, int OC);   // best when T is tiny (decoding)
void matmul_tiled(float* out, const float* inp, const float* W, const float* bias,
                  int T, int IC, int OC);  // best when T is large (prefill)
void matmul(float* out, const float* inp, const float* W, const float* bias,
            int T, int IC, int OC);

// out[T,V] = inp[T,C] @ E[V,C]^T  (output layer)
void matmul_transposed(float* out, const float* inp, const float* E, int T, int C, int V);

void gelu(float* x, size_t n);
void residual_add(float* x, const float* y, size_t n);

// Copies the new tokens' keys/values out of qkv[n, 3C] into the caches at
// rows start .. start+n-1.
void kv_store(float* k_cache, float* v_cache, const float* qkv, int start, int n, int C);

// Same contract as gpt::attention in ops.h; one kernel does the scores,
// the softmax and the weighted sum ("fused").
void attention(float* out, const float* q, int q_stride,
               const float* k_cache, const float* v_cache,
               int start, int n, int C, int n_head);

// Throws std::runtime_error if the last kernel launch failed.
void check_launch(const char* what);

}  // namespace cuda
}  // namespace gpt

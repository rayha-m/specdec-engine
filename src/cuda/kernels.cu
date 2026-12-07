// kernels.cu — CUDA kernels for the GPT-2 forward pass.
// See kernels.cuh for a short glossary of the CUDA terms used here.
#include "kernels.cuh"

#include <cuda_runtime.h>
#include <math.h>

#include <stdexcept>
#include <string>

namespace gpt {
namespace cuda {

namespace {

constexpr int kWarp = 32;

inline int ceil_div(long long a, long long b) { return (int)((a + b - 1) / b); }

// ---------------------------------------------------------------------------
// Reductions. Summing (or max-ing) values held by many threads is the core
// trick in layernorm, softmax and dot products.
// ---------------------------------------------------------------------------

// Sum across the 32 threads of a warp. Each step, every thread adds the value
// held by the thread `offset` lanes away (a "butterfly"); after 5 steps
// (16, 8, 4, 2, 1) every lane holds the full sum. No memory traffic at all.
__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_xor_sync(0xffffffff, v, offset);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, offset));
    return v;
}

// Sum across a whole block (blockDim.x must be a multiple of 32, <= 1024).
// Step 1: each warp sums its own 32 values. Step 2: one value per warp goes
// into shared memory, and warp 0 sums those. Every thread gets the result.
// `scratch` must hold 32 floats of shared memory.
__device__ float block_sum(float v, float* scratch) {
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    v = warp_sum(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    const int n_warps = blockDim.x / kWarp;
    v = ((int)threadIdx.x < n_warps) ? scratch[threadIdx.x] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) scratch[0] = v;
    __syncthreads();
    const float result = scratch[0];
    __syncthreads();  // so scratch can be reused right away
    return result;
}

__device__ float block_max(float v, float* scratch) {
    const int lane = threadIdx.x % kWarp, warp = threadIdx.x / kWarp;
    v = warp_max(v);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    const int n_warps = blockDim.x / kWarp;
    v = ((int)threadIdx.x < n_warps) ? scratch[threadIdx.x] : -INFINITY;
    if (warp == 0) v = warp_max(v);
    if (threadIdx.x == 0) scratch[0] = v;
    __syncthreads();
    const float result = scratch[0];
    __syncthreads();
    return result;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

// One thread per output number.
__global__ void embed_kernel(float* x, const int* tokens, const float* wte,
                             const float* wpe, int start, int n, int C) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n * C) return;
    const int i = (int)(idx / C), c = (int)(idx % C);
    x[idx] = wte[(size_t)tokens[i] * C + c] + wpe[(size_t)(start + i) * C + c];
}

// One WARP per row: the 32 lanes stride across the row together (coalesced),
// then warp_sum combines their partial sums for the mean and the variance.
__global__ void layernorm_kernel(float* out, const float* inp, const float* w,
                                 const float* b, int T, int C, float eps) {
    const int row = blockIdx.x * (blockDim.x / kWarp) + threadIdx.x / kWarp;
    const int lane = threadIdx.x % kWarp;
    if (row >= T) return;  // whole warp leaves together, so this is safe
    const float* x = inp + (size_t)row * C;
    float s = 0.0f;
    for (int i = lane; i < C; i += kWarp) s += x[i];
    const float mean = warp_sum(s) / C;
    float v = 0.0f;
    for (int i = lane; i < C; i += kWarp) {
        const float d = x[i] - mean;
        v += d * d;
    }
    const float rstd = rsqrtf(warp_sum(v) / C + eps);
    float* o = out + (size_t)row * C;
    for (int i = lane; i < C; i += kWarp) o[i] = (x[i] - mean) * rstd * w[i] + b[i];
}

// Version 1, naive: one thread per output, looping over all IC inputs.
// Reads of W are coalesced (neighbouring threads = neighbouring columns), but
// for a single token there are only OC threads, too few to keep the GPU busy.
__global__ void matmul_naive_kernel(float* out, const float* inp, const float* W,
                                    const float* bias, int IC, int OC) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= OC) return;
    const float* x = inp + (size_t)t * IC;
    float s = bias ? bias[j] : 0.0f;
    for (int i = 0; i < IC; i++) s += x[i] * W[(size_t)i * OC + j];
    out[(size_t)t * OC + j] = s;
}

// Version 2, GEMV (matrix-vector): built for decoding and for verifying a
// handful of draft tokens (speculative decoding).
// A block owns 32 output columns and has 32 warps. Each warp walks a
// different 1/32 of the input rows (split-K), so 1024 threads share the work
// one naive thread did alone. Partial sums meet in shared memory.
// A block also handles up to kRows tokens at once: it loads each weight ONCE
// and applies it to every token, so checking 5 draft tokens reads the
// weights once instead of 5 times. Each token keeps its own running sum, in
// the same order as when it runs alone, so a token's result is bit-for-bit
// identical whether it is processed alone or in a batch.
constexpr int kRows = 8;
__global__ void matmul_gemv_kernel(float* out, const float* inp, const float* W,
                                   const float* bias, int T, int IC, int OC) {
    __shared__ float partial[kWarp][kRows][kWarp + 1];  // +1 avoids bank conflicts
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int j = blockIdx.x * kWarp + lane;
    const int t0 = blockIdx.y * kRows;
    const int rows = min(kRows, T - t0);
    float s[kRows];
#pragma unroll
    for (int r = 0; r < kRows; r++) s[r] = 0.0f;
    if (j < OC) {
        for (int i = warp; i < IC; i += kWarp) {
            const float w = W[(size_t)i * OC + j];  // loaded once...
#pragma unroll
            for (int r = 0; r < kRows; r++)         // ...used for every token
                if (r < rows) s[r] += inp[(size_t)(t0 + r) * IC + i] * w;
        }
    }
#pragma unroll
    for (int r = 0; r < kRows; r++) partial[warp][r][lane] = s[r];
    __syncthreads();
    if (warp < rows && j < OC) {  // warp r finishes token r
        const int r = warp;
        float total = bias ? bias[j] : 0.0f;
        for (int k = 0; k < kWarp; k++) total += partial[k][r][lane];
        out[(size_t)(t0 + r) * OC + j] = total;
    }
}

// Version 3, tiled: built for prefill, where T is large.
// Each 16x16 block of threads computes a 16x16 tile of the output. It loads
// a 16x16 tile of the input and of W into shared memory once, and then every
// thread reuses those 256 numbers 16 times. That cuts trips to slow global
// memory by 16x compared with the naive kernel.
constexpr int kTile = 16;
__global__ void matmul_tiled_kernel(float* out, const float* inp, const float* W,
                                    const float* bias, int T, int IC, int OC) {
    __shared__ float a_tile[kTile][kTile];
    __shared__ float w_tile[kTile][kTile];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * kTile + ty;  // token
    const int col = blockIdx.x * kTile + tx;  // output column
    float s = 0.0f;
    for (int k0 = 0; k0 < IC; k0 += kTile) {
        const int ka = k0 + tx, kw = k0 + ty;
        a_tile[ty][tx] = (row < T && ka < IC) ? inp[(size_t)row * IC + ka] : 0.0f;
        w_tile[ty][tx] = (kw < IC && col < OC) ? W[(size_t)kw * OC + col] : 0.0f;
        __syncthreads();  // tiles fully loaded before anyone reads them
        for (int k = 0; k < kTile; k++) s += a_tile[ty][k] * w_tile[k][tx];
        __syncthreads();  // everyone done before the next tiles overwrite these
    }
    if (row < T && col < OC) out[(size_t)row * OC + col] = s + (bias ? bias[col] : 0.0f);
}

// Output layer: one WARP per vocabulary entry. The warp reads that entry's
// row of E (contiguous, so coalesced) and reduces with warp_sum. Like the
// GEMV kernel, it applies each loaded value to up to kRows tokens at once.
__global__ void lm_head_kernel(float* out, const float* inp, const float* E,
                               int T, int C, int V) {
    const int v = (blockIdx.x * blockDim.x + threadIdx.x) / kWarp;
    const int lane = threadIdx.x % kWarp;
    const int t0 = blockIdx.y * kRows;
    const int rows = min(kRows, T - t0);
    if (v >= V) return;  // warp-uniform
    const float* e = E + (size_t)v * C;
    float s[kRows];
#pragma unroll
    for (int r = 0; r < kRows; r++) s[r] = 0.0f;
    for (int i = lane; i < C; i += kWarp) {
        const float ev = e[i];
#pragma unroll
        for (int r = 0; r < kRows; r++)
            if (r < rows) s[r] += inp[(size_t)(t0 + r) * C + i] * ev;
    }
    for (int r = 0; r < rows; r++) {
        const float total = warp_sum(s[r]);
        if (lane == 0) out[(size_t)(t0 + r) * V + v] = total;
    }
}

__global__ void gelu_kernel(float* x, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float k = 0.7978845608f;  // sqrt(2 / pi)
    const float v = x[i];
    x[i] = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
}

__global__ void residual_kernel(float* x, const float* y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

__global__ void kv_store_kernel(float* k_cache, float* v_cache, const float* qkv,
                                int start, int n, int C) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)n * C) return;
    const int i = (int)(idx / C), c = (int)(idx % C);
    const float* row = qkv + (size_t)i * 3 * C;
    k_cache[(size_t)(start + i) * C + c] = row[C + c];
    v_cache[(size_t)(start + i) * C + c] = row[2 * C + c];
}

// Fused attention: one block per (new token, head). The block
//   1. copies the query into shared memory,
//   2. scores every cached key (threads split the positions),
//   3. softmaxes the scores with block_max / block_sum,
//   4. writes the weighted sum of values (threads split the head dimension,
//      so the value reads are coalesced).
// The scores never leave fast shared memory, instead of writing a full
// [T, T] score matrix out to global memory and reading it back.
__global__ void attention_kernel(float* out, const float* q, int q_stride,
                                 const float* k_cache, const float* v_cache,
                                 int start, int C, int n_head) {
    extern __shared__ float shared[];
    const int i = blockIdx.x, h = blockIdx.y;
    const int n = gridDim.x;
    const int hs = C / n_head;
    const int len = start + i + 1;  // positions this token may attend to
    float* q_sh = shared;                // [hs]
    float* scores = shared + hs;         // [start + n]
    float* scratch = scores + start + n; // [32]

    for (int d = threadIdx.x; d < hs; d += blockDim.x)
        q_sh[d] = q[(size_t)i * q_stride + h * hs + d];
    __syncthreads();

    const float scale = rsqrtf((float)hs);
    float local_max = -INFINITY;
    for (int t2 = threadIdx.x; t2 < len; t2 += blockDim.x) {
        const float* k = k_cache + (size_t)t2 * C + h * hs;
        float s = 0.0f;
        for (int d = 0; d < hs; d++) s += q_sh[d] * k[d];
        s *= scale;
        scores[t2] = s;
        local_max = fmaxf(local_max, s);
    }
    const float max_score = block_max(local_max, scratch);

    float local_sum = 0.0f;
    for (int t2 = threadIdx.x; t2 < len; t2 += blockDim.x) {
        const float e = expf(scores[t2] - max_score);
        scores[t2] = e;
        local_sum += e;
    }
    const float inv_sum = 1.0f / block_sum(local_sum, scratch);  // also syncs

    for (int d = threadIdx.x; d < hs; d += blockDim.x) {
        float o = 0.0f;
        for (int t2 = 0; t2 < len; t2++)
            o += scores[t2] * v_cache[(size_t)t2 * C + h * hs + d];
        out[(size_t)i * C + h * hs + d] = o * inv_sum;
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Launch wrappers: pick grid/block sizes, then launch.
// ---------------------------------------------------------------------------

void check_launch(const char* what) {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " +
                                 cudaGetErrorString(err));
}

void embed(float* x, const int* tokens, const float* wte, const float* wpe,
           int start, int n, int C) {
    embed_kernel<<<ceil_div((long long)n * C, 256), 256>>>(x, tokens, wte, wpe, start, n, C);
    check_launch("embed");
}

void layernorm(float* out, const float* inp, const float* w, const float* b,
               int T, int C, float eps) {
    const int rows_per_block = 256 / kWarp;  // 8 warps = 8 rows
    layernorm_kernel<<<ceil_div(T, rows_per_block), 256>>>(out, inp, w, b, T, C, eps);
    check_launch("layernorm");
}

void matmul_naive(float* out, const float* inp, const float* W, const float* bias,
                  int T, int IC, int OC) {
    dim3 grid(ceil_div(OC, 256), T);
    matmul_naive_kernel<<<grid, 256>>>(out, inp, W, bias, IC, OC);
    check_launch("matmul_naive");
}

void matmul_gemv(float* out, const float* inp, const float* W, const float* bias,
                 int T, int IC, int OC) {
    dim3 grid(ceil_div(OC, kWarp), ceil_div(T, kRows));
    dim3 block(kWarp, kWarp);
    matmul_gemv_kernel<<<grid, block>>>(out, inp, W, bias, T, IC, OC);
    check_launch("matmul_gemv");
}

void matmul_tiled(float* out, const float* inp, const float* W, const float* bias,
                  int T, int IC, int OC) {
    dim3 grid(ceil_div(OC, kTile), ceil_div(T, kTile));
    dim3 block(kTile, kTile);
    matmul_tiled_kernel<<<grid, block>>>(out, inp, W, bias, T, IC, OC);
    check_launch("matmul_tiled");
}

void matmul(float* out, const float* inp, const float* W, const float* bias,
            int T, int IC, int OC) {
    // A few tokens (decoding, or verifying a few draft tokens in Phase 4):
    // GEMV. Many tokens (the prompt): tiled. bench_kernels measures both.
    if (T <= kRows) matmul_gemv(out, inp, W, bias, T, IC, OC);
    else matmul_tiled(out, inp, W, bias, T, IC, OC);
}

void matmul_transposed(float* out, const float* inp, const float* E, int T, int C, int V) {
    const int warps_per_block = 256 / kWarp;
    dim3 grid(ceil_div(V, warps_per_block), ceil_div(T, kRows));
    lm_head_kernel<<<grid, 256>>>(out, inp, E, T, C, V);
    check_launch("lm_head");
}

void gelu(float* x, size_t n) {
    gelu_kernel<<<ceil_div((long long)n, 256), 256>>>(x, n);
    check_launch("gelu");
}

void residual_add(float* x, const float* y, size_t n) {
    residual_kernel<<<ceil_div((long long)n, 256), 256>>>(x, y, n);
    check_launch("residual_add");
}

void kv_store(float* k_cache, float* v_cache, const float* qkv, int start, int n, int C) {
    kv_store_kernel<<<ceil_div((long long)n * C, 256), 256>>>(k_cache, v_cache, qkv, start, n, C);
    check_launch("kv_store");
}

void attention(float* out, const float* q, int q_stride,
               const float* k_cache, const float* v_cache,
               int start, int n, int C, int n_head) {
    const int hs = C / n_head;
    const size_t shared_bytes = (size_t)(hs + start + n + kWarp) * sizeof(float);
    dim3 grid(n, n_head);
    attention_kernel<<<grid, 128, shared_bytes>>>(out, q, q_stride, k_cache, v_cache,
                                                  start, C, n_head);
    check_launch("attention");
}

}  // namespace cuda
}  // namespace gpt

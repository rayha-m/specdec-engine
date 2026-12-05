// ops.cpp — CPU implementations of the transformer building blocks.
// "#pragma omp" lines split loops across CPU cores when OpenMP is available;
// without OpenMP they are ignored and the code runs single-threaded.
#include "ops.h"

#include <cmath>
#include <vector>

namespace gpt {

void layernorm(float* out, const float* inp, const float* w, const float* b,
               int T, int C, float eps) {
#pragma omp parallel for
    for (int t = 0; t < T; t++) {
        const float* x = inp + (size_t)t * C;
        float* o = out + (size_t)t * C;
        float mean = 0.0f;
        for (int i = 0; i < C; i++) mean += x[i];
        mean /= C;
        float var = 0.0f;
        for (int i = 0; i < C; i++) {
            float d = x[i] - mean;
            var += d * d;
        }
        var /= C;
        float rstd = 1.0f / std::sqrt(var + eps);
        for (int i = 0; i < C; i++) o[i] = (x[i] - mean) * rstd * w[i] + b[i];
    }
}

void matmul(float* out, const float* inp, const float* W, const float* bias,
            int T, int IC, int OC) {
    // Work is split into (row t, block of 128 output columns) pieces. With a
    // KV cache we usually process ONE token (T = 1), so splitting only by row
    // would leave every core but one idle; splitting the columns too keeps
    // them all busy.
    // Inside a piece, loop order (i, j) walks W one contiguous row segment at
    // a time: cache-friendly, and the j loop vectorizes (SIMD).
    constexpr int kBlock = 128;
    const int n_blocks = (OC + kBlock - 1) / kBlock;
#pragma omp parallel for collapse(2)
    for (int t = 0; t < T; t++) {
        for (int blk = 0; blk < n_blocks; blk++) {
            const int j0 = blk * kBlock;
            const int j1 = j0 + kBlock < OC ? j0 + kBlock : OC;
            const float* x = inp + (size_t)t * IC;
            float* o = out + (size_t)t * OC;
            for (int j = j0; j < j1; j++) o[j] = bias ? bias[j] : 0.0f;
            for (int i = 0; i < IC; i++) {
                const float xi = x[i];
                const float* w = W + (size_t)i * OC;
                for (int j = j0; j < j1; j++) o[j] += xi * w[j];
            }
        }
    }
}

// Dot product with 8 independent running sums. A single `sum += a*b` loop
// can't use SIMD, because the compiler must keep the exact addition order;
// 8 separate sums give it 8 independent lanes to fill.
static inline float dot(const float* a, const float* b, int n) {
    float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int i = 0;
    for (; i + 8 <= n; i += 8)
        for (int k = 0; k < 8; k++) s[k] += a[i + k] * b[i + k];
    float sum = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

void matmul_transposed(float* out, const float* inp, const float* E,
                       int T, int C, int V) {
#pragma omp parallel for collapse(2)
    for (int t = 0; t < T; t++) {
        for (int v = 0; v < V; v++) {
            out[(size_t)t * V + v] = dot(inp + (size_t)t * C, E + (size_t)v * C, C);
        }
    }
}

void gelu(float* x, size_t n) {
    const float k = std::sqrt(2.0f / (float)M_PI);
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + std::tanh(k * (v + 0.044715f * v * v * v)));
    }
}

void softmax_inplace(float* x, int n) {
    float maxv = x[0];
    for (int i = 1; i < n; i++) maxv = x[i] > maxv ? x[i] : maxv;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        x[i] = std::exp(x[i] - maxv);  // subtracting max avoids overflow
        sum += x[i];
    }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

void attention(float* out, const float* q, int q_stride,
               const float* k_cache, const float* v_cache,
               int start, int n, int C, int n_head) {
    const int hs = C / n_head;  // head size, 64 for every GPT-2 model
    const float scale = 1.0f / std::sqrt((float)hs);

#pragma omp parallel
    {
        std::vector<float> scores(start + n);  // one scratch buffer per thread
#pragma omp for collapse(2)
        for (int h = 0; h < n_head; h++) {
            for (int i = 0; i < n; i++) {
                const int t = start + i;  // this token's position in the sequence
                const float* qi = q + (size_t)i * q_stride + h * hs;
                // 1. score every token up to and including this one
                for (int t2 = 0; t2 <= t; t2++)
                    scores[t2] = dot(qi, k_cache + (size_t)t2 * C + h * hs, hs) * scale;
                // 2. turn scores into weights that sum to 1
                softmax_inplace(scores.data(), t + 1);
                // 3. output = weighted sum of the value vectors
                float* o = out + (size_t)i * C + h * hs;
                for (int d = 0; d < hs; d++) o[d] = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    const float* v = v_cache + (size_t)t2 * C + h * hs;
                    const float a = scores[t2];
                    for (int d = 0; d < hs; d++) o[d] += a * v[d];
                }
            }
        }
    }
}

void residual_add(float* x, const float* y, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] += y[i];
}

}  // namespace gpt

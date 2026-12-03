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
    // Loop order (t, i, o) walks W one contiguous row at a time, which is
    // cache-friendly and lets the compiler vectorize the inner loop.
#pragma omp parallel for
    for (int t = 0; t < T; t++) {
        const float* x = inp + (size_t)t * IC;
        float* o = out + (size_t)t * OC;
        for (int j = 0; j < OC; j++) o[j] = bias ? bias[j] : 0.0f;
        for (int i = 0; i < IC; i++) {
            const float xi = x[i];
            const float* w = W + (size_t)i * OC;
            for (int j = 0; j < OC; j++) o[j] += xi * w[j];
        }
    }
}

void matmul_transposed(float* out, const float* inp, const float* E,
                       int T, int C, int V) {
#pragma omp parallel for collapse(2)
    for (int t = 0; t < T; t++) {
        for (int v = 0; v < V; v++) {
            const float* x = inp + (size_t)t * C;
            const float* e = E + (size_t)v * C;
            float sum = 0.0f;
            for (int i = 0; i < C; i++) sum += x[i] * e[i];
            out[(size_t)t * V + v] = sum;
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

void attention(float* out, const float* qkv, int T, int C, int n_head) {
    const int hs = C / n_head;  // head size, 64 for every GPT-2 model
    const float scale = 1.0f / std::sqrt((float)hs);
    const size_t row = 3 * (size_t)C;

#pragma omp parallel
    {
        std::vector<float> scores(T);  // one scratch buffer per thread
#pragma omp for collapse(2)
        for (int h = 0; h < n_head; h++) {
            for (int t = 0; t < T; t++) {
                const float* q = qkv + t * row + h * hs;
                // 1. score every earlier token: dot(query_t, key_t2) * scale
                for (int t2 = 0; t2 <= t; t2++) {
                    const float* k = qkv + t2 * row + C + h * hs;
                    float s = 0.0f;
                    for (int i = 0; i < hs; i++) s += q[i] * k[i];
                    scores[t2] = s * scale;
                }
                // 2. turn scores into weights that sum to 1
                softmax_inplace(scores.data(), t + 1);
                // 3. output = weighted sum of the value vectors
                float* o = out + (size_t)t * C + h * hs;
                for (int i = 0; i < hs; i++) o[i] = 0.0f;
                for (int t2 = 0; t2 <= t; t2++) {
                    const float* v = qkv + t2 * row + 2 * C + h * hs;
                    const float a = scores[t2];
                    for (int i = 0; i < hs; i++) o[i] += a * v[i];
                }
            }
        }
    }
}

void residual_add(float* x, const float* y, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] += y[i];
}

}  // namespace gpt

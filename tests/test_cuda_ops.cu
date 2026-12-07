// test_cuda_ops.cu — every GPU kernel against its CPU twin from ops.cpp.
//
// The CPU ops are already proven correct (Phase 1-2 tests), so they serve as
// the reference. Inputs are random, at GPT-2 sizes plus awkward sizes that
// don't divide evenly into tiles/warps (where indexing bugs hide).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "device_buffer.h"
#include "kernels.cuh"
#include "ops.h"

static int g_failures = 0;
static std::mt19937 g_rng(123);

static std::vector<float> randn(size_t n, float scale = 1.0f) {
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = nd(g_rng);
    return v;
}

// Pass if |gpu - cpu| <= atol + rtol * |cpu| everywhere.
static void expect_close(const std::string& name, const std::vector<float>& gpu,
                         const std::vector<float>& cpu, double atol = 1e-4,
                         double rtol = 1e-4) {
    double worst = 0, max_abs = 0;
    for (size_t i = 0; i < cpu.size(); i++) {
        double d = std::fabs((double)gpu[i] - cpu[i]);
        max_abs = std::fmax(max_abs, d);
        worst = std::fmax(worst, d / (atol + rtol * std::fabs(cpu[i])));
    }
    bool ok = worst <= 1.0 && gpu.size() == cpu.size();
    if (!ok) g_failures++;
    std::printf("%-44s max diff %-9.2g %s\n", name.c_str(), max_abs, ok ? "PASS" : "FAIL");
}

static void test_layernorm(int T, int C) {
    auto x = randn((size_t)T * C), w = randn(C, 0.5f), b = randn(C, 0.5f);
    std::vector<float> cpu((size_t)T * C);
    gpt::layernorm(cpu.data(), x.data(), w.data(), b.data(), T, C);
    DeviceBuffer<float> dx(x), dw(w), db(b), dout((size_t)T * C);
    gpt::cuda::layernorm(dout.get(), dx.get(), dw.get(), db.get(), T, C);
    expect_close("layernorm T=" + std::to_string(T) + " C=" + std::to_string(C),
                 dout.download(), cpu);
}

static void test_matmul(int T, int IC, int OC) {
    // Scaled like real weights so sums stay in a realistic range.
    auto x = randn((size_t)T * IC), W = randn((size_t)IC * OC, 0.02f), b = randn(OC, 0.02f);
    std::vector<float> cpu((size_t)T * OC);
    gpt::matmul(cpu.data(), x.data(), W.data(), b.data(), T, IC, OC);
    DeviceBuffer<float> dx(x), dW(W), db(b), dout((size_t)T * OC);
    std::string shape = " T=" + std::to_string(T) + " " + std::to_string(IC) + "->" + std::to_string(OC);
    gpt::cuda::matmul_naive(dout.get(), dx.get(), dW.get(), db.get(), T, IC, OC);
    expect_close("matmul_naive" + shape, dout.download(), cpu);
    gpt::cuda::matmul_gemv(dout.get(), dx.get(), dW.get(), db.get(), T, IC, OC);
    expect_close("matmul_gemv " + shape, dout.download(), cpu);
    gpt::cuda::matmul_tiled(dout.get(), dx.get(), dW.get(), db.get(), T, IC, OC);
    expect_close("matmul_tiled" + shape, dout.download(), cpu);
}

static void test_lm_head(int T, int C, int V) {
    auto x = randn((size_t)T * C), E = randn((size_t)V * C, 0.05f);
    std::vector<float> cpu((size_t)T * V);
    gpt::matmul_transposed(cpu.data(), x.data(), E.data(), T, C, V);
    DeviceBuffer<float> dx(x), dE(E), dout((size_t)T * V);
    gpt::cuda::matmul_transposed(dout.get(), dx.get(), dE.get(), T, C, V);
    expect_close("lm_head T=" + std::to_string(T) + " V=" + std::to_string(V),
                 dout.download(), cpu);
}

static void test_elementwise() {
    const size_t n = 100003;  // not a multiple of the 256-thread block
    auto x = randn(n), y = randn(n);
    std::vector<float> cpu = x;
    gpt::gelu(cpu.data(), n);
    DeviceBuffer<float> dx(x), dy(y);
    gpt::cuda::gelu(dx.get(), n);
    expect_close("gelu n=100003", dx.download(), cpu);

    std::vector<float> cpu2 = x;
    gpt::residual_add(cpu2.data(), y.data(), n);
    dx.upload(x);
    gpt::cuda::residual_add(dx.get(), dy.get(), n);
    expect_close("residual_add n=100003", dx.download(), cpu2);
}

static void test_embed() {
    const int V = 50, P = 32, C = 40, start = 5;
    std::vector<int> tok = {3, 49, 0, 17};
    const int n = (int)tok.size();
    auto wte = randn((size_t)V * C), wpe = randn((size_t)P * C);
    std::vector<float> cpu((size_t)n * C);
    for (int i = 0; i < n; i++)
        for (int c = 0; c < C; c++)
            cpu[(size_t)i * C + c] = wte[(size_t)tok[i] * C + c] + wpe[(size_t)(start + i) * C + c];
    DeviceBuffer<int> dtok(tok);
    DeviceBuffer<float> dwte(wte), dwpe(wpe), dout((size_t)n * C);
    gpt::cuda::embed(dout.get(), dtok.get(), dwte.get(), dwpe.get(), start, n, C);
    expect_close("embed", dout.download(), cpu, 0, 0);
}

// Speculative decoding checks several draft tokens in one batch. For it to
// reproduce the target model EXACTLY, a token's result must not depend on
// which batch it was in. These tests demand bit-for-bit equality (diff 0).
static void test_batch_exactness() {
    const int T = 5, IC = 768, OC = 2304, V = 3001;
    auto x = randn((size_t)T * IC), W = randn((size_t)IC * OC, 0.02f), b = randn(OC, 0.02f);
    DeviceBuffer<float> dx(x), dW(W), db(b), dout((size_t)T * OC), drow(OC);
    gpt::cuda::matmul_gemv(dout.get(), dx.get(), dW.get(), db.get(), T, IC, OC);
    std::vector<float> batched = dout.download(), single((size_t)T * OC);
    for (int t = 0; t < T; t++) {
        DeviceBuffer<float> xt(std::vector<float>(x.begin() + (size_t)t * IC, x.begin() + (size_t)(t + 1) * IC));
        gpt::cuda::matmul_gemv(drow.get(), xt.get(), dW.get(), db.get(), 1, IC, OC);
        auto r = drow.download();
        std::copy(r.begin(), r.end(), single.begin() + (size_t)t * OC);
    }
    expect_close("gemv: 5-token batch == 5 single tokens (bitwise)", batched, single, 0, 0);

    auto E = randn((size_t)V * IC, 0.05f);
    DeviceBuffer<float> dE(E), dl((size_t)T * V), dl1(V);
    gpt::cuda::matmul_transposed(dl.get(), dx.get(), dE.get(), T, IC, V);
    std::vector<float> lb = dl.download(), ls((size_t)T * V);
    for (int t = 0; t < T; t++) {
        DeviceBuffer<float> xt(std::vector<float>(x.begin() + (size_t)t * IC, x.begin() + (size_t)(t + 1) * IC));
        gpt::cuda::matmul_transposed(dl1.get(), xt.get(), dE.get(), 1, IC, V);
        auto r = dl1.download();
        std::copy(r.begin(), r.end(), ls.begin() + (size_t)t * V);
    }
    expect_close("lm_head: 5-token batch == 5 single tokens (bitwise)", lb, ls, 0, 0);
}

// start = tokens already cached, n = new tokens this step.
static void test_attention(int start, int n, int C, int NH) {
    const int total = start + n;
    auto qkv = randn((size_t)n * 3 * C);
    auto k_old = randn((size_t)start * C), v_old = randn((size_t)start * C);

    // CPU reference: caches = old rows + the new rows taken from qkv.
    std::vector<float> kc((size_t)total * C), vc((size_t)total * C);
    std::copy(k_old.begin(), k_old.end(), kc.begin());
    std::copy(v_old.begin(), v_old.end(), vc.begin());
    for (int i = 0; i < n; i++)
        for (int c = 0; c < C; c++) {
            kc[(size_t)(start + i) * C + c] = qkv[(size_t)i * 3 * C + C + c];
            vc[(size_t)(start + i) * C + c] = qkv[(size_t)i * 3 * C + 2 * C + c];
        }
    std::vector<float> cpu((size_t)n * C);
    gpt::attention(cpu.data(), qkv.data(), 3 * C, kc.data(), vc.data(), start, n, C, NH);

    // GPU: start from caches holding only the old rows; kv_store adds the new ones.
    std::vector<float> kc0((size_t)total * C, 0.0f), vc0((size_t)total * C, 0.0f);
    std::copy(k_old.begin(), k_old.end(), kc0.begin());
    std::copy(v_old.begin(), v_old.end(), vc0.begin());
    DeviceBuffer<float> dqkv(qkv), dkc(kc0), dvc(vc0), dout((size_t)n * C);
    gpt::cuda::kv_store(dkc.get(), dvc.get(), dqkv.get(), start, n, C);
    expect_close("kv_store (keys)", dkc.download(), kc, 0, 0);
    gpt::cuda::attention(dout.get(), dqkv.get(), 3 * C, dkc.get(), dvc.get(), start, n, C, NH);
    expect_close("attention start=" + std::to_string(start) + " n=" + std::to_string(n) +
                     " C=" + std::to_string(C),
                 dout.download(), cpu);
}

int main() {
    std::printf("== layernorm\n");
    test_layernorm(1, 768);
    test_layernorm(37, 768);
    test_layernorm(5, 1600);   // GPT-2 XL width
    test_layernorm(3, 50);     // C not a multiple of 32

    std::printf("== matmul (naive / gemv / tiled must all agree with the CPU)\n");
    test_matmul(1, 768, 2304);   // decode: qkv projection
    test_matmul(1, 3072, 768);   // decode: MLP down-projection
    test_matmul(37, 768, 3072);  // prefill: MLP up-projection
    test_matmul(5, 37, 300);     // awkward sizes

    std::printf("== output layer\n");
    test_lm_head(1, 768, 50257);
    test_lm_head(3, 100, 1001);

    std::printf("== elementwise\n");
    test_elementwise();
    test_embed();

    std::printf("== batch exactness (needed for exact speculative decoding)\n");
    test_batch_exactness();
    test_matmul(19, 300, 100);  // gemv across 3 row-chunks (8 + 8 + 3)

    std::printf("== attention\n");
    test_attention(0, 1, 768, 12);     // very first token
    test_attention(100, 1, 768, 12);   // decoding with a long cache
    test_attention(0, 37, 768, 12);    // prefill
    test_attention(20, 5, 768, 12);    // verifying 5 draft tokens (Phase 4)
    test_attention(10, 3, 1600, 25);   // GPT-2 XL shape

    if (g_failures) {
        std::printf("%d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::printf("all CUDA op tests passed\n");
    return 0;
}

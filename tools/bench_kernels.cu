// bench_kernels.cu — times each op on the CPU and on the GPU at GPT-2 small's
// real shapes, and prints a Markdown table.
//
//   ./build/bench_kernels > results/kernels_<gpu>.md
//
// GPU times use CUDA events (timestamps recorded on the GPU itself), averaged
// over many launches after a warm-up, since the first launch pays one-time
// setup costs.
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "../tests/device_buffer.h"
#include "gpt2_cuda.h"
#include "kernels.cuh"
#include "ops.h"

static std::vector<float> randn(size_t n, float scale) {
    static std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = nd(rng);
    return v;
}

// Average microseconds per call.
static double time_cpu(const std::function<void()>& fn, int reps) {
    fn();  // warm-up
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; i++) fn();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
}

static double time_gpu(const std::function<void()>& fn, int reps) {
    for (int i = 0; i < 3; i++) fn();  // warm-up
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < reps; i++) fn();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return 1000.0 * ms / reps;
}

// cpu_us = 0 marks the CPU row itself.
static void row(const std::string& op, const std::string& version, double us, double cpu_us) {
    char speedup[32];
    std::snprintf(speedup, sizeof speedup, "%.1f×", cpu_us > 0 ? cpu_us / us : 1.0);
    std::printf("| %s | %s | %.1f | %s |\n", op.c_str(), version.c_str(), us, speedup);
}

static void bench_matmul(const std::string& name, int T, int IC, int OC) {
    auto x = randn((size_t)T * IC, 1.0f), W = randn((size_t)IC * OC, 0.02f), b = randn(OC, 0.02f);
    std::vector<float> out((size_t)T * OC);
    DeviceBuffer<float> dx(x), dW(W), db(b), dout((size_t)T * OC);
    const int reps = T > 8 ? 20 : 100;
    double cpu = time_cpu([&] { gpt::matmul(out.data(), x.data(), W.data(), b.data(), T, IC, OC); },
                          T > 8 ? 3 : 20);
    row(name, "CPU", cpu, 0);
    row(name, "GPU naive", time_gpu([&] {
            gpt::cuda::matmul_naive(dout.get(), dx.get(), dW.get(), db.get(), T, IC, OC); }, reps), cpu);
    row(name, "GPU gemv (split-K)", time_gpu([&] {
            gpt::cuda::matmul_gemv(dout.get(), dx.get(), dW.get(), db.get(), T, IC, OC); }, reps), cpu);
    row(name, "GPU tiled (shared mem)", time_gpu([&] {
            gpt::cuda::matmul_tiled(dout.get(), dx.get(), dW.get(), db.get(), T, IC, OC); }, reps), cpu);
}

int main() {
    const int C = 768, V = 50257, NH = 12;
    std::printf("GPU: %s · GPT-2 small shapes · times in microseconds (lower is better)\n\n",
                gpt::GPT2Cuda::device_name().c_str());
    std::printf("| Operation | Version | Time (µs) | Speedup vs CPU |\n|---|---|---:|---:|\n");

    bench_matmul("QKV projection, 1 token (768→2304)", 1, C, 3 * C);
    bench_matmul("MLP down, 1 token (3072→768)", 1, 4 * C, C);
    bench_matmul("MLP up, 128-token prompt (768→3072)", 128, C, 4 * C);

    {   // output layer, one token
        auto x = randn(C, 1.0f), E = randn((size_t)V * C, 0.05f);
        std::vector<float> out(V);
        DeviceBuffer<float> dx(x), dE(E), dout(V);
        const std::string name = "Output layer, 1 token (768→50257)";
        double cpu = time_cpu([&] { gpt::matmul_transposed(out.data(), x.data(), E.data(), 1, C, V); }, 10);
        row(name, "CPU", cpu, 0);
        row(name, "GPU warp-per-row", time_gpu([&] {
                gpt::cuda::matmul_transposed(dout.get(), dx.get(), dE.get(), 1, C, V); }, 100), cpu);
    }
    {   // attention for one new token with 512 tokens already cached
        const int start = 512, n = 1;
        auto qkv = randn((size_t)3 * C, 1.0f);
        auto kc = randn((size_t)(start + n) * C, 1.0f), vc = randn((size_t)(start + n) * C, 1.0f);
        std::vector<float> out(C);
        DeviceBuffer<float> dqkv(qkv), dkc(kc), dvc(vc), dout(C);
        const std::string name = "Attention, 1 token, 512 cached";
        double cpu = time_cpu([&] {
            gpt::attention(out.data(), qkv.data(), 3 * C, kc.data(), vc.data(), start, n, C, NH); }, 50);
        row(name, "CPU", cpu, 0);
        row(name, "GPU fused", time_gpu([&] {
                gpt::cuda::attention(dout.get(), dqkv.get(), 3 * C, dkc.get(), dvc.get(), start, n, C, NH); },
                200), cpu);
    }
    {   // layernorm, one token
        auto x = randn(C, 1.0f), w = randn(C, 1.0f), b = randn(C, 1.0f);
        std::vector<float> out(C);
        DeviceBuffer<float> dx(x), dw(w), db(b), dout(C);
        const std::string name = "Layernorm, 1 token";
        double cpu = time_cpu([&] { gpt::layernorm(out.data(), x.data(), w.data(), b.data(), 1, C); }, 1000);
        row(name, "CPU", cpu, 0);
        row(name, "GPU warp-per-row", time_gpu([&] {
                gpt::cuda::layernorm(dout.get(), dx.get(), dw.get(), db.get(), 1, C); }, 1000), cpu);
    }
    std::printf("\nA kernel launch itself costs a few µs, so tiny ops (layernorm) can be\n"
                "slower on the GPU than on the CPU; big matrix work is where the GPU wins.\n");
    return 0;
}

// gpt2_cuda.cu — the GPU forward pass: the same steps as GPT2::forward_step
// in src/gpt2.cpp, with every op swapped for its CUDA kernel.
#include "gpt2_cuda.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "kernels.cuh"

namespace gpt {

static void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error in ") + what + ": " +
                                 cudaGetErrorString(err));
}

template <typename T>
static void device_alloc(T** ptr, size_t count, const char* what) {
    cuda_check(cudaMalloc(reinterpret_cast<void**>(ptr), count * sizeof(T)), what);
}

std::string GPT2Cuda::device_name() {
    int count = 0;
    cuda_check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count == 0) throw std::runtime_error("no CUDA GPU found");
    cudaDeviceProp prop;
    cuda_check(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    return prop.name;
}

GPT2Cuda::GPT2Cuda(const GPT2& cpu, int max_context) : cfg_(cpu.config()) {
    capacity_ = (max_context > 0 && max_context < cfg_.max_seq_len) ? max_context
                                                                    : cfg_.max_seq_len;
    const size_t n_params = cpu.num_parameters();
    device_alloc(&d_params_, n_params, "allocating weights");
    cuda_check(cudaMemcpy(d_params_, cpu.param_data(), n_params * sizeof(float),
                          cudaMemcpyHostToDevice),
               "copying weights to the GPU");

    // Same offsets as on the CPU: device pointer = device base + (CPU pointer - CPU base).
    const float* host_base = cpu.param_data();
    auto dev = [&](const float* host_ptr) { return d_params_ + (host_ptr - host_base); };
    wte_ = dev(cpu.wte());
    wpe_ = dev(cpu.wpe());
    lnf_w_ = dev(cpu.lnf_w());
    lnf_b_ = dev(cpu.lnf_b());
    for (int l = 0; l < cfg_.n_layer; l++) {
        const LayerWeights& h = cpu.layer(l);
        layers_.push_back({dev(h.ln1_w), dev(h.ln1_b), dev(h.attn_w), dev(h.attn_b),
                           dev(h.proj_w), dev(h.proj_b), dev(h.ln2_w), dev(h.ln2_b),
                           dev(h.fc_w), dev(h.fc_b), dev(h.fcproj_w), dev(h.fcproj_b)});
    }

    device_alloc(&d_kv_, (size_t)cfg_.n_layer * 2 * capacity_ * cfg_.n_embd, "allocating KV cache");
    ensure_buffers(64);
}

GPT2Cuda::~GPT2Cuda() {
    for (void* p : {(void*)d_params_, (void*)d_kv_, (void*)d_tokens_, (void*)d_x_,
                    (void*)d_h_, (void*)d_qkv_, (void*)d_att_, (void*)d_tmp_,
                    (void*)d_fc_, (void*)d_logits_})
        cudaFree(p);  // cudaFree(nullptr) is a no-op
}

void GPT2Cuda::ensure_buffers(int n) {
    if (n <= buf_tokens_) return;
    for (void* p : {(void*)d_tokens_, (void*)d_x_, (void*)d_h_, (void*)d_qkv_,
                    (void*)d_att_, (void*)d_tmp_, (void*)d_fc_, (void*)d_logits_})
        cudaFree(p);
    const size_t C = cfg_.n_embd, V = cfg_.vocab_size;
    device_alloc(&d_tokens_, n, "allocating buffers");
    device_alloc(&d_x_, n * C, "allocating buffers");
    device_alloc(&d_h_, n * C, "allocating buffers");
    device_alloc(&d_qkv_, n * 3 * C, "allocating buffers");
    device_alloc(&d_att_, n * C, "allocating buffers");
    device_alloc(&d_tmp_, n * C, "allocating buffers");
    device_alloc(&d_fc_, n * 4 * C, "allocating buffers");
    device_alloc(&d_logits_, n * V, "allocating buffers");
    buf_tokens_ = n;
}

void GPT2Cuda::rollback(int len) {
    if (len < 0 || len > pos_) throw std::runtime_error("rollback length out of range");
    pos_ = len;
}

void GPT2Cuda::forward_step(const std::vector<int>& new_tokens, std::vector<float>& logits) {
    const int n = (int)new_tokens.size();
    const int start = pos_;
    const int C = cfg_.n_embd, V = cfg_.vocab_size;
    if (n == 0) throw std::runtime_error("forward_step() needs at least one token");
    if (start + n > capacity_) throw std::runtime_error("context is full");
    for (int id : new_tokens)
        if (id < 0 || id >= V) throw std::runtime_error("token id out of range");
    ensure_buffers(n);

    // Only the new token ids travel to the GPU...
    cuda_check(cudaMemcpy(d_tokens_, new_tokens.data(), n * sizeof(int),
                          cudaMemcpyHostToDevice), "copying tokens");

    cuda::embed(d_x_, d_tokens_, wte_, wpe_, start, n, C);
    for (int l = 0; l < cfg_.n_layer; l++) {
        const LayerWeights& L = layers_[l];
        cuda::layernorm(d_h_, d_x_, L.ln1_w, L.ln1_b, n, C);
        cuda::matmul(d_qkv_, d_h_, L.attn_w, L.attn_b, n, C, 3 * C);
        cuda::kv_store(k_cache(l), v_cache(l), d_qkv_, start, n, C);
        cuda::attention(d_att_, d_qkv_, 3 * C, k_cache(l), v_cache(l), start, n, C, cfg_.n_head);
        cuda::matmul(d_tmp_, d_att_, L.proj_w, L.proj_b, n, C, C);
        cuda::residual_add(d_x_, d_tmp_, (size_t)n * C);

        cuda::layernorm(d_h_, d_x_, L.ln2_w, L.ln2_b, n, C);
        cuda::matmul(d_fc_, d_h_, L.fc_w, L.fc_b, n, C, 4 * C);
        cuda::gelu(d_fc_, (size_t)n * 4 * C);
        cuda::matmul(d_tmp_, d_fc_, L.fcproj_w, L.fcproj_b, n, 4 * C, C);
        cuda::residual_add(d_x_, d_tmp_, (size_t)n * C);
    }
    cuda::layernorm(d_h_, d_x_, lnf_w_, lnf_b_, n, C);
    cuda::matmul_transposed(d_logits_, d_h_, wte_, n, C, V);
    pos_ += n;

    // ...and only the logits come back. This copy also waits for every kernel
    // above to finish (kernel launches return immediately).
    logits.resize((size_t)n * V);
    cuda_check(cudaMemcpy(logits.data(), d_logits_, (size_t)n * V * sizeof(float),
                          cudaMemcpyDeviceToHost), "copying logits back");
}

}  // namespace gpt

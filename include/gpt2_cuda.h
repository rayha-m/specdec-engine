// gpt2_cuda.h — GPT-2 on an NVIDIA GPU.
//
// Weights and the KV cache live in GPU memory for the model's whole life;
// each forward_step only sends the new token ids over and brings the logits
// back. This header has no CUDA includes, so regular C++ files can use it.
#pragma once
#include <string>
#include <vector>

#include "gpt2.h"
#include "model.h"

namespace gpt {

class GPT2Cuda : public LanguageModel {
public:
    // Copies the weights of an already-loaded CPU model onto the GPU.
    // The CPU model can be destroyed afterwards.
    explicit GPT2Cuda(const GPT2& cpu_model, int max_context = 0);
    ~GPT2Cuda() override;
    GPT2Cuda(const GPT2Cuda&) = delete;
    GPT2Cuda& operator=(const GPT2Cuda&) = delete;

    const Config& config() const override { return cfg_; }
    int max_context() const override { return capacity_; }
    int cache_len() const override { return pos_; }
    void reset() override { pos_ = 0; }
    void rollback(int len) override;
    void forward_step(const std::vector<int>& new_tokens,
                      std::vector<float>& logits) override;

    // Name of GPU 0, e.g. "Tesla T4"; throws if there is no usable GPU.
    static std::string device_name();

private:
    void ensure_buffers(int n);  // grow activation buffers to fit n tokens

    Config cfg_{};
    int capacity_ = 0, pos_ = 0;

    float* d_params_ = nullptr;  // all weights, same layout as on the CPU
    const float *wte_ = nullptr, *wpe_ = nullptr, *lnf_w_ = nullptr, *lnf_b_ = nullptr;
    std::vector<LayerWeights> layers_;  // pointers into d_params_

    float* d_kv_ = nullptr;      // per layer: keys [capacity, C], values [capacity, C]
    float* k_cache(int l) const { return d_kv_ + (size_t)l * 2 * capacity_ * cfg_.n_embd; }
    float* v_cache(int l) const { return k_cache(l) + (size_t)capacity_ * cfg_.n_embd; }

    // Activation buffers, sized for `buf_tokens_` tokens.
    int buf_tokens_ = 0;
    int* d_tokens_ = nullptr;
    float *d_x_ = nullptr, *d_h_ = nullptr, *d_qkv_ = nullptr, *d_att_ = nullptr,
          *d_tmp_ = nullptr, *d_fc_ = nullptr, *d_logits_ = nullptr;
};

}  // namespace gpt

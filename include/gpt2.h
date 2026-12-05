// gpt2.h — GPT-2 on the CPU: loads weights from our binary format and runs
// the model with a KV cache.
#pragma once
#include <string>
#include <vector>

#include "model.h"

namespace gpt {

// Pointers to one transformer block's weights.
struct LayerWeights {
    const float *ln1_w, *ln1_b;       // layernorm before attention
    const float *attn_w, *attn_b;     // [C, 3C]: makes query/key/value
    const float *proj_w, *proj_b;     // [C, C]: mixes the heads back
    const float *ln2_w, *ln2_b;       // layernorm before the MLP
    const float *fc_w, *fc_b;         // [C, 4C]: MLP expand
    const float *fcproj_w, *fcproj_b; // [4C, C]: MLP contract
};

class GPT2 : public LanguageModel {
public:
    // Reads a .bin file written by scripts/gpt2_format.py. Throws on error.
    // max_context limits the KV cache size (0 = the model's max, 1024).
    explicit GPT2(const std::string& path, int max_context = 0);

    const Config& config() const override { return cfg_; }
    int max_context() const override { return capacity_; }
    int cache_len() const override { return pos_; }
    void reset() override { pos_ = 0; }
    void rollback(int len) override;
    void forward_step(const std::vector<int>& new_tokens,
                      std::vector<float>& logits) override;

    size_t num_parameters() const { return params_.size(); }

    // Read-only access to the weights, so the GPU backend can copy them.
    const float* param_data() const { return params_.data(); }
    const float* wte() const { return wte_; }
    const float* wpe() const { return wpe_; }
    const float* lnf_w() const { return lnf_w_; }
    const float* lnf_b() const { return lnf_b_; }
    const LayerWeights& layer(int l) const { return layers_[l]; }

private:
    Config cfg_{};
    std::vector<float> params_;  // every weight, in one contiguous block
    const float* wte_ = nullptr; // [V, C] token embeddings (also output layer)
    const float* wpe_ = nullptr; // [max_seq_len, C] position embeddings
    std::vector<LayerWeights> layers_;
    const float *lnf_w_ = nullptr, *lnf_b_ = nullptr;  // final layernorm

    // KV cache: per layer, keys then values, each [capacity_, C].
    std::vector<float> kv_cache_;
    int capacity_ = 0;  // max tokens the cache can hold
    int pos_ = 0;       // tokens currently cached
    float* k_cache(int layer) { return kv_cache_.data() + (size_t)layer * 2 * capacity_ * cfg_.n_embd; }
    float* v_cache(int layer) { return k_cache(layer) + (size_t)capacity_ * cfg_.n_embd; }
};

}  // namespace gpt

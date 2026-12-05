// gpt2.h — loads GPT-2 weights from our binary format and runs the model.
#pragma once
#include <string>
#include <vector>

namespace gpt {

struct Config {
    int max_seq_len;  // longest context the model supports (1024 for GPT-2)
    int vocab_size;   // number of tokens (50257 for GPT-2)
    int n_layer;      // transformer blocks (12 small, 48 XL)
    int n_head;       // attention heads per block (12 small, 25 XL)
    int n_embd;       // embedding size C (768 small, 1600 XL)
};

// The model keeps a KV cache: for every token it has already processed, it
// stores that token's attention keys and values in every layer. A new token
// then only needs its OWN computation plus a look-up into the cache, instead
// of re-running the whole sequence.
class GPT2 {
public:
    // Reads a .bin file written by scripts/gpt2_format.py. Throws on error.
    // max_context limits the KV cache size (0 = the model's max, 1024).
    explicit GPT2(const std::string& path, int max_context = 0);

    const Config& config() const { return cfg_; }
    size_t num_parameters() const { return params_.size(); }
    int max_context() const { return capacity_; }

    // ---- incremental (KV-cached) API ----

    // Number of tokens currently in the cache.
    int cache_len() const { return pos_; }
    // Forget everything; the next forward_step starts a new sequence.
    void reset() { pos_ = 0; }
    // Keep only the first `len` cached tokens and drop the rest. Speculative
    // decoding (Phase 4) uses this to throw away rejected draft tokens.
    void rollback(int len);
    // Appends `new_tokens` to the sequence and fills `logits` with
    // [new_tokens.size(), vocab]: row i predicts the token AFTER new_tokens[i].
    void forward_step(const std::vector<int>& new_tokens, std::vector<float>& logits);

    // ---- convenience ----

    // Runs a whole sequence from scratch: reset() + forward_step(tokens).
    void forward(const std::vector<int>& tokens, std::vector<float>& logits) {
        reset();
        forward_step(tokens, logits);
    }

private:
    // Pointers into params_ for one transformer block.
    struct Layer {
        const float *ln1_w, *ln1_b;      // layernorm before attention
        const float *attn_w, *attn_b;    // [C, 3C]: makes query/key/value
        const float *proj_w, *proj_b;    // [C, C]: mixes the heads back
        const float *ln2_w, *ln2_b;      // layernorm before the MLP
        const float *fc_w, *fc_b;        // [C, 4C]: MLP expand
        const float *fcproj_w, *fcproj_b;// [4C, C]: MLP contract
    };

    Config cfg_{};
    std::vector<float> params_;  // every weight, in one contiguous block
    const float* wte_ = nullptr; // [V, C] token embeddings (also output layer)
    const float* wpe_ = nullptr; // [max_seq_len, C] position embeddings
    std::vector<Layer> layers_;
    const float *lnf_w_ = nullptr, *lnf_b_ = nullptr;  // final layernorm

    // KV cache: per layer, keys then values, each [capacity_, C].
    std::vector<float> kv_cache_;
    int capacity_ = 0;  // max tokens the cache can hold
    int pos_ = 0;       // tokens currently cached
    float* k_cache(int layer) { return kv_cache_.data() + (size_t)layer * 2 * capacity_ * cfg_.n_embd; }
    float* v_cache(int layer) { return k_cache(layer) + (size_t)capacity_ * cfg_.n_embd; }
};

}  // namespace gpt

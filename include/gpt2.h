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

class GPT2 {
public:
    // Reads a .bin file written by scripts/gpt2_format.py. Throws on error.
    explicit GPT2(const std::string& path);

    const Config& config() const { return cfg_; }
    size_t num_parameters() const { return params_.size(); }

    // Runs the full model over `tokens` and fills `logits` with [T, vocab]
    // scores: row t is the model's prediction for the token AFTER tokens[t].
    // Phase 1 recomputes everything on every call (no KV cache yet).
    void forward(const std::vector<int>& tokens, std::vector<float>& logits);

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
};

}  // namespace gpt

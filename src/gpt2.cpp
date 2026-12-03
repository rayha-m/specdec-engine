// gpt2.cpp — model loading and the forward pass.
#include "gpt2.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>

#include "ops.h"

namespace gpt {

// File layout (must match scripts/gpt2_format.py):
//   256 x int32 header: [0] magic, [1] version, [2] max_seq_len,
//                       [3] vocab_size, [4] n_layer, [5] n_head, [6] n_embd
//   then every parameter as float32, in the order read below.
static constexpr int32_t kModelMagic = 0x47505432;  // "GPT2"
static constexpr int32_t kModelVersion = 1;

static size_t expected_param_count(const Config& c) {
    const size_t C = c.n_embd, V = c.vocab_size, T = c.max_seq_len;
    const size_t per_layer = 2 * C            // ln1
                             + C * 3 * C + 3 * C  // attn
                             + C * C + C          // proj
                             + 2 * C            // ln2
                             + C * 4 * C + 4 * C  // fc
                             + 4 * C * C + C;     // fcproj
    return V * C + T * C + c.n_layer * per_layer + 2 * C;
}

GPT2::GPT2(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open model file: " + path);

    int32_t header[256];
    if (std::fread(header, sizeof(int32_t), 256, f) != 256) {
        std::fclose(f);
        throw std::runtime_error("model file too short (no header): " + path);
    }
    if (header[0] != kModelMagic || header[1] != kModelVersion) {
        std::fclose(f);
        throw std::runtime_error("not a GPT-2 model file (bad magic/version)");
    }
    cfg_ = {header[2], header[3], header[4], header[5], header[6]};
    if (cfg_.n_embd % cfg_.n_head != 0) {
        std::fclose(f);
        throw std::runtime_error("n_embd must be divisible by n_head");
    }

    params_.resize(expected_param_count(cfg_));
    size_t got = std::fread(params_.data(), sizeof(float), params_.size(), f);
    // Make sure there is nothing left over: a size mismatch means the file
    // and this loader disagree about the layout.
    char extra;
    bool trailing = std::fread(&extra, 1, 1, f) == 1;
    std::fclose(f);
    if (got != params_.size() || trailing)
        throw std::runtime_error("model file size does not match its header");

    // Hand out pointers into the big parameter block, in file order.
    const float* p = params_.data();
    auto take = [&p](size_t n) { const float* r = p; p += n; return r; };
    const size_t C = cfg_.n_embd;
    wte_ = take((size_t)cfg_.vocab_size * C);
    wpe_ = take((size_t)cfg_.max_seq_len * C);
    layers_.resize(cfg_.n_layer);
    for (Layer& L : layers_) {
        L.ln1_w = take(C);        L.ln1_b = take(C);
        L.attn_w = take(C * 3 * C); L.attn_b = take(3 * C);
        L.proj_w = take(C * C);   L.proj_b = take(C);
        L.ln2_w = take(C);        L.ln2_b = take(C);
        L.fc_w = take(C * 4 * C); L.fc_b = take(4 * C);
        L.fcproj_w = take(4 * C * C); L.fcproj_b = take(C);
    }
    lnf_w_ = take(C);
    lnf_b_ = take(C);
}

void GPT2::forward(const std::vector<int>& tokens, std::vector<float>& logits) {
    const int T = (int)tokens.size();
    const int C = cfg_.n_embd, V = cfg_.vocab_size;
    if (T == 0) throw std::runtime_error("forward() needs at least one token");
    if (T > cfg_.max_seq_len) throw std::runtime_error("sequence too long");

    // Working buffers ("activations").
    std::vector<float> x((size_t)T * C);       // the residual stream
    std::vector<float> h((size_t)T * C);       // layernorm output
    std::vector<float> qkv((size_t)T * 3 * C);
    std::vector<float> att((size_t)T * C);
    std::vector<float> tmp((size_t)T * C);
    std::vector<float> fc((size_t)T * 4 * C);

    // 1. Embed: each token's vector + its position's vector.
    for (int t = 0; t < T; t++) {
        const int id = tokens[t];
        if (id < 0 || id >= V) throw std::runtime_error("token id out of range");
        const float* te = wte_ + (size_t)id * C;
        const float* pe = wpe_ + (size_t)t * C;
        for (int i = 0; i < C; i++) x[(size_t)t * C + i] = te[i] + pe[i];
    }

    // 2. Run every transformer block.
    for (const Layer& L : layers_) {
        // Attention sub-block: x = x + proj(attention(qkv(layernorm(x))))
        layernorm(h.data(), x.data(), L.ln1_w, L.ln1_b, T, C);
        matmul(qkv.data(), h.data(), L.attn_w, L.attn_b, T, C, 3 * C);
        attention(att.data(), qkv.data(), T, C, cfg_.n_head);
        matmul(tmp.data(), att.data(), L.proj_w, L.proj_b, T, C, C);
        residual_add(x.data(), tmp.data(), x.size());

        // MLP sub-block: x = x + fcproj(gelu(fc(layernorm(x))))
        layernorm(h.data(), x.data(), L.ln2_w, L.ln2_b, T, C);
        matmul(fc.data(), h.data(), L.fc_w, L.fc_b, T, C, 4 * C);
        gelu(fc.data(), fc.size());
        matmul(tmp.data(), fc.data(), L.fcproj_w, L.fcproj_b, T, 4 * C, C);
        residual_add(x.data(), tmp.data(), x.size());
    }

    // 3. Final layernorm, then score every vocabulary token.
    layernorm(h.data(), x.data(), lnf_w_, lnf_b_, T, C);
    logits.resize((size_t)T * V);
    matmul_transposed(logits.data(), h.data(), wte_, T, C, V);
}

}  // namespace gpt

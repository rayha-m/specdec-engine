// model.h — the interface every backend (CPU, GPU) implements.
//
// The command-line tool, the tests and (in Phase 4) the speculative decoder
// only talk to a LanguageModel, so they work the same whether the math runs
// on the CPU or on an NVIDIA GPU.
#pragma once
#include <vector>

namespace gpt {

struct Config {
    int max_seq_len;  // longest context the model supports (1024 for GPT-2)
    int vocab_size;   // number of tokens (50257 for GPT-2)
    int n_layer;      // transformer blocks (12 small, 48 XL)
    int n_head;       // attention heads per block (12 small, 25 XL)
    int n_embd;       // embedding size C (768 small, 1600 XL)
};

// A model with a KV cache: for every token it has already processed, it
// stores that token's attention keys and values in every layer, so a new
// token only needs its OWN computation plus a look-up into the cache.
class LanguageModel {
public:
    virtual ~LanguageModel() = default;

    virtual const Config& config() const = 0;
    // Max tokens the KV cache can hold.
    virtual int max_context() const = 0;
    // Number of tokens currently in the cache.
    virtual int cache_len() const = 0;
    // Forget everything; the next forward_step starts a new sequence.
    virtual void reset() = 0;
    // Keep only the first `len` cached tokens and drop the rest. Speculative
    // decoding uses this to throw away rejected draft tokens.
    virtual void rollback(int len) = 0;
    // Appends `new_tokens` to the sequence and fills `logits` (on the CPU)
    // with [new_tokens.size(), vocab]: row i predicts the token AFTER
    // new_tokens[i].
    virtual void forward_step(const std::vector<int>& new_tokens,
                              std::vector<float>& logits) = 0;

    // Runs a whole sequence from scratch: reset() + forward_step(tokens).
    void forward(const std::vector<int>& tokens, std::vector<float>& logits) {
        reset();
        forward_step(tokens, logits);
    }
};

}  // namespace gpt

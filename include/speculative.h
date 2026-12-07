// speculative.h — speculative decoding: a small "draft" model guesses k
// tokens ahead, and the big "target" model checks all k guesses in ONE pass.
//
// Why it's faster: generating a token with a big model is limited by reading
// its weights from memory, not by the math. Checking k+1 tokens in one pass
// reads the weights once, so it costs about the same as generating 1 token.
// Every guess the target agrees with is a token gained for free.
//
// Why the output doesn't get worse:
//   greedy (temperature 0): a guess is kept only if it IS the target's top
//     token, so the text is exactly what the target alone would write.
//   sampling (temperature > 0): guesses are accepted with probability
//     min(1, p_target / p_draft) and, on rejection, replaced by a sample from
//     the leftover distribution max(0, p_target - p_draft). This makes every
//     token follow the target's own distribution exactly
//     (Leviathan et al. 2023, "Fast Inference from Transformers via
//     Speculative Decoding").
#pragma once
#include <functional>
#include <random>
#include <vector>

#include "model.h"

namespace gpt {

struct SpecStats {
    long drafted = 0;        // guesses the draft model made
    long accepted = 0;       // guesses the target agreed with
    long target_passes = 0;  // target forward passes (each checks one batch)
    long generated = 0;      // tokens produced
    double draft_secs = 0, target_secs = 0;

    double acceptance_rate() const { return drafted ? (double)accepted / drafted : 0; }
    // Without speculation this would be exactly 1.
    double tokens_per_target_pass() const {
        return target_passes ? (double)generated / target_passes : 0;
    }
};

using TokenCallback = std::function<void(int)>;

class SpeculativeDecoder {
public:
    // k = guesses per round. Keep k <= 7 for exact greedy output: the target
    // then checks k+1 <= 8 tokens per batch, the size the GPU kernels handle
    // bit-exactly.
    SpeculativeDecoder(LanguageModel& draft, LanguageModel& target, int k,
                       float temperature = 0.0f, unsigned seed = 42);

    // Generates up to n tokens after `prompt` (fewer if the context fills
    // up). Calls on_token for every token as soon as it's final.
    std::vector<int> generate(const std::vector<int>& prompt, int n,
                              const TokenCallback& on_token = {});

    const SpecStats& stats() const { return stats_; }

private:
    int pick(const float* logits);  // argmax, or a sample at temperature_
    void probs(const float* logits, std::vector<float>& p) const;  // softmax(logits / T)
    int sample(const std::vector<float>& p);

    LanguageModel& draft_;
    LanguageModel& target_;
    int k_;
    float temperature_;
    std::mt19937 rng_;
    SpecStats stats_;
};

// Ordinary one-token-at-a-time generation with a single model: the baseline
// that speculative decoding is measured against (and, for greedy, must match).
std::vector<int> generate_plain(LanguageModel& model, const std::vector<int>& prompt,
                                int n, float temperature = 0.0f, unsigned seed = 42,
                                const TokenCallback& on_token = {});

}  // namespace gpt

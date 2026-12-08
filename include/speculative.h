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

// Rules that reshape the target's scores before a token is chosen, to stop
// greedy GPT-2 from looping ("It's a great school. It's a great school...").
// Each rule depends only on the scores and the text so far, so the target
// alone and the target checking draft guesses still make identical choices.
struct SamplingRules {
    // CTRL-style penalty (Keskar et al. 2019): every token already in the
    // text has its score divided by this (if positive) or multiplied by it
    // (if negative), making it less likely. 1 = off; 1.2 is typical.
    float repetition_penalty = 1.0f;
    // Never repeat any phrase of this many tokens: a token that would
    // complete an n-token phrase already in the text is forbidden. 0 = off.
    int no_repeat_ngram = 0;

    bool active() const { return repetition_penalty != 1.0f || no_repeat_ngram > 0; }
};

// Applies `rules` to one row of V logits, given every token before the one
// being predicted (prompt + output so far).
void apply_rules(float* logits, int V, const std::vector<int>& context,
                 const SamplingRules& rules);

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

// What happened in one draft-then-verify round (for streaming / visualizing).
struct RoundInfo {
    std::vector<int> guesses;  // the draft's k guesses, in order
    int accepted = 0;          // how many leading guesses the target accepted
    int next = -1;             // the target's own token after them
    bool bonus = false;        // true if all k were accepted, so `next` is a
                               // free extra token rather than a correction
    // Of the above, how many tokens were actually output this round; less
    // than accepted + 1 only when the requested length ran out mid-round.
    int emitted = 0;
};
using RoundCallback = std::function<void(const RoundInfo&)>;

class SpeculativeDecoder {
public:
    // k = guesses per round. Keep k <= 7 for exact greedy output: the target
    // then checks k+1 <= 8 tokens per batch, the size the GPU kernels handle
    // bit-exactly.
    SpeculativeDecoder(LanguageModel& draft, LanguageModel& target, int k,
                       float temperature = 0.0f, unsigned seed = 42,
                       SamplingRules rules = {});

    // Generates up to n tokens after `prompt` (fewer if the context fills
    // up). Calls on_token for every token as soon as it's final.
    // on_round (optional) is called once per round, before that round's
    // tokens go to on_token.
    std::vector<int> generate(const std::vector<int>& prompt, int n,
                              const TokenCallback& on_token = {},
                              const RoundCallback& on_round = {});

    const SpecStats& stats() const { return stats_; }

private:
    int pick(const float* logits);  // argmax, or a sample at temperature_
    void probs(const float* logits, std::vector<float>& p) const;  // softmax(logits / T)
    int sample(const std::vector<float>& p);

    LanguageModel& draft_;
    LanguageModel& target_;
    int k_;
    float temperature_;
    SamplingRules rules_;
    std::mt19937 rng_;
    SpecStats stats_;
};

// Ordinary one-token-at-a-time generation with a single model: the baseline
// that speculative decoding is measured against (and, for greedy, must match).
std::vector<int> generate_plain(LanguageModel& model, const std::vector<int>& prompt,
                                int n, float temperature = 0.0f, unsigned seed = 42,
                                const TokenCallback& on_token = {},
                                const SamplingRules& rules = {});

}  // namespace gpt

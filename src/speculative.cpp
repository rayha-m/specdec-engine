// speculative.cpp — see speculative.h for the idea and the guarantees.
//
// Bookkeeping convention: `tokens` holds every FINAL token (prompt +
// output). Each model's KV cache holds some prefix of `tokens`; at the start
// of a round, each model first processes whatever final tokens it hasn't
// seen yet ("pending"), which is always at least the newest token.
#include "speculative.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace gpt {

namespace {

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

int argmax(const float* x, int n) {
    int best = 0;
    for (int i = 1; i < n; i++)
        if (x[i] > x[best]) best = i;  // ties go to the lowest id, everywhere
    return best;
}

void softmax_temp(const float* logits, int V, float temperature, std::vector<float>& p) {
    p.resize(V);
    float maxv = logits[0];
    for (int i = 1; i < V; i++) maxv = std::max(maxv, logits[i]);
    double sum = 0;
    for (int i = 0; i < V; i++) {
        p[i] = std::exp((logits[i] - maxv) / temperature);
        sum += p[i];
    }
    for (int i = 0; i < V; i++) p[i] = (float)(p[i] / sum);
}

int sample_from(const std::vector<float>& p, std::mt19937& rng) {
    double total = 0;
    for (float x : p) total += x;
    std::uniform_real_distribution<double> u(0.0, total);
    double r = u(rng), cum = 0;
    int last_nonzero = 0;
    for (int i = 0; i < (int)p.size(); i++) {
        if (p[i] <= 0) continue;
        cum += p[i];
        last_nonzero = i;
        if (r < cum) return i;
    }
    return last_nonzero;  // only reachable through rounding
}

}  // namespace

// ---------------------------------------------------------------------------

void apply_rules(float* logits, int V, const std::vector<int>& context,
                 const SamplingRules& rules) {
    if (rules.repetition_penalty != 1.0f) {
        // Each distinct token in the text is penalized once, however often it appears.
        std::vector<char> seen(V, 0);
        for (int t : context) {
            if (t < 0 || t >= V || seen[t]) continue;
            seen[t] = 1;
            float& x = logits[t];
            x = x > 0 ? x / rules.repetition_penalty : x * rules.repetition_penalty;
        }
    }
    const int n = rules.no_repeat_ngram;
    const int len = (int)context.size();
    if (n > 0 && len >= n - 1) {
        // The last n-1 tokens; wherever they appeared before, the token that
        // followed them then is forbidden now (it would repeat an n-gram).
        const int* tail = context.data() + len - (n - 1);
        for (int i = 0; i + n - 1 < len; i++) {
            if (std::equal(tail, tail + n - 1, context.data() + i)) {
                const int banned = context[i + n - 1];
                if (banned >= 0 && banned < V) logits[banned] = -INFINITY;
            }
        }
    }
}

SpeculativeDecoder::SpeculativeDecoder(LanguageModel& draft, LanguageModel& target, int k,
                                       float temperature, unsigned seed, SamplingRules rules)
    : draft_(draft), target_(target), k_(k), temperature_(temperature), rules_(rules), rng_(seed) {
    if (k < 1) throw std::runtime_error("k must be at least 1");
    if (draft.config().vocab_size != target.config().vocab_size)
        throw std::runtime_error("draft and target models must share a vocabulary");
}

void SpeculativeDecoder::probs(const float* logits, std::vector<float>& p) const {
    softmax_temp(logits, target_.config().vocab_size, temperature_, p);
}

int SpeculativeDecoder::sample(const std::vector<float>& p) { return sample_from(p, rng_); }

int SpeculativeDecoder::pick(const float* logits) {
    if (temperature_ <= 0) return argmax(logits, target_.config().vocab_size);
    std::vector<float> p;
    probs(logits, p);
    return sample(p);
}

std::vector<int> SpeculativeDecoder::generate(const std::vector<int>& prompt, int n,
                                              const TokenCallback& on_token,
                                              const RoundCallback& on_round) {
    if (prompt.empty()) throw std::runtime_error("prompt must not be empty");
    const int V = target_.config().vocab_size;
    const bool greedy = temperature_ <= 0;
    stats_ = {};
    draft_.reset();
    target_.reset();

    std::vector<int> tokens = prompt, out;
    std::vector<float> draft_logits, target_logits, p, leftover;
    std::vector<std::vector<float>> q(k_);  // draft distributions (sampling only)
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);

    auto emit = [&](int t) {
        tokens.push_back(t);
        out.push_back(t);
        stats_.generated++;
        if (on_token) on_token(t);
    };

    while ((int)out.size() < n) {
        const int base = (int)tokens.size();
        // Shrink k near the end of the context so both caches still fit.
        // The target must at least fit the newest token (room >= 0); with no
        // room for guesses (k = 0) the round is a plain target step, so the
        // output runs exactly as long as the target alone would.
        const int target_room = target_.max_context() - base;
        if (target_room < 0) break;  // context full
        const int k = std::max(0, std::min({k_, target_room, draft_.max_context() - base + 1}));

        // ---- 1. Draft: guess k tokens, one at a time (the draft is cheap).
        auto t0 = Clock::now();
        std::vector<int> guesses;
        if (k > 0) {
        std::vector<int> pending_d(tokens.begin() + draft_.cache_len(), tokens.end());
        draft_.forward_step(pending_d, draft_logits);
        float* row = draft_logits.data() + (pending_d.size() - 1) * (size_t)V;
        std::vector<int> draft_context = tokens;  // grows with each guess
        for (int i = 0; i < k; i++) {
            // The draft follows the same rules, so its guesses match the
            // target's (rule-adjusted) choices more often.
            if (rules_.active()) apply_rules(row, V, draft_context, rules_);
            int g;
            if (greedy) {
                g = argmax(row, V);
            } else {
                probs(row, q[i]);
                g = sample(q[i]);
            }
            guesses.push_back(g);
            draft_context.push_back(g);
            if (i < k - 1) {
                draft_.forward_step({g}, draft_logits);
                row = draft_logits.data();
            }
        }
        }  // k > 0
        stats_.draft_secs += seconds_since(t0);

        // ---- 2. Target: check every guess in ONE forward pass.
        // Input = pending final tokens + the k guesses. Output row P-1+i is
        // the target's prediction for guess i; row P-1+k predicts the token
        // after the last guess (a free "bonus" token if all are accepted).
        auto t1 = Clock::now();
        std::vector<int> verify(tokens.begin() + target_.cache_len(), tokens.end());
        const int P = (int)verify.size();
        verify.insert(verify.end(), guesses.begin(), guesses.end());
        target_.forward_step(verify, target_logits);
        stats_.target_passes++;
        stats_.target_secs += seconds_since(t1);
        auto target_row = [&](int i) { return target_logits.data() + (size_t)(P - 1 + i) * V; };

        // ---- 3. Accept guesses until the first disagreement.
        // Row i is judged exactly as the target alone would judge it: the
        // rules see the final tokens plus guesses 0..i-1, nothing more.
        std::vector<int> target_context = tokens;
        auto judged_row = [&](int i) {
            float* r = target_row(i);
            if (rules_.active()) apply_rules(r, V, target_context, rules_);
            return r;
        };
        int n_acc = 0, next = -1;
        for (int i = 0; i < k; i++) {
            const float* r = judged_row(i);
            const int g = guesses[i];
            if (greedy) {
                const int best = argmax(r, V);
                if (best == g) { n_acc++; target_context.push_back(g); continue; }
                next = best;  // the target's own choice replaces the bad guess
                break;
            }
            probs(r, p);
            if (uniform(rng_) < std::min(1.0f, p[g] / q[i][g])) {
                n_acc++;
                target_context.push_back(g);
                continue;
            }
            // Rejected: sample from what the target wanted beyond the draft.
            leftover.assign(V, 0.0f);
            double mass = 0;
            for (int v = 0; v < V; v++) {
                leftover[v] = std::max(0.0f, p[v] - q[i][v]);
                mass += leftover[v];
            }
            next = sample(mass > 0 ? leftover : p);
            break;
        }
        if (n_acc == k) next = pick(judged_row(k));  // all accepted: bonus token
        stats_.drafted += k;
        stats_.accepted += n_acc;

        // ---- 4. Commit, then roll both caches back to final tokens only.
        const int room = n - (int)out.size();
        if (on_round) {
            RoundInfo info;
            info.guesses = guesses;
            info.accepted = n_acc;
            info.next = next;
            info.bonus = k > 0 && n_acc == k;
            info.emitted = std::min(room, n_acc + 1);
            on_round(info);
        }
        for (int i = 0; i < n_acc && (int)out.size() < n; i++) emit(guesses[i]);
        if ((int)out.size() < n) emit(next);
        target_.rollback(base + n_acc);  // `next` is pending for the next round
        draft_.rollback(std::min(draft_.cache_len(), base + n_acc));
    }
    return out;
}

// ---------------------------------------------------------------------------

std::vector<int> generate_plain(LanguageModel& model, const std::vector<int>& prompt,
                                int n, float temperature, unsigned seed,
                                const TokenCallback& on_token, const SamplingRules& rules) {
    if (prompt.empty()) throw std::runtime_error("prompt must not be empty");
    const int V = model.config().vocab_size;
    std::mt19937 rng(seed);
    std::vector<float> logits, p;
    std::vector<int> out;
    model.forward(prompt, logits);
    float* row = logits.data() + (prompt.size() - 1) * (size_t)V;
    std::vector<int> context = prompt;  // everything before the next token
    while ((int)out.size() < n) {
        if (rules.active()) apply_rules(row, V, context, rules);
        int t;
        if (temperature <= 0) {
            t = argmax(row, V);
        } else {
            softmax_temp(row, V, temperature, p);
            t = sample_from(p, rng);
        }
        out.push_back(t);
        context.push_back(t);
        if (on_token) on_token(t);
        if ((int)out.size() == n || model.cache_len() >= model.max_context()) break;
        model.forward_step({t}, logits);
        row = logits.data();
    }
    return out;
}

}  // namespace gpt

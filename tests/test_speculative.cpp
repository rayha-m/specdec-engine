// test_speculative.cpp — checks speculative decoding's guarantees on tiny models.
//
//   ./build/test_speculative TARGET.bin DRAFT.bin
//
// 1. Greedy: output is IDENTICAL to the target model decoding alone, for
//    every k from 1 to 7 (and the draft is neither always right nor always
//    wrong, so both the accept and the reject paths run).
// 2. Self-draft: a draft that IS the target gets 100% of guesses accepted.
// 3. Context limit: running into the end of the context stops cleanly.
// 4. Sampling: generated tokens follow the TARGET's probability distribution
//    (checked statistically on the 1st and 2nd tokens). The test also checks
//    that it is sensitive enough to catch a broken algorithm.
// 5. Anti-repetition rules (repetition penalty, no-repeat n-gram): greedy
//    output is still identical to the target alone, no 3-token phrase ever
//    repeats, and sampling still follows the rule-adjusted distribution.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "gpt2.h"
#include "speculative.h"

static int g_failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%-62s %s\n", what.c_str(), ok ? "PASS" : "FAIL");
    if (!ok) g_failures++;
}

static std::vector<float> softmax(const float* x, int n, float temp) {
    std::vector<float> p(n);
    float m = x[0];
    for (int i = 1; i < n; i++) m = std::fmax(m, x[i]);
    double s = 0;
    for (int i = 0; i < n; i++) s += p[i] = std::exp((x[i] - m) / temp);
    for (float& v : p) v = (float)(v / s);
    return p;
}

// Total variation distance: half the summed absolute difference; 0 = same
// distribution, 1 = no overlap.
static double tv(const std::vector<double>& a, const std::vector<float>& b) {
    double d = 0;
    for (size_t i = 0; i < a.size(); i++) d += std::fabs(a[i] - b[i]);
    return d / 2;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_speculative TARGET.bin DRAFT.bin\n");
        return 2;
    }
    gpt::GPT2 target(argv[1]), draft(argv[2]), target_copy(argv[1]);
    const int V = target.config().vocab_size;
    const std::vector<std::vector<int>> prompts = {{5, 17, 42}, {1}, {90, 3, 3, 60, 12, 7}};

    // ---- 1. greedy exactness
    std::printf("== greedy: speculative output must equal the target's own output\n");
    long drafted = 0, accepted = 0;
    for (int k = 1; k <= 7; k++) {
        bool same = true;
        for (const auto& prompt : prompts) {
            auto plain = gpt::generate_plain(target, prompt, 40);
            gpt::SpeculativeDecoder spec(draft, target, k);
            auto fast = spec.generate(prompt, 40);
            same &= fast == plain;
            drafted += spec.stats().drafted;
            accepted += spec.stats().accepted;
        }
        check(same, "k=" + std::to_string(k) + ": identical to target alone (3 prompts x 40 tokens)");
    }
    const double rate = (double)accepted / drafted;
    std::printf("   (noisy draft's acceptance rate: %.0f%%)\n", 100 * rate);
    check(rate > 0.05 && rate < 0.95, "both accepted and rejected guesses were exercised");

    // ---- 1b. round reports describe exactly the tokens produced
    {
        gpt::SpeculativeDecoder spec(draft, target, 3);
        std::vector<int> rebuilt;
        bool consistent = true;
        auto out = spec.generate(prompts[0], 37, {}, [&](const gpt::RoundInfo& r) {
            consistent &= r.accepted <= (int)r.guesses.size() && r.emitted <= r.accepted + 1;
            consistent &= r.bonus == (r.accepted == (int)r.guesses.size());
            for (int i = 0; i < r.emitted; i++)
                rebuilt.push_back(i < r.accepted ? r.guesses[i] : r.next);
        });
        check(consistent && rebuilt == out && out.size() == 37,
              "round reports rebuild the exact output (37 tokens, ends mid-round)");
    }

    // ---- 2. self-draft
    {
        gpt::SpeculativeDecoder spec(target_copy, target, 4);
        auto out = spec.generate(prompts[0], 40);
        check(spec.stats().acceptance_rate() == 1.0 &&
                  out == gpt::generate_plain(target, prompts[0], 40),
              "draft == target: 100% accepted, same output");
        check(spec.stats().tokens_per_target_pass() > 4.9,
              "draft == target: k+1 = 5 tokens per target pass");
    }

    // ---- 3. context limit (tiny models hold 64 tokens)
    {
        bool same = true;
        size_t length = 0;
        for (int k = 1; k <= 7; k++) {  // every k reaches the limit differently
            gpt::SpeculativeDecoder spec_k(draft, target, k);
            for (const auto& prompt : prompts) {
                auto fast = spec_k.generate(prompt, 500);
                auto plain = gpt::generate_plain(target, prompt, 500);
                same &= fast == plain;
                length = plain.size();
            }
        }
        check(same, "at the context limit: same tokens AND same length as the target alone (" +
                        std::to_string(length) + " tokens), every k");
    }

    // ---- 4. sampling follows the target's distribution
    std::printf("== sampling (temperature 0.7): tokens must follow the TARGET's distribution\n");
    {
        const float temp = 0.7f;
        const std::vector<int> prompt = {5, 17, 42};
        std::vector<float> logits, dlogits;

        // Exact distributions, computed directly from the models.
        target.forward(prompt, logits);
        auto p1 = softmax(logits.data() + 2 * (size_t)V, V, temp);  // target, 1st token
        draft.forward(prompt, dlogits);
        auto q1 = softmax(dlogits.data() + 2 * (size_t)V, V, temp);  // draft, 1st token
        std::vector<float> p2(V, 0.0f);  // target, 2nd token (averaged over the 1st)
        for (int t1 = 0; t1 < V; t1++) {
            std::vector<int> ctx = prompt;
            ctx.push_back(t1);
            target.forward(ctx, logits);
            auto cond = softmax(logits.data() + 3 * (size_t)V, V, temp);
            for (int v = 0; v < V; v++) p2[v] += p1[t1] * cond[v];
        }

        // Empirical distributions from speculative decoding.
        const int N = 40000;
        std::vector<double> e1(V, 0), e2(V, 0);
        gpt::SpeculativeDecoder spec(draft, target, 3, temp, /*seed=*/7);
        for (int i = 0; i < N; i++) {
            auto out = spec.generate(prompt, 2);
            e1[out[0]] += 1.0 / N;
            e2[out[1]] += 1.0 / N;
        }
        const double tv1 = tv(e1, p1), tv2 = tv(e2, p2);
        std::vector<double> q1d(q1.begin(), q1.end());
        const double tv_broken = tv(q1d, p1);  // what "always trust the draft" would give
        std::printf("   distance from target, 1st token: %.3f   2nd token: %.3f   "
                    "(a broken decoder that trusts the draft: %.3f)\n", tv1, tv2, tv_broken);
        const double limit = 0.04;  // sampling noise with N = 40000 is about 0.01-0.015
        check(tv1 < limit, "1st token follows the target's distribution");
        check(tv2 < limit, "2nd token follows the target's distribution");
        check(tv_broken > 3 * limit, "the test is sensitive enough to catch a broken decoder");
    }

    // ---- 5. anti-repetition rules
    std::printf("== anti-repetition rules (penalty 1.3, no repeated 3-token phrase)\n");
    {
        gpt::SamplingRules rules;
        rules.repetition_penalty = 1.3f;
        rules.no_repeat_ngram = 3;
        bool same_all = true, changed = false, no_repeats = true;
        for (int k = 1; k <= 7; k++) {
            for (const auto& prompt : prompts) {
                auto plain = gpt::generate_plain(target, prompt, 40, 0.0f, 42, {}, rules);
                gpt::SpeculativeDecoder spec(draft, target, k, 0.0f, 42, rules);
                same_all &= spec.generate(prompt, 40) == plain;
                if (k == 1) {
                    changed |= plain != gpt::generate_plain(target, prompt, 40);
                    std::vector<int> all = prompt;
                    all.insert(all.end(), plain.begin(), plain.end());
                    for (size_t i = 0; i + 3 <= all.size(); i++)
                        for (size_t j = i + 1; j + 3 <= all.size(); j++)
                            if (std::equal(all.begin() + i, all.begin() + i + 3, all.begin() + j))
                                no_repeats = false;
                }
            }
        }
        check(same_all, "with the rules on: identical to target alone, every k = 1..7");
        check(changed, "the rules actually change the output");
        check(no_repeats, "no 3-token phrase appears twice (prompt included)");

        // Sampling with the rules: must follow the rule-adjusted target distribution.
        const float temp = 0.7f;
        // Pick the prompt {5, 17, c, 5, 17} where the rules matter most (e.g.
        // the n-gram rule bans the model's favourite next token, c), so this
        // test can tell "rules applied" from "rules ignored".
        std::vector<float> logits;
        std::vector<int> prompt;
        std::vector<float> plain_p1, p1;
        double best_gap = -1;
        for (int c = 0; c < V; c++) {
            std::vector<int> cand = {5, 17, c, 5, 17};
            target.forward(cand, logits);
            std::vector<float> row(logits.end() - V, logits.end());
            auto before = softmax(row.data(), V, temp);
            gpt::apply_rules(row.data(), V, cand, rules);
            auto after = softmax(row.data(), V, temp);
            std::vector<double> bd(before.begin(), before.end());
            const double gap = tv(bd, after);
            if (gap > best_gap) { best_gap = gap; prompt = cand; plain_p1 = before; p1 = after; }
        }
        std::vector<float> p2(V, 0.0f);
        for (int t1 = 0; t1 < V; t1++) {
            if (p1[t1] == 0) continue;  // forbidden by the n-gram rule
            std::vector<int> ctx = prompt;
            ctx.push_back(t1);
            target.forward(ctx, logits);
            std::vector<float> r(logits.end() - V, logits.end());
            gpt::apply_rules(r.data(), V, ctx, rules);
            auto cond = softmax(r.data(), V, temp);
            for (int v = 0; v < V; v++) p2[v] += p1[t1] * cond[v];
        }
        const int N = 40000;
        std::vector<double> e1(V, 0), e2(V, 0);
        gpt::SpeculativeDecoder spec(draft, target, 3, temp, 11, rules);
        for (int i = 0; i < N; i++) {
            auto out = spec.generate(prompt, 2);
            e1[out[0]] += 1.0 / N;
            e2[out[1]] += 1.0 / N;
        }
        std::vector<double> pd(plain_p1.begin(), plain_p1.end());
        const double tv1 = tv(e1, p1), tv2 = tv(e2, p2), tv_rules = tv(pd, p1);
        std::printf("   distance from rule-adjusted target, 1st token: %.3f   2nd: %.3f   "
                    "(ignoring the rules would give: %.3f)\n", tv1, tv2, tv_rules);
        check(tv1 < 0.04 && tv2 < 0.04, "sampling with the rules follows the rule-adjusted distribution");
        check(tv_rules > 0.12, "the rules change the distribution enough for this to be a real test");
    }

    if (g_failures) {
        std::printf("%d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::printf("all speculative decoding tests passed\n");
    return 0;
}

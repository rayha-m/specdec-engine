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
        gpt::SpeculativeDecoder spec(draft, target, 5);
        auto fast = spec.generate(prompts[0], 500);
        auto plain = gpt::generate_plain(target, prompts[0], 500);
        bool prefix = !fast.empty() && fast.size() <= plain.size() &&
                      std::equal(fast.begin(), fast.end(), plain.begin());
        check(prefix && fast.size() >= 55, "running into the context limit stops cleanly (" +
                                                std::to_string(fast.size()) + " tokens)");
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

    if (g_failures) {
        std::printf("%d check(s) FAILED\n", g_failures);
        return 1;
    }
    std::printf("all speculative decoding tests passed\n");
    return 0;
}

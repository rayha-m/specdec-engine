// bench_speculative.cpp — measures speculative decoding against the target
// model decoding alone, for k = 1 .. k_max, and prints a Markdown table.
//
//   ./build/bench_speculative --target models/gpt2-xl.bin --draft models/gpt2.bin
//       --gpu -n 64 -i "ids of prompt 1" -i "ids of prompt 2" ...
//
// Usually run through scripts/bench_speculative.py, which turns text prompts
// into ids. Models are loaded ONCE and reused for every row (loading GPT-2 XL
// takes much longer than generating with it).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpt2.h"
#include "speculative.h"
#ifdef SPECDEC_CUDA
#include "gpt2_cuda.h"
#endif

using Clock = std::chrono::steady_clock;

static std::unique_ptr<gpt::LanguageModel> load(const std::string& path, bool gpu) {
    auto cpu = std::make_unique<gpt::GPT2>(path);
    std::fprintf(stderr, "loaded %s (%.0fM params)\n", path.c_str(), cpu->num_parameters() / 1e6);
    if (!gpu) return cpu;
#ifdef SPECDEC_CUDA
    return std::make_unique<gpt::GPT2Cuda>(*cpu);  // CPU copy is freed on return
#else
    throw std::runtime_error("--gpu needs a CUDA build");
#endif
}

// Tokens before the first difference: once two greedy outputs differ,
// everything after naturally differs too.
static size_t common_prefix(const std::vector<int>& a, const std::vector<int>& b) {
    size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) i++;
    return i;
}

int main(int argc, char** argv) {
    std::string target_path, draft_path;
    bool gpu = false;
    int n = 64, k_max = 7;
    gpt::SamplingRules rules;
    std::vector<std::vector<int>> prompts;
    for (int i = 1; i < argc; i++) {
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value after ") + argv[i]);
            return argv[++i];
        };
        if (!std::strcmp(argv[i], "--target")) target_path = next();
        else if (!std::strcmp(argv[i], "--draft")) draft_path = next();
        else if (!std::strcmp(argv[i], "--gpu")) gpu = true;
        else if (!std::strcmp(argv[i], "-n")) n = std::atoi(next());
        else if (!std::strcmp(argv[i], "--k-max")) k_max = std::atoi(next());
        else if (!std::strcmp(argv[i], "--rep-penalty")) rules.repetition_penalty = (float)std::atof(next());
        else if (!std::strcmp(argv[i], "--no-repeat")) rules.no_repeat_ngram = std::atoi(next());
        else if (!std::strcmp(argv[i], "-i")) {
            std::string s = next();
            for (char& c : s) if (c == ',') c = ' ';
            std::istringstream ss(s);
            prompts.emplace_back();
            for (int id; ss >> id;) prompts.back().push_back(id);
        } else {
            std::fprintf(stderr, "unknown option %s\n", argv[i]);
            return 2;
        }
    }
    if (target_path.empty() || draft_path.empty() || prompts.empty()) {
        std::fprintf(stderr, "usage: bench_speculative --target T.bin --draft D.bin "
                             "[--gpu] [-n 64] [--k-max 7] -i \"ids\" [-i \"ids\" ...]\n");
        return 2;
    }

    try {
        std::string device = "CPU";
#ifdef SPECDEC_CUDA
        if (gpu) device = gpt::GPT2Cuda::device_name();
#endif
        auto target = load(target_path, gpu);
        auto draft = load(draft_path, gpu);
        gpt::generate_plain(*target, prompts[0], 8, 0.0f, 42, {}, rules);  // warm-up
        gpt::generate_plain(*draft, prompts[0], 8, 0.0f, 42, {}, rules);

        // Baselines: each model decoding alone.
        auto run_plain = [&](gpt::LanguageModel& m, std::vector<std::vector<int>>* outs) {
            auto t0 = Clock::now();
            long tokens = 0;
            for (const auto& p : prompts) {
                auto out = gpt::generate_plain(m, p, n, 0.0f, 42, {}, rules);
                tokens += out.size();
                if (outs) outs->push_back(out);
            }
            return tokens / std::chrono::duration<double>(Clock::now() - t0).count();
        };
        std::vector<std::vector<int>> reference;
        const double target_tps = run_plain(*target, &reference);
        const double draft_tps = run_plain(*draft, nullptr);
        long total = 0;
        for (const auto& r : reference) total += r.size();

        std::printf("Device: %s · target `%s` · draft `%s` · greedy · %zu prompts × %d tokens",
                    device.c_str(), target_path.c_str(), draft_path.c_str(), prompts.size(), n);
        if (rules.active())
            std::printf(" · repetition penalty %.2f, no repeated %d-token phrases",
                        rules.repetition_penalty, rules.no_repeat_ngram);
        std::printf("\n\n");
        std::printf("| Setup | tokens/s | speedup vs target | acceptance rate | "
                    "tokens per target pass | identical to target |\n");
        std::printf("|---|---:|---:|---:|---:|---:|\n");
        std::printf("| target alone | %.1f | 1.00× | – | 1.00 | %ld/%ld |\n", target_tps, total, total);
        std::printf("| draft alone | %.1f | %.2f× | – | – | – |\n", draft_tps, draft_tps / target_tps);
        std::fflush(stdout);

        for (int k = 1; k <= k_max; k++) {
            gpt::SpeculativeDecoder spec(*draft, *target, k, 0.0f, 42, rules);
            long drafted = 0, accepted = 0, passes = 0, generated = 0;
            size_t same = 0;
            auto t0 = Clock::now();
            for (size_t i = 0; i < prompts.size(); i++) {
                auto out = spec.generate(prompts[i], n);
                same += common_prefix(out, reference[i]);
                const gpt::SpecStats& st = spec.stats();
                drafted += st.drafted;
                accepted += st.accepted;
                passes += st.target_passes;
                generated += st.generated;
            }
            const double tps = generated / std::chrono::duration<double>(Clock::now() - t0).count();
            std::printf("| speculative, k=%d | %.1f | **%.2f×** | %.0f%% | %.2f | %zu/%ld |\n", k, tps,
                        tps / target_tps, 100.0 * accepted / drafted, (double)generated / passes,
                        same, total);
            std::fflush(stdout);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

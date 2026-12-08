// main.cpp — command-line text generation.
//
//   ./build/gpt2 -m models/gpt2.bin -k models/gpt2_tokenizer.bin
//                -i "15496 11 616 1438 318" -n 40
//
// Usually you call it through scripts/generate.py, which turns your prompt
// text into token ids for you.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpt2.h"
#ifdef SPECDEC_CUDA
#include "gpt2_cuda.h"
#endif
#include "ops.h"
#include "speculative.h"
#include "tokenizer.h"

static void usage() {
    std::fprintf(stderr,
        "usage: gpt2 -m MODEL.bin -i \"ID ID ...\" [options]\n"
        "  -k TOKENIZER.bin  print text instead of token ids\n"
        "  -n N              tokens to generate (default 30)\n"
        "  -t TEMP           temperature; 0 = always pick the top token (default 0)\n"
        "  -s SEED           random seed for sampling (default 42)\n"
        "  --no-cache        recompute the whole sequence every step (Phase 1\n"
        "                    behaviour, kept for before/after benchmarks)\n"
        "  --gpu             run on the NVIDIA GPU (needs a CUDA build)\n"
        "  --draft DRAFT.bin speculative decoding: DRAFT guesses, MODEL checks\n"
        "  --k N             guesses per round for --draft (default 4, max 7\n"
        "                    for output identical to MODEL alone)\n"
        "  --rep-penalty X   make already-used tokens less likely (1 = off, 1.2 typical)\n"
        "  --no-repeat N     never repeat an N-token phrase (0 = off, 3 typical)\n");
}

// Loads a model on the CPU, then (for --gpu) copies it to the GPU and frees
// the CPU copy, so a 6 GB model doesn't sit in RAM twice.
static std::unique_ptr<gpt::LanguageModel> load_model(const std::string& path, bool use_gpu) {
    auto cpu_model = std::make_unique<gpt::GPT2>(path);
    const gpt::Config& c = cpu_model->config();
    std::fprintf(stderr, "loaded %s: %d layers, %d heads, C=%d, %.1fM params\n", path.c_str(),
                 c.n_layer, c.n_head, c.n_embd, cpu_model->num_parameters() / 1e6);
    if (!use_gpu) return cpu_model;
#ifdef SPECDEC_CUDA
    return std::make_unique<gpt::GPT2Cuda>(*cpu_model);
#else
    throw std::runtime_error("--gpu needs a CUDA build (no CUDA compiler was found)");
#endif
}

// Pick the next token from the last row of logits.
static int pick_token(float* logits, int V, float temp, std::mt19937& rng) {
    if (temp <= 0.0f) {  // greedy: highest score wins
        int best = 0;
        for (int i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
        return best;
    }
    for (int i = 0; i < V; i++) logits[i] /= temp;
    gpt::softmax_inplace(logits, V);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    float r = u(rng), cum = 0.0f;
    for (int i = 0; i < V; i++) {
        cum += logits[i];
        if (r < cum) return i;
    }
    return V - 1;
}

int main(int argc, char** argv) {
    std::string model_path, tok_path, ids_str;
    int steps = 30;
    float temp = 0.0f;
    unsigned seed = 42;
    bool use_cache = true;
    bool use_gpu = false;
    std::string draft_path;
    int spec_k = 4;
    gpt::SamplingRules rules;
    for (int i = 1; i < argc; i++) {
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { usage(); std::exit(1); }
            return argv[++i];
        };
        if (!std::strcmp(argv[i], "-m")) model_path = next();
        else if (!std::strcmp(argv[i], "-k")) tok_path = next();
        else if (!std::strcmp(argv[i], "-i")) ids_str = next();
        else if (!std::strcmp(argv[i], "-n")) steps = std::atoi(next());
        else if (!std::strcmp(argv[i], "-t")) temp = (float)std::atof(next());
        else if (!std::strcmp(argv[i], "-s")) seed = (unsigned)std::atoi(next());
        else if (!std::strcmp(argv[i], "--no-cache")) use_cache = false;
        else if (!std::strcmp(argv[i], "--gpu")) use_gpu = true;
        else if (!std::strcmp(argv[i], "--draft")) draft_path = next();
        else if (!std::strcmp(argv[i], "--k")) spec_k = std::atoi(next());
        else if (!std::strcmp(argv[i], "--rep-penalty")) rules.repetition_penalty = (float)std::atof(next());
        else if (!std::strcmp(argv[i], "--no-repeat")) rules.no_repeat_ngram = std::atoi(next());
        else { usage(); return 1; }
    }
    if (model_path.empty() || ids_str.empty()) { usage(); return 1; }

    std::vector<int> tokens;
    for (char& c : ids_str) if (c == ',') c = ' ';
    std::istringstream ss(ids_str);
    for (int id; ss >> id;) tokens.push_back(id);

    try {
#ifdef SPECDEC_CUDA
        if (use_gpu) std::fprintf(stderr, "using GPU: %s\n", gpt::GPT2Cuda::device_name().c_str());
#endif
        std::unique_ptr<gpt::LanguageModel> model_ptr = load_model(model_path, use_gpu);
        gpt::LanguageModel& model = *model_ptr;
        const gpt::Config& cfg = model.config();

        std::unique_ptr<gpt::Tokenizer> tok;
        if (!tok_path.empty()) tok = std::make_unique<gpt::Tokenizer>(tok_path);
        auto emit = [&](int id) {
            if (tok) std::fputs(tok->decode(id).c_str(), stdout);
            else std::printf("%d ", id);
            std::fflush(stdout);
        };

        for (int id : tokens) emit(id);  // echo the prompt

        if (!draft_path.empty()) {  // ---- speculative decoding
            std::unique_ptr<gpt::LanguageModel> draft = load_model(draft_path, use_gpu);
            gpt::SpeculativeDecoder spec(*draft, model, spec_k, temp, seed, rules);
            auto t0 = std::chrono::steady_clock::now();
            auto out = spec.generate(tokens, steps, emit);
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const gpt::SpecStats& st = spec.stats();
            std::printf("\n");
            std::fprintf(stderr, "speculative (k=%d): %d tokens in %.2fs (%.2f tokens/s)\n",
                         spec_k, (int)out.size(), secs, out.size() / secs);
            std::fprintf(stderr, "  acceptance rate %.0f%% · %.2f tokens per target pass · "
                         "time: draft %.0f%%, target %.0f%%\n",
                         100 * st.acceptance_rate(), st.tokens_per_target_pass(),
                         100 * st.draft_secs / secs, 100 * st.target_secs / secs);
            return 0;
        }

        std::mt19937 rng(seed);
        std::vector<float> logits;
        const int V = cfg.vocab_size;
        const int max_ctx = model.max_context();
        using clock = std::chrono::steady_clock;
        auto secs_since = [](clock::time_point t) {
            return std::chrono::duration<double>(clock::now() - t).count();
        };

        // The most recent `keep` tokens, used when the context fills up.
        auto tail = [&](int keep) {
            return std::vector<int>(tokens.end() - std::min<int>(keep, (int)tokens.size()),
                                    tokens.end());
        };

        // Prefill: run the whole prompt once. With the cache this also stores
        // every prompt token's keys/values for the steps that follow.
        auto t0 = clock::now();
        model.forward(tail(max_ctx), logits);
        double prefill_secs = secs_since(t0);
        const float* last = logits.data() + (size_t)(model.cache_len() - 1) * V;
        std::vector<float> next_logits(last, last + V);

        // Decode: one new token per step.
        auto t1 = clock::now();
        for (int s = 0; s < steps; s++) {
            if (rules.active()) gpt::apply_rules(next_logits.data(), V, tokens, rules);
            int next_id = pick_token(next_logits.data(), V, temp, rng);
            tokens.push_back(next_id);
            emit(next_id);
            if (s == steps - 1) break;  // no need to score after the last token

            if (!use_cache) {
                // Phase 1 behaviour: re-run the entire sequence from scratch.
                model.forward(tail(max_ctx), logits);
            } else if (model.cache_len() < max_ctx) {
                // Only the one new token is computed; the rest comes from the cache.
                model.forward_step({next_id}, logits);
            } else {
                // Cache full: GPT-2 positions are absolute, so we can't just
                // slide the window. Restart from the most recent half.
                model.forward(tail(max_ctx / 2), logits);
            }
            last = logits.data() + (logits.size() / V - 1) * (size_t)V;
            next_logits.assign(last, last + V);
        }
        double decode_secs = secs_since(t1);
        std::printf("\n");
        std::fprintf(stderr, "prompt: %d tokens in %.0f ms\n",
                     (int)tokens.size() - steps, 1000.0 * prefill_secs);
        std::fprintf(stderr, "generated %d tokens in %.2fs (%.1f ms/token, %.2f tokens/s)%s\n",
                     steps, decode_secs, 1000.0 * decode_secs / steps,
                     steps / decode_secs, use_cache ? (use_gpu ? " [gpu]" : "") : " [no cache]");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

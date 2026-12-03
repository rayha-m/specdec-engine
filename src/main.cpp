// main.cpp — command-line text generation.
//
//   ./build/gpt2 -m models/gpt2.bin -k models/gpt2_tokenizer.bin \
//                -i "15496 11 616 1438 318" -n 40
//
// Usually you call it through scripts/generate.py, which turns your prompt
// text into token ids for you.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "gpt2.h"
#include "ops.h"
#include "tokenizer.h"

static void usage() {
    std::fprintf(stderr,
        "usage: gpt2 -m MODEL.bin -i \"ID ID ...\" [options]\n"
        "  -k TOKENIZER.bin  print text instead of token ids\n"
        "  -n N              tokens to generate (default 30)\n"
        "  -t TEMP           temperature; 0 = always pick the top token (default 0)\n"
        "  -s SEED           random seed for sampling (default 42)\n");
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
        else { usage(); return 1; }
    }
    if (model_path.empty() || ids_str.empty()) { usage(); return 1; }

    std::vector<int> tokens;
    for (char& c : ids_str) if (c == ',') c = ' ';
    std::istringstream ss(ids_str);
    for (int id; ss >> id;) tokens.push_back(id);

    try {
        gpt::GPT2 model(model_path);
        const gpt::Config& cfg = model.config();
        std::fprintf(stderr, "loaded %s: %d layers, %d heads, C=%d, %.1fM params\n",
                     model_path.c_str(), cfg.n_layer, cfg.n_head, cfg.n_embd,
                     model.num_parameters() / 1e6);

        std::unique_ptr<gpt::Tokenizer> tok;
        if (!tok_path.empty()) tok = std::make_unique<gpt::Tokenizer>(tok_path);
        auto emit = [&](int id) {
            if (tok) std::fputs(tok->decode(id).c_str(), stdout);
            else std::printf("%d ", id);
            std::fflush(stdout);
        };

        for (int id : tokens) emit(id);  // echo the prompt
        std::mt19937 rng(seed);
        std::vector<float> logits;
        const int V = cfg.vocab_size;
        auto start = std::chrono::steady_clock::now();
        for (int s = 0; s < steps; s++) {
            // Keep only the most recent max_seq_len tokens as context.
            std::vector<int> ctx = tokens;
            if ((int)ctx.size() > cfg.max_seq_len)
                ctx.erase(ctx.begin(), ctx.end() - cfg.max_seq_len);
            model.forward(ctx, logits);
            float* last = logits.data() + (ctx.size() - 1) * (size_t)V;
            int next_id = pick_token(last, V, temp, rng);
            tokens.push_back(next_id);
            emit(next_id);
        }
        double secs = std::chrono::duration<double>(
                          std::chrono::steady_clock::now() - start).count();
        std::printf("\n");
        std::fprintf(stderr, "generated %d tokens in %.2fs (%.1f ms/token, %.2f tokens/s)\n",
                     steps, secs, 1000.0 * secs / steps, steps / secs);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}

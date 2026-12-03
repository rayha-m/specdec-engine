// test_reference.cpp — runs the C++ model and compares its output, number by
// number, with a reference (NumPy for the tiny model, HuggingFace for GPT-2).
//
//   ./build/test_reference models/gpt2.bin models/gpt2_ref.bin
//
// Passes when every logit is within atol + rtol * |reference| and the top
// predicted token matches at every position.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "gpt2.h"

static constexpr int32_t kRefMagic = 0x52454631;  // "REF1"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_reference MODEL.bin REF.bin [atol] [rtol]\n");
        return 2;
    }
    const double atol = argc > 3 ? std::atof(argv[3]) : 1e-3;
    const double rtol = argc > 4 ? std::atof(argv[4]) : 1e-4;
    try {
        FILE* f = std::fopen(argv[2], "rb");
        if (!f) throw std::runtime_error(std::string("cannot open ") + argv[2]);
        int32_t head[3];
        if (std::fread(head, sizeof(int32_t), 3, f) != 3 || head[0] != kRefMagic)
            throw std::runtime_error("not a reference file");
        const int T = head[1], V = head[2];
        std::vector<int> tokens(T);
        std::vector<int32_t> t32(T);
        std::vector<float> ref((size_t)T * V);
        bool ok = std::fread(t32.data(), sizeof(int32_t), T, f) == (size_t)T &&
                  std::fread(ref.data(), sizeof(float), ref.size(), f) == ref.size();
        std::fclose(f);
        if (!ok) throw std::runtime_error("reference file truncated");
        for (int i = 0; i < T; i++) tokens[i] = t32[i];

        gpt::GPT2 model(argv[1]);
        if (model.config().vocab_size != V)
            throw std::runtime_error("model and reference disagree on vocab size");
        std::vector<float> logits;
        model.forward(tokens, logits);

        double max_abs = 0, worst_ratio = 0;
        int argmax_mismatch = 0;
        for (int t = 0; t < T; t++) {
            const float* a = logits.data() + (size_t)t * V;
            const float* r = ref.data() + (size_t)t * V;
            int am = 0, rm = 0;
            for (int v = 0; v < V; v++) {
                double d = std::fabs((double)a[v] - r[v]);
                double allowed = atol + rtol * std::fabs(r[v]);
                if (d > max_abs) max_abs = d;
                if (d / allowed > worst_ratio) worst_ratio = d / allowed;
                if (a[v] > a[am]) am = v;
                if (r[v] > r[rm]) rm = v;
            }
            if (am != rm) argmax_mismatch++;
        }
        std::printf("positions: %d, vocab: %d\n", T, V);
        std::printf("max |cpp - ref| = %.3g  (worst = %.2f of allowed tolerance)\n",
                    max_abs, worst_ratio);
        std::printf("top-token mismatches: %d of %d\n", argmax_mismatch, T);
        bool pass = worst_ratio <= 1.0 && argmax_mismatch == 0;
        std::printf(pass ? "PASS\n" : "FAIL\n");
        return pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

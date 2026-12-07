// test_reference.cpp — runs the C++ model and compares its output, number by
// number, with a reference (NumPy for the tiny model, HuggingFace for GPT-2).
//
//   ./build/test_reference models/gpt2.bin models/gpt2_ref.bin
//   ./build/test_reference --gpu models/gpt2.bin models/gpt2_ref.bin
//
// The same reference is checked three ways, because the KV cache gives three
// different code paths to the same answer:
//   1. all at once      : the whole sequence in one forward pass
//   2. token by token   : one forward_step per token, reading the KV cache
//   3. after rollback   : run everything, roll back to the middle, re-run the
//                         second half (what speculative decoding will do)
// plus a 4th check that an 8-token batch gives bit-identical logits to 8
// single steps (what makes speculative decoding's output exact).
// Each passes when every logit is within atol + rtol * |reference| and the
// top predicted token matches at every position.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpt2.h"
#ifdef SPECDEC_CUDA
#include "gpt2_cuda.h"
#endif
#include <memory>
#include <cstring>

static constexpr int32_t kRefMagic = 0x52454631;  // "REF1"

struct Ref {
    std::vector<int> tokens;
    std::vector<float> logits;  // [T, V]
    int V = 0;
};

static Ref load_ref(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) throw std::runtime_error(std::string("cannot open ") + path);
    int32_t head[3];
    if (std::fread(head, sizeof(int32_t), 3, f) != 3 || head[0] != kRefMagic) {
        std::fclose(f);
        throw std::runtime_error("not a reference file");
    }
    Ref r;
    const int T = head[1];
    r.V = head[2];
    std::vector<int32_t> t32(T);
    r.logits.resize((size_t)T * r.V);
    bool ok = std::fread(t32.data(), sizeof(int32_t), T, f) == (size_t)T &&
              std::fread(r.logits.data(), sizeof(float), r.logits.size(), f) == r.logits.size();
    std::fclose(f);
    if (!ok) throw std::runtime_error("reference file truncated");
    r.tokens.assign(t32.begin(), t32.end());
    return r;
}

// Compares got[T, V] with the reference and prints one summary line.
static bool compare(const char* label, const std::vector<float>& got, const Ref& ref,
                    double atol, double rtol) {
    const int T = (int)ref.tokens.size(), V = ref.V;
    if (got.size() != ref.logits.size()) {
        std::printf("%-15s FAIL (wrong output size)\n", label);
        return false;
    }
    double max_abs = 0, worst_ratio = 0;
    int argmax_mismatch = 0;
    for (int t = 0; t < T; t++) {
        const float* a = got.data() + (size_t)t * V;
        const float* r = ref.logits.data() + (size_t)t * V;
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
    bool pass = worst_ratio <= 1.0 && argmax_mismatch == 0;
    std::printf("%-15s max |cpp - ref| = %-9.3g (%.2f of tolerance)  top-token mismatches: %d/%d  %s\n",
                label, max_abs, worst_ratio, argmax_mismatch, T, pass ? "PASS" : "FAIL");
    return pass;
}

int main(int argc, char** argv) {
    bool use_gpu = false;
    if (argc > 1 && !std::strcmp(argv[1], "--gpu")) {  // drop the flag, shift the rest
        use_gpu = true;
        argv++;
        argc--;
    }
    if (argc < 3) {
        std::fprintf(stderr, "usage: test_reference [--gpu] MODEL.bin REF.bin [atol] [rtol]\n");
        return 2;
    }
    const double atol = argc > 3 ? std::atof(argv[3]) : 1e-3;
    const double rtol = argc > 4 ? std::atof(argv[4]) : 1e-4;
    try {
        Ref ref = load_ref(argv[2]);
        const int T = (int)ref.tokens.size(), V = ref.V;
        auto cpu_model = std::make_unique<gpt::GPT2>(argv[1]);
        std::unique_ptr<gpt::LanguageModel> model_ptr;
        if (use_gpu) {
#ifdef SPECDEC_CUDA
            std::printf("device: %s\n", gpt::GPT2Cuda::device_name().c_str());
            model_ptr = std::make_unique<gpt::GPT2Cuda>(*cpu_model);
#else
            throw std::runtime_error("--gpu needs a CUDA build");
#endif
        } else {
            model_ptr = std::move(cpu_model);
        }
        gpt::LanguageModel& model = *model_ptr;
        if (model.config().vocab_size != V)
            throw std::runtime_error("model and reference disagree on vocab size");
        std::printf("positions: %d, vocab: %d\n", T, V);
        bool all_pass = true;

        // 1. all at once
        std::vector<float> full;
        model.forward(ref.tokens, full);
        all_pass &= compare("all at once", full, ref, atol, rtol);

        // 2. token by token through the KV cache
        std::vector<float> stepped, step_logits;
        model.reset();
        for (int t = 0; t < T; t++) {
            model.forward_step({ref.tokens[t]}, step_logits);
            stepped.insert(stepped.end(), step_logits.begin(), step_logits.end());
        }
        all_pass &= compare("token by token", stepped, ref, atol, rtol);

        // 3. run everything, roll back to the middle, redo the second half.
        //    We first feed GARBAGE tokens after the midpoint so that, if
        //    rollback didn't really discard them, the result would be wrong.
        const int mid = T / 2;
        std::vector<float> first, second;
        model.reset();
        std::vector<int> head(ref.tokens.begin(), ref.tokens.begin() + mid);
        std::vector<int> rest(ref.tokens.begin() + mid, ref.tokens.end());
        model.forward_step(head, first);
        std::vector<int> garbage(rest.size(), 0);
        model.forward_step(garbage, second);
        model.rollback(mid);
        model.forward_step(rest, second);
        first.insert(first.end(), second.begin(), second.end());
        all_pass &= compare("after rollback", first, ref, atol, rtol);

        // 4. Speculative decoding checks up to 8 draft tokens in one batch.
        //    Its output only equals the target model's own output if a
        //    token's logits don't depend on the batch it was in, so this
        //    check demands EXACT equality, not just closeness.
        {
            const int b = T < 8 ? T : 8;
            std::vector<int> first(ref.tokens.begin(), ref.tokens.begin() + b);
            std::vector<float> batch, steps, one;
            model.forward(first, batch);
            model.reset();
            for (int t = 0; t < b; t++) {
                model.forward_step({first[t]}, one);
                steps.insert(steps.end(), one.begin(), one.end());
            }
            size_t differing = 0;
            for (size_t i = 0; i < batch.size(); i++) differing += batch[i] != steps[i];
            bool exact = differing == 0 && batch.size() == steps.size();
            std::printf("%-15s %d-token batch vs %d single steps: %zu of %zu logits differ  %s\n",
                        "batch exact", b, b, differing, batch.size(), exact ? "PASS" : "FAIL");
            all_pass &= exact;
        }

        std::printf(all_pass ? "PASS\n" : "FAIL\n");
        return all_pass ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}

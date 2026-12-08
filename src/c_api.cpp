// c_api.cpp — implements specdec_c.h on top of the C++ engine.
// C++ exceptions must never escape into C (or Python): every entry point
// catches them and turns them into an error code plus message.
#include "specdec_c.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "gpt2.h"
#include "speculative.h"
#ifdef SPECDEC_CUDA
#include "gpt2_cuda.h"
#endif

struct sd_model {
    std::unique_ptr<gpt::LanguageModel> model;
    long long n_params = 0;
    bool on_gpu = false;
};

namespace {

// Thrown from inside a token callback to unwind out of generation early.
struct StopRequested {};

void set_error(char* err, size_t len, const std::string& msg) {
    if (err && len > 0) std::snprintf(err, len, "%s", msg.c_str());
}

void fill_stats(sd_stats* out, const gpt::SpecStats& s, double total_secs) {
    if (!out) return;
    out->drafted = s.drafted;
    out->accepted = s.accepted;
    out->target_passes = s.target_passes;
    out->generated = s.generated;
    out->draft_secs = s.draft_secs;
    out->target_secs = s.target_secs;
    out->total_secs = total_secs;
}

gpt::SamplingRules make_rules(float repetition_penalty, int no_repeat_ngram) {
    if (!(repetition_penalty >= 1.0f))  // also rejects NaN
        throw std::runtime_error("repetition_penalty must be at least 1");
    if (no_repeat_ngram < 0) throw std::runtime_error("no_repeat_ngram must be 0 or more");
    gpt::SamplingRules r;
    r.repetition_penalty = repetition_penalty;
    r.no_repeat_ngram = no_repeat_ngram;
    return r;
}

double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

extern "C" {

int sd_cuda_available(void) {
#ifdef SPECDEC_CUDA
    return 1;
#else
    return 0;
#endif
}

int sd_gpu_name(char* buf, size_t len) {
#ifdef SPECDEC_CUDA
    try {
        set_error(buf, len, gpt::GPT2Cuda::device_name());
        return 0;
    } catch (...) {
    }
#endif
    set_error(buf, len, "");
    return -1;
}

sd_model* sd_model_load(const char* path, int use_gpu, char* err, size_t err_len) {
    try {
        auto handle = std::make_unique<sd_model>();
        auto cpu = std::make_unique<gpt::GPT2>(path);
        handle->n_params = (long long)cpu->num_parameters();
        if (use_gpu) {
#ifdef SPECDEC_CUDA
            handle->model = std::make_unique<gpt::GPT2Cuda>(*cpu);
            handle->on_gpu = true;
#else
            throw std::runtime_error("this build has no GPU support (CUDA was not found)");
#endif
        } else {
            handle->model = std::move(cpu);
        }
        return handle.release();
    } catch (const std::exception& e) {
        set_error(err, err_len, e.what());
    } catch (...) {
        set_error(err, err_len, "unknown error while loading model");
    }
    return nullptr;
}

void sd_model_free(sd_model* model) { delete model; }

void sd_model_get_info(const sd_model* m, sd_model_info* info) {
    if (!m || !info) return;
    const gpt::Config& c = m->model->config();
    info->n_layer = c.n_layer;
    info->n_head = c.n_head;
    info->n_embd = c.n_embd;
    info->vocab_size = c.vocab_size;
    info->max_context = m->model->max_context();
    info->n_params = m->n_params;
    info->on_gpu = m->on_gpu ? 1 : 0;
}

int sd_generate(sd_model* model, const int* prompt, int n_prompt, int max_tokens,
                float temperature, unsigned seed, float repetition_penalty,
                int no_repeat_ngram, sd_token_fn on_token, void* user,
                sd_stats* stats, char* err, size_t err_len) {
    long long generated = 0;
    auto t0 = std::chrono::steady_clock::now();
    auto report = [&] {
        gpt::SpecStats s;
        s.generated = generated;
        s.target_passes = generated;
        fill_stats(stats, s, seconds_since(t0));
    };
    try {
        if (!model) throw std::runtime_error("model is NULL");
        std::vector<int> p(prompt, prompt + n_prompt);
        gpt::generate_plain(*model->model, p, max_tokens, temperature, seed, [&](int t) {
            generated++;
            if (on_token && on_token(user, t)) throw StopRequested{};
        }, make_rules(repetition_penalty, no_repeat_ngram));
        report();
        return 0;
    } catch (const StopRequested&) {
        report();
        return 1;
    } catch (const std::exception& e) {
        set_error(err, err_len, e.what());
    } catch (...) {
        set_error(err, err_len, "unknown error during generation");
    }
    return -1;
}

int sd_generate_speculative(sd_model* draft, sd_model* target, const int* prompt,
                            int n_prompt, int max_tokens, int k, float temperature,
                            unsigned seed, float repetition_penalty, int no_repeat_ngram,
                            sd_token_fn on_token, sd_round_fn on_round,
                            void* user, sd_stats* stats, char* err, size_t err_len) {
    auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<gpt::SpeculativeDecoder> spec;
    try {
        if (!draft || !target) throw std::runtime_error("model is NULL");
        spec = std::make_unique<gpt::SpeculativeDecoder>(
            *draft->model, *target->model, k, temperature, seed,
            make_rules(repetition_penalty, no_repeat_ngram));
        std::vector<int> p(prompt, prompt + n_prompt);
        gpt::RoundCallback round_cb;
        if (on_round)
            round_cb = [&](const gpt::RoundInfo& r) {
                on_round(user, r.guesses.data(), (int)r.guesses.size(), r.accepted, r.emitted,
                         r.next, r.bonus ? 1 : 0);
            };
        spec->generate(p, max_tokens, [&](int t) {
            if (on_token && on_token(user, t)) throw StopRequested{};
        }, round_cb);
        fill_stats(stats, spec->stats(), seconds_since(t0));
        return 0;
    } catch (const StopRequested&) {
        fill_stats(stats, spec->stats(), seconds_since(t0));
        return 1;
    } catch (const std::exception& e) {
        set_error(err, err_len, e.what());
    } catch (...) {
        set_error(err, err_len, "unknown error during generation");
    }
    return -1;
}

}  // extern "C"

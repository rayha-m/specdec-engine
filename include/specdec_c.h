/* specdec_c.h — a plain C interface to the engine, compiled into the shared
 * library libspecdec (.so on Linux, .dylib on macOS).
 *
 * Why C: almost every language can call C functions directly. Python does it
 * with the built-in `ctypes` module (python/specdec/_lib.py), with no extra
 * build tools. C++ classes and exceptions can't cross that boundary, so the
 * engine is wrapped in opaque handles, plain arrays, and error codes.
 *
 * Every function that can fail returns 0 on success, 1 if the caller asked
 * to stop (a callback returned nonzero), or -1 on error, with a message
 * written to `err` (a buffer of err_len bytes the caller provides).
 */
#ifndef SPECDEC_C_H
#define SPECDEC_C_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sd_model sd_model; /* a loaded model; contents are private */

typedef struct {
    int n_layer, n_head, n_embd, vocab_size, max_context;
    long long n_params;
    int on_gpu; /* 1 if the weights live on the GPU */
} sd_model_info;

typedef struct {
    long long drafted, accepted, target_passes, generated;
    double draft_secs, target_secs, total_secs;
} sd_stats;

/* Called for every output token. Return nonzero to stop generating early
 * (e.g. the web client disconnected). */
typedef int (*sd_token_fn)(void* user, int token);

/* Called once per speculative round, before that round's tokens:
 * guesses[0..k-1], how many were accepted, how many tokens this round
 * outputs, the target's own next token, and whether it was a bonus. */
typedef void (*sd_round_fn)(void* user, const int* guesses, int k, int accepted,
                            int emitted, int next_token, int bonus);

/* 1 if this library was built with CUDA support. */
int sd_cuda_available(void);

/* Name of GPU 0 (e.g. "Tesla T4"). Returns 0, or -1 if there is no GPU. */
int sd_gpu_name(char* buf, size_t len);

/* Loads a model file (from scripts/export_gpt2.py); use_gpu = 1 puts it on
 * the GPU. Returns NULL on error. Free with sd_model_free. */
sd_model* sd_model_load(const char* path, int use_gpu, char* err, size_t err_len);
void sd_model_free(sd_model* model);
void sd_model_get_info(const sd_model* model, sd_model_info* info);

/* Anti-repetition rules (see SamplingRules in speculative.h):
 * repetition_penalty 1 = off (1.2 is typical); no_repeat_ngram 0 = off. */

/* Ordinary generation with one model. */
int sd_generate(sd_model* model, const int* prompt, int n_prompt, int max_tokens,
                float temperature, unsigned seed, float repetition_penalty,
                int no_repeat_ngram, sd_token_fn on_token, void* user,
                sd_stats* stats, char* err, size_t err_len);

/* Speculative decoding: `draft` guesses k tokens, `target` checks them.
 * on_round may be NULL. */
int sd_generate_speculative(sd_model* draft, sd_model* target, const int* prompt,
                            int n_prompt, int max_tokens, int k, float temperature,
                            unsigned seed, float repetition_penalty, int no_repeat_ngram,
                            sd_token_fn on_token, sd_round_fn on_round,
                            void* user, sd_stats* stats, char* err, size_t err_len);

#ifdef __cplusplus
}
#endif
#endif /* SPECDEC_C_H */

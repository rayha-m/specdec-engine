"""The Python bindings (ctypes) to the C++ engine."""
import pytest

from specdec import EngineError, Model, cuda_available, generate, generate_speculative

PROMPTS = [[5, 17, 42], [1], [90, 3, 3, 60, 12, 7]]


def test_model_info(models):
    target, _ = models
    i = target.info
    assert (i.n_layer, i.n_head, i.n_embd, i.vocab_size, i.max_context) == (2, 4, 32, 97, 64)
    assert i.n_params > 0 and not i.on_gpu


@pytest.mark.parametrize("k", range(1, 8))
def test_speculative_matches_target_exactly(models, k):
    target, draft = models
    for prompt in PROMPTS:
        plain = generate(target, prompt, 30)
        spec = generate_speculative(draft, target, prompt, 30, k=k)
        assert spec.tokens == plain.tokens
        assert len(spec.tokens) == 30 and not spec.stopped


def test_rounds_rebuild_the_output(models):
    target, draft = models
    seen = []
    res = generate_speculative(draft, target, PROMPTS[0], 23, k=3, on_round=seen.append)
    assert seen == res.rounds and len(seen) == res.stats.target_passes
    rebuilt = [t for r in res.rounds for t in r.output]
    assert rebuilt == res.tokens
    for r in res.rounds:
        assert r.guesses[:r.accepted] + r.rejected_tokens == r.guesses
        assert r.bonus == (r.accepted == len(r.guesses))


def test_stats(models):
    target, draft = models
    s = generate_speculative(draft, target, PROMPTS[0], 30, k=4).stats
    assert s.generated == 30 and s.total_secs > 0 and s.tokens_per_second > 0
    assert 0 <= s.accepted <= s.drafted and 0 <= s.acceptance_rate <= 1
    assert 1 <= s.tokens_per_target_pass <= 5


def test_stop_early(models):
    target, draft = models
    count = []
    stop_after_5 = lambda t: count.append(t) or len(count) >= 5
    res = generate_speculative(draft, target, PROMPTS[0], 40, k=4, on_token=stop_after_5)
    assert res.stopped and res.tokens == count and len(res.tokens) == 5
    res = generate(target, PROMPTS[0], 40, on_token=lambda t: True)
    assert res.stopped and len(res.tokens) == 1


def test_python_exception_in_callback_is_raised_not_crashing(models):
    target, draft = models

    def boom(_t):
        raise KeyError("from the callback")

    with pytest.raises(KeyError):
        generate_speculative(draft, target, PROMPTS[0], 10, on_token=boom)
    # the engine is still usable afterwards
    assert len(generate(target, PROMPTS[0], 10).tokens) == 10


def test_sampling_is_reproducible_with_a_seed(models):
    target, draft = models
    a = generate_speculative(draft, target, PROMPTS[0], 30, temperature=0.8, seed=3)
    b = generate_speculative(draft, target, PROMPTS[0], 30, temperature=0.8, seed=3)
    c = generate_speculative(draft, target, PROMPTS[0], 30, temperature=0.8, seed=4)
    assert a.tokens == b.tokens and a.tokens != c.tokens


def test_errors_become_python_exceptions(tiny_dir, models):
    with pytest.raises(EngineError, match="cannot open"):
        Model(tiny_dir / "does_not_exist.bin")
    with pytest.raises(EngineError, match="token id out of range"):
        generate(models[0], [500], 5)
    with pytest.raises(ValueError):
        generate(models[0], [], 5)
    if not cuda_available():
        with pytest.raises(EngineError, match="no GPU support"):
            Model(tiny_dir / "tiny.bin", gpu=True)


@pytest.mark.parametrize("k", [1, 3, 5, 7])
def test_anti_repetition_rules_keep_output_exact(models, k):
    target, draft = models
    rules = dict(repetition_penalty=1.3, no_repeat_ngram=3)
    for prompt in PROMPTS:
        plain = generate(target, prompt, 30, **rules)
        spec = generate_speculative(draft, target, prompt, 30, k=k, **rules)
        assert spec.tokens == plain.tokens
        text = prompt + plain.tokens
        trigrams = [tuple(text[i:i + 3]) for i in range(len(text) - 2)]
        assert len(trigrams) == len(set(trigrams)), "a 3-token phrase repeated"


def test_bad_rule_values_are_rejected(models):
    with pytest.raises(EngineError, match="repetition_penalty"):
        generate(models[0], [1, 2], 5, repetition_penalty=0.5)
    with pytest.raises(EngineError, match="no_repeat_ngram"):
        generate(models[0], [1, 2], 5, no_repeat_ngram=-1)

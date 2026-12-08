"""Python access to the C++/CUDA engine.

    from specdec import Model, generate, generate_speculative

    with Model("models/gpt2-xl.bin", gpu=True) as target, Model("models/gpt2.bin", gpu=True) as draft:
        result = generate_speculative(draft, target, prompt_ids, max_tokens=64, k=5)
        print(result.tokens, result.stats.tokens_per_second)

Callbacks run while the C++ code is generating, once per token or round.
Return True from `on_token` to stop early.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

from . import _lib
from ._lib import lib

_ERR_LEN = 1024


class EngineError(RuntimeError):
    """An error reported by the C++ engine (bad model file, out of GPU memory, ...)."""


def cuda_available() -> bool:
    """True if libspecdec was built with GPU (CUDA) support."""
    return bool(lib.sd_cuda_available())


def gpu_name() -> Optional[str]:
    """Name of GPU 0, or None if there is no usable GPU."""
    buf = ctypes.create_string_buffer(256)
    return buf.value.decode() if lib.sd_gpu_name(buf, len(buf)) == 0 else None


@dataclass(frozen=True)
class ModelInfo:
    n_layer: int
    n_head: int
    n_embd: int
    vocab_size: int
    max_context: int
    n_params: int
    on_gpu: bool


class Model:
    """A GPT-2 model loaded into the engine (on the CPU, or on the GPU with gpu=True)."""

    def __init__(self, path: str, gpu: bool = False):
        err = ctypes.create_string_buffer(_ERR_LEN)
        handle = lib.sd_model_load(str(path).encode(), int(gpu), err, _ERR_LEN)
        if not handle:
            raise EngineError(f"could not load {path}: {err.value.decode()}")
        self._handle = handle
        raw = _lib.ModelInfo()
        lib.sd_model_get_info(handle, ctypes.byref(raw))
        self.info = ModelInfo(raw.n_layer, raw.n_head, raw.n_embd, raw.vocab_size,
                              raw.max_context, raw.n_params, bool(raw.on_gpu))
        self.path = str(path)

    def close(self) -> None:
        """Frees the model's memory (also happens automatically)."""
        if getattr(self, "_handle", None):
            lib.sd_model_free(self._handle)
            self._handle = None

    def __enter__(self) -> "Model":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    @property
    def handle(self):
        if not self._handle:
            raise EngineError("model has been closed")
        return self._handle


@dataclass(frozen=True)
class Round:
    """One speculative round: the draft's guesses and what the target made of them."""
    guesses: list[int]
    accepted: int          # leading guesses the target agreed with
    emitted: int           # tokens output this round (accepted + 1, unless the length ran out)
    next_token: int        # the target's own token after the accepted guesses
    bonus: bool            # all guesses accepted, so next_token is a free extra token

    @property
    def accepted_tokens(self) -> list[int]:
        return self.guesses[:min(self.accepted, self.emitted)]

    @property
    def rejected_tokens(self) -> list[int]:
        """The first wrong guess and every guess after it (discarded)."""
        return self.guesses[self.accepted:]

    @property
    def output(self) -> list[int]:
        """The tokens this round actually added to the text."""
        out = self.accepted_tokens
        return out + [self.next_token] if self.emitted > self.accepted else out


@dataclass(frozen=True)
class Stats:
    generated: int
    total_secs: float
    drafted: int = 0
    accepted: int = 0
    target_passes: int = 0
    draft_secs: float = 0.0
    target_secs: float = 0.0

    @property
    def tokens_per_second(self) -> float:
        return self.generated / self.total_secs if self.total_secs > 0 else 0.0

    @property
    def acceptance_rate(self) -> Optional[float]:
        return self.accepted / self.drafted if self.drafted else None

    @property
    def tokens_per_target_pass(self) -> Optional[float]:
        return self.generated / self.target_passes if self.target_passes else None


@dataclass
class Result:
    tokens: list[int]
    stats: Stats
    stopped: bool = False  # True if a callback asked to stop early
    rounds: list[Round] = field(default_factory=list)


def _stats(raw: _lib.Stats) -> Stats:
    return Stats(generated=raw.generated, total_secs=raw.total_secs, drafted=raw.drafted,
                 accepted=raw.accepted, target_passes=raw.target_passes,
                 draft_secs=raw.draft_secs, target_secs=raw.target_secs)


class _Callbacks:
    """Bridges C callbacks to Python ones. An exception inside a Python
    callback can't travel through C++, so it is caught, generation is
    stopped, and the exception is re-raised after the C call returns."""

    def __init__(self, on_token, on_round):
        self.tokens: list[int] = []
        self.rounds: list[Round] = []
        self.error: Optional[BaseException] = None
        self._on_token, self._on_round = on_token, on_round
        self.token_fn = _lib.TOKEN_FN(self._token)
        self.round_fn = _lib.ROUND_FN(self._round)

    def _token(self, _user, token: int) -> int:
        try:
            self.tokens.append(token)
            return 1 if (self._on_token and self._on_token(token)) else 0
        except BaseException as e:  # noqa: BLE001 - re-raised after the C call
            self.error = e
            return 1

    def _round(self, _user, guesses, k, accepted, emitted, next_token, bonus) -> None:
        if self.error:
            return
        try:
            r = Round([guesses[i] for i in range(k)], accepted, emitted, next_token, bool(bonus))
            self.rounds.append(r)
            if self._on_round:
                self._on_round(r)
        except BaseException as e:  # noqa: BLE001
            self.error = e

    def finish(self, status: int, err, raw_stats) -> Result:
        if self.error:
            raise self.error
        if status < 0:
            raise EngineError(err.value.decode())
        return Result(self.tokens, _stats(raw_stats), stopped=status == 1, rounds=self.rounds)


def _prompt_array(prompt_ids: Sequence[int]):
    if len(prompt_ids) == 0:
        raise ValueError("prompt must contain at least one token")
    return (ctypes.c_int * len(prompt_ids))(*prompt_ids)


def generate(model: Model, prompt_ids: Sequence[int], max_tokens: int, *,
             temperature: float = 0.0, seed: int = 42,
             repetition_penalty: float = 1.0, no_repeat_ngram: int = 0,
             on_token: Optional[Callable[[int], Optional[bool]]] = None) -> Result:
    """Ordinary generation with one model. temperature 0 = always the top token.
    repetition_penalty (1 = off) and no_repeat_ngram (0 = off) curb looping."""
    cb = _Callbacks(on_token, None)
    err = ctypes.create_string_buffer(_ERR_LEN)
    stats = _lib.Stats()
    status = lib.sd_generate(model.handle, _prompt_array(prompt_ids), len(prompt_ids), max_tokens,
                             temperature, seed, repetition_penalty, no_repeat_ngram,
                             cb.token_fn, None, ctypes.byref(stats), err, _ERR_LEN)
    return cb.finish(status, err, stats)


def generate_speculative(draft: Model, target: Model, prompt_ids: Sequence[int],
                         max_tokens: int, *, k: int = 4, temperature: float = 0.0,
                         seed: int = 42, repetition_penalty: float = 1.0,
                         no_repeat_ngram: int = 0,
                         on_token: Optional[Callable[[int], Optional[bool]]] = None,
                         on_round: Optional[Callable[[Round], None]] = None) -> Result:
    """Speculative decoding: `draft` guesses k tokens per round, `target` checks them."""
    cb = _Callbacks(on_token, on_round)
    err = ctypes.create_string_buffer(_ERR_LEN)
    stats = _lib.Stats()
    status = lib.sd_generate_speculative(draft.handle, target.handle, _prompt_array(prompt_ids),
                                         len(prompt_ids), max_tokens, k, temperature, seed,
                                         repetition_penalty, no_repeat_ngram,
                                         cb.token_fn, cb.round_fn, None, ctypes.byref(stats),
                                         err, _ERR_LEN)
    return cb.finish(status, err, stats)

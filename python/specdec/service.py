"""The generation service: everything the web server does, minus the web.

Keeping this separate from FastAPI means it can be tested, and reused, with
no HTTP involved. The server (server.py) only translates HTTP <-> these calls.

A generation is a stream of events, each a dict {"event": name, "data": {...}}:
  start   which mode and models are used, how many prompt tokens
  round   (speculative mode) one draft-and-verify round: accepted guesses,
          rejected guesses, and the target's own next token
  token   (target/draft mode) one generated token
  done    the full text, token ids and speed statistics
  error   something went wrong; nothing follows
"""
from __future__ import annotations

import os
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

from .engine import Model, Round, Stats, cuda_available, generate, generate_speculative, gpu_name
from .tokenizer import TextStream, Tokenizer, token_text

MODES = ("speculative", "target", "draft")


class RequestError(ValueError):
    """A problem with the request itself (shown to the client as HTTP 400)."""


@dataclass
class ServiceConfig:
    model_dir: str = "models"
    target: str = "gpt2-xl"
    draft: Optional[str] = "gpt2"        # None = no speculative decoding
    device: str = "auto"                 # "auto", "cpu" or "gpu"
    max_tokens_limit: int = 512

    @classmethod
    def from_env(cls) -> "ServiceConfig":
        """Settings from environment variables (how Docker passes them in)."""
        draft = os.environ.get("DRAFT_MODEL", "gpt2")
        return cls(model_dir=os.environ.get("MODEL_DIR", "models"),
                   target=os.environ.get("TARGET_MODEL", "gpt2-xl"),
                   draft=None if draft.lower() in ("", "none") else draft,
                   device=os.environ.get("DEVICE", "auto"),
                   max_tokens_limit=int(os.environ.get("MAX_TOKENS_LIMIT", "512")))


@dataclass
class GenerationParams:
    prompt_ids: list[int]
    max_tokens: int = 64
    temperature: float = 0.0
    k: int = 4
    mode: str = "speculative"
    seed: int = 42
    repetition_penalty: float = 1.0  # 1 = off
    no_repeat_ngram: int = 0          # 0 = off


def _stats_dict(s: Stats) -> dict:
    return {"generated": s.generated, "seconds": round(s.total_secs, 4),
            "tokens_per_second": round(s.tokens_per_second, 2),
            "drafted": s.drafted, "accepted": s.accepted,
            "acceptance_rate": None if s.acceptance_rate is None else round(s.acceptance_rate, 4),
            "target_passes": s.target_passes,
            "tokens_per_target_pass": (None if s.tokens_per_target_pass is None
                                       else round(s.tokens_per_target_pass, 3))}


class GenerationService:
    def __init__(self, target: Model, draft: Optional[Model], tokenizer: Tokenizer, *,
                 target_name: str = "target", draft_name: Optional[str] = "draft",
                 max_tokens_limit: int = 512):
        if draft is not None and draft.info.vocab_size != target.info.vocab_size:
            raise ValueError("draft and target must share a vocabulary")
        self.target, self.draft, self.tokenizer = target, draft, tokenizer
        self.target_name, self.draft_name = target_name, draft_name if draft else None
        self.max_tokens_limit = max_tokens_limit
        # One generation at a time: the models' KV caches can't be shared.
        # Later requests simply wait their turn.
        self._lock = threading.Lock()

    @classmethod
    def from_config(cls, cfg: ServiceConfig, tokenizer: Optional[Tokenizer] = None):
        if cfg.device not in ("auto", "cpu", "gpu"):
            raise ValueError(f"DEVICE must be auto, cpu or gpu, not {cfg.device!r}")
        gpu = cfg.device == "gpu" or (cfg.device == "auto" and cuda_available()
                                      and gpu_name() is not None)
        path = lambda name: str(Path(cfg.model_dir) / f"{name}.bin")
        target = Model(path(cfg.target), gpu=gpu)
        draft = Model(path(cfg.draft), gpu=gpu) if cfg.draft else None
        if tokenizer is None:
            from .tokenizer import GPT2Tokenizer
            tokenizer = GPT2Tokenizer()
        return cls(target, draft, tokenizer, target_name=cfg.target, draft_name=cfg.draft,
                   max_tokens_limit=cfg.max_tokens_limit)

    def wait_idle(self, timeout: float = 30.0) -> bool:
        """Blocks until no generation is running. True if idle within `timeout`."""
        if not self._lock.acquire(timeout=timeout):
            return False
        self._lock.release()
        return True

    def close(self) -> None:
        """Frees the models, after any running generation has stopped (freeing
        them mid-generation would pull memory out from under the engine)."""
        with self._lock:
            self.target.close()
            if self.draft:
                self.draft.close()

    # ------------------------------------------------------------------ info

    def health(self) -> dict:
        def describe(name, m: Optional[Model]):
            if m is None:
                return None
            i = m.info
            return {"name": name, "parameters": i.n_params, "layers": i.n_layer,
                    "heads": i.n_head, "embedding_size": i.n_embd,
                    "max_context": i.max_context, "on_gpu": i.on_gpu}
        return {"status": "ok",
                "device": gpu_name() if self.target.info.on_gpu else "cpu",
                "speculative_available": self.draft is not None,
                "max_tokens_limit": self.max_tokens_limit,
                "target": describe(self.target_name, self.target),
                "draft": describe(self.draft_name, self.draft)}

    # --------------------------------------------------------------- request

    def params(self, *, prompt: Optional[str] = None, prompt_ids: Optional[list[int]] = None,
               max_tokens: int = 64, temperature: float = 0.0, k: int = 4,
               mode: str = "speculative", seed: int = 42,
               repetition_penalty: float = 1.0, no_repeat_ngram: int = 0) -> GenerationParams:
        """Checks a request and turns it into GenerationParams (raises RequestError)."""
        if (prompt is None) == (prompt_ids is None):
            raise RequestError("give exactly one of `prompt` (text) or `prompt_ids` (token ids)")
        ids = self.tokenizer.encode(prompt) if prompt is not None else list(prompt_ids)
        if not ids:
            raise RequestError("the prompt is empty")
        vocab = self.target.info.vocab_size
        if any(not 0 <= t < vocab for t in ids):
            raise RequestError(f"token ids must be between 0 and {vocab - 1}")
        if len(ids) >= self.target.info.max_context:
            raise RequestError(f"the prompt is {len(ids)} tokens; the model's limit is "
                               f"{self.target.info.max_context - 1}")
        if not 1 <= max_tokens <= self.max_tokens_limit:
            raise RequestError(f"max_tokens must be between 1 and {self.max_tokens_limit}")
        if mode not in MODES:
            raise RequestError(f"mode must be one of {', '.join(MODES)}")
        if mode in ("speculative", "draft") and self.draft is None:
            raise RequestError(f"mode {mode!r} needs a draft model, and none is loaded")
        if not 1 <= k <= 7:
            raise RequestError("k must be between 1 and 7")
        if not 1.0 <= repetition_penalty <= 2.0:
            raise RequestError("repetition_penalty must be between 1 (off) and 2")
        if not 0 <= no_repeat_ngram <= 10:
            raise RequestError("no_repeat_ngram must be between 0 (off) and 10")
        return GenerationParams(ids, max_tokens, temperature, k, mode, seed,
                                repetition_penalty, no_repeat_ngram)

    # ------------------------------------------------------------ generation

    def stream(self, p: GenerationParams,
               cancel: Optional[threading.Event] = None) -> Iterator[dict]:
        """Yields events while generating. Set `cancel` (or stop iterating) to
        stop the engine within one token."""
        cancel = cancel or threading.Event()
        events: queue.Queue = queue.Queue()
        finished = object()
        text = TextStream(self.tokenizer)
        put = lambda name, data: events.put({"event": name, "data": data})

        def tok(t: int) -> dict:
            return {"id": t, "text": text.push([t])}

        def on_round(r: Round) -> None:
            put("round", {
                "accepted": [tok(t) for t in r.accepted_tokens],
                "rejected": [{"id": t, "text": token_text(self.tokenizer, t)}
                             for t in r.rejected_tokens],
                "next": tok(r.next_token) if r.emitted > r.accepted else None,
                "bonus": r.bonus})

        def on_token_plain(t: int) -> bool:
            put("token", tok(t))
            return cancel.is_set()

        def work() -> None:
            try:
                with self._lock:
                    if cancel.is_set():
                        return  # the client left while waiting in line
                    model = self.draft if p.mode == "draft" else self.target
                    put("start", {"mode": p.mode, "prompt_tokens": len(p.prompt_ids),
                                  "target": self.target_name,
                                  "draft": self.draft_name if p.mode != "target" else None,
                                  "k": p.k if p.mode == "speculative" else None,
                                  "repetition_penalty": p.repetition_penalty,
                                  "no_repeat_ngram": p.no_repeat_ngram})
                    rules = dict(repetition_penalty=p.repetition_penalty,
                                 no_repeat_ngram=p.no_repeat_ngram)
                    if p.mode == "speculative":
                        res = generate_speculative(self.draft, self.target, p.prompt_ids,
                                                   p.max_tokens, k=p.k,
                                                   temperature=p.temperature, seed=p.seed,
                                                   **rules,
                                                   on_token=lambda _t: cancel.is_set(),
                                                   on_round=on_round)
                    else:
                        res = generate(model, p.prompt_ids, p.max_tokens,
                                       temperature=p.temperature, seed=p.seed, **rules,
                                       on_token=on_token_plain)
                    put("done", {"text": self.tokenizer.decode_bytes(res.tokens)
                                 .decode("utf-8", errors="replace"),
                                 "tokens": res.tokens, "stopped": res.stopped,
                                 "stats": _stats_dict(res.stats)})
            except Exception as e:  # noqa: BLE001 - reported to the client
                put("error", {"message": str(e)})
            finally:
                events.put(finished)

        threading.Thread(target=work, daemon=True, name="specdec-generate").start()
        try:
            while True:
                item = events.get()
                if item is finished:
                    return
                yield item
        finally:
            cancel.set()  # consumer stopped early -> stop the engine too

    def run(self, p: GenerationParams) -> dict:
        """Non-streaming: generates everything, returns the `done` data plus all rounds."""
        rounds, result = [], None
        for ev in self.stream(p):
            if ev["event"] == "round":
                rounds.append(ev["data"])
            elif ev["event"] == "done":
                result = ev["data"]
            elif ev["event"] == "error":
                raise RuntimeError(ev["data"]["message"])
        result["rounds"] = rounds if p.mode == "speculative" else None
        result["mode"] = p.mode
        return result

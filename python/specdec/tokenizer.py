"""Text <-> token ids.

GPT-2 tokens are byte sequences, and one character (an emoji, an accented
letter) can be split across two tokens. So text is decoded as a stream:
TextStream holds on to incomplete bytes until the character is finished,
instead of printing broken characters.
"""
from __future__ import annotations

import codecs
from typing import Protocol, Sequence


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...
    def decode_bytes(self, ids: Sequence[int]) -> bytes: ...


class GPT2Tokenizer:
    """GPT-2's real tokenizer, via OpenAI's tiktoken library (fast, Rust-based).
    The first use downloads its vocabulary file once and caches it."""

    def __init__(self):
        import tiktoken
        self._enc = tiktoken.get_encoding("gpt2")

    def encode(self, text: str) -> list[int]:
        # encode_ordinary treats "<|endoftext|>" typed by a user as plain text
        return self._enc.encode_ordinary(text)

    def decode_bytes(self, ids: Sequence[int]) -> bytes:
        return self._enc.decode_bytes(list(ids))


class TextStream:
    """Turns a stream of token ids into text without splitting characters."""

    def __init__(self, tokenizer: Tokenizer):
        self._tok = tokenizer
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")

    def push(self, ids: Sequence[int]) -> str:
        """Text completed by these tokens ("" if a character is still incomplete)."""
        return self._utf8.decode(self._tok.decode_bytes(ids)) if ids else ""

    def flush(self) -> str:
        return self._utf8.decode(b"", final=True)


def token_text(tokenizer: Tokenizer, token: int) -> str:
    """One token on its own, for display (e.g. a rejected guess)."""
    return tokenizer.decode_bytes([token]).decode("utf-8", errors="replace")

"""Shared setup for the Python tests.

They use the tiny random models (vocab of 97) so they run in seconds with no
downloads, plus a stand-in tokenizer that needs no vocabulary file.
"""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))


class FakeTokenizer:
    """Maps bytes <-> the tiny models' 97 token ids. Not a real tokenizer:
    just enough to turn text into valid ids and ids into printable text."""

    def encode(self, text):
        return [b % 97 for b in text.encode()]

    def decode_bytes(self, ids):
        return bytes(32 + (i % 95) for i in ids)


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    import os
    d = Path(os.environ.get("SPECDEC_TINY_DIR", ROOT / "build" / "tiny"))
    if not (d / "tiny.bin").exists():
        d = tmp_path_factory.mktemp("tiny")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_tiny_model.py"), str(d)],
                       check=True)
    return d


@pytest.fixture(scope="session")
def models(tiny_dir):
    from specdec import Model
    target = Model(tiny_dir / "tiny.bin")
    draft = Model(tiny_dir / "tiny_draft.bin")
    yield target, draft
    target.close()
    draft.close()


@pytest.fixture()
def service(models):
    from specdec.service import GenerationService
    target, draft = models
    svc = GenerationService(target, draft, FakeTokenizer(), target_name="tiny",
                            draft_name="tiny_draft", max_tokens_limit=50)
    yield svc
    # A test may stop reading a stream early; let that generation finish
    # before the shared models are used again or freed.
    assert svc.wait_idle(), "a generation never finished"

"""The generation service: request checks and the event stream (no HTTP)."""
import threading

import pytest

from specdec.service import RequestError


def events_of(service, **kw):
    return list(service.stream(service.params(**kw)))


def test_speculative_event_stream(service):
    evs = events_of(service, prompt_ids=[5, 17, 42], max_tokens=20, k=3)
    names = [e["event"] for e in evs]
    assert names[0] == "start" and names[-1] == "done"
    assert set(names[1:-1]) == {"round"}
    done = evs[-1]["data"]
    rebuilt = []
    for e in evs[1:-1]:
        r = e["data"]
        rebuilt += [t["id"] for t in r["accepted"]]
        if r["next"]:
            rebuilt.append(r["next"]["id"])
        assert r["bonus"] == (not r["rejected"])
    assert rebuilt == done["tokens"] and len(rebuilt) == 20
    assert "".join(t["text"] for e in evs[1:-1] for t in e["data"]["accepted"] +
                   ([e["data"]["next"]] if e["data"]["next"] else [])) == done["text"]
    assert done["stats"]["generated"] == 20 and not done["stopped"]


def test_all_modes_agree_in_greedy(service):
    spec = service.run(service.params(prompt="hello", max_tokens=25, mode="speculative"))
    target = service.run(service.params(prompt="hello", max_tokens=25, mode="target"))
    draft = service.run(service.params(prompt="hello", max_tokens=25, mode="draft"))
    assert spec["tokens"] == target["tokens"]       # exact, as promised
    assert spec["rounds"] and target["rounds"] is None
    assert draft["tokens"] != target["tokens"]      # the draft really is a different model


def test_plain_mode_streams_token_events(service):
    evs = events_of(service, prompt="hi", max_tokens=7, mode="target")
    assert [e["event"] for e in evs] == ["start"] + ["token"] * 7 + ["done"]


@pytest.mark.parametrize("kw, msg", [
    ({}, "exactly one"),
    ({"prompt": "a", "prompt_ids": [1]}, "exactly one"),
    ({"prompt": ""}, "empty"),
    ({"prompt_ids": [99]}, "between 0 and 96"),
    ({"prompt_ids": [1] * 64}, "limit is 63"),
    ({"prompt": "a", "max_tokens": 51}, "max_tokens"),
    ({"prompt": "a", "max_tokens": 5, "mode": "fast"}, "mode must be"),
    ({"prompt": "a", "max_tokens": 5, "k": 8}, "k must be"),
])
def test_bad_requests_are_rejected(service, kw, msg):
    with pytest.raises(RequestError, match=msg):
        service.params(**kw)


def test_speculative_needs_a_draft(models):
    from conftest import FakeTokenizer
    from specdec.service import GenerationService
    solo = GenerationService(models[0], None, FakeTokenizer())
    with pytest.raises(RequestError, match="needs a draft"):
        solo.params(prompt="a")
    assert solo.health()["speculative_available"] is False
    assert solo.run(solo.params(prompt="a", mode="target", max_tokens=3))["tokens"]


def test_stopping_the_stream_stops_the_engine(service):
    stream = service.stream(service.params(prompt="a", max_tokens=50, mode="target"))
    first_two = [next(stream), next(stream)]
    assert first_two[1]["event"] == "token"
    stream.close()  # like a web client disconnecting
    # the engine notices, finishes, and frees the lock for the next request
    out = service.run(service.params(prompt="a", max_tokens=5))
    assert len(out["tokens"]) == 5


def test_requests_take_turns(service):
    results, errors = [], []

    def worker(seed):
        try:
            p = service.params(prompt="go", max_tokens=30, temperature=0.9, seed=seed)
            results.append((seed, service.run(p)["tokens"]))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker, args=(s,)) for s in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert not errors and len(results) == 4
    # each matches what the same request gives when run alone
    for seed, tokens in results:
        p = service.params(prompt="go", max_tokens=30, temperature=0.9, seed=seed)
        assert service.run(p)["tokens"] == tokens


def test_health(service):
    h = service.health()
    assert h["status"] == "ok" and h["device"] == "cpu" and h["speculative_available"]
    assert h["target"]["name"] == "tiny" and h["draft"]["layers"] == 2


def test_a_client_that_gave_up_never_starts_the_engine(service):
    cancel = threading.Event()
    cancel.set()  # e.g. the browser closed while this request waited in line
    assert list(service.stream(service.params(prompt="a", max_tokens=5), cancel)) == []

"""The HTTP API, tested over real HTTP: each test talks to an actual server
(uvicorn) running in the background, like a browser would."""
import json
import socket
import threading
import time
import urllib.error
import urllib.request

import pytest

pytest.importorskip("fastapi")
uvicorn = pytest.importorskip("uvicorn")


@pytest.fixture(scope="module")
def base_url(models):
    from conftest import FakeTokenizer
    from specdec.server import create_app
    from specdec.service import GenerationService

    svc = GenerationService(models[0], models[1], FakeTokenizer(), target_name="tiny",
                            draft_name="tiny_draft", max_tokens_limit=50)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(svc), host="127.0.0.1", port=port,
                                           log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(5)


def post(url, body, headers=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    return urllib.request.urlopen(req, timeout=30)


def parse_sse(raw: str) -> list:
    events = []
    for block in raw.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append({"event": lines["event"], "data": json.loads(lines["data"])})
    return events


def test_health(base_url):
    h = json.load(urllib.request.urlopen(base_url + "/health"))
    assert h["status"] == "ok" and h["target"]["name"] == "tiny" and h["speculative_available"]


def test_generate_json(base_url):
    body = {"prompt": "The best thing", "max_tokens": 20, "stream": False}
    spec = json.load(post(base_url + "/generate", body))
    target = json.load(post(base_url + "/generate", {**body, "mode": "target"}))
    assert spec["tokens"] == target["tokens"] and len(spec["tokens"]) == 20
    assert spec["mode"] == "speculative" and spec["rounds"]
    assert spec["stats"]["tokens_per_target_pass"] >= 1


def test_generate_streams_server_sent_events(base_url):
    resp = post(base_url + "/generate", {"prompt_ids": [5, 17, 42], "max_tokens": 15, "k": 3})
    assert resp.headers["Content-Type"].startswith("text/event-stream")
    events = parse_sse(resp.read().decode())
    assert events[0]["event"] == "start" and events[0]["data"]["k"] == 3
    assert events[-1]["event"] == "done"
    rebuilt = []
    for e in events[1:-1]:
        assert e["event"] == "round"
        rebuilt += [t["id"] for t in e["data"]["accepted"]]
        if e["data"]["next"]:
            rebuilt.append(e["data"]["next"]["id"])
    assert rebuilt == events[-1]["data"]["tokens"]


@pytest.mark.parametrize("body, status", [
    ({"prompt": "a", "k": 9}, 422),                 # out of range: caught by FastAPI
    ({"prompt": "a", "mode": "fast"}, 422),
    ({"prompt": "a", "max_tokens": "lots"}, 422),
    ({"prompt": "a", "repetition_penalty": 3}, 422),
    ({"prompt": "a", "prompt_ids": [1]}, 400),      # caught by our own checks
    ({"prompt_ids": [500]}, 400),
    ({"prompt": "a", "max_tokens": 51}, 400),
])
def test_bad_requests(base_url, body, status):
    with pytest.raises(urllib.error.HTTPError) as e:
        post(base_url + "/generate", body)
    assert e.value.code == status
    assert "detail" in json.load(e.value)


def test_client_disconnect_frees_the_engine(base_url):
    resp = post(base_url + "/generate", {"prompt": "a", "max_tokens": 50, "mode": "target"})
    resp.readline()  # read a little of the stream...
    resp.close()     # ...then hang up
    t0 = time.time()
    out = json.load(post(base_url + "/generate",
                         {"prompt": "b", "max_tokens": 5, "stream": False}))
    assert len(out["tokens"]) == 5 and time.time() - t0 < 10


def test_cors_allows_browser_pages(base_url):
    resp = urllib.request.urlopen(urllib.request.Request(
        base_url + "/health", headers={"Origin": "http://localhost:5173"}))
    assert resp.headers.get("access-control-allow-origin") in ("*", "http://localhost:5173")


def test_interactive_docs_exist(base_url):
    spec = json.load(urllib.request.urlopen(base_url + "/openapi.json"))
    assert "/generate" in spec["paths"] and "/health" in spec["paths"]


def test_docs_example_request_is_valid(base_url):
    # "Try it out" on /docs pre-fills this example; it must be accepted as-is.
    from specdec.server import GenerateRequest
    example = GenerateRequest.model_json_schema()["examples"][0]
    assert "prompt" in example and "prompt_ids" not in example
    example["max_tokens"] = 10  # the test server's limit is 50
    out = json.load(post(base_url + "/generate", example))
    assert len(out["tokens"]) == 10


def test_rules_over_http(base_url):
    body = {"prompt": "The best thing", "max_tokens": 20, "stream": False,
            "repetition_penalty": 1.2, "no_repeat_ngram": 3}
    spec = json.load(post(base_url + "/generate", body))
    target = json.load(post(base_url + "/generate", {**body, "mode": "target"}))
    assert spec["tokens"] == target["tokens"]

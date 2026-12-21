"""Smoke test for the VULPES OpenAI-compatible server.

Usage: python scripts/test_server.py [base_url]
Start the server first: vulpes serve --model models/tiny-ru.vpm --tokenizer models/ru.vbt --port 8080
"""
import json
import sys
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8080"


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def post(path, obj):
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    assert get("/health")["status"] == "ok"
    ids = [m["id"] for m in get("/v1/models")["data"]]
    assert "vulpes" in ids, ids

    j = post(
        "/v1/chat/completions",
        {
            "model": "vulpes",
            "messages": [{"role": "user", "content": "Привет!"}],
            "max_tokens": 40,
            "temperature": 0.2,
            "top_k": 10,
            "seed": 42,
        },
    )
    assert j["object"] == "chat.completion"
    assert j["choices"][0]["message"]["role"] == "assistant"
    c = j["choices"][0]["message"]["content"]
    print("chat:", json.dumps(c, ensure_ascii=True)[:110])
    print("chat starts with Privet:", c.startswith("Привет"))

    # Multi-turn history must be accepted.
    j2 = post(
        "/v1/chat/completions",
        {
            "model": "vulpes",
            "messages": [
                {"role": "user", "content": "Привет!"},
                {"role": "assistant", "content": "Привет! Я — VULPES."},
                {"role": "user", "content": "Кто ты?"},
            ],
            "max_tokens": 24,
            "temperature": 0.0,
        },
    )
    c2 = j2["choices"][0]["message"]["content"]
    print("multi-turn len:", len(c2), "ascii head:", json.dumps(c2[:12], ensure_ascii=True))

    k = post(
        "/v1/completions",
        {
            "model": "vulpes",
            "prompt": "<|user|>Привет!<|assistant|>",
            "max_tokens": 24,
            "temperature": 0.2,
            "top_k": 10,
        },
    )
    assert k["object"] == "text_completion"
    t = k["choices"][0]["text"]
    assert len(t) > 0
    print("completion len:", len(t), "ascii head:", json.dumps(t[:12], ensure_ascii=True))

    # Streaming (SSE): same seed/params must reproduce the non-streaming text.
    data = json.dumps(
        {
            "model": "vulpes",
            "messages": [{"role": "user", "content": "Привет!"}],
            "max_tokens": 40,
            "temperature": 0.2,
            "top_k": 10,
            "seed": 42,
            "stream": True,
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=data, headers={"Content-Type": "application/json"})
    events = []
    with urllib.request.urlopen(req, timeout=60) as r:
        assert "text/event-stream" in r.headers.get("Content-Type", ""), r.headers.get("Content-Type")
        for raw in r:
            line = raw.decode("utf-8").strip()
            if line.startswith("data: "):
                events.append(line[6:])
    assert events and events[-1] == "[DONE]", events[-3:]
    chunks = [json.loads(e) for e in events[:-1]]
    assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
    streamed = "".join(ch["choices"][0]["delta"].get("content", "") for ch in chunks)
    finish = chunks[-1]["choices"][0]["finish_reason"]
    print("stream pieces:", len(chunks) - 1, "finish:", finish, "matches non-stream:", streamed == c)
    assert streamed == c, (streamed, c)

    # Concurrent requests (each connection is its own thread).
    from concurrent.futures import ThreadPoolExecutor

    def ask(i):
        return post(
            "/v1/chat/completions",
            {"model": "vulpes", "messages": [{"role": "user", "content": "Привет!"}], "max_tokens": 24, "temperature": 0.2, "top_k": 10, "seed": 42},
        )["choices"][0]["message"]["content"]

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(ask, range(8)))
    assert all(r == results[0] for r in results), results
    print("concurrent requests: 8/8 OK")

    # Grammar-constrained JSON object over HTTP.
    jg = post(
        "/v1/chat/completions",
        {
            "model": "vulpes",
            "messages": [{"role": "user", "content": "Привет!"}],
            "max_tokens": 80,
            "temperature": 0.8,
            "top_k": 40,
            "seed": 3,
            "grammar": "json-object",
        },
    )
    cg = jg["choices"][0]["message"]["content"]
    fr = jg["choices"][0]["finish_reason"]
    if fr == "stop":
        # Grammar finished the root value: the text must be a complete JSON object.
        assert isinstance(json.loads(cg), dict), cg
        print("grammar json-object: valid object,", json.dumps(cg, ensure_ascii=True)[:48])
    else:
        # Cut by max_tokens: must still be a valid JSON-object prefix.
        assert cg.lstrip().startswith("{"), cg
        print("grammar json-object: valid prefix (length limit),", json.dumps(cg[:24], ensure_ascii=True))

    # Mirostat v2 over HTTP.
    jm = post(
        "/v1/chat/completions",
        {
            "model": "vulpes",
            "messages": [{"role": "user", "content": "Привет!"}],
            "max_tokens": 24,
            "temperature": 0.8,
            "mirostat": 2,
            "tau": 3.0,
            "eta": 0.1,
            "seed": 1,
        },
    )
    assert len(jm["choices"][0]["message"]["content"]) > 0
    print("mirostat: OK")

    # Unknown grammar must produce 400.
    try:
        post("/v1/chat/completions", {"model": "vulpes", "messages": [{"role": "user", "content": "x"}], "grammar": "yaml"})
        print("FAIL: unknown grammar accepted")
        return 1
    except urllib.error.HTTPError as e:
        assert e.code == 400
        print("unknown grammar -> 400 OK")

    # Invalid JSON must produce a 400 with an error object.
    try:
        req = urllib.request.Request(
            BASE + "/v1/chat/completions", data=b"{bad", headers={"Content-Type": "application/json"}
        )
        urllib.request.urlopen(req, timeout=10)
        print("FAIL: bad json accepted")
        return 1
    except urllib.error.HTTPError as e:
        assert e.code == 400
        err = json.loads(e.read().decode("utf-8"))
        assert "error" in err
        print("bad json -> 400 OK")

    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

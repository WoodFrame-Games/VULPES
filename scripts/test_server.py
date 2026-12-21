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
        {"model": "vulpes", "prompt": "Что такое VULPES?", "max_tokens": 24, "temperature": 0.0},
    )
    assert k["object"] == "text_completion"
    t = k["choices"][0]["text"]
    print("completion len:", len(t), "ascii head:", json.dumps(t[:12], ensure_ascii=True))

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

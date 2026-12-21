"""Fetch Russian Wikipedia article texts via the Hugging Face datasets-server API.

Usage: python scripts/fetch_corpus_ru.py [target_mb] [out_path]
Source: wikimedia/wikipedia (config 20231101.ru, split train), CC BY-SA 4.0.
For local training experiments only.
"""
import json
import sys
import urllib.request

API = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=wikimedia%2Fwikipedia&config=20231101.ru&split=train&offset={offset}&length={length}"
)
UA = {"User-Agent": "VULPES-corpus-builder/0.1"}


def fetch_rows(offset: int, length: int):
    req = urllib.request.Request(API.format(offset=offset, length=length), headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        j = json.loads(r.read().decode("utf-8"))
    return [row["row"]["text"] for row in j.get("rows", [])]


def main():
    target_mb = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    out = sys.argv[2] if len(sys.argv) > 2 else "models/corpus_ru.txt"
    target = int(target_mb * 1_000_000)
    parts = []
    size = 0
    offset = 0
    batch = 8
    while size < target:
        texts = fetch_rows(offset, batch)
        if not texts:
            print(f"\nno more rows at offset {offset}")
            break
        offset += len(texts)
        for t in texts:
            if len(t) < 200:
                continue
            parts.append(t.strip())
            size += len(t) + 2
        print(f"\rrows {offset}, {size / 1e6:.2f} MB", end="", flush=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n\n".join(parts) + "\n")
    print(f"\nwrote {out}: {len(parts)} articles, {size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()

"""Convert Minerva's teacher corpus (jsonl with prompt/completion) into VULPES chat files.

Usage: python scripts/teacher_to_chat.py [teacher.jsonl] [out_train.txt] [out_val.txt] [val_stories]

Each story becomes:
  U: <prompt>
  A: <completion>
so `vulpes train --data out_train.txt` applies the SFT mask (loss only on the teacher
completion) and `vulpes generate --prompt <prompt>` reproduces the chat template.
The last `val_stories` stories go to the validation file.
"""
import json
import re
import sys


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else r"C:\Work\Minerva\training\data\teacher_qwen3_4b.jsonl"
    out_train = sys.argv[2] if len(sys.argv) > 2 else "models/teacher_train.txt"
    out_val = sys.argv[3] if len(sys.argv) > 3 else "models/teacher_val.txt"
    n_val = int(sys.argv[4]) if len(sys.argv) > 4 else 40

    stories = []
    seen = set()
    with open(src, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                j = json.loads(line)
            except ValueError:
                continue
            p = clean(j.get("prompt", ""))
            c = clean(j.get("completion", ""))
            if len(p) < 10 or len(c) < 30 or p in seen:
                continue
            seen.add(p)
            stories.append((p, c))

    val = stories[-n_val:] if n_val > 0 else []
    train = stories[: len(stories) - len(val)]

    def write(path, items):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for p, c in items:
                f.write(f"U: {p}\nA: {c}\n\n")

    write(out_train, train)
    write(out_val, val)
    chars = sum(len(p) + len(c) for p, c in stories)
    print(f"stories {len(stories)} (train {len(train)}, val {len(val)}), {chars / 1e6:.2f}M chars -> {out_train}, {out_val}")


if __name__ == "__main__":
    main()

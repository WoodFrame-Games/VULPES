"""Render processed chat JSONL into Qwen3.5 chat-template text rows."""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from transformers import AutoTokenizer

MODEL = r"C:\Work\VULPES\models\qwen3.5-2b"
DIR = r"C:\Work\VULPES\TGDATA\processed"

_tok = None


def _init():
    global _tok
    _tok = AutoTokenizer.from_pretrained(MODEL)


def render_line(line):
    row = json.loads(line)
    text = _tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
    return json.dumps({"text": text, "date": row.get("date", 0)}, ensure_ascii=False) + "\n"


def process(src, dst, workers=8):
    lines = open(src, "r", encoding="utf-8").read().splitlines()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
        out = list(ex.map(render_line, lines, chunksize=500))
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(out)
    print(dst, len(out), "rows")


if __name__ == "__main__":
    process(os.path.join(DIR, "train.jsonl"), os.path.join(DIR, "train_text.jsonl"))
    process(os.path.join(DIR, "val.jsonl"), os.path.join(DIR, "val_text.jsonl"))

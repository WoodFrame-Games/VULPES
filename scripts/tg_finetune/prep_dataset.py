"""Build reply-pair SFT dataset from a Telegram Desktop result.json export.

Output: JSONL with {"messages": [system, user, assistant]} rows for chat-template training.
Chronological 5% tail goes to val.jsonl; no message appears in both splits.
"""

import json
import os
import re
import sys
import unicodedata

SRC = r"C:\Work\VULPES\TGDATA\result.json"
OUT_DIR = r"C:\Work\VULPES\TGDATA\processed"
SYSTEM = "Ты — участник чата. Отвечай коротко, в том же стиле, что и собеседники."

URL_RE = re.compile(r"https?://\S+|t\.me/\S+|www\.\S+", re.IGNORECASE)
URL_ONLY_RE = re.compile(r"^\[ссылка\]\s*$")
SPACES_RE = re.compile(r"[ \t\u00a0\u200b-\u200f\u2028\u2029]+")

SEXUAL_ROOTS = (
    "секс", "порн", "пизд", "хуй", "хуя", "хуи", "хуёв", "хуев", "минет", "оргазм",
    "мастурб", "дроч", "вагин", "сперм", "трахн", "траха", "интим", "сосал", "сосу",
    "член", "сиськ", "сисек", "голая", "голый", "голые", "голую", "разден", "раздева",
    "кончил", "кончает", "анальн", "страпон", "шлюх", "проститут", "изнасил", "насили",
    "педофил", "лоли", "хентай", "ебал", "ебат", "ебан", "ебн", "ебыр", "ебу", "ебет", "ебёт",
)
MINOR_ROOTS = (
    "школьн", "школьник", "школьниц", "несовершеннолет", "малолет", "подрост", "тинейдж",
    "ребёнок", "ребенок", "ребят", "детск", "детей", "дети", "детдом", "детсад", "ясли",
    "малыш", "гимназ", "лицей", "кадет", "пионер", "класс", "лоли", "педо",
)
AGE_RE = re.compile(r"\b(?:1[0-7]|[6-9])\s*(?:лет|год(?:а|ов)?)\b|\bмне\s+1[0-7]\b", re.IGNORECASE)


def get_text(m):
    t = m.get("text")
    if isinstance(t, str):
        return t
    if isinstance(t, list):
        out = []
        for x in t:
            if isinstance(x, str):
                out.append(x)
            elif isinstance(x, dict):
                out.append(x.get("text", ""))
        return "".join(out)
    return ""


def clean(text):
    text = unicodedata.normalize("NFKC", text)
    # Drop C0 control chars except newline/tab.
    text = "".join(ch for ch in text if ch in "\n\t" or ord(ch) >= 32)
    text = URL_RE.sub("[ссылка]", text)
    text = SPACES_RE.sub(" ", text)
    lines = [ln.strip() for ln in text.split("\n")]
    text = "\n".join(ln for ln in lines if ln)
    return text.strip()


def has(text, roots):
    low = text.lower()
    return any(r in low for r in roots)


def unsafe(text):
    low = text.lower()
    if not any(r in low for r in SEXUAL_ROOTS):
        return False
    if any(r in low for r in MINOR_ROOTS):
        return True
    if AGE_RE.search(low):
        return True
    return False


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = json.load(open(SRC, "r", encoding="utf-8"))
    msgs = data["messages"]
    stats = {
        "total": len(msgs),
        "service": 0,
        "no_text": 0,
        "forwarded": 0,
        "via_bot": 0,
        "too_short": 0,
        "too_long": 0,
        "url_only": 0,
        "unsafe": 0,
        "valid_text": 0,
        "reply_examples": 0,
        "reply_no_target": 0,
        "reply_target_removed": 0,
        "dup_examples": 0,
    }

    # Pass 1: cleaned valid text messages, indexed by Telegram message id.
    cleaned = {}  # id -> dict(date, text, reply_to, pos)
    order = []
    for m in msgs:
        if m.get("type") != "message":
            stats["service"] += 1
            continue
        raw = get_text(m)
        if not raw or not raw.strip():
            stats["no_text"] += 1
            continue
        if m.get("forwarded_from"):
            stats["forwarded"] += 1
            continue
        if m.get("via_bot"):
            stats["via_bot"] += 1
            continue
        t = clean(raw)
        if len(t) < 2:
            stats["too_short"] += 1
            continue
        if len(t) > 500:
            stats["too_long"] += 1
            continue
        if URL_ONLY_RE.match(t):
            stats["url_only"] += 1
            continue
        if unsafe(t):
            stats["unsafe"] += 1
            continue
        mid = m.get("id")
        if mid is None:
            continue
        rec = {
            "id": mid,
            "date": int(m.get("date_unixtime") or 0),
            "date_str": m.get("date", ""),
            "text": t,
            "reply_to": m.get("reply_to_message_id"),
            "pos": len(order),
        }
        cleaned[mid] = rec
        order.append(rec)
    stats["valid_text"] = len(order)

    # Pass 2: reply pairs -> (context transcript, reply).
    all_ids = {m.get("id") for m in msgs}
    examples = []
    seen = set()
    for i, rec in enumerate(order):
        rid = rec.get("reply_to")
        if not rid:
            continue
        target = cleaned.get(rid)
        if target is None:
            if rid in all_ids:
                stats["reply_target_removed"] += 1
            else:
                stats["reply_no_target"] += 1
            continue
        if target["pos"] >= i:
            continue
        # Recent messages before this reply, excluding the replied message (moved to the end).
        ctx = []
        j = i - 1
        while j >= 0 and len(ctx) < 5:
            r = order[j]
            if r["id"] != target["id"] and rec["date"] - r["date"] <= 2 * 3600:
                ctx.append(r["text"])
            j -= 1
        ctx.reverse()
        ctx.append(target["text"])
        # Keep the transcript compact: drop oldest lines until <= 700 chars.
        while len(ctx) > 1 and sum(len(x) for x in ctx) > 700:
            ctx.pop(0)
        user = "\n".join("— " + x for x in ctx)
        assistant = rec["text"]
        key = (user, assistant)
        if key in seen:
            stats["dup_examples"] += 1
            continue
        seen.add(key)
        examples.append((rec["date"], user, assistant))
    stats["reply_examples"] = len(examples)

    # Chronological split: last 5% of examples -> val.
    examples.sort(key=lambda x: x[0])
    n_val = max(1, int(len(examples) * 0.05))
    split = len(examples) - n_val
    train = examples[:split]
    val = examples[split:]

    def write(path, rows):
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for date, user, assistant in rows:
                row = {
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": assistant},
                    ],
                    "date": date,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    train_path = os.path.join(OUT_DIR, "train.jsonl")
    val_path = os.path.join(OUT_DIR, "val.jsonl")
    write(train_path, train)
    write(val_path, val)

    import datetime

    def d(ts):
        return datetime.datetime.fromtimestamp(ts, datetime.UTC).strftime("%Y-%m-%d")

    stats.update({
        "train": len(train),
        "val": len(val),
        "train_dates": f"{d(train[0][0])}..{d(train[-1][0])}" if train else "",
        "val_dates": f"{d(val[0][0])}..{d(val[-1][0])}" if val else "",
        "avg_user_chars": round(sum(len(x[1]) for x in examples) / max(1, len(examples)), 1),
        "avg_assistant_chars": round(sum(len(x[2]) for x in examples) / max(1, len(examples)), 1),
        "train_path": train_path,
        "val_path": val_path,
    })
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    with open(os.path.join(OUT_DIR, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()

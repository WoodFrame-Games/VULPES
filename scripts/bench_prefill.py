"""Long-prefill benchmark: trains nothing, only times one `vulpes generate` call.

Usage: python scripts/bench_prefill.py [exe] [model.vpm] [tokenizer.vbt] [repeats]
"""
import subprocess
import sys
import time

exe = sys.argv[1] if len(sys.argv) > 1 else "target/release/vulpes.exe"
model = sys.argv[2] if len(sys.argv) > 2 else "models/bench1024.vpm"
tok = sys.argv[3] if len(sys.argv) > 3 else "models/ru.vbt"
repeats = int(sys.argv[4]) if len(sys.argv) > 4 else 1

prompt = "Привет! Я — VULPES, небольшая русскоязычная модель. " * 45
for _ in range(repeats):
    t0 = time.perf_counter()
    out = subprocess.run(
        [exe, "generate", "--model", model, "--tokenizer", tok, "--prompt", prompt,
         "--raw", "--tokens", "4", "--temp", "0", "--ids"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    dt = time.perf_counter() - t0
    lines = [l for l in out.stdout.splitlines() if l.startswith("ids:")]
    n = len(lines[0][5:].split(",")) if lines else 0
    print(f"prefill+4 tokens: {dt * 1000:.0f} ms, history {n} tokens, rc={out.returncode}")
    if out.returncode != 0:
        print(out.stderr[-400:])

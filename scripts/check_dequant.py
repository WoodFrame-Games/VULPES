"""Validate VULPES GGUF dequantization against the reference `gguf` Python package.

Usage: python scripts/check_dequant.py <vulpes.exe> <file.gguf> [more.gguf ...]

For every tensor, dumps VULPES' dequantized floats (dump-tensor) and compares them
with gguf.quants.dequantize(raw, tensor_type). Exits non-zero on mismatch > tol.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import gguf
from gguf.quants import dequantize


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    exe = Path(sys.argv[1])
    rc = 0
    for model in sys.argv[2:]:
        reader = gguf.GGUFReader(model)
        worst = 0.0
        worst_name = ""
        n = 0
        with tempfile.TemporaryDirectory() as td:
            for t in reader.tensors:
                out = Path(td) / "t.f32"
                subprocess.run(
                    [str(exe), "dump-tensor", "--model", str(model), "--name", t.name, "--out", str(out)],
                    check=True,
                    capture_output=True,
                )
                ours = np.frombuffer(out.read_bytes(), dtype="<f4")
                ref = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32).ravel()
                if ours.size != ref.size:
                    print(f"FAIL {model} {t.name}: size {ours.size} != {ref.size}")
                    rc = 1
                    continue
                diff = float(np.max(np.abs(ours - ref))) if ours.size else 0.0
                if diff > worst:
                    worst, worst_name = diff, t.name
                if diff > 2e-3:
                    print(f"FAIL {model} {t.name} type={t.tensor_type}: max abs diff {diff:.6f}")
                    rc = 1
                n += 1
        print(f"{Path(model).name}: {n} tensors, worst |diff| {worst:.6f} ({worst_name})")
    print("OK" if rc == 0 else "MISMATCH")
    return rc


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""PyTorch reference LLaMA (same architecture as VULPES) for parity + speed comparison.

Usage:
  python bench/compare_torch.py parity <checkpoint.vpm> <batch.bin>
  python bench/compare_torch.py bench --device cpu|cuda --threads 16 --batch 64 --micro 8 --steps 10 --dtype fp32|tf32|bf16 [--compile]
"""

import argparse
import math
import os
import struct
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


def read_vpm(path):
    b = open(path, "rb").read()
    off = 0
    assert b[:8] == b"VULPESM1", "not a VULPESM1 checkpoint"
    off = 8
    (ver,) = struct.unpack_from("<I", b, off); off += 4
    vocab, dim, n_layers, n_heads, n_kv_heads, ffn_dim, ctx = struct.unpack_from("<7I", b, off); off += 28
    rope_base, rms_eps = struct.unpack_from("<2f", b, off); off += 8
    (tie,) = struct.unpack_from("<I", b, off); off += 4
    (nmeta,) = struct.unpack_from("<I", b, off); off += 4
    for _ in range(nmeta):
        l, = struct.unpack_from("<I", b, off); off += 4 + l
        l, = struct.unpack_from("<I", b, off); off += 4 + l
    (nparams,) = struct.unpack_from("<I", b, off); off += 4
    params = {}
    for _ in range(nparams):
        l, = struct.unpack_from("<I", b, off); off += 4
        name = b[off:off + l].decode(); off += l
        (ndim,) = struct.unpack_from("<I", b, off); off += 4
        dims = struct.unpack_from("<%dI" % ndim, b, off); off += 4 * ndim
        n = 1
        for d in dims:
            n *= d
        arr = torch.frombuffer(bytearray(b[off:off + 4 * n]), dtype=torch.float32).reshape(dims).clone()
        off += 4 * n
        params[name] = arr
    cfg = dict(vocab_size=vocab, dim=dim, n_layers=n_layers, n_heads=n_heads, n_kv_heads=n_kv_heads,
               ffn_dim=ffn_dim, ctx_len=ctx, rope_base=rope_base, rms_eps=rms_eps, tie_embeddings=bool(tie))
    return cfg, params


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * r * self.weight


def rope_tables(max_t, head_dim, base):
    half = head_dim // 2
    freqs = torch.tensor([base ** (-2.0 * i / head_dim) for i in range(half)], dtype=torch.float32)
    pos = torch.arange(max_t, dtype=torch.float32)
    ang = pos[:, None] * freqs[None, :]
    return torch.cos(ang), torch.sin(ang)


def apply_rope(x, cos, sin):
    # x: [B, T, H, D]
    d = x.shape[-1]
    half = d // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    t = x.shape[1]
    c = cos[:t].view(1, t, 1, half)
    s = sin[:t].view(1, t, 1, half)
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["dim"]
        kv = cfg["n_kv_heads"] * (d // cfg["n_heads"])
        f = cfg["ffn_dim"]
        self.attn_norm = RMSNorm(d, cfg["rms_eps"])
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, kv, bias=False)
        self.wv = nn.Linear(d, kv, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.ffn_norm = RMSNorm(d, cfg["rms_eps"])
        self.wg = nn.Linear(d, f, bias=False)
        self.wu = nn.Linear(d, f, bias=False)
        self.wd = nn.Linear(f, d, bias=False)
        self.cfg = cfg

    def forward(self, x, cos, sin):
        cfg = self.cfg
        B, T, _ = x.shape
        H, KVH = cfg["n_heads"], cfg["n_kv_heads"]
        D = cfg["dim"] // H
        rep = H // KVH
        xn = self.attn_norm(x)
        q = self.wq(xn).view(B, T, H, D)
        k = self.wk(xn).view(B, T, KVH, D)
        v = self.wv(xn).view(B, T, KVH, D).transpose(1, 2)
        q = apply_rope(q, cos, sin).transpose(1, 2)
        k = apply_rope(k, cos, sin).transpose(1, 2)
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).reshape(B, T, H * D)
        x = x + self.wo(o)
        xn = self.ffn_norm(x)
        h = F.silu(self.wg(xn)) * self.wu(xn)
        x = x + self.wd(h)
        return x


class TorchLlama(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["dim"])
        self.layers = nn.ModuleList([Layer(cfg) for _ in range(cfg["n_layers"])])
        self.norm = RMSNorm(cfg["dim"], cfg["rms_eps"])
        head_dim = cfg["dim"] // cfg["n_heads"]
        cos, sin = rope_tables(cfg["ctx_len"], head_dim, cfg["rope_base"])
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)
        if not cfg["tie_embeddings"]:
            self.out = nn.Linear(cfg["dim"], cfg["vocab_size"], bias=False)
        else:
            self.out = None

    def forward(self, ids):
        x = self.tok_emb(ids)
        for layer in self.layers:
            x = layer(x, self.cos, self.sin)
        x = self.norm(x)
        w = self.tok_emb.weight if self.out is None else self.out.weight
        return F.linear(x, w)


def load_model(ckpt):
    cfg, params = read_vpm(ckpt)
    model = TorchLlama(cfg)
    sd = {}
    for name, t in params.items():
        if name == "token_embd.weight":
            sd["tok_emb.weight"] = t
        elif name == "output_norm.weight":
            sd["norm.weight"] = t
        elif name == "output.weight":
            sd["out.weight"] = t
        else:
            # blk.N.attn_norm.weight -> layers.N.attn_norm.weight; blk.N.attn_q.weight -> layers.N.wq.weight
            parts = name.split(".")
            l = parts[1]
            leaf = parts[2]
            mp = {
                "attn_norm": "attn_norm", "ffn_norm": "ffn_norm",
                "attn_q": "wq", "attn_k": "wk", "attn_v": "wv", "attn_output": "wo",
                "ffn_gate": "wg", "ffn_up": "wu", "ffn_down": "wd",
            }
            sd[f"layers.{l}.{mp[leaf]}.weight"] = t
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print("state_dict missing", missing, "unexpected", unexpected, file=sys.stderr)
    return cfg, model


def cmd_parity(args):
    cfg, model = load_model(args.ckpt)
    model.eval()
    raw = open(args.batch, "rb").read()
    u = struct.unpack("<%dI" % (len(raw) // 4), raw)
    t = cfg["ctx_len"]
    total = len(u) // 2
    batch = total // t
    x = torch.tensor(u[:total], dtype=torch.long).view(batch, t)
    y = torch.tensor(u[total:], dtype=torch.long).view(batch, t)
    with torch.no_grad():
        logits = model(x)
        per_row = F.cross_entropy(logits.view(-1, cfg["vocab_size"]), y.view(-1), reduction="none").view(batch, t)
        loss = per_row.mean().item()
        seq = per_row.mean(dim=1)
    print("torch_eval_loss %.8f" % loss)
    for i in range(min(3, batch)):
        print("seq%d %.8f" % (i, seq[i].item()))


def cmd_bench(args):
    torch.manual_seed(1337)
    if args.device == "cpu":
        torch.set_num_threads(args.threads)
        device = "cpu"
    else:
        device = "cuda"
        if args.dtype == "tf32":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        else:
            torch.backends.cuda.matmul.allow_tf32 = False
    cfg, model = load_model(args.ckpt)
    model = model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    T = cfg["ctx_len"]
    V = cfg["vocab_size"]
    g = torch.Generator().manual_seed(123)
    x = torch.randint(0, V, (args.batch, T), generator=g).to(device)
    y = torch.randint(0, V, (args.batch, T), generator=g).to(device)
    if args.compile:
        model = torch.compile(model)

    def step():
        opt.zero_grad(set_to_none=True)
        for m in range(0, args.batch, args.micro):
            xb = x[m:m + args.micro]
            yb = y[m:m + args.micro]
            frac = xb.shape[0] / args.batch
            if args.dtype == "bf16":
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    logits = model(xb)
                    loss = F.cross_entropy(logits.view(-1, V).float(), yb.view(-1)) * frac
            else:
                logits = model(xb)
                loss = F.cross_entropy(logits.view(-1, V), yb.view(-1)) * frac
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        return loss.item()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(args.warmup):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        step()
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    toks = args.batch * T * args.steps
    mem = ""
    if device == "cuda":
        mem = " peak_vram=%.0fMB" % (torch.cuda.max_memory_allocated() / 1e6)
    dev_name = "cpu" if device == "cpu" else torch.cuda.get_device_name(0)
    print("torch %s [%s%s] batch=%d micro=%d: %.3f s/step  %.0f tok/s%s" % (
        dev_name, device, "/" + args.dtype, args.batch, args.micro, dt / args.steps, toks / dt, mem))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("parity")
    pp.add_argument("ckpt")
    pp.add_argument("batch")
    pb = sub.add_parser("bench")
    pb.add_argument("--ckpt", default="models/_cmp_ckpt.vpm")
    pb.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    pb.add_argument("--threads", type=int, default=16)
    pb.add_argument("--batch", type=int, default=64)
    pb.add_argument("--micro", type=int, default=8)
    pb.add_argument("--steps", type=int, default=10)
    pb.add_argument("--warmup", type=int, default=2)
    pb.add_argument("--dtype", default="fp32", choices=["fp32", "tf32", "bf16"])
    pb.add_argument("--compile", action="store_true")
    args = p.parse_args()
    if args.cmd == "parity":
        cmd_parity(args)
    else:
        cmd_bench(args)


if __name__ == "__main__":
    main()

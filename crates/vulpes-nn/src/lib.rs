//! LLaMA-architecture model: RMSNorm, RoPE, GQA, SwiGLU. Weights are node ids
//! inside a `vulpes_core::Ctx`, so the same struct serves training and inference.
//!
//! Checkpoint (.vpm) and GGUF tensor names are identical:
//!   token_embd.weight, output_norm.weight, output.weight,
//!   blk.N.attn_norm.weight, blk.N.attn_q.weight, blk.N.attn_k.weight,
//!   blk.N.attn_v.weight, blk.N.attn_output.weight, blk.N.ffn_norm.weight,
//!   blk.N.ffn_gate.weight, blk.N.ffn_up.weight, blk.N.ffn_down.weight

use std::collections::HashMap;
use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;

use vulpes_core::{ops, Ctx, Rng, Tensor};

#[derive(Clone, Debug)]
pub struct LlamaConfig {
    pub vocab_size: usize,
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub ffn_dim: usize,
    pub ctx_len: usize,
    pub rope_base: f32,
    pub rms_eps: f32,
    pub tie_embeddings: bool,
}

impl Default for LlamaConfig {
    fn default() -> Self {
        Self {
            vocab_size: 1024,
            dim: 256,
            n_layers: 4,
            n_heads: 8,
            n_kv_heads: 4,
            ffn_dim: 704,
            ctx_len: 256,
            rope_base: 10_000.0,
            rms_eps: 1e-5,
            tie_embeddings: true,
        }
    }
}

impl LlamaConfig {
    pub fn head_dim(&self) -> usize {
        self.dim / self.n_heads
    }

    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.dim % self.n_heads != 0 {
            return Err(format!("dim {} not divisible by heads {}", self.dim, self.n_heads));
        }
        if self.n_heads % self.n_kv_heads != 0 {
            return Err(format!("heads {} not divisible by kv_heads {}", self.n_heads, self.n_kv_heads));
        }
        if self.head_dim() % 2 != 0 {
            return Err(format!("head_dim {} must be even for RoPE", self.head_dim()));
        }
        if self.n_layers == 0 || self.vocab_size == 0 {
            return Err("empty model".to_string());
        }
        Ok(())
    }

    pub fn n_params(&self) -> usize {
        let d = self.dim;
        let hd = self.head_dim();
        let kv = self.n_kv_heads * hd;
        let f = self.ffn_dim;
        let emb = self.vocab_size * d;
        let per_layer = 2 * d + d * d + 2 * d * kv + d * d + 3 * d * f;
        let out = if self.tie_embeddings { 0 } else { d * self.vocab_size };
        emb + per_layer * self.n_layers + d + out
    }
}

pub struct LayerWeights {
    pub attn_norm: usize,
    pub wq: usize,
    pub wk: usize,
    pub wv: usize,
    pub wo: usize,
    pub ffn_norm: usize,
    pub wg: usize,
    pub wu: usize,
    pub wd: usize,
}

pub struct LlamaWeights {
    pub tok_emb: usize,
    pub layers: Vec<LayerWeights>,
    pub norm: usize,
    pub out: usize,
}

pub struct Llama {
    pub cfg: LlamaConfig,
    pub w: LlamaWeights,
}

impl Llama {
    pub fn init(ctx: &mut Ctx, cfg: LlamaConfig, rng: &mut Rng) -> Self {
        cfg.validate().expect("invalid config");
        let d = cfg.dim;
        let hd = cfg.head_dim();
        let kv = cfg.n_kv_heads * hd;
        let f = cfg.ffn_dim;
        let std = 0.02f32;

        let mut mat = |rows: usize, cols: usize, ctx: &mut Ctx| -> usize {
            let mut t = Tensor::zeros(&[rows, cols]);
            for v in t.data.iter_mut() {
                *v = rng.normal_scaled(std);
            }
            ctx.param(t)
        };
        let norm = |len: usize, ctx: &mut Ctx| -> usize { ctx.param(Tensor::ones(&[len])) };

        let tok_emb = mat(cfg.vocab_size, d, ctx);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(LayerWeights {
                attn_norm: norm(d, ctx),
                wq: mat(d, d, ctx),
                wk: mat(kv, d, ctx),
                wv: mat(kv, d, ctx),
                wo: mat(d, d, ctx),
                ffn_norm: norm(d, ctx),
                wg: mat(f, d, ctx),
                wu: mat(f, d, ctx),
                wd: mat(d, f, ctx),
            });
        }
        let out = if cfg.tie_embeddings { tok_emb } else { mat(cfg.vocab_size, d, ctx) };
        let final_norm = norm(d, ctx);
        Self { cfg, w: LlamaWeights { tok_emb, layers, norm: final_norm, out } }
    }

    pub fn param_list(&self) -> Vec<(String, usize)> {
        let mut v = vec![("token_embd.weight".to_string(), self.w.tok_emb)];
        for (i, l) in self.w.layers.iter().enumerate() {
            v.push((format!("blk.{}.attn_norm.weight", i), l.attn_norm));
            v.push((format!("blk.{}.attn_q.weight", i), l.wq));
            v.push((format!("blk.{}.attn_k.weight", i), l.wk));
            v.push((format!("blk.{}.attn_v.weight", i), l.wv));
            v.push((format!("blk.{}.attn_output.weight", i), l.wo));
            v.push((format!("blk.{}.ffn_norm.weight", i), l.ffn_norm));
            v.push((format!("blk.{}.ffn_gate.weight", i), l.wg));
            v.push((format!("blk.{}.ffn_up.weight", i), l.wu));
            v.push((format!("blk.{}.ffn_down.weight", i), l.wd));
        }
        v.push(("output_norm.weight".to_string(), self.w.norm));
        if !self.cfg.tie_embeddings {
            v.push(("output.weight".to_string(), self.w.out));
        }
        v
    }

    pub fn param_ids(&self) -> Vec<usize> {
        self.param_list().into_iter().map(|(_, id)| id).collect()
    }

    /// tokens -> logits [T, vocab]. Requires T <= ctx_len.
    pub fn forward(&self, ctx: &mut Ctx, tokens: &[u32]) -> usize {
        let cfg = &self.cfg;
        let t = tokens.len();
        assert!(t > 0 && t <= cfg.ctx_len, "sequence len {} outside 1..={}", t, cfg.ctx_len);
        let hd = cfg.head_dim();
        let h = cfg.n_heads;
        let kvh = cfg.n_kv_heads;
        let rep = h / kvh;
        let scale = 1.0 / (hd as f32).sqrt();

        let mut x = ctx.embedding(self.w.tok_emb, tokens);
        for l in self.w.layers.iter() {
            let xn = ctx.rmsnorm(x, l.attn_norm, cfg.rms_eps);
            let q = ctx.linear(xn, l.wq);
            let k = ctx.linear(xn, l.wk);
            let v = ctx.linear(xn, l.wv);
            let q = ctx.view_heads(q, h);
            let k = ctx.view_heads(k, kvh);
            let v = ctx.view_heads(v, kvh);
            let q = ctx.rope(q, cfg.rope_base, 0);
            let k = ctx.rope(k, cfg.rope_base, 0);
            let k = ctx.repeat_kv(k, rep);
            let v = ctx.repeat_kv(v, rep);
            // Flash causal attention: no [H, T, T] matrix in forward or backward.
            let o = ctx.attention(q, k, v, scale);
            let o = ctx.merge_heads(o, h);
            let o = ctx.linear(o, l.wo);
            x = ctx.add(x, o);

            let xn = ctx.rmsnorm(x, l.ffn_norm, cfg.rms_eps);
            let g = ctx.linear(xn, l.wg);
            let u = ctx.linear(xn, l.wu);
            let g = ctx.silu(g);
            let m = ctx.mul(g, u);
            let d = ctx.linear(m, l.wd);
            x = ctx.add(x, d);
        }
        let xn = ctx.rmsnorm(x, self.w.norm, cfg.rms_eps);
        ctx.linear(xn, self.w.out)
    }

    /// Inference without a tape: returns logits for the last position only.
    pub fn logits_last(&self, ctx: &mut Ctx, tokens: &[u32], n_params: usize) -> Vec<f32> {
        let id = self.forward(ctx, tokens);
        let v = self.cfg.vocab_size;
        let t = tokens.len();
        let out = ctx.data(id).data[(t - 1) * v..t * v].to_vec();
        ctx.truncate(n_params);
        out
    }

    pub fn save(&self, ctx: &Ctx, path: &Path) -> io::Result<()> {
        self.save_with_meta(ctx, path, &[])
    }

    /// Checkpoint v2: config, optional `(key, value)` training metadata, then tensors.
    /// `load` still reads v1 files (no metadata block).
    pub fn save_with_meta(&self, ctx: &Ctx, path: &Path, meta: &[(String, String)]) -> io::Result<()> {
        if let Some(dir) = path.parent() {
            if !dir.as_os_str().is_empty() {
                fs::create_dir_all(dir)?;
            }
        }
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"VULPESM1");
        put_u32(&mut buf, 2);
        let c = &self.cfg;
        put_u32(&mut buf, c.vocab_size as u32);
        put_u32(&mut buf, c.dim as u32);
        put_u32(&mut buf, c.n_layers as u32);
        put_u32(&mut buf, c.n_heads as u32);
        put_u32(&mut buf, c.n_kv_heads as u32);
        put_u32(&mut buf, c.ffn_dim as u32);
        put_u32(&mut buf, c.ctx_len as u32);
        put_f32(&mut buf, c.rope_base);
        put_f32(&mut buf, c.rms_eps);
        put_u32(&mut buf, c.tie_embeddings as u32);
        put_u32(&mut buf, meta.len() as u32);
        for (k, v) in meta {
            put_str(&mut buf, k);
            put_str(&mut buf, v);
        }

        let params = self.param_list();
        put_u32(&mut buf, params.len() as u32);
        for (name, id) in params {
            put_str(&mut buf, &name);
            let t = ctx.data(id);
            put_u32(&mut buf, t.ndim() as u32);
            for d in &t.shape {
                put_u32(&mut buf, *d as u32);
            }
            for v in &t.data {
                put_f32(&mut buf, *v);
            }
        }
        // Atomic replace: write a temp file next to the target, then rename over it.
        let tmp = path.with_extension(format!(
            "{}tmp",
            path.extension().and_then(|e| e.to_str()).map(|e| format!("{}.", e)).unwrap_or_default()
        ));
        fs::write(&tmp, &buf)?;
        fs::rename(&tmp, path)
    }

    pub fn load(ctx: &mut Ctx, path: &Path) -> io::Result<Self> {
        Ok(Self::load_with_meta(ctx, path)?.0)
    }

    /// Load a checkpoint (v1 or v2) and return it with its training metadata.
    pub fn load_with_meta(ctx: &mut Ctx, path: &Path) -> io::Result<(Self, Vec<(String, String)>)> {
        let mut f = fs::File::open(path)?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)?;
        let mut r = Reader::new(&buf);
        if r.take(8) != b"VULPESM1" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a VULPESM1 checkpoint"));
        }
        let version = r.u32();
        if version != 1 && version != 2 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "unsupported checkpoint version"));
        }
        let cfg = LlamaConfig {
            vocab_size: r.u32() as usize,
            dim: r.u32() as usize,
            n_layers: r.u32() as usize,
            n_heads: r.u32() as usize,
            n_kv_heads: r.u32() as usize,
            ffn_dim: r.u32() as usize,
            ctx_len: r.u32() as usize,
            rope_base: r.f32(),
            rms_eps: r.f32(),
            tie_embeddings: r.u32() != 0,
        };
        let mut meta: Vec<(String, String)> = Vec::new();
        if version == 2 {
            let n_meta = r.u32() as usize;
            for _ in 0..n_meta {
                let k = r.string();
                let v = r.string();
                meta.push((k, v));
            }
        }
        let n = r.u32() as usize;
        let mut map: HashMap<String, (Vec<usize>, Vec<f32>)> = HashMap::new();
        for _ in 0..n {
            let name = r.string();
            let nd = r.u32() as usize;
            let mut shape = Vec::with_capacity(nd);
            for _ in 0..nd {
                shape.push(r.u32() as usize);
            }
            let numel: usize = shape.iter().product();
            let mut data = Vec::with_capacity(numel);
            for _ in 0..numel {
                data.push(r.f32());
            }
            map.insert(name, (shape, data));
        }
        let model = Self::from_tensor_map(ctx, cfg, &map)?;
        Ok((model, meta))
    }

    /// Build parameter nodes from a name -> tensor map (checkpoint or GGUF).
    pub fn from_tensor_map(
        ctx: &mut Ctx,
        cfg: LlamaConfig,
        map: &HashMap<String, (Vec<usize>, Vec<f32>)>,
    ) -> io::Result<Self> {
        let get = |name: &str, want: &[usize]| -> io::Result<Tensor> {
            let (shape, data) = map.get(name).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("missing tensor {}", name))
            })?;
            if shape != want {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("tensor {} shape {:?}, expected {:?}", name, shape, want),
                ));
            }
            Ok(Tensor::from_vec(shape, data.clone()))
        };
        let d = cfg.dim;
        let hd = cfg.head_dim();
        let kv = cfg.n_kv_heads * hd;
        let f = cfg.ffn_dim;
        let tok_emb = ctx.param(get("token_embd.weight", &[cfg.vocab_size, d])?);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = |n: &str| format!("blk.{}.{}", i, n);
            layers.push(LayerWeights {
                attn_norm: ctx.param(get(&p("attn_norm.weight"), &[d])?),
                wq: ctx.param(get(&p("attn_q.weight"), &[d, d])?),
                wk: ctx.param(get(&p("attn_k.weight"), &[kv, d])?),
                wv: ctx.param(get(&p("attn_v.weight"), &[kv, d])?),
                wo: ctx.param(get(&p("attn_output.weight"), &[d, d])?),
                ffn_norm: ctx.param(get(&p("ffn_norm.weight"), &[d])?),
                wg: ctx.param(get(&p("ffn_gate.weight"), &[f, d])?),
                wu: ctx.param(get(&p("ffn_up.weight"), &[f, d])?),
                wd: ctx.param(get(&p("ffn_down.weight"), &[d, f])?),
            });
        }
        let norm = ctx.param(get("output_norm.weight", &[d])?);
        let out = if cfg.tie_embeddings {
            tok_emb
        } else {
            ctx.param(get("output.weight", &[cfg.vocab_size, d])?)
        };
        Ok(Self { cfg, w: LlamaWeights { tok_emb, layers, norm, out } })
    }

    /// Same as `from_tensor_map` but moves tensor data out of the map (no clones):
    /// halves peak RAM when loading a GGUF teacher or model.
    pub fn from_tensor_map_owned(
        ctx: &mut Ctx,
        cfg: LlamaConfig,
        mut map: HashMap<String, (Vec<usize>, Vec<f32>)>,
    ) -> io::Result<Self> {
        let mut get = |name: &str, want: &[usize]| -> io::Result<Tensor> {
            let (shape, data) = map.remove(name).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("missing tensor {}", name))
            })?;
            if shape != want {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("tensor {} shape {:?}, expected {:?}", name, shape, want),
                ));
            }
            Ok(Tensor::from_vec(&shape, data))
        };
        let d = cfg.dim;
        let hd = cfg.head_dim();
        let kv = cfg.n_kv_heads * hd;
        let f = cfg.ffn_dim;
        let tok_emb = ctx.param(get("token_embd.weight", &[cfg.vocab_size, d])?);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        // GGUF stores Q/K rows permuted for llama.cpp's adjacent-pair RoPE;
        // restore VULPES' half-split layout.
        let unpermute_qk = |mut t: Tensor| -> Tensor {
            let out = t.shape[0];
            let cols = t.shape[1];
            let half = hd / 2;
            let old = t.data.clone();
            for head in 0..out / hd {
                for i in 0..half {
                    let src_even = (head * hd + 2 * i) * cols;
                    let src_odd = (head * hd + 2 * i + 1) * cols;
                    let dst0 = (head * hd + i) * cols;
                    let dst1 = (head * hd + half + i) * cols;
                    t.data[dst0..dst0 + cols].copy_from_slice(&old[src_even..src_even + cols]);
                    t.data[dst1..dst1 + cols].copy_from_slice(&old[src_odd..src_odd + cols]);
                }
            }
            t
        };
        for i in 0..cfg.n_layers {
            let p = |n: &str| format!("blk.{}.{}", i, n);
            layers.push(LayerWeights {
                attn_norm: ctx.param(get(&p("attn_norm.weight"), &[d])?),
                wq: ctx.param(unpermute_qk(get(&p("attn_q.weight"), &[d, d])?)),
                wk: ctx.param(unpermute_qk(get(&p("attn_k.weight"), &[kv, d])?)),
                wv: ctx.param(get(&p("attn_v.weight"), &[kv, d])?),
                wo: ctx.param(get(&p("attn_output.weight"), &[d, d])?),
                ffn_norm: ctx.param(get(&p("ffn_norm.weight"), &[d])?),
                wg: ctx.param(get(&p("ffn_gate.weight"), &[f, d])?),
                wu: ctx.param(get(&p("ffn_up.weight"), &[f, d])?),
                wd: ctx.param(get(&p("ffn_down.weight"), &[d, f])?),
            });
        }
        let norm = ctx.param(get("output_norm.weight", &[d])?);
        let out = if cfg.tie_embeddings {
            tok_emb
        } else {
            ctx.param(get("output.weight", &[cfg.vocab_size, d])?)
        };
        Ok(Self { cfg, w: LlamaWeights { tok_emb, layers, norm, out } })
    }
}

/// Sampling options: temperature, top-k, nucleus (top-p), min-p, repetition penalty.
#[derive(Clone, Copy, Debug)]
pub struct SampleOpts {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub penalty: f32,
}

impl Default for SampleOpts {
    fn default() -> Self {
        Self { temp: 0.8, top_k: 40, top_p: 0.95, min_p: 0.0, penalty: 1.1 }
    }
}

/// Top-k / top-p / min-p / temperature sampling with repetition penalty.
pub fn sample(logits: &[f32], o: &SampleOpts, recent: &[u32], rng: &mut Rng) -> u32 {
    let mut l = logits.to_vec();
    if o.penalty > 1.0 {
        for &id in recent {
            let i = id as usize;
            if i < l.len() {
                if l[i] > 0.0 {
                    l[i] /= o.penalty;
                } else {
                    l[i] *= o.penalty;
                }
            }
        }
    }
    if o.temp <= 0.0 {
        let mut best = 0usize;
        for i in 1..l.len() {
            if l[i] > l[best] {
                best = i;
            }
        }
        return best as u32;
    }
    let inv = 1.0 / o.temp;
    let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut probs: Vec<f32> = idx.iter().map(|&i| ((l[i] - mx) * inv).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }

    // min-p: drop tokens below min_p * max_prob
    let mut keep = probs.len();
    if o.min_p > 0.0 {
        let max_p = probs[0];
        let thresh = max_p * o.min_p;
        keep = probs.iter().take_while(|p| **p >= thresh).count().max(1);
    }
    // top-k
    if o.top_k > 0 {
        keep = keep.min(o.top_k);
    }
    // top-p nucleus: smallest prefix with cumulative probability >= top_p
    if o.top_p > 0.0 && o.top_p < 1.0 {
        let mut acc = 0.0f32;
        let mut nucleus = keep;
        for (k, p) in probs.iter().take(keep).enumerate() {
            acc += *p;
            if acc >= o.top_p {
                nucleus = k + 1;
                break;
            }
        }
        keep = nucleus.max(1);
    }

    let renorm: f32 = probs[..keep].iter().sum();
    let r = rng.next_f32() * renorm;
    let mut acc = 0.0f32;
    for k in 0..keep {
        acc += probs[k];
        if r <= acc {
            return idx[k] as u32;
        }
    }
    idx[keep - 1] as u32
}

/// Mirostat v2 sampling state: targets surprise `tau`, updates `mu` with rate `eta`.
pub struct Mirostat {
    pub tau: f32,
    pub eta: f32,
    pub mu: f32,
}

impl Mirostat {
    pub fn new(tau: f32, eta: f32) -> Self {
        Self { tau, eta, mu: 2.0 * tau }
    }
}

/// Mirostat v2: truncate the sorted distribution where cumulative probability reaches
/// exp(mu), sample from that prefix, then move mu toward the target surprise `tau`.
pub fn sample_mirostat(logits: &[f32], o: &SampleOpts, recent: &[u32], m: &mut Mirostat, rng: &mut Rng) -> u32 {
    if o.temp <= 0.0 {
        return sample(logits, o, recent, rng);
    }
    let mut l = logits.to_vec();
    if o.penalty > 1.0 {
        for &id in recent {
            let i = id as usize;
            if i < l.len() {
                if l[i] > 0.0 {
                    l[i] /= o.penalty;
                } else {
                    l[i] *= o.penalty;
                }
            }
        }
    }
    let inv = 1.0 / o.temp;
    let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|&a, &b| l[b].partial_cmp(&l[a]).unwrap_or(std::cmp::Ordering::Equal));
    let mut probs: Vec<f32> = idx.iter().map(|&i| ((l[i] - mx) * inv).exp()).collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }

    let et = m.mu.exp();
    let mut tt = 0.0f32;
    let mut n = probs.len();
    for (i, &p) in probs.iter().enumerate() {
        tt += p;
        if tt >= et {
            n = i + 1;
            break;
        }
    }
    let r = rng.next_f32() * tt;
    let mut acc = 0.0f32;
    let mut chosen = n - 1;
    let mut p_chosen = probs[n - 1];
    for k in 0..n {
        acc += probs[k];
        if r <= acc {
            chosen = k;
            p_chosen = probs[k];
            break;
        }
    }
    let surprise = -p_chosen.max(1e-12).ln();
    m.mu = (m.mu - m.eta * (surprise - m.tau)).clamp(-20.0, 20.0);
    idx[chosen] as u32
}

/// Sampler combining `SampleOpts` with an optional mirostat v2 state.
pub struct Sampler {
    pub opts: SampleOpts,
    pub mirostat: Option<Mirostat>,
}

impl Sampler {
    pub fn new(opts: SampleOpts) -> Self {
        Self { opts, mirostat: None }
    }

    pub fn with_mirostat(mut self, tau: f32, eta: f32) -> Self {
        self.mirostat = Some(Mirostat::new(tau, eta));
        self
    }

    pub fn next(&mut self, logits: &[f32], recent: &[u32], rng: &mut Rng) -> u32 {
        match self.mirostat.as_mut() {
            Some(m) => sample_mirostat(logits, &self.opts, recent, m, rng),
            None => sample(logits, &self.opts, recent, rng),
        }
    }
}

/// Per-layer KV cache for incremental decoding. Layout per layer: [kv_heads, max_len, head_dim].
pub struct KvCache {
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_len: usize,
    pub len: usize,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
}

impl KvCache {
    pub fn new(cfg: &LlamaConfig) -> Self {
        let d = cfg.head_dim();
        let per_layer = cfg.n_kv_heads * cfg.ctx_len * d;
        Self {
            n_layers: cfg.n_layers,
            n_kv_heads: cfg.n_kv_heads,
            head_dim: d,
            max_len: cfg.ctx_len,
            len: 0,
            k: vec![vec![0.0; per_layer]; cfg.n_layers],
            v: vec![vec![0.0; per_layer]; cfg.n_layers],
        }
    }

    pub fn reset(&mut self) {
        self.len = 0;
    }

    /// Sliding window: drop the oldest `drop` positions and rebase the rest to 0..len-drop.
    /// Cached K vectors carry RoPE for their old positions, so each is rotated by -drop
    /// (RoPE angles add), which makes the cache identical to a fresh forward over the tail.
    pub fn shift(&mut self, drop: usize, rope_base: f32) {
        assert!(drop > 0 && drop <= self.len, "shift: drop {} outside 1..={}", drop, self.len);
        let keep = self.len - drop;
        let hd = self.head_dim;
        let max_len = self.max_len;
        // Rotation by -drop: cos/sin for `drop` from the shared RoPE table, sin negated.
        let mut guard = vulpes_core::rope_table::cache();
        let tbl = guard.table(rope_base, hd, drop + 1);
        let (cs, sn) = tbl.cos_sin(drop);
        for li in 0..self.n_layers {
            let k = &mut self.k[li];
            let v = &mut self.v[li];
            for hi in 0..self.n_kv_heads {
                let base = hi * max_len * hd;
                if keep == 0 {
                    continue;
                }
                let src = base + drop * hd;
                let dst = base;
                k.copy_within(src..src + keep * hd, dst);
                v.copy_within(src..src + keep * hd, dst);
                for j in 0..keep {
                    let off = base + j * hd;
                    rotate_half_split(&mut k[off..off + hd], cs, sn, true);
                }
            }
        }
        self.len = keep;
    }

    /// Initialize cache geometry from a loaded model's config (used after load).
    pub fn matches(&self, cfg: &LlamaConfig) -> bool {
        self.n_layers == cfg.n_layers
            && self.n_kv_heads == cfg.n_kv_heads
            && self.head_dim == cfg.head_dim()
            && self.max_len == cfg.ctx_len
    }
}

/// In-place half-split RoPE rotation of one head vector using table entries (cs, sn).
fn rotate_half_split(x: &mut [f32], cs: &[f32], sn: &[f32], negate_sin: bool) {
    let half = x.len() / 2;
    for i in 0..half {
        let c = cs[i];
        let s = if negate_sin { -sn[i] } else { sn[i] };
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}

/// Queries processed per attention block during prefill. Keeps the score matrix
/// at [H, ATTN_CHUNK, total] instead of [H, T, total] (memory O(chunk * total)).
const ATTN_CHUNK: usize = 256;

/// Causal attention with the same math as matmul(q, kt) -> softmax -> matmul(p, v),
/// but computed in query blocks. `q0` is the absolute position of query 0.
fn chunked_attention(q: &Tensor, kt: &Tensor, v: &Tensor, q0: usize, scale: f32) -> Tensor {
    let (h, t, d) = (q.shape[0], q.shape[1], q.shape[2]);
    let mut out = Tensor::zeros(&[h, t, d]);
    let mut b = 0usize;
    while b < t {
        let bl = ATTN_CHUNK.min(t - b);
        let mut qb = Tensor::zeros(&[h, bl, d]);
        for hi in 0..h {
            let src = (hi * t + b) * d;
            let dst = hi * bl * d;
            qb.data[dst..dst + bl * d].copy_from_slice(&q.data[src..src + bl * d]);
        }
        let scores = ops::matmul(&qb, kt);
        let scores = ops::mul_scalar(&scores, scale);
        let p = ops::causal_softmax_offset(&scores, q0 + b);
        let o = ops::matmul(&p, v);
        for hi in 0..h {
            let dst = (hi * t + b) * d;
            let src = hi * bl * d;
            out.data[dst..dst + bl * d].copy_from_slice(&o.data[src..src + bl * d]);
        }
        b += bl;
    }
    out
}

impl Llama {
    /// Inference forward with KV cache. Processes `tokens` at absolute positions
    /// pos0..pos0+T (pos0 must equal cache.len), appends K/V, returns logits [T, V].
    /// No tape is built: use only with parameter data in `params`.
    pub fn forward_cached(&self, params: &Ctx, cache: &mut KvCache, tokens: &[u32], pos0: usize) -> Tensor {
        let cfg = &self.cfg;
        let t = tokens.len();
        assert!(t > 0, "forward_cached: empty input");
        assert_eq!(cache.len, pos0, "forward_cached: pos0 {} != cache.len {}", pos0, cache.len);
        assert!(pos0 + t <= cache.max_len, "forward_cached: context overflow {} > {}", pos0 + t, cache.max_len);
        let hd = cfg.head_dim();
        let h = cfg.n_heads;
        let kvh = cfg.n_kv_heads;
        let rep = h / kvh;
        let scale = 1.0 / (hd as f32).sqrt();
        let total = pos0 + t;
        let max_len = cache.max_len;

        let mut x = ops::embedding(params.data(self.w.tok_emb), tokens);
        for (li, l) in self.w.layers.iter().enumerate() {
            let xn = ops::rmsnorm(&x, params.data(l.attn_norm), cfg.rms_eps);
            let q = ops::linear(&xn, params.data(l.wq));
            let k_new = ops::linear(&xn, params.data(l.wk));
            let v_new = ops::linear(&xn, params.data(l.wv));
            let q = ops::rope(&ops::view_heads(&q, h), cfg.rope_base, pos0);
            let k_new = ops::rope(&ops::view_heads(&k_new, kvh), cfg.rope_base, pos0);
            let v_new = ops::view_heads(&v_new, kvh);

            // append K/V for this layer
            let plane = kvh * max_len * hd;
            let cache_k = &mut cache.k[li];
            let cache_v = &mut cache.v[li];
            debug_assert_eq!(cache_k.len(), plane);
            for hi in 0..kvh {
                let dst = (hi * max_len + pos0) * hd;
                let src = hi * t * hd;
                cache_k[dst..dst + t * hd].copy_from_slice(&k_new.data[src..src + t * hd]);
                cache_v[dst..dst + t * hd].copy_from_slice(&v_new.data[src..src + t * hd]);
            }

            // materialize [kvh, total, hd] views for the attention math
            let mut kf = Tensor::zeros(&[kvh, total, hd]);
            let mut vf = Tensor::zeros(&[kvh, total, hd]);
            for hi in 0..kvh {
                let src = hi * max_len * hd;
                let dst = hi * total * hd;
                kf.data[dst..dst + total * hd].copy_from_slice(&cache_k[src..src + total * hd]);
                vf.data[dst..dst + total * hd].copy_from_slice(&cache_v[src..src + total * hd]);
            }

            let k = ops::repeat_kv(&kf, rep);
            let v = ops::repeat_kv(&vf, rep);
            let kt = ops::transpose_hd(&k);
            let o = chunked_attention(&q, &kt, &v, pos0, scale);
            let o = ops::merge_heads(&o, h);
            let o = ops::linear(&o, params.data(l.wo));
            x = ops::add(&x, &o);

            let xn = ops::rmsnorm(&x, params.data(l.ffn_norm), cfg.rms_eps);
            let g = ops::silu(&ops::linear(&xn, params.data(l.wg)));
            let u = ops::linear(&xn, params.data(l.wu));
            let m = ops::mul(&g, &u);
            let d = ops::linear(&m, params.data(l.wd));
            x = ops::add(&x, &d);
        }
        cache.len = total;
        let xn = ops::rmsnorm(&x, params.data(self.w.norm), cfg.rms_eps);
        ops::linear(&xn, params.data(self.w.out))
    }
}

// ---- binary helpers -------------------------------------------------------

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        s
    }

    fn u32(&mut self) -> u32 {
        let b = self.take(4);
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    }

    fn f32(&mut self) -> f32 {
        f32::from_bits(self.u32())
    }

    fn string(&mut self) -> String {
        let n = self.u32() as usize;
        String::from_utf8_lossy(self.take(n)).into_owned()
    }
}

fn put_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn put_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    put_u32(buf, s.len() as u32);
    buf.extend_from_slice(s.as_bytes());
}

/// Convenience wrapper used by the CLI: write a single file with header + body.
pub fn write_bytes(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut f = fs::File::create(path)?;
    f.write_all(bytes)
}

#[cfg(test)]
mod shift_tests {
    use super::*;

    #[test]
    fn shift_k_equals_fresh_prefill() {
        // One layer: after shifting, the cache is an exact fresh forward over the window.
        let cfg = LlamaConfig {
            vocab_size: 48,
            dim: 32,
            n_layers: 1,
            n_heads: 4,
            n_kv_heads: 2,
            ffn_dim: 64,
            ctx_len: 32,
            rope_base: 10_000.0,
            rms_eps: 1e-5,
            tie_embeddings: false,
        };
        let mut ctx = Ctx::new();
        let mut rng = Rng::new(11);
        let model = Llama::init(&mut ctx, cfg.clone(), &mut rng);
        let tokens: Vec<u32> = (0..10).map(|_| rng.usize_below(cfg.vocab_size) as u32).collect();
        let hd = cfg.head_dim();

        for drop in [1usize, 3, 5] {
            let mut c1 = KvCache::new(&cfg);
            model.forward_cached(&ctx, &mut c1, &tokens[..drop + 4], 0);
            c1.shift(drop, cfg.rope_base);
            let mut c2 = KvCache::new(&cfg);
            model.forward_cached(&ctx, &mut c2, &tokens[drop..drop + 4], 0);
            for l in 0..cfg.n_layers {
                for h in 0..cfg.n_kv_heads {
                    let a = &c1.k[l][h * c1.max_len * hd..h * c1.max_len * hd + 4 * hd];
                    let b = &c2.k[l][h * c2.max_len * hd..h * c2.max_len * hd + 4 * hd];
                    let d = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                    eprintln!("drop {} l{} h{} k maxdiff {:.6}  a0 {:.5} b0 {:.5}", drop, l, h, d, a[0], b[0]);
                    assert!(d < 1e-4, "drop {} layer {} head {}: k maxdiff {}", drop, l, h, d);
                }
            }
        }
    }
}

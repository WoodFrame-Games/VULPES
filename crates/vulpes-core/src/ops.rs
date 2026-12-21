//! Forward math. Every function is pure: shapes in, fresh tensor out.

use crate::simd;
use crate::tensor::Tensor;

/// a [m, k] @ b [k, n] -> [m, n]
pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
    match a.ndim() {
        2 => {
            assert_eq!(b.ndim(), 2, "matmul: rhs must be 2d");
            let (m, k) = (a.shape[0], a.shape[1]);
            assert_eq!(k, b.shape[0], "matmul: inner dim mismatch {:?} x {:?}", a.shape, b.shape);
            let n = b.shape[1];
            let mut c = Tensor::zeros(&[m, n]);
            simd::gemm_nn(m, n, k, &a.data, &b.data, &mut c.data);
            c
        }
        3 => {
            assert_eq!(b.ndim(), 3, "matmul: batched rhs must be 3d");
            let (bs, m, k) = (a.shape[0], a.shape[1], a.shape[2]);
            assert_eq!(b.shape[0], bs);
            assert_eq!(b.shape[1], k, "matmul: inner dim mismatch {:?} x {:?}", a.shape, b.shape);
            let n = b.shape[2];
            let mut c = Tensor::zeros(&[bs, m, n]);
            for bi in 0..bs {
                let ao = bi * m * k;
                let bo = bi * k * n;
                let co = bi * m * n;
                simd::gemm_nn(m, n, k, &a.data[ao..ao + m * k], &b.data[bo..bo + k * n], &mut c.data[co..co + m * n]);
            }
            c
        }
        _ => panic!("matmul: unsupported rank {}", a.ndim()),
    }
}

/// Linear layer: x [m, k] @ w [n, k]^T -> [m, n]. Weights are stored [out, in].
pub fn linear(x: &Tensor, w: &Tensor) -> Tensor {
    match x.ndim() {
        2 => {
            assert_eq!(w.ndim(), 2, "linear: weight must be 2d");
            let (m, k) = (x.shape[0], x.shape[1]);
            assert_eq!(k, w.shape[1], "linear: in dim mismatch {:?} x {:?}", x.shape, w.shape);
            let n = w.shape[0];
            let mut c = Tensor::zeros(&[m, n]);
            simd::gemm_nt(m, n, k, &x.data, &w.data, &mut c.data);
            c
        }
        3 => {
            assert_eq!(w.ndim(), 3, "linear: batched weight must be 3d");
            let (bs, m, k) = (x.shape[0], x.shape[1], x.shape[2]);
            assert_eq!(w.shape[0], bs);
            assert_eq!(w.shape[2], k, "linear: in dim mismatch {:?} x {:?}", x.shape, w.shape);
            let n = w.shape[1];
            let mut c = Tensor::zeros(&[bs, m, n]);
            for bi in 0..bs {
                let ao = bi * m * k;
                let wo = bi * n * k;
                let co = bi * m * n;
                simd::gemm_nt(m, n, k, &x.data[ao..ao + m * k], &w.data[wo..wo + n * k], &mut c.data[co..co + m * n]);
            }
            c
        }
        _ => panic!("linear: unsupported rank {}", x.ndim()),
    }
}

pub fn add(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.shape, b.shape, "add: shape mismatch {:?} vs {:?}", a.shape, b.shape);
    let mut out = a.clone();
    out.add_inplace(b);
    out
}

/// a [rows, cols] + b [cols] broadcast over rows.
pub fn add_bcast(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.ndim(), 2);
    let cols = a.shape[1];
    assert_eq!(b.numel(), cols, "add_bcast: bias len {} != cols {}", b.numel(), cols);
    let mut out = a.clone();
    for r in 0..a.shape[0] {
        for c in 0..cols {
            out.data[r * cols + c] += b.data[c];
        }
    }
    out
}

pub fn mul(a: &Tensor, b: &Tensor) -> Tensor {
    assert_eq!(a.shape, b.shape, "mul: shape mismatch {:?} vs {:?}", a.shape, b.shape);
    let mut out = a.clone();
    for (o, v) in out.data.iter_mut().zip(b.data.iter()) {
        *o *= *v;
    }
    out
}

pub fn mul_scalar(a: &Tensor, s: f32) -> Tensor {
    let mut out = a.clone();
    out.scale_inplace(s);
    out
}

pub fn rmsnorm(x: &Tensor, w: &Tensor, eps: f32) -> Tensor {
    assert_eq!(x.ndim(), 2);
    let (t, d) = (x.shape[0], x.shape[1]);
    assert_eq!(w.numel(), d);
    let mut y = Tensor::zeros(&[t, d]);
    for i in 0..t {
        let row = &x.data[i * d..(i + 1) * d];
        let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let r = 1.0 / (ms + eps).sqrt();
        for j in 0..d {
            y.data[i * d + j] = row[j] * r * w.data[j];
        }
    }
    y
}

pub fn silu(x: &Tensor) -> Tensor {
    let mut y = x.clone();
    for v in y.data.iter_mut() {
        *v = *v / (1.0 + (-*v).exp());
    }
    y
}

/// Row-wise softmax over the last dimension.
pub fn softmax(x: &Tensor) -> Tensor {
    let n = *x.shape.last().unwrap();
    let rows = x.numel() / n;
    let mut y = Tensor::zeros(&x.shape);
    for r in 0..rows {
        let row = &x.data[r * n..(r + 1) * n];
        let mx = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for j in 0..n {
            let e = (row[j] - mx).exp();
            y.data[r * n + j] = e;
            sum += e;
        }
        let inv = 1.0 / sum;
        for j in 0..n {
            y.data[r * n + j] *= inv;
        }
    }
    y
}

/// Softmax over last dim with a causal mask: scores [H, Tq, Tk], query i sees keys j <= i + offset.
/// offset = Tk - Tq during prefill with a KV cache.
pub fn causal_softmax_offset(x: &Tensor, offset: usize) -> Tensor {
    assert_eq!(x.ndim(), 3);
    let (h, tq, tk) = (x.shape[0], x.shape[1], x.shape[2]);
    let mut y = Tensor::zeros(&x.shape);
    for hi in 0..h {
        for i in 0..tq {
            let base = (hi * tq + i) * tk;
            let last = (i + offset).min(tk - 1);
            let row = &x.data[base..base + tk];
            let mx = row[..=last].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for j in 0..=last {
                let e = (row[j] - mx).exp();
                y.data[base + j] = e;
                sum += e;
            }
            let inv = 1.0 / sum;
            for j in 0..=last {
                y.data[base + j] *= inv;
            }
        }
    }
    y
}

/// Softmax over last dim with a causal mask: scores [H, T, T], position i sees j <= i.
pub fn causal_softmax(x: &Tensor) -> Tensor {
    causal_softmax_offset(x, 0)
}

/// w [V, D] gather rows by ids -> [T, D].
pub fn embedding(w: &Tensor, ids: &[u32]) -> Tensor {
    assert_eq!(w.ndim(), 2);
    let (v, d) = (w.shape[0], w.shape[1]);
    let mut out = Tensor::zeros(&[ids.len(), d]);
    for (t, &id) in ids.iter().enumerate() {
        let id = id as usize;
        assert!(id < v, "embedding: id {} out of range {}", id, v);
        out.data[t * d..(t + 1) * d].copy_from_slice(&w.data[id * d..(id + 1) * d]);
    }
    out
}

/// RoPE over x [H, T, D] with positions pos0..pos0+T. Half-split rotation (llama layout).
pub fn rope(x: &Tensor, base: f32, pos0: usize) -> Tensor {
    assert_eq!(x.ndim(), 3);
    let (h, t, d) = (x.shape[0], x.shape[1], x.shape[2]);
    assert!(d % 2 == 0, "rope: head dim must be even");
    let half = d / 2;
    let mut y = x.clone();
    for hi in 0..h {
        for ti in 0..t {
            let base_off = (hi * t + ti) * d;
            let pos = (pos0 + ti) as f32;
            for i in 0..half {
                let theta = base.powf(-2.0 * i as f32 / d as f32) * pos;
                let (s, c) = theta.sin_cos();
                let x0 = x.data[base_off + i];
                let x1 = x.data[base_off + i + half];
                y.data[base_off + i] = x0 * c - x1 * s;
                y.data[base_off + i + half] = x1 * c + x0 * s;
            }
        }
    }
    y
}

/// [T, H*D] -> [H, T, D]
pub fn view_heads(x: &Tensor, h: usize) -> Tensor {
    assert_eq!(x.ndim(), 2);
    let (t, hd) = (x.shape[0], x.shape[1]);
    assert_eq!(hd % h, 0);
    let d = hd / h;
    let mut y = Tensor::zeros(&[h, t, d]);
    for ti in 0..t {
        for hi in 0..h {
            for di in 0..d {
                y.data[(hi * t + ti) * d + di] = x.data[ti * hd + hi * d + di];
            }
        }
    }
    y
}

/// [H, T, D] -> [T, H*D]
pub fn merge_heads(x: &Tensor, h: usize) -> Tensor {
    assert_eq!(x.ndim(), 3);
    let (hh, t, d) = (x.shape[0], x.shape[1], x.shape[2]);
    assert_eq!(hh, h);
    let mut y = Tensor::zeros(&[t, h * d]);
    for ti in 0..t {
        for hi in 0..h {
            for di in 0..d {
                y.data[ti * h * d + hi * d + di] = x.data[(hi * t + ti) * d + di];
            }
        }
    }
    y
}

/// [KV, T, D] -> [KV*rep, T, D], each kv head repeated `rep` times.
pub fn repeat_kv(x: &Tensor, rep: usize) -> Tensor {
    if rep == 1 {
        return x.clone();
    }
    assert_eq!(x.ndim(), 3);
    let (kv, t, d) = (x.shape[0], x.shape[1], x.shape[2]);
    let mut y = Tensor::zeros(&[kv * rep, t, d]);
    for hi in 0..kv * rep {
        let src = hi / rep;
        y.data[hi * t * d..(hi + 1) * t * d]
            .copy_from_slice(&x.data[src * t * d..(src + 1) * t * d]);
    }
    y
}

/// [H, T, D] -> [H, D, T]
pub fn transpose_hd(x: &Tensor) -> Tensor {
    assert_eq!(x.ndim(), 3);
    let (h, t, d) = (x.shape[0], x.shape[1], x.shape[2]);
    let mut y = Tensor::zeros(&[h, d, t]);
    for hi in 0..h {
        for ti in 0..t {
            for di in 0..d {
                y.data[(hi * d + di) * t + ti] = x.data[(hi * t + ti) * d + di];
            }
        }
    }
    y
}

/// Mean cross-entropy. Returns (loss [1], softmax probs [T, V]).
pub fn cross_entropy(logits: &Tensor, targets: &[u32]) -> (Tensor, Tensor) {
    assert_eq!(logits.ndim(), 2);
    let (t, v) = (logits.shape[0], logits.shape[1]);
    assert_eq!(targets.len(), t);
    let probs = softmax(logits);
    let mut loss = 0.0f32;
    for i in 0..t {
        let p = probs.data[i * v + targets[i] as usize].max(1e-12);
        loss -= p.ln();
    }
    (Tensor::scalar(loss / t as f32), probs)
}

/// Masked mean cross-entropy: positions with mask[i] == 0 contribute nothing.
/// Returns (loss [1], softmax probs [T, V]).
pub fn cross_entropy_masked(logits: &Tensor, targets: &[u32], mask: &[u8]) -> (Tensor, Tensor) {
    assert_eq!(logits.ndim(), 2);
    let (t, v) = (logits.shape[0], logits.shape[1]);
    assert_eq!(targets.len(), t);
    assert_eq!(mask.len(), t);
    let probs = softmax(logits);
    let mut loss = 0.0f32;
    let mut count = 0.0f32;
    for i in 0..t {
        if mask[i] != 0 {
            loss -= probs.data[i * v + targets[i] as usize].max(1e-12).ln();
            count += 1.0;
        }
    }
    (Tensor::scalar(loss / count.max(1.0)), probs)
}

/// Temperature-scaled KL(teacher || student), mean over tokens, multiplied by T^2.
pub fn kl_div(student: &Tensor, teacher: &Tensor, temp: f32) -> Tensor {
    assert_eq!(student.shape, teacher.shape);
    assert_eq!(student.ndim(), 2);
    let (t, v) = (student.shape[0], student.shape[1]);
    let mut loss = 0.0f32;
    for i in 0..t {
        let srow = &student.data[i * v..(i + 1) * v];
        let trow = &teacher.data[i * v..(i + 1) * v];
        let smax = srow.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let tmax = trow.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut ssum = 0.0f32;
        let mut tsum = 0.0f32;
        let mut se = vec![0.0f32; v];
        let mut te = vec![0.0f32; v];
        for j in 0..v {
            se[j] = ((srow[j] - smax) / temp).exp();
            te[j] = ((trow[j] - tmax) / temp).exp();
            ssum += se[j];
            tsum += te[j];
        }
        let mut kl = 0.0f32;
        for j in 0..v {
            let p = te[j] / tsum;
            let q = (se[j] / ssum).max(1e-12);
            kl += p * (p.max(1e-12).ln() - q.ln());
        }
        loss += kl;
    }
    Tensor::scalar(loss / t as f32 * temp * temp)
}

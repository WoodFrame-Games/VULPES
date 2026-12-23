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
        *v = *v / (1.0 + crate::fastmath::fast_exp(-*v));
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
            let e = crate::fastmath::fast_exp(row[j] - mx);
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
                let e = crate::fastmath::fast_exp(row[j] - mx);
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
/// cos/sin come from the cached table (`rope_table`), no sin_cos/powf per element.
pub fn rope(x: &Tensor, base: f32, pos0: usize) -> Tensor {
    assert_eq!(x.ndim(), 3);
    let (h, t, d) = (x.shape[0], x.shape[1], x.shape[2]);
    assert!(d % 2 == 0, "rope: head dim must be even");
    let half = d / 2;
    let mut y = x.clone();
    let mut guard = crate::rope_table::cache();
    let tbl = guard.table(base, d, pos0 + t);
    for hi in 0..h {
        for ti in 0..t {
            let base_off = (hi * t + ti) * d;
            let (cs, sn) = tbl.cos_sin(pos0 + ti);
            for i in 0..half {
                let c = cs[i];
                let s = sn[i];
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

/// Queries per block in flash attention (training forward and backward).
pub const FLASH_CHUNK: usize = 64;

/// Flash-style causal attention forward: o [H,T,D] and log-sum-exp [H,T].
/// Never materializes [H,T,T]: scores/p live in a [chunk, T] buffer per head.
/// k/v have the same head count as q (apply repeat_kv first for GQA).
pub fn flash_attention_forward(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32, chunk: usize) -> (Tensor, Tensor) {
    assert_eq!(q.ndim(), 3);
    assert_eq!(k.shape, v.shape, "flash: k/v shape mismatch");
    let (h, t, d) = (q.shape[0], q.shape[1], q.shape[2]);
    let tk = k.shape[1];
    assert_eq!(k.shape[0], h);
    assert_eq!(k.shape[2], d);
    assert!(tk >= t, "flash: keys ({}) shorter than queries ({})", tk, t);
    let mut o = Tensor::zeros(&[h, t, d]);
    let mut lse = Tensor::zeros(&[h, t]);
    let mut buf = vec![0.0f32; chunk * tk];
    for hi in 0..h {
        let qbase = hi * t * d;
        let kbase = hi * tk * d;
        let vbase = kbase;
        let obase = qbase;
        let mut b0 = 0usize;
        while b0 < t {
            let bq = chunk.min(t - b0);
            let kend = b0 + bq;
            let n = bq * kend;
            simd::gemm_nt(
                bq,
                kend,
                d,
                &q.data[qbase + b0 * d..],
                &k.data[kbase..kbase + kend * d],
                &mut buf[..n],
            );
            for i in 0..bq {
                let row = &mut buf[i * kend..(i + 1) * kend];
                let last = b0 + i;
                let mut mx = f32::NEG_INFINITY;
                for j in 0..=last {
                    let sv = row[j] * scale;
                    row[j] = sv;
                    if sv > mx {
                        mx = sv;
                    }
                }
                let mut sum = 0.0f32;
                for j in 0..=last {
                    let e = crate::fastmath::fast_exp(row[j] - mx);
                    row[j] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for j in 0..=last {
                    row[j] *= inv;
                }
                for j in (last + 1)..kend {
                    row[j] = 0.0;
                }
                lse.data[hi * t + b0 + i] = mx + sum.ln();
            }
            simd::gemm_nn(
                bq,
                d,
                kend,
                &buf[..n],
                &v.data[vbase..vbase + kend * d],
                &mut o.data[obase + b0 * d..obase + (b0 + bq) * d],
            );
            b0 += bq;
        }
    }
    (o, lse)
}

/// Flash-style causal attention backward. Recomputes probabilities block by block
/// from q, k, v, o and lse; returns (dq, dk, dv).
pub fn flash_attention_backward(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    o: &Tensor,
    lse: &Tensor,
    dout: &Tensor,
    scale: f32,
    chunk: usize,
) -> (Tensor, Tensor, Tensor) {
    let (h, t, d) = (q.shape[0], q.shape[1], q.shape[2]);
    let tk = k.shape[1];
    let mut dq = Tensor::zeros(&[h, t, d]);
    let mut dk = Tensor::zeros(&[h, tk, d]);
    let mut dv = Tensor::zeros(&[h, tk, d]);

    // delta[h,i] = sum_d dO[h,i,d] * o[h,i,d]
    let mut delta = vec![0.0f32; h * t];
    for hi in 0..h {
        for i in 0..t {
            let off = (hi * t + i) * d;
            let mut s = 0.0f32;
            for j in 0..d {
                s += dout.data[off + j] * o.data[off + j];
            }
            delta[hi * t + i] = s;
        }
    }

    let mut p = vec![0.0f32; chunk * tk];
    let mut dp = vec![0.0f32; chunk * tk];
    let mut ds = vec![0.0f32; chunk * tk];
    let mut tmp = vec![0.0f32; tk * d];

    for hi in 0..h {
        let qbase = hi * t * d;
        let kbase = hi * tk * d;
        let vbase = kbase;
        let mut b0 = 0usize;
        while b0 < t {
            let bq = chunk.min(t - b0);
            let kend = b0 + bq;
            let n = bq * kend;
            // scores = Q_blk @ K^T
            simd::gemm_nt(
                bq,
                kend,
                d,
                &q.data[qbase + b0 * d..],
                &k.data[kbase..kbase + kend * d],
                &mut p[..n],
            );
            // p = exp(scores * scale - lse), causal mask
            for i in 0..bq {
                let row = &mut p[i * kend..(i + 1) * kend];
                let l = lse.data[hi * t + b0 + i];
                let last = b0 + i;
                for j in 0..=last {
                    row[j] = crate::fastmath::fast_exp(row[j] * scale - l);
                }
                for j in (last + 1)..kend {
                    row[j] = 0.0;
                }
            }
            // dP = dO_blk @ V^T
            simd::gemm_nt(
                bq,
                kend,
                d,
                &dout.data[qbase + b0 * d..],
                &v.data[vbase..vbase + kend * d],
                &mut dp[..n],
            );
            // dS = p * (dP - delta) * scale
            for i in 0..bq {
                let dl = delta[hi * t + b0 + i];
                for j in 0..kend {
                    let idx = i * kend + j;
                    ds[idx] = p[idx] * (dp[idx] - dl) * scale;
                }
            }
            // dV[..kend] += P^T @ dO_blk
            simd::gemm_tn(kend, d, bq, &p[..n], &dout.data[qbase + b0 * d..], &mut tmp[..kend * d]);
            for x in 0..kend * d {
                dv.data[vbase + x] += tmp[x];
            }
            // dQ_blk = dS @ K_blk
            simd::gemm_nn(
                bq,
                d,
                kend,
                &ds[..n],
                &k.data[kbase..kbase + kend * d],
                &mut dq.data[qbase + b0 * d..qbase + (b0 + bq) * d],
            );
            // dK[..kend] += dS^T @ Q_blk
            simd::gemm_tn(kend, d, bq, &ds[..n], &q.data[qbase + b0 * d..], &mut tmp[..kend * d]);
            for x in 0..kend * d {
                dk.data[kbase + x] += tmp[x];
            }
            b0 += bq;
        }
    }
    (dq, dk, dv)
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
            se[j] = crate::fastmath::fast_exp((srow[j] - smax) / temp);
            te[j] = crate::fastmath::fast_exp((trow[j] - tmax) / temp);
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

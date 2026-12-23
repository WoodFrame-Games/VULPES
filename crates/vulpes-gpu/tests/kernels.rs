//! Kernel correctness tests against naive CPU references.

use vulpes_gpu::ops::{self, Gemm, GemmMode, Kernels};
use vulpes_gpu::{Buffer, Gpu};

fn setup() -> (Gpu, Kernels) {
    let gpu = Gpu::new().expect("gpu init");
    let k = Kernels::new(&gpu).expect("kernels");
    (gpu, k)
}

fn upload(gpu: &mut Gpu, data: &[f32]) -> Buffer {
    let b = gpu.alloc_f32(data.len().max(1)).unwrap();
    gpu.write_f32(&b, data).unwrap();
    b
}

fn upload_u32(gpu: &mut Gpu, data: &[u32]) -> Buffer {
    let mut bytes = Vec::new();
    for &x in data {
        bytes.extend_from_slice(&x.to_le_bytes());
    }
    let b = gpu.alloc((bytes.len()).max(4)).unwrap();
    gpu.write_bytes(&b, &bytes).unwrap();
    b
}

fn download(gpu: &mut Gpu, b: &Buffer, n: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    gpu.read_f32(b, &mut out).unwrap();
    out
}

fn close(a: &[f32], b: &[f32], tol: f32, what: &str) {
    assert_eq!(a.len(), b.len(), "{}: len", what);
    let mut worst = 0.0f32;
    let mut idx = 0;
    for i in 0..a.len() {
        let d = (a[i] - b[i]).abs();
        if d > worst {
            worst = d;
            idx = i;
        }
    }
    let scale = b.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
    assert!(worst <= tol * scale, "{}: worst diff {} at {} (got {} want {})", what, worst, idx, a[idx], b[idx]);
}

fn rand_vec(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / 16777216.0) - 0.5
        })
        .collect()
}

#[test]
fn gemm_modes_batched_strided() {
    let (mut gpu, k) = setup();
    // Per-batch matrices of shape 70x130 with K=50, with element offsets.
    let (m, n, kk, batch) = (70usize, 130usize, 50usize, 3usize);
    let a_off = 5usize;
    let b_off = 7usize;
    let c_off = 11usize;
    let a_stride = m * kk + 1;
    let b_stride = kk * n;
    let c_stride = m * n;
    for mode in [GemmMode::Nn, GemmMode::Nt, GemmMode::Tn] {
        let (a_len, b_len, lda, ldb) = match mode {
            GemmMode::Nn => (a_off + batch * a_stride, b_off + batch * b_stride, kk, n),
            GemmMode::Nt => (a_off + batch * a_stride, b_off + batch * b_stride, kk, kk),
            GemmMode::Tn => (a_off + batch * a_stride, b_off + batch * b_stride, m, n),
        };
        let a = rand_vec(a_len + 9, 11);
        let b = rand_vec(b_len + 9, 23);
        let c_init = rand_vec(c_off + batch * c_stride + 3, 37);
        let (alpha, beta) = (0.7f32, 0.3f32);
        let mut want = vec![0.0f32; c_init.len()];
        want[..c_init.len()].copy_from_slice(&c_init);
        for z in 0..batch {
            for i in 0..m {
                for j in 0..n {
                    let mut sum = 0.0f32;
                    for p in 0..kk {
                        let av = match mode {
                            GemmMode::Nn | GemmMode::Nt => a[a_off + z * a_stride + i * lda + p],
                            GemmMode::Tn => a[a_off + z * a_stride + p * lda + i],
                        };
                        let bv = match mode {
                            GemmMode::Nn | GemmMode::Tn => b[b_off + z * b_stride + p * ldb + j],
                            GemmMode::Nt => b[b_off + z * b_stride + j * ldb + p],
                        };
                        sum += av * bv;
                    }
                    let ci = c_off + z * c_stride + i * n + j;
                    want[ci] = alpha * sum + beta * c_init[ci];
                }
            }
        }
        let ba = upload(&mut gpu, &a);
        let bb = upload(&mut gpu, &b);
        let bc = upload(&mut gpu, &c_init);
        let mut g = Gemm::new(m as u32, n as u32, kk as u32, lda as u32, ldb as u32, n as u32);
        g.a_off = a_off as u32;
        g.b_off = b_off as u32;
        g.c_off = c_off as u32;
        g.batch = batch as u32;
        g.a_stride = a_stride as u32;
        g.b_stride = b_stride as u32;
        g.c_stride = c_stride as u32;
        g.alpha = alpha;
        g.beta = beta;
        gpu.begin().unwrap();
        ops::gemm(&mut gpu, &k, mode, &g, &ba, &bb, &bc).unwrap();
        gpu.submit().unwrap();
        let got = download(&mut gpu, &bc, want.len());
        close(&got[c_off..], &want[c_off..], 2e-4, &format!("gemm {:?}", mode));
    }
}

#[test]
fn rmsnorm_fwd_bwd() {
    let (mut gpu, k) = setup();
    let (m, d) = (37usize, 48usize);
    let eps = 1e-5f32;
    let x = rand_vec(m * d, 3);
    let w = rand_vec(d, 5);
    let dout = rand_vec(m * d, 7);
    // reference
    let mut y_ref = vec![0.0f32; m * d];
    let mut rstd_ref = vec![0.0f32; m];
    for i in 0..m {
        let row = &x[i * d..(i + 1) * d];
        let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let r = 1.0 / (ms + eps).sqrt();
        rstd_ref[i] = r;
        for j in 0..d {
            y_ref[i * d + j] = row[j] * r * w[j];
        }
    }
    let mut dx_ref = vec![0.0f32; m * d];
    let mut dw_ref = vec![0.0f32; d];
    for i in 0..m {
        let row = &x[i * d..(i + 1) * d];
        let grow = &dout[i * d..(i + 1) * d];
        let r = rstd_ref[i];
        let s: f32 = (0..d).map(|j| grow[j] * w[j] * row[j]).sum::<f32>() / d as f32;
        for j in 0..d {
            dx_ref[i * d + j] = grow[j] * w[j] * r - row[j] * r * r * r * s;
            dw_ref[j] += grow[j] * row[j] * r;
        }
    }
    let bx = upload(&mut gpu, &x);
    let bw = upload(&mut gpu, &w);
    let by = gpu.alloc_f32(m * d).unwrap();
    let brstd = gpu.alloc_f32(m).unwrap();
    let bdout = upload(&mut gpu, &dout);
    let bg = upload(&mut gpu, &vec![0.0f32; m * d]);
    let bdw = upload(&mut gpu, &vec![0.0f32; d]);
    gpu.begin().unwrap();
    ops::rmsnorm_fwd(&mut gpu, &k, &bx, &bw, &by, &brstd, m, d, eps, 0).unwrap();
    gpu.submit().unwrap();
    close(&download(&mut gpu, &by, m * d), &y_ref, 1e-5, "rmsnorm y");
    close(&download(&mut gpu, &brstd, m), &rstd_ref, 1e-5, "rmsnorm rstd");
    gpu.begin().unwrap();
    ops::rmsnorm_bwd(&mut gpu, &k, &bx, &bw, &brstd, &bdout, &bg, &bdw, m, d, 0, 0).unwrap();
    gpu.submit().unwrap();
    close(&download(&mut gpu, &bg, m * d), &dx_ref, 1e-4, "rmsnorm dx");
    close(&download(&mut gpu, &bdw, d), &dw_ref, 1e-4, "rmsnorm dw");
}

#[test]
fn swiglu_fwd_bwd() {
    let (mut gpu, k) = setup();
    let n = 333usize;
    let g = rand_vec(n, 13);
    let u = rand_vec(n, 17);
    let dout = rand_vec(n, 19);
    let mut y_ref = vec![0.0f32; n];
    let mut dg_ref = vec![0.0f32; n];
    let mut du_ref = vec![0.0f32; n];
    for i in 0..n {
        let x = g[i];
        let sig = 1.0 / (1.0 + (-x).exp());
        let s = x * sig;
        y_ref[i] = s * u[i];
        dg_ref[i] = dout[i] * u[i] * (sig + x * sig * (1.0 - sig));
        du_ref[i] = dout[i] * s;
    }
    let bg = upload(&mut gpu, &g);
    let bu = upload(&mut gpu, &u);
    let by = gpu.alloc_f32(n).unwrap();
    let bdout = upload(&mut gpu, &dout);
    let bdg = gpu.alloc_f32(n).unwrap();
    let bdu = gpu.alloc_f32(n).unwrap();
    gpu.begin().unwrap();
    ops::swiglu(&mut gpu, &k, &bg, &bu, &by, n).unwrap();
    ops::swiglu_bwd(&mut gpu, &k, &bg, &bu, &bdout, &bdg, &bdu, n).unwrap();
    gpu.submit().unwrap();
    close(&download(&mut gpu, &by, n), &y_ref, 1e-5, "swiglu y");
    close(&download(&mut gpu, &bdg, n), &dg_ref, 1e-5, "swiglu dg");
    close(&download(&mut gpu, &bdu, n), &du_ref, 1e-5, "swiglu du");
}

#[test]
fn rope_and_heads() {
    let (mut gpu, k) = setup();
    let (s, t, h, d) = (2usize, 7usize, 4usize, 8usize);
    let half = d / 2;
    let n = s * t * h * d;
    let x = rand_vec(s * t * h * d, 3);
    let cosv: Vec<f32> = (0..t * half).map(|i| ((i * 7) % 11) as f32 * 0.1 + 0.5).collect();
    let sinv: Vec<f32> = (0..t * half).map(|i| ((i * 5) % 9) as f32 * 0.07 - 0.2).collect();
    // split -> rope -> merge reference
    let mut split = vec![0.0f32; n];
    let bx = upload(&mut gpu, &x);
    let bsplit = gpu.alloc_f32(n).unwrap();
    let bh_x = s * h * t * (d / 2);
    gpu.begin().unwrap();
    ops::split_heads(&mut gpu, &k, &bx, &bsplit, n, s, t, h, d).unwrap();
    gpu.submit().unwrap();
    let split_got = download(&mut gpu, &bsplit, n);
    for si in 0..s {
        for hi in 0..h {
            for ti in 0..t {
                for di in 0..d {
                    let dst = ((si * h + hi) * t + ti) * d + di;
                    let src = ((si * t + ti) * h + hi) * d + di;
                    split[dst] = x[src];
                    assert!((split_got[dst] - x[src]).abs() < 1e-6, "split_heads");
                }
            }
        }
    }
    // rope
    let bcos = upload(&mut gpu, &cosv);
    let bsin = upload(&mut gpu, &sinv);
    let brope = gpu.alloc_f32(n).unwrap();
    gpu.begin().unwrap();
    ops::rope_fwd(&mut gpu, &k, &bsplit, &bcos, &bsin, &brope, bh_x, t, d).unwrap();
    gpu.submit().unwrap();
    let mut rope_ref = vec![0.0f32; n];
    for bh in 0..s * h {
        for ti in 0..t {
            let base = (bh * t + ti) * d;
            for i in 0..half {
                let c = cosv[ti * half + i];
                let sn = sinv[ti * half + i];
                let x0 = split[base + i];
                let x1 = split[base + i + half];
                rope_ref[base + i] = x0 * c - x1 * sn;
                rope_ref[base + i + half] = x1 * c + x0 * sn;
            }
        }
    }
    close(&download(&mut gpu, &brope, n), &rope_ref, 1e-5, "rope fwd");
    // rope bwd: dx0 = g0*c + g1*s, dx1 = g1*c - g0*s
    let bdx = gpu.alloc_f32(n).unwrap();
    gpu.begin().unwrap();
    ops::rope_bwd(&mut gpu, &k, &brope, &bcos, &bsin, &bdx, bh_x, t, d).unwrap();
    gpu.submit().unwrap();
    let mut rope_bwd_ref = vec![0.0f32; n];
    for bh in 0..s * h {
        for ti in 0..t {
            let base = (bh * t + ti) * d;
            for i in 0..half {
                let c = cosv[ti * half + i];
                let sn = sinv[ti * half + i];
                let g0 = rope_ref[base + i];
                let g1 = rope_ref[base + i + half];
                rope_bwd_ref[base + i] = g0 * c + g1 * sn;
                rope_bwd_ref[base + i + half] = g1 * c - g0 * sn;
            }
        }
    }
    close(&download(&mut gpu, &bdx, n), &rope_bwd_ref, 1e-5, "rope bwd");
    // merge
    let bmerged = gpu.alloc_f32(n).unwrap();
    gpu.begin().unwrap();
    ops::merge_heads(&mut gpu, &k, &bsplit, &bmerged, n, s, t, h, d).unwrap();
    gpu.submit().unwrap();
    close(&download(&mut gpu, &bmerged, n), &x, 1e-6, "merge_heads");
    // repeat_kv roundtrip
    let kvh = 2usize;
    let nkv = s * kvh * t * d;
    let kvin = rand_vec(nkv, 29);
    let bkvin = upload(&mut gpu, &kvin);
    let brep = gpu.alloc_f32(n).unwrap();
    gpu.begin().unwrap();
    ops::repeat_kv(&mut gpu, &k, &bkvin, &brep, n, s, t, h, kvh, d).unwrap();
    gpu.submit().unwrap();
    let mut rep_ref = vec![0.0f32; n];
    let rep = h / kvh;
    for si in 0..s {
        for hi in 0..h {
            for ti in 0..t {
                for di in 0..d {
                    let src = ((si * kvh + hi / rep) * t + ti) * d + di;
                    let dst = ((si * h + hi) * t + ti) * d + di;
                    rep_ref[dst] = kvin[src];
                }
            }
        }
    }
    close(&download(&mut gpu, &brep, n), &rep_ref, 1e-6, "repeat_kv");
    let bkb = gpu.alloc_f32(nkv).unwrap();
    gpu.begin().unwrap();
    ops::repeat_kv_bwd(&mut gpu, &k, &brep, &bkb, nkv, s, t, h, kvh, d).unwrap();
    gpu.submit().unwrap();
    let mut kb_ref = vec![0.0f32; nkv];
    for kv in 0..s * kvh {
        let si = kv / kvh;
        let hh = kv % kvh;
        for ti in 0..t {
            for di in 0..d {
                let mut sum = 0.0f32;
                for r in 0..rep {
                    let src = ((si * h + hh * rep + r) * t + ti) * d + di;
                    sum += rep_ref[src];
                }
                kb_ref[(kv * t + ti) * d + di] = sum;
            }
        }
    }
    close(&download(&mut gpu, &bkb, nkv), &kb_ref, 1e-5, "repeat_kv_bwd");
}

#[test]
fn softmax_causal_and_ds() {
    let (mut gpu, k) = setup();
    let bh = 2usize;
    let t = 17usize;
    let rows = bh * t;
    let n = rows * t;
    let scores = rand_vec(n, 41);
    let mut p_ref = vec![0.0f32; n];
    for r in 0..rows {
        let i = r % t;
        let base = r * t;
        let mx = (0..=i).map(|j| scores[base + j]).fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = (0..=i).map(|j| (scores[base + j] - mx).exp()).collect();
        let sum: f32 = ex.iter().sum();
        for j in 0..=i {
            p_ref[base + j] = ex[j] / sum;
        }
    }
    let bscr = upload(&mut gpu, &scores);
    let bp = gpu.alloc_f32(n).unwrap();
    gpu.begin().unwrap();
    // scores -> softmax in place: copy scores to bp first
    gpu.copy_bytes(&bscr, &bp, (n * 4) as u64).unwrap();
    ops::attn_softmax_causal(&mut gpu, &k, &bp, rows, t).unwrap();
    gpu.submit().unwrap();
    let p_got = download(&mut gpu, &bp, n);
    close(&p_got, &p_ref, 1e-5, "causal softmax");
    // ds: p * (dp - delta)
    let dp = rand_vec(n, 43);
    let delta = rand_vec(rows, 47);
    let bdp = upload(&mut gpu, &dp);
    let bd = upload(&mut gpu, &delta);
    gpu.begin().unwrap();
    ops::attn_ds(&mut gpu, &k, &bp, &bd, &bdp, n, t).unwrap();
    gpu.submit().unwrap();
    let mut ds_ref = vec![0.0f32; n];
    for r in 0..rows {
        for j in 0..t {
            let idx = r * t + j;
            ds_ref[idx] = p_ref[idx] * (dp[idx] - delta[r]);
        }
    }
    close(&download(&mut gpu, &bdp, n), &ds_ref, 1e-5, "attn_ds");
}

#[test]
fn ce_embed_adamw_norm() {
    let (mut gpu, k) = setup();
    // CE
    let (m, v) = (5usize, 37usize);
    let logits = rand_vec(m * v, 53);
    let targets: Vec<u32> = (0..m).map(|i| ((i * 7 + 3) % v) as u32).collect();
    let mut probs_ref = vec![0.0f32; m * v];
    let mut loss_ref = vec![0.0f32; m];
    let mut dlog_ref = vec![0.0f32; m * v];
    let coeff = 0.03f32;
    for r in 0..m {
        let base = r * v;
        let mx = logits[base..base + v].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let ex: Vec<f32> = (0..v).map(|j| (logits[base + j] - mx).exp()).collect();
        let sum: f32 = ex.iter().sum();
        for j in 0..v {
            probs_ref[base + j] = ex[j] / sum;
        }
        loss_ref[r] = mx + sum.ln() - logits[base + targets[r] as usize];
        for j in 0..v {
            let mut p = probs_ref[base + j];
            if j == targets[r] as usize {
                p -= 1.0;
            }
            dlog_ref[base + j] = p * coeff;
        }
    }
    let bl = upload(&mut gpu, &logits);
    let bt = upload_u32(&mut gpu, &targets);
    let bprobs = gpu.alloc_f32(m * v).unwrap();
    let bloss = gpu.alloc_f32(m).unwrap();
    gpu.begin().unwrap();
    ops::ce_fwd(&mut gpu, &k, &bl, &bt, &bprobs, &bloss, m, v, 0).unwrap();
    gpu.submit().unwrap();
    // probs & loss
    let probs_got = download(&mut gpu, &bprobs, m * v);
    close(&probs_got, &probs_ref, 1e-5, "ce probs");
    close(&download(&mut gpu, &bloss, m), &loss_ref, 1e-5, "ce loss");
    gpu.begin().unwrap();
    ops::ce_bwd(&mut gpu, &k, &bprobs, &bt, m * v, v, coeff).unwrap();
    gpu.submit().unwrap();
    close(&download(&mut gpu, &bprobs, m * v), &dlog_ref, 1e-5, "ce bwd");

    // embed fwd/bwd
    let (vv, d) = (11usize, 6usize);
    let (mm, ids): (usize, Vec<u32>) = (4, vec![0, 3, 3, 10]);
    let wt = rand_vec(vv * d, 59);
    let dx = rand_vec(mm * d, 61);
    let bwt = upload(&mut gpu, &wt);
    let bids = upload_u32(&mut gpu, &ids);
    let bout = gpu.alloc_f32(mm * d).unwrap();
    let bdw = upload(&mut gpu, &vec![0.0f32; vv * d]);
    let bdx = upload(&mut gpu, &dx);
    gpu.begin().unwrap();
    ops::embed_fwd(&mut gpu, &k, &bwt, &bids, &bout, mm * d, d, 0).unwrap();
    ops::embed_bwd(&mut gpu, &k, &bids, &bdx, &bdw, mm * d, d, 0).unwrap();
    gpu.submit().unwrap();
    let mut out_ref = vec![0.0f32; mm * d];
    let mut dw_ref = vec![0.0f32; vv * d];
    for ti in 0..mm {
        for j in 0..d {
            out_ref[ti * d + j] = wt[ids[ti] as usize * d + j];
            dw_ref[ids[ti] as usize * d + j] += dx[ti * d + j];
        }
    }
    close(&download(&mut gpu, &bout, mm * d), &out_ref, 1e-6, "embed fwd");
    close(&download(&mut gpu, &bdw, vv * d), &dw_ref, 1e-5, "embed bwd");

    // sumsq + norm_scale + adamw
    let n = 3000usize;
    let w = rand_vec(n, 67);
    let g = rand_vec(n, 71);
    let bpart = gpu.alloc_f32(ops::SUMSQ_GRID).unwrap();
    let bscale = gpu.alloc_f32(1).unwrap();
    let bw = upload(&mut gpu, &w);
    let bg = upload(&mut gpu, &g);
    let gpu_norm: f32 = g.iter().map(|v| v * v).sum::<f32>().sqrt();
    let clip = 0.5f32;
    let sc_ref = if gpu_norm > clip { clip / gpu_norm } else { 1.0 };
    gpu.begin().unwrap();
    ops::sumsq_partial(&mut gpu, &k, &bg, &bpart, n).unwrap();
    ops::norm_scale(&mut gpu, &k, &bpart, &bscale, ops::SUMSQ_GRID, clip).unwrap();
    gpu.submit().unwrap();
    let sc_got = download(&mut gpu, &bscale, 1)[0];
    assert!((sc_got - sc_ref).abs() < 1e-4, "norm scale got {} want {}", sc_got, sc_ref);

    let (bm, bv) = (upload(&mut gpu, &vec![0.0f32; n]), upload(&mut gpu, &vec![0.0f32; n]));
    let (lr, wd) = (0.01f32, 0.1f32);
    gpu.begin().unwrap();
    ops::adamw(&mut gpu, &k, &bw, &bg, &bm, &bv, &bscale, n, lr, 0.9, 0.95, 1e-8, wd, 1.0 / 0.1, 1.0 / 0.05).unwrap();
    gpu.submit().unwrap();
    let mut w_ref = w.clone();
    let mut m_ref = vec![0.0f32; n];
    let mut v_ref = vec![0.0f32; n];
    for i in 0..n {
        let gg = g[i] * sc_ref;
        m_ref[i] = 0.9 * m_ref[i] + 0.1 * gg;
        v_ref[i] = 0.95 * v_ref[i] + 0.05 * gg * gg;
        let mh = m_ref[i] / 0.1;
        let vh = v_ref[i] / 0.05;
        w_ref[i] -= lr * (mh / (vh.sqrt() + 1e-8) + wd * w_ref[i]);
    }
    close(&download(&mut gpu, &bw, n), &w_ref, 1e-5, "adamw w");
    close(&download(&mut gpu, &bm, n), &m_ref, 1e-5, "adamw m");
}

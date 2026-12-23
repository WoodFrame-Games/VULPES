//! Reverse-mode autograd over a linear tape.
//!
//! Design notes:
//! * `Ctx` owns every tensor (parameters and activations) in one arena.
//! * Parameters are created first, so `truncate(n_params)` frees a whole step's
//!   activations without touching weights.
//! * `backward` consumes the tape; call it once per forward pass.

use crate::ops;
use crate::simd;
use crate::tensor::Tensor;

#[derive(Clone, Debug)]
pub enum Op {
    Matmul { a: usize, b: usize },
    Linear { a: usize, b: usize },
    Add { a: usize, b: usize },
    AddBcast { a: usize, b: usize },
    Mul { a: usize, b: usize },
    MulScalar { a: usize, s: f32 },
    RmsNorm { x: usize, w: usize, eps: f32 },
    Silu { x: usize },
    Softmax { x: usize },
    CausalSoftmax { x: usize },
    Embedding { w: usize, ids: Vec<u32> },
    Rope { x: usize, base: f32, pos0: usize },
    ViewHeads { x: usize, h: usize },
    MergeHeads { x: usize, h: usize },
    RepeatKv { x: usize, rep: usize },
    TransposeHd { x: usize },
    FlashAttention { q: usize, k: usize, v: usize, scale: f32, lse: Vec<f32> },
    CrossEntropy { logits: usize, targets: Vec<u32> },
    CrossEntropyMasked { logits: usize, targets: Vec<u32>, mask: Vec<u8> },
    KlDiv { student: usize, teacher: usize, temp: f32 },
}

#[derive(Clone, Debug)]
pub struct Node {
    pub data: Tensor,
    pub grad: Option<Tensor>,
    pub op: Option<Op>,
    pub requires_grad: bool,
}

pub struct Ctx {
    pub nodes: Vec<Node>,
    tape: Vec<usize>,
}

impl Default for Ctx {
    fn default() -> Self {
        Self::new()
    }
}

impl Ctx {
    pub fn new() -> Self {
        Self { nodes: Vec::new(), tape: Vec::new() }
    }

    pub fn param(&mut self, data: Tensor) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Node { data, grad: None, op: None, requires_grad: true });
        id
    }

    pub fn constant(&mut self, data: Tensor) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Node { data, grad: None, op: None, requires_grad: false });
        id
    }

    fn push(&mut self, data: Tensor, op: Op, inputs: &[usize]) -> usize {
        let requires_grad = inputs.iter().any(|&i| self.nodes[i].requires_grad);
        let id = self.nodes.len();
        self.nodes.push(Node { data, grad: None, op: Some(op), requires_grad });
        if requires_grad {
            self.tape.push(id);
        }
        id
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn data(&self, id: usize) -> &Tensor {
        &self.nodes[id].data
    }

    pub fn grad(&self, id: usize) -> Option<&Tensor> {
        self.nodes[id].grad.as_ref()
    }

    /// Drop all activation nodes past `n` (parameters live below `n`).
    pub fn truncate(&mut self, n: usize) {
        self.nodes.truncate(n);
        self.tape.clear();
    }

    pub fn zero_grads(&mut self) {
        for n in self.nodes.iter_mut() {
            n.grad = None;
        }
    }

    /// Accumulate raw gradient data into a parameter node (used to gather worker grads).
    pub fn add_grad_data(&mut self, id: usize, data: &[f32]) {
        let n = &mut self.nodes[id];
        debug_assert_eq!(n.data.numel(), data.len());
        match n.grad.as_mut() {
            Some(g) => {
                for (a, b) in g.data.iter_mut().zip(data.iter()) {
                    *a += *b;
                }
            }
            None => {
                let mut g = Tensor::zeros(&n.data.shape);
                g.data.copy_from_slice(data);
                n.grad = Some(g);
            }
        }
    }

    pub fn grad_norm(&self, params: &[usize]) -> f32 {
        let mut sum = 0.0f64;
        for &p in params {
            if let Some(g) = &self.nodes[p].grad {
                for v in g.data.iter() {
                    sum += (*v as f64) * (*v as f64);
                }
            }
        }
        sum.sqrt() as f32
    }

    pub fn scale_grads(&mut self, params: &[usize], factor: f32) {
        for &p in params {
            if let Some(g) = self.nodes[p].grad.as_mut() {
                g.scale_inplace(factor);
            }
        }
    }

    fn acc_grad(&mut self, id: usize, delta: &Tensor) {
        if !self.nodes[id].requires_grad {
            return;
        }
        match self.nodes[id].grad.as_mut() {
            Some(g) => g.add_inplace(delta),
            None => self.nodes[id].grad = Some(delta.clone()),
        }
    }

    pub fn backward(&mut self, root: usize) {
        if !self.nodes[root].requires_grad {
            return;
        }
        self.nodes[root].grad = Some(Tensor::ones(&self.nodes[root].data.shape));
        let tape = std::mem::take(&mut self.tape);
        for &id in tape.iter().rev() {
            let g = match self.nodes[id].grad.take() {
                Some(g) => g,
                None => continue,
            };
            let op = match self.nodes[id].op.clone() {
                Some(o) => o,
                None => continue,
            };
            let deltas = self.op_backward(id, &op, &g);
            for (i, d) in deltas {
                self.acc_grad(i, &d);
            }
        }
    }

    fn op_backward(&self, id: usize, op: &Op, g: &Tensor) -> Vec<(usize, Tensor)> {
        match op {
            Op::Matmul { a, b } => {
                let ad = &self.nodes[*a].data;
                let bd = &self.nodes[*b].data;
                if ad.ndim() == 2 {
                    let (m, k) = (ad.shape[0], ad.shape[1]);
                    let n = bd.shape[1];
                    let mut da = Tensor::zeros(&ad.shape);
                    let mut db = Tensor::zeros(&bd.shape);
                    simd::gemm_nt(m, k, n, &g.data, &bd.data, &mut da.data);
                    simd::gemm_tn(k, n, m, &ad.data, &g.data, &mut db.data);
                    vec![(*a, da), (*b, db)]
                } else {
                    let (bs, m, k) = (ad.shape[0], ad.shape[1], ad.shape[2]);
                    let n = bd.shape[2];
                    let mut da = Tensor::zeros(&ad.shape);
                    let mut db = Tensor::zeros(&bd.shape);
                    for bi in 0..bs {
                        let ao = bi * m * k;
                        let bo = bi * k * n;
                        let co = bi * m * n;
                        simd::gemm_nt(
                            m,
                            k,
                            n,
                            &g.data[co..co + m * n],
                            &bd.data[bo..bo + k * n],
                            &mut da.data[ao..ao + m * k],
                        );
                        simd::gemm_tn(
                            k,
                            n,
                            m,
                            &ad.data[ao..ao + m * k],
                            &g.data[co..co + m * n],
                            &mut db.data[bo..bo + k * n],
                        );
                    }
                    vec![(*a, da), (*b, db)]
                }
            }
            Op::Linear { a, b } => {
                let ad = &self.nodes[*a].data;
                let bd = &self.nodes[*b].data;
                if ad.ndim() == 2 {
                    let (m, k) = (ad.shape[0], ad.shape[1]);
                    let n = bd.shape[0];
                    // dA = dC @ B, dB = dC^T @ A
                    let mut da = Tensor::zeros(&ad.shape);
                    let mut db = Tensor::zeros(&bd.shape);
                    simd::gemm_nn(m, k, n, &g.data, &bd.data, &mut da.data);
                    simd::gemm_tn(n, k, m, &g.data, &ad.data, &mut db.data);
                    vec![(*a, da), (*b, db)]
                } else {
                    let (bs, m, k) = (ad.shape[0], ad.shape[1], ad.shape[2]);
                    let n = bd.shape[1];
                    let mut da = Tensor::zeros(&ad.shape);
                    let mut db = Tensor::zeros(&bd.shape);
                    for bi in 0..bs {
                        let ao = bi * m * k;
                        let bo = bi * n * k;
                        let co = bi * m * n;
                        simd::gemm_nn(
                            m,
                            k,
                            n,
                            &g.data[co..co + m * n],
                            &bd.data[bo..bo + n * k],
                            &mut da.data[ao..ao + m * k],
                        );
                        simd::gemm_tn(
                            n,
                            k,
                            m,
                            &g.data[co..co + m * n],
                            &ad.data[ao..ao + m * k],
                            &mut db.data[bo..bo + n * k],
                        );
                    }
                    vec![(*a, da), (*b, db)]
                }
            }
            Op::Add { a, b } => vec![(*a, g.clone()), (*b, g.clone())],
            Op::AddBcast { a, b } => {
                let ad = &self.nodes[*a].data;
                let bd = &self.nodes[*b].data;
                let cols = ad.shape[1];
                let rows = ad.shape[0];
                let mut db = Tensor::zeros(&bd.shape);
                for i in 0..rows {
                    for j in 0..cols {
                        db.data[j] += g.data[i * cols + j];
                    }
                }
                vec![(*a, g.clone()), (*b, db)]
            }
            Op::Mul { a, b } => {
                let ad = &self.nodes[*a].data;
                let bd = &self.nodes[*b].data;
                vec![(*a, ops::mul(g, bd)), (*b, ops::mul(g, ad))]
            }
            Op::MulScalar { a, s } => vec![(*a, ops::mul_scalar(g, *s))],
            Op::RmsNorm { x, w, eps } => {
                let xd = &self.nodes[*x].data;
                let wd = &self.nodes[*w].data;
                let (t, d) = (xd.shape[0], xd.shape[1]);
                let mut dx = Tensor::zeros(&xd.shape);
                let mut dw = Tensor::zeros(&wd.shape);
                for i in 0..t {
                    let row = &xd.data[i * d..(i + 1) * d];
                    let grow = &g.data[i * d..(i + 1) * d];
                    let ms = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
                    let r = 1.0 / (ms + eps).sqrt();
                    let mut s = 0.0f32;
                    for j in 0..d {
                        s += grow[j] * wd.data[j] * row[j];
                    }
                    s /= d as f32;
                    for j in 0..d {
                        dx.data[i * d + j] = grow[j] * wd.data[j] * r - row[j] * r * r * r * s;
                        dw.data[j] += grow[j] * row[j] * r;
                    }
                }
                vec![(*x, dx), (*w, dw)]
            }
            Op::Silu { x } => {
                let xd = &self.nodes[*x].data;
                let mut dx = Tensor::zeros(&xd.shape);
                for i in 0..xd.numel() {
                    let v = xd.data[i];
                    let sig = 1.0 / (1.0 + crate::fastmath::fast_exp(-v));
                    dx.data[i] = g.data[i] * (sig + v * sig * (1.0 - sig));
                }
                vec![(*x, dx)]
            }
            Op::Softmax { x } | Op::CausalSoftmax { x } => {
                let yd = &self.nodes[id].data;
                let n = *yd.shape.last().unwrap();
                let rows = yd.numel() / n;
                let mut dx = Tensor::zeros(&yd.shape);
                for r in 0..rows {
                    let yrow = &yd.data[r * n..(r + 1) * n];
                    let grow = &g.data[r * n..(r + 1) * n];
                    let dot: f32 = yrow.iter().zip(grow.iter()).map(|(a, b)| a * b).sum();
                    for j in 0..n {
                        dx.data[r * n + j] = yrow[j] * (grow[j] - dot);
                    }
                }
                vec![(*x, dx)]
            }
            Op::Embedding { w, ids } => {
                let wd = &self.nodes[*w].data;
                let d = wd.shape[1];
                let mut dw = Tensor::zeros(&wd.shape);
                for (t, &id) in ids.iter().enumerate() {
                    let id = id as usize;
                    for j in 0..d {
                        dw.data[id * d + j] += g.data[t * d + j];
                    }
                }
                vec![(*w, dw)]
            }
            Op::Rope { x, base, pos0 } => {
                let xd = &self.nodes[*x].data;
                let (h, t, d) = (xd.shape[0], xd.shape[1], xd.shape[2]);
                let half = d / 2;
                let mut dx = Tensor::zeros(&xd.shape);
                let mut guard = crate::rope_table::cache();
                let tbl = guard.table(*base, d, *pos0 + t);
                for hi in 0..h {
                    for ti in 0..t {
                        let off = (hi * t + ti) * d;
                        let (cs, sn) = tbl.cos_sin(*pos0 + ti);
                        for i in 0..half {
                            let c = cs[i];
                            let s = sn[i];
                            let g0 = g.data[off + i];
                            let g1 = g.data[off + i + half];
                            dx.data[off + i] = g0 * c + g1 * s;
                            dx.data[off + i + half] = g1 * c - g0 * s;
                        }
                    }
                }
                vec![(*x, dx)]
            }
            Op::ViewHeads { x, h } => {
                let xd = &self.nodes[*x].data;
                let (t, hd) = (xd.shape[0], xd.shape[1]);
                let d = hd / h;
                let mut dx = Tensor::zeros(&xd.shape);
                for ti in 0..t {
                    for hi in 0..*h {
                        for di in 0..d {
                            dx.data[ti * hd + hi * d + di] += g.data[(hi * t + ti) * d + di];
                        }
                    }
                }
                vec![(*x, dx)]
            }
            Op::MergeHeads { x, h } => {
                let xd = &self.nodes[*x].data;
                let (_, t, d) = (xd.shape[0], xd.shape[1], xd.shape[2]);
                let mut dx = Tensor::zeros(&xd.shape);
                for ti in 0..t {
                    for hi in 0..*h {
                        for di in 0..d {
                            dx.data[(hi * t + ti) * d + di] += g.data[ti * h * d + hi * d + di];
                        }
                    }
                }
                vec![(*x, dx)]
            }
            Op::RepeatKv { x, rep } => {
                let xd = &self.nodes[*x].data;
                let (kv, t, d) = (xd.shape[0], xd.shape[1], xd.shape[2]);
                let mut dx = Tensor::zeros(&xd.shape);
                for hi in 0..kv * rep {
                    let src = hi / rep;
                    for i in 0..t * d {
                        dx.data[src * t * d + i] += g.data[hi * t * d + i];
                    }
                }
                vec![(*x, dx)]
            }
            Op::TransposeHd { x } => {
                let xd = &self.nodes[*x].data;
                let (h, t, d) = (xd.shape[0], xd.shape[1], xd.shape[2]);
                let mut dx = Tensor::zeros(&xd.shape);
                for hi in 0..h {
                    for ti in 0..t {
                        for di in 0..d {
                            dx.data[(hi * t + ti) * d + di] += g.data[(hi * d + di) * t + ti];
                        }
                    }
                }
                vec![(*x, dx)]
            }
            Op::FlashAttention { q, k, v, scale, lse } => {
                let _prof = crate::simd::ProfGuard::new(1);
                let qd = &self.nodes[*q].data;
                let kd = &self.nodes[*k].data;
                let vd = &self.nodes[*v].data;
                let lse_t = Tensor::from_vec(&[qd.shape[0], qd.shape[1]], lse.clone());
                let (dq, dk, dv) =
                    ops::flash_attention_backward(qd, kd, vd, &self.nodes[id].data, &lse_t, g, *scale, ops::FLASH_CHUNK);
                vec![(*q, dq), (*k, dk), (*v, dv)]
            }
            Op::CrossEntropy { logits, targets } => {
                let _prof = crate::simd::ProfGuard::new(2);
                let ld = &self.nodes[*logits].data;
                let (t, v) = (ld.shape[0], ld.shape[1]);
                let probs = ops::softmax(ld);
                let mut dl = probs;
                for i in 0..t {
                    dl.data[i * v + targets[i] as usize] -= 1.0;
                }
                let inv = g.data[0] / t as f32;
                dl.scale_inplace(inv);
                vec![(*logits, dl)]
            }
            Op::CrossEntropyMasked { logits, targets, mask } => {
                let _prof = crate::simd::ProfGuard::new(2);
                let ld = &self.nodes[*logits].data;
                let (t, v) = (ld.shape[0], ld.shape[1]);
                let mut dl = ops::softmax(ld);
                let mut count = 0.0f32;
                for i in 0..t {
                    if mask[i] != 0 {
                        dl.data[i * v + targets[i] as usize] -= 1.0;
                        count += 1.0;
                    } else {
                        for j in 0..v {
                            dl.data[i * v + j] = 0.0;
                        }
                    }
                }
                let inv = g.data[0] / count.max(1.0);
                dl.scale_inplace(inv);
                vec![(*logits, dl)]
            }
            Op::KlDiv { student, teacher, temp } => {
                let sd = &self.nodes[*student].data;
                let td = &self.nodes[*teacher].data;
                let (t, v) = (sd.shape[0], sd.shape[1]);
                let q = ops::softmax(&ops::mul_scalar(sd, 1.0 / *temp));
                let p = ops::softmax(&ops::mul_scalar(td, 1.0 / *temp));
                let mut ds = Tensor::zeros(&sd.shape);
                let scale = g.data[0] * *temp / t as f32;
                for i in 0..t * v {
                    ds.data[i] = scale * (q.data[i] - p.data[i]);
                }
                vec![(*student, ds)]
            }
        }
    }

    // ---- forward builders -------------------------------------------------

    pub fn matmul(&mut self, a: usize, b: usize) -> usize {
        let out = ops::matmul(&self.nodes[a].data, &self.nodes[b].data);
        self.push(out, Op::Matmul { a, b }, &[a, b])
    }

    pub fn linear(&mut self, a: usize, b: usize) -> usize {
        let out = ops::linear(&self.nodes[a].data, &self.nodes[b].data);
        self.push(out, Op::Linear { a, b }, &[a, b])
    }

    pub fn add(&mut self, a: usize, b: usize) -> usize {
        let out = ops::add(&self.nodes[a].data, &self.nodes[b].data);
        self.push(out, Op::Add { a, b }, &[a, b])
    }

    pub fn add_bcast(&mut self, a: usize, b: usize) -> usize {
        let out = ops::add_bcast(&self.nodes[a].data, &self.nodes[b].data);
        self.push(out, Op::AddBcast { a, b }, &[a, b])
    }

    pub fn mul(&mut self, a: usize, b: usize) -> usize {
        let out = ops::mul(&self.nodes[a].data, &self.nodes[b].data);
        self.push(out, Op::Mul { a, b }, &[a, b])
    }

    pub fn mul_scalar(&mut self, a: usize, s: f32) -> usize {
        let out = ops::mul_scalar(&self.nodes[a].data, s);
        self.push(out, Op::MulScalar { a, s }, &[a])
    }

    pub fn rmsnorm(&mut self, x: usize, w: usize, eps: f32) -> usize {
        let out = ops::rmsnorm(&self.nodes[x].data, &self.nodes[w].data, eps);
        self.push(out, Op::RmsNorm { x, w, eps }, &[x, w])
    }

    pub fn silu(&mut self, x: usize) -> usize {
        let out = ops::silu(&self.nodes[x].data);
        self.push(out, Op::Silu { x }, &[x])
    }

    pub fn softmax(&mut self, x: usize) -> usize {
        let out = ops::softmax(&self.nodes[x].data);
        self.push(out, Op::Softmax { x }, &[x])
    }

    pub fn causal_softmax(&mut self, x: usize) -> usize {
        let out = ops::causal_softmax(&self.nodes[x].data);
        self.push(out, Op::CausalSoftmax { x }, &[x])
    }

    pub fn embedding(&mut self, w: usize, ids: &[u32]) -> usize {
        let out = ops::embedding(&self.nodes[w].data, ids);
        self.push(out, Op::Embedding { w, ids: ids.to_vec() }, &[w])
    }

    pub fn rope(&mut self, x: usize, base: f32, pos0: usize) -> usize {
        let out = ops::rope(&self.nodes[x].data, base, pos0);
        self.push(out, Op::Rope { x, base, pos0 }, &[x])
    }

    pub fn view_heads(&mut self, x: usize, h: usize) -> usize {
        let out = ops::view_heads(&self.nodes[x].data, h);
        self.push(out, Op::ViewHeads { x, h }, &[x])
    }

    pub fn merge_heads(&mut self, x: usize, h: usize) -> usize {
        let out = ops::merge_heads(&self.nodes[x].data, h);
        self.push(out, Op::MergeHeads { x, h }, &[x])
    }

    pub fn repeat_kv(&mut self, x: usize, rep: usize) -> usize {
        let out = ops::repeat_kv(&self.nodes[x].data, rep);
        self.push(out, Op::RepeatKv { x, rep }, &[x])
    }

    pub fn transpose_hd(&mut self, x: usize) -> usize {
        let out = ops::transpose_hd(&self.nodes[x].data);
        self.push(out, Op::TransposeHd { x }, &[x])
    }

    /// Flash causal attention over q, k, v [H, T, D] (same head count; GQA via repeat_kv).
    pub fn attention(&mut self, q: usize, k: usize, v: usize, scale: f32) -> usize {
        let _prof = crate::simd::ProfGuard::new(1);
        let (o, lse) = ops::flash_attention_forward(
            &self.nodes[q].data,
            &self.nodes[k].data,
            &self.nodes[v].data,
            scale,
            ops::FLASH_CHUNK,
        );
        self.push(o, Op::FlashAttention { q, k, v, scale, lse: lse.data }, &[q, k, v])
    }

    pub fn cross_entropy(&mut self, logits: usize, targets: &[u32]) -> usize {
        let _prof = crate::simd::ProfGuard::new(2);
        let (loss, _) = ops::cross_entropy(&self.nodes[logits].data, targets);
        self.push(loss, Op::CrossEntropy { logits, targets: targets.to_vec() }, &[logits])
    }

    pub fn cross_entropy_masked(&mut self, logits: usize, targets: &[u32], mask: &[u8]) -> usize {
        let _prof = crate::simd::ProfGuard::new(2);
        let (loss, _) = ops::cross_entropy_masked(&self.nodes[logits].data, targets, mask);
        self.push(
            loss,
            Op::CrossEntropyMasked { logits, targets: targets.to_vec(), mask: mask.to_vec() },
            &[logits],
        )
    }

    pub fn kl_div(&mut self, student: usize, teacher: usize, temp: f32) -> usize {
        let out = ops::kl_div(&self.nodes[student].data, &self.nodes[teacher].data, temp);
        self.push(out, Op::KlDiv { student, teacher, temp }, &[student])
    }
}

//! Flash attention: forward and backward against the reference ops and numerics.

use vulpes_core::{ops, Rng, Tensor};

fn reference_attention(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32) -> Tensor {
    let kt = ops::transpose_hd(k);
    let scores = ops::mul_scalar(&ops::matmul(q, &kt), scale);
    let p = ops::causal_softmax(&scores);
    ops::matmul(&p, v)
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn flash_forward_matches_reference() {
    let mut rng = Rng::new(3);
    for (h, t, d, chunk) in [(2usize, 37usize, 8usize, 8usize), (3, 64, 16, 64), (1, 130, 8, 32), (2, 17, 4, 64)] {
        let mk = |rng: &mut Rng| Tensor::from_vec(&[h, t, d], (0..h * t * d).map(|_| rng.normal()).collect());
        let q = mk(&mut rng);
        let k = mk(&mut rng);
        let v = mk(&mut rng);
        let scale = 1.0 / (d as f32).sqrt();
        let (o, _) = ops::flash_attention_forward(&q, &k, &v, scale, chunk);
        let r = reference_attention(&q, &k, &v, scale);
        let diff = max_diff(&o.data, &r.data);
        assert!(diff < 2e-4, "h={} t={} d={} chunk={}: diff {}", h, t, d, chunk, diff);
    }
}

#[test]
fn flash_backward_matches_numerics_and_chunking() {
    let (h, t, d) = (2usize, 19usize, 6usize);
    let mut rng = Rng::new(17);
    let mk = |rng: &mut Rng| Tensor::from_vec(&[h, t, d], (0..h * t * d).map(|_| rng.normal()).collect());
    let q = mk(&mut rng);
    let k = mk(&mut rng);
    let v = mk(&mut rng);
    let c = mk(&mut rng); // upstream weights for dO
    let scale = 1.0 / (d as f32).sqrt();

    let (o, lse) = ops::flash_attention_forward(&q, &k, &v, scale, 5);
    let (dq, dk, dv) = ops::flash_attention_backward(&q, &k, &v, &o, &lse, &c, scale, 5);

    // Different block size must give the same gradients.
    let (dq2, dk2, dv2) = ops::flash_attention_backward(&q, &k, &v, &o, &lse, &c, scale, 64);
    assert!(max_diff(&dq.data, &dq2.data) < 1e-4, "dq chunking diff {}", max_diff(&dq.data, &dq2.data));
    assert!(max_diff(&dk.data, &dk2.data) < 1e-4, "dk chunking diff {}", max_diff(&dk.data, &dk2.data));
    assert!(max_diff(&dv.data, &dv2.data) < 1e-4, "dv chunking diff {}", max_diff(&dv.data, &dv2.data));

    // Numerical check: loss = sum(o * c).
    let loss_of = |qv: &[f32], kv: &[f32], vv: &[f32]| -> f32 {
        let qt = Tensor::from_vec(&[h, t, d], qv.to_vec());
        let kt = Tensor::from_vec(&[h, t, d], kv.to_vec());
        let vt = Tensor::from_vec(&[h, t, d], vv.to_vec());
        let (oo, _) = ops::flash_attention_forward(&qt, &kt, &vt, scale, 5);
        oo.data.iter().zip(c.data.iter()).map(|(a, b)| a * b).sum()
    };
    let eps = 1e-2f32;
    let check = |grad: &Tensor, base: &Tensor, which: u8| {
        let n = base.numel();
        for idx in (0..n).step_by((n / 11).max(1)) {
            let mut qv = q.data.clone();
            let mut kv = k.data.clone();
            let mut vv = v.data.clone();
            let (lp, lm) = if which == 0 {
                let orig = qv[idx];
                qv[idx] = orig + eps;
                let lp = loss_of(&qv, &kv, &vv);
                qv[idx] = orig - eps;
                let lm = loss_of(&qv, &kv, &vv);
                qv[idx] = orig;
                (lp, lm)
            } else if which == 1 {
                let orig = kv[idx];
                kv[idx] = orig + eps;
                let lp = loss_of(&qv, &kv, &vv);
                kv[idx] = orig - eps;
                let lm = loss_of(&qv, &kv, &vv);
                kv[idx] = orig;
                (lp, lm)
            } else {
                let orig = vv[idx];
                vv[idx] = orig + eps;
                let lp = loss_of(&qv, &kv, &vv);
                vv[idx] = orig - eps;
                let lm = loss_of(&qv, &kv, &vv);
                vv[idx] = orig;
                (lp, lm)
            };
            let num = (lp - lm) / (2.0 * eps);
            let an = grad.data[idx];
            let rel = (num - an).abs() / num.abs().max(an.abs()).max(1e-2);
            assert!(rel < 3e-2, "which={} idx={}: numeric {} analytic {} rel {}", which, idx, num, an, rel);
        }
    };
    check(&dq, &q, 0);
    check(&dk, &k, 1);
    check(&dv, &v, 2);
}

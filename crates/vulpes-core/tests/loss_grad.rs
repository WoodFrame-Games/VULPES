use vulpes_core::{ops, Ctx, Tensor};

fn check_loss(alpha: f32, temp: f32) {
    let t = 3usize;
    let v = 5usize;
    let logits_v: Vec<f32> = (0..t * v).map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.2).collect();
    let tlog_v: Vec<f32> = (0..t * v).map(|i| ((i * 53 % 19) as f32 - 9.0) * 0.3).collect();
    let targets: Vec<u32> = vec![1, 4, 0];

    // pure-forward reference
    let f = |lv: &[f32]| -> f32 {
        let logits = Tensor::from_vec(&[t, v], lv.to_vec());
        let tlog = Tensor::from_vec(&[t, v], tlog_v.clone());
        let (ce, _) = ops::cross_entropy(&logits, &targets);
        let kl = ops::kl_div(&logits, &tlog, temp);
        alpha * kl.data[0] + (1.0 - alpha) * ce.data[0]
    };

    let mut ctx = Ctx::new();
    let logits = ctx.param(Tensor::from_vec(&[t, v], logits_v.clone()));
    let ce = ctx.cross_entropy(logits, &targets);
    let tnode = ctx.constant(Tensor::from_vec(&[t, v], tlog_v.clone()));
    let kl = ctx.kl_div(logits, tnode, temp);
    let a = ctx.mul_scalar(kl, alpha);
    let b = ctx.mul_scalar(ce, 1.0 - alpha);
    let loss = ctx.add(a, b);
    let cef = ctx.data(ce).data[0];
    let klf = ctx.data(kl).data[0];
    ctx.backward(loss);
    let an = ctx.grad(logits).unwrap().data.clone();

    let (ce_ref, _) = ops::cross_entropy(&Tensor::from_vec(&[t, v], logits_v.clone()), &targets);
    let kl_ref = ops::kl_div(
        &Tensor::from_vec(&[t, v], logits_v.clone()),
        &Tensor::from_vec(&[t, v], tlog_v.clone()),
        temp,
    );
    eprintln!("ce {} vs {}   kl {} vs {}", cef, ce_ref.data[0], klf, kl_ref.data[0]);
    let eps = 1e-3f32;
    let mut max_rel: f32 = 0.0;
    for i in 0..t * v {
        let mut lp = logits_v.clone();
        lp[i] += eps;
        let mut lm = logits_v.clone();
        lm[i] -= eps;
        let num = (f(&lp) - f(&lm)) / (2.0 * eps);
        let rel = (num - an[i]).abs() / num.abs().max(an[i].abs()).max(1e-3);
        if rel > max_rel {
            max_rel = rel;
        }
        if rel > 0.02 {
            eprintln!("  idx {}: num {:.5} an {:.5}", i, num, an[i]);
        }
    }
    eprintln!("alpha {} temp {}: max rel err {:.4}", alpha, temp, max_rel);
    assert!(max_rel < 0.02, "loss grad mismatch");
}

#[test]
fn ce_grad_only() {
    check_loss(0.0, 2.0);
}

#[test]
fn kl_grad_only() {
    check_loss(1.0, 2.0);
}

#[test]
fn mixed_grad() {
    check_loss(0.6, 2.0);
}

#[test]
fn masked_ce_grad() {
    let t = 4usize;
    let v = 5usize;
    let logits_v: Vec<f32> = (0..t * v).map(|i| ((i * 29 % 17) as f32 - 8.0) * 0.25).collect();
    let targets: Vec<u32> = vec![0, 3, 4, 1];
    let mask: Vec<u8> = vec![0, 1, 0, 1];
    let scale = 0.4f32;

    let f = |lv: &[f32]| -> f32 {
        let logits = Tensor::from_vec(&[t, v], lv.to_vec());
        let (loss, _) = ops::cross_entropy_masked(&logits, &targets, &mask);
        loss.data[0] * scale
    };
    let mut ctx = Ctx::new();
    let logits = ctx.param(Tensor::from_vec(&[t, v], logits_v.clone()));
    let ce = ctx.cross_entropy_masked(logits, &targets, &mask);
    let loss = ctx.mul_scalar(ce, scale);
    ctx.backward(loss);
    let an = ctx.grad(logits).unwrap().data.clone();

    let eps = 1e-3f32;
    for i in 0..t * v {
        let mut lp = logits_v.clone();
        lp[i] += eps;
        let mut lm = logits_v.clone();
        lm[i] -= eps;
        let num = (f(&lp) - f(&lm)) / (2.0 * eps);
        let rel = (num - an[i]).abs() / num.abs().max(an[i].abs()).max(1e-3);
        assert!(rel < 2e-2, "idx {}: num {} an {} rel {}", i, num, an[i], rel);
        // Masked rows must have exactly zero gradient.
        if mask[i / v] == 0 {
            assert_eq!(an[i], 0.0, "masked position {} leaked gradient {}", i, an[i]);
        }
    }
}

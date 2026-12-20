use vulpes_core::{ops, Ctx, Tensor};

#[test]
fn rmsnorm_dw() {
    let shape = [2usize, 4usize];
    let xv = vec![0.3f32, -1.2, 0.7, 2.0, 1.5, 0.1, -0.4, 0.9];
    let wv = vec![1.1f32, 0.8, 1.3, 0.7];
    let cv = vec![0.5f32, -0.2, 0.9, 1.4, 0.3, 0.6, -0.8, 0.2];
    let mut ctx = Ctx::new();
    let x = ctx.param(Tensor::from_vec(&shape, xv.clone()));
    let w = ctx.param(Tensor::from_vec(&[4], wv.clone()));
    let c = ctx.constant(Tensor::from_vec(&shape, cv.clone()));
    let y = ctx.rmsnorm(x, w, 1e-5);
    let p = ctx.mul(y, c);
    let loss = ctx.mul_scalar(p, 1.0);
    ctx.backward(loss);
    let analytic = ctx.grad(w).unwrap().data.clone();
    let mut numeric = vec![0.0f32; 4];
    let eps = 1e-3f32;
    for j in 0..4 {
        let mut wp = wv.clone();
        wp[j] += eps;
        let mut wm = wv.clone();
        wm[j] -= eps;
        let f = |w: &[f32]| -> f32 {
            let y = ops::rmsnorm(&Tensor::from_vec(&shape, xv.clone()), &Tensor::from_vec(&[4], w.to_vec()), 1e-5);
            y.data.iter().zip(cv.iter()).map(|(a, b)| a * b).sum()
        };
        numeric[j] = (f(&wp) - f(&wm)) / (2.0 * eps);
    }
    eprintln!("rmsnorm dw analytic {:?} numeric {:?}", analytic, numeric);
    for j in 0..4 {
        assert!((analytic[j] - numeric[j]).abs() < 1e-3, "j={} an={} num={}", j, analytic[j], numeric[j]);
    }
}

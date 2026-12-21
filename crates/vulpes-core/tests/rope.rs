//! Cached RoPE tables must equal the direct sin/cos formula and work across model shapes.

use vulpes_core::{ops, Rng, Tensor};

fn rope_reference(x: &Tensor, base: f32, pos0: usize) -> Tensor {
    let (h, t, d) = (x.shape[0], x.shape[1], x.shape[2]);
    let half = d / 2;
    let mut y = x.clone();
    for hi in 0..h {
        for ti in 0..t {
            let off = (hi * t + ti) * d;
            let pos = (pos0 + ti) as f32;
            for i in 0..half {
                let theta = base.powf(-2.0 * i as f32 / d as f32) * pos;
                let (s, c) = theta.sin_cos();
                let x0 = x.data[off + i];
                let x1 = x.data[off + i + half];
                y.data[off + i] = x0 * c - x1 * s;
                y.data[off + i + half] = x1 * c + x0 * s;
            }
        }
    }
    y
}

#[test]
fn rope_table_matches_direct_formula() {
    let mut rng = Rng::new(77);
    for (h, t, d, base, pos0) in [
        (2usize, 7usize, 8usize, 10_000.0f32, 0usize),
        (3, 5, 6, 10_000.0, 61),
        (1, 33, 16, 500_000.0, 1000),
        (4, 2, 64, 10_000.0, 4095),
    ] {
        // Two different (base, d) keys plus later growth of the same table.
        let x = Tensor::from_vec(&[h, t, d], (0..h * t * d).map(|_| rng.normal()).collect());
        let got = ops::rope(&x, base, pos0);
        let want = rope_reference(&x, base, pos0);
        let diff = got
            .data
            .iter()
            .zip(want.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // f32 theta = freq * pos differs slightly from the legacy powf*pos expression.
        assert!(diff < 2e-4, "h={} t={} d={} base={} pos0={}: diff {}", h, t, d, base, pos0, diff);
    }
}

#[test]
fn rope_table_grows_and_negative_shift_consistent() {
    // Shift by drop: rotating a vector at position p by -drop must equal RoPE at p-drop.
    let (d, base) = (8usize, 10_000.0f32);
    let mut rng = Rng::new(5);
    let v = Tensor::from_vec(&[1, 1, d], (0..d).map(|_| rng.normal()).collect());
    for (p, drop_n) in [(5usize, 3usize), (100, 64), (2000, 1999)] {
        let at_p = ops::rope(&v, base, p);
        // Apply rotation by -drop using the same table row `drop` with negated sin.
        let (cs, sn) = {
            let mut guard = vulpes_core::rope_table::cache();
            let tbl = guard.table(base, d, drop_n + 1);
            let (cs, sn) = tbl.cos_sin(drop_n);
            (cs.to_vec(), sn.to_vec())
        };
        let mut rot = at_p.data.clone();
        let half = d / 2;
        for i in 0..half {
            let (c, s) = (cs[i], -sn[i]);
            let x0 = rot[i];
            let x1 = rot[i + half];
            rot[i] = x0 * c - x1 * s;
            rot[i + half] = x1 * c + x0 * s;
        }
        let direct = ops::rope(&v, base, p - drop_n);
        let diff = rot
            .iter()
            .zip(direct.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 2e-4, "p={} drop={}: diff {}", p, drop_n, diff);
    }
}

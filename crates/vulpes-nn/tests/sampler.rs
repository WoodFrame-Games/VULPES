//! Mirostat v2 sampling: dominant token wins and mu stays sane.

use vulpes_core::Rng;
use vulpes_nn::{sample_mirostat, Mirostat, SampleOpts};

#[test]
fn mirostat_prefers_dominant_token() {
    let logits = vec![0.0f32, 5.0, 1.0, -2.0];
    let opts = SampleOpts { temp: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, penalty: 1.0 };
    let mut m = Mirostat::new(2.0, 0.1);
    let mut rng = Rng::new(1);
    let mut counts = [0usize; 4];
    for _ in 0..300 {
        let t = sample_mirostat(&logits, &opts, &[], &mut m, &mut rng) as usize;
        assert!(t < 4, "token out of range: {}", t);
        counts[t] += 1;
    }
    assert!(m.mu.is_finite(), "mu not finite: {}", m.mu);
    assert!(
        counts[1] > counts[0] + counts[2] + counts[3],
        "mirostat should favour token 1: {:?} mu {}",
        counts,
        m.mu
    );
}

#[test]
fn mirostat_zero_temp_is_greedy() {
    let logits = vec![0.0f32, 5.0, 1.0, -2.0];
    let opts = SampleOpts { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, penalty: 1.0 };
    let mut m = Mirostat::new(5.0, 0.1);
    let mut rng = Rng::new(7);
    for _ in 0..10 {
        assert_eq!(sample_mirostat(&logits, &opts, &[], &mut m, &mut rng), 1);
    }
}

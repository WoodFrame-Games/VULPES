//! Flat-window dataset: windows are slices of one token stream, masks align with targets.

use vulpes_core::Rng;
use vulpes_data::Dataset;

#[test]
fn flat_windows_and_masks() {
    let tokens: Vec<u32> = (0..20).collect();
    let ds = Dataset::from_tokens(&tokens, 4);
    // starts 0, 4, 8, 12 -> 4 windows of 5 tokens
    assert_eq!(ds.len(), 4);
    assert_eq!(ds.tokens.len(), 20, "no per-window copies");
    let (inp, tgt, mask) = ds.window(2);
    assert_eq!(inp, &[8, 9, 10, 11]);
    assert_eq!(tgt, &[9, 10, 11, 12]);
    assert!(mask.is_none(), "plain corpus has no mask");

    let masks: Vec<u8> = (0..20).map(|i| if i % 2 == 0 { 0 } else { 1 }).collect();
    let dm = Dataset::from_tokens_masked(&tokens, &masks, 4);
    let (_i, tgt, mask) = dm.window(1);
    assert_eq!(tgt, &[5, 6, 7, 8]);
    assert_eq!(mask.unwrap(), &[1, 0, 1, 0], "mask is target-aligned (positions 1..=ctx)");

    let mut rng = Rng::new(3);
    let batch = dm.sample(&mut rng, 3);
    assert_eq!(batch.len(), 3);
    for (inp, tgt, m) in &batch {
        assert_eq!(inp.len(), 4);
        assert_eq!(tgt.len(), 4);
        assert_eq!(m.len(), 4);
    }

    let mut dm2 = dm;
    dm2.disable_mask();
    assert_eq!(dm2.sample(&mut rng, 1)[0].2, vec![1, 1, 1, 1]);

    // Corpus shorter than ctx+1 produces no windows.
    assert_eq!(Dataset::from_tokens(&tokens[..4], 4).len(), 0);
}

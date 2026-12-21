//! Flat-window dataset: windows are slices of one token stream, masks align with targets.

use vulpes_core::Rng;
use vulpes_data::Dataset;

#[test]
fn flat_windows_and_masks() {
    let tokens: Vec<u32> = (0..20).collect();
    let ds = Dataset::from_tokens(&tokens, 4);
    // starts 0, 4, 8, 12 -> 4 windows of 5 tokens
    assert_eq!(ds.len(), 4);
    assert_eq!(ds.tokens_len(), 20, "no per-window copies");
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

#[test]
fn load_ids_maps_file() {
    let dir = std::env::temp_dir().join("vulpes_test_ids");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("t.ids");
    let tokens: Vec<u32> = (0..1000u32).map(|i| (i * 7) % 500).collect();
    let mut bytes = Vec::new();
    for t in &tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    std::fs::write(&path, &bytes).unwrap();
    let ds = Dataset::load_ids(&path, 16).unwrap();
    assert_eq!(ds.tokens_len(), 1000);
    assert_eq!(ds.len(), (1000 - 1 - 16) / 16 + 1);
    let (inp, tgt, m) = ds.window(3);
    assert_eq!(inp.len(), 16);
    assert_eq!(inp[0], tokens[3 * 16]);
    assert_eq!(tgt[15], tokens[3 * 16 + 16]);
    assert!(m.is_none());
    let mut rng = Rng::new(1);
    assert_eq!(ds.sample(&mut rng, 2).len(), 2);
    drop(ds);
    let _ = std::fs::remove_file(&path);
    let bad = dir.join("bad.ids");
    std::fs::write(&bad, [1u8, 2, 3]).unwrap();
    assert!(Dataset::load_ids(&bad, 16).is_err());
    let _ = std::fs::remove_file(&bad);
}
#[test]
fn fingerprint_is_stable_and_mask_sensitive() {
    let tokens: Vec<u32> = (0..64).collect();
    let a = Dataset::from_tokens(&tokens, 8);
    let b = Dataset::from_tokens(&tokens, 8);
    assert_eq!(a.fingerprint(), b.fingerprint());
    let masks: Vec<u8> = (0..64).map(|i| if i % 2 == 0 { 0 } else { 1 }).collect();
    let c = Dataset::from_tokens_masked(&tokens, &masks, 8);
    assert_ne!(a.fingerprint(), c.fingerprint());
    let mut other = tokens.clone();
    other[10] = 999;
    assert_ne!(a.fingerprint(), Dataset::from_tokens(&other, 8).fingerprint());
    // needed because `a` is moved in the expression above
    let _ = &a;
}
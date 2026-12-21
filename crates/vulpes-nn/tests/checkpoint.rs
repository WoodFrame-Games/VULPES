//! Checkpoint v2: training metadata roundtrip plus v1-compatible loading.

use vulpes_core::{Ctx, Rng};
use vulpes_nn::{Llama, LlamaConfig};

fn small_cfg() -> LlamaConfig {
    LlamaConfig {
        vocab_size: 32,
        dim: 16,
        n_layers: 1,
        n_heads: 4,
        n_kv_heads: 2,
        ffn_dim: 24,
        ctx_len: 16,
        rope_base: 10_000.0,
        rms_eps: 1e-5,
        tie_embeddings: false,
    }
}

#[test]
fn checkpoint_v2_meta_roundtrip() {
    let cfg = small_cfg();
    let mut c1 = Ctx::new();
    let mut rng = Rng::new(4);
    let m1 = Llama::init(&mut c1, cfg.clone(), &mut rng);
    let path = std::env::temp_dir().join("vulpes_ckpt_meta_test.vpm");
    let meta = vec![
        ("steps".to_string(), "42".to_string()),
        ("final_loss".to_string(), "0.123456".to_string()),
        ("tokenizer".to_string(), "models/ru.vbt".to_string()),
    ];
    m1.save_with_meta(&c1, &path, &meta).unwrap();

    let mut c2 = Ctx::new();
    let (m2, meta2) = Llama::load_with_meta(&mut c2, &path).unwrap();
    assert_eq!(meta2, meta);
    assert_eq!(m2.cfg.vocab_size, cfg.vocab_size);
    assert_eq!(m2.cfg.n_heads, cfg.n_heads);
    assert_eq!(m2.cfg.ffn_dim, cfg.ffn_dim);
    assert!(!m2.cfg.tie_embeddings);
    let p1 = m1.param_list();
    let p2 = m2.param_list();
    assert_eq!(p1.len(), p2.len());
    for ((n1, id1), (n2, id2)) in p1.iter().zip(p2.iter()) {
        assert_eq!(n1, n2);
        assert_eq!(c1.data(*id1).data, c2.data(*id2).data, "tensor {} differs", n1);
    }
    // Plain load still works and returns the model; empty-meta save has no metadata block entries.
    let mut c3 = Ctx::new();
    let _m3 = Llama::load(&mut c3, &path).unwrap();
    let p_empty = std::env::temp_dir().join("vulpes_ckpt_nometa_test.vpm");
    m1.save(&c1, &p_empty).unwrap();
    let mut c4 = Ctx::new();
    let (_m4, empty) = Llama::load_with_meta(&mut c4, &p_empty).unwrap();
    assert!(empty.is_empty());
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&p_empty);
}

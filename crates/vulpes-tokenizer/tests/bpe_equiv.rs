//! The incremental BPE trainer must produce exactly the same vocabulary and
//! merge list as the naive rescan-every-step reference.

use std::collections::HashMap;

use vulpes_tokenizer::{split_chunks, Tokenizer};

fn apply_merge(word: &mut Vec<u32>, pair: (u32, u32), new_id: u32) {
    let mut out = Vec::with_capacity(word.len());
    let mut i = 0;
    while i < word.len() {
        if i + 1 < word.len() && word[i] == pair.0 && word[i + 1] == pair.1 {
            out.push(new_id);
            i += 2;
        } else {
            out.push(word[i]);
            i += 1;
        }
    }
    *word = out;
}

/// Naive trainer: rebuilds pair counts from scratch on every merge (the original algorithm).
fn train_naive(corpus: &str, target_vocab: usize) -> (Vec<Vec<u8>>, Vec<(u32, u32)>) {
    let target_merges = target_vocab.saturating_sub(256 + 5);
    let mut tokens: Vec<Vec<u8>> = (0u32..256).map(|b| vec![b as u8]).collect();
    let mut merges: Vec<(u32, u32)> = Vec::new();
    let mut counts: HashMap<Vec<u8>, u64> = HashMap::new();
    for c in split_chunks(corpus) {
        *counts.entry(c.into_bytes()).or_insert(0) += 1;
    }
    let mut words: Vec<Vec<u32>> =
        counts.keys().map(|b| b.iter().map(|x| *x as u32).collect()).collect();
    let freqs: Vec<u64> = counts.values().copied().collect();
    for _ in 0..target_merges {
        let mut pc: HashMap<(u32, u32), u64> = HashMap::new();
        for (w, f) in words.iter().zip(freqs.iter()) {
            for p in w.windows(2) {
                *pc.entry((p[0], p[1])).or_insert(0) += *f;
            }
        }
        let best = pc
            .iter()
            .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
            .map(|(p, c)| (*p, *c));
        let (pair, count) = match best {
            Some(v) => v,
            None => break,
        };
        if count < 2 {
            break;
        }
        let new_id = tokens.len() as u32;
        let mut bytes = tokens[pair.0 as usize].clone();
        bytes.extend_from_slice(&tokens[pair.1 as usize]);
        tokens.push(bytes);
        merges.push(pair);
        for w in words.iter_mut() {
            apply_merge(w, pair, new_id);
        }
    }
    (tokens, merges)
}

#[test]
fn incremental_matches_naive_on_ru_chat() {
    let corpus = include_str!("../../../data/ru_chat.txt");
    let fast = Tokenizer::train(corpus, 512, &[], false);
    let (tokens, merges) = train_naive(corpus, 512);
    assert_eq!(fast.merges, merges, "merge sequence differs");
    assert_eq!(&fast.tokens[..tokens.len()], tokens.as_slice(), "token bytes differ");
}

#[test]
fn incremental_matches_naive_small() {
    let corpus = "мама мыла раму. папа мыл раму! мама мыла маму, рама мыла папу. \
                  абракадабра абракадабра abracadabra abracadabra aaab aaab aaab aabb aabb. \
                  Привет, мир! Привет, мир! Привет, мир! 0123456789 0123456789";
    for vocab in [300usize, 330, 380, 450] {
        let fast = Tokenizer::train(corpus, vocab, &[], false);
        let (tokens, merges) = train_naive(corpus, vocab);
        assert_eq!(fast.merges, merges, "merge sequence differs for vocab {}", vocab);
        assert_eq!(&fast.tokens[..tokens.len()], tokens.as_slice(), "token bytes differ for vocab {}", vocab);
    }
}

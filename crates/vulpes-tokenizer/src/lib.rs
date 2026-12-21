//! Byte-level BPE tokenizer, trained from scratch, exportable to GGUF (gpt2 model).
//!
//! Layout: ids 0..255 are raw bytes, then merges in training order, then specials.
//! This mirrors GPT-2/llama.cpp `tokenizer.ggml.model = "gpt2"` so exported models
//! load in llama.cpp and Minerva without conversion.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::io;
use std::path::Path;

#[derive(Clone)]
pub struct Tokenizer {
    pub tokens: Vec<Vec<u8>>,
    pub merges: Vec<(u32, u32)>,
    pub ranks: HashMap<(u32, u32), usize>,
    pub specials: Vec<(String, u32)>,
    pub bos: u32,
    pub eos: u32,
    pub pad: u32,
    pub user: u32,
    pub assistant: u32,
}

const DEFAULT_SPECIALS: [&str; 5] = ["<|bos|>", "<|eos|>", "<|pad|>", "<|user|>", "<|assistant|>"];

fn char_class(c: char) -> u8 {
    if c.is_whitespace() {
        0
    } else if c.is_alphanumeric() {
        1
    } else {
        2
    }
}

/// Split into BPE words: runs of one class, with a leading whitespace run glued
/// to the following word (" word" stays one chunk, as in GPT-2).
pub fn split_chunks(text: &str) -> Vec<String> {
    let mut runs: Vec<(u8, String)> = Vec::new();
    for c in text.chars() {
        let cl = char_class(c);
        match runs.last_mut() {
            Some((l, s)) if *l == cl => s.push(c),
            _ => runs.push((cl, c.to_string())),
        }
    }
    let mut out: Vec<String> = Vec::new();
    let mut pending_space: Option<String> = None;
    for (cl, s) in runs {
        if cl == 0 {
            if let Some(prev) = pending_space.take() {
                out.push(prev);
            }
            pending_space = Some(s);
        } else {
            match pending_space.take() {
                Some(sp) => out.push(sp + &s),
                None => out.push(s),
            }
        }
    }
    if let Some(sp) = pending_space {
        out.push(sp);
    }
    out
}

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

impl Tokenizer {
    pub fn new_byte_level() -> Self {
        let tokens = (0u32..256).map(|b| vec![b as u8]).collect();
        Self {
            tokens,
            merges: Vec::new(),
            ranks: HashMap::new(),
            specials: Vec::new(),
            bos: 0,
            eos: 0,
            pad: 0,
            user: 0,
            assistant: 0,
        }
    }

    /// Train merges until the vocabulary reaches `target_vocab` (specials included).
    pub fn train(corpus: &str, target_vocab: usize, specials: &[&str], log: bool) -> Self {
        let specials: Vec<&str> = if specials.is_empty() { DEFAULT_SPECIALS.to_vec() } else { specials.to_vec() };
        let n_special = specials.len();
        let target_merges = target_vocab.saturating_sub(256 + n_special);
        let mut tok = Self::new_byte_level();

        let chunks = split_chunks(corpus);
        let mut counts: HashMap<Vec<u8>, u64> = HashMap::new();
        for c in chunks {
            *counts.entry(c.into_bytes()).or_insert(0) += 1;
        }
        let mut words: Vec<Vec<u32>> = Vec::with_capacity(counts.len());
        let mut freqs: Vec<u64> = Vec::with_capacity(counts.len());
        for (bytes, n) in counts {
            words.push(bytes.iter().map(|b| *b as u32).collect());
            freqs.push(n);
        }

        // Incremental BPE: pair counts, pair -> word-index sets and a lazy max-heap.
        // Produces exactly the same merges as a full rescan each step (ties: smaller pair).
        let mut pair_counts: HashMap<(u32, u32), u64> = HashMap::new();
        let mut where_: HashMap<(u32, u32), HashSet<usize>> = HashMap::new();
        for (wi, w) in words.iter().enumerate() {
            let f = freqs[wi];
            for p in w.windows(2) {
                let pair = (p[0], p[1]);
                *pair_counts.entry(pair).or_insert(0) += f;
                where_.entry(pair).or_default().insert(wi);
            }
        }
        let mut heap: BinaryHeap<(u64, Reverse<(u32, u32)>)> = pair_counts
            .iter()
            .filter(|(_, &c)| c >= 2)
            .map(|(&p, &c)| (c, Reverse(p)))
            .collect();

        for step in 0..target_merges {
            let next = loop {
                match heap.pop() {
                    None => break None,
                    Some((cnt, Reverse(pair))) => match pair_counts.get(&pair).copied() {
                        Some(cur) if cur == cnt => {
                            if cur < 2 {
                                break None;
                            }
                            break Some((pair, cur));
                        }
                        Some(cur) if cur >= 2 => heap.push((cur, Reverse(pair))),
                        _ => {}
                    },
                }
            };
            let (pair, count) = match next {
                Some(v) => v,
                None => break,
            };
            let new_id = tok.tokens.len() as u32;
            let mut bytes = tok.tokens[pair.0 as usize].clone();
            bytes.extend_from_slice(&tok.tokens[pair.1 as usize]);
            tok.tokens.push(bytes);
            tok.merges.push(pair);
            tok.ranks.insert(pair, tok.merges.len() - 1);

            let affected: Vec<usize> =
                where_.get(&pair).map(|s| s.iter().copied().collect()).unwrap_or_default();
            for wi in affected {
                let w = words[wi].clone();
                if !w.windows(2).any(|p| p[0] == pair.0 && p[1] == pair.1) {
                    if let Some(s) = where_.get_mut(&pair) {
                        s.remove(&wi);
                    }
                    continue;
                }
                let f = freqs[wi];
                let mut old_mult: HashMap<(u32, u32), u64> = HashMap::new();
                for p in w.windows(2) {
                    *old_mult.entry((p[0], p[1])).or_insert(0) += 1;
                }
                for (op, k) in &old_mult {
                    let zero = match pair_counts.get_mut(op) {
                        Some(c) => {
                            *c = c.saturating_sub(f * k);
                            *c == 0
                        }
                        None => false,
                    };
                    if zero {
                        pair_counts.remove(op);
                        where_.remove(op);
                    }
                }
                let mut nw: Vec<u32> = Vec::with_capacity(w.len());
                let mut i = 0;
                while i < w.len() {
                    if i + 1 < w.len() && w[i] == pair.0 && w[i + 1] == pair.1 {
                        nw.push(new_id);
                        i += 2;
                    } else {
                        nw.push(w[i]);
                        i += 1;
                    }
                }
                let mut new_mult: HashMap<(u32, u32), u64> = HashMap::new();
                for p in nw.windows(2) {
                    *new_mult.entry((p[0], p[1])).or_insert(0) += 1;
                }
                for op in old_mult.keys() {
                    if !new_mult.contains_key(op) {
                        if let Some(s) = where_.get_mut(op) {
                            s.remove(&wi);
                        }
                    }
                }
                for (np, k) in &new_mult {
                    *pair_counts.entry(*np).or_insert(0) += f * k;
                    where_.entry(*np).or_default().insert(wi);
                }
                for cp in old_mult.keys().chain(new_mult.keys()) {
                    if let Some(&c) = pair_counts.get(cp) {
                        if c >= 2 {
                            heap.push((c, Reverse(*cp)));
                        }
                    }
                }
                words[wi] = nw;
            }
            if log && (step + 1) % 128 == 0 {
                eprintln!("  merge {}/{}: {:?} count={}", step + 1, target_merges, pair, count);
            }
        }

        for (i, name) in specials.iter().enumerate() {
            let id = tok.tokens.len() as u32;
            tok.tokens.push(name.as_bytes().to_vec());
            tok.specials.push(((*name).to_string(), id));
            if i == 0 {
                tok.bos = id;
            }
        }
        tok.eos = tok.special_id("<|eos|>").unwrap_or(tok.bos);
        tok.pad = tok.special_id("<|pad|>").unwrap_or(tok.eos);
        tok.user = tok.special_id("<|user|>").unwrap_or(tok.bos);
        tok.assistant = tok.special_id("<|assistant|>").unwrap_or(tok.bos);
        tok
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.specials.iter().any(|(_, sid)| *sid == id)
    }

    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.specials.iter().find(|(n, _)| n == name).map(|(_, id)| *id)
    }

    fn bpe_word(&self, chunk: &[u8]) -> Vec<u32> {
        let mut ids: Vec<u32> = chunk.iter().map(|b| *b as u32).collect();
        loop {
            let mut best: Option<(usize, (u32, u32))> = None;
            for i in 0..ids.len().saturating_sub(1) {
                let pair = (ids[i], ids[i + 1]);
                if let Some(&rank) = self.ranks.get(&pair) {
                    if best.map_or(true, |(br, _)| rank < br) {
                        best = Some((rank, pair));
                    }
                }
            }
            let (rank, pair) = match best {
                Some(v) => v,
                None => break,
            };
            apply_merge(&mut ids, pair, 256 + rank as u32);
        }
        ids
    }

    pub fn encode_plain(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 8);
        // Repeated words are encoded once per call (corpora have heavy word repetition).
        let mut cache: HashMap<String, Vec<u32>> = HashMap::new();
        for chunk in split_chunks(text) {
            if let Some(ids) = cache.get(&chunk) {
                out.extend_from_slice(ids);
                continue;
            }
            let ids = self.bpe_word(chunk.as_bytes());
            out.extend_from_slice(&ids);
            cache.insert(chunk, ids);
        }
        out
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        loop {
            let mut best: Option<(usize, usize, u32)> = None;
            for (name, id) in &self.specials {
                if let Some(p) = rest.find(name.as_str()) {
                    if best.map_or(true, |(bp, _, _)| p < bp) {
                        best = Some((p, name.len(), *id));
                    }
                }
            }
            match best {
                Some((p, l, id)) => {
                    out.extend(self.encode_plain(&rest[..p]));
                    out.push(id);
                    rest = &rest[p + l..];
                }
                None => {
                    out.extend(self.encode_plain(rest));
                    break;
                }
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(t) = self.tokens.get(id as usize) {
                bytes.extend_from_slice(t);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn decode_visible(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if self.specials.iter().any(|(_, sid)| *sid == id) {
                continue;
            }
            if let Some(t) = self.tokens.get(id as usize) {
                bytes.extend_from_slice(t);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// `<|user|>...<|assistant|>` prompt prefix for chat inference.
    pub fn chat_prompt(&self, text: &str) -> Vec<u32> {
        let mut v = vec![self.user];
        v.extend(self.encode(text));
        v.push(self.assistant);
        v
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        let mut s = String::new();
        s.push_str("VULPESB1\n");
        s.push_str(&format!("TOKENS {}\n", self.tokens.len()));
        for t in &self.tokens {
            s.push_str(&hex(t));
            s.push('\n');
        }
        s.push_str(&format!("MERGES {}\n", self.merges.len()));
        for (a, b) in &self.merges {
            s.push_str(&format!("{} {}\n", a, b));
        }
        s.push_str(&format!("SPECIALS {}\n", self.specials.len()));
        for (n, id) in &self.specials {
            s.push_str(&format!("{} {}\n", n, id));
        }
        s.push_str(&format!("IDS {} {} {} {} {}\n", self.bos, self.eos, self.pad, self.user, self.assistant));
        if let Some(dir) = path.parent() {
            if !dir.as_os_str().is_empty() {
                fs::create_dir_all(dir)?;
            }
        }
        fs::write(path, s)
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        let mut lines = text.lines();
        let magic = lines.next().unwrap_or("");
        if magic != "VULPESB1" {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a VULPESB1 tokenizer"));
        }
        let mut tok = Self::new_byte_level();
        tok.tokens.clear();
        let n_tokens: usize = parse_count(lines.next(), "TOKENS")?;
        for _ in 0..n_tokens {
            let line = lines.next().unwrap_or("");
            tok.tokens.push(unhex(line));
        }
        let n_merges: usize = parse_count(lines.next(), "MERGES")?;
        for i in 0..n_merges {
            let line = lines.next().unwrap_or("");
            let mut it = line.split_whitespace();
            let a: u32 = it.next().unwrap_or("0").parse().unwrap_or(0);
            let b: u32 = it.next().unwrap_or("0").parse().unwrap_or(0);
            tok.merges.push((a, b));
            tok.ranks.insert((a, b), i);
        }
        let n_spec: usize = parse_count(lines.next(), "SPECIALS")?;
        for _ in 0..n_spec {
            let line = lines.next().unwrap_or("");
            let mut it = line.rsplitn(2, ' ');
            let id: u32 = it.next().unwrap_or("0").parse().unwrap_or(0);
            let name = it.next().unwrap_or("").to_string();
            tok.specials.push((name, id));
        }
        let ids_line = lines.next().unwrap_or("");
        let ids: Vec<u32> = ids_line
            .split_whitespace()
            .skip(1)
            .filter_map(|x| x.parse().ok())
            .collect();
        if ids.len() == 5 {
            tok.bos = ids[0];
            tok.eos = ids[1];
            tok.pad = ids[2];
            tok.user = ids[3];
            tok.assistant = ids[4];
        }
        Ok(tok)
    }
}

fn parse_count(line: Option<&str>, tag: &str) -> io::Result<usize> {
    let line = line.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("missing {}", tag)))?;
    line.split_whitespace()
        .nth(1)
        .and_then(|x| x.parse().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, format!("bad {} line", tag)))
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

fn unhex(s: &str) -> Vec<u8> {
    let s = s.trim();
    let mut out = Vec::with_capacity(s.len() / 2);
    let b = s.as_bytes();
    let mut i = 0;
    while i + 1 < b.len() {
        let hi = (b[i] as char).to_digit(16).unwrap_or(0) as u8;
        let lo = (b[i + 1] as char).to_digit(16).unwrap_or(0) as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    out
}

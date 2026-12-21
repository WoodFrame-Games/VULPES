//! Dataset loading and next-token batching.
//!
//! Chat format (one turn per line):
//!   U: вопрос
//!   A: ответ
//! Blank lines are ignored. Each pair becomes
//!   <|user|>вопрос<|assistant|>ответ<|eos|>
//! Targets inside the prompt get mask 0: loss is computed on the answer and
//! <|eos|> only (SFT-style masking).
//!
//! Storage is flat: the token stream (and optional mask) is kept once, and every
//! window is a (start, ctx+1) slice computed on demand — no per-window copies.

use std::fs;
use std::io;
use std::path::Path;

use vulpes_core::Rng;
use vulpes_tokenizer::Tokenizer;

pub mod mmap;

/// Token storage: owned `Vec<u32>` or a read-only memory-mapped id file.
pub enum TokenStore {
    Owned(Vec<u32>),
    #[cfg(windows)]
    Mapped(mmap::Mapping),
}

impl TokenStore {
    pub fn as_slice(&self) -> &[u32] {
        match self {
            TokenStore::Owned(v) => v.as_slice(),
            // Windows targets are little-endian; the file stores u32 LE.
            #[cfg(windows)]
            TokenStore::Mapped(m) => {
                let b = m.bytes();
                debug_assert_eq!(b.len() % 4, 0, "mapped token file must be a multiple of 4 bytes");
                unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u32, b.len() / 4) }
            }
        }
    }

    pub fn len(&self) -> usize {
        match self {
            TokenStore::Owned(v) => v.len(),
            #[cfg(windows)]
            TokenStore::Mapped(m) => m.len() / 4,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

pub struct Dataset {
    tokens: TokenStore,
    /// Empty means every position is trained (plain LM loss).
    pub masks: Vec<u8>,
    pub ctx: usize,
    pub stride: usize,
    pub n_windows: usize,
}

impl Dataset {
    fn from_store(tokens: TokenStore, masks: Vec<u8>, ctx: usize) -> Self {
        if !masks.is_empty() {
            assert_eq!(tokens.len(), masks.len(), "tokens/masks length mismatch");
        }
        let stride = ctx.max(1);
        let n_tokens = tokens.len();
        let n_windows = if n_tokens > ctx {
            (n_tokens - 1 - ctx) / stride + 1
        } else {
            0
        };
        Self { tokens, masks, ctx, stride, n_windows }
    }

    pub fn from_owned(tokens: Vec<u32>, masks: Vec<u8>, ctx: usize) -> Self {
        Self::from_store(TokenStore::Owned(tokens), masks, ctx)
    }

    /// Number of tokens in the underlying stream.
    pub fn tokens_len(&self) -> usize {
        self.tokens.len()
    }

    pub fn from_tokens(tokens: &[u32], ctx: usize) -> Self {
        Self::from_owned(tokens.to_vec(), Vec::new(), ctx)
    }

    pub fn from_tokens_masked(tokens: &[u32], masks: &[u8], ctx: usize) -> Self {
        Self::from_owned(tokens.to_vec(), masks.to_vec(), ctx)
    }

    pub fn load_chat(path: &Path, tok: &Tokenizer, ctx: usize) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        let mut tokens: Vec<u32> = Vec::new();
        let mut masks: Vec<u8> = Vec::new();
        let mut push_masked = |ids: &[u32], m: u8| {
            tokens.extend_from_slice(ids);
            masks.extend(std::iter::repeat(m).take(ids.len()));
        };
        let mut pending_user: Option<String> = None;
        let mut turns = 0usize;
        for line in text.lines() {
            let line = line.trim_end();
            if line.trim().is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("U:") {
                pending_user = Some(rest.trim().to_string());
            } else if let Some(rest) = line.strip_prefix("A:") {
                if let Some(user) = pending_user.take() {
                    // Prompt part: masked out of the loss.
                    let mut prompt = vec![tok.user];
                    prompt.extend(tok.encode(&user));
                    prompt.push(tok.assistant);
                    push_masked(&prompt, 0);
                    // Response part: trained, including the turn terminator.
                    let mut answer = tok.encode(rest.trim());
                    answer.push(tok.eos);
                    push_masked(&answer, 1);
                    turns += 1;
                }
            }
        }
        if turns == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "no U:/A: pairs found"));
        }
        Ok(Self::from_owned(tokens, masks, ctx))
    }

    /// Load pre-tokenized ids (u32 LE) produced by `vulpes tokenizer encode-file` (plain LM loss).
    /// On Windows the file is memory-mapped read-only: no copy into RAM, pages load on demand.
    pub fn load_ids(path: &Path, ctx: usize) -> io::Result<Self> {
        #[cfg(windows)]
        {
            let m = mmap::Mapping::open(path)?;
            if m.len() % 4 != 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "token file size is not a multiple of 4"));
            }
            return Ok(Self::from_store(TokenStore::Mapped(m), Vec::new(), ctx));
        }
        #[cfg(not(windows))]
        {
            let bytes = fs::read(path)?;
            if bytes.len() % 4 != 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "token file size is not a multiple of 4"));
            }
            let mut tokens = Vec::with_capacity(bytes.len() / 4);
            for c in bytes.chunks_exact(4) {
                tokens.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(Self::from_owned(tokens, Vec::new(), ctx))
        }
    }

    pub fn load_text(path: &Path, tok: &Tokenizer, ctx: usize) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        let mut tokens = tok.encode(&text);
        tokens.push(tok.eos);
        Ok(Self::from_owned(tokens, Vec::new(), ctx))
    }

    /// Turn every position into a training target (plain LM loss on prompts too).
    pub fn disable_mask(&mut self) {
        self.masks.clear();
    }

    pub fn len(&self) -> usize {
        self.n_windows
    }

    pub fn is_empty(&self) -> bool {
        self.n_windows == 0
    }

    /// Window `i` as slices: (input [ctx], target [ctx], optional target mask [ctx]).
    pub fn window(&self, i: usize) -> (&[u32], &[u32], Option<&[u8]>) {
        let toks = self.tokens.as_slice();
        let s = i * self.stride;
        let input = &toks[s..s + self.ctx];
        let target = &toks[s + 1..s + self.ctx + 1];
        let mask = if self.masks.is_empty() {
            None
        } else {
            Some(&self.masks[s + 1..s + self.ctx + 1])
        };
        (input, target, mask)
    }

    /// FNV-1a 64 over the token stream and masks: stable fingerprint for run metadata.
    pub fn fingerprint(&self) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
        const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
        let mut h = FNV_OFFSET;
        let mut mix = |b: u8| {
            h ^= b as u64;
            h = h.wrapping_mul(FNV_PRIME);
        };
        let toks = self.tokens.as_slice();
        for &t in toks {
            for b in t.to_le_bytes() {
                mix(b);
            }
        }
        for &m in &self.masks {
            mix(m);
        }
        for b in (toks.len() as u64).to_le_bytes() {
            mix(b);
        }
        h
    }

    /// Returns (input, target, target_mask) per sampled sequence.
    pub fn sample(&self, rng: &mut Rng, batch: usize) -> Vec<(Vec<u32>, Vec<u32>, Vec<u8>)> {
        let mut out = Vec::with_capacity(batch);
        for _ in 0..batch {
            let i = rng.usize_below(self.n_windows);
            let (inp, tgt, m) = self.window(i);
            let mask = match m {
                Some(m) => m.to_vec(),
                None => vec![1u8; self.ctx],
            };
            out.push((inp.to_vec(), tgt.to_vec(), mask));
        }
        out
    }
}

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

pub struct Dataset {
    pub tokens: Vec<u32>,
    /// Empty means every position is trained (plain LM loss).
    pub masks: Vec<u8>,
    pub ctx: usize,
    pub stride: usize,
    pub n_windows: usize,
}

impl Dataset {
    pub fn from_owned(tokens: Vec<u32>, masks: Vec<u8>, ctx: usize) -> Self {
        if !masks.is_empty() {
            assert_eq!(tokens.len(), masks.len(), "tokens/masks length mismatch");
        }
        let stride = ctx.max(1);
        let n_windows = if tokens.len() > ctx {
            (tokens.len() - 1 - ctx) / stride + 1
        } else {
            0
        };
        Self { tokens, masks, ctx, stride, n_windows }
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
    pub fn load_ids(path: &Path, ctx: usize) -> io::Result<Self> {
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
        let s = i * self.stride;
        let input = &self.tokens[s..s + self.ctx];
        let target = &self.tokens[s + 1..s + self.ctx + 1];
        let mask = if self.masks.is_empty() {
            None
        } else {
            Some(&self.masks[s + 1..s + self.ctx + 1])
        };
        (input, target, mask)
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

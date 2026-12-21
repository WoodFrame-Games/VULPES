//! Dataset loading and next-token batching.
//!
//! Chat format (one turn per line):
//!   U: вопрос
//!   A: ответ
//! Blank lines are ignored. Each pair becomes
//!   <|user|>вопрос<|assistant|>ответ<|eos|>
//! Token targets inside the prompt (user marker, user text, assistant marker) get
//! mask 0: loss is computed on the answer and <|eos|> only (SFT-style masking).

use std::fs;
use std::io;
use std::path::Path;

use vulpes_core::Rng;
use vulpes_tokenizer::Tokenizer;

pub struct Dataset {
    /// Every sequence is ctx+1 tokens: input = [..ctx], target = [1..=ctx].
    pub seqs: Vec<Vec<u32>>,
    /// Per-token loss mask aligned with `seqs`; 1 = train, 0 = ignore.
    pub masks: Vec<Vec<u8>>,
    pub ctx: usize,
}

impl Dataset {
    pub fn from_tokens(tokens: &[u32], ctx: usize) -> Self {
        let masks = vec![1u8; tokens.len()];
        Self::from_tokens_masked(tokens, &masks, ctx)
    }

    pub fn from_tokens_masked(tokens: &[u32], masks: &[u8], ctx: usize) -> Self {
        assert_eq!(tokens.len(), masks.len());
        let mut seqs = Vec::new();
        let mut mseqs = Vec::new();
        let stride = ctx;
        let mut i = 0;
        while i + ctx < tokens.len() {
            seqs.push(tokens[i..i + ctx + 1].to_vec());
            mseqs.push(masks[i..i + ctx + 1].to_vec());
            i += stride;
        }
        Self { seqs, masks: mseqs, ctx }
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
        Ok(Self::from_tokens_masked(&tokens, &masks, ctx))
    }

    /// Load pre-tokenized ids (u32 LE) produced by `vulpes tokenizer encode-file` (plain LM loss).
    pub fn load_ids(path: &Path, ctx: usize) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        if bytes.len() % 4 != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "token file size is not a multiple of 4"));
        }
        let tokens: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(Self::from_tokens(&tokens, ctx))
    }

    pub fn load_text(path: &Path, tok: &Tokenizer, ctx: usize) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        let mut tokens = tok.encode(&text);
        tokens.push(tok.eos);
        Ok(Self::from_tokens(&tokens, ctx))
    }

    /// Turn every position into a training target (plain LM loss on prompts too).
    pub fn disable_mask(&mut self) {
        for m in self.masks.iter_mut() {
            m.fill(1);
        }
    }

    pub fn len(&self) -> usize {
        self.seqs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seqs.is_empty()
    }

    /// Returns (input, target, target_mask) per sampled sequence.
    pub fn sample(&self, rng: &mut Rng, batch: usize) -> Vec<(Vec<u32>, Vec<u32>, Vec<u8>)> {
        let mut out = Vec::with_capacity(batch);
        for _ in 0..batch {
            let i = rng.usize_below(self.seqs.len());
            let s = &self.seqs[i];
            let m = &self.masks[i];
            out.push((s[..self.ctx].to_vec(), s[1..=self.ctx].to_vec(), m[1..=self.ctx].to_vec()));
        }
        out
    }
}

//! Dataset loading and next-token batching.
//!
//! Chat format (one turn per line):
//!   U: вопрос
//!   A: ответ
//! Blank lines are ignored. Each pair becomes
//!   <|user|>вопрос<|assistant|>ответ<|eos|>
//! so the model learns both the turn structure and when to stop.

use std::fs;
use std::io;
use std::path::Path;

use vulpes_core::Rng;
use vulpes_tokenizer::Tokenizer;

pub struct Dataset {
    /// Every sequence is ctx+1 tokens: input = [..ctx], target = [1..=ctx].
    pub seqs: Vec<Vec<u32>>,
    pub ctx: usize,
}

impl Dataset {
    pub fn from_tokens(tokens: &[u32], ctx: usize) -> Self {
        let mut seqs = Vec::new();
        let stride = ctx;
        let mut i = 0;
        while i + ctx < tokens.len() {
            seqs.push(tokens[i..i + ctx + 1].to_vec());
            i += stride;
        }
        Self { seqs, ctx }
    }

    pub fn load_chat(path: &Path, tok: &Tokenizer, ctx: usize) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        let mut tokens: Vec<u32> = Vec::new();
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
                    tokens.push(tok.user);
                    tokens.extend(tok.encode(&user));
                    tokens.push(tok.assistant);
                    tokens.extend(tok.encode(rest.trim()));
                    tokens.push(tok.eos);
                    turns += 1;
                }
            }
        }
        if turns == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "no U:/A: pairs found"));
        }
        Ok(Self::from_tokens(&tokens, ctx))
    }

    pub fn load_text(path: &Path, tok: &Tokenizer, ctx: usize) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        let mut tokens = tok.encode(&text);
        tokens.push(tok.eos);
        Ok(Self::from_tokens(&tokens, ctx))
    }

    pub fn len(&self) -> usize {
        self.seqs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.seqs.is_empty()
    }

    pub fn sample(&self, rng: &mut Rng, batch: usize) -> Vec<(Vec<u32>, Vec<u32>)> {
        let mut out = Vec::with_capacity(batch);
        for _ in 0..batch {
            let i = rng.usize_below(self.seqs.len());
            let s = &self.seqs[i];
            out.push((s[..self.ctx].to_vec(), s[1..=self.ctx].to_vec()));
        }
        out
    }
}

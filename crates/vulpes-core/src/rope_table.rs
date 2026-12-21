//! Cached RoPE cos/sin tables.
//!
//! Frequencies `base^(-2i/d)` are computed once per (base, head_dim); cos/sin are
//! computed once per position and reused by forward, backward and KV-cache shift.
//! Tables grow geometrically on demand up to the largest position actually used.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard, OnceLock};

pub struct RopeTable {
    d: usize,
    half: usize,
    freqs: Vec<f32>,
    cos: Vec<f32>, // [pos * half + i]
    sin: Vec<f32>,
    max_pos: usize,
}

impl RopeTable {
    fn new(base: f32, d: usize) -> Self {
        let half = d / 2;
        let mut freqs = Vec::with_capacity(half);
        for i in 0..half {
            freqs.push(base.powf(-2.0 * i as f32 / d as f32));
        }
        Self { d, half, freqs, cos: Vec::new(), sin: Vec::new(), max_pos: 0 }
    }

    /// Make positions 0..max_pos (exclusive) available.
    fn ensure(&mut self, max_pos: usize) {
        if self.max_pos >= max_pos {
            return;
        }
        let new_max = max_pos.next_power_of_two().max(64);
        self.cos.resize(new_max * self.half, 0.0);
        self.sin.resize(new_max * self.half, 0.0);
        for pos in self.max_pos..new_max {
            let row = pos * self.half;
            let pf = pos as f32;
            for i in 0..self.half {
                let (s, c) = (self.freqs[i] * pf).sin_cos();
                self.cos[row + i] = c;
                self.sin[row + i] = s;
            }
        }
        self.max_pos = new_max;
    }

    pub fn head_dim(&self) -> usize {
        self.d
    }

    pub fn cos_sin(&self, pos: usize) -> (&[f32], &[f32]) {
        let row = pos * self.half;
        (&self.cos[row..row + self.half], &self.sin[row..row + self.half])
    }
}

pub struct RopeCache {
    tables: HashMap<(u32, usize), RopeTable>,
}

impl RopeCache {
    /// Returns the table for (base, d) with positions 0..max_pos available.
    pub fn table(&mut self, base: f32, d: usize, max_pos: usize) -> &RopeTable {
        let key = (base.to_bits(), d);
        let t = self.tables.entry(key).or_insert_with(|| RopeTable::new(base, d));
        t.ensure(max_pos);
        t
    }
}

pub fn cache() -> MutexGuard<'static, RopeCache> {
    static CACHE: OnceLock<Mutex<RopeCache>> = OnceLock::new();
    CACHE
        .get_or_init(|| Mutex::new(RopeCache { tables: HashMap::new() }))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

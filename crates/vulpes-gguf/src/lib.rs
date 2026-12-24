//! GGUF v3 reader/writer.
//!
//! Writer: F32/F16 tensors, llama architecture metadata, gpt2 byte-level BPE
//! tokenizer. Output loads in llama.cpp (and therefore in Minerva) as a normal
//! llama model.
//!
//! Reader: F32, F16, BF16 and legacy block quants (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0).
//! K-quants are rejected with an explicit error.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use vulpes_nn::LlamaConfig;
use vulpes_tokenizer::Tokenizer;

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF"
pub const GGUF_VERSION: u32 = 3;
pub const ALIGNMENT: usize = 32;

#[derive(Clone, Debug)]
pub enum MetaValue {
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    ArrStr(Vec<String>),
    ArrI32(Vec<i32>),
    ArrU32(Vec<u32>),
    ArrF32(Vec<f32>),
    U64(u64),
}

#[derive(Clone, Debug)]
pub struct GgufTensor {
    pub name: String,
    /// ggml dims: ne[0] first.
    pub dims: Vec<usize>,
    /// ggml type id (0 F32, 1 F16, 2 Q4_0, 12 Q4_K, ...).
    pub ty: u32,
    pub data: Vec<f32>,
}

pub fn ggml_type_name(ty: u32) -> &'static str {
    match ty {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        30 => "BF16",
        _ => "?",
    }
}

pub struct Gguf {
    pub meta: HashMap<String, MetaValue>,
    pub tensors: Vec<GgufTensor>,
}

pub struct OutTensor {
    pub name: String,
    /// Our (row-major) shape: [out, in] for linear weights.
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
    /// Norm tensors stay F32: llama.cpp's fused ops do not accept F16 norms.
    pub keep_f32: bool,
}

impl Gguf {
    pub fn meta_str(&self, key: &str) -> Option<&str> {
        match self.meta.get(key) {
            Some(MetaValue::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn meta_u32(&self, key: &str) -> Option<u32> {
        match self.meta.get(key) {
            Some(MetaValue::U32(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn meta_f32(&self, key: &str) -> Option<f32> {
        match self.meta.get(key) {
            Some(MetaValue::F32(v)) => Some(*v),
            _ => None,
        }
    }

    /// Tensor map with our shape convention (dims reversed: ggml [in, out] -> [out, in]).
    pub fn tensor_map(&self) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        let mut m = HashMap::new();
        for t in &self.tensors {
            let mut shape = t.dims.clone();
            shape.reverse();
            m.insert(t.name.clone(), (shape, t.data.clone()));
        }
        m
    }

    /// Same as `tensor_map` but moves tensor data instead of cloning it
    /// (halves peak RAM when loading a teacher or a GGUF model for inference).
    pub fn into_tensor_map(self) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        let mut m = HashMap::with_capacity(self.tensors.len());
        for t in self.tensors {
            let mut shape = t.dims;
            shape.reverse();
            m.insert(t.name, (shape, t.data));
        }
        m
    }

    pub fn config(&self) -> Result<LlamaConfig, String> {
        let arch = self.meta_str("general.architecture").unwrap_or("llama");
        if arch != "llama" {
            return Err(format!("architecture '{}' is not supported (llama only)", arch));
        }
        let g = |k: &str| -> Result<usize, String> {
            self.meta_u32(k).map(|v| v as usize).ok_or_else(|| format!("missing metadata {}", k))
        };
        let vocab = self
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .map(|t| t.dims[1])
            .ok_or_else(|| "missing token_embd.weight".to_string())?;
        let tie = !self.tensors.iter().any(|t| t.name == "output.weight");
        Ok(LlamaConfig {
            vocab_size: vocab,
            dim: g("llama.embedding_length")?,
            n_layers: g("llama.block_count")?,
            n_heads: g("llama.attention.head_count")?,
            n_kv_heads: self.meta_u32("llama.attention.head_count_kv").unwrap_or(0) as usize,
            ffn_dim: g("llama.feed_forward_length")?,
            ctx_len: self.meta_u32("llama.context_length").unwrap_or(2048) as usize,
            rope_base: self.meta_f32("llama.rope.freq_base").unwrap_or(10_000.0),
            rms_eps: self.meta_f32("llama.attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            tie_embeddings: tie,
        })
    }
}

// ---------------------------------------------------------------------------
// reader
// ---------------------------------------------------------------------------

/// Streaming GGUF cursor over a file: the file is never loaded whole, so a 2 GB
/// quantized teacher needs no extra 2 GB buffer before dequantization.
struct Cur {
    f: File,
    pos: u64,
}

impl Cur {
    fn new(f: File) -> Self {
        Self { f, pos: 0 }
    }
    fn take(&mut self, n: usize) -> io::Result<Vec<u8>> {
        let mut v = vec![0u8; n];
        self.f.read_exact(&mut v)?;
        self.pos += n as u64;
        Ok(v)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> io::Result<u16> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32(&mut self) -> io::Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> io::Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn i8(&mut self) -> io::Result<i8> {
        Ok(self.u8()? as i8)
    }
    fn i16(&mut self) -> io::Result<i16> {
        Ok(self.u16()? as i16)
    }
    fn i32(&mut self) -> io::Result<i32> {
        Ok(self.u32()? as i32)
    }
    fn i64(&mut self) -> io::Result<i64> {
        Ok(self.u64()? as i64)
    }
    fn f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }
    fn f64(&mut self) -> io::Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }
    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()? as usize;
        let b = self.take(n)?;
        Ok(String::from_utf8_lossy(&b).into_owned())
    }
}

fn read_value(c: &mut Cur, ty: u32) -> io::Result<MetaValue> {
    Ok(match ty {
        0 => MetaValue::U32(c.u8()? as u32),
        1 => MetaValue::I32(c.i8()? as i32),
        2 => MetaValue::U32(c.u16()? as u32),
        3 => MetaValue::I32(c.i16()? as i32),
        4 => MetaValue::U32(c.u32()?),
        5 => MetaValue::I32(c.i32()?),
        6 => MetaValue::F32(c.f32()?),
        7 => MetaValue::Bool(c.u8()? != 0),
        8 => MetaValue::Str(c.string()?),
        9 => {
            let ety = c.u32()?;
            let n = c.u64()? as usize;
            match ety {
                8 => {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        v.push(c.string()?);
                    }
                    MetaValue::ArrStr(v)
                }
                4 => {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        v.push(c.u32()?);
                    }
                    MetaValue::ArrU32(v)
                }
                5 => {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        v.push(c.i32()?);
                    }
                    MetaValue::ArrI32(v)
                }
                6 => {
                    let mut v = Vec::with_capacity(n);
                    for _ in 0..n {
                        v.push(c.f32()?);
                    }
                    MetaValue::ArrF32(v)
                }
                _ => {
                    let mut skip = MetaValue::U32(0);
                    for _ in 0..n {
                        skip = read_value(c, ety)?;
                    }
                    skip
                }
            }
        }
        10 => MetaValue::U64(c.u64()?),
        11 => MetaValue::U64(c.i64()? as u64),
        12 => MetaValue::F32(c.f64()? as f32),
        _ => return Err(io::Error::new(io::ErrorKind::InvalidData, format!("gguf: kv type {}", ty))),
    })
}

/// Packed byte size of `numel` values of ggml type `ty`.
fn packed_size(numel: usize, ty: u32) -> io::Result<usize> {
    Ok(match ty {
        0 => numel * 4,
        1 | 30 => numel * 2,
        2 => numel / 32 * 18,
        3 => numel / 32 * 20,
        6 => numel / 32 * 22,
        7 => numel / 32 * 24,
        8 => numel / 32 * 34,
        10 => numel / 256 * 84,
        11 => numel / 256 * 110,
        12 => numel / 256 * 144,
        13 => numel / 256 * 176,
        14 => numel / 256 * 210,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("gguf: tensor type {} not supported", other),
            ))
        }
    })
}

pub fn read_gguf(path: &Path) -> io::Result<Gguf> {
    let mut c = Cur::new(File::open(path)?);
    if c.u32()? != GGUF_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "not a GGUF file"));
    }
    let version = c.u32()?;
    if version < 2 || version > 3 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, format!("unsupported GGUF version {}", version)));
    }
    let n_tensors = c.u64()? as usize;
    let n_kv = c.u64()? as usize;
    let mut meta = HashMap::new();
    for _ in 0..n_kv {
        let key = c.string()?;
        let ty = c.u32()?;
        let val = read_value(&mut c, ty)?;
        meta.insert(key, val);
    }
    let alignment = match meta.get("general.alignment") {
        Some(MetaValue::U32(v)) => *v as u64,
        _ => ALIGNMENT as u64,
    };
    struct Info {
        name: String,
        dims: Vec<usize>,
        ty: u32,
        offset: u64,
    }
    let mut infos = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = c.string()?;
        let nd = c.u32()? as usize;
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(c.u64()? as usize);
        }
        let ty = c.u32()?;
        let offset = c.u64()?;
        infos.push(Info { name, dims, ty, offset });
    }
    let data_start = (c.pos + alignment - 1) / alignment * alignment;
    let mut tensors = Vec::with_capacity(n_tensors);
    for info in infos {
        let numel: usize = info.dims.iter().product();
        let nbytes = packed_size(numel, info.ty)?;
        // Read only this tensor's packed bytes, then dequantize into f32.
        c.f.seek(SeekFrom::Start(data_start + info.offset))?;
        let mut raw = vec![0u8; nbytes];
        c.f.read_exact(&mut raw)?;
        let data = dequant(&raw, 0, numel, info.ty)?;
        tensors.push(GgufTensor { name: info.name, dims: info.dims, ty: info.ty, data });
    }
    Ok(Gguf { meta, tensors })
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16: mant * 2^-24. Normalize into an f32 exponent.
            let mut e = 127i32 - 15 + 1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x80_0000) >> (1 - e);
        return sign | (m >> 13) as u16;
    }
    sign | ((e as u16) << 10) | (mant >> 13) as u16
}

fn rd_u16(b: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([b[p], b[p + 1]])
}

fn dequant(b: &[u8], base: usize, numel: usize, ty: u32) -> io::Result<Vec<f32>> {
    let need = |n: usize| -> io::Result<()> {
        if base + n > b.len() {
            Err(io::Error::new(io::ErrorKind::UnexpectedEof, "gguf: tensor data out of range"))
        } else {
            Ok(())
        }
    };
    match ty {
        0 => {
            need(numel * 4)?;
            let mut v = Vec::with_capacity(numel);
            for i in 0..numel {
                let p = base + i * 4;
                v.push(f32::from_bits(u32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]])));
            }
            Ok(v)
        }
        1 => {
            need(numel * 2)?;
            Ok((0..numel).map(|i| f16_to_f32(rd_u16(b, base + i * 2))).collect())
        }
        30 => {
            need(numel * 2)?;
            Ok((0..numel)
                .map(|i| f32::from_bits((rd_u16(b, base + i * 2) as u32) << 16))
                .collect())
        }
        2 | 3 | 6 | 7 | 8 => {
            let (block_bytes, block_vals) = match ty {
                2 => (18, 32),
                3 => (20, 32),
                6 => (22, 32),
                7 => (24, 32),
                _ => (34, 32),
            };
            if numel % block_vals != 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "gguf: quant numel not block aligned"));
            }
            let nblocks = numel / block_vals;
            need(nblocks * block_bytes)?;
            let mut out = Vec::with_capacity(numel);
            for bi in 0..nblocks {
                let p = base + bi * block_bytes;
                match ty {
                    2 => {
                        let d = f16_to_f32(rd_u16(b, p));
                        let qs = &b[p + 2..p + 18];
                        for j in 0..16 {
                            out.push(d * ((qs[j] & 0xf) as i32 - 8) as f32);
                        }
                        for j in 0..16 {
                            out.push(d * ((qs[j] >> 4) as i32 - 8) as f32);
                        }
                    }
                    3 => {
                        let d = f16_to_f32(rd_u16(b, p));
                        let m = f16_to_f32(rd_u16(b, p + 2));
                        let qs = &b[p + 4..p + 20];
                        for j in 0..16 {
                            out.push(d * (qs[j] & 0xf) as f32 + m);
                        }
                        for j in 0..16 {
                            out.push(d * (qs[j] >> 4) as f32 + m);
                        }
                    }
                    6 | 7 => {
                        let has_m = ty == 7;
                        let d = f16_to_f32(rd_u16(b, p));
                        let m = if has_m { f16_to_f32(rd_u16(b, p + 2)) } else { 0.0 };
                        let qh_off = p + if has_m { 4 } else { 2 };
                        let qh = u32::from_le_bytes([b[qh_off], b[qh_off + 1], b[qh_off + 2], b[qh_off + 3]]);
                        let qs = &b[qh_off + 4..qh_off + 20];
                        for j in 0..16 {
                            let h = ((qh >> j) & 1) << 4;
                            let q = ((qs[j] & 0xf) as u32 | h) as f32;
                            out.push(d * (q - if has_m { 0.0 } else { 16.0 }) + m);
                        }
                        for j in 0..16 {
                            let h = ((qh >> (j + 16)) & 1) << 4;
                            let q = ((qs[j] >> 4) as u32 | h) as f32;
                            out.push(d * (q - if has_m { 0.0 } else { 16.0 }) + m);
                        }
                    }
                    _ => {
                        let d = f16_to_f32(rd_u16(b, p));
                        for j in 0..32 {
                            out.push(d * (b[p + 2 + j] as i8) as f32);
                        }
                    }
                }
            }
            Ok(out)
        }
        10 | 11 | 12 | 13 | 14 => {
            if numel % 256 != 0 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "gguf: K-quant numel not multiple of 256"));
            }
            let block_bytes = match ty {
                10 => 84,
                11 => 110,
                12 => 144,
                13 => 176,
                _ => 210,
            };
            let nblocks = numel / 256;
            need(nblocks * block_bytes)?;
            let mut out = Vec::with_capacity(numel);
            for bi in 0..nblocks {
                let p = base + bi * block_bytes;
                match ty {
                    10 => dequant_q2_k(b, p, &mut out),
                    11 => dequant_q3_k(b, p, &mut out),
                    12 => dequant_q4_k(b, p, &mut out),
                    13 => dequant_q5_k(b, p, &mut out),
                    _ => dequant_q6_k(b, p, &mut out),
                }
            }
            Ok(out)
        }
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("gguf: tensor type {} not supported (F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K..Q6_K)", other),
        )),
    }
}

// ---- K-quants (QK_K = 256), ported from ggml-quants.c ----------------------

fn dequant_q2_k(b: &[u8], p: usize, out: &mut Vec<f32>) {
    let d = f16_to_f32(rd_u16(b, p + 80));
    let dmin = f16_to_f32(rd_u16(b, p + 82));
    let scales = &b[p..p + 16];
    let qs = &b[p + 16..p + 80];
    let mut is = 0usize;
    for n in (0..256).step_by(128) {
        let q = &qs[(n / 128) * 32..(n / 128) * 32 + 32];
        let mut shift = 0u32;
        for _ in 0..4 {
            let sc = scales[is];
            is += 1;
            let dl = d * (sc & 0xf) as f32;
            let ml = dmin * (sc >> 4) as f32;
            for l in 0..16 {
                out.push(dl * ((q[l] >> shift) & 3) as f32 - ml);
            }
            let sc = scales[is];
            is += 1;
            let dl = d * (sc & 0xf) as f32;
            let ml = dmin * (sc >> 4) as f32;
            for l in 0..16 {
                out.push(dl * ((q[l + 16] >> shift) & 3) as f32 - ml);
            }
            shift += 2;
        }
    }
}

fn dequant_q3_k(b: &[u8], p: usize, out: &mut Vec<f32>) {
    let d_all = f16_to_f32(rd_u16(b, p + 108));
    // block_q3_K layout: hmask[32], qs[64], scales[12], d (f16)
    let hm = &b[p..p + 32];
    let qs = &b[p + 32..p + 96];
    let sraw = &b[p + 96..p + 108];
    let mut aux = [0u32; 4];
    for k in 0..3 {
        aux[k] = u32::from_le_bytes([sraw[k * 4], sraw[k * 4 + 1], sraw[k * 4 + 2], sraw[k * 4 + 3]]);
    }
    let kmask1 = 0x0303_0303u32;
    let kmask2 = 0x0f0f_0f0fu32;
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    let mut scales = [0i8; 16];
    for k in 0..4 {
        let bytes = aux[k].to_le_bytes();
        for j in 0..4 {
            scales[k * 4 + j] = bytes[j] as i8;
        }
    }
    let mut is = 0usize;
    let mut m: u8 = 1;
    for n in (0..256).step_by(128) {
        let q = &qs[(n / 128) * 32..(n / 128) * 32 + 32];
        let mut shift = 0u32;
        for _ in 0..4 {
            let dl = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let v = ((q[l] >> shift) & 3) as i32 - if hm[l] & m != 0 { 0 } else { 4 };
                out.push(dl * v as f32);
            }
            let dl = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let v = ((q[l + 16] >> shift) & 3) as i32 - if hm[l + 16] & m != 0 { 0 } else { 4 };
                out.push(dl * v as f32);
            }
            shift += 2;
            m <<= 1;
        }
    }
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xf) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

fn dequant_q4_k(b: &[u8], p: usize, out: &mut Vec<f32>) {
    let d = f16_to_f32(rd_u16(b, p));
    let dmin = f16_to_f32(rd_u16(b, p + 2));
    let scales = &b[p + 4..p + 16];
    let qs = &b[p + 16..p + 144];
    let mut is = 0usize;
    for j in (0..256).step_by(64) {
        let q = &qs[(j / 64) * 32..(j / 64) * 32 + 32];
        let (sc, m) = get_scale_min_k4(is, scales);
        let d1 = d * sc as f32;
        let m1 = dmin * m as f32;
        let (sc, m) = get_scale_min_k4(is + 1, scales);
        let d2 = d * sc as f32;
        let m2 = dmin * m as f32;
        for l in 0..32 {
            out.push(d1 * (q[l] & 0xf) as f32 - m1);
        }
        for l in 0..32 {
            out.push(d2 * (q[l] >> 4) as f32 - m2);
        }
        is += 2;
    }
}

fn dequant_q5_k(b: &[u8], p: usize, out: &mut Vec<f32>) {
    let d = f16_to_f32(rd_u16(b, p));
    let dmin = f16_to_f32(rd_u16(b, p + 2));
    let scales = &b[p + 4..p + 16];
    let qh = &b[p + 16..p + 48];
    let ql = &b[p + 48..p + 176];
    let mut is = 0usize;
    let mut u1: u8 = 1;
    let mut u2: u8 = 2;
    for j in (0..256).step_by(64) {
        let q = &ql[(j / 64) * 32..(j / 64) * 32 + 32];
        let (sc, m) = get_scale_min_k4(is, scales);
        let d1 = d * sc as f32;
        let m1 = dmin * m as f32;
        let (sc, m) = get_scale_min_k4(is + 1, scales);
        let d2 = d * sc as f32;
        let m2 = dmin * m as f32;
        for l in 0..32 {
            let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
            out.push(d1 * ((q[l] & 0xf) + hi) as f32 - m1);
        }
        for l in 0..32 {
            let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
            out.push(d2 * ((q[l] >> 4) + hi) as f32 - m2);
        }
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

fn dequant_q6_k(b: &[u8], p: usize, out: &mut Vec<f32>) {
    let ql = &b[p..p + 128];
    let qh = &b[p + 128..p + 192];
    let scales = &b[p + 192..p + 208];
    let d = f16_to_f32(rd_u16(b, p + 208));
    for n in (0..256).step_by(128) {
        let g = n / 128;
        let ql = &ql[g * 64..g * 64 + 64];
        let qh = &qh[g * 32..g * 32 + 32];
        let sc = &scales[g * 8..g * 8 + 8];
        for l in 0..32 {
            let v = ((ql[l] & 0xf) | (((qh[l] >> 0) & 3) << 4)) as i32 - 32;
            out.push(d * sc[l / 16] as i8 as f32 * v as f32);
        }
        for l in 0..32 {
            let v = ((ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
            out.push(d * sc[2 + l / 16] as i8 as f32 * v as f32);
        }
        for l in 0..32 {
            let v = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
            out.push(d * sc[4 + l / 16] as i8 as f32 * v as f32);
        }
        for l in 0..32 {
            let v = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
            out.push(d * sc[6 + l / 16] as i8 as f32 * v as f32);
        }
    }
}

// ---------------------------------------------------------------------------
// writer
// ---------------------------------------------------------------------------

/// Output quantization for exported GGUF tensors.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Quant {
    F32,
    F16,
    Q8_0,
    Q4_0,
    Q4_K,
    Q6_K,
}

impl Quant {
    pub fn from_name(s: &str) -> Option<Quant> {
        match s.to_ascii_lowercase().as_str() {
            "f32" | "fp32" => Some(Quant::F32),
            "f16" | "fp16" => Some(Quant::F16),
            "q8_0" | "q8" => Some(Quant::Q8_0),
            "q4_0" | "q4" => Some(Quant::Q4_0),
            "q4_k" | "q4_k_s" => Some(Quant::Q4_K),
            "q6_k" => Some(Quant::Q6_K),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Quant::F32 => "F32",
            Quant::F16 => "F16",
            Quant::Q8_0 => "Q8_0",
            Quant::Q4_0 => "Q4_0",
            Quant::Q4_K => "Q4_K",
            Quant::Q6_K => "Q6_K",
        }
    }

    /// GGUF general.file_type value.
    pub fn file_type(self) -> u32 {
        match self {
            Quant::F32 => 0,
            Quant::F16 => 1,
            Quant::Q4_0 => 2,
            Quant::Q8_0 => 7,
            Quant::Q4_K => 15, // MOSTLY_Q4_K_M family
            Quant::Q6_K => 18, // MOSTLY_Q6_K
        }
    }
}

fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_str(v: &mut Vec<u8>, s: &str) {
    put_u64(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}

fn put_kv(out: &mut Vec<u8>, key: &str, val: &MetaValue) {
    put_str(out, key);
    match val {
        MetaValue::U32(x) => {
            put_u32(out, 4);
            put_u32(out, *x);
        }
        MetaValue::I32(x) => {
            put_u32(out, 5);
            put_u32(out, *x as u32);
        }
        MetaValue::F32(x) => {
            put_u32(out, 6);
            put_u32(out, x.to_bits());
        }
        MetaValue::Bool(x) => {
            put_u32(out, 7);
            out.push(*x as u8);
        }
        MetaValue::Str(s) => {
            put_u32(out, 8);
            put_str(out, s);
        }
        MetaValue::ArrStr(a) => {
            put_u32(out, 9);
            put_u32(out, 8);
            put_u64(out, a.len() as u64);
            for s in a {
                put_str(out, s);
            }
        }
        MetaValue::ArrI32(a) => {
            put_u32(out, 9);
            put_u32(out, 5);
            put_u64(out, a.len() as u64);
            for x in a {
                put_u32(out, *x as u32);
            }
        }
        MetaValue::ArrU32(a) => {
            put_u32(out, 9);
            put_u32(out, 4);
            put_u64(out, a.len() as u64);
            for x in a {
                put_u32(out, *x);
            }
        }
        MetaValue::ArrF32(a) => {
            put_u32(out, 9);
            put_u32(out, 6);
            put_u64(out, a.len() as u64);
            for x in a {
                put_u32(out, x.to_bits());
            }
        }
        MetaValue::U64(x) => {
            put_u32(out, 10);
            put_u64(out, *x);
        }
    }
}

pub fn write_gguf(
    path: &Path,
    meta: &[(String, MetaValue)],
    tensors: &[OutTensor],
    quant: Quant,
) -> io::Result<()> {
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            fs::create_dir_all(dir)?;
        }
    }
    let mut header: Vec<u8> = Vec::new();
    put_u32(&mut header, GGUF_MAGIC);
    put_u32(&mut header, GGUF_VERSION);
    put_u64(&mut header, tensors.len() as u64);
    put_u64(&mut header, meta.len() as u64);
    for (k, v) in meta {
        put_kv(&mut header, k, v);
    }

    // Tensor infos with aligned offsets. Per-tensor type: norms and unaligned
    // rows stay F32/F16; the rest get the requested quantization.
    let mut offset = 0usize;
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut types = Vec::with_capacity(tensors.len());
    for t in tensors {
        let n: usize = t.shape.iter().product();
        let row = *t.shape.last().unwrap_or(&0);
        let is_legacy = matches!(quant, Quant::Q8_0 | Quant::Q4_0);
        let is_k = matches!(quant, Quant::Q4_K | Quant::Q6_K);
        let quantizable = !t.keep_f32
            && ((is_legacy && row % 32 == 0) || (is_k && row % 256 == 0));
        let ty = match quant {
            Quant::F32 => 0u32,
            Quant::F16 => {
                if t.keep_f32 {
                    0
                } else {
                    1
                }
            }
            Quant::Q8_0 | Quant::Q4_0 | Quant::Q4_K | Quant::Q6_K => {
                if t.keep_f32 {
                    0
                } else if quantizable {
                    match quant {
                        Quant::Q8_0 => 8,
                        Quant::Q4_0 => 2,
                        Quant::Q4_K => 12,
                        _ => 14,
                    }
                } else {
                    1
                }
            }
        };
        types.push(ty);
        let bytes = if ty == 1 {
            n * 2
        } else if ty == 0 {
            n * 4
        } else if ty == 8 {
            n / 32 * 34
        } else if ty == 2 {
            n / 32 * 18
        } else if ty == 12 {
            n / 256 * 144
        } else {
            n / 256 * 210
        };
        offsets.push(offset);
        offset += bytes;
        offset = (offset + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;

        put_str(&mut header, &t.name);
        put_u32(&mut header, t.shape.len() as u32);
        // ggml order: ne[0] is the innermost (last in row-major).
        for d in t.shape.iter().rev() {
            put_u64(&mut header, *d as u64);
        }
        put_u32(&mut header, ty);
        put_u64(&mut header, offsets[offsets.len() - 1] as u64);
    }

    let pad = (ALIGNMENT - header.len() % ALIGNMENT) % ALIGNMENT;
    header.extend(std::iter::repeat(0u8).take(pad));

    let mut file = fs::File::create(path)?;
    use std::io::Write;
    file.write_all(&header)?;

    for (ti, t) in tensors.iter().enumerate() {
        let ty = types[ti];
        let buf: Vec<u8> = match ty {
            0 => t.data.iter().flat_map(|v| v.to_bits().to_le_bytes()).collect(),
            1 => t.data.iter().flat_map(|v| f32_to_f16(*v).to_le_bytes()).collect(),
            8 => quantize_q8_0(&t.data),
            2 => quantize_q4_0(&t.data),
            12 => quantize_q4_k(&t.data),
            _ => quantize_q6_k(&t.data),
        };
        file.write_all(&buf)?;
        let written = offsets[ti] + buf.len();
        let padded = (written + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
        let pad = padded - written;
        if pad > 0 {
            file.write_all(&vec![0u8; pad])?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// llama.cpp metadata builders
// ---------------------------------------------------------------------------

/// GPT-2 byte -> printable unicode char, the mapping llama.cpp expects for
/// `tokenizer.ggml.model = "gpt2"`.
pub fn byte_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut n = 0u32;
    for b in 0u32..256 {
        let keep = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        table[b as usize] = if keep {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
    }
    table
}

pub fn token_to_string(table: &[char; 256], bytes: &[u8]) -> String {
    bytes.iter().map(|b| table[*b as usize]).collect()
}

/// Q8_0: blocks of 32 values, f16 scale + 32 i8 quants (d = amax / 127).
pub fn quantize_q8_0(data: &[f32]) -> Vec<u8> {
    assert_eq!(data.len() % 32, 0);
    let mut out = Vec::with_capacity(data.len() / 32 * 34);
    for chunk in data.chunks(32) {
        let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in chunk {
            let q = (v * id).round().clamp(-127.0, 127.0) as i8;
            out.push(q as u8);
        }
    }
    out
}

/// Q4_0: blocks of 32 values, f16 scale + 16 packed nibble bytes.
/// Value = (nibble - 8) * d; low nibble holds elements 0..16, high nibble 16..32.
pub fn quantize_q4_0(data: &[f32]) -> Vec<u8> {
    assert_eq!(data.len() % 32, 0);
    let mut out = Vec::with_capacity(data.len() / 32 * 18);
    for chunk in data.chunks(32) {
        let amax = chunk.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 7.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let mut q = [0u8; 32];
        for (i, &v) in chunk.iter().enumerate() {
            q[i] = ((v * id).round() + 8.0).clamp(0.0, 15.0) as u8;
        }
        for j in 0..16 {
            out.push(q[j] | (q[j + 16] << 4));
        }
    }
    out
}

/// Q4_K: super-blocks of 256 values, 8 sub-blocks of 32.
/// Block: d (f16), dmin (f16), scales+min (12 bytes, 6-bit each), qs (128 bytes).
/// Value = d*sc_j*q - dmin*min_j, q in 0..15; low nibbles of a byte pair hold the
/// even sub-block, high nibbles the odd one.
pub fn quantize_q4_k(data: &[f32]) -> Vec<u8> {
    assert_eq!(data.len() % 256, 0);
    let mut out = Vec::with_capacity(data.len() / 256 * 144);
    for blk in data.chunks(256) {
        let mut rel_s = [0.0f32; 8];
        let mut rel_m = [0.0f32; 8];
        for j in 0..8 {
            let x = &blk[j * 32..(j + 1) * 32];
            let mut mn = f32::INFINITY;
            let mut mx = f32::NEG_INFINITY;
            for &v in x {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
            if mn > 0.0 {
                mn = 0.0;
            }
            rel_s[j] = ((mx - mn) / 15.0).max(0.0);
            rel_m[j] = (-mn).max(0.0);
        }
        let max_s = rel_s.iter().cloned().fold(0.0f32, f32::max);
        let max_m = rel_m.iter().cloned().fold(0.0f32, f32::max);
        // Round the block scales through f16 first: q is computed against the stored values.
        let d = f16_to_f32(f32_to_f16(max_s / 63.0));
        let dmin = f16_to_f32(f32_to_f16(max_m / 63.0));
        let mut sc6 = [0u8; 8];
        let mut m6 = [0u8; 8];
        for j in 0..8 {
            sc6[j] = if d > 0.0 { (rel_s[j] / d).round().clamp(0.0, 63.0) as u8 } else { 0 };
            m6[j] = if dmin > 0.0 { (rel_m[j] / dmin).round().clamp(0.0, 63.0) as u8 } else { 0 };
        }
        let mut qs = [0u8; 128];
        for j in 0..8 {
            let deff = d * sc6[j] as f32;
            let meff = dmin * m6[j] as f32;
            let inv = if deff > 0.0 { 1.0 / deff } else { 0.0 };
            let k = j / 2;
            let x = &blk[j * 32..(j + 1) * 32];
            for l in 0..32 {
                let q = ((x[l] + meff) * inv).round().clamp(0.0, 15.0) as u8;
                if j % 2 == 0 {
                    qs[k * 32 + l] = (qs[k * 32 + l] & 0xf0) | q;
                } else {
                    qs[k * 32 + l] = (qs[k * 32 + l] & 0x0f) | (q << 4);
                }
            }
        }
        // Pack 6-bit scales/mins in the get_scale_min_k4 layout.
        let mut packed = [0u8; 12];
        for j in 0..4 {
            packed[j] = (sc6[j] & 63) | ((sc6[j + 4] >> 4) << 6);
            packed[j + 4] = (m6[j] & 63) | ((m6[j + 4] >> 4) << 6);
        }
        for j in 4..8 {
            packed[j + 4] = (sc6[j] & 0xf) | ((m6[j] & 0xf) << 4);
        }
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(dmin).to_le_bytes());
        out.extend_from_slice(&packed);
        out.extend_from_slice(&qs);
    }
    out
}

/// Q6_K: super-blocks of 256 values, 16 sub-blocks of 16.
/// Block: ql (128 bytes), qh (64 bytes), scales (16 x i8), d (f16).
/// Value = d*sc_j*(q - 32), stored 6-bit unsigned u = q + 32 in 0..63.
pub fn quantize_q6_k(data: &[f32]) -> Vec<u8> {
    assert_eq!(data.len() % 256, 0);
    let mut out = Vec::with_capacity(data.len() / 256 * 210);
    for blk in data.chunks(256) {
        let mut rel = [0.0f32; 16];
        for j in 0..16 {
            let x = &blk[j * 16..(j + 1) * 16];
            let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            rel[j] = amax / 31.0;
        }
        let max_rel = rel.iter().cloned().fold(0.0f32, f32::max);
        let d = f16_to_f32(f32_to_f16(max_rel / 127.0));
        let mut sc = [0i8; 16];
        for j in 0..16 {
            sc[j] = if d > 0.0 { (rel[j] / d).round().clamp(0.0, 127.0) as i8 } else { 0 };
        }
        let mut q = [0i8; 256];
        for j in 0..16 {
            let s = d * sc[j] as f32;
            let inv = if s != 0.0 { 1.0 / s } else { 0.0 };
            for l in 0..16 {
                q[j * 16 + l] = (blk[j * 16 + l] * inv).round().clamp(-32.0, 31.0) as i8;
            }
        }
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for g in 0..2 {
            for l in 0..32 {
                let v1 = (q[g * 128 + l] as i32 + 32) as u8;
                let v2 = (q[g * 128 + 32 + l] as i32 + 32) as u8;
                let v3 = (q[g * 128 + 64 + l] as i32 + 32) as u8;
                let v4 = (q[g * 128 + 96 + l] as i32 + 32) as u8;
                ql[g * 64 + l] = (v1 & 0xf) | ((v3 & 0xf) << 4);
                ql[g * 64 + 32 + l] = (v2 & 0xf) | ((v4 & 0xf) << 4);
                qh[g * 32 + l] = ((v1 >> 4) & 3)
                    | (((v2 >> 4) & 3) << 2)
                    | (((v3 >> 4) & 3) << 4)
                    | (((v4 >> 4) & 3) << 6);
            }
        }
        out.extend_from_slice(&ql);
        out.extend_from_slice(&qh);
        for j in 0..16 {
            out.push(sc[j] as u8);
        }
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    }
    out
}

pub fn llama_meta(cfg: &LlamaConfig, tok: &Tokenizer, name: &str, file_type: u32) -> Vec<(String, MetaValue)> {
    let table = byte_to_unicode();
    let tokens: Vec<String> = tok.tokens.iter().map(|t| token_to_string(&table, t)).collect();
    // gpt2 byte-level BPE: llama.cpp expects NORMAL for mapped byte chars and
    // CONTROL for specials. BYTE (6) is reserved for SPM-style "<0xXX>" tokens.
    let mut types = Vec::with_capacity(tok.tokens.len());
    for i in 0..tok.tokens.len() {
        if tok.specials.iter().any(|(_, id)| *id as usize == i) {
            types.push(3); // CONTROL
        } else {
            types.push(1); // NORMAL
        }
    }
    let merges: Vec<String> = tok
        .merges
        .iter()
        .map(|(a, b)| {
            format!(
                "{} {}",
                token_to_string(&table, &tok.tokens[*a as usize]),
                token_to_string(&table, &tok.tokens[*b as usize])
            )
        })
        .collect();

    let m: Vec<(String, MetaValue)> = vec![
        ("general.architecture".into(), MetaValue::Str("llama".into())),
        ("general.name".into(), MetaValue::Str(name.to_string())),
        ("general.file_type".into(), MetaValue::U32(file_type)),
        ("llama.context_length".into(), MetaValue::U32(cfg.ctx_len as u32)),
        ("llama.embedding_length".into(), MetaValue::U32(cfg.dim as u32)),
        ("llama.block_count".into(), MetaValue::U32(cfg.n_layers as u32)),
        ("llama.feed_forward_length".into(), MetaValue::U32(cfg.ffn_dim as u32)),
        ("llama.attention.head_count".into(), MetaValue::U32(cfg.n_heads as u32)),
        ("llama.attention.head_count_kv".into(), MetaValue::U32(cfg.n_kv_heads as u32)),
        ("llama.attention.layer_norm_rms_epsilon".into(), MetaValue::F32(cfg.rms_eps)),
        ("llama.rope.dimension_count".into(), MetaValue::U32(cfg.head_dim() as u32)),
        ("llama.rope.freq_base".into(), MetaValue::F32(cfg.rope_base)),
        ("llama.vocab_size".into(), MetaValue::U32(cfg.vocab_size as u32)),
        ("tokenizer.ggml.model".into(), MetaValue::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), MetaValue::Str("gpt-2".into())),
        ("tokenizer.ggml.tokens".into(), MetaValue::ArrStr(tokens)),
        ("tokenizer.ggml.token_type".into(), MetaValue::ArrI32(types)),
        ("tokenizer.ggml.merges".into(), MetaValue::ArrStr(merges)),
        ("tokenizer.ggml.bos_token_id".into(), MetaValue::U32(tok.bos)),
        ("tokenizer.ggml.eos_token_id".into(), MetaValue::U32(tok.eos)),
        ("tokenizer.ggml.padding_token_id".into(), MetaValue::U32(tok.pad)),
        ("tokenizer.ggml.add_bos_token".into(), MetaValue::Bool(false)),
        ("tokenizer.ggml.add_eos_token".into(), MetaValue::Bool(false)),
        (
            "tokenizer.chat_template".into(),
            MetaValue::Str(
                "{% for m in messages %}{{ '<|' + m['role'] + '|>' + m['content'] }}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}".into(),
            ),
        ),
    ];
    m
}

/// Build GGUF tensors from a checkpoint model.
///
/// VULPES applies RoPE to half-split pairs (i, i + head_dim/2); llama.cpp's
/// LLaMA graph uses GGML_ROPE_TYPE_NORMAL (adjacent pairs (2i, 2i+1)). The Q/K
/// projection output rows are therefore permuted per head on export (and
/// un-permuted when VULPES reads a GGUF back), which makes the same weights
/// work in llama.cpp / wllama.
pub fn model_tensors(ctx: &vulpes_core::Ctx, model: &vulpes_nn::Llama) -> Vec<OutTensor> {
    let hd = model.cfg.head_dim();
    model
        .param_list()
        .into_iter()
        .map(|(name, id)| {
            let t = ctx.data(id);
            let mut data = t.data.clone();
            if (name.ends_with(".attn_q.weight") || name.ends_with(".attn_k.weight")) && t.ndim() == 2 {
                let out = t.shape[0];
                let cols = t.shape[1];
                let half = hd / 2;
                let old = data.clone();
                for head in 0..out / hd {
                    for j in 0..hd {
                        let src_local = if j % 2 == 0 { j / 2 } else { half + j / 2 };
                        let src = (head * hd + src_local) * cols;
                        let dst = (head * hd + j) * cols;
                        data[dst..dst + cols].copy_from_slice(&old[src..src + cols]);
                    }
                }
            }
            OutTensor {
                keep_f32: t.ndim() == 1,
                name,
                shape: t.shape.clone(),
                data,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn k_quant_roundtrip_quality() {
        // Deterministic pseudo-random weights in the typical transformer range.
        let mut st = 123456789u32;
        let mut next = || {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            ((st >> 8) as f32 / 16777216.0 - 0.5) * 0.06
        };
        let data: Vec<f32> = (0..256 * 8).map(|_| next()).collect();
        let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();

        let q4 = quantize_q4_k(&data);
        assert_eq!(q4.len(), data.len() / 256 * 144);
        let d4 = dequant(&q4, 0, data.len(), 12).unwrap();
        let rel4 = (data.iter().zip(d4.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / data.len() as f32).sqrt() / rms(&data);
        assert!(rel4 < 0.12, "Q4_K relative rmse too high: {}", rel4);

        let q6 = quantize_q6_k(&data);
        assert_eq!(q6.len(), data.len() / 256 * 210);
        let d6 = dequant(&q6, 0, data.len(), 14).unwrap();
        let rel6 = (data.iter().zip(d6.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / data.len() as f32).sqrt() / rms(&data);
        assert!(rel6 < 0.04, "Q6_K relative rmse too high: {}", rel6);
    }

    /// One real Q5_K block produced by llama-quantize (gguf Python package reference).
    #[test]
    fn q5k_block_matches_ggml() {
        let hex = "fd022512b8fff6feb668f1f4bbf24efac4e597554a03f6a9bf60588b998d89ac04e05cb2fc95d5e55819380cacb1ee96a6c312b358500fe6f30ef52e75aae3bc3cf90905a6b6e0d46e28a39f9956377039c9d7591fe6710f07aff21b382ca02ab3057aa247d348d1268d75af2c6791f58f2806ab7c8a6006300d738fd0c4501a5e8c78f35a5fa383a19286cf1311ab7321d616c081a33f0dcc6381405abd152eda3e7ef847193038f9ffcc0da32d111f";
        let b = unhex(hex);
        assert_eq!(b.len(), 176);
        let mut out = Vec::new();
        dequant_q5_k(&b, 0, &mut out);
        assert_eq!(out.len(), 256);
        let want = [-0.0251827f32, 0.0080123, 0.0054588, 0.0080123, -0.0200758, 0.0003519, -0.0022016, 0.0156727];
        eprintln!("got {:?}", &out[..8]);
        for (i, w) in want.iter().enumerate() {
            assert!((out[i] - w).abs() < 5e-4, "i={} got {} want {}", i, out[i], w);
        }
    }
}

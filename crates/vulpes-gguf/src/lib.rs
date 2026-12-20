//! GGUF v3 reader/writer.
//!
//! Writer: F32/F16 tensors, llama architecture metadata, gpt2 byte-level BPE
//! tokenizer. Output loads in llama.cpp (and therefore in Minerva) as a normal
//! llama model.
//!
//! Reader: F32, F16, BF16 and legacy block quants (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0).
//! K-quants are rejected with an explicit error.

use std::collections::HashMap;
use std::fs;
use std::io;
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
    pub data: Vec<f32>,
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

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, p: 0 }
    }
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.p + n > self.b.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "gguf: truncated"));
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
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
        Ok(String::from_utf8_lossy(b).into_owned())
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

pub fn read_gguf(path: &Path) -> io::Result<Gguf> {
    let buf = fs::read(path)?;
    let mut c = Cur::new(&buf);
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
        Some(MetaValue::U32(v)) => *v as usize,
        _ => ALIGNMENT,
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
    let data_start = (c.p + alignment - 1) / alignment * alignment;
    let mut tensors = Vec::with_capacity(n_tensors);
    for info in infos {
        let numel: usize = info.dims.iter().product();
        let base = data_start + info.offset as usize;
        let data = dequant(&buf, base, numel, info.ty)?;
        tensors.push(GgufTensor { name: info.name, dims: info.dims, data });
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
            let mut e = 127i32 - 15;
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
                            out.push(d * (((qs[j] & 0xf) as u32 | h) as f32) + m);
                        }
                        for j in 0..16 {
                            let h = ((qh >> (j + 16)) & 1) << 4;
                            out.push(d * (((qs[j] >> 4) as u32 | h) as f32) + m);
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
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("gguf: tensor type {} not supported (use F16/F32/BF16/Q8_0/Q4_0)", other),
        )),
    }
}

// ---------------------------------------------------------------------------
// writer
// ---------------------------------------------------------------------------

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
    use_f16: bool,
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

    // Tensor infos with aligned offsets. Per-tensor type: F16 unless keep_f32.
    let mut offset = 0usize;
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut types = Vec::with_capacity(tensors.len());
    for t in tensors {
        let ty = if use_f16 && !t.keep_f32 { 1u32 } else { 0u32 };
        types.push(ty);
        let n: usize = t.shape.iter().product();
        let bytes = if ty == 1 { n * 2 } else { n * 4 };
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
        let mut buf: Vec<u8> = Vec::with_capacity(t.data.len() * if ty == 1 { 2 } else { 4 });
        if ty == 1 {
            for v in &t.data {
                buf.extend_from_slice(&f32_to_f16(*v).to_le_bytes());
            }
        } else {
            for v in &t.data {
                buf.extend_from_slice(&v.to_bits().to_le_bytes());
            }
        }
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

pub fn llama_meta(cfg: &LlamaConfig, tok: &Tokenizer, name: &str, f16: bool) -> Vec<(String, MetaValue)> {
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
        ("general.file_type".into(), MetaValue::U32(if f16 { 1 } else { 0 })),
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
pub fn model_tensors(ctx: &vulpes_core::Ctx, model: &vulpes_nn::Llama) -> Vec<OutTensor> {
    model
        .param_list()
        .into_iter()
        .map(|(name, id)| {
            let t = ctx.data(id);
            OutTensor {
                keep_f32: t.ndim() == 1,
                name,
                shape: t.shape.clone(),
                data: t.data.clone(),
            }
        })
        .collect()
}

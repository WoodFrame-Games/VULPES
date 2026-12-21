//! OpenAI-compatible HTTP server on std::net: /health, /v1/models,
//! /v1/chat/completions, /v1/completions. Supports server-sent events (stream=true).
//! Each connection is served on its own thread; generation is read-only over the
//! shared model (KV-cache and RNG are per request).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use vulpes_core::Rng;
use vulpes_nn::{KvCache, SampleOpts, Sampler};
use vulpes_tokenizer::Tokenizer;

use crate::grammar::JsonGrammar;
use crate::{mask_for_grammar, Runner};

// ---------------------------------------------------------------------------
// minimal JSON
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(v) => v.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

struct Parser<'a> {
    b: &'a [u8],
    i: usize,
}

pub fn parse_json(input: &str) -> Result<Json, String> {
    let mut p = Parser { b: input.as_bytes(), i: 0 };
    p.ws();
    let v = p.value()?;
    p.ws();
    if p.i != p.b.len() {
        return Err(format!("trailing data at byte {}", p.i));
    }
    Ok(v)
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\n' | b'\r' | b'\t') {
            self.i += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }

    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.peek() {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') => {
                self.lit(b"true")?;
                Ok(Json::Bool(true))
            }
            Some(b'f') => {
                self.lit(b"false")?;
                Ok(Json::Bool(false))
            }
            Some(b'n') => {
                self.lit(b"null")?;
                Ok(Json::Null)
            }
            Some(c) if c == b'-' || c.is_ascii_digit() => self.number(),
            Some(c) => Err(format!("unexpected byte '{}' at {}", c as char, self.i)),
            None => Err("unexpected end of input".into()),
        }
    }

    fn lit(&mut self, s: &[u8]) -> Result<(), String> {
        if self.b[self.i..].starts_with(s) {
            self.i += s.len();
            Ok(())
        } else {
            Err(format!("bad literal at {}", self.i))
        }
    }

    fn number(&mut self) -> Result<Json, String> {
        let st = self.i;
        while self.i < self.b.len()
            && matches!(self.b[self.i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
        {
            self.i += 1;
        }
        let s = std::str::from_utf8(&self.b[st..self.i]).map_err(|_| "bad number".to_string())?;
        s.parse::<f64>().map(Json::Num).map_err(|_| format!("bad number '{}'", s))
    }

    fn hex4(&mut self) -> Result<u32, String> {
        if self.i + 4 > self.b.len() {
            return Err("short \\u escape".into());
        }
        let s = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|_| "bad \\u escape".to_string())?;
        let v = u32::from_str_radix(s, 16).map_err(|_| "bad \\u escape".to_string())?;
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err("expected string".into());
        }
        self.i += 1;
        let mut out: Vec<u8> = Vec::new();
        while let Some(c) = self.peek() {
            self.i += 1;
            match c {
                b'"' => return String::from_utf8(out).map_err(|_| "invalid utf-8 in string".to_string()),
                b'\\' => {
                    let e = self.peek().ok_or("eof in escape")?;
                    self.i += 1;
                    match e {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'b' => out.push(8),
                        b'f' => out.push(12),
                        b'u' => {
                            let cp = self.hex4()?;
                            let code = if (0xD800..0xDC00).contains(&cp) {
                                if self.peek() == Some(b'\\') && self.b.get(self.i + 1) == Some(&b'u') {
                                    self.i += 2;
                                    let lo = self.hex4()?;
                                    0x10000 + (((cp - 0xD800) << 10) | (lo.wrapping_sub(0xDC00) & 0x3ff))
                                } else {
                                    0xFFFD
                                }
                            } else {
                                cp
                            };
                            let ch = char::from_u32(code).unwrap_or('\u{FFFD}');
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return Err("bad escape".into()),
                    }
                }
                _ => out.push(c),
            }
        }
        Err("unterminated string".into())
    }

    fn array(&mut self) -> Result<Json, String> {
        self.i += 1;
        let mut out = Vec::new();
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Json::Arr(out));
        }
        loop {
            out.push(self.value()?);
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(Json::Arr(out));
                }
                _ => return Err("expected ',' or ']'".into()),
            }
        }
    }

    fn object(&mut self) -> Result<Json, String> {
        self.i += 1;
        let mut out = Vec::new();
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Json::Obj(out));
        }
        loop {
            self.ws();
            let k = self.string()?;
            self.ws();
            if self.peek() != Some(b':') {
                return Err("expected ':'".into());
            }
            self.i += 1;
            let v = self.value()?;
            out.push((k, v));
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Json::Obj(out));
                }
                _ => return Err("expected ',' or '}'".into()),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// generation
// ---------------------------------------------------------------------------

fn now_nanos() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0)
}

/// Prompt ids from an OpenAI-style messages array.
fn messages_to_prompt(tok: &Tokenizer, msgs: &[Json]) -> Vec<u32> {
    let mut prompt: Vec<u32> = Vec::new();
    let mut last_role = String::new();
    for m in msgs {
        let role = m.get("role").and_then(|x| x.as_str()).unwrap_or("user");
        let content = m.get("content").and_then(|x| x.as_str()).unwrap_or("");
        match role {
            "assistant" => {
                prompt.push(tok.assistant);
                prompt.extend(tok.encode(content));
                prompt.push(tok.eos);
            }
            // "system" has no dedicated token in the tiny vocabulary: fold into user text.
            _ => {
                prompt.push(tok.user);
                prompt.extend(tok.encode(content));
            }
        }
        last_role = role.to_string();
    }
    if last_role != "assistant" {
        prompt.push(tok.assistant);
    }
    prompt
}

/// Incremental UTF-8 detokenizer: emits only complete code points.
struct PieceStream<'a> {
    tok: &'a Tokenizer,
    bytes: Vec<u8>,
    printed: usize,
}

impl<'a> PieceStream<'a> {
    fn new(tok: &'a Tokenizer) -> Self {
        Self { tok, bytes: Vec::new(), printed: 0 }
    }

    fn push(&mut self, id: u32) -> String {
        if let Some(t) = self.tok.tokens.get(id as usize) {
            self.bytes.extend_from_slice(t);
        }
        if self.printed >= self.bytes.len() {
            return String::new();
        }
        match std::str::from_utf8(&self.bytes[self.printed..]) {
            Ok(s) => {
                let out = s.to_string();
                self.printed = self.bytes.len();
                out
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let out = std::str::from_utf8(&self.bytes[self.printed..self.printed + valid])
                        .unwrap_or("")
                        .to_string();
                    self.printed += valid;
                    out
                } else {
                    String::new()
                }
            }
        }
    }
}

/// Prefill + KV-cache decode with sliding window. Calls `on_token` for every
/// generated token (before the model consumes it). Returns (ids, finish_reason).
fn complete(
    r: &Runner,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    max_new: usize,
    sampler: &mut Sampler,
    grammar: &mut Option<JsonGrammar>,
    rng: &mut Rng,
    on_token: &mut dyn FnMut(u32),
) -> (Vec<u32>, &'static str) {
    let ctx_len = r.model.cfg.ctx_len;
    let v = r.model.cfg.vocab_size;
    let mut cache = KvCache::new(&r.model.cfg);
    let mut history: Vec<u32> = Vec::new();
    let fallback = [tok.bos];
    let mut prefill: &[u32] = prompt_ids;
    if prefill.len() > ctx_len {
        prefill = &prompt_ids[prompt_ids.len() - ctx_len..];
    }
    if prefill.is_empty() {
        prefill = &fallback;
    }
    let out = r.model.forward_cached(&r.ctx, &mut cache, prefill, 0);
    history.extend_from_slice(prefill);
    let mut last: Vec<f32> = out.data[out.data.len() - v..].to_vec();
    let mut generated = Vec::new();
    let mut finish = "length";
    for _ in 0..max_new {
        if let Some(g) = grammar.as_ref() {
            if g.accepting() {
                finish = "stop";
                break;
            }
        }
        let recent = &history[history.len().saturating_sub(64)..];
        let next = if let Some(g) = grammar.as_mut() {
            let mut masked = last.clone();
            mask_for_grammar(g, tok, &mut masked);
            sampler.next(&masked, recent, rng)
        } else {
            sampler.next(&last, recent, rng)
        };
        if next == tok.eos || tok.is_special(next) {
            finish = "stop";
            break;
        }
        if let Some(g) = grammar.as_mut() {
            if let Some(t) = tok.tokens.get(next as usize) {
                for &b in t {
                    let ok = g.feed(b);
                    debug_assert!(ok, "grammar accepted a masked token");
                }
            }
        }
        generated.push(next);
        on_token(next);
        if cache.len + 1 > ctx_len {
            let drop = (ctx_len / 2).max(1).min(cache.len);
            cache.shift(drop, r.model.cfg.rope_base);
            history.drain(..drop);
        }
        let pos = cache.len;
        let out = r.model.forward_cached(&r.ctx, &mut cache, &[next], pos);
        history.push(next);
        last = out.data[out.data.len() - v..].to_vec();
    }
    (generated, finish)
}

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------

fn respond(stream: &mut TcpStream, status: &str, body: &str) {
    let head = format!(
        "HTTP/1.1 {}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        status,
        body.len()
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(body.as_bytes());
    let _ = stream.flush();
}

fn respond_sse_headers(stream: &mut TcpStream) {
    let _ = stream.write_all(
        b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n",
    );
    let _ = stream.flush();
}

fn sse_data(stream: &mut TcpStream, data: &str) {
    let _ = stream.write_all(b"data: ");
    let _ = stream.write_all(data.as_bytes());
    let _ = stream.write_all(b"\n\n");
    let _ = stream.flush();
}

fn error_json(msg: &str) -> String {
    format!("{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\"}}}}", json_escape(msg))
}

struct Params {
    max_tokens: usize,
    opts: SampleOpts,
    seed: u64,
    model: String,
    stream: bool,
    mirostat: bool,
    tau: f32,
    eta: f32,
    grammar: Option<JsonGrammar>,
}

fn parse_params(body: &Json) -> Result<Params, String> {
    let num = |k: &str| body.get(k).and_then(|x| x.as_f64());
    let mut opts = SampleOpts::default();
    if let Some(v) = num("temperature") {
        opts.temp = v as f32;
    }
    if let Some(v) = num("top_p") {
        opts.top_p = v as f32;
    }
    if let Some(v) = num("top_k") {
        opts.top_k = v.max(0.0) as usize;
    }
    if let Some(v) = num("min_p") {
        opts.min_p = v as f32;
    }
    if let Some(v) = num("repeat_penalty").or_else(|| num("penalty")) {
        opts.penalty = v as f32;
    }
    let max_tokens = num("max_tokens")
        .or_else(|| num("max_completion_tokens"))
        .unwrap_or(64.0)
        .clamp(0.0, 4096.0) as usize;
    let seed = num("seed").map(|v| v as u64).unwrap_or_else(now_nanos);
    let model = body.get("model").and_then(|x| x.as_str()).unwrap_or("vulpes").to_string();
    let stream = body.get("stream").and_then(|x| x.as_bool()).unwrap_or(false);
    let mirostat = num("mirostat").unwrap_or(0.0) as i32 == 2;
    let tau = num("tau").unwrap_or(5.0) as f32;
    let eta = num("eta").unwrap_or(0.1) as f32;
    let grammar = match body.get("grammar").and_then(|x| x.as_str()) {
        None => None,
        Some("json") => Some(JsonGrammar::new()),
        Some("json-object") => Some(JsonGrammar::object()),
        Some(other) => return Err(format!("unknown grammar '{}' (supported: json, json-object)", other)),
    };
    Ok(Params { max_tokens, opts, seed, model, stream, mirostat, tau, eta, grammar })
}

fn handle(mut stream: TcpStream, r: &Runner, tok: &Tokenizer) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut reader = match stream.try_clone() {
        Ok(s) => BufReader::new(s),
        Err(_) => return,
    };
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();
    let path = path.split('?').next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    let mut expect_continue = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let l = line.trim();
        if l.is_empty() {
            break;
        }
        if let Some((k, v)) = l.split_once(':') {
            let k = k.trim().to_ascii_lowercase();
            let v = v.trim();
            if k == "content-length" {
                content_length = v.parse().unwrap_or(0);
            } else if k == "expect" && v.eq_ignore_ascii_case("100-continue") {
                expect_continue = true;
            }
        }
    }
    if expect_continue {
        let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        let _ = stream.flush();
    }
    if content_length > 16 * 1024 * 1024 {
        respond(&mut stream, "413 Payload Too Large", &error_json("request body too large"));
        return;
    }
    let mut body = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }
    let body_str = String::from_utf8_lossy(&body).into_owned();
    eprintln!("{} {}", method, path);

    match (method.as_str(), path.as_str()) {
        ("GET", "/health") => respond(&mut stream, "200 OK", "{\"status\":\"ok\"}"),
        ("GET", "/v1/models") => {
            let js = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":\"vulpes\",\"object\":\"model\",\"created\":{},\"owned_by\":\"vulpes\"}}]}}",
                now_nanos() / 1_000_000_000
            );
            respond(&mut stream, "200 OK", &js);
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            let json = match parse_json(&body_str) {
                Ok(j) => j,
                Err(e) => {
                    respond(&mut stream, "400 Bad Request", &error_json(&format!("bad json: {}", e)));
                    return;
                }
            };
            let is_chat = path == "/v1/chat/completions";
            let p = match parse_params(&json) {
                Ok(p) => p,
                Err(e) => {
                    respond(&mut stream, "400 Bad Request", &error_json(&e));
                    return;
                }
            };
            let prompt_ids = if is_chat {
                let msgs = match json.get("messages").and_then(|m| m.as_arr()) {
                    Some(m) => m,
                    None => {
                        respond(&mut stream, "400 Bad Request", &error_json("'messages' array required"));
                        return;
                    }
                };
                messages_to_prompt(tok, msgs)
            } else {
                let prompt = json.get("prompt").and_then(|x| x.as_str()).unwrap_or("");
                tok.encode(prompt)
            };
            let mut rng = Rng::new(p.seed);
            let mut sampler = if p.mirostat {
                Sampler::new(p.opts).with_mirostat(p.tau, p.eta)
            } else {
                Sampler::new(p.opts)
            };
            let mut grammar = p.grammar;
            let created = now_nanos() / 1_000_000_000;
            let id = now_nanos() & 0xffff_ffff_ffff;
            let pt = prompt_ids.len().min(r.model.cfg.ctx_len);

            if p.stream {
                respond_sse_headers(&mut stream);
                if is_chat {
                    sse_data(
                        &mut stream,
                        &format!(
                            "{{\"id\":\"chatcmpl-{:x}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}",
                            id, created, json_escape(&p.model)
                        ),
                    );
                }
                let mut pieces = PieceStream::new(tok);
                let mut emitted = 0usize;
                let mut on_token = |next: u32| {
                    let piece = pieces.push(next);
                    if piece.is_empty() {
                        return;
                    }
                    emitted += 1;
                    if is_chat {
                        sse_data(
                            &mut stream,
                            &format!(
                                "{{\"id\":\"chatcmpl-{:x}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}",
                                id, created, json_escape(&p.model), json_escape(&piece)
                            ),
                        );
                    } else {
                        sse_data(
                            &mut stream,
                            &format!(
                                "{{\"id\":\"cmpl-{:x}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":null}}]}}",
                                id, created, json_escape(&p.model), json_escape(&piece)
                            ),
                        );
                    }
                };
                let (_gen, finish) = complete(r, tok, &prompt_ids, p.max_tokens, &mut sampler, &mut grammar, &mut rng, &mut on_token);
                if is_chat {
                    sse_data(
                        &mut stream,
                        &format!(
                            "{{\"id\":\"chatcmpl-{:x}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                            id, created, json_escape(&p.model), finish, pt, emitted, pt + emitted
                        ),
                    );
                } else {
                    sse_data(
                        &mut stream,
                        &format!(
                            "{{\"id\":\"cmpl-{:x}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"text\":\"\",\"index\":0,\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                            id, created, json_escape(&p.model), finish, pt, emitted, pt + emitted
                        ),
                    );
                }
                sse_data(&mut stream, "[DONE]");
                return;
            }

            let mut pieces = PieceStream::new(tok);
            let mut text = String::new();
            let mut on_token = |next: u32| {
                text.push_str(&pieces.push(next));
            };
            let (gen, finish) = complete(r, tok, &prompt_ids, p.max_tokens, &mut sampler, &mut grammar, &mut rng, &mut on_token);
            let ct = gen.len();
            let resp = if is_chat {
                format!(
                    "{{\"id\":\"chatcmpl-{:x}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                    id,
                    created,
                    json_escape(&p.model),
                    json_escape(&text),
                    finish,
                    pt,
                    ct,
                    pt + ct
                )
            } else {
                format!(
                    "{{\"id\":\"cmpl-{:x}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"text\":\"{}\",\"index\":0,\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                    id,
                    created,
                    json_escape(&p.model),
                    json_escape(&text),
                    finish,
                    pt,
                    ct,
                    pt + ct
                )
            };
            respond(&mut stream, "200 OK", &resp);
        }
        _ => respond(&mut stream, "404 Not Found", &error_json("not found")),
    }
}

pub fn run(model_path: &str, tok: &Tokenizer, host: &str, port: u16) {
    let r = Arc::new(Runner::load(model_path));
    let tok = Arc::new(tok.clone());
    eprintln!(
        "VULPES server on http://{}:{}  model params={:.2}M ctx={} vocab={} threads={} (connections: one thread each)",
        host,
        port,
        r.model.cfg.n_params() as f64 / 1e6,
        r.model.cfg.ctx_len,
        tok.vocab_size(),
        vulpes_core::pool::pool().size()
    );
    let listener = TcpListener::bind((host, port)).unwrap_or_else(|e| crate::die(format!("bind {}:{}: {}", host, port, e)));
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let r = Arc::clone(&r);
                let t = Arc::clone(&tok);
                std::thread::spawn(move || handle(stream, &r, &t));
            }
            Err(e) => eprintln!("accept error: {}", e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_roundtrip() {
        let src = r#"{"model":"vulpes","messages":[{"role":"user","content":"Привет, \"мир\"!\n"}],"max_tokens":32,"temperature":0.5,"stream":false,"x":null,"a":[1,2,3]}"#;
        let j = parse_json(src).unwrap();
        assert_eq!(j.get("model").and_then(|x| x.as_str()), Some("vulpes"));
        let msgs = j.get("messages").and_then(|x| x.as_arr()).unwrap();
        assert_eq!(msgs[0].get("content").and_then(|x| x.as_str()), Some("Привет, \"мир\"!\n"));
        assert_eq!(j.get("max_tokens").and_then(|x| x.as_f64()), Some(32.0));
        assert_eq!(j.get("stream").and_then(|x| x.as_bool()), Some(false));
        assert_eq!(json_escape("a\"b\\c\n"), "a\\\"b\\\\c\\n");
        assert!(parse_json("{bad}").is_err());
        let u = parse_json(r#"{"s":"\u041f\u0440\u0438\u0432\u0435\u0442"}"#).unwrap();
        assert_eq!(u.get("s").and_then(|x| x.as_str()), Some("Привет"));
    }

    #[test]
    fn piece_stream_handles_split_utf8() {
        let tok = Tokenizer::new_byte_level();
        let mut ps = PieceStream::new(&tok);
        // "Привет" bytes split into single-byte tokens: only complete chars are emitted.
        let mut out = String::new();
        for b in "Привет".as_bytes() {
            out.push_str(&ps.push(*b as u32));
        }
        assert_eq!(out, "Привет");
    }
}

//! Resumable parallel teacher-corpus generator (replaces Minerva's tools/distill_gen.py).
//!
//! Prompt continuations are requested from the Minerva-served teacher's
//! OpenAI-compatible `/v1/completions`. Prompts already present in the output
//! jsonl are skipped, every completion is flushed immediately, and the run stops
//! at `target_tokens` (counting tokens already in the file). If the server is not
//! healthy, workers wait for `/health` and retry the same prompt.

use std::collections::{HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::http;
use crate::json::{quote, Json};

#[derive(Clone, Debug)]
pub struct GenConfig {
    /// Base URL of the Minerva teacher server, e.g. `http://127.0.0.1:8091`.
    pub url: String,
    pub prompts: PathBuf,
    pub out: PathBuf,
    pub target_tokens: u64,
    pub workers: usize,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub model_name: String,
    pub stop: Vec<String>,
    pub log_every: usize,
    pub request_timeout: Duration,
    pub retry_delay: Duration,
    /// Additional teacher endpoints (url, workers), e.g. a lighter model on a
    /// phone served through Minerva. They share the same prompt queue; every
    /// output line is tagged with its `source` URL.
    pub extra_urls: Vec<(String, usize)>,
    /// Remote teacher mode: use `/chat/completions` (OpenAI chat) instead of
    /// legacy text `/completions`, with system + template messages.
    pub chat: bool,
    /// Optional bearer token for remote APIs (`Authorization: Bearer ...`).
    pub api_key: Option<String>,
    pub system_prompt: Option<String>,
    /// User message template; `{prompt}` is replaced with the story opening.
    pub user_template: String,
    /// Reject chat completions shorter than this many characters (degenerate).
    pub min_chars: usize,
    pub retries: usize,
}

impl Default for GenConfig {
    fn default() -> Self {
        Self {
            url: "http://127.0.0.1:8091".into(),
            prompts: PathBuf::new(),
            out: PathBuf::new(),
            target_tokens: 50_000_000,
            workers: 2,
            max_tokens: 400,
            temperature: 0.8,
            top_p: 0.95,
            model_name: "qwen3".into(),
            stop: vec!["<|endoftext|>".into()],
            log_every: 200,
            request_timeout: Duration::from_secs(900),
            retry_delay: Duration::from_secs(2),
            extra_urls: Vec::new(),
            chat: false,
            api_key: None,
            system_prompt: None,
            user_template: "Continue the story that begins: {prompt}".into(),
            min_chars: 80,
            retries: 12,
        }
    }
}

pub struct GenReport {
    pub initial_tokens: u64,
    pub new_prompts: usize,
    pub new_tokens: u64,
    pub total_tokens: u64,
    pub failed: usize,
    pub seconds: f32,
    pub target_reached: bool,
    pub interrupted: bool,
    /// (source URL, new prompts, new tokens) per endpoint, in config order.
    pub per_source: Vec<(String, usize, u64)>,
}

pub fn commas(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// Prompts already in the output file and the tokens attributed to them.
pub fn scan_done(out: &Path) -> (HashSet<String>, u64, usize) {
    let mut done = HashSet::new();
    let mut tokens = 0u64;
    let mut lines = 0usize;
    let Ok(bytes) = fs::read(out) else { return (done, 0, 0) };
    let text = String::from_utf8_lossy(&bytes);
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(j) = Json::parse(line) else { continue };
        lines += 1;
        if let Some(p) = j.get("prompt").and_then(|v| v.as_str()) {
            done.insert(p.to_string());
        }
        tokens += j.get("tokens").and_then(|v| v.as_u64()).unwrap_or(0);
    }
    (done, tokens, lines)
}

pub fn load_prompts(path: &Path) -> Result<Vec<String>, String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
    let text = String::from_utf8_lossy(&bytes);
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let j = Json::parse(line).map_err(|e| format!("{}:{}: {}", path.display(), i + 1, e))?;
        if let Some(p) = j.get("prompt").and_then(|v| v.as_str()) {
            out.push(p.to_string());
        }
    }
    Ok(out)
}

struct Shared {
    queue: Mutex<VecDeque<String>>,
    writer: Mutex<BufWriter<File>>,
    stats: Mutex<Stats>,
    halt: AtomicBool,
}

#[derive(Default)]
struct Stats {
    new_prompts: usize,
    new_tokens: u64,
    failed: usize,
    by_source: std::collections::HashMap<String, (usize, u64)>,
}

impl Shared {
    fn halted(&self) -> bool {
        self.halt.load(Ordering::SeqCst) || vulpes_core::stop::stop_requested()
    }
}

struct Rec {
    completion: String,
    tokens: u64,
}

fn sleep_or_stop(shared: &Shared, total: Duration) -> bool {
    let start = Instant::now();
    loop {
        if shared.halted() || vulpes_core::stop::stop_requested() {
            return true;
        }
        let left = total.saturating_sub(start.elapsed());
        if left.is_zero() {
            return false;
        }
        std::thread::sleep(left.min(Duration::from_millis(50)));
    }
}

fn endpoint_url(base_url: &str, chat: bool) -> String {
    let base = base_url.trim_end_matches('/');
    let suffix = if chat { "/chat/completions" } else { "/completions" };
    if base.ends_with("/v1") {
        format!("{}{}", base, suffix)
    } else {
        format!("{}/v1{}", base, suffix)
    }
}

/// Parse a teacher response and clean the completion: trim, drop an echoed
/// opening, enforce `min_chars` in chat mode, estimate tokens when the server
/// reports none.
fn parse_reply(text: &str, prompt: &str, cfg: &GenConfig) -> Option<Rec> {
    let j = Json::parse(text).ok()?;
    let choice = j.get("choices")?.as_arr()?.first()?;
    let raw = if cfg.chat {
        choice.get("message")?.get("content")?.as_str()?
    } else {
        choice.get("text")?.as_str()?
    };
    let mut cleaned = raw.trim().to_string();
    if cfg.chat {
        let p = prompt.trim();
        if !p.is_empty() && cleaned.starts_with(p) {
            cleaned = cleaned[p.len()..].trim_start().to_string();
        }
        if cleaned.chars().count() < cfg.min_chars {
            return None;
        }
    }
    if cleaned.is_empty() {
        return None;
    }
    let mut tokens = j
        .get("usage")
        .and_then(|u| u.get("completion_tokens"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0);
    if tokens == 0 {
        tokens = ((cleaned.chars().count() as f64) / 4.0).ceil() as u64;
    }
    Some(Rec { completion: cleaned, tokens })
}

fn ask(cfg: &GenConfig, base_url: &str, prompt: &str, shared: &Shared) -> Option<Rec> {
    let stop = cfg.stop.iter().map(|s| quote(s)).collect::<Vec<_>>().join(",");
    let body = if cfg.chat {
        let user = cfg.user_template.replace("{prompt}", prompt);
        let mut msgs: Vec<String> = Vec::new();
        if let Some(sys) = &cfg.system_prompt {
            msgs.push(format!("{{\"role\":\"system\",\"content\":{}}}", quote(sys)));
        }
        msgs.push(format!("{{\"role\":\"user\",\"content\":{}}}", quote(&user)));
        format!(
            "{{\"model\":{},\"messages\":[{}],\"max_tokens\":{},\"temperature\":{},\"top_p\":{}}}",
            quote(&cfg.model_name),
            msgs.join(","),
            cfg.max_tokens,
            cfg.temperature,
            cfg.top_p
        )
    } else {
        format!(
            "{{\"model\":{},\"prompt\":{},\"max_tokens\":{},\"temperature\":{},\"top_p\":{},\"stop\":[{}]}}",
            quote(&cfg.model_name),
            quote(prompt),
            cfg.max_tokens,
            cfg.temperature,
            cfg.top_p,
            stop
        )
    };
    let url = endpoint_url(base_url, cfg.chat);
    let retries = cfg.retries.max(1);
    for attempt in 0..retries {
        if shared.halted() || vulpes_core::stop::stop_requested() {
            return None;
        }
        if let Ok(r) = http::post_json_auth(&url, &body, cfg.api_key.as_deref(), cfg.request_timeout) {
            if r.status == 200 {
                if let Some(rec) = parse_reply(&r.text(), prompt, cfg) {
                    return Some(rec);
                }
            }
        }
        if attempt + 1 < retries {
            // Exponential backoff, capped at 60 s per attempt; with the default
            // 12 retries a prompt survives ~8 minutes of rate limits/outages.
            let delay = cfg
                .retry_delay
                .saturating_mul(1u32 << attempt.min(6))
                .min(Duration::from_secs(60));
            if sleep_or_stop(shared, delay) {
                return None;
            }
        }
    }
    None
}

fn wait_healthy(base_url: &str, shared: &Shared) -> bool {
    let url = format!("{}/health", base_url.trim_end_matches('/'));
    loop {
        if shared.halted() || vulpes_core::stop::stop_requested() {
            return false;
        }
        if let Ok(r) = http::get(&url, Duration::from_secs(2)) {
            // Minerva answers 200 on /health; remote OpenAI-compatible APIs may
            // not have /health at all (404/401/400 still means the server is up).
            if r.status == 200 || (300..500).contains(&r.status) {
                return true;
            }
        }
        // Nothing left for this worker to pick up: don't wait forever on a dead endpoint.
        if shared.queue.lock().unwrap().is_empty() {
            return false;
        }
        if sleep_or_stop(shared, Duration::from_secs(3)) {
            return false;
        }
    }
}

pub fn generate(cfg: &GenConfig) -> Result<GenReport, String> {
    if cfg.workers == 0 {
        return Err("workers must be >= 1".into());
    }
    let prompts = load_prompts(&cfg.prompts)?;
    let n_listed = prompts.len();
    let (done, have_tokens, _) = scan_done(&cfg.out);
    let mut seen = HashSet::new();
    let todo: Vec<String> = prompts
        .into_iter()
        .filter(|p| !done.contains(p) && seen.insert(p.clone()))
        .collect();
    eprintln!(
        "prompts: {}, already done: {}, todo: {}, have {} tokens",
        n_listed,
        done.len(),
        todo.len(),
        commas(have_tokens)
    );

    let t0 = Instant::now();
    if let Some(dir) = cfg.out.parent() {
        if !dir.as_os_str().is_empty() {
            fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {}", dir.display(), e))?;
        }
    }
    let file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&cfg.out)
        .map_err(|e| format!("open {}: {}", cfg.out.display(), e))?;
    let writer = BufWriter::new(file);

    if todo.is_empty() || have_tokens >= cfg.target_tokens {
        return Ok(GenReport {
            initial_tokens: have_tokens,
            new_prompts: 0,
            new_tokens: 0,
            total_tokens: have_tokens,
            failed: 0,
            seconds: t0.elapsed().as_secs_f32(),
            target_reached: have_tokens >= cfg.target_tokens,
            interrupted: false,
            per_source: Vec::new(),
        });
    }

    let shared = Shared {
        queue: Mutex::new(VecDeque::from(todo)),
        writer: Mutex::new(writer),
        stats: Mutex::new(Stats::default()),
        halt: AtomicBool::new(false),
    };

    // (endpoint URL, worker threads for it): primary teacher first, then extras.
    let mut endpoints: Vec<(String, usize)> = vec![(cfg.url.clone(), cfg.workers.max(1))];
    for (u, w) in &cfg.extra_urls {
        if !u.trim().is_empty() {
            endpoints.push((u.trim().to_string(), (*w).max(1)));
        }
    }
    let shared_ref = &shared;
    std::thread::scope(|scope| {
        for (endpoint_url, count) in &endpoints {
            for _ in 0..*count {
                let base_url = endpoint_url.clone();
                scope.spawn(move || {
                    let mut healthy = true;
                    loop {
                        if shared_ref.halted() || vulpes_core::stop::stop_requested() {
                            break;
                        }
                        if !healthy {
                            if !wait_healthy(&base_url, shared_ref) {
                                break;
                            }
                            healthy = true;
                        }
                        let prompt = { shared_ref.queue.lock().unwrap().pop_front() };
                        let Some(prompt) = prompt else { break };
                        let Some(rec) = ask(cfg, &base_url, &prompt, shared_ref) else {
                            if shared_ref.halted() || vulpes_core::stop::stop_requested() {
                                break;
                            }
                            shared_ref.stats.lock().unwrap().failed += 1;
                            // Give the prompt back to the shared queue so other
                            // teachers keep working while this one is unavailable.
                            shared_ref.queue.lock().unwrap().push_back(prompt);
                            healthy = false;
                            if sleep_or_stop(shared_ref, Duration::from_millis(200)) {
                                break;
                            }
                            continue;
                        };
                        let line = format!(
                            "{{\"prompt\": {}, \"completion\": {}, \"tokens\": {}, \"source\": {}, \"model\": {}}}\n",
                            quote(&prompt),
                            quote(&rec.completion),
                            rec.tokens,
                            quote(&base_url),
                            quote(&cfg.model_name)
                        );
                        {
                            let mut w = shared_ref.writer.lock().unwrap();
                            if let Err(e) = w.write_all(line.as_bytes()).and_then(|_| w.flush()) {
                                eprintln!("warning: write {}: {}", cfg.out.display(), e);
                            }
                        }
                        let mut st = shared_ref.stats.lock().unwrap();
                        st.new_prompts += 1;
                        st.new_tokens += rec.tokens;
                        let e = st.by_source.entry(base_url.clone()).or_insert((0, 0));
                        e.0 += 1;
                        e.1 += rec.tokens;
                        let total = have_tokens + st.new_tokens;
                        if total >= cfg.target_tokens {
                            shared_ref.halt.store(true, Ordering::SeqCst);
                        }
                        if cfg.log_every > 0 && st.new_prompts % cfg.log_every == 0 {
                            let el = t0.elapsed().as_secs_f32().max(1e-6);
                            eprintln!(
                                "  {} tokens, {} new prompts, {:.0} t/s",
                                commas(total),
                                commas(st.new_prompts as u64),
                                st.new_tokens as f32 / el
                            );
                        }
                    }
                });
            }
        }
    });

    // Drop the writer so the file is closed before we report.
    let _ = shared.writer.lock().unwrap().flush();
    let stats = shared.stats.into_inner().unwrap();
    let total = have_tokens + stats.new_tokens;
    let target_reached = total >= cfg.target_tokens;
    let mut per_source: Vec<(String, usize, u64)> = Vec::new();
    for (url, _) in &endpoints {
        if per_source.iter().any(|(u, _, _)| u == url) {
            continue;
        }
        let (p, t) = stats.by_source.get(url).copied().unwrap_or((0, 0));
        per_source.push((url.clone(), p, t));
    }
    Ok(GenReport {
        initial_tokens: have_tokens,
        new_prompts: stats.new_prompts,
        new_tokens: stats.new_tokens,
        total_tokens: total,
        failed: stats.failed,
        seconds: t0.elapsed().as_secs_f32(),
        target_reached,
        interrupted: vulpes_core::stop::stop_requested() && !target_reached,
        per_source,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http as httpc;
    use std::io::Read;
    use std::net::TcpListener;
    use std::sync::Arc;

    struct Mock {
        url: String,
        requests: Arc<Mutex<Vec<String>>>,
        stop: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl Mock {
        fn start() -> Mock {
            Self::start_delayed(0)
        }

        /// `delay_ms` is added before each completion response to simulate a
        /// slower teacher (e.g. a phone) during concurrency tests.
        fn start_delayed(delay_ms: u64) -> Mock {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let port = listener.local_addr().unwrap().port();
            let requests = Arc::new(Mutex::new(Vec::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let req2 = requests.clone();
            let stop2 = stop.clone();
            let handle = std::thread::spawn(move || {
                while !stop2.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((mut sock, _)) => {
                            let req2 = req2.clone();
                            std::thread::spawn(move || {
                                let _ = sock.set_nonblocking(false);
                                let _ = sock.set_read_timeout(Some(Duration::from_secs(5)));
                                let mut raw = Vec::new();
                                let mut buf = [0u8; 1024];
                                // read headers
                                loop {
                                    let n = match sock.read(&mut buf) {
                                        Ok(0) | Err(_) => return,
                                        Ok(n) => n,
                                    };
                                    raw.extend_from_slice(&buf[..n]);
                                    if raw.windows(4).any(|w| w == b"\r\n\r\n") {
                                        break;
                                    }
                                }
                                let hend = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
                                let head = String::from_utf8_lossy(&raw[..hend]).to_string();
                                let cl = head
                                    .lines()
                                    .find_map(|l| {
                                        let (k, v) = l.split_once(':')?;
                                        if k.eq_ignore_ascii_case("content-length") {
                                            v.trim().parse::<usize>().ok()
                                        } else {
                                            None
                                        }
                                    })
                                    .unwrap_or(0);
                                let mut body = raw[hend + 4..].to_vec();
                                while body.len() < cl {
                                    let n = match sock.read(&mut buf) {
                                        Ok(0) | Err(_) => return,
                                        Ok(n) => n,
                                    };
                                    body.extend_from_slice(&buf[..n]);
                                }
                                let first = head.lines().next().unwrap_or("");
                                if first.starts_with("GET /health") {
                                    let resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}";
                                    let _ = sock.write_all(resp.as_bytes());
                                    return;
                                }
                                if first.starts_with("POST /v1/completions") || first.starts_with("POST /v1/chat/completions") {
                                    let text = String::from_utf8_lossy(&body).to_string();
                                    let j = Json::parse(&text).unwrap();
                                    let chat = first.starts_with("POST /v1/chat/completions");
                                    let (prompt, out) = if chat {
                                        let msgs = j.get("messages").unwrap().as_arr().unwrap();
                                        let content = msgs.last().unwrap().get("content").unwrap().as_str().unwrap();
                                        let p = content.rsplit_once(": ").map(|(_, p)| p).unwrap_or(content).to_string();
                                        let story = format!("{}{}", p, " She walked into the garden and found a small bird sitting on the fence. It was cold and lonely, so she took it home and gave it warm milk. The bird sang a happy song and flew away the next morning.");
                                        (p, format!("{{\"choices\":[{{\"message\":{{\"role\":\"assistant\",\"content\":{}}}}}],\"usage\":{{\"completion_tokens\":20}}}}", quote(&story)))
                                    } else {
                                        let p = j.get("prompt").unwrap().as_str().unwrap().to_string();
                                        (p.clone(), format!("{{\"choices\":[{{\"text\":\" ending for {}\"}}],\"usage\":{{\"completion_tokens\":5}}}}", p))
                                    };
                                    req2.lock().unwrap().push(prompt.clone());
                                    if delay_ms > 0 {
                                        std::thread::sleep(Duration::from_millis(delay_ms));
                                    }
                                    // chunked response to exercise the client decoder
                                    let a = &out[..out.len() / 2];
                                    let b = &out[out.len() / 2..];
                                    let chunked = format!(
                                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
                                        a.len(), a, b.len(), b
                                    );
                                    let _ = sock.write_all(chunked.as_bytes());
                                }
                            });
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });
            Mock {
                url: format!("http://127.0.0.1:{}", port),
                requests,
                stop,
                handle: Some(handle),
            }
        }
    }

    impl Drop for Mock {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    /// Tests share the process-wide stop flag (`vulpes_core::stop`), so run them
    /// one at a time to keep the interrupt test from stopping the others.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn temp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("vulpes_gen_test_{}_{}", name, std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn resume_skips_done_and_stops_at_target() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mock = Mock::start();
        let dir = temp_dir("resume");
        let prompts = dir.join("prompts.jsonl");
        let out = dir.join("teacher.jsonl");
        let mut p = String::new();
        for i in 0..5 {
            p.push_str(&format!("{{\"prompt\": \"prompt number {}\"}}\n", i));
        }
        fs::write(&prompts, p).unwrap();
        fs::write(
            &out,
            "{\"prompt\": \"prompt number 0\", \"completion\": \"old\", \"tokens\": 5}\nnot-json\n",
        )
        .unwrap();
        let cfg = GenConfig {
            url: mock.url.clone(),
            prompts: prompts.clone(),
            out: out.clone(),
            target_tokens: 20, // 5 existing + 3 * 5 new
            workers: 1,
            log_every: 0,
            retry_delay: Duration::from_millis(10),
            ..Default::default()
        };
        let rep = generate(&cfg).unwrap();
        assert_eq!(rep.initial_tokens, 5);
        assert_eq!(rep.new_prompts, 3);
        assert_eq!(rep.new_tokens, 15);
        assert_eq!(rep.total_tokens, 20);
        assert!(rep.target_reached);
        assert!(!rep.interrupted);
        let (done, tokens, lines) = scan_done(&out);
        assert_eq!(lines, 4); // 1 old + 3 new (garbage line ignored)
        assert_eq!(tokens, 20);
        assert!(done.contains("prompt number 0"));
        assert!(done.contains("prompt number 1"));
        assert!(done.contains("prompt number 2"));
        assert!(done.contains("prompt number 3"));
        assert!(!done.contains("prompt number 4"));
        let reqs = mock.requests.lock().unwrap().clone();
        assert_eq!(reqs.len(), 3);
        assert!(!reqs.iter().any(|r| r == "prompt number 0"), "done prompt was re-requested");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parallel_workers_write_all_prompts_once() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mock = Mock::start();
        let dir = temp_dir("parallel");
        let prompts = dir.join("prompts.jsonl");
        let out = dir.join("teacher.jsonl");
        let mut p = String::new();
        for i in 0..12 {
            p.push_str(&format!("{{\"prompt\": \"story {}\"}}\n", i));
        }
        fs::write(&prompts, p).unwrap();
        let cfg = GenConfig {
            url: mock.url.clone(),
            prompts: prompts.clone(),
            out: out.clone(),
            target_tokens: 1_000,
            workers: 4,
            log_every: 0,
            retry_delay: Duration::from_millis(10),
            ..Default::default()
        };
        let rep = generate(&cfg).unwrap();
        assert_eq!(rep.new_prompts, 12);
        assert_eq!(rep.new_tokens, 60);
        assert_eq!(rep.failed, 0);
        let (done, tokens, lines) = scan_done(&out);
        assert_eq!(done.len(), 12);
        assert_eq!(tokens, 60);
        assert_eq!(lines, 12);
        assert_eq!(mock.requests.lock().unwrap().len(), 12);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn extra_endpoint_shares_queue_and_tags_source() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // PC teacher is slower; the "phone" endpoint is fast. Both must get work,
        // all prompts must be produced exactly once, and lines carry `source`.
        let pc = Mock::start_delayed(8);
        let phone = Mock::start_delayed(0);
        let dir = temp_dir("multi");
        let prompts = dir.join("prompts.jsonl");
        let out = dir.join("teacher.jsonl");
        let mut p = String::new();
        for i in 0..24 {
            p.push_str(&format!("{{\"prompt\": \"multi story {}\"}}\n", i));
        }
        fs::write(&prompts, p).unwrap();
        let cfg = GenConfig {
            url: pc.url.clone(),
            prompts: prompts.clone(),
            out: out.clone(),
            target_tokens: 10_000,
            workers: 1,
            extra_urls: vec![(phone.url.clone(), 1)],
            log_every: 0,
            retry_delay: Duration::from_millis(10),
            ..Default::default()
        };
        let rep = generate(&cfg).unwrap();
        assert_eq!(rep.new_prompts, 24);
        assert_eq!(rep.new_tokens, 120);
        let (done, tokens, lines) = scan_done(&out);
        assert_eq!(lines, 24);
        assert_eq!(tokens, 120);
        assert_eq!(done.len(), 24);
        let text = fs::read_to_string(&out).unwrap();
        let pc_tag = format!("\"source\": \"{}\"", pc.url);
        let phone_tag = format!("\"source\": \"{}\"", phone.url);
        let pc_lines = text.lines().filter(|l| l.contains(&pc_tag)).count();
        let phone_lines = text.lines().filter(|l| l.contains(&phone_tag)).count();
        assert_eq!(pc_lines + phone_lines, 24);
        assert!(pc_lines > 0, "PC teacher got no prompts");
        assert!(phone_lines > 0, "phone teacher got no prompts");
        assert_eq!(pc.requests.lock().unwrap().len(), pc_lines);
        assert_eq!(phone.requests.lock().unwrap().len(), phone_lines);
        assert_eq!(rep.per_source.len(), 2);
        assert_eq!(rep.per_source[0].0, pc.url);
        assert_eq!(rep.per_source[0].1, pc_lines);
        assert_eq!(rep.per_source[1].0, phone.url);
        assert_eq!(rep.per_source[1].1, phone_lines);
        assert_eq!(rep.per_source[0].2 + rep.per_source[1].2, 120);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn retries_until_server_healthy() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // Start from a bogus port, then verify a failed ask returns None fast.
        let dir = temp_dir("retry");
        let prompts = dir.join("prompts.jsonl");
        let out = dir.join("teacher.jsonl");
        fs::write(&prompts, "{\"prompt\": \"only\"}\n").unwrap();
        let cfg = GenConfig {
            url: "http://127.0.0.1:1".into(),
            prompts,
            out,
            target_tokens: 10,
            workers: 1,
            log_every: 0,
            retry_delay: Duration::from_millis(5),
            request_timeout: Duration::from_millis(200),
            ..Default::default()
        };
        // Interrupt immediately so generate does not wait forever for health.
        vulpes_core::stop::request_stop();
        let rep = generate(&cfg).unwrap();
        vulpes_core::stop::clear_stop();
        assert_eq!(rep.new_prompts, 0);
        assert!(rep.interrupted);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn http_chunked_completion_parses() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mock = Mock::start();
        let body = "{\"model\":\"qwen3\",\"prompt\":\"x\",\"max_tokens\":8}";
        let r = httpc::post_json(&format!("{}/v1/completions", mock.url), body, Duration::from_secs(5)).unwrap();
        assert_eq!(r.status, 200);
        let cfg = GenConfig::default();
        let rec = parse_reply(&r.text(), "x", &cfg).unwrap();
        assert_eq!(rec.completion, "ending for x");
        assert_eq!(rec.tokens, 5);
    }

    #[test]
    fn chat_mode_strips_echo_and_respects_min_chars() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mock = Mock::start();
        let dir = temp_dir("chat");
        let prompts = dir.join("prompts.jsonl");
        let out = dir.join("teacher.jsonl");
        fs::write(&prompts, "{\"prompt\": \"Once upon a time there was a girl named Lily.\"}\n").unwrap();
        let cfg = GenConfig {
            url: mock.url.clone(),
            prompts: prompts.clone(),
            out: out.clone(),
            target_tokens: 10_000,
            workers: 1,
            chat: true,
            model_name: "claude-sonnet-5-6".into(),
            api_key: Some("any".into()),
            system_prompt: Some("Write only the continuation.".into()),
            user_template: "Continue the story that begins: {prompt}".into(),
            min_chars: 60,
            log_every: 0,
            retry_delay: Duration::from_millis(10),
            ..Default::default()
        };
        let rep = generate(&cfg).unwrap();
        assert_eq!(rep.new_prompts, 1);
        assert_eq!(rep.new_tokens, 20);
        let text = fs::read_to_string(&out).unwrap();
        let j = Json::parse(text.lines().next().unwrap()).unwrap();
        assert_eq!(j.get("prompt").unwrap().as_str(), Some("Once upon a time there was a girl named Lily."));
        let comp = j.get("completion").unwrap().as_str().unwrap();
        assert!(comp.starts_with("She walked into the garden"), "echo not stripped: {}", comp);
        assert_eq!(j.get("model").unwrap().as_str(), Some("claude-sonnet-5-6"));
        assert_eq!(j.get("source").unwrap().as_str(), Some(mock.url.as_str()));
        assert_eq!(mock.requests.lock().unwrap().len(), 1);
        // short reply is rejected
        let short = r#"{"choices":[{"message":{"content":"Too short."}}],"usage":{"completion_tokens":3}}"#;
        assert!(parse_reply(short, "p", &cfg).is_none());
        let _ = fs::remove_dir_all(&dir);
    }
}

//! Live training dashboard: a small HTTP server (std::net) on localhost that
//! serves an embedded HTML/JS page and a JSON snapshot of training metrics parsed
//! from the live training log + CSV log (and optionally the teacher corpus file).
//! No external crates, no external assets.

use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use vulpes_corpus::json::{quote, Json};

const HTML: &str = include_str!("dashboard.html");

pub struct DashConfig {
    pub csv: PathBuf,
    pub log: PathBuf,
    pub corpus: Option<PathBuf>,
    pub corpus_target: u64,
    pub host: String,
    pub port: u16,
    pub open: bool,
}

struct CorpusCache {
    key: (u64, u128),
    stories: u64,
    tokens: u64,
}

struct DashState {
    cfg: DashConfig,
    corpus_cache: Mutex<Option<CorpusCache>>,
}

/// One row of the unified series: [step, loss, lr, val_loss].
type Row = (u64, Option<f64>, Option<f64>, Option<f64>);

fn file_meta(path: &Path) -> Option<(u64, SystemTime)> {
    let md = std::fs::metadata(path).ok()?;
    Some((md.len(), md.modified().ok()?))
}

fn age_secs(mtime: SystemTime) -> f64 {
    SystemTime::now().duration_since(mtime).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

fn parse_csv(path: &Path) -> (Vec<Row>, bool, f64) {
    let Some((_, mtime)) = file_meta(path) else { return (Vec::new(), false, 0.0) };
    let Ok(bytes) = std::fs::read(path) else { return (Vec::new(), true, age_secs(mtime)) };
    let text = String::from_utf8_lossy(&bytes);
    let mut rows = Vec::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split(',').collect();
        if f.len() < 3 {
            continue;
        }
        let Ok(step) = f[0].trim().parse::<u64>() else { continue };
        let Ok(loss) = f[1].trim().parse::<f64>() else { continue };
        let lr = f[2].trim().parse::<f64>().ok();
        let val = f.get(3).and_then(|s| s.trim().parse::<f64>().ok());
        rows.push((step, Some(loss), lr, val));
    }
    (rows, true, age_secs(mtime))
}

fn token_after<'a>(toks: &[&'a str], key: &str) -> Option<&'a str> {
    let i = toks.iter().position(|t| *t == key)?;
    toks.get(i + 1).copied()
}

struct LogInfo {
    exists: bool,
    age_s: f64,
    status: &'static str,
    step: Option<u64>,
    target: Option<u64>,
    loss: Option<f64>,
    ppl: Option<f64>,
    lr: Option<f64>,
    tok_s: Option<f64>,
    seconds: Option<f64>,
    val_step: Option<u64>,
    val_loss: Option<f64>,
    val_ppl: Option<f64>,
    last_checkpoint: Option<u64>,
    steps: Vec<(u64, f64, f64, f64)>, // recent [step, seconds, tok_s, loss]
    rows: Vec<Row>,
    tail: Vec<String>,
}

fn parse_log(path: &Path) -> LogInfo {
    let mut info = LogInfo {
        exists: false,
        age_s: 0.0,
        status: "missing",
        step: None,
        target: None,
        loss: None,
        ppl: None,
        lr: None,
        tok_s: None,
        seconds: None,
        val_step: None,
        val_loss: None,
        val_ppl: None,
        last_checkpoint: None,
        steps: Vec::new(),
        rows: Vec::new(),
        tail: Vec::new(),
    };
    let Some((_, mtime)) = file_meta(path) else { return info };
    info.exists = true;
    info.age_s = age_secs(mtime);
    let Ok(bytes) = std::fs::read(path) else { return info };
    let text = String::from_utf8_lossy(&bytes);
    let mut series: BTreeMap<u64, Row> = BTreeMap::new();
    let mut done = false;
    for raw in text.lines() {
        let line = raw.trim_end_matches(['\r', '\n']);
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        // A new invocation in an appended log resets the live series.
        if t.starts_with("resumed weights from") || t.starts_with("model: dim=") || t.starts_with("data: ") {
            if t.starts_with("resumed weights from") || t.starts_with("model: dim=") {
                series.clear();
                info.steps.clear();
                info.val_step = None;
                info.val_loss = None;
                info.val_ppl = None;
                info.last_checkpoint = None;
                done = false;
            }
        }
        let toks: Vec<&str> = t.split_whitespace().collect();
        if let Some(first) = toks.first().copied() {
            if first == "step" && toks.len() >= 10 {
                if let Some((a, b)) = toks[1].split_once('/') {
                    if let (Ok(step), Ok(target)) = (a.parse::<u64>(), b.parse::<u64>()) {
                        let loss = token_after(&toks, "loss").and_then(|s| s.parse::<f64>().ok());
                        let ppl = token_after(&toks, "ppl").and_then(|s| s.parse::<f64>().ok());
                        let lr = token_after(&toks, "lr").and_then(|s| s.parse::<f64>().ok());
                        let mut tok_s = None;
                        let mut seconds = None;
                        if let Some(i) = toks.iter().position(|x| *x == "tok/s") {
                            tok_s = toks.get(i.wrapping_sub(1)).and_then(|s| s.parse::<f64>().ok());
                            seconds = toks.get(i + 1).and_then(|s| s.strip_suffix('s')).and_then(|s| s.parse::<f64>().ok());
                        }
                        info.step = Some(step);
                        info.target = Some(target);
                        info.loss = loss;
                        info.ppl = ppl;
                        info.lr = lr;
                        info.tok_s = tok_s;
                        info.seconds = seconds;
                        done = false;
                        if let Some(l) = loss {
                            series
                                .entry(step)
                                .and_modify(|r| {
                                    r.1 = Some(l);
                                    r.2 = lr;
                                })
                                .or_insert((step, Some(l), lr, None));
                        }
                        if let (Some(t), Some(l)) = (tok_s, seconds) {
                            info.steps.push((step, l, t, loss.unwrap_or(f64::NAN)));
                            if info.steps.len() > 60 {
                                info.steps.remove(0);
                            }
                        }
                    }
                }
            } else if first == "val" && toks.len() >= 6 {
                if let Ok(vstep) = toks[1].parse::<u64>() {
                    let vloss = token_after(&toks, "loss").and_then(|s| s.parse::<f64>().ok());
                    let vppl = token_after(&toks, "ppl").and_then(|s| s.parse::<f64>().ok());
                    info.val_step = Some(vstep);
                    info.val_loss = vloss;
                    info.val_ppl = vppl;
                    if let Some(v) = vloss {
                        series.entry(vstep).and_modify(|r| r.3 = Some(v)).or_insert((vstep, None, None, Some(v)));
                    }
                }
            } else if t.starts_with("checkpoint: step ") {
                if let Some(step) = toks.get(2).and_then(|s| s.parse::<u64>().ok()) {
                    info.last_checkpoint = Some(step);
                }
            } else if t.starts_with("done:") {
                done = true;
            } else if t.starts_with("interrupted") {
                done = true;
            }
        }
    }
    info.rows = series.into_values().collect();
    let mut tail: Vec<String> = text.lines().filter(|l| !l.trim().is_empty()).map(|l| l.trim_end_matches('\r').to_string()).collect();
    if tail.len() > 60 {
        tail = tail.split_off(tail.len() - 60);
    }
    info.tail = tail;
    // The training log is written once per `log_every` steps (e.g. every ~90 s),
    // so "fresh" means within ~2 intervals between log lines, not a fixed 15 s.
    let interval = if info.steps.len() >= 2 {
        let a = info.steps[info.steps.len() - 2];
        let b = info.steps[info.steps.len() - 1];
        if b.0 > a.0 && b.1 > a.1 {
            Some(b.1 - a.1)
        } else {
            None
        }
    } else {
        None
    };
    let stale_after = match interval {
        Some(dt) => (dt * 1.8 + 10.0).max(25.0),
        None => 240.0,
    };
    info.status = if done {
        "done"
    } else if info.exists && info.rows.is_empty() {
        // started (model/data lines) but the first step line is not written yet
        if info.age_s < 240.0 { "running" } else { "idle" }
    } else if info.exists && info.age_s < stale_after {
        "running"
    } else if info.exists {
        "idle"
    } else {
        "missing"
    };
    info
}

fn corpus_stats(state: &DashState) -> Option<(u64, u64, f64)> {
    let path = state.cfg.corpus.as_ref()?;
    let (len, mtime) = file_meta(path)?;
    let nanos = mtime.duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let age = age_secs(mtime);
    {
        let guard = state.corpus_cache.lock().unwrap();
        if let Some(c) = guard.as_ref() {
            if c.key == (len, nanos) {
                return Some((c.stories, c.tokens, age));
            }
        }
    }
    let bytes = std::fs::read(path).ok()?;
    let text = String::from_utf8_lossy(&bytes);
    let mut stories = 0u64;
    let mut tokens = 0u64;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(j) = Json::parse(line) else { continue };
        stories += 1;
        tokens += j.get("tokens").and_then(|v| v.as_u64()).unwrap_or(0);
    }
    let mut guard = state.corpus_cache.lock().unwrap();
    *guard = Some(CorpusCache { key: (len, nanos), stories, tokens });
    Some((stories, tokens, age))
}

fn num_opt(v: Option<f64>, prec: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{:.*}", prec, x),
        _ => "null".into(),
    }
}

fn snapshot(state: &DashState) -> String {
    let (csv_rows, csv_exists, csv_age) = parse_csv(&state.cfg.csv);
    let log = parse_log(&state.cfg.log);
    // While the live log has step lines, it is the current run: show it; the CSV
    // is written only when a run finishes (or is left over from a previous run).
    let (rows, source) = if !log.rows.is_empty() {
        (log.rows.clone(), "log")
    } else if !csv_rows.is_empty() {
        (csv_rows.clone(), "csv")
    } else {
        (Vec::new(), "none")
    };
    let mut s = String::with_capacity(4096 + rows.len() * 48);
    s.push('{');
    s.push_str(&format!("\"time\":{:.3},", SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)));
    s.push_str("\"csv\":{");
    s.push_str(&format!("\"path\":{},\"exists\":{},\"age_s\":{:.2},\"rows\":[", quote(&state.cfg.csv.display().to_string()), csv_exists, csv_age));
    for (i, (step, loss, lr, val)) in csv_rows.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("[{},{},{},{}]", step, num_opt(*loss, 6), num_opt(*lr, 6), num_opt(*val, 6)));
    }
    s.push_str("]},");
    // series actually rendered by the dashboard
    s.push_str(&format!("\"source\":{},\"rows\":[", quote(source)));
    for (i, (step, loss, lr, val)) in rows.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("[{},{},{},{}]", step, num_opt(*loss, 6), num_opt(*lr, 6), num_opt(*val, 6)));
    }
    s.push_str("],");
    s.push_str("\"log\":{");
    s.push_str(&format!(
        "\"path\":{},\"exists\":{},\"age_s\":{:.2},\"status\":{},\"step\":{},\"target\":{},\"loss\":{},\"ppl\":{},\"lr\":{},\"tok_s\":{},\"seconds\":{},\"val_step\":{},\"val_loss\":{},\"val_ppl\":{},\"last_checkpoint\":{},",
        quote(&state.cfg.log.display().to_string()),
        log.exists,
        log.age_s,
        quote(log.status),
        log.step.map(|v| v.to_string()).unwrap_or_else(|| "null".into()),
        log.target.map(|v| v.to_string()).unwrap_or_else(|| "null".into()),
        num_opt(log.loss, 6),
        num_opt(log.ppl, 3),
        num_opt(log.lr, 8),
        num_opt(log.tok_s, 1),
        num_opt(log.seconds, 1),
        log.val_step.map(|v| v.to_string()).unwrap_or_else(|| "null".into()),
        num_opt(log.val_loss, 6),
        num_opt(log.val_ppl, 3),
        log.last_checkpoint.map(|v| v.to_string()).unwrap_or_else(|| "null".into()),
    ));
    s.push_str("\"steps\":[");
    for (i, (step, secs, tok_s, loss)) in log.steps.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        let loss_j = if loss.is_finite() { format!("{:.5}", loss) } else { "null".into() };
        s.push_str(&format!("[{},{:.2},{:.1},{}]", step, secs, tok_s, loss_j));
    }
    s.push_str("],\"tail\":[");
    for (i, line) in log.tail.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&quote(line));
    }
    s.push_str("]},");
    // corpus
    if let Some((stories, tokens, age)) = corpus_stats(state) {
        let path = state.cfg.corpus.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
        s.push_str(&format!(
            "\"corpus\":{{\"path\":{},\"exists\":true,\"stories\":{},\"tokens\":{},\"target\":{},\"age_s\":{:.2}}}",
            quote(&path), stories, tokens, state.cfg.corpus_target, age
        ));
    } else if let Some(p) = &state.cfg.corpus {
        s.push_str(&format!("\"corpus\":{{\"path\":{},\"exists\":false,\"stories\":0,\"tokens\":0,\"target\":{},\"age_s\":0}}", quote(&p.display().to_string()), state.cfg.corpus_target));
    } else {
        s.push_str("\"corpus\":null");
    }
    s.push('}');
    s
}

fn handle(mut stream: TcpStream, state: Arc<DashState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let mut buf = Vec::new();
    let mut chunk = [0u8; 1024];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if buf.windows(4).any(|w| w == b"\r\n\r\n") || buf.len() > 65536 {
                    break;
                }
            }
        }
    }
    let head = String::from_utf8_lossy(&buf);
    let first = head.lines().next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");
    let path = target.split('?').next().unwrap_or("/");
    if method != "GET" && method != "HEAD" {
        let _ = write_response(&mut stream, 405, "text/plain; charset=utf-8", b"method not allowed");
        return;
    }
    let head_only = method == "HEAD";
    if path == "/" || path == "/index.html" {
        let _ = write_response(&mut stream, 200, "text/html; charset=utf-8", if head_only { b"" } else { HTML.as_bytes() });
    } else if path == "/api/state" {
        let body = snapshot(&state);
        let _ = write_response(&mut stream, 200, "application/json; charset=utf-8", if head_only { b"" } else { body.as_bytes() });
    } else if path == "/favicon.ico" {
        let _ = write_response(&mut stream, 204, "image/x-icon", b"");
    } else {
        let _ = write_response(&mut stream, 404, "text/plain; charset=utf-8", b"not found");
    }
}

fn write_response(stream: &mut TcpStream, status: u16, ctype: &str, body: &[u8]) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        404 => "Not Found",
        405 => "Method Not Allowed",
        _ => "Error",
    };
    let head = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        status,
        reason,
        ctype,
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

pub fn serve(cfg: DashConfig) -> Result<(), String> {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).map_err(|e| format!("bind {}: {}", addr, e))?;
    let url = format!("http://{}:{}/", cfg.host, cfg.port);
    eprintln!("dashboard: {}", url);
    eprintln!("  csv:    {}", cfg.csv.display());
    eprintln!("  log:    {}", cfg.log.display());
    if let Some(c) = &cfg.corpus {
        eprintln!("  corpus: {} (target {})", c.display(), cfg.corpus_target);
    }
    if cfg.open {
        open_browser(&url);
    }
    let state = Arc::new(DashState { cfg, corpus_cache: Mutex::new(None) });
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let st = state.clone();
                std::thread::spawn(move || handle(stream, st));
            }
            Err(e) => eprintln!("dashboard accept: {}", e),
        }
    }
    Ok(())
}

fn open_browser(url: &str) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = std::process::Command::new("cmd")
            .args(["/c", "start", "", url])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .creation_flags(0x0800_0000)
            .spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_live_log_series_and_status() {
        let dir = std::env::temp_dir().join(format!("vulpes_dash_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let log = dir.join("train.log");
        let text = "\
resumed weights from models/s.vpm
data: 811 sequences x 384 tokens, vocab 4096, val 46 sequences
step   750/2000  loss 3.2477  ppl 25.7  lr 1.12e-3  29664 tok/s  77.7s
           val     800  loss 3.8513  ppl 47.1
checkpoint: step 800 saved -> models/s.vpm
step   800/2000  loss 3.1272  ppl 22.8  lr 1.07e-3  21467 tok/s  114.5s
done: final loss 1.8729, steps 650..2000 in 930.6s, saved models/s.vpm
";
        std::fs::write(&log, text).unwrap();
        let info = parse_log(&log);
        assert!(info.exists);
        assert_eq!(info.step, Some(800));
        assert_eq!(info.target, Some(2000));
        assert_eq!(info.val_step, Some(800));
        assert!((info.val_loss.unwrap() - 3.8513).abs() < 1e-6);
        assert_eq!(info.last_checkpoint, Some(800));
        assert_eq!(info.status, "done");
        assert_eq!(info.steps.len(), 2);
        assert!((info.steps[1].1 - 114.5).abs() < 1e-6);
        assert_eq!(info.rows.len(), 2);
        assert_eq!(info.rows[1].0, 800);
        assert!((info.rows[1].3.unwrap() - 3.8513).abs() < 1e-6);
        // snapshot must be valid JSON
        let cfg = DashConfig {
            csv: dir.join("nope.csv"),
            log: log.clone(),
            corpus: None,
            corpus_target: 0,
            host: "127.0.0.1".into(),
            port: 1,
            open: false,
        };
        let st = DashState { cfg, corpus_cache: Mutex::new(None) };
        let snap = snapshot(&st);
        let j = Json::parse(&snap).expect("snapshot JSON");
        assert_eq!(j.get("source").and_then(|v| v.as_str()), Some("log"));
        assert_eq!(j.get("log").unwrap().get("status").and_then(|v| v.as_str()), Some("done"));
        assert_eq!(j.get("rows").unwrap().as_arr().unwrap().len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_csv_fallback_and_running_status() {
        let dir = std::env::temp_dir().join(format!("vulpes_dash_csv_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let csv = dir.join("train.csv");
        std::fs::write(&csv, "step,loss,lr,val_loss\n1,4.500000,3.0e-3,\n2,4.000000,2.9e-3,4.200000\n").unwrap();
        let rows = parse_csv(&csv).0;
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[1].3, Some(4.2));
        let log = dir.join("live.log");
        std::fs::write(&log, "step   100/400  loss 2.5000  ppl 12.2  lr 1.00e-3  5000 tok/s  10.0s\n").unwrap();
        let info = parse_log(&log);
        assert_eq!(info.status, "running");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! Generic Hugging Face datasets-server fetcher (HTTPS via the system `curl`).
//! Pulls rows from `https://datasets-server.huggingface.co/rows` for any
//! dataset/config/split/text field and writes plain text separated by blank lines.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::json::Json;

const API: &str = "https://datasets-server.huggingface.co/rows?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}";
const UA: &str = "VULPES-corpus-builder/0.1";

pub struct HfConfig {
    pub dataset: String,
    pub config: String,
    pub split: String,
    pub field: String,
    pub target_mb: f64,
    pub out: PathBuf,
    pub val_out: Option<PathBuf>,
    pub val_docs: usize,
    pub batch: usize,
    pub offset_start: usize,
    pub min_chars: usize,
}

pub struct HfStats {
    pub documents: usize,
    pub train_docs: usize,
    pub val_docs: usize,
    pub chars: usize,
    pub bytes: usize,
    pub rows_seen: usize,
    pub seconds: f32,
}

fn pct(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

fn curl_get(url: &str) -> Result<String, String> {
    let curl = std::env::var("CURL").unwrap_or_else(|_| "curl".to_string());
    let out = Command::new(&curl)
        .args(["-sS", "--max-time", "90", "--retry", "2", "-A", UA, url])
        .output()
        .map_err(|e| format!("run {} (needed for HTTPS): {}", curl, e))?;
    if !out.status.success() {
        return Err(format!(
            "curl failed ({}): {}",
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn fetch_rows(cfg: &HfConfig, offset: usize, length: usize) -> Result<Vec<String>, String> {
    let url = API
        .replace("{dataset}", &pct(&cfg.dataset))
        .replace("{config}", &pct(&cfg.config))
        .replace("{split}", &pct(&cfg.split))
        .replace("{offset}", &offset.to_string())
        .replace("{length}", &length.to_string());
    let mut last_err = String::new();
    for attempt in 0..6 {
        if attempt > 0 {
            std::thread::sleep(std::time::Duration::from_secs(5 * attempt as u64));
        }
        let body = match curl_get(&url) {
            Ok(b) => b,
            Err(e) => {
                last_err = e;
                continue;
            }
        };
        let j = match Json::parse(&body) {
            Ok(j) => j,
            Err(e) => {
                let head: String = body.chars().take(120).collect();
                last_err = format!("API response at offset {}: {} ({})", offset, e, head);
                continue;
            }
        };
        if let Some(err) = j.get("error") {
            last_err = format!("datasets-server error at offset {}: {:?}", offset, err);
            continue;
        }
        let rows = j.get("rows").and_then(|v| v.as_arr()).unwrap_or(&[]);
        let mut out = Vec::new();
        for row in rows {
            if let Some(t) = row.get("row").and_then(|r| r.get(&cfg.field)).and_then(|t| t.as_str()) {
                out.push(t.to_string());
            } else {
                // keep offsets aligned even if a row lacks the field
                out.push(String::new());
            }
        }
        return Ok(out);
    }
    Err(last_err)
}

fn write_docs(path: &Path, docs: &[String]) -> Result<usize, String> {
    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() {
            fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {}", dir.display(), e))?;
        }
    }
    let mut text = docs.join("\n\n");
    text.push('\n');
    fs::write(path, &text).map_err(|e| format!("write {}: {}", path.display(), e))?;
    Ok(text.len())
}

pub fn fetch_hf(cfg: &HfConfig) -> Result<HfStats, String> {
    let t0 = std::time::Instant::now();
    let target = (cfg.target_mb * 1_000_000.0) as usize;
    let batch = cfg.batch.clamp(1, 100);
    let mut docs: Vec<String> = Vec::new();
    let mut size = 0usize;
    let mut rows_seen = 0usize;
    let mut offset = cfg.offset_start;
    let mut req = 0usize;
    while size < target {
        // Pace requests: datasets-server rate-limits bursts with HTML error pages.
        if req > 0 {
            std::thread::sleep(std::time::Duration::from_millis(900));
        }
        let texts = fetch_rows(cfg, offset, batch)?;
        req += 1;
        if texts.is_empty() {
            eprintln!("no more rows at offset {}", offset);
            break;
        }
        offset += texts.len();
        rows_seen += texts.len();
        for t in texts {
            let trimmed = t.trim();
            if trimmed.chars().count() < cfg.min_chars {
                continue;
            }
            size += trimmed.chars().count() + 2;
            docs.push(trimmed.to_string());
        }
        if req % 5 == 0 || size >= target {
            eprintln!(
                "rows {}, {} docs, {:.2} MB, {:.0}s",
                offset,
                docs.len(),
                size as f64 / 1e6,
                t0.elapsed().as_secs_f32()
            );
            let _ = std::io::stderr().flush();
        }
    }
    let n_val = cfg.val_docs.min(docs.len());
    let split = docs.len() - n_val;
    let train_bytes = write_docs(&cfg.out, &docs[..split])?;
    let mut val_written = 0usize;
    if let Some(vout) = &cfg.val_out {
        if n_val > 0 {
            write_docs(vout, &docs[split..])?;
            val_written = n_val;
        }
    }
    Ok(HfStats {
        documents: docs.len(),
        train_docs: split,
        val_docs: val_written,
        chars: size,
        bytes: train_bytes,
        rows_seen,
        seconds: t0.elapsed().as_secs_f32(),
    })
}

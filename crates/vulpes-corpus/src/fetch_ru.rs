//! Fetch Russian Wikipedia article texts via the Hugging Face datasets-server
//! API (replaces scripts/fetch_corpus_ru.py).
//!
//! Source: wikimedia/wikipedia (config 20231101.ru, split train), CC BY-SA 4.0.
//! HTTPS is handled by the system `curl` binary (Windows 10+ ships curl.exe).

use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::Command;

use crate::json::Json;

const API: &str = "https://datasets-server.huggingface.co/rows?dataset=wikimedia%2Fwikipedia&config=20231101.ru&split=train&offset={offset}&length={length}";
const UA: &str = "VULPES-corpus-builder/0.1";

pub struct FetchStats {
    pub articles: usize,
    pub chars: usize,
    pub bytes: usize,
}

fn curl_get(url: &str) -> Result<String, String> {
    let curl = std::env::var("CURL").unwrap_or_else(|_| "curl".to_string());
    let out = Command::new(&curl)
        .args(["-sS", "--max-time", "60", "--retry", "2", "-A", UA, url])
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

fn fetch_rows(offset: usize, length: usize) -> Result<Vec<String>, String> {
    let url = API.replace("{offset}", &offset.to_string()).replace("{length}", &length.to_string());
    let body = curl_get(&url)?;
    let j = Json::parse(&body).map_err(|e| format!("API response at offset {}: {}", offset, e))?;
    let rows = j.get("rows").and_then(|v| v.as_arr()).map(|a| a.to_vec()).unwrap_or_default();
    let mut out = Vec::new();
    for row in rows {
        if let Some(t) = row.get("row").and_then(|r| r.get("text")).and_then(|t| t.as_str()) {
            out.push(t.to_string());
        }
    }
    Ok(out)
}

pub fn fetch_ru_corpus(target_mb: f64, out_path: &Path) -> Result<FetchStats, String> {
    let target = (target_mb * 1_000_000.0) as usize;
    let mut parts: Vec<String> = Vec::new();
    let mut size = 0usize;
    let mut offset = 0usize;
    let batch = 8usize;
    while size < target {
        let texts = fetch_rows(offset, batch)?;
        if texts.is_empty() {
            eprintln!("\nno more rows at offset {}", offset);
            break;
        }
        offset += texts.len();
        for t in texts {
            if t.chars().count() < 200 {
                continue;
            }
            let trimmed = t.trim().to_string();
            size += trimmed.chars().count() + 2;
            parts.push(trimmed);
        }
        eprint!("\rrows {}, {:.2} MB", offset, size as f64 / 1e6);
        let _ = std::io::stderr().flush();
    }
    eprintln!();
    if let Some(dir) = out_path.parent() {
        if !dir.as_os_str().is_empty() {
            fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {}", dir.display(), e))?;
        }
    }
    let mut text = parts.join("\n\n");
    text.push('\n');
    fs::write(out_path, &text).map_err(|e| format!("write {}: {}", out_path.display(), e))?;
    Ok(FetchStats { articles: parts.len(), chars: size, bytes: text.len() })
}

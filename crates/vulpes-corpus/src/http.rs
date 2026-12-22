//! Minimal HTTP/1.1 client (plain http) over std::net: enough for the local
//! Minerva/teacher endpoints and the VULPES server smoke test.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn header(&self, name: &str) -> Option<&str> {
        let want = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(&want))
            .map(|(_, v)| v.as_str())
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

struct Url {
    host: String,
    port: u16,
    path: String,
}

fn parse_url(url: &str) -> Result<Url, String> {
    let rest = url
        .strip_prefix("http://")
        .ok_or_else(|| format!("only http:// URLs are supported: {}", url))?;
    let (authority, path) = match rest.find('/') {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err(format!("missing host in {}", url));
    }
    let (host, port) = if let Some(stripped) = authority.strip_prefix('[') {
        let end = stripped.find(']').ok_or_else(|| format!("bad IPv6 host in {}", url))?;
        let host = stripped[..end].to_string();
        let after = &stripped[end + 1..];
        let port = match after.strip_prefix(':') {
            Some(p) => p.parse::<u16>().map_err(|_| format!("bad port in {}", url))?,
            None => 80,
        };
        (host, port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        (h.to_string(), p.parse::<u16>().map_err(|_| format!("bad port in {}", url))?)
    } else {
        (authority.to_string(), 80)
    };
    if host.is_empty() {
        return Err(format!("missing host in {}", url));
    }
    Ok(Url { host, port, path: path.to_string() })
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Decode as much chunked body as is available.
/// Returns (decoded bytes, bytes consumed, complete).
fn dechunk(raw: &[u8]) -> Result<(Vec<u8>, usize, bool), String> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    loop {
        let Some(rel) = find(&raw[pos..], b"\r\n") else {
            return Ok((out, pos, false));
        };
        let line_end = pos + rel;
        let size_text = std::str::from_utf8(&raw[pos..line_end]).map_err(|_| "bad chunk size".to_string())?;
        let size_text = size_text.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_text, 16).map_err(|_| format!("bad chunk size '{}'", size_text))?;
        pos = line_end + 2;
        if size == 0 {
            // terminal chunk: either "0\r\n\r\n" or trailers ending with an empty line
            if raw[pos..].starts_with(b"\r\n") {
                return Ok((out, pos + 2, true));
            }
            if let Some(end) = find(&raw[pos..], b"\r\n\r\n") {
                return Ok((out, pos + end + 4, true));
            }
            return Ok((out, pos, false));
        }
        if raw.len() < pos + size + 2 {
            return Ok((out, pos, false));
        }
        out.extend_from_slice(&raw[pos..pos + size]);
        pos += size + 2; // skip data and trailing CRLF
    }
}

/// HTTPS requests are delegated to the system `curl` (Windows 10+ ships curl.exe);
/// the key and body go through a temporary curl config file, not the command line.
fn curl_request(method: &str, url: &str, body: Option<&str>, bearer: Option<&str>, timeout: Duration) -> Result<Response, String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let id = format!("{}_{}", std::process::id(), SEQ.fetch_add(1, Ordering::SeqCst));
    let dir = std::env::temp_dir();
    let cfg_path = dir.join(format!("vulpes_curl_{}.cfg", id));
    let body_path = dir.join(format!("vulpes_curl_{}.body", id));
    let out_path = dir.join(format!("vulpes_curl_{}.out", id));
    let esc = |s: &str| s.replace('\\', "\\\\").replace('"', "\\\"");
    let fwd = |p: &std::path::Path| p.display().to_string().replace('\\', "/");
    let mut cfg = String::new();
    cfg.push_str(&format!("url = \"{}\"\n", esc(url)));
    cfg.push_str("silent\nshow-error\n");
    cfg.push_str(&format!("max-time = {}\n", timeout.as_secs().max(1)));
    cfg.push_str(&format!("request = \"{}\"\n", method));
    if let Some(k) = bearer {
        cfg.push_str(&format!("header = \"Authorization: Bearer {}\"\n", esc(k)));
    }
    if let Some(b) = body {
        std::fs::write(&body_path, b).map_err(|e| format!("write curl body: {}", e))?;
        cfg.push_str("header = \"Content-Type: application/json\"\n");
        cfg.push_str(&format!("data-binary = \"@{}\"\n", fwd(&body_path)));
    }
    cfg.push_str(&format!("output = \"{}\"\n", fwd(&out_path)));
    cfg.push_str("write-out = \"%{http_code}\"\n");
    std::fs::write(&cfg_path, cfg).map_err(|e| format!("write curl config: {}", e))?;
    let curl = std::env::var("CURL").unwrap_or_else(|_| "curl".to_string());
    let out = std::process::Command::new(&curl)
        .arg("-K")
        .arg(&cfg_path)
        .output()
        .map_err(|e| format!("run {} (needed for HTTPS): {}", curl, e))?;
    let status_text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let body_bytes = std::fs::read(&out_path).unwrap_or_default();
    let _ = std::fs::remove_file(&cfg_path);
    let _ = std::fs::remove_file(&body_path);
    let _ = std::fs::remove_file(&out_path);
    let status: u16 = status_text.parse().unwrap_or(0);
    if status == 0 {
        return Err(format!(
            "curl {}: {}",
            url,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(Response { status, headers: Vec::new(), body: body_bytes })
}

fn request(method: &str, url: &str, body: Option<&str>, bearer: Option<&str>, timeout: Duration) -> Result<Response, String> {
    if url.starts_with("https://") {
        return curl_request(method, url, body, bearer, timeout);
    }
    let u = parse_url(url)?;
    let addr = (u.host.as_str(), u.port);
    let mut stream = TcpStream::connect(addr).map_err(|e| format!("connect {}:{}: {}", u.host, u.port, e))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));
    let mut head = format!(
        "{} {} HTTP/1.1\r\nHost: {}:{}\r\nUser-Agent: vulpes/0.1\r\nAccept: */*\r\nConnection: close\r\n",
        method, u.path, u.host, u.port
    );
    if let Some(key) = bearer {
        head.push_str("Authorization: Bearer ");
        head.push_str(key);
        head.push_str("\r\n");
    }
    if let Some(b) = body {
        head.push_str("Content-Type: application/json\r\n");
        head.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    head.push_str("\r\n");
    let mut req = head.into_bytes();
    if let Some(b) = body {
        req.extend_from_slice(b.as_bytes());
    }
    stream.write_all(&req).map_err(|e| format!("send to {}:{}: {}", u.host, u.port, e))?;
    let _ = stream.flush();

    let mut raw: Vec<u8> = Vec::new();
    let mut buf = [0u8; 8192];
    let (status, headers, hdr_end) = loop {
        let n = stream.read(&mut buf).map_err(|e| format!("read from {}:{}: {}", u.host, u.port, e))?;
        if n == 0 {
            return Err(format!("connection closed before response headers from {}:{}", u.host, u.port));
        }
        raw.extend_from_slice(&buf[..n]);
        if let Some(pos) = find(&raw, b"\r\n\r\n") {
            let (status, headers) = parse_head(&raw[..pos])?;
            break (status, headers, pos);
        }
        if raw.len() > 1 << 20 {
            return Err("response headers too large".into());
        }
    };
    let mut body_bytes = raw[hdr_end + 4..].to_vec();
    let chunked = headers
        .iter()
        .any(|(k, v)| k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked"));
    let content_length: Option<usize> = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.trim().parse().ok());

    let body = if chunked {
        loop {
            let (dec, consumed, complete) = dechunk(&body_bytes)?;
            if complete {
                let _ = consumed;
                break dec;
            }
            let n = stream.read(&mut buf).map_err(|e| format!("read from {}:{}: {}", u.host, u.port, e))?;
            if n == 0 {
                // Server closed: accept a well-formed body missing only the final CRLF.
                return Err("truncated chunked response".into());
            }
            body_bytes.extend_from_slice(&buf[..n]);
        }
    } else if let Some(len) = content_length {
        while body_bytes.len() < len {
            let n = stream.read(&mut buf).map_err(|e| format!("read from {}:{}: {}", u.host, u.port, e))?;
            if n == 0 {
                break;
            }
            body_bytes.extend_from_slice(&buf[..n]);
        }
        body_bytes.truncate(len);
        body_bytes
    } else {
        loop {
            let n = stream.read(&mut buf).map_err(|e| format!("read from {}:{}: {}", u.host, u.port, e))?;
            if n == 0 {
                break;
            }
            body_bytes.extend_from_slice(&buf[..n]);
        }
        body_bytes
    };
    Ok(Response { status, headers, body })
}

fn parse_head(head: &[u8]) -> Result<(u16, Vec<(String, String)>), String> {
    let text = std::str::from_utf8(head).map_err(|_| "non-UTF-8 response headers".to_string())?;
    let mut lines = text.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let mut parts = status_line.split_whitespace();
    let _version = parts.next();
    let status: u16 = parts
        .next()
        .ok_or_else(|| format!("bad status line '{}'", status_line))?
        .parse()
        .map_err(|_| format!("bad status line '{}'", status_line))?;
    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    Ok((status, headers))
}

pub fn get(url: &str, timeout: Duration) -> Result<Response, String> {
    request("GET", url, None, None, timeout)
}

pub fn post_json(url: &str, body: &str, timeout: Duration) -> Result<Response, String> {
    request("POST", url, Some(body), None, timeout)
}

/// POST JSON with an optional `Authorization: Bearer <key>` header (remote
/// OpenAI-compatible teachers).
pub fn post_json_auth(url: &str, body: &str, bearer: Option<&str>, timeout: Duration) -> Result<Response, String> {
    request("POST", url, Some(body), bearer, timeout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn dechunk_handles_split_and_trailers() {
        let raw = b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";
        let (out, consumed, complete) = dechunk(raw).unwrap();
        assert!(complete);
        assert_eq!(consumed, raw.len());
        assert_eq!(out, b"hello world");

        let (out, _, complete) = dechunk(b"5\r\nhel").unwrap();
        assert!(!complete);
        assert!(out.is_empty());

        let raw = b"3\r\nabc\r\n0\r\nX-Trailer: 1\r\n\r\n";
        let (out, _, complete) = dechunk(raw).unwrap();
        assert!(complete);
        assert_eq!(out, b"abc");
    }

    #[test]
    fn http_get_and_post_over_local_socket() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = thread::spawn(move || {
            for _ in 0..2 {
                let (mut s, _) = listener.accept().unwrap();
                let mut buf = [0u8; 4096];
                let n = s.read(&mut buf).unwrap();
                let text = String::from_utf8_lossy(&buf[..n]).to_string();
                let body = if text.starts_with("POST") {
                    r#"{"ok":true}"#
                } else {
                    r#"{"status":"ok"}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                s.write_all(resp.as_bytes()).unwrap();
            }
        });
        let base = format!("http://127.0.0.1:{}", port);
        let r = get(&format!("{}/health", base), Duration::from_secs(5)).unwrap();
        assert_eq!(r.status, 200);
        assert!(r.text().contains("ok"));
        let r = post_json(&format!("{}/v1/completions", base), "{\"a\":1}", Duration::from_secs(5)).unwrap();
        assert_eq!(r.status, 200);
        assert_eq!(r.text(), r#"{"ok":true}"#);
        srv.join().unwrap();
    }
}

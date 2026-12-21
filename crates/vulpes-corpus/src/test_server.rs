//! Smoke test for the VULPES OpenAI-compatible HTTP server (replaces
//! scripts/test_server.py): health, models, chat, multi-turn, completions,
//! SSE streaming vs non-stream, 8 concurrent requests, grammar JSON, mirostat,
//! and 400 errors.

use std::time::Duration;

use crate::http;
use crate::json::{quote, Json};

const PRIVET: &str = "Привет!";

fn url(base: &str, path: &str) -> String {
    format!("{}{}", base.trim_end_matches('/'), path)
}

fn post(base: &str, path: &str, body: &str, timeout: Duration) -> Result<http::Response, String> {
    http::post_json(&url(base, path), body, timeout)
}

fn expect_json(resp: &http::Response, what: &str) -> Result<Json, String> {
    if resp.status != 200 {
        return Err(format!("{}: HTTP {} body {}", what, resp.status, resp.text()));
    }
    Json::parse(&resp.text()).map_err(|e| format!("{}: invalid JSON: {} ({})", what, e, resp.text()))
}

/// Assert-style helper producing a readable failure.
fn check(cond: bool, msg: impl Into<String>) -> Result<(), String> {
    if cond {
        Ok(())
    } else {
        Err(msg.into())
    }
}

fn first_message(j: &Json) -> Result<String, String> {
    j.get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|c| c.as_str())
        .map(|s| s.to_string())
        .ok_or_else(|| format!("no choices[0].message.content in {}", j_str(j)))
}

fn j_str(j: &Json) -> String {
    // compact debug-ish rendering for error messages
    format!("{:?}", j).chars().take(200).collect()
}

fn chat_body(max_tokens: usize, temp: f32, extra: &str) -> String {
    format!(
        "{{\"model\":\"vulpes\",\"messages\":[{{\"role\":\"user\",\"content\":{}}}],\"max_tokens\":{},\"temperature\":{},\"top_k\":10,\"seed\":42{}}}",
        quote(PRIVET),
        max_tokens,
        temp,
        extra
    )
}

pub fn run_server_smoke(base: &str) -> Result<(), String> {
    let t10 = Duration::from_secs(10);
    let t30 = Duration::from_secs(30);
    let t60 = Duration::from_secs(60);

    // /health
    let r = http::get(&url(base, "/health"), t10)?;
    let j = expect_json(&r, "GET /health")?;
    check(j.get("status").and_then(|v| v.as_str()) == Some("ok"), "/health status != ok")?;

    // /v1/models
    let r = http::get(&url(base, "/v1/models"), t10)?;
    let j = expect_json(&r, "GET /v1/models")?;
    let ids: Vec<String> = j
        .get("data")
        .and_then(|d| d.as_arr())
        .map(|a| {
            a.iter()
                .filter_map(|m| m.get("id").and_then(|v| v.as_str()).map(|s| s.to_string()))
                .collect()
        })
        .unwrap_or_default();
    check(ids.iter().any(|i| i == "vulpes"), format!("/v1/models ids = {:?}, want vulpes", ids))?;

    // Single-turn chat completion
    let r = post(base, "/v1/chat/completions", &chat_body(40, 0.2, ""), t30)?;
    let j = expect_json(&r, "chat")?;
    check(j.get("object").and_then(|v| v.as_str()) == Some("chat.completion"), "chat: bad object")?;
    let role = j
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("role"))
        .and_then(|v| v.as_str());
    check(role == Some("assistant"), "chat: role != assistant")?;
    let c = first_message(&j)?;
    println!("chat: {:?}", c.chars().take(60).collect::<String>());
    println!("chat starts with Privet: {}", c.starts_with("Привет"));
    let c_owned = c.clone();

    // Multi-turn history
    let body = format!(
        "{{\"model\":\"vulpes\",\"messages\":[{{\"role\":\"user\",\"content\":{}}},{{\"role\":\"assistant\",\"content\":\"Привет! Я - VULPES.\"}},{{\"role\":\"user\",\"content\":\"Как дела?\"}}],\"max_tokens\":24,\"temperature\":0.0}}",
        quote(PRIVET)
    );
    let r = post(base, "/v1/chat/completions", &body, t30)?;
    let j2 = expect_json(&r, "multi-turn")?;
    let c2 = first_message(&j2)?;
    println!(
        "multi-turn len: {} ascii head: {:?}",
        c2.chars().count(),
        c2.chars().take(12).collect::<String>()
    );

    // Raw completions endpoint
    let body = format!(
        "{{\"model\":\"vulpes\",\"prompt\":{},\"max_tokens\":24,\"temperature\":0.2,\"top_k\":10}}",
        quote("<|user|>Привет!<|assistant|>")
    );
    let r = post(base, "/v1/completions", &body, t30)?;
    let k = expect_json(&r, "completions")?;
    check(k.get("object").and_then(|v| v.as_str()) == Some("text_completion"), "completions: bad object")?;
    let t = k
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|c| c.get("text"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    check(!t.is_empty(), "completions: empty text")?;
    println!("completion len: {} ascii head: {:?}", t.chars().count(), t.chars().take(12).collect::<String>());

    // Streaming (SSE): same seed/params must reproduce the non-streaming text.
    let body = chat_body(40, 0.2, ",\"stream\":true");
    let r = post(base, "/v1/chat/completions", &body, t60)?;
    check(r.status == 200, format!("stream: HTTP {}", r.status))?;
    let ctype = r.header("content-type").unwrap_or("").to_string();
    check(ctype.contains("text/event-stream"), format!("stream: Content-Type = {:?}", ctype))?;
    let text = r.text();
    let mut events: Vec<String> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("data: ") {
            events.push(rest.to_string());
        }
    }
    check(!events.is_empty() && events.last().map(|s| s.as_str()) == Some("[DONE]"), format!("stream: bad events tail {:?}", &events[events.len().saturating_sub(3)..]))?;
    let payload = &events[..events.len() - 1];
    let chunks: Vec<Json> = payload
        .iter()
        .map(|e| Json::parse(e).map_err(|err| format!("stream: bad chunk JSON: {} ({})", err, e)))
        .collect::<Result<_, _>>()?;
    let first_role = chunks
        .first()
        .and_then(|ch| ch.get("choices"))
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|c| c.get("delta"))
        .and_then(|d| d.get("role"))
        .and_then(|v| v.as_str());
    check(first_role == Some("assistant"), format!("stream: first delta role = {:?}", first_role))?;
    let mut streamed = String::new();
    for ch in &chunks {
        if let Some(c) = ch
            .get("choices")
            .and_then(|c| c.as_arr())
            .and_then(|a| a.first())
            .and_then(|c| c.get("delta"))
            .and_then(|d| d.get("content"))
            .and_then(|v| v.as_str())
        {
            streamed.push_str(c);
        }
    }
    let finish = chunks
        .last()
        .and_then(|ch| ch.get("choices"))
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|c| c.get("finish_reason"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    println!(
        "stream pieces: {} finish: {} matches non-stream: {}",
        chunks.len().saturating_sub(1),
        finish,
        streamed == c_owned
    );
    check(streamed == c_owned, format!("stream text differs: {:?} vs {:?}", streamed, c_owned))?;

    // Concurrent requests (each connection is its own server thread).
    let concurrent: Result<Vec<String>, String> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let base = base.to_string();
                scope.spawn(move || -> Result<String, String> {
                    let r = post(&base, "/v1/chat/completions", &chat_body(24, 0.2, ""), t30)?;
                    let j = expect_json(&r, "concurrent chat")?;
                    first_message(&j)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().map_err(|_| "worker panicked".to_string())?).collect()
    });
    let results = concurrent?;
    check(results.iter().all(|r| *r == results[0]), "concurrent: results differ")?;
    println!("concurrent requests: 8/8 OK");

    // Grammar-constrained JSON object over HTTP.
    let body = chat_body(80, 0.8, ",\"top_k\":40,\"seed\":3,\"grammar\":\"json-object\"");
    let r = post(base, "/v1/chat/completions", &body, t30)?;
    let jg = expect_json(&r, "grammar")?;
    let cg = first_message(&jg)?;
    let fr = jg
        .get("choices")
        .and_then(|c| c.as_arr())
        .and_then(|a| a.first())
        .and_then(|c| c.get("finish_reason"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if fr == "stop" {
        let parsed = Json::parse(&cg).map_err(|e| format!("grammar: invalid JSON '{}': {}", cg, e))?;
        check(matches!(parsed, Json::Obj(_)), format!("grammar: not an object: {}", cg))?;
        println!("grammar json-object: valid object, {:?}", cg.chars().take(48).collect::<String>());
    } else {
        check(cg.trim_start().starts_with('{'), format!("grammar: bad prefix '{}'", cg))?;
        println!(
            "grammar json-object: valid prefix (length limit), {:?}",
            cg.chars().take(24).collect::<String>()
        );
    }

    // Mirostat v2 over HTTP.
    let body = format!(
        "{{\"model\":\"vulpes\",\"messages\":[{{\"role\":\"user\",\"content\":{}}}],\"max_tokens\":24,\"temperature\":0.8,\"mirostat\":2,\"tau\":3.0,\"eta\":0.1,\"seed\":1}}",
        quote(PRIVET)
    );
    let r = post(base, "/v1/chat/completions", &body, t30)?;
    let jm = expect_json(&r, "mirostat")?;
    check(!first_message(&jm)?.is_empty(), "mirostat: empty content")?;
    println!("mirostat: OK");

    // Unknown grammar must produce 400.
    let body = format!(
        "{{\"model\":\"vulpes\",\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}],\"grammar\":\"yaml\"}}"
    );
    let r = post(base, "/v1/chat/completions", &body, t30)?;
    check(r.status == 400, format!("unknown grammar accepted: HTTP {}", r.status))?;
    println!("unknown grammar -> 400 OK");

    // Invalid JSON must produce a 400 with an error object.
    let r = post(base, "/v1/chat/completions", "{bad", t10)?;
    check(r.status == 400, format!("bad json accepted: HTTP {}", r.status))?;
    let e = Json::parse(&r.text()).map_err(|err| format!("bad json error body: {} ({})", err, r.text()))?;
    check(e.get("error").is_some(), format!("bad json: no error object in {}", r.text()))?;
    println!("bad json -> 400 OK");

    println!("OK");
    Ok(())
}

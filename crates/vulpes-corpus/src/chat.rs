//! Convert a teacher corpus (jsonl with prompt/completion) into VULPES chat files:
//! each story becomes `U: <prompt>\nA: <completion>\n\n`, the last N stories go to
//! the validation file. Replaces scripts/teacher_to_chat.py.

use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::Path;

use crate::json::Json;
use crate::prompts::collapse_ws;

pub struct ChatStats {
    pub stories: usize,
    pub train: usize,
    pub val: usize,
    pub chars: usize,
}

pub fn teacher_to_chat(src: &Path, out_train: &Path, out_val: &Path, n_val: usize) -> Result<ChatStats, String> {
    let raw = fs::read(src).map_err(|e| format!("read {}: {}", src.display(), e))?;
    let raw = String::from_utf8_lossy(&raw);
    let mut stories: Vec<(String, String)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for line in raw.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Ok(j) = Json::parse(line) else { continue };
        let p = collapse_ws(j.get("prompt").and_then(|v| v.as_str()).unwrap_or(""));
        let c = collapse_ws(j.get("completion").and_then(|v| v.as_str()).unwrap_or(""));
        if p.chars().count() < 10 || c.chars().count() < 30 || !seen.insert(p.clone()) {
            continue;
        }
        stories.push((p, c));
    }
    let n_val = n_val.min(stories.len());
    let split = stories.len() - n_val;
    let write = |path: &Path, items: &[(String, String)]| -> Result<(), String> {
        if let Some(dir) = path.parent() {
            if !dir.as_os_str().is_empty() {
                fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {}", dir.display(), e))?;
            }
        }
        let mut f = fs::File::create(path).map_err(|e| format!("create {}: {}", path.display(), e))?;
        for (p, c) in items {
            write!(f, "U: {}\nA: {}\n\n", p, c).map_err(|e| format!("write {}: {}", path.display(), e))?;
        }
        Ok(())
    };
    write(out_train, &stories[..split])?;
    write(out_val, &stories[split..])?;
    let chars: usize = stories.iter().map(|(p, c)| p.chars().count() + c.chars().count()).sum();
    Ok(ChatStats { stories: stories.len(), train: split, val: n_val, chars })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_dedupes_and_splits_validation() {
        let dir = std::env::temp_dir().join("vulpes_corpus_chat_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let src = dir.join("t.jsonl");
        let good_c = "She walked into the garden and found a small bird sitting on the fence.";
        let lines = vec![
            format!("{{\"prompt\":\"Once upon a time, a girl.\",\"completion\":\"{}\",\"tokens\":10}}", good_c),
            format!("{{\"prompt\":\"Once upon a time, a girl.\",\"completion\":\"{}\",\"tokens\":10}}", good_c),
            format!("{{\"prompt\":\"A boy had a red ball and he loved it.\",\"completion\":\"{}\",\"tokens\":10}}", good_c),
            format!("{{\"prompt\":\"The cat sat on the mat by the door.\",\"completion\":\"{}\",\"tokens\":10}}", good_c),
            "not json".to_string(),
            format!("{{\"prompt\":\"tiny\",\"completion\":\"{}\",\"tokens\":1}}", good_c),
        ];
        fs::write(&src, lines.join("\n")).unwrap();
        let tr = dir.join("train.txt");
        let va = dir.join("val.txt");
        let st = teacher_to_chat(&src, &tr, &va, 1).unwrap();
        assert_eq!((st.stories, st.train, st.val), (3, 2, 1));
        let tr_text = fs::read_to_string(&tr).unwrap();
        let va_text = fs::read_to_string(&va).unwrap();
        assert_eq!(tr_text.matches("U: ").count(), 2);
        assert_eq!(va_text.matches("U: ").count(), 1);
        assert!(va_text.starts_with("U: The cat sat on the mat"));
        assert!(tr_text.contains("\nA: She walked into the garden"));
        assert!(!tr_text.contains("\r"));
        let _ = fs::remove_dir_all(&dir);
    }
}

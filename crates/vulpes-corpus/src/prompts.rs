//! Extract story openings from a TinyStories-style text file as teacher prompts
//! (one `{"prompt": "..."}` per line), replacing Minerva's tools/distill_prompts.py.

use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::Path;

use crate::json::quote;

pub const SPLIT: &str = "<|endoftext|>";

/// Collapse runs of whitespace to single spaces and trim (Python `" ".join(s.split())`).
pub fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// First sentence(s) of a story: the first `.`/`!`/`?` followed by whitespace whose
/// character position (just after that whitespace) is 20..=220; otherwise the
/// first 200 characters.
pub fn first_sentence(text: &str) -> String {
    let t = collapse_ws(text);
    let chars: Vec<(usize, char)> = t.char_indices().collect();
    for i in 0..chars.len() {
        let (_, c) = chars[i];
        if matches!(c, '.' | '!' | '?') {
            let Some(&(_, next)) = chars.get(i + 1) else { break };
            if next.is_whitespace() {
                // position in characters just after the whitespace character
                let end_chars = i + 2;
                if (20..=220).contains(&end_chars) {
                    let end_byte = chars.get(end_chars).map(|(b, _)| *b).unwrap_or(t.len());
                    return t[..end_byte].trim().to_string();
                }
                break;
            }
        }
    }
    t.chars().take(200).collect::<String>().trim().to_string()
}

pub struct PromptStats {
    pub stories: usize,
    pub written: usize,
}

pub fn extract_prompts(train_path: &Path, out_path: &Path, limit: usize) -> Result<PromptStats, String> {
    let raw = fs::read(train_path).map_err(|e| format!("read {}: {}", train_path.display(), e))?;
    let raw = String::from_utf8_lossy(&raw);
    let stories: Vec<&str> = raw.split(SPLIT).map(|s| s.trim()).filter(|s| !s.is_empty()).collect();
    let total = stories.len();
    if let Some(dir) = out_path.parent() {
        if !dir.as_os_str().is_empty() {
            fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {}", dir.display(), e))?;
        }
    }
    let mut f = fs::File::create(out_path).map_err(|e| format!("create {}: {}", out_path.display(), e))?;
    let mut seen: HashSet<String> = HashSet::new();
    let mut written = 0usize;
    for s in &stories {
        let p = first_sentence(s);
        if p.chars().count() < 30 || !seen.insert(p.clone()) {
            continue;
        }
        writeln!(f, "{{\"prompt\": {}}}", quote(&p)).map_err(|e| format!("write {}: {}", out_path.display(), e))?;
        written += 1;
        if limit > 0 && written >= limit {
            break;
        }
    }
    Ok(PromptStats { stories: total, written })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_sentence_rules() {
        // short first sentence -> whole text slice up to 200 chars
        assert_eq!(first_sentence("Hi. Then more."), "Hi. Then more.");
        // valid punctuation+space inside 20..=220 chars is kept up to the period
        let s = "Once upon a time there was a little girl named Lily. She lived in a forest.";
        assert_eq!(first_sentence(s), "Once upon a time there was a little girl named Lily.");
        // no punctuation -> 200 chars max
        let long = "word ".repeat(100);
        assert_eq!(first_sentence(&long).chars().count(), 199); // trimmed trailing space
        // whitespace is collapsed
        assert_eq!(first_sentence("a   b\n\tc.  d"), "a b c. d");
    }

    #[test]
    fn extract_dedupes_and_limits() {
        let dir = std::env::temp_dir().join("vulpes_corpus_prompts_test");
        fs::create_dir_all(&dir).unwrap();
        let train = dir.join("t.txt");
        let out = dir.join("p.jsonl");
        let a = "Once upon a time there was a little girl named Lily. She went out.";
        let sep = "<|endoftext|>";
        let text = format!(
            "{a}\n{sep}\n{a}\n{sep}\nShort.\n{sep}\nA perfectly ordinary opening sentence about a dog. Tail.\n{sep}\n{a}\n{sep}\n"
        );
        fs::write(&train, text).unwrap();
        let st = extract_prompts(&train, &out, 10).unwrap();
        assert_eq!(st.stories, 5);
        assert_eq!(st.written, 2); // duplicate a + too-short "Short." skipped
        let lines: Vec<String> = fs::read_to_string(&out).unwrap().lines().map(|s| s.to_string()).collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("{\"prompt\": \"Once upon a time"));
        let _ = fs::remove_dir_all(&dir);
    }
}

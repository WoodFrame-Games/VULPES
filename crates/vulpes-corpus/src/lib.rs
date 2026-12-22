//! vulpes-corpus: Rust replacements for the pipeline's Python helpers —
//! prompt extraction, teacher corpus generation via Minerva, chat conversion,
//! Russian Wikipedia corpus fetch, and the server smoke test.

pub mod chat;
pub mod fetch_ru;
pub mod gen;
pub mod hf;
pub mod http;
pub mod json;
pub mod minerva;
pub mod prompts;
pub mod sft_prompts;
pub mod test_server;

pub use chat::{teacher_to_chat, ChatStats};
pub use fetch_ru::{fetch_ru_corpus, FetchStats};
pub use hf::{fetch_hf, HfConfig, HfStats};
pub use gen::{commas, generate, load_prompts, scan_done, GenConfig, GenReport};
pub use minerva::{is_minerva_dir, MinervaConfig, MinervaServe};
pub use prompts::{extract_prompts, PromptStats};
pub use sft_prompts::{build_ru_sft_prompts, write_ru_sft_prompts};
pub use test_server::run_server_smoke;

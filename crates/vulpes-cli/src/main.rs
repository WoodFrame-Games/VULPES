//! VULPES command line: tokenizer, train, distill, generate, export-gguf, inspect.

mod dashboard;
mod gpu_train;
mod grammar;
mod pool_alloc;
mod server;

#[global_allocator]
static GLOBAL_ALLOC: pool_alloc::PoolAlloc = pool_alloc::PoolAlloc;

/// Windows schedules background processes onto E-cores (observed: 8 batch
/// workers got ~0.5 core each and the step took 2x longer). Raising the
/// trainer to HIGH_PRIORITY_CLASS keeps one full core per worker.
#[cfg(windows)]
fn raise_process_priority() {
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn SetPriorityClass(handle: *mut core::ffi::c_void, class: u32) -> i32;
    }
    const HIGH_PRIORITY_CLASS: u32 = 0x0000_0080;
    unsafe {
        SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS);
    }
}

#[cfg(not(windows))]
fn raise_process_priority() {}

/// GPU training runs at BELOW_NORMAL priority so desktop/game/browser CPU work
/// is not delayed; the GPU itself is time-sliced by the driver.
#[cfg(windows)]
fn lower_process_priority() {
    extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn SetPriorityClass(handle: *mut core::ffi::c_void, class: u32) -> i32;
    }
    const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x0000_4000;
    unsafe {
        SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
    }
}

#[cfg(not(windows))]
fn lower_process_priority() {}

use grammar::JsonGrammar;

/// Ctrl+C during training: first press requests a graceful stop (finish the step,
/// save checkpoint, exit), second press terminates the process immediately.
#[cfg(windows)]
mod ctrlc {
    use std::sync::atomic::{AtomicBool, Ordering};
    type Bool = i32;
    type Dword = u32;
    static PRESSED: AtomicBool = AtomicBool::new(false);
    #[link(name = "kernel32")]
    extern "system" {
        fn SetConsoleCtrlHandler(handler: Option<extern "system" fn(Dword) -> Bool>, add: Bool) -> Bool;
    }
    extern "system" fn handler(_ctrl: Dword) -> Bool {
        if PRESSED.swap(true, Ordering::SeqCst) {
            return 0; // second Ctrl+C: default termination
        }
        vulpes_core::stop::request_stop();
        1
    }
    pub fn install() {
        PRESSED.store(false, Ordering::SeqCst);
        unsafe {
            SetConsoleCtrlHandler(Some(handler), 1);
        }
    }
    pub fn uninstall() {
        unsafe {
            SetConsoleCtrlHandler(Some(handler), 0);
        }
    }
}

#[cfg(not(windows))]
mod ctrlc {
    pub fn install() {}
    pub fn uninstall() {}
}

use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::exit;
use std::time::{Duration, Instant};

use vulpes_core::{Ctx, Rng};
use vulpes_data::Dataset;
use vulpes_gguf::{ggml_type_name, llama_meta, model_tensors, read_gguf, write_gguf, MetaValue, Quant};
use vulpes_nn::{KvCache, Llama, LlamaConfig, SampleOpts, Sampler};
use vulpes_tokenizer::Tokenizer;
use vulpes_train::{eval_loss, train, AdamW, RunState, Teacher, TrainConfig, TrainReport};

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() {
        help();
        return;
    }
    match argv[0].as_str() {
        "tokenizer" => tokenizer_cmd(&argv[1..]),
        "train" => train_cmd(&argv[1..]),
        "distill" => distill_cmd(&argv[1..]),
        "generate" => generate_cmd(&argv[1..]),
        "chat" => chat_cmd(&argv[1..]),
        "serve" => serve_cmd(&argv[1..]),
        "export-gguf" => export_cmd(&argv[1..]),
        "expand" => expand_cmd(&argv[1..]),
        "inspect" => inspect_cmd(&argv[1..]),
        "eval" => eval_cmd(&argv[1..]),
        "bench" => bench_cmd(&argv[1..]),
        "corpus" => corpus_cmd(&argv[1..]),
        "test-server" => test_server_cmd(&argv[1..]),
        "dashboard" => dashboard_cmd(&argv[1..]),
        "dump-tensor" => dump_tensor_cmd(&argv[1..]),
        "help" | "--help" | "-h" => help(),
        other => die(format!("unknown command '{}' (try: vulpes help)", other)),
    }
}

// ---------------------------------------------------------------------------
// args
// ---------------------------------------------------------------------------

struct Args {
    kv: HashMap<String, String>,
    pos: Vec<String>,
}

impl Args {
    fn parse(v: &[String]) -> Self {
        let mut kv = HashMap::new();
        let mut pos = Vec::new();
        let mut i = 0;
        while i < v.len() {
            let a = &v[i];
            if let Some(key) = a.strip_prefix("--") {
                if i + 1 < v.len() && !v[i + 1].starts_with("--") {
                    kv.insert(key.to_string(), v[i + 1].clone());
                    i += 2;
                } else {
                    kv.insert(key.to_string(), "true".to_string());
                    i += 1;
                }
            } else {
                pos.push(a.clone());
                i += 1;
            }
        }
        Self { kv, pos }
    }

    fn get(&self, k: &str) -> Option<&str> {
        self.kv.get(k).map(|s| s.as_str())
    }

    fn req(&self, k: &str) -> String {
        self.get(k).unwrap_or_else(|| die(format!("missing --{}", k))).to_string()
    }

    fn u(&self, k: &str, d: usize) -> usize {
        self.get(k).and_then(|s| s.parse().ok()).unwrap_or(d)
    }

    fn f(&self, k: &str, d: f32) -> f32 {
        self.get(k).and_then(|s| s.parse().ok()).unwrap_or(d)
    }

    fn has(&self, k: &str) -> bool {
        self.kv.contains_key(k)
    }
}

fn die(msg: String) -> ! {
    eprintln!("error: {}", msg);
    exit(1)
}

fn help() {
    println!(
        r#"VULPES — own tensor engine, own tokenizer, own trainer. GGUF out.

  vulpes tokenizer train --data <txt> --vocab 1024 --out models/ru.vbt
  vulpes tokenizer encode  --tokenizer models/ru.vbt --text "Привет"
  vulpes tokenizer decode  --tokenizer models/ru.vbt --ids 12,44,90
  vulpes tokenizer encode-file --tokenizer models/ru.vbt --input corpus.txt --output corpus.ids
  vulpes train --tokens corpus.ids ...            (pre-tokenized corpus, plain LM loss)
  vulpes train   --data data/ru_chat.txt --tokenizer models/ru.vbt --out models/tiny-ru.vpm
  vulpes distill --teacher models/teacher.gguf --data data/ru_chat.txt \
                 --tokenizer models/ru.vbt --out models/tiny-ru.vpm --alpha 0.7
  vulpes generate --model models/tiny-ru.vpm --tokenizer models/ru.vbt --prompt "Привет"
  vulpes chat    --model models/tiny-ru.vpm --tokenizer models/ru.vbt
  vulpes serve   --model models/tiny-ru.vpm --tokenizer models/ru.vbt --port 8080
                 (OpenAI-compatible: /health, /v1/models, /v1/chat/completions, /v1/completions)
  vulpes export-gguf --model models/tiny-ru.vpm --tokenizer models/ru.vbt --out models/tiny-ru.gguf
  vulpes expand --model models/ru-base-8m.vpm --add-layers 5 --out models/ru-base-16m.vpm
                 (function-preserving depth expansion: appended blocks are identity at step 0)
  vulpes inspect --model models/tiny-ru.gguf
  vulpes eval    --model models/tiny-ru.vpm --tokenizer models/ru.vbt --val-data data/ru_val.txt
  vulpes bench   --model models/tiny-ru.vpm --tokenizer models/ru.vbt [--tokens 64]   (prefill/decode tok/s)
  vulpes corpus prompts --train TinyStories.txt --out prompts.jsonl [--limit 200000]
  vulpes corpus gen --prompts prompts.jsonl --out teacher.jsonl --target-tokens 5000000 --workers 2 \
      --minerva-dir C:\Work\Minerva --teacher-model C:\Work\gguf\teacher.gguf \
      --llama-bin-dir C:\Work\llama.cpp\build-vulkan\bin [--ctx 2048] [--port 8091] [--threads 8] \
      [--extra-urls http://127.0.0.1:8092 --extra-workers 2]  (more teachers, e.g. a phone via Minerva)
      (remote teacher) --url http://127.0.0.1:8787/v1 --model-name claude-sonnet-5-6 \
      --chat --system "Continue the story..." --api-key-env MY_KEY [--min-chars 80 --retries 12]
  vulpes corpus chat --teacher teacher.jsonl --train-out models/teacher_train.txt \
      --val-out models/teacher_val.txt --val-count 40
  vulpes corpus fetch-ru --mb 2.0 --out models/corpus_ru.txt
  vulpes corpus fetch-hf --dataset wikimedia/wikipedia --config 20231101.ru --split train \
      --field text --mb 40 --out models/corpus_ru.txt --val-out models/corpus_ru_val.txt --val-docs 50
  vulpes test-server [base_url]  (HTTP API smoke test for a running `vulpes serve`)
  vulpes dashboard [--csv models/stories_cont.csv] [--log models/stories_cont.log] \
      [--corpus teacher.jsonl --corpus-target 1000000] [--port 8088] [--open]
      (live training dashboard on http://127.0.0.1:8088: cards, loss/lr charts, log tail)

Model shape comes from flags or --config <k=v file>:
  --dim 256 --layers 4 --heads 8 --kv-heads 4 --ffn 704 --ctx 256
Training: --steps 600 (absolute target step) --batch 8 --lr 3e-3 --warmup 50 --seed 1337 --alpha 0 --temp 2
          --workers N (0 = auto: batch workers, each single-threaded; 1 = one batch, threaded GEMMs)
          --gpu (Vulkan compute backend: forward/backward/AdamW on the GPU; needs vulkan-1.dll, e.g. RTX 5060)
          --gpu-micro-batch N (samples per GPU micro-batch, default 8; lower it if VRAM is tight)
          --save-every N (periodic checkpoint model+.opt; Ctrl+C stops after current step and saves)
          --save-best (also keep <out>.best.vpm + .opt at the lowest val loss); --patience N (early stop after N evals without val improvement)
          --resume model.vpm (weights + model.vpm.opt: AdamW m/v/t, schedule step, RNG — exact continuation)
          --val-data val.txt --eval-every 50 --log train.csv
          --mask-prompt 0|1 (SFT loss only on answers, default 1 for chat data)
Sampling: --temp 0.8 --top-k 40 --top-p 0.95 --min-p 0 --penalty 1.15 --seed 42
          --mirostat 2 --tau 5 --eta 0.1 (mirostat v2 instead of top-k/top-p)
          --grammar json|json-object (constrained decoding; stops when the JSON value is complete)
Export:   --quant f16|f32|q8_0|q4_0|q4_k|q6_k (default f16; --f32 is shorthand for f32; norms stay F32;
          q4_k/q6_k quantize only tensors whose row length is a multiple of 256, others fall back to F16)
"#
    );
}

// ---------------------------------------------------------------------------
// tokenizer
// ---------------------------------------------------------------------------

fn tokenizer_cmd(argv: &[String]) {
    let a = Args::parse(argv);
    let sub = a.pos.first().cloned().unwrap_or_else(|| die("tokenizer: need train|encode|decode".into()));
    match sub.as_str() {
        "train" => {
            let data = a.req("data");
            let vocab = a.u("vocab", 1024);
            let out = a.req("out");
            let text = std::fs::read_to_string(&data).unwrap_or_else(|e| die(format!("{}: {}", data, e)));
            eprintln!("training byte-level BPE: vocab={} corpus={} bytes", vocab, text.len());
            let t0 = Instant::now();
            let tok = Tokenizer::train(&text, vocab, &[], true);
            tok.save(Path::new(&out)).unwrap_or_else(|e| die(format!("save {}: {}", out, e)));
            eprintln!(
                "vocab {} ({} merges, {} specials) in {:.2}s -> {}",
                tok.vocab_size(),
                tok.merges.len(),
                tok.specials.len(),
                t0.elapsed().as_secs_f32(),
                out
            );
        }
        "encode" => {
            let tok = load_tok(&a.req("tokenizer"));
            let text = a.req("text");
            let ids = tok.encode(&text);
            println!("{}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        }
        "decode" => {
            let tok = load_tok(&a.req("tokenizer"));
            let ids: Vec<u32> = a.req("ids").split(',').filter_map(|x| x.trim().parse().ok()).collect();
            println!("{}", tok.decode(&ids));
        }
        "encode-file" => {
            let tok = load_tok(&a.req("tokenizer"));
            let input = a.req("input");
            let out = a.req("output");
            // Tokenize in chunks cut at a boundary between a non-whitespace run
            // and a following whitespace run. BPE words never span that boundary
            // (leading whitespace is glued to the next word), so the token stream
            // is identical to a single whole-file encode, while peak memory stays
            // small instead of materializing every word of a multi-GB corpus.
            let text = std::fs::read_to_string(&input).unwrap_or_else(|e| die(format!("{}: {}", input, e)));
            let t0 = Instant::now();
            if let Some(dir) = Path::new(&out).parent() {
                if !dir.as_os_str().is_empty() {
                    let _ = std::fs::create_dir_all(dir);
                }
            }
            let file = std::fs::File::create(&out).unwrap_or_else(|e| die(format!("{}: {}", out, e)));
            let mut w = std::io::BufWriter::with_capacity(8 << 20, file);
            const CHUNK: usize = 8 << 20;
            let mut tokens = 0usize;
            let mut start = 0usize;
            let mut prev_ws = false;
            let mut flush_chunk = |tok: &Tokenizer, w: &mut std::io::BufWriter<std::fs::File>, s: &str| -> usize {
                let ids = tok.encode(s);
                for id in &ids {
                    w.write_all(&id.to_le_bytes()).unwrap_or_else(|e| die(format!("{}: {}", out, e)));
                }
                ids.len()
            };
            for (i, c) in text.char_indices() {
                let ws = c.is_whitespace();
                if ws && !prev_ws && i > start && i - start >= CHUNK {
                    tokens += flush_chunk(&tok, &mut w, &text[start..i]);
                    start = i;
                }
                prev_ws = ws;
            }
            if start < text.len() {
                tokens += flush_chunk(&tok, &mut w, &text[start..]);
            }
            w.flush().unwrap_or_else(|e| die(format!("{}: {}", out, e)));
            let secs = t0.elapsed().as_secs_f32().max(1e-6);
            eprintln!(
                "encoded {} chars -> {} tokens in {:.2}s ({:.2} MB/s) -> {}",
                text.len(),
                tokens,
                secs,
                text.len() as f64 / 1e6 / secs as f64,
                out
            );
        }
        "vocab" => {
            let tok = load_tok(&a.req("tokenizer"));
            for (i, t) in tok.tokens.iter().enumerate() {
                let s = String::from_utf8_lossy(t);
                println!("{}\t{:?}\t{}", i, s, if i < 256 { "byte" } else { "merge" });
            }
        }
        other => die(format!("tokenizer: unknown '{}'", other)),
    }
}

fn load_tok(path: &str) -> Tokenizer {
    Tokenizer::load(Path::new(path)).unwrap_or_else(|e| die(format!("tokenizer {}: {}", path, e)))
}

// ---------------------------------------------------------------------------
// model config
// ---------------------------------------------------------------------------

fn load_kv(path: &str) -> HashMap<String, String> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| die(format!("config {}: {}", path, e)));
    let mut m = HashMap::new();
    for line in text.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some((k, v)) = line.split_once('=') {
            m.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    m
}

struct CfgSrc<'a> {
    args: &'a Args,
    kv: HashMap<String, String>,
}

impl<'a> CfgSrc<'a> {
    fn new(args: &'a Args) -> Self {
        let kv = match args.get("config") {
            Some(p) => load_kv(p),
            None => HashMap::new(),
        };
        Self { args, kv }
    }

    fn s(&self, k: &str) -> Option<String> {
        self.args.get(k).map(|s| s.to_string()).or_else(|| self.kv.get(k).cloned())
    }

    fn u(&self, k: &str, d: usize) -> usize {
        self.s(k).and_then(|x| x.parse().ok()).unwrap_or(d)
    }

    fn f(&self, k: &str, d: f32) -> f32 {
        self.s(k).and_then(|x| x.parse().ok()).unwrap_or(d)
    }

    fn b(&self, k: &str, d: bool) -> bool {
        self.s(k).map(|x| x == "1" || x == "true").unwrap_or(d)
    }

    fn mask_prompt(&self) -> bool {
        self.b("mask-prompt", true)
    }

    fn model(&self, vocab: usize) -> LlamaConfig {
        let cfg = LlamaConfig {
            vocab_size: vocab,
            dim: self.u("dim", 256),
            n_layers: self.u("layers", 4),
            n_heads: self.u("heads", 8),
            n_kv_heads: self.u("kv-heads", self.u("kv_heads", 4)),
            ffn_dim: self.u("ffn", 704),
            ctx_len: self.u("ctx", 256),
            rope_base: self.f("rope-base", self.f("rope_base", 10_000.0)),
            rms_eps: self.f("eps", 1e-5),
            tie_embeddings: self.b("tie", true),
        };
        if let Err(e) = cfg.validate() {
            die(format!("bad model config: {}", e));
        }
        cfg
    }

    fn train_cfg(&self, ctx_len: usize) -> TrainConfig {
        TrainConfig {
            steps: self.u("steps", 400),
            batch: self.u("batch", 8),
            ctx: ctx_len,
            lr: self.f("lr", 3e-3),
            min_lr_ratio: self.f("min-lr-ratio", 0.1),
            warmup: self.u("warmup", 40),
            weight_decay: self.f("wd", 0.1),
            grad_clip: self.f("clip", 1.0),
            log_every: self.u("log-every", 20),
            eval_every: self.u("eval-every", 50),
            save_every: self.u("save-every", 0),
            workers: self.u("workers", 0),
            seed: self.u("seed", 1337) as u64,
            distill_alpha: self.f("alpha", 0.0),
            distill_temp: self.f("temp-distill", self.f("temp", 2.0)),
        }
    }
}

// ---------------------------------------------------------------------------
// train / distill
// ---------------------------------------------------------------------------

fn load_dataset(a: &Args, tok: &Tokenizer, ctx_len: usize, mask_prompt: bool) -> Dataset {
    // Pre-tokenized corpus: `vulpes tokenizer encode-file` -> u32 LE ids (plain LM loss).
    if let Some(tp) = a.get("tokens") {
        return Dataset::load_ids(Path::new(tp), ctx_len)
            .unwrap_or_else(|e| die(format!("tokens {}: {}", tp, e)));
    }
    let data = a.req("data");
    let path = Path::new(&data);
    let mut ds = if a.has("text") {
        Dataset::load_text(path, tok, ctx_len)
    } else {
        Dataset::load_chat(path, tok, ctx_len)
    }
    .unwrap_or_else(|e| die(format!("dataset {}: {}", data, e)));
    if !mask_prompt {
        ds.disable_mask();
    }
    ds
}

fn load_val_dataset(a: &Args, tok: &Tokenizer, ctx_len: usize, mask_prompt: bool) -> Option<Dataset> {
    let path = a.get("val-data")?;
    let p = Path::new(path);
    let mut ds = if a.has("text") {
        Dataset::load_text(p, tok, ctx_len)
    } else {
        Dataset::load_chat(p, tok, ctx_len)
    }
    .unwrap_or_else(|e| die(format!("val-data {}: {}", path, e)));
    if !mask_prompt {
        ds.disable_mask();
    }
    Some(ds)
}

/// FNV-1a 64 of a file (tokenizer fingerprint for run metadata).
fn fnv1a_file(path: &str) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    Some(format!("{:016x}", h))
}

fn write_train_log(path: &str, rep: &TrainReport) {
    let mut s = String::from("step,loss,lr,val_loss\n");
    let mut vi = 0usize;
    for (i, loss) in rep.losses.iter().enumerate() {
        let step = rep.start_step + i + 1;
        let mut vcol = String::new();
        if vi < rep.val.len() && rep.val[vi].0 == step {
            vcol = format!("{:.6}", rep.val[vi].1);
            vi += 1;
        }
        s.push_str(&format!("{},{:.6},{:.6e},{}\n", step, loss, rep.lrs[i], vcol));
    }
    if let Some(dir) = Path::new(path).parent() {
        if !dir.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(dir);
        }
    }
    if let Err(e) = std::fs::write(path, s) {
        die(format!("log {}: {}", path, e));
    }
}

fn corpus_cmd(argv: &[String]) {
    let Some(sub) = argv.first().map(|s| s.as_str()) else {
        die("usage: vulpes corpus prompts|gen|chat|fetch-ru ...".into());
    };
    let a = Args::parse(&argv[1..]);
    match sub {
        "prompts" => {
            let train = a.req("train");
            let out = a.get("out").unwrap_or("models/prompts.jsonl").to_string();
            let limit = a.u("limit", 200_000);
            match vulpes_corpus::extract_prompts(Path::new(&train), Path::new(&out), limit) {
                Ok(st) => eprintln!("stories in file: {}, prompts written: {} -> {}", st.stories, st.written, out),
                Err(e) => die(e),
            }
        }
        "chat" => {
            let src = a
                .get("teacher")
                .unwrap_or(r"C:\Work\Minerva\training\data\teacher_qwen3_4b.jsonl")
                .to_string();
            let train_out = a.get("train-out").unwrap_or("models/teacher_train.txt").to_string();
            let val_out = a.get("val-out").unwrap_or("models/teacher_val.txt").to_string();
            let n_val = a.u("val-count", 40);
            match vulpes_corpus::teacher_to_chat(Path::new(&src), Path::new(&train_out), Path::new(&val_out), n_val) {
                Ok(st) => eprintln!(
                    "stories {} (train {}, val {}), {:.2}M chars -> {}, {}",
                    st.stories,
                    st.train,
                    st.val,
                    st.chars as f64 / 1e6,
                    train_out,
                    val_out
                ),
                Err(e) => die(e),
            }
        }
        "prompts-ru" => {
            let out = a.get("out").unwrap_or("models/ru_sft_prompts.jsonl").to_string();
            let count = a.u("count", 600);
            match vulpes_corpus::write_ru_sft_prompts(Path::new(&out), count) {
                Ok(n) => eprintln!("ru SFT prompts written: {} -> {}", n, out),
                Err(e) => die(e),
            }
        }
        "gen" => corpus_gen_cmd(&a),
        "fetch-hf" => {
            let dataset = a.req("dataset");
            let config = a.get("config").unwrap_or("default").to_string();
            let split = a.get("split").unwrap_or("train").to_string();
            let field = a.get("field").unwrap_or("text").to_string();
            let out = a.get("out").unwrap_or("models/corpus_hf.txt").to_string();
            let val_out = a.get("val-out").map(PathBuf::from);
            let cfg = vulpes_corpus::HfConfig {
                dataset,
                config,
                split,
                field,
                target_mb: a.get("mb").and_then(|s| s.parse().ok()).unwrap_or(50.0),
                out: PathBuf::from(&out),
                val_out,
                val_docs: a.u("val-docs", 0),
                batch: a.u("batch", 100),
                offset_start: a.u("offset", 0),
                min_chars: a.u("min-chars", 200),
            };
            eprintln!(
                "fetch-hf: {}/{}/{} field={} target={} MB",
                cfg.dataset, cfg.config, cfg.split, cfg.field, cfg.target_mb
            );
            match vulpes_corpus::fetch_hf(&cfg) {
                Ok(st) => eprintln!(
                    "wrote {}: {} docs (train {}, val {}), {:.2} MB in {:.0}s ({} rows seen)",
                    out,
                    st.documents,
                    st.train_docs,
                    st.val_docs,
                    st.chars as f64 / 1e6,
                    st.seconds,
                    st.rows_seen
                ),
                Err(e) => die(e),
            }
        }
        "fetch-ru" => {
            let mb: f64 = a
                .get("mb")
                .and_then(|s| s.parse().ok())
                .or_else(|| a.pos.first().and_then(|s| s.parse().ok()))
                .unwrap_or(2.0);
            let out = a
                .get("out")
                .map(|s| s.to_string())
                .or_else(|| a.pos.get(1).cloned())
                .unwrap_or_else(|| "models/corpus_ru.txt".into());
            match vulpes_corpus::fetch_ru_corpus(mb, Path::new(&out)) {
                Ok(st) => eprintln!(
                    "wrote {}: {} articles, {:.2} MB ({} bytes)",
                    out,
                    st.articles,
                    st.chars as f64 / 1e6,
                    st.bytes
                ),
                Err(e) => die(e),
            }
        }
        other => die(format!("unknown corpus subcommand '{}' (try: prompts, gen, chat, fetch-ru)", other)),
    }
}

fn corpus_gen_cmd(a: &Args) {
    let host = a.get("host").unwrap_or("127.0.0.1").to_string();
    let port = a.u("port", 8091) as u16;
    let prompts = a.req("prompts");
    let out = a.req("out");
    let mut cfg = vulpes_corpus::GenConfig {
        prompts: PathBuf::from(&prompts),
        out: PathBuf::from(&out),
        target_tokens: a.u("target-tokens", 50_000_000) as u64,
        workers: a.u("workers", 2),
        max_tokens: a.u("max-tokens", 400),
        temperature: a.f("temperature", 0.8),
        top_p: a.f("top-p", 0.95),
        model_name: a.get("model-name").unwrap_or("qwen3").to_string(),
        log_every: a.u("log-every", 200),
        ..Default::default()
    };
    if let Some(s) = a.get("stop") {
        cfg.stop = s.split(',').map(|x| x.to_string()).collect();
    }
    if let Some(list) = a.get("extra-urls") {
        let per = a.u("extra-workers", 2).max(1);
        for u in list.split(',').map(|x| x.trim()).filter(|x| !x.is_empty()) {
            cfg.extra_urls.push((u.to_string(), per));
        }
    }
    if let Some(sys) = a.get("system") {
        cfg.system_prompt = Some(sys.to_string());
    }
    if let Some(path) = a.get("system-file") {
        match std::fs::read_to_string(path) {
            Ok(s) => cfg.system_prompt = Some(s.trim().to_string()),
            Err(e) => die(format!("system-file {}: {}", path, e)),
        }
    }
    if let Some(t) = a.get("template") {
        cfg.user_template = t.to_string();
    }
    if let Some(path) = a.get("template-file") {
        match std::fs::read_to_string(path) {
            Ok(s) => cfg.user_template = s.trim().to_string(),
            Err(e) => die(format!("template-file {}: {}", path, e)),
        }
    }
    cfg.chat = a.has("chat") || a.has("system") || a.has("system-file") || a.has("template") || a.has("template-file");
    if let Some(k) = a.get("api-key") {
        cfg.api_key = Some(k.to_string());
    } else if let Some(name) = a.get("api-key-env") {
        match std::env::var(name) {
            Ok(v) if !v.is_empty() => cfg.api_key = Some(v),
            _ => eprintln!("warning: env {} is empty or not set; sending without Authorization", name),
        }
    }
    cfg.min_chars = a.u("min-chars", 80);
    cfg.retries = a.u("retries", 12).max(1);
    if let Some(s) = a.get("retry-delay-ms") {
        if let Ok(ms) = s.parse::<u64>() {
            cfg.retry_delay = Duration::from_millis(ms);
        }
    }
    if let Some(s) = a.get("timeout") {
        if let Ok(secs) = s.parse::<u64>() {
            cfg.request_timeout = Duration::from_secs(secs.max(1));
        }
    }
    let mut teacher: Option<vulpes_corpus::MinervaServe> = None;
    if let Some(dir) = a.get("minerva-dir") {
        let dir = PathBuf::from(dir);
        if !vulpes_corpus::is_minerva_dir(&dir) {
            die(format!("not a Minerva checkout (missing minerva/cli.py): {}", dir.display()));
        }
        let model = PathBuf::from(a.req("teacher-model"));
        let log = a
            .get("minerva-log")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(format!("{}.minerva.log", out)));
        let mcfg = vulpes_corpus::MinervaConfig {
            dir: dir.clone(),
            python: a.get("python").unwrap_or("python").to_string(),
            model,
            host: host.clone(),
            port,
            ctx: a.u("ctx", 2048),
            threads: a.get("threads").and_then(|s| s.parse().ok()),
            bin_dir: a.get("llama-bin-dir").map(PathBuf::from),
            log_path: if a.has("no-minerva-log") { None } else { Some(log) },
        };
        eprintln!("[minerva] launching teacher through Minerva ({} -m minerva.cli serve)", mcfg.python);
        let mut srv = vulpes_corpus::MinervaServe::spawn(&mcfg).unwrap_or_else(|e| die(e));
        srv.wait_healthy(Duration::from_secs(a.u("ready-timeout", 180) as u64))
            .unwrap_or_else(|e| die(e));
        eprintln!("[minerva] teacher ready at {}", srv.url);
        cfg.url = srv.url.clone();
        teacher = Some(srv);
    } else if let Some(u) = a.get("url") {
        cfg.url = u.to_string();
    } else {
        cfg.url = format!("http://{}:{}", host, port);
    }
    ctrlc::install();
    let res = vulpes_corpus::generate(&cfg);
    ctrlc::uninstall();
    if let Some(mut s) = teacher.take() {
        eprintln!("[minerva] stopping teacher");
        s.stop();
    }
    match res {
        Ok(rep) => {
            eprintln!(
                "done: {} new prompts, {} tokens ({} total) in {:.0}s ({:.1} t/s), failed={}",
                rep.new_prompts,
                vulpes_corpus::commas(rep.new_tokens),
                vulpes_corpus::commas(rep.total_tokens),
                rep.seconds,
                rep.new_tokens as f32 / rep.seconds.max(1e-6),
                rep.failed
            );
            for (url, prompts, tokens) in &rep.per_source {
                eprintln!("  {}: {} prompts, {} tokens", url, prompts, vulpes_corpus::commas(*tokens));
            }
            if rep.interrupted {
                eprintln!("interrupted — rerun the same command to resume (completed prompts are skipped)");
            }
        }
        Err(e) => die(e),
    }
}

fn test_server_cmd(argv: &[String]) {
    let a = Args::parse(argv);
    let base = a
        .pos
        .first()
        .cloned()
        .or_else(|| a.get("url").map(|s| s.to_string()))
        .unwrap_or_else(|| "http://127.0.0.1:8080".into());
    if let Err(e) = vulpes_corpus::run_server_smoke(&base) {
        die(e);
    }
}

fn dashboard_cmd(argv: &[String]) {
    let a = Args::parse(argv);
    let cfg = dashboard::DashConfig {
        csv: PathBuf::from(a.get("csv").unwrap_or("models/stories_cont.csv")),
        log: PathBuf::from(a.get("log").unwrap_or("models/stories_cont.log")),
        corpus: a.get("corpus").map(PathBuf::from),
        corpus_target: a.u("corpus-target", 0) as u64,
        host: a.get("host").unwrap_or("127.0.0.1").to_string(),
        port: a.u("port", 8088) as u16,
        open: a.has("open"),
    };
    if let Err(e) = dashboard::serve(cfg) {
        die(e);
    }
}

fn meta_base_train(
    a: &Args,
    src: &CfgSrc,
    tok: &Tokenizer,
    ds: &Dataset,
    tcfg: &TrainConfig,
    ctx_len: usize,
) -> Vec<(String, String)> {
    let mut m: Vec<(String, String)> = vec![
        ("mode".into(), "train".into()),
        ("steps".into(), tcfg.steps.to_string()),
        ("seed".into(), tcfg.seed.to_string()),
        ("lr".into(), format!("{:e}", tcfg.lr)),
        ("batch".into(), tcfg.batch.to_string()),
        ("ctx".into(), ctx_len.to_string()),
        ("workers".into(), tcfg.workers.to_string()),
        ("save_every".into(), tcfg.save_every.to_string()),
        ("tokenizer".into(), a.req("tokenizer")),
        ("tokenizer_hash".into(), fnv1a_file(&a.req("tokenizer")).unwrap_or_default()),
        ("vocab".into(), tok.vocab_size().to_string()),
        ("data".into(), a.get("tokens").or_else(|| a.get("data")).unwrap_or("").to_string()),
        ("data_fingerprint".into(), format!("{:016x}", ds.fingerprint())),
        ("mask_prompt".into(), src.mask_prompt().to_string()),
    ];
    if let Some(r) = a.get("resume") {
        m.push(("resumed_from".into(), r.to_string()));
    }
    m
}

fn finish_meta(mut base: Vec<(String, String)>, report: &TrainReport) -> Vec<(String, String)> {
    base.push(("steps_done".into(), report.end_step.to_string()));
    base.push(("final_loss".into(), format!("{:.6}", report.losses.last().copied().unwrap_or(f32::NAN))));
    base.push(("seconds".into(), format!("{:.2}", report.seconds)));
    base.push(("interrupted".into(), report.interrupted.to_string()));
    if let Some((st, v)) = report.val.last() {
        base.push(("val_loss".into(), format!("{:.6}", v)));
        base.push(("val_step".into(), st.to_string()));
    }
    base
}

fn train_cmd(argv: &[String]) {
    raise_process_priority();
    let a = Args::parse(argv);
    let src = CfgSrc::new(&a);
    let tok = load_tok(&a.req("tokenizer"));
    let out = a.get("out").unwrap_or("models/tiny-ru.vpm").to_string();
    let mcfg = src.model(tok.vocab_size());
    let mut c = Ctx::new();
    let mut rng = Rng::new(src.u("seed", 1337) as u64);
    let model = if let Some(p) = a.get("resume") {
        let m = Llama::load(&mut c, Path::new(p)).unwrap_or_else(|e| die(format!("resume {}: {}", p, e)));
        if m.cfg.vocab_size != tok.vocab_size() {
            die(format!("resume vocab {} != tokenizer vocab {}", m.cfg.vocab_size, tok.vocab_size()));
        }
        eprintln!("resumed weights from {}", p);
        m
    } else {
        let m = Llama::init(&mut c, mcfg.clone(), &mut rng);
        eprintln!(
            "model: dim={} layers={} heads={}/{} ffn={} ctx={} params={:.2}M",
            m.cfg.dim,
            m.cfg.n_layers,
            m.cfg.n_heads,
            m.cfg.n_kv_heads,
            m.cfg.ffn_dim,
            m.cfg.ctx_len,
            m.cfg.n_params() as f64 / 1e6
        );
        m
    };
    let ctx_len = model.cfg.ctx_len;
    let ds = load_dataset(&a, &tok, ctx_len, src.mask_prompt());
    let val = load_val_dataset(&a, &tok, ctx_len, src.mask_prompt());
    eprintln!(
        "data: {} sequences x {} tokens, vocab {}{}",
        ds.len(),
        ctx_len,
        tok.vocab_size(),
        match &val {
            Some(v) => format!(", val {} sequences", v.len()),
            None => String::new(),
        }
    );
    let tcfg = src.train_cfg(ctx_len);
    // Optimizer + run state live next to the output and are picked up by `--resume`.
    let opt_in_s = a
        .get("resume")
        .map(|p| format!("{}.opt", p))
        .filter(|p| Path::new(p).exists());
    let opt_in = opt_in_s.as_deref().map(Path::new);
    let opt_out_s = format!("{}.opt", out);
    let opt_out = if a.has("no-opt-state") { None } else { Some(Path::new(opt_out_s.as_str())) };

    let meta0 = meta_base_train(&a, &src, &tok, &ds, &tcfg, ctx_len);
    let ckpt_out = out.clone();
    let ckpt_opt = opt_out_s.clone();
    let ckpt_meta = meta0.clone();
    let ckpt_opt_on = !a.has("no-opt-state");
    let save_best = a.has("save-best");
    let patience = a.u("patience", 0);
    let best_out = if let Some(stem) = out.strip_suffix(".vpm") {
        format!("{}.best.vpm", stem)
    } else {
        format!("{}.best", out)
    };
    let best_opt = format!("{}.opt", best_out);
    let mut best_val = f32::INFINITY;
    let mut best_step = 0usize;
    let mut bad_evals = 0usize;
    let mut ckpt = |step: usize, val: Option<f32>, m: &Llama, cx: &Ctx, opt: &AdamW, r: &Rng| {
        let mut meta = ckpt_meta.clone();
        meta.push(("steps_done".into(), step.to_string()));
        if let Err(e) = m.save_with_meta(cx, Path::new(&ckpt_out), &meta) {
            eprintln!("warning: checkpoint save {}: {}", ckpt_out, e);
        }
        if ckpt_opt_on {
            let st = RunState { sched_step: step, rng: r.state() };
            if let Err(e) = opt.save_state(Path::new(&ckpt_opt), &st) {
                eprintln!("warning: checkpoint opt state {}: {}", ckpt_opt, e);
            }
        }
        eprintln!("checkpoint: step {} saved -> {}", step, ckpt_out);
        if save_best {
            if let Some(v) = val {
                if v < best_val - 1e-6 {
                    best_val = v;
                    best_step = step;
                    bad_evals = 0;
                    let mut bmeta = ckpt_meta.clone();
                    bmeta.push(("steps_done".into(), step.to_string()));
                    bmeta.push(("val_loss".into(), format!("{:.6}", v)));
                    bmeta.push(("best".into(), "true".into()));
                    if let Err(e) = m.save_with_meta(cx, Path::new(&best_out), &bmeta) {
                        eprintln!("warning: best save {}: {}", best_out, e);
                    }
                    if ckpt_opt_on {
                        let st = RunState { sched_step: step, rng: r.state() };
                        if let Err(e) = opt.save_state(Path::new(&best_opt), &st) {
                            eprintln!("warning: best opt state {}: {}", best_opt, e);
                        }
                    }
                    eprintln!("best: step {} val {:.4} (ppl {:.1}) saved -> {}", step, v, v.exp(), best_out);
                } else {
                    bad_evals += 1;
                    if patience > 0 && bad_evals >= patience {
                        eprintln!(
                            "early stop: val did not improve for {} evals (best {:.4} at step {})",
                            bad_evals, best_val, best_step
                        );
                        vulpes_core::stop::request_stop();
                    }
                }
            }
        }
    };

    ctrlc::install();
    let report = if a.has("gpu") {
        gpu_train::run_gpu_train(&a, &model, &mut c, &ds, val.as_ref(), &tcfg, opt_in, opt_out, &mut ckpt)
    } else {
        train(&model, &mut c, &ds, &tcfg, None, val.as_ref(), opt_in, opt_out, Some(&mut ckpt))
    };
    ctrlc::uninstall();
    drop(ckpt);

    let meta = finish_meta(meta0, &report);
    model
        .save_with_meta(&c, Path::new(&out), &meta)
        .unwrap_or_else(|e| die(format!("save {}: {}", out, e)));
    if save_best && !report.val.is_empty() {
        let (vstep, vloss) = *report.val.last().unwrap();
        if vloss < best_val - 1e-6 {
            let mut bmeta = meta.clone();
            bmeta.push(("best".into(), "true".into()));
            if let Err(e) = model.save_with_meta(&c, Path::new(&best_out), &bmeta) {
                eprintln!("warning: best save {}: {}", best_out, e);
            }
            if ckpt_opt_on {
                if let Err(e) = std::fs::copy(Path::new(&opt_out_s), Path::new(&best_opt)) {
                    eprintln!("warning: best opt copy {}: {}", best_opt, e);
                }
            }
            eprintln!("best: final step {} val {:.4} (ppl {:.1}) saved -> {}", vstep, vloss, vloss.exp(), best_out);
        }
    }
    if let Some(p) = a.get("log") {
        write_train_log(p, &report);
        eprintln!("log: {}", p);
    }
    let last = report.losses.last().copied().unwrap_or(f32::NAN);
    if report.interrupted {
        eprintln!(
            "interrupted at step {}/{}: final loss {:.4}, saved {} + {}.opt; continue: vulpes train ... --resume {} (same --steps {})",
            report.end_step, tcfg.steps, last, out, out, out, tcfg.steps
        );
    } else {
        eprintln!(
            "done: final loss {:.4}, steps {}..{} in {:.1}s, saved {}",
            last, report.start_step, report.end_step, report.seconds, out
        );
    }
}

fn distill_cmd(argv: &[String]) {
    let a = Args::parse(argv);
    let src = CfgSrc::new(&a);
    let tok = load_tok(&a.req("tokenizer"));
    let teacher_path = a.req("teacher");
    let out = a.get("out").unwrap_or("models/tiny-ru-distilled.vpm").to_string();

    let g = read_gguf(Path::new(&teacher_path))
        .unwrap_or_else(|e| die(format!("teacher {}: {}", teacher_path, e)));
    let tcfg = g.config().unwrap_or_else(|e| die(format!("teacher config: {}", e)));
    if tcfg.vocab_size != tok.vocab_size() {
        die(format!(
            "teacher vocab {} != tokenizer vocab {} (student and teacher must share the tokenizer)",
            tcfg.vocab_size,
            tok.vocab_size()
        ));
    }
    let mut tctx = Ctx::new();
    // Move tensors out of the parsed GGUF instead of cloning them.
    let tmodel = Llama::from_tensor_map_owned(&mut tctx, tcfg.clone(), g.into_tensor_map())
        .unwrap_or_else(|e| die(format!("teacher load: {}", e)));
    let tn = tctx.len();
    eprintln!(
        "teacher: dim={} layers={} heads={}/{} vocab={}",
        tcfg.dim, tcfg.n_layers, tcfg.n_heads, tcfg.n_kv_heads, tcfg.vocab_size
    );

    let mcfg = src.model(tok.vocab_size());
    let mut c = Ctx::new();
    let mut rng = Rng::new(src.u("seed", 1337) as u64);
    let model = if let Some(p) = a.get("student") {
        let m = Llama::load(&mut c, Path::new(p)).unwrap_or_else(|e| die(format!("student {}: {}", p, e)));
        if m.cfg.vocab_size != tok.vocab_size() {
            die("student vocab != tokenizer vocab".into());
        }
        eprintln!("student: resumed from {}", p);
        m
    } else {
        let m = Llama::init(&mut c, mcfg.clone(), &mut rng);
        eprintln!("student: fresh, {:.2}M params", mcfg.n_params() as f64 / 1e6);
        m
    };
    // Teacher logits are needed for every training token: never exceed its context.
    let train_ctx = model.cfg.ctx_len.min(tcfg.ctx_len);
    if train_ctx < model.cfg.ctx_len {
        eprintln!(
            "note: teacher ctx {} < student ctx {}, training with ctx {}",
            tcfg.ctx_len, model.cfg.ctx_len, train_ctx
        );
    }
    let ds = load_dataset(&a, &tok, train_ctx, src.mask_prompt());
    let tcfg_train = src.train_cfg(train_ctx);
    let alpha = if tcfg_train.distill_alpha > 0.0 { tcfg_train.distill_alpha } else { 0.5 };
    eprintln!("distillation: alpha={} temp={}", alpha, tcfg_train.distill_temp);
    let mut teacher = Teacher { model: &tmodel, ctx: &mut tctx, n_params: tn };
    let val = load_val_dataset(&a, &tok, train_ctx, src.mask_prompt());

    let opt_in_s = a
        .get("student")
        .map(|p| format!("{}.opt", p))
        .filter(|p| Path::new(p).exists());
    let opt_in = opt_in_s.as_deref().map(Path::new);
    let opt_out_s = format!("{}.opt", out);
    let opt_out = if a.has("no-opt-state") { None } else { Some(Path::new(opt_out_s.as_str())) };
    let mut meta0: Vec<(String, String)> = vec![
        ("mode".into(), "distill".into()),
        ("steps".into(), tcfg_train.steps.to_string()),
        ("seed".into(), tcfg_train.seed.to_string()),
        ("lr".into(), format!("{:e}", tcfg_train.lr)),
        ("batch".into(), tcfg_train.batch.to_string()),
        ("ctx".into(), train_ctx.to_string()),
        ("save_every".into(), tcfg_train.save_every.to_string()),
        ("alpha".into(), alpha.to_string()),
        ("temp_distill".into(), tcfg_train.distill_temp.to_string()),
        ("teacher".into(), teacher_path.clone()),
        ("tokenizer".into(), a.req("tokenizer")),
        ("tokenizer_hash".into(), fnv1a_file(&a.req("tokenizer")).unwrap_or_default()),
        ("vocab".into(), tok.vocab_size().to_string()),
        ("data".into(), a.get("tokens").or_else(|| a.get("data")).unwrap_or("").to_string()),
        ("data_fingerprint".into(), format!("{:016x}", ds.fingerprint())),
    ];
    if let Some(p) = a.get("student") {
        meta0.push(("resumed_from".into(), p.to_string()));
    }
    let ckpt_out = out.clone();
    let ckpt_opt = opt_out_s.clone();
    let ckpt_meta = meta0.clone();
    let ckpt_opt_on = !a.has("no-opt-state");
    let mut ckpt = |step: usize, _val: Option<f32>, m: &Llama, cx: &Ctx, opt: &AdamW, r: &Rng| {
        let mut meta = ckpt_meta.clone();
        meta.push(("steps_done".into(), step.to_string()));
        if let Err(e) = m.save_with_meta(cx, Path::new(&ckpt_out), &meta) {
            eprintln!("warning: checkpoint save {}: {}", ckpt_out, e);
        }
        if ckpt_opt_on {
            let st = RunState { sched_step: step, rng: r.state() };
            if let Err(e) = opt.save_state(Path::new(&ckpt_opt), &st) {
                eprintln!("warning: checkpoint opt state {}: {}", ckpt_opt, e);
            }
        }
        eprintln!("checkpoint: step {} saved -> {}", step, ckpt_out);
    };

    ctrlc::install();
    let report = train(
        &model,
        &mut c,
        &ds,
        &tcfg_train,
        Some(&mut teacher),
        val.as_ref(),
        opt_in,
        opt_out,
        Some(&mut ckpt),
    );
    ctrlc::uninstall();
    drop(ckpt);

    let meta = finish_meta(meta0, &report);
    model
        .save_with_meta(&c, Path::new(&out), &meta)
        .unwrap_or_else(|e| die(format!("save {}: {}", out, e)));
    if let Some(p) = a.get("log") {
        write_train_log(p, &report);
        eprintln!("log: {}", p);
    }
    let last = report.losses.last().copied().unwrap_or(f32::NAN);
    if report.interrupted {
        eprintln!(
            "interrupted at step {}/{}: final loss {:.4}, saved {} + {}.opt; continue: vulpes distill ... --student {} (same --steps {})",
            report.end_step, tcfg_train.steps, last, out, out, out, tcfg_train.steps
        );
    } else {
        eprintln!(
            "done: final loss {:.4}, steps {}..{} in {:.1}s, saved {}",
            last, report.start_step, report.end_step, report.seconds, out
        );
    }
}

// ---------------------------------------------------------------------------
// inference
// ---------------------------------------------------------------------------

struct Runner {
    model: Llama,
    ctx: Ctx,
}

impl Runner {
    fn load(model_path: &str) -> Self {
        let mut ctx = Ctx::new();
        let p = Path::new(model_path);
        let is_gguf = p.extension().map(|e| e == "gguf").unwrap_or(false);
        let model = if is_gguf {
            let g = read_gguf(p).unwrap_or_else(|e| die(format!("{}: {}", model_path, e)));
            let cfg = g.config().unwrap_or_else(|e| die(format!("{}: {}", model_path, e)));
            Llama::from_tensor_map_owned(&mut ctx, cfg, g.into_tensor_map())
                .unwrap_or_else(|e| die(format!("{}: {}", model_path, e)))
        } else {
            Llama::load(&mut ctx, p).unwrap_or_else(|e| die(format!("{}: {}", model_path, e)))
        };
        Self { model, ctx }
    }
}

fn sample_opts(a: &Args) -> SampleOpts {
    SampleOpts {
        temp: a.f("temp", 0.8),
        top_k: a.u("top-k", 40),
        top_p: a.f("top-p", 0.95),
        min_p: a.f("min-p", 0.0),
        penalty: a.f("penalty", 1.15),
    }
}

/// Prefill `prefill` at cache.len, then decode up to `max_new` tokens with the KV cache.
/// `history` holds all tokens seen so far (for the repetition penalty) and is extended in place.
/// Generated visible text is streamed to stdout.
fn sampler_from_args(a: &Args) -> Sampler {
    let opts = sample_opts(a);
    if a.u("mirostat", 0) == 2 {
        Sampler::new(opts).with_mirostat(a.f("tau", 5.0), a.f("eta", 0.1))
    } else {
        Sampler::new(opts)
    }
}

fn generate_cached(
    r: &mut Runner,
    tok: &Tokenizer,
    cache: &mut KvCache,
    prefill: &[u32],
    history: &mut Vec<u32>,
    max_new: usize,
    sampler: &mut Sampler,
    grammar: &mut Option<JsonGrammar>,
    rng: &mut Rng,
    emit: bool,
) -> Vec<u32> {
    let v = r.model.cfg.vocab_size;
    let ctx_len = r.model.cfg.ctx_len;
    let pos0 = cache.len;
    let out = r.model.forward_cached(&r.ctx, cache, prefill, pos0);
    history.extend_from_slice(prefill);
    let mut last: Vec<f32> = out.data[out.data.len() - v..].to_vec();
    let mut generated = Vec::new();
    let mut printed = 0usize;
    let mut bytes: Vec<u8> = Vec::new();

    for _ in 0..max_new {
        // Grammar-constrained decoding: stop as soon as the root value is complete,
        // otherwise mask every token whose bytes would violate the grammar.
        if let Some(g) = grammar.as_ref() {
            if g.accepting() {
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
        history.push(next);
        if let Some(t) = tok.tokens.get(next as usize) {
            bytes.extend_from_slice(t);
        }
        if emit {
            flush_utf8(&bytes, &mut printed);
        }
        // Sliding window: when the context is full, drop the older half and rebase the cache.
        if cache.len + 1 > ctx_len {
            let drop = (ctx_len / 2).max(1).min(cache.len);
            cache.shift(drop, r.model.cfg.rope_base);
            history.drain(..drop);
        }
        let pos = cache.len;
        let out = r.model.forward_cached(&r.ctx, cache, &[next], pos);
        history.push(next);
        last = out.data[out.data.len() - v..].to_vec();
    }
    generated
}

/// Mask logits of tokens that would break the JSON grammar. Special tokens are
/// always masked (the grammar ends the loop at the accepting state).
fn mask_for_grammar(g: &JsonGrammar, tok: &Tokenizer, logits: &mut [f32]) {
    for id in 0..tok.tokens.len().min(logits.len()) {
        if tok.is_special(id as u32) {
            logits[id] = f32::NEG_INFINITY;
            continue;
        }
        let mut test = g.clone();
        let ok = tok.tokens[id].iter().all(|&b| test.feed(b));
        if !ok {
            logits[id] = f32::NEG_INFINITY;
        }
    }
}

fn grammar_from_args(a: &Args) -> Option<JsonGrammar> {
    match a.get("grammar") {
        None => None,
        Some("json") => Some(JsonGrammar::new()),
        Some("json-object") => Some(JsonGrammar::object()),
        Some(other) => die(format!("unknown grammar '{}' (supported: json, json-object)", other)),
    }
}

fn generate_cmd(argv: &[String]) {
    let a = Args::parse(argv);
    let tok = load_tok(&a.req("tokenizer"));
    let mut r = Runner::load(&a.req("model"));
    let prompt = a.req("prompt");
    let max_new = a.u("tokens", 120);
    let mut sampler = sampler_from_args(&a);
    let mut grammar = grammar_from_args(&a);

    let prompt_ids = if a.has("raw") { tok.encode(&prompt) } else { tok.chat_prompt(&prompt) };
    let ctx_len = r.model.cfg.ctx_len;
    let mut cache = KvCache::new(&r.model.cfg);
    let mut history: Vec<u32> = Vec::new();
    let prefill: &[u32] = if prompt_ids.len() > ctx_len {
        &prompt_ids[prompt_ids.len() - ctx_len..]
    } else {
        &prompt_ids[..]
    };
    print!("{}", prompt);
    io::stdout().flush().ok();
    let mut rng = Rng::new(a.u("seed", 42) as u64);
    generate_cached(&mut r, &tok, &mut cache, prefill, &mut history, max_new, &mut sampler, &mut grammar, &mut rng, true);
    println!();
    if a.has("ids") {
        println!("ids: {}", history.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    }
}

/// Print the valid UTF-8 prefix not yet printed.
fn flush_utf8(bytes: &[u8], printed: &mut usize) {
    if *printed >= bytes.len() {
        return;
    }
    match std::str::from_utf8(&bytes[*printed..]) {
        Ok(s) => {
            print!("{}", s);
            *printed = bytes.len();
        }
        Err(e) => {
            let valid = e.valid_up_to();
            if valid > 0 {
                let s = std::str::from_utf8(&bytes[*printed..*printed + valid]).unwrap();
                print!("{}", s);
                *printed += valid;
            }
        }
    }
    io::stdout().flush().ok();
}

fn chat_cmd(argv: &[String]) {
    let a = Args::parse(argv);
    let tok = load_tok(&a.req("tokenizer"));
    let mut r = Runner::load(&a.req("model"));
    let max_new = a.u("tokens", 120);
    let mut sampler = sampler_from_args(&a);
    let ctx_len = r.model.cfg.ctx_len;
    let mut rng = Rng::new(a.u("seed", 42) as u64);
    let mut cache = KvCache::new(&r.model.cfg);
    let mut history: Vec<u32> = Vec::new();
    let stdin = io::stdin();
    println!("VULPES chat (KV cache). Ctrl+C to exit.");
    loop {
        print!("you> ");
        io::stdout().flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut turn = vec![tok.user];
        turn.extend(tok.encode(line));
        turn.push(tok.assistant);
        if turn.len() > ctx_len {
            turn = turn[turn.len() - ctx_len..].to_vec();
        }
        // Slide the window until the turn fits; cache.len == history.len always holds.
        while history.len() + turn.len() > ctx_len && !history.is_empty() {
            let over = history.len() + turn.len() - ctx_len;
            let drop = over.max(1).min(history.len());
            cache.shift(drop, r.model.cfg.rope_base);
            history.drain(..drop);
        }
        print!("bot> ");
        io::stdout().flush().ok();
        let mut grammar = grammar_from_args(&a);
        generate_cached(&mut r, &tok, &mut cache, &turn, &mut history, max_new, &mut sampler, &mut grammar, &mut rng, true);
        // Record the turn boundary in the cache so the next turn continues cleanly.
        if cache.len + 1 > ctx_len {
            let drop = (ctx_len / 2).max(1).min(cache.len);
            cache.shift(drop, r.model.cfg.rope_base);
            history.drain(..drop);
        }
        if cache.len < ctx_len {
            let pos = cache.len;
            r.model.forward_cached(&r.ctx, &mut cache, &[tok.eos], pos);
            history.push(tok.eos);
        }
        println!();
    }
}

/// Parse a probe file: pairs of lines `Q: question` / `K: keyword1, keyword2, ...`.
fn parse_probes(text: &str) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    let mut pending_q: Option<String> = None;
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(q) = line.strip_prefix("Q:") {
            pending_q = Some(q.trim().to_string());
        } else if let Some(k) = line.strip_prefix("K:") {
            if let Some(q) = pending_q.take() {
                let keys: Vec<String> = k
                    .split(',')
                    .map(|s| s.trim().to_lowercase())
                    .filter(|s| !s.is_empty())
                    .collect();
                out.push((q, keys));
            }
        }
    }
    out
}

/// Generation-based quality probe: a hit if any keyword is a substring of the answer.
fn run_probes(r: &mut Runner, tok: &Tokenizer, path: &str, max_new: usize, temp: f32, seed: u64) -> (usize, usize) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| die(format!("probe {}: {}", path, e)));
    let probes = parse_probes(&text);
    if probes.is_empty() {
        die(format!("probe {}: no Q:/K: pairs", path));
    }
    let ctx_len = r.model.cfg.ctx_len;
    let mut hits = 0usize;
    for (q, keys) in &probes {
        let prompt_ids = tok.chat_prompt(q);
        let mut cache = KvCache::new(&r.model.cfg);
        let mut history: Vec<u32> = Vec::new();
        let prefill: &[u32] = if prompt_ids.len() > ctx_len {
            &prompt_ids[prompt_ids.len() - ctx_len..]
        } else {
            &prompt_ids[..]
        };
        let mut rng = Rng::new(seed);
        let opts = SampleOpts { temp, top_k: 40, top_p: 0.95, min_p: 0.0, penalty: 1.15 };
        let mut sampler = Sampler::new(opts);
        let mut grammar = None;
        let gen = generate_cached(r, tok, &mut cache, prefill, &mut history, max_new, &mut sampler, &mut grammar, &mut rng, false);
        let ans = tok.decode_visible(&gen);
        let low = ans.to_lowercase();
        let hit = keys.iter().any(|k| low.contains(k.as_str()));
        if hit {
            hits += 1;
        }
        let shown: String = ans.replace('\n', " ").chars().take(70).collect();
        println!(
            "[{}] {} => {}  (keys: {})",
            if hit { "hit " } else { "miss" },
            q,
            shown,
            keys.join(", ")
        );
    }
    let total = probes.len();
    println!("probes: {}/{} hit ({:.0}%)", hits, total, 100.0 * hits as f32 / total as f32);
    (hits, total)
}

fn eval_cmd(argv: &[String]) {
    let a = Args::parse(argv);
    let src = CfgSrc::new(&a);
    let tok = load_tok(&a.req("tokenizer"));
    let mut r = Runner::load(&a.req("model"));
    if let Some(pp) = a.get("probe") {
        run_probes(&mut r, &tok, pp, a.u("tokens", 48), a.f("temp", 0.2), a.u("seed", 42) as u64);
        return;
    }
    let ctx_len = a.u("ctx", r.model.cfg.ctx_len).min(r.model.cfg.ctx_len);
    let ds = if let Some(tp) = a.get("tokens") {
        Dataset::load_ids(Path::new(tp), ctx_len).unwrap_or_else(|e| die(format!("tokens {}: {}", tp, e)))
    } else {
        let data = a
            .get("val-data")
            .or_else(|| a.get("data"))
            .unwrap_or_else(|| die("eval needs --val-data <file> (or --tokens <file>)".into()))
            .to_string();
        let path = Path::new(&data);
        let mut ds = if a.has("text") {
            Dataset::load_text(path, &tok, ctx_len)
        } else {
            Dataset::load_chat(path, &tok, ctx_len)
        }
        .unwrap_or_else(|e| die(format!("dataset {}: {}", data, e)));
        if !src.mask_prompt() {
            ds.disable_mask();
        }
        ds
    };
    if ds.is_empty() {
        die(format!("no windows of length {} (corpus too short for ctx {})", ctx_len, ctx_len));
    }
    let t0 = Instant::now();
    let loss = eval_loss(&r.model, &mut r.ctx, &ds);
    let secs = t0.elapsed().as_secs_f32().max(1e-6);
    let toks = ds.len() * ctx_len;
    println!(
        "val loss {:.4}  ppl {:.2}  sequences {}  ctx {}  tokens {}  ({:.0} tok/s)",
        loss,
        loss.exp(),
        ds.len(),
        ctx_len,
        toks,
        toks as f32 / secs
    );
}

/// Inference throughput: prefill at several lengths and per-token decode speed.
fn bench_cmd(argv: &[String]) {
    let a = Args::parse(argv);
    let tok = load_tok(&a.req("tokenizer"));
    let mut r = Runner::load(&a.req("model"));
    let cfg = r.model.cfg.clone();
    let v = cfg.vocab_size;
    let prompt = a.get("prompt").unwrap_or("Привет!").to_string();
    let prompt_ids = if a.has("raw") { tok.encode(&prompt) } else { tok.chat_prompt(&prompt) };
    if prompt_ids.is_empty() {
        die("bench: empty prompt".into());
    }
    println!(
        "model: dim={} layers={} ctx={} vocab={} pool_threads={}",
        cfg.dim,
        cfg.n_layers,
        cfg.ctx_len,
        v,
        vulpes_core::pool::pool().size()
    );
    for len in [16usize, 64, 128, 256, 512, 1024] {
        if len > cfg.ctx_len {
            continue;
        }
        let seq: Vec<u32> = (0..len).map(|i| prompt_ids[i % prompt_ids.len()] % v as u32).collect();
        let reps = if len <= 128 {
            5
        } else if len <= 512 {
            2
        } else {
            1
        };
        let mut best = f32::MAX;
        for _ in 0..reps {
            let mut cache = KvCache::new(&cfg);
            let t0 = Instant::now();
            let out = r.model.forward_cached(&r.ctx, &mut cache, &seq, 0);
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            std::hint::black_box(&out);
            if ms < best {
                best = ms;
            }
        }
        println!("prefill len {:>4}: {:>8.1} ms  {:>8.0} tok/s", len, best, len as f32 / (best / 1000.0));
    }
    // Decode: greedy steps without early stop, to measure raw per-token throughput.
    let gen = a.u("tokens", 64);
    let prefill: Vec<u32> = if prompt_ids.len() > cfg.ctx_len {
        prompt_ids[prompt_ids.len() - cfg.ctx_len..].to_vec()
    } else {
        prompt_ids.clone()
    };
    let mut cache = KvCache::new(&cfg);
    let out = r.model.forward_cached(&r.ctx, &mut cache, &prefill, 0);
    let mut last: Vec<f32> = out.data[out.data.len() - v..].to_vec();
    let mut history = prefill.clone();
    let mut sampler = Sampler::new(SampleOpts { temp: 0.0, ..Default::default() });
    let mut rng = Rng::new(7);
    let mut produced = 0usize;
    let t0 = Instant::now();
    for _ in 0..gen {
        let recent = &history[history.len().saturating_sub(64)..];
        let next = sampler.next(&last, recent, &mut rng);
        if cache.len + 1 > cfg.ctx_len {
            let drop = (cfg.ctx_len / 2).max(1).min(cache.len);
            cache.shift(drop, cfg.rope_base);
            history.drain(..drop);
        }
        let pos = cache.len;
        let out = r.model.forward_cached(&r.ctx, &mut cache, &[next], pos);
        history.push(next);
        last = out.data[out.data.len() - v..].to_vec();
        produced += 1;
    }
    let ms = t0.elapsed().as_secs_f32() * 1000.0;
    println!(
        "decode: {} tokens in {:.1} ms = {:.0} tok/s",
        produced,
        ms,
        produced as f32 / (ms / 1000.0).max(1e-6)
    );
}

fn serve_cmd(argv: &[String]) {
    let a = Args::parse(argv);
    let tok = load_tok(&a.req("tokenizer"));
    let model = a.req("model");
    let host = a.get("host").unwrap_or("127.0.0.1").to_string();
    let port = a.u("port", 8080) as u16;
    server::run(&model, &tok, &host, port);
}

// ---------------------------------------------------------------------------
// export / inspect
// ---------------------------------------------------------------------------

fn export_cmd(argv: &[String]) {
    let a = Args::parse(argv);
    let tok = load_tok(&a.req("tokenizer"));
    let model_path = a.req("model");
    let out = a.req("out");
    let mut c = Ctx::new();
    let model = Llama::load(&mut c, Path::new(&model_path))
        .unwrap_or_else(|e| die(format!("model {}: {}", model_path, e)));
    if model.cfg.vocab_size != tok.vocab_size() {
        die(format!(
            "model vocab {} != tokenizer vocab {}",
            model.cfg.vocab_size,
            tok.vocab_size()
        ));
    }
    let quant = if a.has("f32") {
        Quant::F32
    } else {
        let q = a.get("quant").unwrap_or("f16");
        Quant::from_name(q).unwrap_or_else(|| die(format!("unknown --quant '{}' (f16, f32, q8_0, q4_0, q4_k, q6_k)", q)))
    };
    let name = a.get("name").unwrap_or("vulpes-tiny-ru").to_string();
    let meta = llama_meta(&model.cfg, &tok, &name, quant.file_type());
    let tensors = model_tensors(&c, &model);
    write_gguf(Path::new(&out), &meta, &tensors, quant)
        .unwrap_or_else(|e| die(format!("write {}: {}", out, e)));
    let bytes = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
    eprintln!(
        "exported {} ({} tensors, {:.2} MB, {})",
        out,
        tensors.len(),
        bytes as f64 / 1e6,
        quant.name()
    );
}

/// Function-preserving depth expansion: append `--add-layers N` new transformer
/// blocks whose output projections are zero, so every new block is identity
/// (`x + 0 + 0 = x`). Existing weights are copied verbatim; logits at step 0 are
/// identical to the source model. Model config comes from the source checkpoint.
fn expand_cmd(argv: &[String]) {
    let a = Args::parse(argv);
    let src_path = a.req("model");
    let out = a.req("out");
    let add_layers = a.u("add-layers", 5);
    if add_layers == 0 {
        die("--add-layers must be > 0".into());
    }
    let mut c_src = Ctx::new();
    let (src, mut meta) = Llama::load_with_meta(&mut c_src, Path::new(&src_path))
        .unwrap_or_else(|e| die(format!("load {}: {}", src_path, e)));
    let mut ncfg = src.cfg.clone();
    ncfg.n_layers += add_layers;
    ncfg.validate().unwrap_or_else(|e| die(format!("expanded config: {}", e)));
    let mut c_dst = Ctx::new();
    let mut rng = Rng::new(a.u("seed", 1337) as u64);
    let dst = Llama::init(&mut c_dst, ncfg.clone(), &mut rng);
    let src_map: HashMap<String, usize> = src.param_list().into_iter().collect();
    let mut copied = 0usize;
    let mut zeroed = 0usize;
    for (name, did) in dst.param_list() {
        if let Some(&sid) = src_map.get(&name) {
            let data = c_src.data(sid).data.clone();
            if c_dst.data(did).data.len() != data.len() {
                die(format!("shape mismatch for {}", name));
            }
            c_dst.nodes[did].data.data = data;
            copied += 1;
        } else if name.ends_with(".weight") && !name.ends_with("_norm.weight") {
            for v in c_dst.nodes[did].data.data.iter_mut() {
                *v = 0.0;
            }
            zeroed += 1;
        }
    }
    meta.push(("expanded_from".into(), src_path.clone()));
    meta.push(("added_layers".into(), add_layers.to_string()));
    dst.save_with_meta(&c_dst, Path::new(&out), &meta)
        .unwrap_or_else(|e| die(format!("save {}: {}", out, e)));
    eprintln!(
        "expanded {} -> {}: layers {} -> {}, params {:.2}M -> {:.2}M (copied {} tensors, zeroed {} new matrices)",
        src_path,
        out,
        src.cfg.n_layers,
        ncfg.n_layers,
        src.cfg.n_params() as f64 / 1e6,
        ncfg.n_params() as f64 / 1e6,
        copied,
        zeroed
    );
}

fn dump_tensor_cmd(argv: &[String]) {
    let a = Args::parse(argv);
    let path = a.req("model");
    let name = a.req("name");
    let out = a.req("out");
    let g = read_gguf(Path::new(&path)).unwrap_or_else(|e| die(format!("{}: {}", path, e)));
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| die(format!("tensor '{}' not found", name)));
    let mut bytes = Vec::with_capacity(t.data.len() * 4);
    for v in &t.data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&out, &bytes).unwrap_or_else(|e| die(format!("write {}: {}", out, e)));
    eprintln!(
        "dumped {} ({:?}, {} values, {}) -> {}",
        t.name,
        t.dims,
        t.data.len(),
        ggml_type_name(t.ty),
        out
    );
}

fn inspect_cmd(argv: &[String]) {
    let a = Args::parse(argv);
    let path = a.req("model");
    let p = PathBuf::from(&path);
    if p.extension().map(|e| e == "gguf").unwrap_or(false) {
        let g = read_gguf(&p).unwrap_or_else(|e| die(format!("{}: {}", path, e)));
        println!("GGUF {}", path);
        for k in [
            "general.architecture",
            "general.name",
            "llama.context_length",
            "llama.embedding_length",
            "llama.block_count",
            "llama.attention.head_count",
            "llama.attention.head_count_kv",
            "llama.feed_forward_length",
            "llama.rope.freq_base",
        ] {
            match g.meta.get(k) {
                Some(MetaValue::Str(s)) => println!("  {} = {}", k, s),
                Some(MetaValue::U32(v)) => println!("  {} = {}", k, v),
                Some(MetaValue::F32(v)) => println!("  {} = {}", k, v),
                _ => {}
            }
        }
        let n_tok = match g.meta.get("tokenizer.ggml.tokens") {
            Some(MetaValue::ArrStr(v)) => v.len(),
            _ => 0,
        };
        let total: usize = g.tensors.iter().map(|t| t.data.len()).sum();
        println!("  tensors = {}  params = {:.2}M  vocab = {}", g.tensors.len(), total as f64 / 1e6, n_tok);
        for t in g.tensors.iter().take(8) {
            println!("    {:<28} {:?}  {}", t.name, t.dims, ggml_type_name(t.ty));
        }
        let mut by_type: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
        for t in &g.tensors {
            *by_type.entry(ggml_type_name(t.ty)).or_insert(0) += 1;
        }
        let summary: Vec<String> = by_type.iter().map(|(k, v)| format!("{} x{}", k, v)).collect();
        println!("  types = {}", summary.join(", "));
    } else {
        let mut c = Ctx::new();
        let (m, meta) = Llama::load_with_meta(&mut c, &p).unwrap_or_else(|e| die(format!("{}: {}", path, e)));
        println!("VULPES checkpoint {}", path);
        println!("  vocab = {}", m.cfg.vocab_size);
        println!("  dim = {}  layers = {}  heads = {}/{}  ffn = {}", m.cfg.dim, m.cfg.n_layers, m.cfg.n_heads, m.cfg.n_kv_heads, m.cfg.ffn_dim);
        println!("  ctx = {}  rope_base = {}  eps = {}", m.cfg.ctx_len, m.cfg.rope_base, m.cfg.rms_eps);
        println!("  tie_embeddings = {}", m.cfg.tie_embeddings);
        println!("  params = {:.2}M", m.cfg.n_params() as f64 / 1e6);
        println!("  tensors = {}", m.param_list().len());
        if !meta.is_empty() {
            println!("  training metadata:");
            for (k, v) in &meta {
                println!("    {} = {}", k, v);
            }
        }
    }
}

#[cfg(test)]
mod probe_tests {
    use super::parse_probes;

    #[test]
    fn parses_probe_pairs() {
        let text = "# comment\nQ: Привет!\nK: привет, здравствуй\n\nQ: Столица?\nK: Москва\nK: игнор без вопроса\nQ: Без ключей\n";
        let p = parse_probes(text);
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].0, "Привет!");
        assert_eq!(p[0].1, vec!["привет".to_string(), "здравствуй".to_string()]);
        assert_eq!(p[1].0, "Столица?");
        assert_eq!(p[1].1, vec!["москва".to_string()]);
    }
}
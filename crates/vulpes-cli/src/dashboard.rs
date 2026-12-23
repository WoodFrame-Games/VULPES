//! Live training dashboard: a small HTTP server (std::net) on localhost that
//! serves an embedded HTML/JS page and a JSON snapshot of training metrics parsed
//! from the live training log + CSV log (and optionally the teacher corpus file).
//! No external crates, no external assets.

use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use vulpes_corpus::json::{quote, Json};

const HTML: &str = include_str!("dashboard.html");
const TEACHER_CONFIG_PATH: &str = "models/_dashboard_config.json";
const TEACHER_LOG_PATH: &str = "models/teacher_ui.log";
const TEACHER_PID_PATH: &str = "models/teacher_ui.pid";
const SFT_LOG_PATH: &str = "models/ru_sft.log";
const SFT_CSV_PATH: &str = "models/ru_sft.csv";

fn pid_alive(pid: u32) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let out = Command::new("tasklist")
            .args(["/FI", &format!("PID eq {}", pid), "/NH"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .creation_flags(0x0800_0000)
            .output();
        match out {
            Ok(o) => String::from_utf8_lossy(&o.stdout).contains(&pid.to_string()),
            Err(_) => false,
        }
    }
    #[cfg(not(windows))]
    {
        std::path::Path::new(&format!("/proc/{}", pid)).exists()
    }
}

fn read_pid_file() -> Option<u32> {
    std::fs::read_to_string(TEACHER_PID_PATH).ok()?.trim().parse().ok()
}

fn kill_pid_tree(pid: u32) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = Command::new("taskkill")
            .args(["/PID", &pid.to_string(), "/T", "/F"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(0x0800_0000)
            .status();
    }
    #[cfg(not(windows))]
    {
        let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
    }
}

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
    key: (String, u64, u128),
    stories: u64,
    tokens: u64,
}

/// Settings for the teacher corpus generator, editable from the dashboard UI.
#[derive(Clone)]
struct TeacherConfig {
    url: String,
    api_key: String,
    model: String,
    corpus_path: String,
    corpus_target: u64,
    prompts_path: String,
    prompts_count: usize,
    workers: usize,
    system_prompt: String,
    template: String,
    // Training-on-teacher-corpus settings (second stage).
    train_base: String,
    train_tokenizer: String,
    train_config: String,
    train_steps: usize,
    train_lr: f64,
    train_out: String,
    train_val_count: usize,
}

impl Default for TeacherConfig {
    fn default() -> Self {
        Self {
            url: "https://api.samp.team/v1".into(),
            api_key: String::new(),
            model: "deepseek-v4.1-flash-1214".into(),
            corpus_path: r"C:\Work\Minerva\training\data\teacher_deepseek_ru.jsonl".into(),
            corpus_target: 100_000,
            prompts_path: r"models\ru_sft_prompts.jsonl".into(),
            prompts_count: 1000,
            workers: 8,
            system_prompt: "Ты — учитель для маленькой языковой модели. Отвечай по-русски просто, понятно и кратко (3–6 предложений), без лишних рассуждений и без вопросов к пользователю.".into(),
            template: "{prompt}".into(),
            train_base: r"models\ru-base.best.vpm".into(),
            train_tokenizer: r"models\ru_base.vbt".into(),
            train_config: r"configs\ru-sft.kv".into(),
            train_steps: 400,
            train_lr: 1e-3,
            train_out: r"models\ru-sft.vpm".into(),
            train_val_count: 30,
        }
    }
}

impl TeacherConfig {
    fn load(path: &Path) -> Option<Self> {
        let bytes = std::fs::read(path).ok()?;
        let j = Json::parse(&String::from_utf8_lossy(&bytes)).ok()?;
        let mut c = TeacherConfig::default();
        let s = |k: &str| j.get(k).and_then(|v| v.as_str()).map(|x| x.to_string());
        if let Some(v) = s("url") { c.url = v; }
        if let Some(v) = s("api_key") { c.api_key = v; }
        if let Some(v) = s("model") { c.model = v; }
        if let Some(v) = s("corpus_path") { c.corpus_path = v; }
        if let Some(v) = j.get("corpus_target").and_then(|v| v.as_u64()) { c.corpus_target = v; }
        if let Some(v) = s("prompts_path") { c.prompts_path = v; }
        if let Some(v) = j.get("prompts_count").and_then(|v| v.as_u64()) { c.prompts_count = v as usize; }
        if let Some(v) = j.get("workers").and_then(|v| v.as_u64()) { c.workers = v as usize; }
        if let Some(v) = s("system_prompt") { c.system_prompt = v; }
        if let Some(v) = s("template") { c.template = v; }
        if let Some(v) = s("train_base") { c.train_base = v; }
        if let Some(v) = s("train_tokenizer") { c.train_tokenizer = v; }
        if let Some(v) = s("train_config") { c.train_config = v; }
        if let Some(v) = j.get("train_steps").and_then(|v| v.as_u64()) { c.train_steps = v as usize; }
        if let Some(v) = j.get("train_lr").and_then(|v| v.as_f64()) { c.train_lr = v; }
        if let Some(v) = s("train_out") { c.train_out = v; }
        if let Some(v) = j.get("train_val_count").and_then(|v| v.as_u64()) { c.train_val_count = v as usize; }
        Some(c)
    }

    fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(dir) = path.parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {}", dir.display(), e))?;
            }
        }
        let body = format!(
            "{{\n  \"url\": {},\n  \"api_key\": {},\n  \"model\": {},\n  \"corpus_path\": {},\n  \"corpus_target\": {},\n  \"prompts_path\": {},\n  \"prompts_count\": {},\n  \"workers\": {},\n  \"system_prompt\": {},\n  \"template\": {},\n  \"train_base\": {},\n  \"train_tokenizer\": {},\n  \"train_config\": {},\n  \"train_steps\": {},\n  \"train_lr\": {},\n  \"train_out\": {},\n  \"train_val_count\": {}\n}}\n",
            quote(&self.url),
            quote(&self.api_key),
            quote(&self.model),
            quote(&self.corpus_path),
            self.corpus_target,
            quote(&self.prompts_path),
            self.prompts_count,
            self.workers,
            quote(&self.system_prompt),
            quote(&self.template),
            quote(&self.train_base),
            quote(&self.train_tokenizer),
            quote(&self.train_config),
            self.train_steps,
            self.train_lr,
            quote(&self.train_out),
            self.train_val_count
        );
        std::fs::write(path, body).map_err(|e| format!("write {}: {}", path.display(), e))
    }
}

struct TeacherRuntime {
    cfg: TeacherConfig,
    child: Option<Child>,
    exit: Option<String>,
    log_path: PathBuf,
}

impl TeacherRuntime {
    fn refresh(&mut self) {
        if let Some(child) = self.child.as_mut() {
            match child.try_wait() {
                Ok(Some(st)) => {
                    self.exit = Some(format!("{}", st));
                    self.child = None;
                    let _ = std::fs::remove_file(TEACHER_PID_PATH);
                }
                Ok(None) => {}
                Err(e) => {
                    self.exit = Some(format!("wait error: {}", e));
                    self.child = None;
                    let _ = std::fs::remove_file(TEACHER_PID_PATH);
                }
            }
        }
    }

    fn running(&mut self) -> Option<u32> {
        self.refresh();
        if let Some(c) = self.child.as_ref() {
            return Some(c.id());
        }
        // Teacher may have been started outside the dashboard (CLI): use the pid file.
        if let Some(pid) = read_pid_file() {
            if pid_alive(pid) {
                return Some(pid);
            }
            let _ = std::fs::remove_file(TEACHER_PID_PATH);
        }
        None
    }

    fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            kill_pid_tree(child.id());
            let _ = child.kill();
            let _ = child.wait();
            let _ = std::fs::remove_file(TEACHER_PID_PATH);
            self.exit = Some("stopped".into());
            return;
        }
        if let Some(pid) = read_pid_file() {
            if pid_alive(pid) {
                kill_pid_tree(pid);
                self.exit = Some("stopped".into());
            }
            let _ = std::fs::remove_file(TEACHER_PID_PATH);
        }
    }

    fn start(&mut self) -> Result<u32, String> {
        if let Some(pid) = self.running() {
            return Err(format!("учитель уже запущен (PID {})", pid));
        }
        let c = &self.cfg;
        if !(c.url.starts_with("http://") || c.url.starts_with("https://")) {
            return Err("эндпоинт должен начинаться с http:// или https://".into());
        }
        if c.model.trim().is_empty() {
            return Err("укажите модель".into());
        }
        if c.corpus_path.trim().is_empty() {
            return Err("укажите путь к корпусу".into());
        }
        if c.prompts_path.trim().is_empty() {
            return Err("укажите путь к файлу промптов".into());
        }
        if c.corpus_target == 0 {
            return Err("цель корпуса должна быть больше 0".into());
        }
        let exe = std::env::current_exe().map_err(|e| format!("current_exe: {}", e))?;
        if let Some(dir) = self.log_path.parent() {
            if !dir.as_os_str().is_empty() {
                std::fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {}", dir.display(), e))?;
            }
        }
        let log = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&self.log_path)
            .map_err(|e| format!("open {}: {}", self.log_path.display(), e))?;
        let log2 = log.try_clone().map_err(|e| format!("clone log: {}", e))?;
        let mut cmd = Command::new(exe);
        cmd.arg("corpus")
            .arg("gen")
            .arg("--prompts")
            .arg(&c.prompts_path)
            .arg("--out")
            .arg(&c.corpus_path)
            .arg("--target-tokens")
            .arg(c.corpus_target.to_string())
            .arg("--workers")
            .arg(c.workers.clamp(1, 32).to_string())
            .arg("--log-every")
            .arg("25")
            .arg("--url")
            .arg(&c.url)
            .arg("--model-name")
            .arg(&c.model)
            .arg("--chat")
            .arg("--min-chars")
            .arg("40")
            .arg("--retries")
            .arg("12")
            .arg("--retry-delay-ms")
            .arg("2000")
            .arg("--timeout")
            .arg("120");
        if !c.api_key.trim().is_empty() {
            cmd.env("VULPES_TEACHER_KEY", &c.api_key);
            cmd.arg("--api-key-env").arg("VULPES_TEACHER_KEY");
        }
        if !c.system_prompt.trim().is_empty() {
            cmd.arg("--system").arg(&c.system_prompt);
        }
        if !c.template.trim().is_empty() {
            cmd.arg("--template").arg(&c.template);
        }
        cmd.stdin(Stdio::null()).stdout(Stdio::from(log)).stderr(Stdio::from(log2));
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }
        let child = cmd.spawn().map_err(|e| format!("запуск учителя: {}", e))?;
        let pid = child.id();
        let _ = std::fs::write(TEACHER_PID_PATH, pid.to_string());
        self.child = Some(child);
        self.exit = None;
        Ok(pid)
    }
}

struct TrainRuntime {
    child: Option<Child>,
    exit: Option<String>,
}

impl TrainRuntime {
    fn refresh(&mut self) {
        if let Some(child) = self.child.as_mut() {
            match child.try_wait() {
                Ok(Some(st)) => {
                    self.exit = Some(format!("{}", st));
                    self.child = None;
                }
                Ok(None) => {}
                Err(e) => {
                    self.exit = Some(format!("wait error: {}", e));
                    self.child = None;
                }
            }
        }
    }

    fn running(&mut self) -> Option<u32> {
        self.refresh();
        self.child.as_ref().map(|c| c.id())
    }

    fn stop(&mut self) {
        if let Some(mut child) = self.child.take() {
            #[cfg(windows)]
            {
                use std::os::windows::process::CommandExt;
                let pid = child.id().to_string();
                let _ = Command::new("taskkill")
                    .args(["/PID", &pid, "/T", "/F"])
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .creation_flags(0x0800_0000)
                    .status();
            }
            let _ = child.kill();
            let _ = child.wait();
            self.exit = Some("stopped".into());
        }
    }
}

struct DashState {
    cfg: DashConfig,
    corpus_cache: Mutex<Option<CorpusCache>>,
    teacher: Mutex<TeacherRuntime>,
    train: Mutex<TrainRuntime>,
    /// Which run the charts show: "base" (CLI --log/--csv) or "sft" (models/ru_sft.*).
    view: Mutex<String>,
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
    // If several runs got mixed into one log (different `step N/target`), show the
    // run with the largest target (e.g. base 8M /7000 over an SFT /200 run).
    let mut max_target: u64 = 0;
    for raw in text.lines() {
        let toks: Vec<&str> = raw.split_whitespace().collect();
        if toks.first() == Some(&"step") && toks.len() >= 2 {
            if let Some((_, b)) = toks[1].split_once('/') {
                if let Ok(tg) = b.parse::<u64>() {
                    if tg > max_target {
                        max_target = tg;
                    }
                }
            }
        }
    }
    let mut in_target = true;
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
                        if max_target > 0 && target != max_target {
                            in_target = false;
                            continue;
                        }
                        in_target = true;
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
            } else if in_target && first == "val" && toks.len() >= 6 {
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
            } else if in_target && t.starts_with("checkpoint: step ") {
                if let Some(step) = toks.get(2).and_then(|s| s.parse::<u64>().ok()) {
                    info.last_checkpoint = Some(step);
                }
            } else if in_target && t.starts_with("done:") {
                done = true;
            } else if in_target && t.starts_with("interrupted") {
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
        // started (model/data lines) but the first step line is not written yet:
        // for a 32M model 100 steps can take 10+ minutes.
        if info.age_s < 1200.0 { "running" } else { "idle" }
    } else if info.exists && info.age_s < stale_after {
        "running"
    } else if info.exists {
        "idle"
    } else {
        "missing"
    };
    info
}

fn corpus_stats(state: &DashState, path: &Path) -> Option<(u64, u64, f64)> {
    let (len, mtime) = file_meta(path)?;
    let nanos = mtime.duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let age = age_secs(mtime);
    let key = (path.display().to_string(), len, nanos);
    {
        let guard = state.corpus_cache.lock().unwrap();
        if let Some(c) = guard.as_ref() {
            if c.key == key {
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
    *guard = Some(CorpusCache { key, stories, tokens });
    Some((stories, tokens, age))
}

fn num_opt(v: Option<f64>, prec: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{:.*}", prec, x),
        _ => "null".into(),
    }
}

fn snapshot(state: &DashState) -> String {
    let view = state.view.lock().unwrap().clone();
    let (log_path, csv_path) = if view == "sft" {
        (PathBuf::from(SFT_LOG_PATH), PathBuf::from(SFT_CSV_PATH))
    } else {
        (state.cfg.log.clone(), state.cfg.csv.clone())
    };
    let (csv_rows, csv_exists, csv_age) = parse_csv(&csv_path);
    let mut log = parse_log(&log_path);
    // A running trainer may be silent between log lines (log_every=100 at 32M);
    // if a sibling `<log>.pid` is alive, report "running".
    if log.status != "done" {
        let pid_path = log_path.with_extension("pid");
        if let Some(pid) = std::fs::read_to_string(&pid_path).ok().and_then(|s| s.trim().parse::<u32>().ok()) {
            if pid_alive(pid) {
                log.status = "running";
            }
        }
    }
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
    s.push_str(&format!("\"view\":{},\"csv\":{{", quote(&view)));
    s.push_str(&format!("\"path\":{},\"exists\":{},\"age_s\":{:.2},\"rows\":[", quote(&csv_path.display().to_string()), csv_exists, csv_age));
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
        quote(&log_path.display().to_string()),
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
    // corpus: path/target come from the editable teacher config (fallback: CLI args)
    let (corpus_path, corpus_target, teacher_json) = {
        let mut tr = state.teacher.lock().unwrap();
        let running_pid = tr.running();
        let tc = tr.cfg.clone();
        let exit = tr.exit.clone();
        let log_path = tr.log_path.clone();
        let log_tail: Vec<String> = std::fs::read(&log_path)
            .map(|b| {
                let t = String::from_utf8_lossy(&b);
                let lines: Vec<String> = t.lines().filter(|l| !l.trim().is_empty()).map(|l| l.trim_end_matches('\r').to_string()).collect();
                lines[lines.len().saturating_sub(12)..].to_vec()
            })
            .unwrap_or_default();
        let path = if !tc.corpus_path.trim().is_empty() {
            PathBuf::from(&tc.corpus_path)
        } else {
            state.cfg.corpus.clone().unwrap_or_default()
        };
        let target = if tc.corpus_target > 0 { tc.corpus_target } else { state.cfg.corpus_target };
        let tj = format!(
            "\"teacher\":{{\"running\":{},\"pid\":{},\"exit\":{},\"url\":{},\"model\":{},\"corpus_path\":{},\"corpus_target\":{},\"prompts_path\":{},\"prompts_count\":{},\"workers\":{},\"system_prompt\":{},\"template\":{},\"has_key\":{},\"train_base\":{},\"train_tokenizer\":{},\"train_config\":{},\"train_steps\":{},\"train_lr\":{},\"train_out\":{},\"train_val_count\":{},\"log_tail\":[{}]}}",
            running_pid.is_some(),
            running_pid.map(|p| p.to_string()).unwrap_or_else(|| "null".into()),
            exit.as_ref().map(|e| quote(e)).unwrap_or_else(|| "null".into()),
            quote(&tc.url),
            quote(&tc.model),
            quote(&tc.corpus_path),
            tc.corpus_target,
            quote(&tc.prompts_path),
            tc.prompts_count,
            tc.workers,
            quote(&tc.system_prompt),
            quote(&tc.template),
            !tc.api_key.trim().is_empty(),
            quote(&tc.train_base),
            quote(&tc.train_tokenizer),
            quote(&tc.train_config),
            tc.train_steps,
            tc.train_lr,
            quote(&tc.train_out),
            tc.train_val_count,
            log_tail.iter().map(|l| quote(l)).collect::<Vec<_>>().join(",")
        );
        (path, target, tj)
    };
    if !corpus_path.as_os_str().is_empty() {
        if let Some((stories, tokens, age)) = corpus_stats(state, &corpus_path) {
            s.push_str(&format!(
                "\"corpus\":{{\"path\":{},\"exists\":true,\"stories\":{},\"tokens\":{},\"target\":{},\"age_s\":{:.2}}},",
                quote(&corpus_path.display().to_string()), stories, tokens, corpus_target, age
            ));
        } else {
            s.push_str(&format!(
                "\"corpus\":{{\"path\":{},\"exists\":false,\"stories\":0,\"tokens\":0,\"target\":{},\"age_s\":0}},",
                quote(&corpus_path.display().to_string()), corpus_target
            ));
        }
    } else {
        s.push_str("\"corpus\":null,");
    }
    s.push_str(&teacher_json);
    let train_json = {
        let mut tr = state.train.lock().unwrap();
        let pid = tr.running();
        format!(
            ",\"train\":{{\"running\":{},\"pid\":{},\"exit\":{}}}",
            pid.is_some(),
            pid.map(|p| p.to_string()).unwrap_or_else(|| "null".into()),
            tr.exit.as_ref().map(|e| quote(e)).unwrap_or_else(|| "null".into())
        )
    };
    s.push_str(&train_json);
    s.push('}');
    s
}

fn handle(mut stream: TcpStream, state: Arc<DashState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let header_end;
    loop {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => return,
            Ok(n) => {
                buf.extend_from_slice(&chunk[..n]);
                if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    header_end = pos;
                    break;
                }
                if buf.len() > 65536 {
                    return;
                }
            }
        }
    }
    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let content_length: usize = head
        .lines()
        .find_map(|l| {
            let (k, v) = l.split_once(':')?;
            if k.eq_ignore_ascii_case("content-length") {
                v.trim().parse().ok()
            } else {
                None
            }
        })
        .unwrap_or(0);
    let mut body = buf[header_end + 4..].to_vec();
    while body.len() < content_length {
        match stream.read(&mut chunk) {
            Ok(0) | Err(_) => break,
            Ok(n) => body.extend_from_slice(&chunk[..n]),
        }
    }
    body.truncate(content_length);
    let first = head.lines().next().unwrap_or("");
    let mut parts = first.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");
    let path = target.split('?').next().unwrap_or("/");
    let head_only = method == "HEAD";
    if method == "GET" || method == "HEAD" {
        if path == "/" || path == "/index.html" {
            let _ = write_response(&mut stream, 200, "text/html; charset=utf-8", if head_only { b"" } else { HTML.as_bytes() });
        } else if path == "/api/state" {
            let snap = snapshot(&state);
            let _ = write_response(&mut stream, 200, "application/json; charset=utf-8", if head_only { b"" } else { snap.as_bytes() });
        } else if path == "/favicon.ico" {
            let _ = write_response(&mut stream, 204, "image/x-icon", b"");
        } else {
            let _ = write_response(&mut stream, 404, "text/plain; charset=utf-8", b"not found");
        }
        return;
    }
    if method == "POST" && path == "/api/teacher/start" {
        let (status, resp) = teacher_start(&state, &body);
        let _ = write_response(&mut stream, status, "application/json; charset=utf-8", resp.as_bytes());
        return;
    }
    if method == "POST" && path == "/api/teacher/stop" {
        let mut tr = state.teacher.lock().unwrap();
        tr.stop();
        let _ = write_response(&mut stream, 200, "application/json; charset=utf-8", br#"{"ok":true}"#);
        return;
    }
    if method == "POST" && path == "/api/train/start" {
        let (status, resp) = train_start(&state, &body);
        let _ = write_response(&mut stream, status, "application/json; charset=utf-8", resp.as_bytes());
        return;
    }
    if method == "POST" && path == "/api/train/stop" {
        let mut tr = state.train.lock().unwrap();
        tr.stop();
        let _ = write_response(&mut stream, 200, "application/json; charset=utf-8", br#"{"ok":true}"#);
        return;
    }
    if method == "POST" && path == "/api/view" {
        let text = String::from_utf8_lossy(&body);
        let v = Json::parse(&text).ok().and_then(|j| j.get("view").and_then(|x| x.as_str()).map(|s| s.to_string()));
        match v.as_deref() {
            Some("base") | Some("sft") => {
                *state.view.lock().unwrap() = v.unwrap();
                let _ = write_response(&mut stream, 200, "application/json; charset=utf-8", br#"{"ok":true}"#);
            }
            _ => {
                let _ = write_response(&mut stream, 400, "application/json; charset=utf-8", br#"{"ok":false,"error":"view must be base or sft"}"#);
            }
        }
        return;
    }
    let _ = write_response(&mut stream, 405, "text/plain; charset=utf-8", b"method not allowed");
}

fn train_start(state: &DashState, body: &[u8]) -> (u16, String) {
    let text = String::from_utf8_lossy(body);
    let Ok(j) = Json::parse(&text) else {
        return (400, r#"{"ok":false,"error":"некорректный JSON"}"#.into());
    };
    let mut tr = state.train.lock().unwrap();
    if let Some(pid) = tr.running() {
        return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("обучение уже идёт (PID {})", pid))));
    }
    let mut cfg = state.teacher.lock().unwrap().cfg.clone();
    let s = |k: &str| j.get(k).and_then(|v| v.as_str()).map(|x| x.trim().to_string());
    if let Some(v) = s("train_base") { cfg.train_base = v; }
    if let Some(v) = s("train_tokenizer") { cfg.train_tokenizer = v; }
    if let Some(v) = s("train_config") { cfg.train_config = v; }
    if let Some(v) = j.get("train_steps").and_then(|v| v.as_u64()) { cfg.train_steps = v as usize; }
    if let Some(v) = j.get("train_lr").and_then(|v| v.as_f64()) { cfg.train_lr = v; }
    if let Some(v) = s("train_out") { cfg.train_out = v; }
    if let Some(v) = j.get("train_val_count").and_then(|v| v.as_u64()) { cfg.train_val_count = v as usize; }
    if cfg.train_steps == 0 {
        return (400, r#"{"ok":false,"error":"число шагов должно быть больше 0"}"#.into());
    }
    if !Path::new(&cfg.train_base).is_file() {
        return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("базовая модель не найдена: {}", cfg.train_base))));
    }
    if !Path::new(&cfg.train_tokenizer).is_file() {
        return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("токенизатор не найден: {}", cfg.train_tokenizer))));
    }
    if !Path::new(&cfg.train_config).is_file() {
        return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("конфиг не найден: {}", cfg.train_config))));
    }
    if !Path::new(&cfg.corpus_path).is_file() {
        return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("корпус учителя не найден: {}", cfg.corpus_path))));
    }
    {
        let mut teacher = state.teacher.lock().unwrap();
        teacher.cfg = cfg.clone();
        if let Err(e) = teacher.cfg.save(Path::new(TEACHER_CONFIG_PATH)) {
            eprintln!("dashboard: save config: {}", e);
        }
    }
    let exe = match std::env::current_exe() {
        Ok(e) => e,
        Err(e) => return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("current_exe: {}", e)))),
    };
    // 1. Convert the teacher jsonl into U:/A: chat files.
    let chat = Command::new(&exe)
        .args([
            "corpus",
            "chat",
            "--teacher",
            &cfg.corpus_path,
            "--train-out",
            r"models\ru_sft_train.txt",
            "--val-out",
            r"models\ru_sft_val.txt",
            "--val-count",
            &cfg.train_val_count.to_string(),
        ])
        .output();
    match chat {
        Ok(o) if o.status.success() => {}
        Ok(o) => {
            let err = String::from_utf8_lossy(&o.stderr).trim().to_string();
            return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("corpus chat: {}", err))));
        }
        Err(e) => return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("corpus chat: {}", e)))),
    }
    // 2. Fresh optimizer on top of the base weights (copy without .opt).
    let init = r"models\_sft_init.vpm";
    if let Err(e) = std::fs::copy(&cfg.train_base, init) {
        return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("copy base: {}", e))));
    }
    let _ = std::fs::remove_file(format!("{}.opt", init));
    // 3. Spawn training into dedicated SFT log/CSV (never clobbers the base run).
    let log_path = PathBuf::from(SFT_LOG_PATH);
    if let Some(dir) = log_path.parent() {
        if !dir.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(dir);
        }
    }
    let log = match OpenOptions::new().create(true).write(true).truncate(true).open(&log_path) {
        Ok(f) => f,
        Err(e) => return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("open log: {}", e)))),
    };
    let log2 = match log.try_clone() {
        Ok(f) => f,
        Err(e) => return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("clone log: {}", e)))),
    };
    let mut cmd = Command::new(&exe);
    cmd.args([
        "train",
        "--config",
        &cfg.train_config,
        "--resume",
        init,
        "--data",
        r"models\ru_sft_train.txt",
        "--tokenizer",
        &cfg.train_tokenizer,
        "--val-data",
        r"models\ru_sft_val.txt",
        "--steps",
        &cfg.train_steps.to_string(),
        "--lr",
        &format!("{}", cfg.train_lr),
        "--warmup",
        "30",
        "--save-every",
        "50",
        "--eval-every",
        "50",
        "--log-every",
        "20",
        "--save-best",
        "--patience",
        "8",
        "--log",
        SFT_CSV_PATH,
        "--out",
        &cfg.train_out,
    ]);
    cmd.stdin(Stdio::null()).stdout(Stdio::from(log)).stderr(Stdio::from(log2));
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    match cmd.spawn() {
        Ok(child) => {
            let pid = child.id();
            tr.child = Some(child);
            tr.exit = None;
            *state.view.lock().unwrap() = "sft".into();
            (200, format!("{{\"ok\":true,\"pid\":{}}}", pid))
        }
        Err(e) => (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("запуск обучения: {}", e)))),
    }
}

fn teacher_start(state: &DashState, body: &[u8]) -> (u16, String) {
    let text = String::from_utf8_lossy(body);
    let Ok(j) = Json::parse(&text) else {
        return (400, r#"{"ok":false,"error":"некорректный JSON"}"#.into());
    };
    let mut tr = state.teacher.lock().unwrap();
    let mut cfg = tr.cfg.clone();
    let s = |k: &str| j.get(k).and_then(|v| v.as_str()).map(|x| x.trim().to_string());
    if let Some(v) = s("url") { cfg.url = v; }
    if let Some(v) = s("api_key") {
        if !v.is_empty() {
            cfg.api_key = v;
        }
    }
    if let Some(v) = s("model") { cfg.model = v; }
    if let Some(v) = s("corpus_path") { cfg.corpus_path = v; }
    if let Some(v) = j.get("corpus_target").and_then(|v| v.as_u64()) { cfg.corpus_target = v; }
    if let Some(v) = s("prompts_path") { cfg.prompts_path = v; }
    if let Some(v) = j.get("prompts_count").and_then(|v| v.as_u64()) { cfg.prompts_count = v as usize; }
    if let Some(v) = j.get("workers").and_then(|v| v.as_u64()) { cfg.workers = v as usize; }
    if let Some(v) = j.get("system_prompt").and_then(|v| v.as_str()) { cfg.system_prompt = v.to_string(); }
    if let Some(v) = j.get("template").and_then(|v| v.as_str()) { cfg.template = v.to_string(); }
    // Regenerate the prompt list when a story count is given (0 = keep the file as is).
    if cfg.prompts_count > 0 {
        let exe = match std::env::current_exe() {
            Ok(e) => e,
            Err(e) => return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("current_exe: {}", e)))),
        };
        let out = Command::new(&exe)
            .args([
                "corpus",
                "prompts-ru",
                "--out",
                &cfg.prompts_path,
                "--count",
                &cfg.prompts_count.to_string(),
            ])
            .output();
        match out {
            Ok(o) if o.status.success() => {}
            Ok(o) => {
                let err = String::from_utf8_lossy(&o.stderr).trim().to_string();
                return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("prompts-ru: {}", err))));
            }
            Err(e) => return (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&format!("prompts-ru: {}", e)))),
        }
    }
    tr.cfg = cfg;
    if let Err(e) = tr.cfg.save(Path::new(TEACHER_CONFIG_PATH)) {
        eprintln!("dashboard: save teacher config: {}", e);
    }
    match tr.start() {
        Ok(pid) => (200, format!("{{\"ok\":true,\"pid\":{}}}", pid)),
        Err(e) => (400, format!("{{\"ok\":false,\"error\":{}}}", quote(&e))),
    }
}

fn write_response(stream: &mut TcpStream, status: u16, ctype: &str, body: &[u8]) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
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
    let mut teacher_cfg = TeacherConfig::load(Path::new(TEACHER_CONFIG_PATH)).unwrap_or_default();
    if teacher_cfg.corpus_path.trim().is_empty() {
        if let Some(c) = &cfg.corpus {
            teacher_cfg.corpus_path = c.display().to_string();
        }
    }
    if teacher_cfg.corpus_target == 0 && cfg.corpus_target > 0 {
        teacher_cfg.corpus_target = cfg.corpus_target;
    }
    let state = Arc::new(DashState {
        cfg,
        corpus_cache: Mutex::new(None),
        teacher: Mutex::new(TeacherRuntime {
            cfg: teacher_cfg,
            child: None,
            exit: None,
            log_path: PathBuf::from(TEACHER_LOG_PATH),
        }),
        train: Mutex::new(TrainRuntime { child: None, exit: None }),
        view: Mutex::new("base".into()),
    });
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
        let st = DashState {
            cfg,
            corpus_cache: Mutex::new(None),
            teacher: Mutex::new(TeacherRuntime {
                cfg: TeacherConfig::default(),
                child: None,
                exit: None,
                log_path: dir.join("teacher.log"),
            }),
            train: Mutex::new(TrainRuntime { child: None, exit: None }),
            view: Mutex::new("base".into()),
        };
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

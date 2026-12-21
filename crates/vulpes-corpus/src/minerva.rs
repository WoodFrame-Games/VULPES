//! Launch the teacher model through Minerva (`python -m minerva.cli serve`).
//! Minerva owns the planner flags and the runtime; this module only supervises
//! the child process and waits for its `/health` endpoint.

use std::fs::File;
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub struct MinervaConfig {
    /// Minerva checkout (contains `minerva/cli.py`).
    pub dir: PathBuf,
    /// Python interpreter used to run Minerva.
    pub python: String,
    /// Teacher GGUF.
    pub model: PathBuf,
    pub host: String,
    pub port: u16,
    pub ctx: usize,
    pub threads: Option<usize>,
    /// Directory with Minerva's runtime binaries, prepended to PATH so Minerva's
    /// `probe.llama_bin()` finds them (e.g. a build/ or build-vulkan/bin dir).
    pub bin_dir: Option<PathBuf>,
    /// Where to write Minerva's stdout/stderr; None = inherit.
    pub log_path: Option<PathBuf>,
}

pub struct MinervaServe {
    child: Child,
    pub url: String,
    log_path: Option<PathBuf>,
}

impl MinervaServe {
    pub fn spawn(cfg: &MinervaConfig) -> Result<Self, String> {
        if !cfg.dir.is_dir() {
            return Err(format!("Minerva dir not found: {}", cfg.dir.display()));
        }
        if !cfg.model.is_file() {
            return Err(format!("teacher model not found: {}", cfg.model.display()));
        }
        let port_free = TcpStream::connect((cfg.host.as_str(), cfg.port)).is_err();
        if !port_free {
            return Err(format!(
                "{}:{} is already in use — stop the running server or pass another --port",
                cfg.host, cfg.port
            ));
        }
        let mut cmd = Command::new(&cfg.python);
        cmd.arg("-m")
            .arg("minerva.cli")
            .arg("serve")
            .arg(&cfg.model)
            .arg("--ctx")
            .arg(cfg.ctx.to_string())
            .arg("--host")
            .arg(&cfg.host)
            .arg("--port")
            .arg(cfg.port.to_string());
        if let Some(t) = cfg.threads {
            cmd.arg("--threads").arg(t.to_string());
        }
        cmd.current_dir(&cfg.dir);
        // Let `import minerva` work regardless of cwd handling, and point
        // Minerva's HOME at the checkout so its planner/store find local files.
        let sep = if cfg!(windows) { ";" } else { ":" };
        let mut py_path = cfg.dir.as_os_str().to_os_string();
        if let Some(old) = std::env::var_os("PYTHONPATH") {
            if !old.is_empty() {
                py_path.push(sep);
                py_path.push(old);
            }
        }
        cmd.env("PYTHONPATH", py_path);
        if let Some(env_home) = std::env::var_os("MINERVA_HOME") {
            cmd.env("MINERVA_HOME", env_home);
        } else {
            cmd.env("MINERVA_HOME", &cfg.dir);
        }
        if let Some(bin) = &cfg.bin_dir {
            let mut path = bin.as_os_str().to_os_string();
            if let Some(old) = std::env::var_os("PATH") {
                path.push(sep);
                path.push(old);
            }
            cmd.env("PATH", path);
        }
        if let Some(log) = &cfg.log_path {
            if let Some(parent) = log.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {}", parent.display(), e))?;
                }
            }
            let f = File::create(log).map_err(|e| format!("create {}: {}", log.display(), e))?;
            let f2 = f.try_clone().map_err(|e| format!("clone log handle: {}", e))?;
            cmd.stdout(Stdio::from(f));
            cmd.stderr(Stdio::from(f2));
            cmd.stdin(Stdio::null());
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let child = cmd.spawn().map_err(|e| format!("spawn Minerva ({}): {}", cfg.python, e))?;
        let url = format!("http://{}:{}", cfg.host, cfg.port);
        Ok(Self { child, url, log_path: cfg.log_path.clone() })
    }

    /// Wait until Minerva's `/health` answers 200. Fails early if the child exits.
    pub fn wait_healthy(&mut self, timeout: Duration) -> Result<(), String> {
        let start = Instant::now();
        let health = format!("{}/health", self.url);
        loop {
            if let Ok(Some(status)) = self.child.try_wait() {
                return Err(format!("Minerva exited before becoming ready ({}){}", status, self.log_tail()));
            }
            if let Ok(r) = crate::http::get(&health, Duration::from_secs(2)) {
                if r.status == 200 {
                    return Ok(());
                }
            }
            if vulpes_core::stop::stop_requested() {
                return Err("interrupted while waiting for Minerva".into());
            }
            if start.elapsed() >= timeout {
                return Err(format!("Minerva not ready after {:.0}s{}", timeout.as_secs_f32(), self.log_tail()));
            }
            std::thread::sleep(Duration::from_millis(400));
        }
    }

    fn log_tail(&self) -> String {
        let Some(p) = &self.log_path else { return String::new() };
        let Ok(bytes) = std::fs::read(p) else { return String::new() };
        let text = String::from_utf8_lossy(&bytes);
        let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        if lines.is_empty() {
            return String::new();
        }
        let tail = lines[lines.len().saturating_sub(6)..].join("\n  ");
        format!("\n  log {}:\n  {}", p.display(), tail)
    }

    /// Stop Minerva and its runtime child processes.
    pub fn stop(&mut self) {
        if let Ok(Some(_)) = self.child.try_wait() {
            return;
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let pid = self.child.id().to_string();
            let _ = Command::new("taskkill")
                .args(["/PID", &pid, "/T", "/F"])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW)
                .status();
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for MinervaServe {
    fn drop(&mut self) {
        self.stop();
    }
}

/// True when `path` looks like a Minerva checkout.
pub fn is_minerva_dir(path: &Path) -> bool {
    path.join("minerva").join("cli.py").is_file()
}

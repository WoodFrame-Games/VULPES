//! Minimal persistent thread pool for row-parallel GEMMs (std only).
//!
//! The calling thread runs chunk 0; `size()-1` workers pick up the rest.
//! Jobs are fire-and-wait: `run` returns only after every participating worker
//! has finished, so borrowed closures never outlive the call.

use std::cell::Cell;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

thread_local! {
    /// Set inside batch workers so inner GEMMs stay single-threaded (the pool is
    /// not reentrant and the outer batch parallelism already uses the cores).
    static NESTED_DISABLED: Cell<bool> = const { Cell::new(false) };
}

pub fn disable_nested(v: bool) {
    NESTED_DISABLED.with(|c| c.set(v));
}

pub fn nested_disabled() -> bool {
    NESTED_DISABLED.with(|c| c.get())
}

type TaskFn = dyn Fn(usize) + Sync;

#[derive(Clone, Copy)]
struct JobPtr(*const TaskFn, usize);
// Safety: the pointer is only dereferenced by workers between `run` publishing
// it and `run` observing `remaining == 0`, and the closure is `Sync`.
unsafe impl Send for JobPtr {}
unsafe impl Sync for JobPtr {}

struct State {
    epoch: u64,
    job: Option<JobPtr>,
    remaining: usize,
}

struct Shared {
    state: Mutex<State>,
    work: Condvar,
    done: Condvar,
}

pub struct Pool {
    shared: Arc<Shared>,
    size: usize,
    /// Only one caller may drive the workers at a time (the job slot is shared).
    /// Concurrent callers fall back to running all chunks on their own thread.
    dispatch: Mutex<()>,
    _workers: Vec<JoinHandle<()>>,
}

fn worker(idx: usize, shared: Arc<Shared>) {
    let mut seen = 0u64;
    loop {
        let job = {
            let mut st = shared.state.lock().unwrap();
            loop {
                if st.epoch != seen {
                    seen = st.epoch;
                    break st.job;
                }
                st = shared.work.wait(st).unwrap();
            }
        };
        if let Some(j) = job {
            if idx < j.1 {
                let f: &TaskFn = unsafe { &*j.0 };
                f(idx);
                let mut st = shared.state.lock().unwrap();
                st.remaining -= 1;
                if st.remaining == 0 {
                    shared.done.notify_all();
                }
            }
        }
    }
}

impl Pool {
    fn new(threads: usize) -> Self {
        let threads = threads.max(1);
        let shared = Arc::new(Shared {
            state: Mutex::new(State { epoch: 0, job: None, remaining: 0 }),
            work: Condvar::new(),
            done: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(threads - 1);
        for w in 1..threads {
            let sh = Arc::clone(&shared);
            workers.push(std::thread::spawn(move || worker(w, sh)));
        }
        Self { shared, size: threads, dispatch: Mutex::new(()), _workers: workers }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Runs `f(tid)` for tid in 0..nt on the calling thread plus workers.
    /// If another caller is already using the workers, runs every chunk inline.
    pub fn run<F: Fn(usize) + Sync>(&self, nt: usize, f: &F) {
        let nt = nt.min(self.size).max(1);
        if nt == 1 {
            f(0);
            return;
        }
        let _dispatch = match self.dispatch.try_lock() {
            Ok(g) => g,
            Err(_) => {
                for tid in 0..nt {
                    f(tid);
                }
                return;
            }
        };
        {
            let mut st = self.shared.state.lock().unwrap();
            let ptr: *const TaskFn = f as *const F as *const TaskFn;
            st.job = Some(JobPtr(ptr, nt));
            st.epoch += 1;
            st.remaining = nt - 1;
            self.shared.work.notify_all();
        }
        f(0);
        let mut st = self.shared.state.lock().unwrap();
        while st.remaining > 0 {
            st = self.shared.done.wait(st).unwrap();
        }
        st.job = None;
    }
}

fn configured_threads() -> usize {
    if let Ok(v) = std::env::var("VULPES_THREADS") {
        if let Ok(n) = v.parse::<usize>() {
            if n >= 1 {
                return n.min(64);
            }
        }
    }
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(32)
}

pub fn pool() -> &'static Pool {
    static POOL: OnceLock<Pool> = OnceLock::new();
    POOL.get_or_init(|| Pool::new(configured_threads()))
}

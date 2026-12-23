//! Builds csrc/vulpes_kernels.c + asm/matmul_avx2.S into a static library when
//! the `native-kernels` feature is on. No-op otherwise (pure Rust default).
//!
//! Toolchain lookup: env VULPES_CC / VULPES_AR, then clang/ar on PATH, then
//! the MSYS2 UCRT64/MINGW64 locations.

use std::path::{Path, PathBuf};
use std::process::Command;

fn works(cmd: &str, arg: &str) -> bool {
    Command::new(cmd)
        .arg(arg)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

fn find(env_key: &str, names: &[&str], fallbacks: &[&str]) -> Option<String> {
    if let Ok(v) = std::env::var(env_key) {
        if !v.is_empty() {
            return Some(v);
        }
    }
    for n in names {
        if works(n, "--version") {
            return Some((*n).to_string());
        }
    }
    for p in fallbacks {
        if Path::new(p).exists() && works(p, "--version") {
            return Some((*p).to_string());
        }
    }
    None
}

fn run(cmd: &str, args: &[&str]) {
    let status = Command::new(cmd)
        .args(args)
        .status()
        .unwrap_or_else(|e| panic!("failed to run {}: {}", cmd, e));
    if !status.success() {
        panic!("{} {:?} failed with {}", cmd, args, status);
    }
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_FEATURE_OPENBLAS").is_ok() {
        println!("cargo:rerun-if-env-changed=VULPES_OPENBLAS_DIR");
        let dir = std::env::var("VULPES_OPENBLAS_DIR")
            .unwrap_or_else(|_| "C:\\msys64\\ucrt64".to_string());
        let lib = PathBuf::from(&dir).join("lib");
        if !lib.join("libopenblas.dll.a").exists() {
            panic!(
                "openblas: {} not found (install mingw-w64-ucrt-x86_64-openblas or set VULPES_OPENBLAS_DIR)",
                lib.join("libopenblas.dll.a").display()
            );
        }
        println!("cargo:rustc-link-search=native={}", lib.display());
        println!("cargo:rustc-link-lib=dylib=openblas");
    }
    if std::env::var("CARGO_FEATURE_NATIVE_KERNELS").is_err() {
        return;
    }
    println!("cargo:rerun-if-changed=../../csrc/vulpes_kernels.c");
    println!("cargo:rerun-if-changed=../../asm/matmul_avx2.S");

    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.join("..").join("..");
    let csrc = root.join("csrc").join("vulpes_kernels.c");
    let asm = root.join("asm").join("matmul_avx2.S");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());

    let cc = find("VULPES_CC",
        &["clang", "gcc"],
        &[
            "C:\\msys64\\ucrt64\\bin\\clang.exe",
            "C:\\msys64\\mingw64\\bin\\clang.exe",
            "C:\\msys64\\ucrt64\\bin\\gcc.exe",
            "C:\\msys64\\mingw64\\bin\\gcc.exe",
        ],
    )
    .expect("native-kernels: no C compiler found (set VULPES_CC to clang or gcc)");
    let ar = find("VULPES_AR",
        &["ar", "llvm-ar"],
        &[
            "C:\\msys64\\ucrt64\\bin\\ar.exe",
            "C:\\msys64\\mingw64\\bin\\ar.exe",
        ],
    )
    .expect("native-kernels: no ar found (set VULPES_AR to ar or llvm-ar)");

    let obj_c = out.join("vulpes_kernels.o");
    let obj_asm = out.join("matmul_avx2.o");
    let lib = out.join("libvulpes_native.a");

    run(
        &cc,
        &[
            "-O3",
            "-c",
            csrc.to_str().unwrap(),
            "-o",
            obj_c.to_str().unwrap(),
        ],
    );
    run(
        &cc,
        &["-c", asm.to_str().unwrap(), "-o", obj_asm.to_str().unwrap()],
    );
    run(
        &ar,
        &[
            "rcs",
            lib.to_str().unwrap(),
            obj_c.to_str().unwrap(),
            obj_asm.to_str().unwrap(),
        ],
    );

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=vulpes_native");
    println!("cargo:warning=native-kernels: built with {} + {}", cc, ar);
}

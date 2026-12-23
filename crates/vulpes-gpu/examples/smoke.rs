//! Vulkan compute smoke test: `cargo run -p vulpes-gpu --example smoke`.

use vulpes_gpu::Gpu;

fn main() {
    let mut gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("GPU init failed: {}", e);
            std::process::exit(1);
        }
    };
    println!("device: {}", gpu.name());

    let n = 1000usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 + 1.0).collect();
    let ba = gpu.alloc_f32(n).unwrap();
    println!("alloc ba ok");
    let bb = gpu.alloc_f32(n).unwrap();
    println!("alloc bb ok");
    gpu.write_f32(&ba, &a).unwrap();
    println!("write ba ok");
    gpu.write_f32(&bb, &b).unwrap();
    println!("write bb ok");

    let nop_spv = include_bytes!("../shaders/nop.spv");
    let nop_pipe = gpu.pipeline(nop_spv, 0).unwrap();
    println!("nop pipeline ok: bind test");
    gpu.begin().unwrap();
    gpu.dispatch(&nop_pipe, &[], &[], [1, 1, 1]).unwrap();
    gpu.submit().unwrap();
    println!("nop dispatch ok");

    let spv = include_bytes!("../shaders/test_vecadd.spv");
    let pipe = gpu.pipeline(spv, 8).unwrap();
    println!("pipeline ok");
    let mut push = Vec::new();
    push.extend_from_slice(&(n as u32).to_le_bytes());
    push.extend_from_slice(&2.0f32.to_le_bytes());
    let groups = [(n as u32 + 63) / 64, 1, 1];
    gpu.dispatch(&pipe, &[&ba, &bb], &push, groups).unwrap();
    println!("dispatch recorded");
    gpu.submit().unwrap();
    println!("submit ok");

    let mut out = vec![0.0f32; n];
    gpu.read_f32(&ba, &mut out).unwrap();
    println!("read ok");
    let mut max_err = 0.0f32;
    for i in 0..n {
        let want = a[i] + b[i] * 2.0;
        max_err = max_err.max((out[i] - want).abs());
    }
    println!("vecadd max_err = {}", max_err);
    assert!(max_err < 1e-4, "vecadd mismatch: {}", max_err);
    // atomicAdd(float) test
    let na = 1000usize;
    let vals: Vec<f32> = (1..=na).map(|i| i as f32).collect();
    let want: f32 = vals.iter().map(|v| v * v).sum();
    let va = gpu.alloc_f32(na).unwrap();
    let vout = gpu.alloc_f32(1).unwrap();
    gpu.write_f32(&va, &vals).unwrap();
    gpu.fill(&vout, 0).unwrap();
    gpu.submit().unwrap();
    let atom_spv = include_bytes!("../shaders/test_atomic.spv");
    let atom_pipe = gpu.pipeline(atom_spv, 4).unwrap();
    let mut ap = Vec::new();
    ap.extend_from_slice(&(na as u32).to_le_bytes());
    gpu.dispatch(&atom_pipe, &[&vout, &va], &ap, [((na as u32) + 63) / 64, 1, 1]).unwrap();
    gpu.submit().unwrap();
    let mut got = [0.0f32; 1];
    gpu.read_f32(&vout, &mut got).unwrap();
    println!("atomic sum got={} want={}", got[0], want);
    assert!((got[0] - want).abs() < 1.0, "atomic float add mismatch");
    println!("smoke ok");
}

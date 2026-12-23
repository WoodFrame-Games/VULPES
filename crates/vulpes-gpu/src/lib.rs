//! GPU (Vulkan compute) backend for VULPES: dynamic `vulkan-1.dll` loader,
//! storage-buffer kernels and a LLaMA training step. Pure Rust, no external
//! crates; the CPU backend in `vulpes-core` stays untouched.

pub mod llama;
pub mod ops;
pub mod vk;

pub use llama::{GpuLlama, GpuModelConfig, ParamSlice};
pub use ops::Kernels;
pub use vk::{Buffer, Gpu, Pipeline};

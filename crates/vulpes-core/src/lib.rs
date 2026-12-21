//! vulpes-core: tensors, kernels and reverse-mode autograd. No external deps.
pub mod autograd;
pub mod ops;
pub mod pool;
pub mod rng;
pub mod simd;
pub mod tensor;

pub use autograd::{Ctx, Op};
pub use rng::Rng;
pub use tensor::Tensor;

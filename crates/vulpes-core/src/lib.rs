//! vulpes-core: tensors, kernels and reverse-mode autograd. No external deps.
pub mod autograd;
pub mod fastmath;
pub mod ops;
pub mod pool;
pub mod rng;
pub mod rope_table;
pub mod simd;
pub mod stop;
pub mod tensor;

pub use autograd::{Ctx, Op};
pub use rng::Rng;
pub use tensor::Tensor;

//! Camera maths for the water systems. The single implementation is
//! [`crate::engine::mat4`] (Gelatin `mat4`, MIT, (c) 2026 Ian Cadle); this
//! module re-exports it so older call sites keep their paths.
pub use crate::engine::mat4::{identity, invert, look_at, multiply, perspective_reversed_z, transform_point, CameraState, Mat4};

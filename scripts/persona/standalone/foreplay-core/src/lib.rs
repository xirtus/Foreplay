//! Minimal cloud stand-in for foreplay-core (only what foreplay-persona needs).
pub mod console_symbolic_math;
pub mod metahuman_contextual;
pub mod motion_warping {
    pub fn quintic_smoothstep(t: f32) -> f32 { let t = t.clamp(0.0, 1.0); t * t * t * (t * (t * 6.0 - 15.0) + 10.0) }
}

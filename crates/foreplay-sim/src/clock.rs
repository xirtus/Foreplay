//! Fixed-rate simulation clock (default 120 Hz) and deterministic LCG RNG.

use bevy_ecs::prelude::{ResMut, Resource};
use serde::{Deserialize, Serialize};

use crate::events::{SimEventQueue, SimOutcome};

/// Default fixed simulation tick rate (120 Hz, matching Hyper's fixed-step cadence).
pub const DEFAULT_SIM_HZ: u32 = 120;

/// Multiplier for the deterministic 64-bit LCG (Knuth / MMIX / Hyper reference).
pub const HYPER_LCG_MULTIPLIER: u64 = 6_364_136_223_846_793_005;

/// Increment for the deterministic 64-bit LCG.
pub const HYPER_LCG_INCREMENT: u64 = 1_442_695_040_888_963_407;

/// Fixed-step simulation clock resource.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimClock {
    /// Monotonically increasing simulation tick counter.
    pub tick: u64,
    /// Fixed tick rate in Hz (default `120`).
    pub hz: u32,
}

impl Default for SimClock {
    fn default() -> Self {
        Self::new(DEFAULT_SIM_HZ)
    }
}

impl SimClock {
    /// Creates a new clock starting at tick `0` with frequency `hz` (clamped to `>= 1`).
    #[must_use]
    pub const fn new(hz: u32) -> Self {
        Self {
            tick: 0,
            hz: if hz == 0 { 1 } else { hz },
        }
    }

    /// Fixed delta time per tick in seconds (`1.0 / hz`).
    #[must_use]
    pub fn dt_secs(&self) -> f64 {
        1.0 / f64::from(self.hz.max(1))
    }

    /// Total elapsed simulation time in seconds (`tick / hz`).
    #[must_use]
    pub fn elapsed_secs(&self) -> f64 {
        (self.tick as f64) / f64::from(self.hz.max(1))
    }

    /// Advances the clock by one tick.
    pub fn advance(&mut self) {
        self.tick = self.tick.wrapping_add(1);
    }
}

/// Deterministic 64-bit Linear Congruential Generator matching Hyper's RNG constants.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SimRng {
    state: u64,
}

impl Default for SimRng {
    fn default() -> Self {
        Self::new(0x5eed_cafe_1234_5678)
    }
}

impl SimRng {
    /// Creates a deterministic RNG initialized with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Returns the raw internal LCG state (used for canonical hashing & snapshots).
    #[must_use]
    pub const fn state(&self) -> u64 {
        self.state
    }

    /// Advances the LCG and returns the next 64-bit pseudorandom value.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(HYPER_LCG_MULTIPLIER)
            .wrapping_add(HYPER_LCG_INCREMENT);
        self.state
    }

    /// Returns the high 32 bits of the next LCG step (better low-bit statistical quality).
    pub fn next_u32(&mut self) -> u32 {
        (self.next_u64() >> 32) as u32
    }

    /// Returns a deterministic uniform float in `[0.0, 1.0)` using the top 53 bits.
    pub fn next_f64(&mut self) -> f64 {
        const INV_2_POW_53: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * INV_2_POW_53
    }

    /// Returns a deterministic uniform `f32` in `[0.0, 1.0)`.
    pub fn next_f32(&mut self) -> f32 {
        self.next_f64() as f32
    }

    /// Returns `true` with probability `probability` clamped to `[0.0, 1.0]`.
    pub fn chance(&mut self, probability: f64) -> bool {
        if probability <= 0.0 {
            return false;
        }
        if probability >= 1.0 {
            return true;
        }
        self.next_f64() < probability
    }

    /// Returns a uniform `u32` in `[min, max_exclusive)`. Returns `min` if `max_exclusive <= min`.
    pub fn range_u32(&mut self, min: u32, max_exclusive: u32) -> u32 {
        if max_exclusive <= min {
            return min;
        }
        let span = max_exclusive - min;
        min + (self.next_u32() % span)
    }
}

/// `SimPhase::Clock` system: clears previous tick outcomes and advances `SimClock`.
pub fn advance_clock(
    mut clock: ResMut<SimClock>,
    mut outcomes: ResMut<SimEventQueue<SimOutcome>>,
) {
    outcomes.clear();
    clock.advance();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_defaults_to_120hz_and_advances() {
        let mut clock = SimClock::default();
        assert_eq!(clock.tick, 0);
        assert_eq!(clock.hz, 120);
        assert!((clock.dt_secs() - (1.0 / 120.0)).abs() < 1e-12);
        for _ in 0..120 {
            clock.advance();
        }
        assert_eq!(clock.tick, 120);
        assert!((clock.elapsed_secs() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn rng_matches_hyper_lcg_sequence() {
        let mut a = SimRng::new(42);
        let mut b = SimRng::new(42);
        let first = 42u64
            .wrapping_mul(HYPER_LCG_MULTIPLIER)
            .wrapping_add(HYPER_LCG_INCREMENT);
        assert_eq!(a.next_u64(), first);
        assert_eq!(b.next_u64(), first);
        for _ in 0..64 {
            assert_eq!(a.next_u64(), b.next_u64());
        }
    }

    #[test]
    fn rng_chance_edge_cases() {
        let mut rng = SimRng::new(99);
        assert!(!rng.chance(0.0));
        assert!(rng.chance(1.0));
        let v = rng.next_f64();
        assert!((0.0..1.0).contains(&v));
    }
}

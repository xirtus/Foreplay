// SPDX-License-Identifier: MPL-2.0
//! Deterministic CPU state for the Surf Cove camera-lens wet film.
//!
//! The optical look lives in `shore_lens.wgsl`; this module only owns the
//! scalar that drives it ([`LensState`], read by `IslandRenderer` in
//! `prepare_frame_buffers`) and an optional drain model for Study ([`LensFilm`]).
//!
//! Physical reading: a wave burst leaves a film roughly 0.55 mm thick on the
//! glass. It drains / evaporates exponentially, tears into rivulets, and has
//! snapped dry by about two seconds. The post shader itself is time-procedural
//! and never needs the film age: Study only forwards the current wetness.
//!
//! No GPU, no wall clock, no dependencies: all arithmetic here is deterministic
//! and unit-tested without a renderer.

/// Time for a full-strength film (wetness 1.0) to disappear: ~2 s.
pub const FILM_LIFETIME_S: f32 = 2.0;
/// Exponential drain coefficient (1/s). With `DRY_THRESHOLD` below, a 1.0 film
/// reaches the dry threshold at `ln(1 / DRY_THRESHOLD) / DRAIN_RATE_PER_S`,
/// i.e. ~1.92 s.
pub const DRAIN_RATE_PER_S: f32 = 2.4;
/// Residual wetness below which the film is treated as snapped dry.
pub const DRY_THRESHOLD: f32 = 0.01;

/// Clamp a wetness value into `0..=1`; non-finite values become 0 (dry).
pub fn clamp_wetness(wetness: f32) -> f32 {
    if wetness.is_finite() {
        wetness.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Wetness of a film `age_s` seconds after it was left at `start_wetness`.
///
/// Exponential drain with a dry threshold: thin films vanish sooner, and a
/// full film is gone by [`FILM_LIFETIME_S`] (it crosses the threshold at
/// about 1.92 s). Ages that are negative or non-finite are treated as dry.
pub fn aged_wetness(start_wetness: f32, age_s: f32) -> f32 {
    let start = clamp_wetness(start_wetness);
    if start <= 0.0 {
        return 0.0;
    }
    if !age_s.is_finite() {
        return 0.0;
    }
    if age_s <= 0.0 {
        return start;
    }
    let remaining = start * (-DRAIN_RATE_PER_S * age_s).exp();
    if remaining < DRY_THRESHOLD {
        0.0
    } else {
        remaining
    }
}

/// The two scalars the renderer hands to the post shader
/// (`[time_s, wetness, aspect, seed]`; time and aspect come from the frame).
///
/// `IslandRenderer` owns one of these, so the wetness clamp / round-trip logic
/// is unit-testable without a GPU. Default is dry (`wetness = 0`, which skips
/// the post pass entirely).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensState {
    wetness: f32,
    seed: f32,
}

impl LensState {
    /// Dry lens, default pattern seed 0.
    pub const fn dry() -> Self {
        Self {
            wetness: 0.0,
            seed: 0.0,
        }
    }

    /// Current lens wetness in `0..=1`.
    pub fn wetness(&self) -> f32 {
        self.wetness
    }

    /// Set the lens wetness; clamped to `0..=1`, non-finite becomes dry.
    pub fn set_wetness(&mut self, wetness: f32) {
        self.wetness = clamp_wetness(wetness);
    }

    /// Deterministic pattern seed forwarded to the shader's procedural fields.
    pub fn seed(&self) -> f32 {
        self.seed
    }

    /// Set the pattern seed; non-finite falls back to 0.
    pub fn set_seed(&mut self, seed: f32) {
        self.seed = if seed.is_finite() { seed } else { 0.0 };
    }

    /// True when the lens pass should run. At zero the renderer skips the
    /// intermediate texture and the post pass, leaving captures untouched.
    pub fn is_active(&self) -> bool {
        self.wetness > 0.0
    }
}

impl Default for LensState {
    fn default() -> Self {
        Self::dry()
    }
}

/// Optional stateful drain model for Study's camera-lens splash.
///
/// Study can either forward an externally computed wetness (simple scalar
/// capture) or keep one of these beside its splash state:
///
/// ```ignore
/// // After a wave splash:
/// lens_film.set(splash_strength);
/// // Each simulation step:
/// let wetness = lens_film.advance(dt);
/// renderer.set_lens_wetness(wetness);
/// ```
///
/// The film never goes below zero and is fully dry by ~2 s for a full splash.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LensFilm {
    wetness: f32,
}

impl LensFilm {
    /// A dry film.
    pub const fn dry() -> Self {
        Self { wetness: 0.0 }
    }

    /// Current remaining wetness.
    pub fn wetness(&self) -> f32 {
        self.wetness
    }

    /// Replace the film mass (clamped to `0..=1`, non-finite becomes dry).
    pub fn set(&mut self, wetness: f32) {
        self.wetness = clamp_wetness(wetness);
    }

    /// Deposit a splash: keeps the thicker of the existing film and `wetness`.
    pub fn splash(&mut self, wetness: f32) {
        self.wetness = self.wetness.max(clamp_wetness(wetness));
    }

    /// Advance the drain by `dt` seconds and return the new wetness.
    ///
    /// A non-finite or non-positive `dt` is a no-op. Once the film drops under
    /// [`DRY_THRESHOLD`] it snaps to exactly zero and stays there.
    pub fn advance(&mut self, dt: f32) -> f32 {
        if !dt.is_finite() || dt <= 0.0 || self.wetness <= 0.0 {
            return self.wetness;
        }
        let next = self.wetness * (-DRAIN_RATE_PER_S * dt).exp();
        self.wetness = if next < DRY_THRESHOLD { 0.0 } else { next };
        self.wetness
    }

    /// Deterministic convenience used by captures: treat `wetness` as the
    /// splash strength, age it by `seconds` (via [`aged_wetness`]), then
    /// advance the film state by `dt` seconds. Returns the resulting wetness.
    pub fn wet(&mut self, wetness: f32, seconds: f32, dt: f32) -> f32 {
        self.wetness = aged_wetness(wetness, seconds);
        self.advance(dt)
    }

    /// Snap dry immediately.
    pub fn clear(&mut self) {
        self.wetness = 0.0;
    }

    /// True when no film remains.
    pub fn is_dry(&self) -> bool {
        self.wetness <= 0.0
    }
}

impl Default for LensFilm {
    fn default() -> Self {
        Self::dry()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lens_state_defaults_dry_and_inactive() {
        let state = LensState::default();
        assert_eq!(state.wetness(), 0.0);
        assert_eq!(state.seed(), 0.0);
        assert!(!state.is_active());
        assert_eq!(state, LensState::dry());
    }

    #[test]
    fn lens_state_setter_clamps_and_roundtrips() {
        let mut state = LensState::dry();
        state.set_wetness(0.42);
        assert_eq!(state.wetness(), 0.42);
        assert!(state.is_active());

        state.set_wetness(1.75);
        assert_eq!(state.wetness(), 1.0);
        state.set_wetness(-3.0);
        assert_eq!(state.wetness(), 0.0);
        assert!(!state.is_active());

        // Non-finite inputs fail closed to dry instead of poisoning the pass.
        state.set_wetness(f32::NAN);
        assert_eq!(state.wetness(), 0.0);
        state.set_wetness(f32::INFINITY);
        assert_eq!(state.wetness(), 0.0);
        state.set_wetness(f32::NEG_INFINITY);
        assert_eq!(state.wetness(), 0.0);
    }

    #[test]
    fn lens_state_seed_roundtrips_and_rejects_non_finite() {
        let mut state = LensState::dry();
        state.set_seed(7.25);
        assert_eq!(state.seed(), 7.25);
        state.set_seed(f32::NAN);
        assert_eq!(state.seed(), 0.0);
        // The seed must not activate the pass on its own.
        assert!(!state.is_active());
    }

    #[test]
    fn aged_wetness_is_exponential_with_a_dry_threshold() {
        let one_second = aged_wetness(1.0, 1.0);
        assert!(
            (one_second - (-DRAIN_RATE_PER_S).exp()).abs() < 1e-6,
            "expected exp(-rate * age), got {one_second}"
        );
        assert!(aged_wetness(1.0, 1.5) < one_second);
        // Still a visible film shortly before two seconds...
        assert!(aged_wetness(1.0, 1.9) > 0.0);
        // ...and fully gone by the documented lifetime.
        assert_eq!(aged_wetness(1.0, FILM_LIFETIME_S), 0.0);
        assert_eq!(aged_wetness(1.0, 10.0), 0.0);
        // A thinner film drains below the threshold sooner.
        assert_eq!(aged_wetness(0.2, 1.5), 0.0);
    }

    #[test]
    fn aged_wetness_handles_edges() {
        assert_eq!(aged_wetness(0.0, 0.5), 0.0);
        assert_eq!(aged_wetness(-1.0, 0.0), 0.0);
        assert_eq!(aged_wetness(1.0, 0.0), 1.0);
        assert_eq!(aged_wetness(0.4, -2.0), 0.4);
        assert_eq!(aged_wetness(1.0, f32::NAN), 0.0);
        assert_eq!(aged_wetness(1.0, f32::INFINITY), 0.0);
        assert_eq!(aged_wetness(f32::NAN, 0.5), 0.0);
        assert_eq!(aged_wetness(4.0, 0.0), 1.0);
    }

    #[test]
    fn lens_film_defaults_dry() {
        let film = LensFilm::default();
        assert!(film.is_dry());
        assert_eq!(film.wetness(), 0.0);
    }

    #[test]
    fn lens_film_full_splash_is_gone_after_about_two_seconds() {
        let mut film = LensFilm::dry();
        film.set(1.0);
        // 1.9 s one frame at a time: still positive.
        let step = 1.9 / 19.0;
        for _ in 0..19 {
            film.advance(step);
        }
        assert!(
            film.wetness() > 0.0 && film.wetness() < 0.02,
            "expected a thin but present film at 1.9 s, got {}",
            film.wetness()
        );
        // The next tenth of a second crosses the dry threshold and snaps to 0.
        assert_eq!(film.advance(0.1), 0.0);
        assert!(film.is_dry());
        assert_eq!(film.advance(5.0), 0.0);
    }

    #[test]
    fn lens_film_single_step_and_stepped_decay_agree() {
        let mut stepped = LensFilm::dry();
        stepped.set(0.8);
        let mut total = 0.0;
        for _ in 0..120 {
            stepped.advance(0.01);
            total += 0.01;
        }
        let one_shot = aged_wetness(0.8, total);
        // Once above the threshold, stepping the exponential matches the
        // closed form up to float rounding.
        if one_shot > 0.0 {
            assert!((stepped.wetness() - one_shot).abs() < 1e-5);
        } else {
            assert_eq!(stepped.wetness(), 0.0);
        }
        let mut direct = LensFilm::dry();
        direct.set(0.8);
        assert_eq!(direct.advance(2.0), 0.0);
    }

    #[test]
    fn lens_film_clamps_splash_and_rejects_bad_dt() {
        let mut film = LensFilm::dry();
        film.set(7.0);
        assert_eq!(film.wetness(), 1.0);
        film.set(-1.0);
        assert!(film.is_dry());

        film.set(0.5);
        assert_eq!(film.advance(f32::NAN), 0.5);
        assert_eq!(film.advance(f32::INFINITY), 0.5);
        assert_eq!(film.advance(-1.0), 0.5);
        assert_eq!(film.advance(0.0), 0.5);

        film.set(f32::NAN);
        assert_eq!(film.wetness(), 0.0);
    }

    #[test]
    fn lens_film_splash_keeps_the_thicker_film() {
        let mut film = LensFilm::dry();
        film.set(0.3);
        film.splash(0.1);
        assert_eq!(film.wetness(), 0.3);
        film.splash(0.9);
        assert_eq!(film.wetness(), 0.9);
        film.splash(0.2);
        assert_eq!(film.wetness(), 0.9);
        film.splash(2.0);
        assert_eq!(film.wetness(), 1.0);
    }

    #[test]
    fn lens_film_wet_is_aged_then_advanced() {
        let mut film = LensFilm::dry();
        let got = film.wet(1.0, 0.5, 0.25);
        let expected = aged_wetness(1.0, 0.5) * (-DRAIN_RATE_PER_S * 0.25).exp();
        assert!((got - expected).abs() < 1e-6);
        assert_eq!(film.wetness(), got);
        // Already-aged film + dt = fully dry at the hard lifetime.
        assert_eq!(film.wet(1.0, 0.0, 2.0), 0.0);
        film.clear();
        assert!(film.is_dry());
    }

    #[test]
    fn shore_lens_wgsl_parses_and_validates_with_naga() {
        let source = include_str!("shore_lens.wgsl");
        let module = wgpu::naga::front::wgsl::parse_str(source)
            .expect("shore_lens.wgsl must parse as WGSL");
        let mut validator = wgpu::naga::valid::Validator::new(
            wgpu::naga::valid::ValidationFlags::all(),
            wgpu::naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .expect("shore_lens.wgsl must pass naga validation");
        let has_vs = module.entry_points.iter().any(|e| e.name == "vs_lens");
        let has_fs = module.entry_points.iter().any(|e| e.name == "fs_lens");
        assert!(has_vs, "expected vs_lens entry point");
        assert!(has_fs, "expected fs_lens entry point");
    }
}

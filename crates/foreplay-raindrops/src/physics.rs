//! Drop and impact physics that drive the procedural splash.
//!
//! Everything here is SI (metres, seconds, kilograms). The renderer never
//! invents timing of its own: each impact is turned into an [`Impact`] whose
//! derived numbers (crater depth, crown height, finger count, jet height and
//! the moments each phase peaks) come from the dimensionless groups below.
//! The shader then only evaluates shapes at `t - t_impact`, so slow motion,
//! pausing and scrubbing are exact: there is no simulation state to drift.
//!
//! Sources for the fits (all used as shape/timing guides, not as claims of
//! a solved Navier-Stokes field):
//! - terminal speed `v(D) = 9.65 - 10.3 exp(-0.6 D_mm)` (Atlas et al. 1973,
//!   fit to Gunn & Kinzer 1949),
//! - drop axis ratio polynomial of Brandes et al. 2002,
//! - splash parameter `K = We * Oh^-0.4` (Mundo et al. 1995; Yarin 2006),
//! - crater depth scaling `~ D Fr^0.25` (Engel 1966; Fedorchenko & Wang 2004),
//! - crown rim finger count growing with `sqrt(We)` (Deegan et al. 2008;
//!   Agbaglah & Deegan 2015),
//! - Worthington jet after cavity collapse (Worthington 1908; Thoroddsen 2008),
//! - capillary-gravity ripples, minimum phase speed 0.23 m/s at 17 mm
//!   wavelength (Lamb 1932).

/// Water density, kg/m^3.
pub const RHO_WATER: f32 = 1000.0;
/// Water surface tension at 20 C, N/m.
pub const SIGMA_WATER: f32 = 0.072;
/// Water dynamic viscosity at 20 C, Pa s.
pub const MU_WATER: f32 = 1.0e-3;
/// Gravity, m/s^2.
pub const G: f32 = 9.81;
/// Refractive index of water for visible light.
pub const IOR_WATER: f32 = 1.333;

/// Terminal fall speed of a raindrop of diameter `d` (m), in m/s.
#[must_use]
pub fn terminal_speed(d: f32) -> f32 {
    let d_mm = d * 1000.0;
    (9.65 - 10.3 * (-0.6 * d_mm).exp()).max(0.0)
}

/// Vertical / horizontal axis ratio of a falling drop (Brandes et al. 2002).
/// Round below 1 mm, about 0.79 at 4 mm.
#[must_use]
pub fn axis_ratio(d: f32) -> f32 {
    let x = (d * 1000.0).clamp(0.0, 8.0);
    if x < 1.0 {
        return 1.0;
    }
    (0.9951 + 0.02510 * x - 0.03644 * x * x + 0.005303 * x * x * x - 0.000_249_2 * x * x * x * x)
        .clamp(0.5, 1.0)
}

/// Weber number `rho U^2 D / sigma`.
#[must_use]
pub fn weber(d: f32, u: f32) -> f32 {
    RHO_WATER * u * u * d / SIGMA_WATER
}

/// Reynolds number `rho U D / mu`.
#[must_use]
pub fn reynolds(d: f32, u: f32) -> f32 {
    RHO_WATER * u * d / MU_WATER
}

/// Ohnesorge number `mu / sqrt(rho sigma D)`.
#[must_use]
pub fn ohnesorge(d: f32) -> f32 {
    MU_WATER / (RHO_WATER * SIGMA_WATER * d.max(1e-5)).sqrt()
}

/// Froude number `U^2 / (g D)`.
#[must_use]
pub fn froude(d: f32, u: f32) -> f32 {
    u * u / (G * d.max(1e-5))
}

/// Splash parameter `K = We * Oh^-0.4`; a crown forms above roughly 2100.
#[must_use]
pub fn splash_k(d: f32, u: f32) -> f32 {
    weber(d.max(1e-5), u) * ohnesorge(d).powf(-0.4)
}

/// Splash onset used for "does this impact make a crown".
pub const SPLASH_K_ONSET: f32 = 2100.0;

/// Natural frequency (Hz) of the lowest (n = 2) shape oscillation of a drop
/// of diameter `d` (Rayleigh 1879).
#[must_use]
pub fn rayleigh_frequency(d: f32) -> f32 {
    let r = 0.5 * d.max(1e-5);
    // omega^2 = n(n-1)(n+2) sigma / (rho R^3), n = 2 -> 8
    (8.0 * SIGMA_WATER / (RHO_WATER * r * r * r)).sqrt() / std::f32::consts::TAU
}

/// What the drop lands in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// A pool deeper than the crater: full crater, crown and Worthington jet.
    DeepPool,
    /// A film of the given depth (shallow puddle): crown and spray, the
    /// crater is cut off by the bottom and the jet is small.
    Film,
}

/// One drop impact with every derived number the renderer needs.
#[derive(Clone, Copy, Debug)]
pub struct Impact {
    /// Impact point on the liquid surface (x, z), metres.
    pub x: f32,
    pub z: f32,
    /// Moment of contact, seconds of simulation time.
    pub t: f32,
    /// Drop diameter, metres.
    pub d: f32,
    /// Impact velocity (vx, vy, vz), m/s; vy is negative.
    pub v: [f32; 3],
    /// Deterministic seed for the per-impact shape variations.
    pub seed: u32,
    /// Dye of the falling drop (0 = same liquid as the pool, 1 = fully dyed).
    pub dye: f32,
    /// Derived: maximum crater depth, metres.
    pub crater_depth: f32,
    /// Derived: time from contact to the deepest crater, seconds.
    pub crater_time: f32,
    /// Derived: maximum crown height above the free surface, metres.
    pub crown_height: f32,
    /// Derived: time from contact to the tallest crown, seconds.
    pub crown_time: f32,
    /// Derived: number of rim fingers (0 when no crown forms).
    pub fingers: u32,
    /// Derived: Worthington jet height, metres (0 when there is no jet).
    pub jet_height: f32,
    /// Derived: time from contact to the jet's highest point, seconds.
    pub jet_time: f32,
    /// Derived: capillary ripple amplitude, metres.
    pub ripple_amp: f32,
    /// Derived: Weber number of the impact.
    pub we: f32,
    /// Derived: splash parameter K.
    pub k: f32,
}

impl Impact {
    /// Build an impact and derive its phases.
    ///
    /// `film_depth` is only used for [`Target::Film`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        x: f32,
        z: f32,
        t: f32,
        d: f32,
        v: [f32; 3],
        seed: u32,
        dye: f32,
        target: Target,
        film_depth: f32,
    ) -> Self {
        let d = d.max(1e-5);
        let u = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(0.05);
        let un = (-v[1]).max(0.05);
        let we = weber(d, un);
        let k = splash_k(d, un);
        let fr = froude(d, un);

        // Crater: depth ~ D Fr^(1/4), reached after ~ sqrt(depth / g).
        let mut crater_depth = (0.42 * d * fr.powf(0.25)).min(3.2 * d);
        let crater_time = 0.75 * (crater_depth / G).sqrt();
        // Crown: grows with We^(1/4); it peaks well before the crater does.
        let splashing = k > SPLASH_K_ONSET;
        let crown_scale = if splashing {
            1.0
        } else {
            // Below onset the "crown" is a low rounded rim with no fingers.
            0.35 * (k / SPLASH_K_ONSET).clamp(0.0, 1.0)
        };
        let mut crown_height = 0.58 * d * we.powf(0.25) * crown_scale;
        let crown_time = 0.36 * crater_time;
        let fingers = if splashing {
            (0.5 * we.sqrt()).round().clamp(10.0, 24.0) as u32
        } else {
            0
        };
        // Jet: the collapsing cavity focuses into a column ~1.6x crater depth.
        let mut jet_height = if we > 60.0 { 2.1 * crater_depth } else { 0.6 * crater_depth };
        let jet_time = 2.0 * crater_time + 0.9 * crater_time;
        let ripple_amp = 0.12 * crater_depth;

        if target == Target::Film {
            // The bottom stops the cavity: shallow crater, more spray, little jet.
            let cap = 0.85 * film_depth.max(0.2 * d);
            if crater_depth > cap {
                crater_depth = cap;
            }
            jet_height *= 0.25;
            crown_height = crown_height.min(2.2 * d);
        }
        // Never let a crown be taller than a few drop diameters.
        crown_height = crown_height.min(3.0 * d);
        let _ = u;
        Self {
            x,
            z,
            t,
            d,
            v,
            seed,
            dye,
            crater_depth,
            crater_time,
            crown_height,
            crown_time,
            fingers,
            jet_height,
            jet_time,
            ripple_amp,
            we,
            k,
        }
    }

    /// Seconds after contact when every visible trace of this impact is gone
    /// (secondary droplets included).
    #[must_use]
    pub fn lifetime(&self) -> f32 {
        (self.jet_time * 2.6).max(0.12) + 0.35
    }

    /// Seconds before contact when the falling drop enters a view `height`
    /// metres tall above the surface.
    #[must_use]
    pub fn lead_time(&self, height: f32) -> f32 {
        height / (-self.v[1]).max(0.05)
    }
}

/// Raindrop size distribution (Marshall & Palmer 1948): exponential in D with
/// slope `4.1 R^-0.21` per mm for rain rate `R` mm/h. Returns D in metres for
/// a uniform sample `u` in (0,1), truncated to `[0.5, 5]` mm.
#[must_use]
pub fn marshall_palmer_diameter(rain_mm_h: f32, u: f32) -> f32 {
    let lambda = 4.1 * rain_mm_h.max(0.1).powf(-0.21); // 1/mm
    let lo = 0.5f32;
    let hi = 5.0f32;
    // Inverse CDF of the truncated exponential.
    let a = (-lambda * lo).exp();
    let b = (-lambda * hi).exp();
    let x = a - u.clamp(0.0, 1.0) * (a - b);
    (-(x.ln()) / lambda) * 1.0e-3
}

/// Number of drops per square metre per second for rain rate `R` mm/h, using
/// the mean drop volume of the truncated Marshall-Palmer spectrum.
#[must_use]
pub fn drop_flux(rain_mm_h: f32) -> f32 {
    // Integrate mean volume numerically over the inverse CDF.
    let n = 64;
    let mut vol = 0.0f32;
    for i in 0..n {
        let u = (i as f32 + 0.5) / n as f32;
        let d = marshall_palmer_diameter(rain_mm_h, u);
        vol += std::f32::consts::PI / 6.0 * d * d * d;
    }
    vol /= n as f32;
    let depth_rate = rain_mm_h * 1.0e-3 / 3600.0; // m/s
    depth_rate / vol
}

/// Kinematic viscosity of water at 20 C, m^2/s.
pub const NU_WATER: f32 = 1.0e-6;

/// The rain of one rate as the renderer needs it: who is in the air, who hits the ground,
/// and how many, normalised so the drops together carry exactly the rain rate.
///
/// Marshall-Palmer counts drops per volume of air. The drops that *arrive* are that count
/// times fall speed, so the ground sees relatively more big drops than the air holds.
#[derive(Clone, Copy, Debug)]
pub struct RainSpectrum {
    /// Diameters (m) at evenly spaced quantiles of the drops in the air.
    pub air: [f32; Self::N],
    /// Diameters (m) at evenly spaced quantiles of the drops arriving on the ground.
    pub ground: [f32; Self::N],
    /// Drops per cubic metre of air.
    pub per_m3: f32,
    /// Drops arriving per square metre per second.
    pub per_m2_s: f32,
}

impl RainSpectrum {
    pub const N: usize = 32;

    #[must_use]
    pub fn new(rain_mm_h: f32) -> Self {
        const BINS: usize = 512;
        let rain_mm_h = if rain_mm_h.is_finite() { rain_mm_h.max(0.0) } else { 0.0 };
        let (lo, hi) = (0.5f32, 5.0f32);
        let lambda = 4.1 * rain_mm_h.max(0.1).powf(-0.21);
        let step = (hi - lo) / BINS as f32;
        let d_at = |i: usize| lo + (i as f32 + 0.5) * step;
        let quantiles = |weight: &dyn Fn(f32) -> f32| {
            let total: f32 = (0..BINS).map(|i| weight(d_at(i))).sum();
            let mut out = [hi * 1.0e-3; Self::N];
            let (mut sum, mut q) = (0.0, 0);
            for i in 0..BINS {
                sum += weight(d_at(i)) / total;
                while q < Self::N && sum >= (q as f32 + 0.5) / Self::N as f32 {
                    out[q] = d_at(i) * 1.0e-3;
                    q += 1;
                }
            }
            out
        };
        let count = |mm: f32| (-lambda * mm).exp();
        let speed = |mm: f32| terminal_speed(mm * 1.0e-3);
        let air = quantiles(&count);
        let ground = quantiles(&|mm| count(mm) * speed(mm));
        let mean = |f: &dyn Fn(f32) -> f32, d: &[f32]| d.iter().map(|&x| f(x)).sum::<f32>() / d.len() as f32;
        let volume = mean(&|d| std::f32::consts::PI / 6.0 * d * d * d, &ground);
        let per_m2_s = rain_mm_h.max(0.0) * 1.0e-3 / 3600.0 / volume;
        Self { air, ground, per_m3: per_m2_s / mean(&terminal_speed, &air), per_m2_s }
    }
}

/// Angular frequency (1/s) of capillary-gravity waves of wavenumber `k` (1/m) on deep water.
#[must_use]
pub fn wave_omega(k: f32) -> f32 {
    (G * k + SIGMA_WATER / RHO_WATER * k * k * k).sqrt()
}

/// Slowest group speed of waves on water, m/s: inside `GROUP_MIN * t` a ripple ring is calm.
pub const GROUP_MIN: f32 = 0.177;

/// Surface height (m) at distance `rho` and time `t` after a cavity of depth `depth` and
/// radius `radius` is released on calm deep water.
///
/// Linear wave theory (Cauchy-Poisson problem, stationary phase): each distance shows the
/// one wavenumber whose *group* speed is `rho / t`, so the ring is a chirp, finest at the
/// outside, with a calm disc inside, damped by viscosity as `exp(-2 nu k^2 t)`. The shader's
/// `ripple` is this function; the test checks it against the full wave integral.
#[must_use]
pub fn ripple_height(rho: f32, t: f32, depth: f32, radius: f32) -> f32 {
    if t <= 0.0 || rho <= 0.0 {
        return 0.0;
    }
    let v = rho / t;
    if v <= GROUP_MIN {
        return 0.0;
    }
    let s = SIGMA_WATER / RHO_WATER;
    let mut k = (4.0 * v * v / (9.0 * s)).max(370.0);
    for _ in 0..4 {
        let cg = (G + 3.0 * s * k * k) / (2.0 * wave_omega(k));
        k *= (v / cg) * (v / cg);
        k = k.max(370.0);
    }
    let w = wave_omega(k);
    let cg = (G + 3.0 * s * k * k) / (2.0 * w);
    let bend = ((3.0 * s * k - cg * cg) / w).max(2.0e-5);
    let q = 0.25 * k * k * radius * radius;
    let source = 0.5 * depth * radius * radius * q * (-q).exp();
    let calm = ((v / GROUP_MIN - 1.0) / 0.15).clamp(0.0, 1.0);
    -source * k / (k * rho * t * bend).sqrt() * (k * rho - w * t).sin() * (-2.0 * NU_WATER * k * k * t).exp() * calm
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_speed_matches_gunn_kinzer_fit() {
        assert!((terminal_speed(0.001) - 4.0).abs() < 0.05);
        assert!((terminal_speed(0.004) - 8.72).abs() < 0.05);
        assert!(terminal_speed(0.005) < 9.65);
    }

    #[test]
    fn axis_ratio_round_small_oblate_large() {
        assert_eq!(axis_ratio(0.0008), 1.0);
        let r4 = axis_ratio(0.004);
        assert!((r4 - 0.79).abs() < 0.03, "{r4}");
    }

    #[test]
    fn drizzle_does_not_crown_rain_does() {
        let k05 = splash_k(0.0005, terminal_speed(0.0005));
        let k3 = splash_k(0.003, terminal_speed(0.003));
        assert!(k05 < SPLASH_K_ONSET);
        assert!(k3 > SPLASH_K_ONSET);
    }

    #[test]
    fn phases_are_ordered_and_millisecond_scale() {
        let i = Impact::new(0.0, 0.0, 0.0, 0.004, [0.0, -3.1, 0.0], 1, 1.0, Target::DeepPool, 0.0);
        assert!(i.crown_time < i.crater_time);
        assert!(i.crater_time < i.jet_time);
        // 5000 fps footage: crown is up within ~10 ms, jet tens of ms later.
        assert!(i.crown_time > 0.002 && i.crown_time < 0.012, "{}", i.crown_time);
        assert!(i.jet_time > 0.03 && i.jet_time < 0.09, "{}", i.jet_time);
        assert!(i.fingers >= 8 && i.fingers <= 30);
        assert!(i.crater_depth > 1.0 * i.d && i.crater_depth < 3.3 * i.d);
    }

    #[test]
    fn film_caps_crater_and_jet() {
        let deep = Impact::new(0.0, 0.0, 0.0, 0.004, [0.0, -8.7, 0.0], 1, 0.0, Target::DeepPool, 0.0);
        let film = Impact::new(0.0, 0.0, 0.0, 0.004, [0.0, -8.7, 0.0], 1, 0.0, Target::Film, 0.004);
        assert!(film.crater_depth <= 0.85 * 0.004 + 1e-6);
        assert!(film.jet_height < deep.jet_height);
    }

    #[test]
    fn marshall_palmer_range_and_flux() {
        for i in 0..10 {
            let d = marshall_palmer_diameter(10.0, i as f32 / 9.0);
            assert!((0.000_49..=0.005_01).contains(&d), "{d}");
        }
        let f = drop_flux(10.0);
        assert!(f > 300.0 && f < 5000.0, "{f}");
    }

    #[test]
    fn rayleigh_oscillation_tens_of_hertz() {
        let f = rayleigh_frequency(0.004);
        assert!(f > 20.0 && f < 80.0, "{f}");
    }

    #[test]
    fn spectrum_carries_the_rain_rate_and_favours_big_drops_on_the_ground() {
        for r in [2.0, 10.0, 25.0, 50.0] {
            let s = RainSpectrum::new(r);
            let volume: f32 = s.ground.iter().map(|d| std::f32::consts::PI / 6.0 * d * d * d).sum::<f32>() / 32.0;
            let mm_h = s.per_m2_s * volume * 3.6e6;
            assert!((mm_h / r - 1.0).abs() < 1e-3, "{mm_h} vs {r}");
            assert!(s.ground.iter().sum::<f32>() > s.air.iter().sum::<f32>());
        }
        // Heavy rain: hundreds to a couple of thousand drops in a cubic metre of air.
        let n = RainSpectrum::new(25.0).per_m3;
        assert!((200.0..3000.0).contains(&n), "{n}");
    }

    #[test]
    fn ripples_match_the_full_wave_integral() {
        let bessel0 = |x: f64| {
            let n = 400;
            (0..n).map(|i| (x * ((i as f64 + 0.5) / n as f64 * std::f64::consts::PI).sin()).cos()).sum::<f64>() / n as f64
        };
        let (depth, radius) = (0.004f64, 0.005f64);
        let exact = |rho: f64, t: f64| {
            let (n, top) = (6000, 3000.0);
            let dk = top / n as f64;
            (0..n)
                .map(|i| {
                    let k = (i as f64 + 0.5) * dk;
                    let q = 0.25 * k * k * radius * radius;
                    let h = -0.5 * depth * radius * radius * q * (-q).exp();
                    let w = (9.81 * k + 7.2e-5 * k * k * k).sqrt();
                    h * bessel0(k * rho) * (w * t).cos() * (-2.0e-6 * k * k * t).exp() * k * dk
                })
                .sum::<f64>()
        };
        // Stationary phase is a late-time result: it tightens as the ring grows.
        for (t, bound) in [(0.1f64, 0.30), (0.2, 0.2), (0.4, 0.15)] {
            let (mut err, mut all) = (0.0, 0.0);
            for i in 0..60 {
                // From just outside the calm disc to beyond the front.
                let rho = t * (0.24 + 0.30 * i as f64 / 59.0);
                let e = exact(rho, t);
                let a = f64::from(ripple_height(rho as f32, t as f32, depth as f32, radius as f32));
                err += (a - e).powi(2);
                all += e * e;
            }
            let rel = (err / all).sqrt();
            println!("ripple t {t}: relative error {rel:.3}");
            assert!(rel < bound, "t {t}: relative error {rel}");
        }
    }

    #[test]
    fn no_wave_is_slower_than_water_allows() {
        let slowest = (1..4000).map(|k| wave_omega(k as f32) / k as f32).fold(f32::MAX, f32::min);
        assert!((slowest - 0.231).abs() < 0.003, "{slowest}");
        let group = (1..4000)
            .map(|k| wave_omega(k as f32 + 0.5) - wave_omega(k as f32 - 0.5))
            .fold(f32::MAX, f32::min);
        assert!((group - GROUP_MIN).abs() < 0.003, "{group}");
    }

    #[test]
    fn zero_negative_and_nan_diameters_stay_finite() {
        for d in [0.0f32, -0.01, f32::NAN] {
            assert!(ohnesorge(d).is_finite());
            assert!(froude(d, 5.0).is_finite());
            assert!(splash_k(d, 5.0).is_finite());
            assert!(rayleigh_frequency(d).is_finite());
            let imp = Impact::new(0.0, 0.0, 0.0, d, [0.0, -5.0, 0.0], 1, 0.0, Target::DeepPool, 0.0);
            assert!(imp.crater_depth.is_finite() && imp.crown_height.is_finite() && imp.jet_height.is_finite());
        }
        let s = RainSpectrum::new(f32::NAN);
        assert_eq!(s.per_m2_s, 0.0);
        assert_eq!(s.per_m3, 0.0);
        assert!(s.air.iter().all(|x| x.is_finite()));
        assert!(s.ground.iter().all(|x| x.is_finite()));
    }
}

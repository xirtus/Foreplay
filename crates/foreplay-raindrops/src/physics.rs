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
    MU_WATER / (RHO_WATER * SIGMA_WATER * d).sqrt()
}

/// Froude number `U^2 / (g D)`.
#[must_use]
pub fn froude(d: f32, u: f32) -> f32 {
    u * u / (G * d)
}

/// Splash parameter `K = We * Oh^-0.4`; a crown forms above roughly 2100.
#[must_use]
pub fn splash_k(d: f32, u: f32) -> f32 {
    weber(d, u) * ohnesorge(d).powf(-0.4)
}

/// Splash onset used for "does this impact make a crown".
pub const SPLASH_K_ONSET: f32 = 2100.0;

/// Natural frequency (Hz) of the lowest (n = 2) shape oscillation of a drop
/// of diameter `d` (Rayleigh 1879).
#[must_use]
pub fn rayleigh_frequency(d: f32) -> f32 {
    let r = 0.5 * d;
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
        let mut crown_height = 0.46 * d * we.powf(0.25) * crown_scale;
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
}

//! Showcase sets, camera and the deterministic impact schedule.

use crate::physics::{self, Impact, Target};

/// Which set is on stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Set {
    /// Studio drop: a dyed blue drop into a milky pink pool against a dark
    /// backdrop with a warm spotlight (the 5000 fps reference look).
    Studio,
    /// Garden rain: clear rain on a puddle over wet asphalt, foliage bokeh.
    Garden,
}

impl Set {
    #[must_use]
    pub fn id(self) -> f32 {
        match self {
            Set::Studio => 0.0,
            Set::Garden => 1.0,
        }
    }

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Set::Studio => "studio",
            Set::Garden => "garden",
        }
    }

    #[must_use]
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "studio" | "s" => Some(Set::Studio),
            "garden" | "rain" | "g" => Some(Set::Garden),
            _ => None,
        }
    }
}

/// Macro camera: a real thin lens (focal length, f-number, focus distance)
/// on a full-frame sensor, aimed at a point on the liquid.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub target: [f32; 3],
    /// Distance from target, metres.
    pub distance: f32,
    /// Orbit angle around the vertical axis, radians.
    pub yaw: f32,
    /// Elevation above the liquid, radians.
    pub pitch: f32,
    /// Focal length, metres (0.1 = 100 mm macro).
    pub focal: f32,
    /// f-number.
    pub f_number: f32,
    /// Extra focus offset from the target distance, metres.
    pub focus_offset: f32,
}

/// Full-frame sensor height, metres.
pub const SENSOR_HEIGHT: f32 = 0.024;

impl Camera {
    #[must_use]
    pub fn for_set(set: Set) -> Self {
        match set {
            Set::Studio => Self {
                target: [0.0, 0.0045, 0.0],
                distance: 0.26,
                yaw: 0.0,
                pitch: 0.12,
                focal: 0.1,
                f_number: 11.0,
                focus_offset: 0.0,
            },
            Set::Garden => Self {
                target: [0.0, 0.002, 0.0],
                distance: 0.30,
                yaw: 0.0,
                pitch: 0.22,
                focal: 0.1,
                f_number: 16.0,
                focus_offset: 0.0,
            },
        }
    }

    #[must_use]
    pub fn eye(&self) -> [f32; 3] {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        [
            self.target[0] + self.distance * cp * sy,
            self.target[1] + self.distance * sp,
            self.target[2] + self.distance * cp * cy,
        ]
    }

    /// Vertical field of view (radians) of the lens focused at the target.
    /// Macro focusing extends the lens, which narrows the view (image
    /// distance `v = 1 / (1/f - 1/u)`).
    #[must_use]
    pub fn fov_y(&self) -> f32 {
        let u = self.focus_distance();
        let v = 1.0 / (1.0 / self.focal - 1.0 / u).max(1.0e-3);
        2.0 * (0.5 * SENSOR_HEIGHT / v).atan()
    }

    #[must_use]
    pub fn focus_distance(&self) -> f32 {
        (self.distance + self.focus_offset).max(self.focal * 1.05)
    }

    /// Circle-of-confusion constant in pixels: `coc_px = k * |z - zf| / z`.
    #[must_use]
    pub fn coc_k_px(&self, image_height_px: f32) -> f32 {
        let zf = self.focus_distance();
        let f = self.focal;
        let coc_sensor = f * f / (self.f_number * (zf - f));
        // Sensor-to-image scaling uses the extended image distance so the
        // full sensor height maps to the image height.
        coc_sensor / SENSOR_HEIGHT * image_height_px
    }

    /// Magnification at the focus plane.
    #[must_use]
    pub fn magnification(&self) -> f32 {
        let u = self.focus_distance();
        self.focal / (u - self.focal)
    }
}

/// splitmix32-style integer hash.
#[must_use]
pub fn hash_u32(mut x: u32) -> u32 {
    x = x.wrapping_add(0x9E37_79B9);
    x = (x ^ (x >> 16)).wrapping_mul(0x85EB_CA6B);
    x = (x ^ (x >> 13)).wrapping_mul(0xC2B2_AE35);
    x ^ (x >> 16)
}

#[must_use]
pub fn hash_f(x: u32) -> f32 {
    (hash_u32(x) >> 8) as f32 / 16_777_216.0
}

/// Deterministic impact schedule for a set. `events_around(t)` returns every
/// impact whose falling drop or splash is visible at simulation time `t`.
#[derive(Clone, Debug)]
pub struct Schedule {
    pub set: Set,
    /// Rain rate for the garden, mm/h.
    pub rain_mm_h: f32,
    /// Half size of the square patch the rain falls on, metres.
    pub patch_half: f32,
    /// Puddle depth, metres.
    pub film_depth: f32,
    /// Height above the surface where drops become visible, metres.
    pub fall_height: f32,
}

/// Length of one studio hero cycle, simulation seconds.
pub const STUDIO_CYCLE: f32 = 0.24;
/// Period of the garden hero drop, simulation seconds.
pub const GARDEN_HERO_PERIOD: f32 = 0.6;

impl Schedule {
    #[must_use]
    pub fn for_set(set: Set) -> Self {
        match set {
            Set::Studio => Self {
                set,
                rain_mm_h: 0.0,
                patch_half: 0.05,
                film_depth: 0.05,
                fall_height: 0.05,
            },
            Set::Garden => Self {
                set,
                rain_mm_h: 25.0,
                patch_half: 0.16,
                film_depth: 0.005,
                fall_height: 0.12,
            },
        }
    }

    fn target(&self) -> Target {
        match self.set {
            Set::Studio => Target::DeepPool,
            Set::Garden => Target::Film,
        }
    }

    /// Collect impacts visible at `t`, nearest-to-camera-focus first, capped.
    pub fn events_around(&self, t: f32, cap: usize, out: &mut Vec<Impact>) {
        out.clear();
        match self.set {
            Set::Studio => self.studio_events(t, out),
            Set::Garden => self.garden_events(t, out),
        }
        // Keep the most important: hero/near-center first.
        out.sort_by(|a, b| {
            let da = a.x * a.x + a.z * a.z - a.d * 50.0;
            let db = b.x * b.x + b.z * b.z - b.d * 50.0;
            da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
        });
        out.truncate(cap);
    }

    fn studio_events(&self, t: f32, out: &mut Vec<Impact>) {
        // One hero drop per cycle, at the target point; the drop leaves a
        // 2.6 mm..4.4 mm nozzle at ~3 m/s (a 0.45 m fall), like the lab rig.
        let c0 = (t / STUDIO_CYCLE).floor() as i64;
        for c in (c0 - 2)..=(c0 + 1) {
            let seed = hash_u32(c as u32 ^ 0x51ab_c0de);
            let ti = c as f32 * STUDIO_CYCLE + 0.03;
            let d = 0.0042;
            let speed = (2.0 * physics::G * 0.45).sqrt();
            let jx = (hash_f(seed ^ 1) - 0.5) * 0.0006;
            let jz = (hash_f(seed ^ 2) - 0.5) * 0.0006;
            let imp = Impact::new(jx, jz, ti, d, [0.0, -speed, 0.0], seed, 1.0, self.target(), self.film_depth);
            if t > ti - imp.lead_time(self.fall_height) && t < ti + imp.lifetime() {
                out.push(imp);
            }
        }
    }

    fn garden_events(&self, t: f32, out: &mut Vec<Impact>) {
        // Rain: Poisson in space-time, bucketed by 5 ms of simulation time.
        let flux = physics::drop_flux(self.rain_mm_h); // drops / m^2 / s
        // Rain only falls where the macro lens can see it: a wedge from just
        // in front of the focus point to 16 cm behind it, as wide as the view
        // (plus a margin for spray flying in from the sides).
        let (z_near, z_far) = (0.06f32, -0.16f32);
        let half_w = |z: f32| 0.015 + (0.30 - z) * 0.13;
        let area = (z_near - z_far) * (half_w(z_near) + half_w(z_far));
        let bucket = 0.005f32;
        let per_bucket = flux * area * bucket;
        let wind = [0.35f32, 0.0, -0.15];
        let back = 0.42f32; // longest splash life
        let ahead = self.fall_height / 2.0; // slowest visible drop is ~2 m/s
        let b0 = ((t - back) / bucket).floor() as i64;
        let b1 = ((t + ahead) / bucket).ceil() as i64;
        for b in b0..=b1 {
            let bs = hash_u32(b as u32 ^ 0x7a11_d00d);
            // Poisson count by inversion (per_bucket is small).
            let mut n = 0u32;
            let mut p = (-per_bucket).exp();
            let mut cdf = p;
            let u = hash_f(bs);
            while u > cdf && n < 64 {
                n += 1;
                p *= per_bucket / n as f32;
                cdf += p;
            }
            for i in 0..n {
                let s = hash_u32(bs ^ (i.wrapping_mul(0x9E37_79B9)));
                let ti = (b as f32 + hash_f(s ^ 3)) * bucket;
                let d = physics::marshall_palmer_diameter(self.rain_mm_h, hash_f(s ^ 4));
                let vt = physics::terminal_speed(d);
                // Area-uniform sample of the trapezoid (width grows with depth).
                let (w0, w1) = (half_w(z_near), half_w(z_far));
                let uz = hash_f(s ^ 6);
                let f = if (w1 - w0).abs() < 1e-6 { uz } else { ((w0 * w0 + uz * (w1 * w1 - w0 * w0)).sqrt() - w0) / (w1 - w0) };
                let z = z_near + (z_far - z_near) * f;
                let x = (hash_f(s ^ 5) * 2.0 - 1.0) * half_w(z);
                let imp = Impact::new(x, z, ti, d, [wind[0], -vt, wind[2]], s, 0.0, self.target(), self.film_depth);
                if t > ti - imp.lead_time(self.fall_height) && t < ti + imp.lifetime() {
                    out.push(imp);
                }
            }
        }
        // Hero drops: a big drop lands near the focus point every period.
        let h0 = (t / GARDEN_HERO_PERIOD).floor() as i64;
        for h in (h0 - 1)..=(h0 + 1) {
            let s = hash_u32(h as u32 ^ 0x4e40_0001);
            let ti = h as f32 * GARDEN_HERO_PERIOD + 0.08;
            let d = 0.0036 + 0.0008 * hash_f(s ^ 1);
            let vt = physics::terminal_speed(d);
            let x = (hash_f(s ^ 2) - 0.5) * 0.004;
            let z = (hash_f(s ^ 3) - 0.5) * 0.004;
            let imp = Impact::new(x, z, ti, d, [0.1, -vt, -0.05], s, 0.0, self.target(), self.film_depth);
            if t > ti - imp.lead_time(self.fall_height) && t < ti + imp.lifetime() {
                out.push(imp);
            }
        }
    }
}

/// Playback speed over wall-clock time: realtime, slow motion and smooth
/// speed ramps between them (film-style time remapping).
#[derive(Clone, Debug)]
pub struct Timeline {
    /// (wall seconds at which this speed is reached, slow-motion factor).
    /// A factor of 200 means 200x slower than real time (5000 fps look at 25 fps).
    pub keys: Vec<(f32, f32)>,
    pub looped: bool,
    /// Simulation seconds added to the integrated time (aligns a hero impact
    /// with the slow-motion hold).
    pub offset: f32,
    /// Simulation seconds per loop when looped and aligned (a whole number of
    /// hero periods, so every loop lands its impact in the hold); 0 = free.
    pub loop_sim: f32,
}

impl Timeline {
    #[must_use]
    pub fn constant(factor: f32) -> Self {
        Self { keys: vec![(0.0, factor)], looped: false, offset: 0.0, loop_sim: 0.0 }
    }

    /// The showcase: realtime rain, ramp into 200x as a hero drop lands, hold,
    /// ramp back out. Interpolation is in log(speed) with smoothstep.
    #[must_use]
    pub fn showcase() -> Self {
        Self {
            keys: vec![(0.0, 1.0), (3.0, 1.0), (4.2, 200.0), (16.0, 200.0), (17.2, 1.0), (20.0, 1.0)],
            looped: true,
            offset: 0.0,
            loop_sim: 0.0,
        }
    }

    /// Wall time at which the showcase hero impact lands (early in the hold).
    pub const SHOWCASE_IMPACT_WALL: f32 = 4.6;

    /// Shift simulation time so that a hero impact (at `first + k * period`
    /// simulation seconds) lands at [`Self::SHOWCASE_IMPACT_WALL`] in every loop.
    pub fn align_hero(&mut self, first: f32, period: f32) {
        if !self.looped {
            return;
        }
        self.offset = 0.0;
        self.loop_sim = 0.0;
        let raw_at = self.raw_sim(Self::SHOWCASE_IMPACT_WALL);
        // Next impact at or after raw_at, then shift so raw_at hits it exactly
        // minus a short lead (the drop is seen falling into frame first).
        let lead = 0.004;
        let k = ((raw_at + lead - first) / period).ceil();
        self.offset = first + k * period - lead - raw_at;
        let raw_loop = self.raw_sim(self.period());
        self.loop_sim = (raw_loop / period).ceil() * period;
    }

    #[must_use]
    pub fn period(&self) -> f32 {
        self.keys.last().map_or(0.0, |k| k.0)
    }

    /// Slow-motion factor at wall time `w`.
    #[must_use]
    pub fn factor_at(&self, w: f32) -> f32 {
        let w = if self.looped && self.period() > 0.0 { w.rem_euclid(self.period()) } else { w };
        let k = &self.keys;
        if k.len() == 1 || w <= k[0].0 {
            return k[0].1;
        }
        for i in 1..k.len() {
            if w <= k[i].0 {
                let (w0, f0) = k[i - 1];
                let (w1, f1) = k[i];
                let x = ((w - w0) / (w1 - w0).max(1e-6)).clamp(0.0, 1.0);
                let s = x * x * (3.0 - 2.0 * x);
                return (f0.ln() + (f1.ln() - f0.ln()) * s).exp();
            }
        }
        k[k.len() - 1].1
    }

    /// Simulation time reached after `w` wall seconds (integral of 1/factor).
    #[must_use]
    pub fn sim_time(&self, w: f32) -> f32 {
        if self.looped && self.loop_sim > 0.0 && self.period() > 0.0 {
            let n = (w / self.period()).floor();
            return n * self.loop_sim + self.offset + self.raw_sim(w - n * self.period());
        }
        self.offset + self.raw_sim(w)
    }

    fn raw_sim(&self, w: f32) -> f32 {
        let step = 1.0 / 240.0;
        let mut acc = 0.0f32;
        let mut x = 0.0f32;
        while x + step <= w {
            acc += step / self.factor_at(x + 0.5 * step);
            x += step;
        }
        acc + (w - x) / self.factor_at(w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn studio_has_one_hero_in_view() {
        let s = Schedule::for_set(Set::Studio);
        let mut v = Vec::new();
        s.events_around(0.03 + 0.01, 64, &mut v);
        assert!(!v.is_empty());
        assert!(v.iter().all(|e| e.k > physics::SPLASH_K_ONSET));
    }

    #[test]
    fn garden_rain_is_deterministic_and_dense() {
        let s = Schedule::for_set(Set::Garden);
        let mut a = Vec::new();
        let mut b = Vec::new();
        s.events_around(1.234, 256, &mut a);
        s.events_around(1.234, 256, &mut b);
        assert_eq!(a.len(), b.len());
        assert!(a.len() > 20, "{}", a.len());
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.seed, y.seed);
        }
    }

    #[test]
    fn macro_camera_frames_centimetres() {
        let c = Camera::for_set(Set::Studio);
        let h = 2.0 * c.distance * (0.5 * c.fov_y()).tan();
        assert!(h > 0.02 && h < 0.08, "frame height {h}");
        assert!(c.magnification() > 0.3);
    }

    #[test]
    fn timeline_ramps_and_integrates() {
        let tl = Timeline::showcase();
        assert!((tl.factor_at(1.0) - 1.0).abs() < 1e-4);
        assert!((tl.factor_at(10.0) - 200.0).abs() < 1e-2);
        let t3 = tl.sim_time(3.0);
        assert!((t3 - 3.0).abs() < 0.01);
        let t16 = tl.sim_time(16.0);
        assert!(t16 - t3 < 0.4, "slow motion advances little sim time: {}", t16 - t3);
    }

    #[test]
    fn aligned_showcase_lands_hero_in_hold() {
        for (first, period) in [(0.03, STUDIO_CYCLE), (0.08, GARDEN_HERO_PERIOD)] {
            let mut tl = Timeline::showcase();
            tl.align_hero(first, period);
            for lp in 0..3 {
                let w = Timeline::SHOWCASE_IMPACT_WALL + lp as f32 * tl.period();
                let t = tl.sim_time(w) + 0.004;
                let k = ((t - first) / period).round();
                assert!((t - (first + k * period)).abs() < 2e-4, "loop {lp}: {t}");
                assert!(tl.factor_at(w) > 150.0);
            }
        }
    }
}

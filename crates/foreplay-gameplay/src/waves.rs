//! CPU wave field for gameplay (boards, swimmers, buoyancy).
//!
//! Two layers:
//! - [`SeaState`]: an Airy (linear) swell set fitted to a wind sea (default
//!   8.5 m/s, travelling along 2.35 rad, i.e. the island renderer's IFFT
//!   spectrum inputs). Seven long-crested components around the peak of a
//!   Pierson-Moskowitz spectrum; heights, slopes and surface orbital velocity
//!   are analytic, so the rigs can sample them anywhere, deterministically.
//! - [`SurfSet`]: a shoaling, peeling groundswell that breaks on one beach.
//!   Waves travel shoreward along `-dir`; their phase is integrated through
//!   the beach's depth profile with the full dispersion relation, heights
//!   follow Green's law up to the depth-limited break (H/d = gamma), crests
//!   skew forward as they shoal, and a break line set at `peel_angle` to the
//!   crests makes each wave break first at the peak and then peel along the
//!   shoulder at roughly the phase speed.
//!
//! The island renderer draws the surf set itself from [`SurfSet::tables`]
//! (same phase, height and skew), so a board rides the breaker it shows.

use crate::math::{G, lerp, smoothstep};
use bevy_math::Vec2;
use std::f32::consts::{PI, TAU};

/// One linear wave component.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveComp {
    /// Amplitude (m).
    pub amp: f32,
    /// Wavenumber (rad/m).
    pub k: f32,
    /// Angular frequency (rad/s).
    pub omega: f32,
    /// Unit travel direction (xz).
    pub dir: Vec2,
    /// Phase offset (rad).
    pub phase: f32,
}

/// Height, gradient and surface current of a wave field at a point.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WaveSample {
    pub height: f32,
    /// d(height)/dx, d(height)/dz.
    pub grad: Vec2,
    /// Horizontal surface water velocity (m/s).
    pub flow: Vec2,
    /// 0..1 whitewater / breaking crest.
    pub breaking: f32,
}

impl WaveSample {
    #[allow(clippy::should_implement_trait)]
    #[must_use]
    pub fn add(self, o: WaveSample) -> WaveSample {
        WaveSample {
            height: self.height + o.height,
            grad: self.grad + o.grad,
            flow: self.flow + o.flow,
            breaking: self.breaking.max(o.breaking),
        }
    }
}

/// Deep-water swell fitted to a wind speed and direction.
#[derive(Clone, Debug, PartialEq)]
pub struct SeaState {
    pub wind_speed: f32,
    /// Travel direction angle: direction = (cos, sin) in xz.
    pub wind_dir: f32,
    pub comps: Vec<WaveComp>,
}

impl SeaState {
    /// Build the swell set for a fully developed wind sea, scaled by `scale`
    /// (1 = Pierson-Moskowitz significant height 0.21 U²/g).
    #[must_use]
    pub fn new(wind_speed: f32, wind_dir: f32, scale: f32) -> Self {
        let u = wind_speed.max(0.5);
        let wp = 0.877 * G / u; // PM peak frequency
        let hs = 0.21 * u * u / G * scale;
        // (frequency ratio, direction offset, relative energy, phase)
        let table: [(f32, f32, f32, f32); 7] = [
            (0.80, 0.10, 0.55, 0.3),
            (0.92, -0.22, 0.85, 2.1),
            (1.00, 0.00, 1.00, 4.0),
            (1.12, 0.35, 0.80, 1.2),
            (1.30, -0.45, 0.55, 5.3),
            (1.65, 0.62, 0.30, 3.3),
            (2.10, -0.80, 0.16, 0.7),
        ];
        let esum: f32 = table.iter().map(|t| t.2).sum();
        // Hs = 4 sqrt(m0), m0 = sum a²/2
        let m0 = (hs / 4.0).powi(2);
        let comps = table
            .iter()
            .map(|&(fr, dd, e, ph)| {
                let omega = wp * fr;
                let amp = (2.0 * m0 * e / esum).sqrt();
                let a = wind_dir + dd;
                WaveComp {
                    amp,
                    k: omega * omega / G,
                    omega,
                    dir: Vec2::new(a.cos(), a.sin()),
                    phase: ph,
                }
            })
            .collect();
        Self {
            wind_speed,
            wind_dir,
            comps,
        }
    }

    /// Significant wave height of the set (m).
    #[must_use]
    pub fn significant_height(&self) -> f32 {
        4.0 * (self.comps.iter().map(|c| c.amp * c.amp * 0.5).sum::<f32>()).sqrt()
    }

    /// Sample at (x, z), time t. `depth` (m, >0 water) damps the swell in the
    /// shallows where the surf set takes over.
    #[must_use]
    pub fn sample(&self, x: f32, z: f32, t: f32, depth: f32) -> WaveSample {
        let mut s = WaveSample::default();
        let p = Vec2::new(x, z);
        for c in &self.comps {
            let damp = smoothstep(0.3, 0.35 * TAU / c.k, depth);
            if damp <= 0.0 {
                continue;
            }
            let th = c.k * c.dir.dot(p) - c.omega * t + c.phase;
            let (sn, cs) = th.sin_cos();
            let a = c.amp * damp;
            s.height += a * cs;
            s.grad += -a * c.k * sn * c.dir;
            s.flow += a * c.omega * cs * c.dir;
        }
        s
    }
}

/// Solve omega² = g k tanh(k d) for k (Newton, a few iterations).
#[must_use]
pub fn wavenumber(omega: f32, depth: f32) -> f32 {
    if !omega.is_finite() || !depth.is_finite() || omega <= 0.0 {
        return 1e-4;
    }
    let d = depth.max(0.05);
    let mut k = (omega * omega / G).max(omega / (G * d).sqrt());
    for _ in 0..8 {
        let th = (k * d).tanh();
        let f = G * k * th - omega * omega;
        let df = G * th + G * k * d * (1.0 - th * th);
        if !df.is_finite() || df.abs() < 1e-6 {
            break;
        }
        k = (k - f / df).max(1e-4);
    }
    if k.is_finite() { k } else { 1e-4 }
}

/// Tunables of the breaking surf set (exposed for the renderer).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfWaveParams {
    /// Waterline point at the centre of the break (xz).
    pub beach: Vec2,
    /// Unit seaward direction; waves travel along `-dir`.
    pub dir: Vec2,
    /// Wave period (s).
    pub period: f32,
    /// Offshore (deep) wave height, trough to crest (m).
    pub h0: f32,
    /// Depth-limited breaking ratio H/d.
    pub gamma: f32,
    /// Peak of the break along the beach (m from `beach`, + = left of seaward).
    pub peak: f32,
    /// Distance offshore (m) of the break line at the peak.
    pub break_s: f32,
    /// Angle between break line and crests (rad); peel speed ~ c / tan.
    pub peel_angle: f32,
    /// Half extent of the surf zone along the beach (m).
    pub half_extent: f32,
    /// Offshore distance at which the surf set fades in (m).
    pub fade_s: f32,
}

impl Default for SurfWaveParams {
    fn default() -> Self {
        Self {
            beach: Vec2::ZERO,
            dir: Vec2::new(0.0, -1.0),
            period: 10.0,
            h0: 1.35,
            gamma: 0.78,
            peak: -40.0,
            break_s: 70.0,
            peel_angle: 0.8,
            half_extent: 170.0,
            fade_s: 420.0,
        }
    }
}

/// Shoaling, peeling breaker set on one beach.
#[derive(Clone, Debug, PartialEq)]
pub struct SurfSet {
    pub params: SurfWaveParams,
    omega: f32,
    /// Cumulative phase table: phase[i] = integral of k ds from 0 to i*ds.
    ds: f32,
    phase: Vec<f32>,
    depth_tab: Vec<f32>,
    /// Green's-law shoaling height (before breaking) per table cell.
    hshoal: Vec<f32>,
}

impl SurfSet {
    /// `depth_profile(s)` = still water depth at distance `s` (m) offshore
    /// along the beach centre line (<= 0 on land).
    #[must_use]
    pub fn new(mut params: SurfWaveParams, depth_profile: impl Fn(f32) -> f32) -> Self {
        let def = SurfWaveParams::default();
        if !params.beach.is_finite() {
            params.beach = def.beach;
        }
        if !params.dir.is_finite() || params.dir.length_squared() < 1e-8 {
            params.dir = def.dir;
        }
        params.period = if params.period.is_finite() {
            params.period.max(0.05)
        } else {
            def.period
        };
        params.h0 = if params.h0.is_finite() { params.h0.max(0.0) } else { def.h0 };
        params.gamma = if params.gamma.is_finite() { params.gamma.max(0.0) } else { def.gamma };
        params.peak = if params.peak.is_finite() { params.peak } else { def.peak };
        params.break_s = if params.break_s.is_finite() { params.break_s } else { def.break_s };
        params.peel_angle = if params.peel_angle.is_finite() { params.peel_angle } else { def.peel_angle };
        params.half_extent = if params.half_extent.is_finite() {
            params.half_extent.max(0.0)
        } else {
            def.half_extent
        };
        params.fade_s = if params.fade_s.is_finite() {
            params.fade_s.clamp(0.0, 4096.0)
        } else {
            def.fade_s
        };

        let omega = TAU / params.period;
        let ds = 1.0;
        let n = (params.fade_s / ds) as usize + 2;
        let mut phase = Vec::with_capacity(n);
        let mut depth_tab = Vec::with_capacity(n);
        let mut hshoal = Vec::with_capacity(n);
        let d_ref_raw = depth_profile(params.fade_s);
        let d_ref = if d_ref_raw.is_finite() { d_ref_raw.max(4.0) } else { 4.0 };
        // shoaling coefficient (group-velocity flux conservation, Green's law limit)
        let cg = |d: f32| {
            let k = wavenumber(omega, d);
            let kd = k * d;
            let nn = 0.5 * (1.0 + 2.0 * kd / (2.0 * kd).sinh().max(1e-4));
            nn * omega / k
        };
        let cg_ref = cg(d_ref);
        let mut acc = 0.0;
        for i in 0..n {
            let s = i as f32 * ds;
            let d_raw = depth_profile(s);
            let d = if d_raw.is_finite() { d_raw.max(0.05) } else { 0.05 };
            if i > 0 {
                acc += wavenumber(omega, d) * ds;
            }
            phase.push(acc);
            depth_tab.push(d);
            let ks_raw = (cg_ref / cg(d.max(0.3))).sqrt();
            let ks = if ks_raw.is_finite() { ks_raw.min(2.2) } else { 1.0 };
            hshoal.push(params.h0 * ks);
        }
        Self {
            params,
            omega,
            ds,
            phase,
            depth_tab,
            hshoal,
        }
    }

    fn table(&self, tab: &[f32], s: f32) -> f32 {
        if !s.is_finite() {
            return tab[0];
        }
        let f = (s / self.ds).clamp(0.0, (tab.len() - 1) as f32);
        let i = (f.floor() as usize).min(tab.len() - 2);
        lerp(tab[i], tab[i + 1], f - i as f32)
    }

    /// The set's lookup tables, for renderers that draw the same waves (the
    /// island's sea shader evaluates [`Self::sample`] on the GPU from these):
    /// (table step `ds` in m, angular frequency, cumulative phase per cell,
    /// Green's-law shoaling height per cell).
    #[must_use]
    pub fn tables(&self) -> (f32, f32, &[f32], &[f32]) {
        (self.ds, self.omega, &self.phase, &self.hshoal)
    }

    /// Phase speed (m/s) at offshore distance `s`.
    #[must_use]
    pub fn phase_speed(&self, s: f32) -> f32 {
        let d = self.table(&self.depth_tab, s);
        self.omega / wavenumber(self.omega, d)
    }

    /// Beach coordinates of a world point: (s offshore, l along the beach).
    #[must_use]
    pub fn local(&self, x: f32, z: f32) -> (f32, f32) {
        let p = Vec2::new(x, z) - self.params.beach;
        let d = self.params.dir;
        (p.dot(d), p.dot(Vec2::new(-d.y, d.x)))
    }

    /// Distance offshore of the break line at beach coordinate `l`.
    #[must_use]
    pub fn break_line(&self, l: f32) -> f32 {
        let p = &self.params;
        (p.break_s - (l - p.peak).abs() * p.peel_angle.tan()).max(8.0)
    }

    /// Sample the set at a world point. `depth` = local still-water depth.
    #[must_use]
    pub fn sample(&self, x: f32, z: f32, t: f32, depth: f32) -> WaveSample {
        if !x.is_finite() || !z.is_finite() || !t.is_finite() || !depth.is_finite() {
            return WaveSample::default();
        }
        let p = &self.params;
        if p.fade_s <= 0.0 || p.half_extent <= 0.0 {
            return WaveSample::default();
        }
        let (s, l) = self.local(x, z);
        if !s.is_finite() || !l.is_finite() || depth <= 0.02 || s < -5.0 || s > p.fade_s || l.abs() > p.half_extent {
            return WaveSample::default();
        }
        let lat = 1.0 - smoothstep(p.half_extent * 0.6, p.half_extent, l.abs());
        let fade = (1.0 - smoothstep(p.fade_s * 0.7, p.fade_s, s)) * lat;
        let d = depth.max(0.05);
        let sc = s.max(0.0);
        let k = wavenumber(self.omega, d);
        let t_phase = t.rem_euclid(p.period);
        let theta = self.table(&self.phase, sc) + self.omega * t_phase;
        if !theta.is_finite() {
            return WaveSample::default();
        }
        // phi in (-pi, pi]: 0 = crest, negative = front (shoreward) face
        let phi = (theta + PI).rem_euclid(TAU) - PI;
        let h_shoal = self.table(&self.hshoal, sc);
        let bl = self.break_line(l);
        let inside = smoothstep(bl + 6.0, bl - 6.0, s); // 0 outside break line, 1 inside (broken)
        // unbroken height is depth-limited; after the break the bore decays
        let h_lim = p.gamma * d;
        let h_unbroken = h_shoal.min(h_lim * 1.05);
        let h_bore = (0.55 * d).min(h_shoal);
        let h = lerp(h_unbroken, h_bore, inside) * fade;
        // steepness grows towards the break: forward skew + peaked crest
        let ratio = (h_shoal / d).min(1.2);
        let st = (smoothstep(0.25, 0.75, ratio) * 0.7
            + (1.0 - smoothstep(0.0, 25.0, (s - bl).abs())) * 0.3)
            .clamp(0.0, 1.0);
        let skew = 0.62 * st;
        let pk = 1.0 + 1.2 * st;
        let (wf, wb) = (PI * (1.0 - skew), PI * (1.0 + skew));
        let (u, du_dphi) = if phi < 0.0 {
            (-phi / wf, -1.0 / wf)
        } else {
            (phi / wb, 1.0 / wb)
        };
        let u = u.min(1.0);
        let base = 0.5 * (1.0 + (PI * u).cos());
        let dbase = -0.5 * PI * (PI * u).sin() * du_dphi;
        let f = base.powf(pk);
        let df = pk * base.max(1e-5).powf(pk - 1.0) * dbase;
        let mean = lerp(0.5, 0.33, (pk - 1.0) / 1.2);
        let height = h * (f - mean);
        // d(theta)/ds = k  => d(phi)/d(world) = k * dir
        let grad = p.dir * (h * df * k);
        // shallow-water mass flux: u = c * eta / d (shoreward = -dir)
        let c = self.omega / k;
        let flow = -p.dir * (c * height / d.max(0.4)).clamp(-3.0, 6.0);
        // breaking: crest + front face once the wave is at/inside the break line
        let near_break = smoothstep(bl + 10.0, bl - 2.0, s);
        let crest = (-(phi + 0.35).powi(2) / 0.5).exp();
        let breaking =
            (near_break * crest * smoothstep(0.4, 0.9, ratio.max(inside))).clamp(0.0, 1.0) * fade;
        if !height.is_finite() || !grad.is_finite() || !flow.is_finite() || !breaking.is_finite() {
            return WaveSample::default();
        }
        WaveSample {
            height,
            grad,
            flow,
            breaking,
        }
    }

    /// Offshore distance of the nearest crest shoreward-moving towards `s` at time `t`
    /// (helper for AI / tests): returns the s of the crest just offshore of `s`.
    #[must_use]
    pub fn next_crest_s(&self, s: f32, t: f32) -> f32 {
        if !s.is_finite() || !t.is_finite() {
            return self.params.fade_s;
        }
        let omega_t = self.omega * t.rem_euclid(self.params.period);
        let theta0 = self.table(&self.phase, s.max(0.0)) + omega_t;
        if !theta0.is_finite() {
            return self.params.fade_s;
        }
        // crest where theta = 2 pi n; find next n above theta0
        let target = (theta0 / TAU).ceil() * TAU;
        let mut ss = s.max(0.0);
        while ss < self.params.fade_s {
            if self.table(&self.phase, ss) + omega_t >= target {
                return ss;
            }
            ss += 0.5;
        }
        self.params.fade_s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispersion_limits() {
        let w = TAU / 10.0;
        let deep = wavenumber(w, 500.0);
        assert!((deep - w * w / G).abs() / deep < 1e-3);
        let shallow = wavenumber(w, 0.5);
        assert!((w / shallow - (G * 0.5).sqrt()).abs() < 0.1);
    }

    #[test]
    fn sea_state_height_matches_wind() {
        let s = SeaState::new(8.5, 2.35, 1.0);
        let hs = s.significant_height();
        assert!((hs - 0.21 * 8.5 * 8.5 / G).abs() < 0.05, "hs {hs}");
    }

    #[test]
    fn surf_set_shoals_and_breaks_in_faces_of_1_5_to_2_5_m() {
        let set = SurfSet::new(SurfWaveParams::default(), |s| (s * 0.035).max(0.0));
        // max face height near the break line at the peak
        let p = set.params;
        let mut hi = f32::MIN;
        let mut lo = f32::MAX;
        let mut brk: f32 = 0.0;
        for i in 0..200 {
            let t = i as f32 * 0.05;
            let s = p.break_s + 4.0;
            let w = p.beach + p.dir * s + Vec2::new(-p.dir.y, p.dir.x) * p.peak;
            let smp = set.sample(w.x, w.y, t, s * 0.035);
            hi = hi.max(smp.height);
            lo = lo.min(smp.height);
            brk = brk.max(smp.breaking);
        }
        let face = hi - lo;
        assert!((1.5..=2.6).contains(&face), "face {face}");
        assert!(brk > 0.3, "breaking {brk}");
    }

    #[test]
    fn surf_set_guards_nan_zero_period_and_huge_fade_s() {
        let huge = SurfSet::new(
            SurfWaveParams {
                period: 0.0,
                fade_s: 1e12,
                ..SurfWaveParams::default()
            },
            |s| (s * 0.035).max(0.0),
        );
        assert!(huge.params.period >= 0.05);
        assert!(huge.params.fade_s <= 4096.0);
        assert!(huge.phase.len() <= 4098);
        assert!(huge.phase.iter().all(|v| v.is_finite()));

        let nan_set = SurfSet::new(
            SurfWaveParams {
                period: f32::NAN,
                fade_s: f32::INFINITY,
                h0: f32::NAN,
                ..SurfWaveParams::default()
            },
            |_| f32::NAN,
        );
        assert!(nan_set.params.period >= 0.05 && nan_set.params.fade_s <= 4096.0);
        let smp = nan_set.sample(f32::NAN, 0.0, f32::INFINITY, 2.0);
        assert_eq!(smp, WaveSample::default());
        assert!(nan_set.next_crest_s(f32::NAN, 0.0).is_finite());
        assert!(nan_set.next_crest_s(10.0, f32::INFINITY).is_finite());
    }

    #[test]
    fn surf_set_zero_extents_and_large_time_remain_finite() {
        let zero_fade = SurfSet::new(
            SurfWaveParams { fade_s: 0.0, ..SurfWaveParams::default() },
            |s| (s * 0.035).max(0.0),
        );
        let s0 = zero_fade.sample(0.0, 0.0, 1.0, 2.0);
        assert!(s0.height.is_finite() && s0.grad.is_finite() && s0.flow.is_finite() && s0.breaking.is_finite());

        let zero_half = SurfSet::new(
            SurfWaveParams { half_extent: 0.0, ..SurfWaveParams::default() },
            |s| (s * 0.035).max(0.0),
        );
        let s1 = zero_half.sample(0.0, -20.0, 1.0, 2.0);
        assert!(s1.height.is_finite() && s1.grad.is_finite() && s1.flow.is_finite() && s1.breaking.is_finite());

        // Short period + huge time would overflow omega * t -> Inf -> rem_euclid = NaN without period reduction.
        let fast = SurfSet::new(
            SurfWaveParams { period: 0.05, ..SurfWaveParams::default() },
            |s| (s * 0.035).max(0.0),
        );
        let p = fast.params;
        let w = p.beach + p.dir * p.break_s + Vec2::new(-p.dir.y, p.dir.x) * p.peak;
        let s2 = fast.sample(w.x, w.y, 1e38, p.break_s * 0.035);
        assert!(s2.height.is_finite() && s2.grad.is_finite() && s2.flow.is_finite() && s2.breaking.is_finite());
        assert!(fast.next_crest_s(20.0, 1e38).is_finite());
    }
}

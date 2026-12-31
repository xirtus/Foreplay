// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The solved wave peeling along a coast, in metres and seconds.
//!
//! `x` runs along the crest the way the curl peels, `y` is up from still water
//! and `z` runs to the beach. The world walks with the crest line, so the wave
//! stays at `z = 0` while the curl runs along `x` at [`Wave::peel`]. What the
//! boards ride and what the shader draws (`look/wave.wgsl`) is the same sum.

use crate::sheet::{RUNGS, Sheet};
use bevy_math::Vec3;

const GRAVITY: f32 = 9.81;

#[derive(Clone, Debug)]
pub struct Wave {
    pub sheet: Sheet,
    /// Depth of the water before the reef (m); the whole wave grows with it.
    pub depth: f32,
    /// How much taller and narrower than the tank's wave it stands. A long
    /// straight crest in a tank breaks lower than one that bends round a reef.
    pub tall: f32,
    pub narrow: f32,
    /// Speed of the curl along the crest (m/s).
    pub peel: f32,
    /// How uneven it is, 0 a machine-made wave, 1 the sea.
    pub wild: f32,
}

/// A spot on the water.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Spot {
    pub at: Vec3,
    /// Out of the water.
    pub normal: Vec3,
    /// Up the sheet: from the beach over the face, the roof and the lip to the back.
    pub up: Vec3,
    /// Speed of the water in this world, which walks along with the crest line.
    pub flow: Vec3,
    pub white: f32,
    pub age: f32,
}

impl Default for Wave {
    fn default() -> Self {
        Self { sheet: Sheet::hollow(), depth: 5.0, tall: 1.42, narrow: 0.90, peel: 9.5, wild: 1.0 }
    }
}

/// 0 up to `a`, 1 from `b`, smooth between.
#[must_use]
pub fn ease(a: f32, b: f32, x: f32) -> f32 {
    let d = b - a;
    if !d.is_finite() || d == 0.0 || !x.is_finite() {
        return if x.is_finite() && x >= b { 1.0 } else { 0.0 };
    }
    let t = ((x - a) / d).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Wave {
    /// Seconds in one unit of the sheet's time.
    #[must_use]
    pub fn beat(&self) -> f32 {
        let d = if self.depth.is_finite() { self.depth.max(1e-6) } else { 5.0 };
        (d / GRAVITY).sqrt()
    }

    /// How fast the crest line runs at the beach (m/s).
    #[must_use]
    pub fn pace(&self) -> f32 {
        self.sheet.pace * self.depth / self.beat() * self.narrow
    }

    /// Age of the section at `x`: 0 where the face stands upright, more behind the curl.
    #[must_use]
    pub fn age(&self, x: f32, t: f32) -> f32 {
        if !x.is_finite() || !t.is_finite() {
            return 0.0;
        }
        let s = x - self.peel * t;
        let lumps = 0.26 * (x * 0.31 + 1.3 - t * 0.4).sin() + 0.17 * (x * 0.73 + 0.7 * t).sin() + 0.10 * (x * 1.63 + 2.1 - 0.9 * t).sin();
        let denom = self.peel * self.beat();
        let base = if denom.is_finite() && denom.abs() > 1e-6 { -s / denom } else { 0.0 };
        base + lumps * self.wild
    }

    /// How tall the wave stands at `x`, against the tank's.
    #[must_use]
    pub fn swell(&self, x: f32, t: f32) -> f32 {
        if !x.is_finite() || !t.is_finite() {
            return 1.0;
        }
        let s = x - self.peel * t;
        let lumps = 0.05 * (x * 0.19 + 0.5).sin() + 0.035 * (x * 0.47 + 2.0 + 0.3 * t).sin();
        (1.0 - 0.45 * ease(15.0, 160.0, s) - 0.55 * ease(25.0, 140.0, -s)) * (1.0 + lumps * self.wild)
    }

    /// The crest line bends out to sea away from the curl.
    #[must_use]
    pub fn bend(&self, x: f32, t: f32) -> f32 {
        if !x.is_finite() || !t.is_finite() {
            return 0.0;
        }
        let s = x - self.peel * t;
        -0.0022 * s * s / (1.0 + s.abs() / 60.0)
    }

    /// Where the water at `rung` lay when the sea was calm, in metres across
    /// the crest. The water keeps this number wherever the wave carries it, so
    /// foam and anything else that floats is held by it.
    #[must_use]
    pub fn calm(&self, x: f32, rung: f32, t: f32) -> f32 {
        self.sheet.at(self.age(x, t), rung).label * self.depth * self.narrow + self.bend(x, t)
    }

    #[inline]
    fn section(&self, x: f32, t: f32) -> (f32, f32, f32, f32) {
        (self.age(x, t), self.depth * self.tall * self.swell(x, t), self.depth * self.narrow, self.bend(x, t))
    }

    /// Pre-resolves the age rows and section scales once for repeated rung queries at fixed `(x, t)`.
    #[inline]
    pub(crate) fn section_rows(&self, x: f32, t: f32) -> (&[crate::sheet::Rung], &[crate::sheet::Rung], f32, f32, f32, f32) {
        let (age, sy, sz, bz) = self.section(x, t);
        let (row0, row1, fa) = self.sheet.age_rows(age);
        (row0, row1, fa, sy, sz, bz)
    }

    pub(crate) fn point(&self, x: f32, rung: f32, t: f32) -> Vec3 {
        let x = if x.is_finite() { x } else { 0.0 };
        let (age, sy, sz, bz) = self.section(x, t);
        let (row0, row1, fa) = self.sheet.age_rows(age);
        let (rx, ry) = Sheet::xy_at_rows(row0, row1, fa, rung);
        Vec3::new(x, ry * sy, rx * sz + bz)
    }

    /// The water at `x` along the crest and `rung` across it.
    #[must_use]
    pub fn spot(&self, x: f32, rung: f32, t: f32) -> Spot {
        let x = if x.is_finite() { x } else { 0.0 };
        let (age, sy, sz, bz) = self.section(x, t);
        let (row0, row1, fa) = self.sheet.age_rows(age);
        let r = Sheet::at_rows(row0, row1, fa, rung);
        let at = Vec3::new(x, r.y * sy, r.x * sz + bz);
        let along = self.point(x + 0.2, rung, t) - self.point(x - 0.2, rung, t);
        let rung_clamped = if rung.is_finite() { rung } else { 0.0 };
        let (rx0, ry0) = Sheet::xy_at_rows(row0, row1, fa, (rung_clamped - 0.6).max(0.0));
        let (rx1, ry1) = Sheet::xy_at_rows(row0, row1, fa, (rung_clamped + 0.6).min(RUNGS as f32 - 1.0));
        let up = Vec3::new(0.0, (ry0 - ry1) * sy, (rx0 - rx1) * sz).normalize_or(Vec3::NEG_Z);
        let speed = self.depth / self.beat();
        Spot {
            at,
            normal: along.cross(up).normalize_or(Vec3::Y),
            up,
            flow: Vec3::new(0.0, r.v * speed * self.tall, (r.u - self.sheet.pace) * speed * self.narrow),
            white: r.white,
            age,
        }
    }

    /// How high the water is over a place, the top of it where the lip hangs over,
    /// with the small mixed sea that `look/water.wgsl` lays over it.
    #[must_use]
    pub fn height(&self, x: f32, z: f32, t: f32) -> f32 {
        if !x.is_finite() || !z.is_finite() || !t.is_finite() {
            return 0.0;
        }
        let (age, sy, sz, bz) = self.section(x, t);
        let (row0, row1, fa) = self.sheet.age_rows(age);
        let f0 = 1.0 - fa;
        let sz0 = f0 * sz;
        let sz1 = fa * sz;
        let z_rel = z - bz;
        let y_raw = |i: usize| row0[i].y * f0 + row1[i].y * fa;
        let dz_of = |i: usize| row0[i].x * sz0 + row1[i].x * sz1 - z_rel;
        let mut ay = y_raw(0);
        let mut adz = dz_of(0);
        let mut top = f32::MIN;
        let (mut near, mut off) = (ay, adz.abs());
        let mut r = 3usize;
        loop {
            let bdz = dz_of(r);
            let mut by_opt = None;
            if adz * bdz <= 0.0 && (bdz - adz).abs() > 1e-5 {
                let by = y_raw(r);
                by_opt = Some(by);
                top = top.max(ay + (by - ay) * (-adz) / (bdz - adz));
            }
            let b_abs = bdz.abs();
            if b_abs < off {
                let by = by_opt.unwrap_or_else(|| y_raw(r));
                by_opt = Some(by);
                (near, off) = (by, b_abs);
            }
            if r == RUNGS - 1 {
                break;
            }
            ay = by_opt.unwrap_or_else(|| y_raw(r));
            adz = bdz;
            r = (r + 3).min(RUNGS - 1);
        }
        // past the ends of the sheet the sea is as high as there
        let past = if top > f32::MIN { 0.0 } else { off };
        let base_y = (if past > 0.0 { near } else { top }) * sy;
        let deep_sw = ease(-30.0, -75.0, z);
        let swell_band = if deep_sw > 0.0 {
            let line = ((z + 0.0011 * x * x / (1.0 + x.abs() / 300.0)) * 0.0720 + 0.6 * (x * 0.006 + 1.0).sin()).sin();
            deep_sw * (1.5 * (0.5 + 0.5 * line).powf(2.6) - 0.35)
        } else {
            0.0
        };
        let small = swell_band
            + 0.10 * (x * 0.33 + z * 0.21 - t * 1.9).sin()
            + 0.07 * (x * -0.27 + z * 0.52 + t * 2.3).sin()
            + 0.045 * (x * 0.9 + z * 0.6 - t * 3.1).sin();
        let open = (past / 12.0).min(1.0).max(ease(60.0, 200.0, (x - self.peel * t).abs()));
        base_y + small * (0.25 + 0.75 * open)
    }

    /// The rung whose water is nearest to `p`, looked for near `guess` first.
    #[must_use]
    pub fn nearest(&self, p: Vec3, t: f32, guess: Option<f32>) -> f32 {
        if !p.is_finite() || !t.is_finite() {
            return 0.0;
        }
        let (age, sy, sz, bz) = self.section(p.x, t);
        let (row0, row1, fa) = self.sheet.age_rows(age);
        let f0 = 1.0 - fa;
        let (sy0, sy1) = (f0 * sy, fa * sy);
        let (sz0, sz1) = (f0 * sz, fa * sz);
        let pz = p.z - bz;
        let far = |r: f32| {
            let (rx, ry) = Sheet::xy_at_rows(row0, row1, fa, r);
            let dy = ry * sy - p.y;
            let dz = rx * sz - pz;
            dy * dy + dz * dz
        };
        let (from, to) = guess.filter(|g| g.is_finite()).map_or((0.0, RUNGS as f32 - 1.0), |g| ((g - 14.0).max(0.0), (g + 14.0).min(RUNGS as f32 - 1.0)));
        let mut best = (far(from), from);
        if from.fract() == 0.0 {
            let mut ri = from as usize;
            let end = to as usize;
            while ri <= end {
                let dy = row0[ri].y * sy0 + row1[ri].y * sy1 - p.y;
                let dz = row0[ri].x * sz0 + row1[ri].x * sz1 - pz;
                let d = dy * dy + dz * dz;
                if d < best.0 {
                    best = (d, ri as f32);
                }
                ri += 1;
            }
        } else {
            let mut r = from;
            while r <= to {
                let d = far(r);
                if d < best.0 {
                    best = (d, r);
                }
                r += 1.0;
            }
        }
        let mut step = 0.5;
        while step > 0.01 {
            for r in [best.1 - step, best.1 + step] {
                let r = r.clamp(0.0, RUNGS as f32 - 1.0);
                let d = far(r);
                if d < best.0 {
                    best = (d, r);
                }
            }
            step *= 0.6;
        }
        best.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_keeps_its_place_on_the_calm_sea() {
        // carry a bit of water up the face with the flow: its number must not move
        let w = Wave { wild: 0.0, ..Wave::default() };
        let (x, dt) = (100.0, 1.0 / 240.0);
        for start in [200.0f32, 190.0, 175.0] {
            let mut t = x / w.peel - 3.0;
            let mut r = start;
            let mut p = w.spot(x, r, t).at;
            let from = w.calm(x, r, t);
            for _ in 0..360 {
                p += w.spot(x, r, t).flow * dt;
                t += dt;
                r = w.nearest(p, t, Some(r));
            }
            let moved = w.calm(x, r, t) - from;
            assert!(moved.abs() < 1.0, "water from rung {start} slid {moved} m along the skin");
        }
    }

    #[test]
    fn wave_and_tank_parity_and_perf() {
        let w = Wave::default();
        let n_h = 20_000usize;
        let n_n = 10_000usize;

        // Warmup + best/median over 5 runs to avoid cold E-core placement noise.
        let mut h_times = Vec::with_capacity(5);
        let mut n_times = Vec::with_capacity(5);
        let mut t_times = Vec::with_capacity(5);
        let (mut sum_h, mut sum_r) = (0.0f64, 0.0f64);
        let mut final_books = (0usize, 0.0f64, 0.0f64, 0.0f64);
        for run in 0..6 {
            let t0 = std::time::Instant::now();
            sum_h = 0.0;
            for i in 0..n_h {
                let x = (i as f32 * 0.37) % 120.0 - 60.0;
                let z = (i as f32 * 0.53) % 80.0 - 40.0;
                let t = (i as f32 * 0.011) % 8.0;
                sum_h += f64::from(w.height(x, z, t));
            }
            let h_ms = t0.elapsed().as_secs_f64() * 1e3;

            let t1 = std::time::Instant::now();
            sum_r = 0.0;
            for i in 0..n_n {
                let p = Vec3::new((i as f32 * 0.41) % 120.0 - 60.0, ((i as f32 * 0.29) % 12.0) - 2.0, (i as f32 * 0.31) % 40.0 - 20.0);
                let t = (i as f32 * 0.013) % 8.0;
                sum_r += f64::from(w.nearest(p, t, None));
            }
            let n_ms = t1.elapsed().as_secs_f64() * 1e3;

            let mut tank = crate::tank::Tank::new(crate::tank::Reef::HOLLOW, 0.04);
            let t2 = std::time::Instant::now();
            for _ in 0..6 {
                tank.step();
            }
            let tank_ms = t2.elapsed().as_secs_f64() * 1e3;
            let (vol, eng) = tank.books();
            final_books = (tank.skin.len(), tank.time, vol, eng);
            if run > 0 {
                h_times.push(h_ms);
                n_times.push(n_ms);
                t_times.push(tank_ms);
            }
        }
        h_times.sort_by(f64::total_cmp);
        n_times.sort_by(f64::total_cmp);
        t_times.sort_by(f64::total_cmp);
        eprintln!(
            "BENCH height={:.3}ms(min={:.3}) sum={sum_h:.6} | nearest={:.3}ms(min={:.3}) sum={sum_r:.6} | tank_6steps={:.3}ms(min={:.3}) n={} t={:.6} vol={:.9} eng={:.9}",
            h_times[2], h_times[0], n_times[2], n_times[0], t_times[2], t_times[0],
            final_books.0, final_books.1, final_books.2, final_books.3
        );

        // Parity checks against original unmodified baseline outputs:
        assert!((sum_h - 2191.275271).abs() < 1e-2, "height sum drifted: {sum_h}");
        assert!((sum_r - 1087161.778474).abs() < 2.0, "nearest sum drifted: {sum_r}");
        for i in 0..n_n {
            let p = Vec3::new((i as f32 * 0.41) % 120.0 - 60.0, ((i as f32 * 0.29) % 12.0) - 2.0, (i as f32 * 0.31) % 40.0 - 20.0);
            let t = (i as f32 * 0.013) % 8.0;
            let got = w.nearest(p, t, None);
            let d_got = w.point(p.x, got, t).distance_squared(p);
            let mut d_min = f32::MAX;
            for ri in 0..RUNGS {
                d_min = d_min.min(w.point(p.x, ri as f32, t).distance_squared(p));
            }
            assert!(d_got <= d_min + 1e-3, "nearest({i}) got d2={d_got} > grid min d2={d_min}");
        }
        assert_eq!(final_books.0, 158);
        assert!((final_books.1 - 0.300000).abs() < 1e-9);
        assert!((final_books.2 - 0.597479653).abs() < 1e-8);
        assert!((final_books.3 - 0.300318625).abs() < 1e-8);
    }

    #[test]
    fn wave_and_sheet_degenerate_inputs_stay_finite() {
        assert_eq!(ease(1.0, 1.0, 1.0), 1.0);
        assert_eq!(ease(1.0, 1.0, 0.0), 0.0);
        assert_eq!(ease(0.0, 1.0, f32::NAN), 0.0);
        let w = Wave { depth: 0.0, peel: 0.0, ..Wave::default() };
        assert!(w.beat().is_finite() && w.beat() > 0.0);
        assert!(w.age(f32::NAN, 1.0).is_finite());
        assert!(w.height(f32::NAN, 0.0, 0.0).is_finite());
        assert!(w.nearest(Vec3::NAN, 0.0, Some(f32::NAN)).is_finite());
        let s = w.spot(f32::NAN, f32::NAN, f32::NAN);
        assert!(s.at.is_finite() && s.normal.is_finite() && s.flow.is_finite());
        // Sheet::from_bytes rejects trailing garbage bytes and degenerate from >= to.
        let mut raw = Sheet::hollow().to_bytes();
        raw.push(0);
        assert!(Sheet::from_bytes(&raw).is_none());
        let mut bad = Sheet::hollow();
        bad.to = bad.from;
        assert!(Sheet::from_bytes(&bad.to_bytes()).is_none());
        assert!(bad.at(f32::NAN, f32::NAN).x.is_finite());
    }
}

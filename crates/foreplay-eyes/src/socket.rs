// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A stand-in eye socket: lids as a radial height field around the globe
//! with an almond opening, rolled lid margins, the upper lid crease, brow and
//! cheek. It is both the lookdev scene for close-ups and the default
//! [`Surroundings`] for renderers that have no face geometry near the eye:
//! it supplies lid shadows, the occluded reflection (no open sky in the
//! pupil) and socket irradiance.
//!
//! Angular coordinates of a point: `ax = atan2(x, z)`, `ay = atan2(y, z)`
//! (eye-local, gaze +Z).

use bevy_math::Vec3;

use crate::noise::smoothstep;
use crate::optics::Surroundings;

/// Shape of the opening (radians in angular coordinates, mm for depths).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LidShape {
    /// Half width of the opening.
    pub half_width: f32,
    /// Upper lid height at its peak.
    pub upper: f32,
    /// Lower lid depth at its lowest (negative).
    pub lower: f32,
    /// Where the upper lid peaks (-1..1 across, + toward +X).
    pub upper_peak: f32,
    /// Where the lower lid is lowest.
    pub lower_peak: f32,
    /// Tilt of the canthal line (radians, + raises the +X corner).
    pub tilt: f32,
    /// Openness 0 (closed) .. 1 (normal) .. 1.3 (wide).
    pub open: f32,
}

impl Default for LidShape {
    fn default() -> Self {
        Self {
            half_width: 1.0,
            upper: 0.43,
            lower: -0.37,
            upper_peak: -0.12,
            lower_peak: 0.12,
            tilt: 0.05,
            open: 1.0,
        }
    }
}

impl LidShape {
    /// (lower, upper) lid edges at angular x.
    #[must_use]
    pub fn edges(&self, ax: f32) -> (f32, f32) {
        let u = (ax / self.half_width).clamp(-1.0, 1.0);
        let tilt = self.tilt * u;
        let bump = |peak: f32, pw: f32| {
            let s = if u < peak {
                (u + 1.0) / (peak + 1.0)
            } else {
                (1.0 - u) / (1.0 - peak)
            };
            (s.clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2)
                .sin()
                .powf(pw)
        };
        let mid = (self.upper + self.lower) * 0.5 * (1.0 - self.open.min(1.0)) * 0.6;
        let up = mid + (self.upper - mid) * self.open * bump(self.upper_peak, 0.7) + tilt;
        let lo = mid + (self.lower - mid) * self.open * bump(self.lower_peak, 0.9) + tilt;
        (lo, up.max(lo))
    }
}

/// The lookdev socket.
#[derive(Debug, Clone)]
pub struct Socket {
    /// Globe radius (mm).
    pub globe: f32,
    /// Lid opening.
    pub lids: LidShape,
    /// Studio sky: zenith, horizon, ground.
    pub sky_top: Vec3,
    /// Horizon colour.
    pub sky_horizon: Vec3,
    /// Ground colour.
    pub sky_ground: Vec3,
    /// Skin albedo (linear) for lighting the lids.
    pub skin: Vec3,
    irr: Vec<Vec3>,
}

const IRR_N: usize = 48;
const IRR_SPAN: f32 = 1.4;

impl Socket {
    /// New socket around a globe of `globe` mm.
    #[must_use]
    pub fn new(globe: f32, lids: LidShape) -> Self {
        let mut s = Self {
            globe,
            lids,
            sky_top: Vec3::new(0.95, 0.97, 1.0),
            sky_horizon: Vec3::new(0.62, 0.62, 0.62),
            sky_ground: Vec3::new(0.16, 0.13, 0.11),
            skin: Vec3::new(0.50, 0.34, 0.27),
            irr: Vec::new(),
        };
        s.bake_irradiance();
        s
    }

    /// Distance (radians) outside the opening; negative inside.
    #[must_use]
    pub fn outside(&self, ax: f32, ay: f32) -> f32 {
        let (lo, up) = self.lids.edges(ax);
        let dx = ax.abs() - self.lids.half_width;
        let dy = (ay - up).max(lo - ay);
        if dx > 0.0 { dx.max(dy) } else { dy }
    }

    /// Radius of the skin surface above angular point (ax, ay); 0 inside
    /// the opening (no skin there).
    #[must_use]
    pub fn skin_radius(&self, ax: f32, ay: f32) -> f32 {
        let d = self.outside(ax, ay);
        if d < 0.0 {
            // The caruncle and plica: a small fleshy mound in the inner corner.
            let u = ax / self.lids.half_width;
            if u < -0.8 {
                let k = smoothstep(-0.8, -0.97, u);
                return self.globe + 0.25 + 0.9 * k;
            }
            return 0.0;
        }
        let g = self.globe;
        let mm = d * g;
        // Lid margin: a ~2 mm thick lip that stands almost straight off the
        // globe (its flat edge faces the eye), then rounds over.
        let (_, up_edge) = self.lids.edges(ax);
        let thick = if ay > up_edge { 2.1 } else { 1.6 };
        let margin = thick * (1.0 - (-mm / 0.18).exp()).sqrt();
        let (_, up) = self.lids.edges(ax);
        let above = ay > up && ax.abs() < self.lids.half_width;
        // Upper lid crease ~6 mm above the margin, then the brow bulges forward.
        let crease = if above {
            -0.9 * (-((mm - 5.5) / 1.4).powi(2)).exp() + 3.2 * smoothstep(7.0, 16.0, mm)
        } else {
            0.8 * smoothstep(3.0, 12.0, mm)
        };
        // Corners tuck in (medial canthus deeper, lateral recedes).
        let corner = -1.0 * smoothstep(0.75, 1.15, ax.abs() / self.lids.half_width);
        g + margin + crease + corner
    }

    fn angular(p: Vec3) -> (f32, f32) {
        (p.x.atan2(p.z.max(1e-3)), p.y.atan2(p.z.max(1e-3)))
    }

    /// Is the point inside the skin?
    #[must_use]
    pub fn in_skin(&self, p: Vec3) -> bool {
        if p.z <= 0.5 {
            return false;
        }
        let (ax, ay) = Self::angular(p);
        if ax.abs() > 1.45 || ay.abs() > 1.35 {
            return false;
        }
        let sr = self.skin_radius(ax, ay);
        sr > 0.0 && p.length() < sr
    }

    /// March a ray through the skin field: first hit distance.
    #[must_use]
    pub fn hit_skin(&self, o: Vec3, d: Vec3, max_t: f32) -> Option<f32> {
        let mut t = 0.0;
        let step = 0.08 * self.globe / 12.0;
        if self.in_skin(o) {
            return Some(0.0);
        }
        let mut was = false;
        while t < max_t {
            t += step;
            let now = self.in_skin(o + d * t);
            if now && !was {
                // bisect
                let (mut a, mut b) = (t - step, t);
                for _ in 0..8 {
                    let m = 0.5 * (a + b);
                    if self.in_skin(o + d * m) {
                        b = m
                    } else {
                        a = m
                    }
                }
                return Some(b);
            }
            was = now;
        }
        None
    }

    /// Skin normal by central differences of the height field.
    #[must_use]
    pub fn skin_normal(&self, p: Vec3) -> Vec3 {
        let e = 0.08;
        let f = |q: Vec3| {
            let (ax, ay) = Self::angular(q);
            q.length() - self.skin_radius(ax, ay)
        };
        Vec3::new(
            f(p + Vec3::X * e) - f(p - Vec3::X * e),
            f(p + Vec3::Y * e) - f(p - Vec3::Y * e),
            f(p + Vec3::Z * e) - f(p - Vec3::Z * e),
        )
        .normalize_or(p.normalize())
    }

    fn vis_raw(&self, p: Vec3, dir: Vec3) -> f32 {
        // Upper lashes: a thin curtain in front of and above the upper lid.
        let mut lash = 1.0;
        for rr in [self.globe + 3.0, self.globe + 6.0] {
            if let Some(t) = crate::anatomy::EyeAnatomy::sphere_exit(p, dir, Vec3::ZERO, rr) {
                let q = p + dir * t;
                let (ax, ay) = Self::angular(q);
                let (_, up) = self.lids.edges(ax);
                if ax.abs() < self.lids.half_width * 0.95 && ay > up - 0.02 && ay < up + 0.35 {
                    lash *= 0.72;
                }
            }
        }
        // Beyond the socket: face blocks grazing directions, brow blocks high ones.
        let face = smoothstep(-0.25, 0.15, dir.z) * (1.0 - 0.35 * smoothstep(0.55, 0.95, dir.y));
        match self.hit_skin(p + dir * 0.05, dir, 18.0 * self.globe / 12.0) {
            Some(_) => 0.0,
            None => lash * face,
        }
    }

    fn bake_irradiance(&mut self) {
        let dirs = cosine_dirs(64);
        let mut irr = vec![Vec3::ZERO; IRR_N * IRR_N];
        for j in 0..IRR_N {
            for i in 0..IRR_N {
                let ax = (i as f32 / (IRR_N - 1) as f32 * 2.0 - 1.0) * IRR_SPAN;
                let ay = (j as f32 / (IRR_N - 1) as f32 * 2.0 - 1.0) * IRR_SPAN;
                let n = Vec3::new(ax.tan(), ay.tan(), 1.0).normalize();
                let p = n * (self.globe + 0.05);
                let (t, b) = basis(n);
                let mut sum = Vec3::ZERO;
                for d in &dirs {
                    let w = t * d.x + b * d.y + n * d.z;
                    sum += self.sky(w) * self.vis_raw(p, w);
                }
                irr[j * IRR_N + i] = sum / dirs.len() as f32;
            }
        }
        self.irr = irr;
    }
}

fn basis(n: Vec3) -> (Vec3, Vec3) {
    let t = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
    let t = (t - n * n.dot(t)).normalize();
    (t, n.cross(t))
}

fn cosine_dirs(n: usize) -> Vec<Vec3> {
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    (0..n)
        .map(|i| {
            let u = (i as f32 + 0.5) / n as f32;
            let r = u.sqrt();
            let a = i as f32 * golden;
            Vec3::new(r * a.cos(), r * a.sin(), (1.0 - u).sqrt())
        })
        .collect()
}

impl Surroundings for Socket {
    fn sky(&self, dir: Vec3) -> Vec3 {
        let y = dir.y;
        if y >= 0.0 {
            self.sky_horizon.lerp(self.sky_top, y.sqrt())
        } else {
            self.sky_horizon.lerp(self.sky_ground, (-y).sqrt())
        }
    }
    fn visibility(&self, p: Vec3, dir: Vec3) -> f32 {
        // Soft: the key is an area light ~0.1 rad across.
        let (t, b) = basis(dir);
        let k = 0.06;
        let taps = [Vec3::ZERO, t * k, -t * k, b * k, -b * k];
        taps.iter()
            .map(|o| self.vis_raw(p, (dir + *o).normalize()))
            .sum::<f32>()
            / 5.0
    }
    fn irradiance(&self, p: Vec3, n: Vec3) -> Vec3 {
        let (ax, ay) = Self::angular(p);
        let fx = ((ax / IRR_SPAN + 1.0) * 0.5 * (IRR_N - 1) as f32)
            .clamp(0.0, (IRR_N - 1) as f32 - 1e-3);
        let fy = ((ay / IRR_SPAN + 1.0) * 0.5 * (IRR_N - 1) as f32)
            .clamp(0.0, (IRR_N - 1) as f32 - 1e-3);
        let (i, j) = (fx as usize, fy as usize);
        let (u, v) = (fx - i as f32, fy - j as f32);
        let g = |i: usize, j: usize| self.irr[j * IRR_N + i];
        let base = (g(i, j) * (1.0 - u) + g(i + 1, j) * u) * (1.0 - v)
            + (g(i, j + 1) * (1.0 - u) + g(i + 1, j + 1) * u) * v;
        // Normals facing down/up a little brighter/darker than the radial bake.
        base * (1.0 + 0.25 * n.y.clamp(-1.0, 1.0) * 0.5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_opening_sees_sky_and_the_socket_hides_most_of_it() {
        let s = Socket::new(12.0, LidShape::default());
        let front = s.visibility(Vec3::new(0.0, 0.0, 13.1), Vec3::Z);
        assert!(front > 0.5, "{front}");
        // Under the upper lid looking up: blocked.
        let up = s.visibility(
            Vec3::new(0.0, 5.75, 10.55),
            Vec3::new(0.0, 0.8, 0.6).normalize(),
        );
        assert!(up < 0.01, "{up}");
        let e = s.irradiance(Vec3::new(0.0, 0.0, 13.1), Vec3::Z);
        let open = (s.sky_top + s.sky_horizon) * 0.5;
        assert!(e.length() < open.length() * 0.85, "{e}");
    }
}

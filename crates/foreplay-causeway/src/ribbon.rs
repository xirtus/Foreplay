// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A long road, asphalt or dirt, as a mesh that follows a line over the land, for live games.
//!
//! [`Ribbon`] says how wide the road is; [`Ribbon::rise`] is its surface against the design line:
//! crown, wheel ruts, settling, a drooping edge. The mesh and whatever rolls on it both ask it, so
//! wheels touch what is drawn. Everything finer (stones, cracks, repairs, paint) is
//! [`crate::ROAD_LIVE_WGSL`], from the metre chart in [`Point::chart`].
use foreplay_lattice::util::{fbm2, lerp, smooth};

/// A dirt road or trail: earth and gravel that lies on the land just as the land is.
///
/// Wheels have cut ruts and pushed the earth up between and beside them, so all of it stands a
/// little over the ground it is laid on, and runs out into it at both sides.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dirt {
    /// Half its width (m).
    pub half: f32,
    /// From its middle to each wheel rut (m); 0 is a trail with one worn line.
    pub track: f32,
    /// Moves its bends and holes, so that no two are alike.
    pub seed: u32,
}

/// A road's cross-section and age.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ribbon {
    /// Half the width of the asphalt (m).
    pub half: f32,
    /// Gravel beside it (m).
    pub shoulder: f32,
    /// 0 new .. 1 patched, cracked and rutted.
    pub tired: f32,
    /// Moves its settling, so that no two roads are alike.
    pub seed: u32,
}

/// What stands at a place and so changes the road there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Meets {
    /// Paint on the line down the middle, 0..1.
    pub middle: f32,
    /// Paint on the edge lines, 0..1.
    pub edges: f32,
    /// How much wider the road is (m), as where it opens into another.
    pub wider: f32,
    /// How much lower it lies (m), as where another road goes over its end.
    pub lower: f32,
    /// The height it is drawn to and how strongly, 0..1, as where it opens into a road on a slope.
    pub onto: [f32; 2],
}

impl Default for Meets {
    fn default() -> Self {
        Self { middle: 1.0, edges: 1.0, wider: 0.0, lower: 0.0, onto: [0.0; 2] }
    }
}

/// One corner of the mesh.
#[derive(Clone, Copy, Debug)]
pub struct Point {
    pub at: [f32; 3],
    pub normal: [f32; 3],
    /// Metres across (0 is the middle) and along.
    pub chart: [f32; 2],
    /// Half the asphalt's width here (m), paint on the middle, paint on the edges, tiredness.
    pub look: [f32; 4],
}

/// How far a wheel runs from the middle of its lane (m).
pub const TRACK: f32 = 0.78;

impl Ribbon {
    /// Height of the surface over the design line (m) at `lat` metres from the middle; `x`, `z` is
    /// the place on the land. Within about 6 cm either way.
    #[must_use]
    pub fn rise(&self, lat: f32, x: f32, z: f32) -> f32 {
        let a = lat.abs();
        let s = self.seed as f32 * 13.7;
        // water runs off to both sides; the middle is rounded by the roller
        let crown = 0.018 * (0.5 * self.half - (a * a + 0.16).sqrt());
        // wheels press two ruts into each lane, deeper where the ground is soft
        let soft = smooth(-0.35, 0.35, fbm2(x / 17.0 + s, z / 17.0 - s, 2));
        let off = ((a - 0.5 * self.half).abs() - TRACK.min(0.5 * self.half - 0.35)).abs();
        let rut = -(0.004 + 0.012 * self.tired * soft) * (-(off / 0.26).powi(2)).exp();
        // the bed has settled unevenly
        let settle = (0.010 + 0.016 * self.tired) * fbm2(x / 5.5 - s, z / 5.5 + s, 2) + 0.007 * self.tired * fbm2(x / 1.7, z / 1.7 + s, 2);
        // nothing holds the edge up
        let droop = -(0.010 + 0.018 * self.tired) * smooth(self.half - 0.7, self.half + 0.1, a);
        crown + rut + settle + droop
    }

    /// Height over the design line on the gravel beside the asphalt, down to `ground` (m, against
    /// the design line), and a little under it at the outer end.
    #[must_use]
    pub fn beside(&self, lat: f32, x: f32, z: f32, ground: f32) -> f32 {
        let edge = self.rise(lat.signum() * self.half, x, z) - 0.02;
        let t = ((lat.abs() - self.half) / self.shoulder).clamp(0.0, 1.0);
        let lump = 0.020 * fbm2(x / 0.7, z / 0.7, 2) * (1.0 - t);
        lerp(edge, ground.min(edge) - 0.05, 0.5 * t * (1.0 + t)) + lump
    }

    /// Where the mesh has corners, across (m).
    fn across(&self) -> Vec<f32> {
        let (h, lane) = (self.half, 0.5 * self.half);
        let track = TRACK.min(lane - 0.35);
        let mut o = vec![0.0, 0.45, lane - track - 0.3, lane - track, lane - track + 0.3, lane + track - 0.3, lane + track, lane + track + 0.3, h];
        o.push(h + 0.05);
        o.extend([0.35, 0.7, 1.0].map(|t| h + self.shoulder * t));
        o.sort_by(f32::total_cmp);
        o.dedup_by(|a, b| *a - *b < 0.12);
        let left: Vec<f32> = o.iter().skip(1).rev().map(|x| -x).collect();
        left.into_iter().chain(o).collect()
    }

    /// The mesh along `line`, whose points lie on the design line, a metre or less apart. `ground`
    /// is the land's height at x, z; `meets` says what is there, asked with the x, z of the line, the
    /// x, z of the corner and how far that is across. Returns its points and triangles.
    #[must_use]
    pub fn mesh(&self, line: &[[f32; 3]], closed: bool, ground: &dyn Fn(f32, f32) -> f32, meets: &dyn Fn([f32; 2], [f32; 2], f32) -> Meets) -> (Vec<Point>, Vec<u32>) {
        let n = line.len();
        let (mut points, mut tris) = (Vec::<Point>::new(), Vec::new());
        if n < 2 {
            return (points, tris);
        }
        let offs = self.across();
        let w = offs.len() as u32;
        let rows = if closed { n + 1 } else { n };
        let mut along = 0.0;
        for k in 0..rows {
            let c = line[k % n];
            let (p, q) = if closed { (line[(k + n - 1) % n], line[(k + 1) % n]) } else { (line[k.saturating_sub(1)], line[(k + 1).min(n - 1)]) };
            let d = [q[0] - p[0], q[2] - p[2]];
            let l = d[0].hypot(d[1]).max(1e-6);
            let side = [-d[1] / l, d[0] / l];
            if k > 0 {
                let b = line[k - 1];
                along += (c[0] - b[0]).hypot(c[2] - b[2]);
            }
            for &o in &offs {
                let m = meets([c[0], c[2]], [c[0] + side[0] * o, c[2] + side[1] * o], o);
                // a mouth opens the whole section
                let lat = o * (1.0 + m.wider / self.half);
                let (x, z) = (c[0] + side[0] * lat, c[2] + side[1] * lat);
                let onto = if m.wider > 0.0 { meets([c[0], c[2]], [x, z], o).onto } else { m.onto };
                let lean = onto[1] * (onto[0] - c[1]);
                let up = lean + if o.abs() <= self.half { self.rise(o, x, z) } else { self.beside(o, x, z, ground(x, z) - c[1] - lean) };
                points.push(Point { at: [x, c[1] + up - m.lower, z], normal: [0.0; 3], chart: [lat, along], look: [self.half + m.wider, m.middle, m.edges, self.tired] });
            }
        }
        sew(&mut points, &mut tris, w as usize, closed);
        (points, tris)
    }
}

impl Dirt {
    /// How far the wheels have wandered from the line at a place (m).
    #[must_use]
    pub fn sway(&self, x: f32, z: f32) -> f32 {
        let s = self.seed as f32 * 7.9;
        (0.42 * self.half).min(0.5) * fbm2(x / 7.5 + s, z / 7.5 - s, 2)
    }

    /// Height of the surface over the land (m), `lat` metres from the line, at the place `x`, `z`.
    /// Below zero the land shows.
    #[must_use]
    pub fn rise(&self, lat: f32, x: f32, z: f32) -> f32 {
        let s = self.seed as f32 * 11.3;
        let a = lat - self.sway(x, z);
        // how soft the ground was when it was driven on
        let soft = 0.55 + 0.45 * smooth(-0.35, 0.35, fbm2(x / 13.0 - s, z / 13.0 + s, 2));
        let wide = if self.track > 0.0 { 0.17 } else { 0.26 };
        let off = (a.abs() - self.track).abs();
        let rut = (-(off / wide).powi(2)).exp();
        // what came out of a rut lies beside it
        let bank = (-((off - 1.9 * wide) / (0.8 * wide)).powi(2)).exp();
        let lumps = fbm2(x / 1.3 + s, z / 1.3, 3) + 0.5 * fbm2(x / 0.37, z / 0.37 - s, 2);
        let deep = if self.track > 0.0 { 0.075 } else { 0.032 };
        // holes along the ruts, where water stood
        let hole = 0.05 * rut * smooth(0.12, 0.42, fbm2(x / 2.1 - s, z / 2.1 + 3.0, 2)) * f32::from(u8::from(self.track > 0.0));
        let top = 0.026 + deep + soft * (0.45 * deep * bank - deep * rut) - hole + 0.026 * lumps * (1.0 - 0.6 * rut);
        // it runs out raggedly
        let ragged = self.half * (1.0 + 0.16 * fbm2(x / 1.9, z / 1.9 + s, 2) + 0.10 * fbm2(x / 0.6 - s, z / 0.6, 2));
        lerp(-0.07, top.max(0.018), 1.0 - smooth(ragged - 0.9, ragged + 0.25, lat.abs()))
    }

    /// How far each side the mesh reaches (m).
    #[must_use]
    pub fn reach(&self) -> f32 {
        self.half * 1.12 + 0.3
    }

    /// The mesh along `line`, on the land whose height at x, z is `ground`. Corners fall together
    /// 0.25 m apart or closer, so ruts keep their shape. In [`Point::look`]: half the width, how far
    /// the wheels wandered, from the middle to a rut, 0.
    #[must_use]
    pub fn mesh(&self, line: &[[f32; 3]], closed: bool, ground: &dyn Fn(f32, f32) -> f32) -> (Vec<Point>, Vec<u32>) {
        let n = line.len();
        let (mut points, mut tris) = (Vec::<Point>::new(), Vec::new());
        if n < 2 {
            return (points, tris);
        }
        let k = (self.reach() / 0.22).ceil() as i32;
        let mut along = 0.0;
        for r in 0..if closed { n + 1 } else { n } {
            let c = line[r % n];
            let (p, q) = if closed { (line[(r + n - 1) % n], line[(r + 1) % n]) } else { (line[r.saturating_sub(1)], line[(r + 1).min(n - 1)]) };
            let d = [q[0] - p[0], q[2] - p[2]];
            let l = d[0].hypot(d[1]).max(1e-6);
            if r > 0 {
                let b = line[r - 1];
                along += (c[0] - b[0]).hypot(c[2] - b[2]);
            }
            for i in -k..=k {
                let lat = i as f32 / k as f32 * self.reach();
                let (x, z) = (c[0] - d[1] / l * lat, c[2] + d[0] / l * lat);
                points.push(Point { at: [x, ground(x, z) + self.rise(lat, x, z), z], normal: [0.0; 3], chart: [lat, along], look: [self.half, self.sway(x, z), self.track, 0.0] });
            }
        }
        sew(&mut points, &mut tris, 2 * k as usize + 1, closed);
        (points, tris)
    }
}

/// Triangles between rows of `w` points, and smooth normals. `closed`: the last row is the first.
fn sew(points: &mut [Point], tris: &mut Vec<u32>, w: usize, closed: bool) {
    for r in (0..points.len() - w).step_by(w) {
        for i in 0..w - 1 {
            let (a, b, w) = ((r + i) as u32, (r + i + 1) as u32, w as u32);
            tris.extend([a, b, a + w, b, b + w, a + w]);
        }
    }
    // smooth normals; upward whichever way the line runs
    for t in tris.chunks_exact(3) {
        let [a, b, c] = [0, 1, 2].map(|i| points[t[i] as usize].at);
        let (u, v) = ([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [c[0] - a[0], c[1] - a[1], c[2] - a[2]]);
        let f = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
        for i in t {
            let m = &mut points[*i as usize].normal;
            (0..3).for_each(|q| m[q] += f[q]);
        }
    }
    if closed {
        // the ring's first and last row are one place
        for i in 0..w {
            let j = points.len() - w + i;
            let (a, b) = (points[i].normal, points[j].normal);
            let s = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
            points[i].normal = s;
            points[j].normal = s;
        }
    }
    for p in points.iter_mut() {
        let m = p.normal;
        let l = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
        p.normal = if l > 1e-9 { [m[0] / l, m[1] / l, m[2] / l] } else { [0.0, 1.0, 0.0] };
    }
}

/// A line through all of `pts` with a point at most every `step` metres, without the corners of
/// the straight pieces between them.
#[must_use]
pub fn fine_line(pts: &[[f32; 3]], closed: bool, step: f32) -> Vec<[f32; 3]> {
    let n = pts.len();
    if n < 3 {
        return pts.to_vec();
    }
    let at = |i: isize| if closed { pts[i.rem_euclid(n as isize) as usize] } else { pts[i.clamp(0, n as isize - 1) as usize] };
    let mut out = Vec::new();
    for s in 0..if closed { n } else { n - 1 } as isize {
        let (a, b, c, d) = (at(s - 1), at(s), at(s + 1), at(s + 2));
        let k = ((c[0] - b[0]).hypot(c[2] - b[2]) / step).ceil().max(1.0) as usize;
        for t in 0..k {
            let t = t as f32 / k as f32;
            out.push([0, 1, 2].map(|q| {
                0.5 * (2.0 * b[q] + (c[q] - a[q]) * t + (2.0 * a[q] - 5.0 * b[q] + 4.0 * c[q] - d[q]) * t * t + (3.0 * b[q] - a[q] - 3.0 * c[q] + d[q]) * t * t * t)
            }));
        }
    }
    if !closed {
        out.push(pts[n - 1]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROAD: Ribbon = Ribbon { half: 4.25, shoulder: 0.8, tired: 0.8, seed: 3 };

    #[test]
    fn it_is_never_flat_and_never_steep() {
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for i in 0..400 {
            for k in -42..=42 {
                let (lat, z) = (k as f32 * 0.1, i as f32 * 0.25);
                let y = ROAD.rise(lat, lat, z);
                (lo, hi) = (lo.min(y), hi.max(y));
                assert!((ROAD.rise(lat + 0.05, lat + 0.05, z) - y).abs() < 0.008, "a step at {lat}, {z}");
            }
        }
        assert!(lo > -0.10 && hi < 0.08 && hi - lo > 0.06, "{lo} {hi}");
    }

    #[test]
    fn dirt_is_rutted_and_runs_out_into_the_land() {
        let road = Dirt { half: 1.7, track: 0.75, seed: 4 };
        let (mut rut, mut hump, mut n) = (0.0, 0.0, 0.0);
        for i in 0..600 {
            let z = i as f32 * 0.3;
            let at = |lat: f32| road.rise(lat, lat, z);
            let s = road.sway(0.75, z);
            rut += at(0.75 + s);
            hump += at(s);
            n += 1.0;
            assert!(at(road.reach()) < -0.03 && at(-road.reach()) < -0.03, "its rim is under the grass");
            assert!((0.0..0.25).contains(&at(0.0)));
        }
        assert!(hump / n > rut / n + 0.05, "ruts {} against {}", rut / n, hump / n);
    }

    #[test]
    fn the_mesh_faces_up_and_closes() {
        let ring: Vec<[f32; 3]> = (0..24).map(|i| { let a = i as f32 / 24.0 * std::f32::consts::TAU; [a.cos() * 40.0, a.sin(), a.sin() * 40.0] }).collect();
        for back in [false, true] {
            let mut ring = ring.clone();
            if back {
                ring.reverse();
            }
            let line = fine_line(&ring, true, 0.8);
            let (p, t) = ROAD.mesh(&line, true, &|_, z| z / 40.0 - 0.2, &|_, _, _| Meets::default());
            let low = p.iter().min_by(|a, b| a.normal[1].total_cmp(&b.normal[1])).unwrap();
            assert!(low.normal[1] > 0.5, "{low:?}");
            let w = p.len() / (line.len() + 1);
            for i in 0..w {
                let (a, b) = (p[i].at, p[p.len() - w + i].at);
                assert!((0..3).all(|q| (a[q] - b[q]).abs() < 1e-4));
            }
            assert_eq!(t.len(), line.len() * (w - 1) * 6);
        }
    }
}

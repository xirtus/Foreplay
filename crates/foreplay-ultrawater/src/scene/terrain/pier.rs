//! Port of `src/scene/pier.js`: the curved timber jetty in the cove (piles on
//! the `covePiles` contact footprints, joists, deck boards with fixings, knee
//! braces, hawser, rescue ring, swim ladder). `simplified` builds the
//! untextured mirror proxy.

use super::js::{self, Lcg};
use super::Mesh;

const DECK: f64 = 1.65;
const RUNG_SPACING: f64 = 0.32;
const EXTRA_RUNGS: usize = 4;
/// `PIER_LIFT`: four extra ladder intervals lift the seaward beams.
pub const PIER_LIFT: f64 = RUNG_SPACING * EXTRA_RUNGS as f64;
const TAU: f64 = 2.0 * std::f64::consts::PI;

type V3 = [f64; 3];
const OAK: V3 = [0.25, 0.163, 0.099];
const PINE: V3 = [0.44, 0.343, 0.246];
const TAR: V3 = [0.106, 0.069, 0.046];
const IVORY: V3 = [0.76, 0.732, 0.691];
const VERMILION: V3 = [0.78, 0.096, 0.025];
const RUBBER: V3 = [0.024, 0.031, 0.034];
const ZINC: V3 = [0.235, 0.25, 0.257];
const STEEL: V3 = [0.47, 0.531, 0.55];
const HEMP: V3 = [0.44, 0.318, 0.175];

fn rise(t: f64) -> f64 {
    PIER_LIFT * js::min(1.0, t / 0.9)
}
fn scale(v: V3, k: f64) -> V3 {
    [v[0] * k, v[1] * k, v[2] * k]
}
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: V3, b: V3, t: f64) -> V3 {
    [a[0] + b[0] * t, a[1] + b[1] * t, a[2] + b[2] * t]
}
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn unit(v: V3) -> V3 {
    scale(v, 1.0 / js::hypot(&v))
}

/// `pierFrame(t)` (`src/scene/cove.js`) with V8's `Math.hypot`.
pub fn pier_frame(t: f64) -> (f64, f64, f64, f64) {
    let slope = (2.0 + 12.0 * t) / 39.0;
    let nx = 1.0 / js::hypot2(1.0, slope);
    (12.0 + 2.0 * t + 6.0 * t * t, 124.0 + 39.0 * t, nx, -slope * nx)
}

/// `covePiles` (`src/scene/cove.js`) with V8's `Math.hypot`.
pub fn cove_piles() -> Vec<(f64, f64, f64)> {
    let mut out = Vec::new();
    for i in 0..=10 {
        let (x, z, nx, nz) = pier_frame(i as f64 / 10.0);
        for side in [-1.0, 1.0] {
            out.push((x + side * 1.29 * nx, z + side * 1.29 * nz, 0.2));
        }
    }
    out
}

/// `at(t, offset, y, along)`: metres along the local normal/tangent of the curve.
fn at(t: f64, offset: f64, y: f64, along: f64) -> V3 {
    let (x, z, nx, nz) = pier_frame(t);
    [x + nx * offset - nz * along, y + rise(t), z + nz * offset + nx * along]
}

/// A colour source for `pipe`: fixed, or per (ring index, normal).
enum Tint<'a> {
    Flat(V3),
    By(&'a dyn Fn(usize, V3) -> V3),
}

struct Builder {
    positions: Vec<f64>,
    normals: Vec<f64>,
    colors: Vec<f64>,
    indices: Vec<u32>,
    rand: Lcg,
}

impl Builder {
    fn rand(&mut self) -> f64 {
        self.rand.next()
    }
    fn nverts(&self) -> u32 {
        (self.positions.len() / 3) as u32
    }

    /// `face(points, c)`: flat-shaded polygon fan.
    fn face(&mut self, points: &[V3], c: V3) {
        let n = unit(cross(sub(points[1], points[0]), sub(points[2], points[0])));
        let start = self.nverts();
        for p in points {
            self.positions.extend_from_slice(p);
            self.colors.extend_from_slice(&c);
            self.normals.extend_from_slice(&n);
        }
        for i in 2..points.len() as u32 {
            self.indices.extend_from_slice(&[start, start + i - 1, start + i]);
        }
    }

    /// `extrude(a, b, profile, c, caps)`.
    fn extrude(&mut self, a: V3, b: V3, profile: &[[f64; 2]], c: V3, caps: bool) {
        let axis = unit(sub(b, a));
        let right = unit(cross(if axis[1].abs() < 0.98 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] }, axis));
        let up = cross(axis, right);
        let ring = |p: V3| profile.iter().map(|&[u, v]| add(add(p, right, u), up, v)).collect::<Vec<V3>>();
        let (mut low, high) = (ring(a), ring(b));
        for i in 0..profile.len() {
            let j = (i + 1) % profile.len();
            let k = 0.9 + self.rand() * 0.12;
            self.face(&[low[i], low[j], high[j], high[i]], scale(c, k));
        }
        if caps {
            low.reverse();
            self.face(&low, scale(c, 0.7));
            self.face(&high, scale(c, 0.84));
        }
    }

    /// `timber(a, b, width, depth, c, bevel = 0, grade = 0)`.
    #[allow(clippy::too_many_arguments)]
    fn timber(&mut self, a: V3, b: V3, width: f64, depth: f64, c: V3, bevel: f64, grade: f64) {
        let (w, h) = (width / 2.0, depth / 2.0);
        let mut profile: Vec<[f64; 2]> = vec![[-w, -h], [w, -h]];
        if bevel != 0.0 {
            profile.extend_from_slice(&[[w, h - bevel], [w - bevel, h], [bevel - w, h], [-w, h - bevel]]);
        } else {
            profile.extend_from_slice(&[[w, h], [-w, h]]);
        }
        if grade != 0.0 {
            for p in &mut profile {
                p[1] -= grade * p[0];
            }
        }
        self.extrude(a, b, &profile, c, true);
    }

    fn point(&mut self, p: V3, n: V3, c: V3) {
        self.positions.extend_from_slice(&p);
        self.normals.extend_from_slice(&n);
        self.colors.extend_from_slice(&c);
    }

    fn join(&mut self, a: u32, b: u32, sides: u32) {
        for k in 0..sides {
            let j = (k + 1) % sides;
            self.indices.extend_from_slice(&[a + k, a + j, b + j, a + k, b + j, b + k]);
        }
    }

    /// `pipe(path, r, c, sides = 8, caps = true)`: swept tube with shared rings.
    fn pipe(&mut self, path: &[V3], r: f64, c: Tint, sides: usize, caps: bool) {
        let mut right: Option<V3> = None;
        let mut previous = 0u32;
        let color = |i: usize, n: V3| match &c {
            Tint::Flat(v) => *v,
            Tint::By(f) => f(i, n),
        };
        for i in 0..path.len() {
            let axis = unit(sub(path[(i + 1).min(path.len() - 1)], path[i.saturating_sub(1)]));
            let rr = right.unwrap_or_else(|| unit(cross(if axis[1].abs() < 0.98 { [0.0, 1.0, 0.0] } else { [0.0, 0.0, 1.0] }, axis)));
            let up = unit(cross(axis, rr));
            let rr = cross(up, axis);
            right = Some(rr);
            let first = self.nverts();
            let mut ring = Vec::with_capacity(sides);
            for k in 0..sides {
                let angle = TAU * k as f64 / sides as f64;
                let n = add(scale(rr, angle.cos()), up, angle.sin());
                let p = add(path[i], n, r);
                self.point(p, n, color(i, n));
                ring.push(p);
            }
            if i > 0 {
                self.join(previous, first, sides as u32);
            }
            previous = first;
            if caps && (i == 0 || i == path.len() - 1) {
                let cap = color(i, if i > 0 { axis } else { scale(axis, -1.0) });
                if i == 0 {
                    ring.reverse();
                }
                self.face(&ring, cap);
            }
        }
    }

    fn tube(&mut self, a: V3, b: V3, r: f64, c: V3, sides: usize, caps: bool) {
        self.pipe(&[a, b], r, Tint::Flat(c), sides, caps);
    }

    /// `shells(x, z, r, bed, count)`: shellfish clumps in the tidal belt.
    fn shells(&mut self, x: f64, z: f64, r: f64, bed: f64, count: usize) {
        for _ in 0..count {
            let a = TAU * self.rand();
            let h = 0.34 - self.rand().powf(1.5) * js::min(1.8, 0.31 - bed);
            for _ in 0..5 {
                let angle = a + self.rand() * 0.86;
                let n = [angle.cos(), 0.0, angle.sin()];
                let side = [-n[2], 0.0, n[0]];
                let p = add([x, h + 0.16 * self.rand(), z], n, r);
                let s = 0.012 + 0.026 * self.rand();
                let c = scale([0.54, 0.43, 0.31], 0.25 + 0.75 * self.rand());
                let first = self.nverts();
                for k in 0..5 {
                    let t = TAU * k as f64 / 5.0;
                    let out = [side[0] * t.sin(), t.cos(), side[2] * t.sin()];
                    self.point(add(add(p, n, -0.01), out, s), unit(add(out, n, 0.9)), scale(c, 0.33));
                    self.point(add(add(p, n, s * 0.72), out, s * 0.48), unit(add(n, out, 0.44)), c);
                }
                self.point(add(p, n, 0.36 * s), n, TAR);
                for k in 0..5u32 {
                    let u = first + k * 2;
                    let v = first + (k + 1) % 5 * 2;
                    self.indices.extend_from_slice(&[u, v, u + 1, v, v + 1, u + 1, u + 1, v + 1, first + 10]);
                }
            }
        }
    }
}

/// `buildPier(heightAt, simplified = false)`.
pub fn build_pier(height_at: &dyn Fn(f64, f64) -> f64, simplified: bool) -> Mesh {
    let mut b = Builder { positions: Vec::new(), normals: Vec::new(), colors: Vec::new(), indices: Vec::new(), rand: Lcg(371) };
    let crosswise = |c: V3| if simplified { c } else { [-c[0], c[1], c[2]] };
    let (fascia, end_board) = (crosswise(OAK), crosswise(PINE));
    let piles = cove_piles();
    let npiles = piles.len();
    for (index, &(x, z, r)) in piles.iter().enumerate() {
        let foot = js::min(1.18, height_at(x, z) - 0.38);
        let t = (index / 2) as f64 / 10.0;
        let lift = rise(t);
        let joist = 1.4 + lift;
        let shoulder = 1.77 + lift;
        let cap = 2.452 + lift + 0.04 * (31.8 * x + z * 7.1).sin();
        let near_landing = index >= npiles - 6;
        let (_, _, fnx, fnz) = pier_frame(t);
        let sides = if simplified { 8 } else if near_landing { 16 } else { 12 };
        let grain: Vec<f64> = (0..sides).map(|_| b.rand() * 0.34 + 0.79).collect();
        let rows: Vec<(f64, V3)> = if simplified {
            vec![(foot, TAR), (1.6 + lift, OAK), (cap, OAK)]
        } else {
            vec![
                (foot, scale(TAR, 0.57)),
                (-1.2, [0.115, 0.107, 0.064]),
                (-0.28, [0.085, 0.085, 0.049]),
                (0.0, [0.107, 0.093, 0.051]),
                (0.29, TAR),
                (0.64, OAK),
                (joist, scale(OAK, 0.64)),
                (shoulder, OAK),
                (cap, [0.348, 0.265, 0.185]),
            ]
        };
        let mut prev: Option<u32> = None;
        for &(y, tint) in &rows {
            if prev.is_some() && y < foot + 0.12 {
                continue;
            }
            let first = b.nverts();
            for k in 0..sides {
                let tt = TAU * k as f64 / sides as f64;
                let n = [-tt.cos(), 0.0, tt.sin()];
                let dy = if !simplified && y != foot && (y == 0.29 || y == 0.64) { (b.rand() - 0.5) * 0.19 } else { 0.0 };
                let radius = if y == shoulder { r + (grain[k] - 1.0) * 0.034 } else { r };
                let mut exposure = 1.0;
                if y == joist || y == shoulder {
                    let inside = (if index % 2 == 1 { -1.0 } else { 1.0 }) * (n[0] * fnx + n[2] * fnz);
                    exposure -= (if y == joist { 0.48 } else { 0.21 }) * js::max(0.0, inside);
                }
                let k2 = exposure * grain[k] * (0.85 + 0.3 * b.rand());
                b.point(add([x, y + dy, z], n, radius), n, scale(tint, k2));
            }
            if let Some(p) = prev {
                b.join(p, first, sides as u32);
            }
            prev = Some(first);
        }
        b.tube([x, cap - 0.043, z], [x, cap + 0.012, z], r + 0.009, ZINC, sides, true);
        if !simplified {
            b.tube([x, 1.82 + lift, z], [x, 1.876 + lift, z], r + 0.007, RUBBER, sides, false);
            if foot < -0.28 {
                b.shells(x, z, r, foot + 0.38, if near_landing { 7 } else { 1 });
            }
            if index % 2 == 0 || index == npiles - 1 {
                let turns = if index >= npiles - 2 { 4 } else { 2 };
                let steps = if near_landing { 14 } else { 10 };
                let winding: Vec<V3> = (0..=turns * steps)
                    .map(|j| {
                        let a = j as f64 * TAU / steps as f64;
                        [x + (r + 0.018) * a.cos(), 2.343 + lift - 0.044 * j as f64 / steps as f64, z + (r + 0.018) * a.sin()]
                    })
                    .collect();
                let f = move |j: usize, n: V3| {
                    let a = j as f64 * TAU / steps as f64;
                    let outer = js::max(0.0, n[0] * a.cos() + n[2] * a.sin());
                    scale(HEMP, 0.55 + 0.45 * outer)
                };
                b.pipe(&winding, 0.023, Tint::By(&f), 5, true);
            }
        }
    }

    for i in 0..=10 {
        let t = i as f64 / 10.0;
        let next = (i + 1) as f64 / 10.0;
        b.timber(at(t, -1.55, 1.23, 0.0), at(t, 1.55, 1.23, 0.0), 0.22, 0.22, if i == 10 { fascia } else { OAK }, 0.0, 0.0);
        if i == 10 {
            break;
        }
        for offset in [-0.97, 0.0, 0.97] {
            b.timber(at(t, offset, 1.45, 0.0), at(next, offset, 1.45, 0.0), 0.15, 0.22, OAK, 0.0, 0.0);
        }
        for side in [-1.0, 1.0] {
            b.timber(at(t, 1.29 * side, 0.95, 0.0), at(t + 0.02, 0.97 * side, 1.43, 0.0), 0.09, 0.15, TAR, 0.0, 0.0);
            b.timber(at(next, 1.29 * side, 0.95, 0.0), at(next - 0.02, 0.97 * side, 1.43, 0.0), 0.09, 0.15, TAR, 0.0, 0.0);
        }
        let steps = if simplified { 4 } else { 12 };
        let sag = 0.84 + 0.22 * (i as f64 * 2.3).sin();
        let rope: Vec<V3> = (0..=steps)
            .map(|j| {
                let u = j as f64 / steps as f64;
                at(t + u / 10.0, -1.29, 2.313 - sag * u * (1.0 - u), 0.0)
            })
            .collect();
        b.pipe(&rope, 0.025, Tint::Flat(HEMP), 5, false);
        if simplified {
            b.timber(at(t, 0.0, DECK - 0.045, 0.0), at(next, 0.0, DECK - 0.045, 0.0), 2.22, 0.09, PINE, 0.0, 0.0);
            continue;
        }
        let [dx, dy, dz] = sub(at(next, 0.0, 0.0, 0.0), at(t, 0.0, 0.0, 0.0));
        let span = js::hypot2(dx, dz);
        let pitch = span / 20.0;
        for j in 0..20 {
            let u = t + (j as f64 + 0.5) / 200.0;
            let y = DECK - b.rand() * 0.006;
            let width = 1.11 + b.rand() * 0.018;
            let base = if i == 9 && j == 19 { end_board } else { PINE };
            let color = scale(base, 0.68 + b.rand() * 0.46);
            b.timber(at(u, -width, y - 0.045, 0.0), at(u, width, y - 0.045, 0.0), pitch - 0.009, 0.09, color, 0.008, dy / span);
            for x in [-0.97, 0.97] {
                let p = at(u, x, y + 0.001, 0.0);
                let head: Vec<V3> = (0..6)
                    .map(|k| {
                        let a = k as f64 * std::f64::consts::PI / 3.0;
                        [p[0] + 0.014 * a.sin(), p[1], p[2] + 0.014 * a.cos()]
                    })
                    .collect();
                b.face(&head, TAR);
            }
        }
    }

    let end = |x: f64, y: f64, z: f64| at(1.0, x, y, z);
    b.timber(end(-1.51, 1.44, 0.018), end(1.51, 1.44, 0.018), 0.225, 0.217, fascia, 0.012, 0.0);
    for side in [-1.0, 1.0] {
        let x = 1.29 * side;
        b.timber(end(x, 0.95, 0.0), end(0.76 * side, 1.225, 0.0), 0.133, 0.151, TAR, 0.009, 0.0);
        if simplified {
            continue;
        }
        b.timber(end(x - 0.07, 1.345, 0.199), end(x + 0.07, 1.345, 0.199), 0.012, 0.401, ZINC, 0.0, 0.0);
        for y in [1.224, 1.453] {
            b.tube(end(x, y, 0.203), end(x, y, 0.214), 0.047, RUBBER, 12, true);
            b.tube(end(x, y, 0.212), end(x, y, 0.242), 0.029, STEEL, 6, true);
        }
    }

    let buoy = |angle: f64, radius: f64, depth: f64| end(-1.29 + angle.cos() * radius, 1.91 + angle.sin() * radius, depth);
    let spans = if simplified { 16 } else { 48 };
    let profile = if simplified { 5 } else { 10 };
    let origin = b.nverts();
    let centre = end(-1.29, 1.91, 0.305);
    for i in 0..spans {
        let a = i as f64 * TAU / spans as f64;
        let tint = if i % (spans / 4) < spans / 16 { IVORY } else { [VERMILION[0], VERMILION[1] + 0.046 * js::max(0.0, a.sin()), VERMILION[2]] };
        for k in 0..profile {
            let bb = k as f64 * TAU / profile as f64;
            let n = sub(buoy(a, bb.cos(), 0.305 + bb.sin()), centre);
            let p = add(buoy(a, 0.298, 0.305), n, 0.074);
            let contact = js::max(0.0, -bb.sin()) * a.sin().abs();
            b.point(p, n, scale(tint, (0.76 + 0.24 * bb.cos()) * (1.0 - 0.38 * contact)));
        }
        b.join(origin + ((i + 1) % spans * profile) as u32, origin + (i * profile) as u32, profile as u32);
    }
    b.tube(end(-1.29, 2.119, 0.19), end(-1.29, 2.119, 0.367), 0.023, ZINC, 8, true);
    if !simplified {
        let cord: Vec<V3> = (0..=48)
            .map(|j| {
                let t = j as f64 * TAU / 48.0;
                buoy(t, 0.39 - 0.024 * (4.0 * (t - 0.125)).cos(), 0.324)
            })
            .collect();
        b.pipe(&cord, 0.009, Tint::Flat(IVORY), 5, false);
    }

    for offset in [0.05, 0.64] {
        let rail = |y: f64, along: f64| at(1.0, offset, y, along);
        let steps = if simplified { 5 } else { 18 };
        let mut path = vec![rail(1.53, -0.44)];
        for i in 0..=steps {
            let a = i as f64 * std::f64::consts::PI / steps as f64;
            path.push(rail(2.08 + 0.37 * a.sin(), -0.07 - 0.37 * a.cos()));
        }
        path.push(rail(-1.04 - PIER_LIFT, 0.3));
        let last = path.len() - 1;
        let f = move |i: usize, n: V3| {
            let seat = if i == 0 { 0.54 } else if i == last { 0.61 } else { 1.0 };
            scale(STEEL, seat * (0.91 + 0.09 * n[1]))
        };
        b.pipe(&path, 0.033, Tint::By(&f), if simplified { 6 } else { 12 }, true);
        if simplified {
            continue;
        }
        b.tube(rail(1.638, -0.44), rail(1.682, -0.44), 0.086, ZINC, 14, true);
        b.tube(rail(1.195, 0.07), rail(1.195, 0.3), 0.027, STEEL, 8, true);
        b.tube(rail(1.195, 0.103), rail(1.195, 0.132), 0.071, ZINC, 14, true);
        b.tube(rail(-1.054 - PIER_LIFT, 0.3), rail(-1.014 - PIER_LIFT, 0.3), 0.036, RUBBER, 8, true);
    }
    for i in 0..8 + EXTRA_RUNGS {
        let y = 1.37 - i as f64 * RUNG_SPACING;
        b.timber(end(0.05, y, 0.3), end(0.64, y, 0.3), 0.107, 0.04, ZINC, 0.005, 0.0);
        if simplified {
            continue;
        }
        b.timber(end(0.093, y + 0.021, 0.301), end(0.597, y + 0.021, 0.301), 0.101, 0.014, RUBBER, 0.004, 0.0);
        for x in [0.05, 0.64] {
            b.tube(end(x, y - 0.037, 0.3), end(x, y + 0.03, 0.3), 0.042, STEEL, 8, true);
            b.tube(end(x, y, 0.332), end(x, y, 0.35), 0.012, RUBBER, 6, true);
        }
    }
    let f = |v: Vec<f64>| v.into_iter().map(|x| x as f32).collect::<Vec<f32>>();
    Mesh { positions: f(b.positions), normals: f(b.normals), colors: f(b.colors), indices: b.indices }
}

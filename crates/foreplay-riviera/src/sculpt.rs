// SPDX-License-Identifier: MPL-2.0
//! Carved things any recipe can use: relief cut along a wall, shell bowls, dolphins, pine cones,
//! leaves.

use bevy_math::{DMat3, DVec2, DVec3};
use foreplay_polyamour::building_pieces::{PieceMesh, PieceVertex};
use foreplay_polyamour::nyc_figures::{blend, egg, limb, surface_par};
use std::f64::consts::{PI, TAU};

pub(crate) const fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
pub(crate) const fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}
pub(crate) fn smooth(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A closed skin over rows of points; `wrap` joins the last column to the first. Normals are
/// smooth, and the winding is the one that faces away from `inside(row)`.
pub fn grid(p: &[Vec<DVec3>], wrap: bool) -> PieceMesh {
    let mut m = PieceMesh::default();
    let (nr, nc) = (p.len(), p.first().map_or(0, Vec::len));
    if nr < 2 || nc < 2 {
        return m;
    }
    let mut run = 0.0;
    for i in 0..nr {
        if i > 0 {
            run += p[i][0].distance(p[i - 1][0]);
        }
        let mut along = 0.0;
        for j in 0..nc {
            if j > 0 {
                along += p[i][j].distance(p[i][j - 1]);
            }
            let (j0, j1) = if wrap {
                ((j + nc - 1) % nc, (j + 1) % nc)
            } else {
                (j.saturating_sub(1), (j + 1).min(nc - 1))
            };
            let (i0, i1) = (i.saturating_sub(1), (i + 1).min(nr - 1));
            let n = (p[i][j1] - p[i][j0]).cross(p[i1][j] - p[i0][j]);
            m.vertices.push(PieceVertex {
                pos: p[i][j].as_vec3().to_array(),
                normal: n.normalize_or(DVec3::Y).as_vec3().to_array(),
                uv: [along as f32, run as f32],
                edge: 0.2,
            });
        }
    }
    let cols = if wrap { nc } else { nc - 1 };
    for i in 0..nr - 1 {
        for j in 0..cols {
            let k = (j + 1) % nc;
            let q = [i * nc + j, i * nc + k, (i + 1) * nc + k, (i + 1) * nc + j].map(|x| x as u32);
            m.indices.extend([q[0], q[1], q[2], q[0], q[2], q[3]]);
        }
    }
    m
}

/// What is cut into a course of stone. Pitches in metres.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Relief {
    Plain,
    /// Waves that roll over one after another.
    Waves { pitch: f64 },
    /// A row of open shells.
    Shells { pitch: f64 },
    /// Upright hollows with round heads.
    Flutes { pitch: f64 },
    /// Swelling lobes, as on the belly of a bowl.
    Lobes { pitch: f64 },
    /// Two ribbons that weave round a row of buds.
    Braid { pitch: f64 },
}

impl Relief {
    #[must_use]
    pub const fn pitch(self) -> f64 {
        match self {
            Self::Plain => 1.0,
            Self::Waves { pitch }
            | Self::Shells { pitch }
            | Self::Flutes { pitch }
            | Self::Lobes { pitch }
            | Self::Braid { pitch } => pitch,
        }
    }
    /// Height of the carving, 0 to 1, at `s` metres along and `y` metres up a course `h` high.
    #[must_use]
    pub fn at(self, s: f64, y: f64, h: f64) -> f64 {
        let p = self.pitch();
        let c = (s / p).floor();
        let u = s - c * p;
        let round = |d: f64, w: f64| (1.0 - (d / w).powi(2)).max(0.0).powf(0.8);
        // the field keeps clear of a plain margin at the top and the bottom
        let margin = 0.09 * h;
        let inside = smooth(0.0, margin * 0.4, y - margin) * smooth(0.0, margin * 0.4, h - margin - y);
        match self {
            Self::Plain => 1.0,
            Self::Waves { .. } => {
                let (long, y) = (p / h, y / h);
                let mut top: f64 = 0.0;
                for k in -1..=1 {
                    // all in course heights: the wave climbs, folds over and winds into its eye
                    let q = v2(u / h - f64::from(k) * long, y);
                    let eye = v2(0.60 * long, 0.545);
                    let (r, r0) = (q.distance(eye), 0.300);
                    let a = (PI - (q.y - eye.y).atan2(q.x - eye.x)) / TAU;
                    for w in 0..2 {
                        let t = a.rem_euclid(1.0) + f64::from(w);
                        if t < 1.55 {
                            top = top.max(round(r - r0 * (1.0 - 0.52 * t), 0.072 - 0.022 * t));
                        }
                    }
                    top = top.max(round(r, 0.050));
                    let foot = [v2(-0.32 * long, 0.13), v2(eye.x - r0 - 0.01, 0.10), v2(eye.x - r0, eye.y)];
                    let (mut near, mut wide) = (f64::MAX, 0.02);
                    let mut from = foot[0];
                    for i in 1..=14 {
                        let t = f64::from(i) / 14.0;
                        let to = foot[0].lerp(foot[1], t).lerp(foot[1].lerp(foot[2], t), t);
                        let e = ((q - from).dot(to - from) / from.distance_squared(to)).clamp(0.0, 1.0);
                        let d = q.distance(from.lerp(to, e));
                        if d < near {
                            (near, wide) = (d, 0.030 + 0.042 * t);
                        }
                        from = to;
                    }
                    top = top.max(round(near, wide));
                    // a smaller curl the other way, over its back
                    let (eye, r0) = (v2(eye.x - 0.30 - 0.19, 0.735), 0.125);
                    let r = q.distance(eye);
                    let t = ((q.y - eye.y).atan2(q.x - eye.x) / TAU + 0.12).rem_euclid(1.0);
                    top = top.max(round(r - r0 * (1.0 - 0.42 * t), 0.042 - 0.012 * t)).max(round(r, 0.040));
                }
                0.10 + 0.90 * top * inside
            }
            Self::Shells { .. } => {
                let q = v2(u - p * 0.5, y - 0.16 * h);
                let (r, a) = (q.length(), (q.x).atan2(q.y));
                let big = (0.46 * p).min(0.70 * h) * (1.0 + 0.045 * (a * 9.0).cos());
                let open = smooth(1.55, 1.35, a.abs());
                let body = smooth(big, big * 0.90, r) * open;
                let rib = 0.62 + 0.38 * (0.5 + 0.5 * (a * 9.0).cos());
                let hinge = round(q.length(), 0.10 * h) * 0.9;
                let growth = 1.0 - 0.12 * (0.5 + 0.5 * (r / big * 22.0).sin()) * smooth(0.3, 0.6, r / big);
                0.10 + 0.90 * (body * rib * growth * (0.45 + 0.55 * r / big)).max(hinge) * inside
            }
            Self::Flutes { .. } => {
                let w = 0.36 * p;
                let x = (u - 0.5 * p).abs();
                let (lo, hi) = (0.14 * h + w, 0.86 * h - w);
                let d = v2(x, y - y.clamp(lo, hi)).length();
                1.0 - round(d, w)
            }
            Self::Lobes { .. } => {
                let x = (u / p - 0.5) * 2.0;
                let top = 0.92 - 0.16 * x * x;
                let y = y / h;
                let bulge = (1.0 - x * x).max(0.0).powf(0.42);
                bulge * smooth(top, top - 0.10, y) * (0.35 + 0.65 * smooth(0.0, 0.75, y))
            }
            Self::Braid { .. } => {
                let mid = y / h - 0.5;
                let wave = 0.27 * (TAU * u / p).sin();
                let slope = (0.27 * TAU * (TAU * u / p).cos() * h / p).hypot(1.0);
                let over = (TAU * u / p).cos() > 0.0;
                let band = |d: f64| {
                    let d = d.abs() / slope;
                    if d < 0.105 { 0.86 + 0.14 * smooth(0.030, 0.055, d) - 0.3 * smooth(0.085, 0.105, d) } else { 0.0 }
                };
                let (a, b) = (band(mid - wave), band(mid + wave));
                let ribbon = if over { if a > 0.0 { a } else { b * 0.8 } } else if b > 0.0 { b } else { a * 0.8 };
                let bud = |x: f64| round(v2(x, mid * h).length(), 0.13 * h);
                let buds = bud(u - 0.25 * p).max(bud(u - 0.75 * p));
                0.10 + 0.90 * ribbon.max(buds) * inside
            }
        }
    }
}

/// A point of a wall line seen from above, and the way out of the wall there. Lines run
/// anticlockwise.
pub type Station = (DVec3, DVec3);

/// The stations of a line at least every `step` metres, corners kept, with their mitres.
#[must_use]
pub fn stations(path: &[DVec3], step: f64) -> Vec<Station> {
    let n = path.len();
    let outs: Vec<DVec3> = (0..n)
        .map(|i| {
            let a = (path[i.max(1)] - path[i.max(1) - 1]).normalize_or_zero();
            let b = (path[(i + 1).min(n - 1)] - path[(i + 1).min(n - 1) - 1]).normalize_or_zero();
            let (na, nb) = (a.cross(DVec3::Y), b.cross(DVec3::Y));
            (na + nb) / (1.0 + na.dot(nb)).max(0.3)
        })
        .collect();
    let mut out = Vec::new();
    for i in 0..n - 1 {
        let k = (path[i].distance(path[i + 1]) / step).ceil().max(1.0) as usize;
        for j in 0..k {
            let t = j as f64 / k as f64;
            out.push((path[i].lerp(path[i + 1], t), outs[i].lerp(outs[i + 1], t)));
        }
    }
    out.push((path[n - 1], outs[n - 1]));
    out
}

/// One stone of a course: its face stands on `line`, relief up to `deep` out of it, its back
/// `thick` behind. `s0` is where the stone begins along the whole course, so that the carving runs
/// on over the joints.
#[must_use]
pub fn carved_stone(line: &[Station], y: [f64; 2], thick: f64, relief: Relief, deep: f64, s0: f64, fine: f64) -> PieceMesh {
    let h = y[1] - y[0];
    let rows = if relief == Relief::Plain { 1 } else { (h / fine).round().max(2.0) as usize };
    let mut s = vec![s0; line.len()];
    for i in 1..line.len() {
        s[i] = s[i - 1] + line[i].0.distance(line[i - 1].0);
    }
    let (a, b) = (s[0], s[line.len() - 1]);
    let worn = 0.008;
    let face: Vec<Vec<DVec3>> = (0..=rows + 2)
        .map(|r| {
            // a worn arris at the top and at the bottom
            let (yy, edge) = match r {
                0 => (0.0, worn),
                r if r == rows + 2 => (h, worn),
                r => (worn + (h - 2.0 * worn) * (r - 1) as f64 / rows as f64, 0.0),
            };
            line.iter()
                .zip(&s)
                .map(|((p, o), &s)| {
                    let end = worn * smooth(worn * 1.5, 0.0, (s - a).min(b - s));
                    let out = deep * relief.at(s, yy, h) - edge.max(end);
                    *p + *o * out + DVec3::Y * (y[0] + yy)
                })
                .collect()
        })
        .collect();
    let mut m = grid(&face, false);
    // back, bed, top and the two joints
    let back: Vec<[DVec3; 2]> = line.iter().map(|(p, o)| [*p - *o * thick + DVec3::Y * y[0], *p - *o * thick + DVec3::Y * y[1]]).collect();
    let mut flat = |q: [DVec3; 4]| {
        let n = (q[1] - q[0]).cross(q[2] - q[0]).normalize_or(DVec3::Y);
        let k = m.vertices.len() as u32;
        for p in q {
            m.vertices.push(PieceVertex { pos: p.as_vec3().to_array(), normal: n.as_vec3().to_array(), uv: [(p.x + p.z) as f32, p.y as f32], edge: 0.4 });
        }
        m.indices.extend([k, k + 1, k + 2, k, k + 2, k + 3]);
    };
    let top = face.len() - 1;
    for i in 0..line.len() - 1 {
        flat([back[i + 1][0], back[i][0], back[i][1], back[i + 1][1]]);
        flat([face[top][i], face[top][i + 1], back[i + 1][1], back[i][1]]);
        flat([face[0][i + 1], face[0][i], back[i][0], back[i + 1][0]]);
    }
    let last = line.len() - 1;
    for r in 0..top {
        let mid = |i: usize, r: usize| back[i][0].lerp(back[i][1], r as f64 / top as f64);
        flat([mid(0, r), face[r][0], face[r + 1][0], mid(0, r + 1)]);
        flat([face[r][last], mid(last, r), mid(last, r + 1), face[r + 1][last]]);
    }
    m
}

/// A stone bowl whose ribs open like a shell towards the lip, its foot on the origin.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShellBowl {
    pub radius: f64,
    pub height: f64,
    /// Radius of the foot.
    pub foot: f64,
    pub ribs: u32,
}

impl ShellBowl {
    /// How far the lip reaches at an angle: it hangs over at the middle of each rib, and that is
    /// where the water falls.
    #[must_use]
    pub fn lip(&self, a: f64) -> DVec3 {
        let r = self.outer(a, 1.0);
        v3(a.cos() * r.x, r.y, -a.sin() * r.x)
    }
    fn outer(&self, a: f64, t: f64) -> DVec2 {
        // foot, belly, and a lip that turns over
        let r = self.foot + (self.radius - self.foot) * (1.0 - (1.0 - t).powf(1.9));
        let y = self.height * (0.06 * t + 0.94 * t.powf(2.3));
        let c = (a * f64::from(self.ribs)).cos();
        let rib = c.abs().powf(0.6) * c.signum();
        let k = smooth(0.12, 0.85, t);
        let turn = smooth(0.86, 1.0, t);
        v2(r * (1.0 + 0.055 * rib * k) + 0.035 * self.radius * turn * (0.4 + 0.6 * c.max(0.0)), y - 0.030 * self.radius * turn * c.max(0.0) - 0.02 * self.height * rib * k)
    }
    /// Height of still water in it.
    #[must_use]
    pub fn water(&self) -> f64 {
        self.height * 0.90
    }
    #[must_use]
    pub fn mesh(&self) -> PieceMesh {
        let around = (self.ribs as usize * 14).max(64);
        let (up, down) = (26, 12);
        let ring = |f: &dyn Fn(f64) -> DVec2| -> Vec<DVec3> {
            (0..around)
                .map(|i| {
                    let a = TAU * i as f64 / around as f64;
                    let p = f(a);
                    v3(a.cos() * p.x, p.y, -a.sin() * p.x)
                })
                .collect()
        };
        let mut rows = vec![ring(&|_| v2(0.0, 0.0))];
        rows.extend((0..=up).map(|i| ring(&|a| self.outer(a, f64::from(i) / f64::from(up)))));
        let thick = 0.055 * self.radius + 0.012;
        rows.push(ring(&|a| self.outer(a, 1.0) + v2(-thick * 0.35, thick * 0.55)));
        rows.push(ring(&|a| self.outer(a, 1.0) + v2(-thick * 1.0, thick * 0.45)));
        rows.extend((0..=down).rev().map(|i| {
            let t = 0.93 * f64::from(i) / f64::from(down);
            ring(&|a| {
                // smoother inside than outside
                let p = self.outer(a, t);
                let q = self.outer(PI * 0.5 / f64::from(self.ribs), t);
                p * 0.55 + q * 0.45 + v2(-thick * 0.75 * smooth(0.0, 0.3, t), thick)
            })
        }));
        rows.push(ring(&|_| v2(0.0, thick)));
        grid(&rows, true)
    }
}

/// Turned shape about the y axis with fluting that fades in and out: `flute(y)` is its depth.
#[must_use]
pub fn turned(profile: &[DVec2], sides: usize, flutes: u32, flute: &dyn Fn(f64) -> f64) -> PieceMesh {
    let mut line = vec![v2(0.0, profile[0].y)];
    for w in profile.windows(2) {
        let k = (w[0].distance(w[1]) / 0.02).ceil().max(1.0) as usize;
        line.extend((0..k).map(|i| w[0].lerp(w[1], i as f64 / k as f64)));
    }
    let end = profile[profile.len() - 1];
    line.extend([end, v2(0.0, end.y)]);
    let rows: Vec<Vec<DVec3>> = line
        .iter()
        .map(|q| {
            (0..sides)
                .map(|i| {
                    let a = TAU * i as f64 / sides as f64;
                    let c = (0.5 + 0.5 * (a * f64::from(flutes)).cos()).powf(0.6);
                    let r = (q.x - flute(q.y) * c).max(0.0);
                    v3(a.cos() * r, q.y, -a.sin() * r)
                })
                .collect()
        })
        .collect();
    grid(&rows, true)
}

#[derive(Clone, Copy)]
struct DolphinSeg {
    a: DVec3,
    ab: DVec3,
    inv_l2: f64,
    inv_l: f64,
    l: f64,
    run: f64,
    r0: f64,
    dr: f64,
    back: DVec3,
}

/// Squared Euclidean distance from `p` to axis-aligned box `[lo, hi]` (0 inside).
#[inline]
fn box_dist_sq(p: DVec3, lo: DVec3, hi: DVec3) -> f64 {
    let dx = (lo.x - p.x).max(p.x - hi.x).max(0.0);
    let dy = (lo.y - p.y).max(p.y - hi.y).max(0.0);
    let dz = (lo.z - p.z).max(p.z - hi.z).max(0.0);
    dx * dx + dy * dy + dz * dz
}

/// Returns `true` if a unioned primitive bounded below by `box_dist(p, lo, hi) - pad` can affect `blend(d, sub, k)`.
#[inline]
fn box_near_union(p: DVec3, lo: DVec3, hi: DVec3, pad: f64, d: f64, k: f64) -> bool {
    let thresh = d + k + pad;
    thresh > 0.0 && box_dist_sq(p, lo, hi) < thresh * thresh
}

/// Returns `true` if a carved primitive bounded below by `box_dist(p, lo, hi) - pad` can affect `-blend(-d, -sub, k)`.
#[inline]
fn box_near_carve(p: DVec3, lo: DVec3, hi: DVec3, pad: f64, d: f64, k: f64) -> bool {
    let thresh = -d + k + pad;
    thresh > 0.0 && box_dist_sq(p, lo, hi) < thresh * thresh
}

/// Conservative AABB spanning `root` and `tips`, expanded by `pad` to bound blended rays from below.
fn fan_bounds<const N: usize>(root: DVec3, tips: &[DVec3; N], max_r: f64, blend_k: f64) -> (DVec3, DVec3, f64) {
    let mut lo = root;
    let mut hi = root;
    for &t in tips {
        lo = lo.min(t);
        hi = hi.max(t);
    }
    // Sequential blend of N limbs with fillet k lowers min distance by at most 0.25 * k * (N - 1).
    let pad = max_r + 0.25 * blend_k * (N.saturating_sub(1) as f64);
    (lo, hi, pad)
}

const DOLPHIN_LO: DVec3 = v3(-0.36, -0.03, -0.53);
const DOLPHIN_HI: DVec3 = v3(0.36, 1.22, 0.45);

fn dolphin_shape() -> impl Fn(DVec3) -> f64 + Sync {
    // the line of the back, from the head to the tail: (z, y, radius)
    const BACK: [[f64; 3]; 9] = [
        [0.10, 0.215, 0.178],
        [-0.08, 0.235, 0.186],
        [-0.24, 0.330, 0.168],
        [-0.33, 0.490, 0.138],
        [-0.33, 0.660, 0.106],
        [-0.25, 0.810, 0.079],
        [-0.12, 0.925, 0.058],
        [0.03, 0.995, 0.043],
        [0.17, 1.030, 0.036],
    ];
    let mut run_acc = 0.0;
    let segs: [DolphinSeg; 8] = std::array::from_fn(|i| {
        let a = v3(0.0, BACK[i][1], BACK[i][0]);
        let b = v3(0.0, BACK[i + 1][1], BACK[i + 1][0]);
        let ab = b - a;
        let l = a.distance(b);
        let inv_l = 1.0 / l;
        let run = run_acc;
        run_acc += l;
        DolphinSeg {
            a,
            ab,
            inv_l2: 1.0 / (l * l),
            inv_l,
            l,
            run,
            r0: BACK[i][2],
            dr: BACK[i + 1][2] - BACK[i][2],
            // the back is on the inner side of the coil: its brow looks up at its tail
            back: v3(0.0, -ab.z, ab.y) * inv_l,
        }
    });
    let frill_tips: [DVec3; 7] = std::array::from_fn(|k| {
        let w = k as f64 / 6.0;
        let a = 1.25 - 2.5 * w;
        v3(0.222 - 0.02 * a.abs(), 0.225 + 0.135 * a.sin(), 0.020 - 0.115 * a.cos())
    });
    let fin_tips: [DVec3; 8] = std::array::from_fn(|k| {
        let w = k as f64 / 7.0;
        v3(0.335 - 0.10 * w * w, 0.040 + 0.045 * w, 0.090 - 0.31 * w)
    });
    let tail_tips: [DVec3; 7] = std::array::from_fn(|k| {
        let w = k as f64 / 6.0;
        let a = 0.10 + 1.35 * w;
        v3(0.245 * a.sin(), 1.085 + 0.11 * a.cos() - 0.03 * w, 0.200 + 0.155 * a.cos())
    });
    let eye = v3(0.104, 0.300, 0.218);
    let look = v3(0.66, 0.12, 0.74).normalize();
    let eye_off = eye + look * 0.012;
    let pupil_c = eye + look * 0.036;
    const LIP: [DVec3; 5] = [
        v3(0.0, 0.288, 0.418),
        v3(0.086, 0.244, 0.372),
        v3(0.114, 0.172, 0.272),
        v3(0.090, 0.112, 0.335),
        v3(0.0, 0.096, 0.392),
    ];
    const THICK: [f64; 5] = [0.031, 0.027, 0.022, 0.022, 0.025];
    const FRILL_ROOT: DVec3 = v3(0.140, 0.225, 0.070);
    const FIN_ROOT: DVec3 = v3(0.130, 0.120, -0.02);
    const TAIL_ROOT: DVec3 = v3(0.0, 1.030, 0.170);
    let (frill_lo, frill_hi, frill_pad) = fan_bounds(FRILL_ROOT, &frill_tips, 0.022, 0.020);
    let (fin_lo, fin_hi, fin_pad) = fan_bounds(FIN_ROOT, &fin_tips, 0.026, 0.020);
    let (tail_lo, tail_hi, tail_pad) = fan_bounds(TAIL_ROOT, &tail_tips, 0.026, 0.020);
    let (lip_lo, lip_hi, lip_pad) = fan_bounds(LIP[0], &LIP, 0.031, 0.016);
    let lid_lo = v3(0.058, 0.262, 0.172);
    let lid_hi = v3(0.150, 0.346, 0.262);
    let fold_lo = v3(0.0, 0.380, 0.150);
    let fold_hi = v3(0.085, 0.472, 0.217);

    move |p: DVec3| {
        let s = v3(p.x.abs(), p.y, p.z);
        // body: nearest point on the line, which also gives the scales their rows
        let (mut near, mut best, mut best_back_dot) = (f64::MAX, 0.0, 0.0);
        let (mut d, mut crest) = (f64::MAX, f64::MAX);
        for (i, seg) in segs.iter().enumerate() {
            let t = ((p - seg.a).dot(seg.ab) * seg.inv_l2).clamp(0.0, 1.0);
            let q = p - (seg.a + seg.ab * t);
            let r = seg.r0 + seg.dr * t;
            let e = q.length() - r;
            let w = seg.run + seg.l * t;
            let h = q.dot(seg.back);
            if e < near {
                near = e;
                best = w;
                best_back_dot = h;
            }
            d = if i == 0 { e } else { blend(d, e, 0.03) };
            // crest along the back, cut into points
            let saw = 1.0 - ((w / 0.085).fract() - 0.5).abs() * 1.1;
            let tall = 0.080 * smooth(0.16, 0.36, w) * smooth(1.25, 0.8, w) * saw;
            let sheet = (s.x - 0.017 + 0.10 * (h - r).max(0.0)).max(h - r - tall).max(-h);
            crest = crest.min(sheet.max((q.dot(seg.ab) * seg.inv_l).abs() - 0.01));
        }
        let scaly = smooth(0.20, 0.34, best) * smooth(1.42, 1.25, best);
        if scaly > 0.0 {
            let around = p.x.atan2(best_back_dot);
            let row = best / 0.052;
            let col = around * 4.2 + if (row.floor() as i64) % 2 == 0 { 0.5 } else { 0.0 };
            let (u, v) = (col - col.floor() - 0.5, row - row.floor());
            let edge = (u * u * 2.6 + (v - 0.35).max(0.0).powi(2) * 1.4).sqrt();
            d -= scaly * 0.0085 * (1.0 - smooth(0.28, 0.62, edge));
        }
        d = blend(d, crest, 0.018);
        // head
        let e = |c: [f64; 3], r: [f64; 3]| egg(p, DVec3::from(c), DVec3::from(r));
        let es = |c: [f64; 3], r: [f64; 3]| egg(s, DVec3::from(c), DVec3::from(r));
        d = blend(d, e([0.0, 0.345, 0.120], [0.132, 0.120, 0.128]), 0.04); // the brow
        d = blend(d, es([0.112, 0.205, 0.150], [0.076, 0.098, 0.112]), 0.03); // cheeks
        d = blend(d, e([0.0, 0.262, 0.295], [0.112, 0.062, 0.125]), 0.035); // upper jaw
        d = blend(d, e([0.0, 0.082, 0.255], [0.104, 0.044, 0.130]), 0.030); // lower jaw
        // two folds across the brow (exact carve skip when far outside fold box)
        if box_near_carve(s, fold_lo, fold_hi, 0.011, d, 0.014) {
            for (z, y) in [(0.205, 0.425), (0.150, 0.468)] {
                d = -blend(-d, limb(s, v3(0.0, y + 0.004, z + 0.012), v3(0.085, y - 0.045, z), 0.011, 0.004), 0.014);
            }
        }
        d = -blend(-d, e([0.0, 0.172, 0.350], [0.082, 0.056, 0.170]), 0.016); // mouth
        d = blend(d, e([0.0, 0.126, 0.290], [0.046, 0.018, 0.090]), 0.012); // tongue
        // one lip all round it, curled up in front (exact union skip when far outside lip box)
        if box_near_union(s, lip_lo, lip_hi, lip_pad, d, 0.014) {
            let mut ring = f64::MAX;
            for i in 0..4 {
                ring = blend(ring, limb(s, LIP[i], LIP[i + 1], THICK[i], THICK[i + 1]), 0.016);
            }
            d = blend(d, ring, 0.014);
        }
        // nostrils in two small rolls
        d = blend(d, es([0.040, 0.322, 0.352], [0.025, 0.021, 0.034]), 0.014);
        d = -blend(-d, es([0.042, 0.332, 0.376], [0.010, 0.010, 0.016]), 0.006);
        // eyes: round, with a pupil, between heavy lids
        d = -blend(-d, egg(s, eye_off, DVec3::splat(0.040)), 0.012);
        let ball = s.distance(eye) - 0.034;
        let pupil = s.distance(pupil_c) - 0.011;
        d = d.min(ball.max(-pupil));
        if box_near_union(s, lid_lo, lid_hi, 0.021, d, 0.022) {
            d = blend(d, limb(s, v3(0.058, 0.346, 0.246), v3(0.140, 0.322, 0.172), 0.021, 0.017), 0.022);
            d = blend(d, limb(s, v3(0.090, 0.262, 0.262), v3(0.150, 0.272, 0.196), 0.012, 0.010), 0.012);
        }
        // fans of rays that grow together: exact box lower-bound skip leaves blend bit-identical
        if box_near_union(s, frill_lo, frill_hi, frill_pad, d, 0.020) {
            let mut frill = f64::MAX;
            for &tip in &frill_tips {
                frill = blend(frill, limb(s, FRILL_ROOT, tip, 0.022, 0.012), 0.020);
            }
            d = blend(d, frill, 0.020);
        }
        if box_near_union(s, fin_lo, fin_hi, fin_pad, d, 0.022) {
            let mut fin = f64::MAX;
            for &tip in &fin_tips {
                fin = blend(fin, limb(s, FIN_ROOT, tip, 0.026, 0.013), 0.020);
            }
            d = blend(d, fin, 0.022);
        }
        if box_near_union(s, tail_lo, tail_hi, tail_pad, d, 0.018) {
            let mut tail = f64::MAX;
            for &tip in &tail_tips {
                tail = blend(tail, limb(s, TAIL_ROOT, tip, 0.026, 0.012), 0.020);
            }
            d = blend(d, tail, 0.018);
        }
        d
    }
}

/// The dolphin of old fountains, not of the sea: a heavy brow, thick lips round an open mouth,
/// scales, a jagged crest, and a tail thrown over its head. It lies on its chin at the origin, looks
/// along +z, and its tail rises to about 1.2.
#[must_use]
pub fn dolphin(cell: f64) -> PieceMesh {
    surface_par(&dolphin_shape(), DOLPHIN_LO, DOLPHIN_HI, cell)
}

/// One scale of a pine cone: its root at the origin, pointing up and leaning out along +z.
#[must_use]
pub fn cone_scale(fine: usize) -> PieceMesh {
    let (nu, nv) = (4 + 4 * fine, 4 + 4 * fine);
    let rows: Vec<Vec<DVec3>> = (0..=nv)
        .map(|i| {
            let v = i as f64 / nv as f64;
            let half = 0.5 * (PI * (0.10 + 0.82 * v)).sin().powf(0.7) * (1.0 - 0.25 * v);
            (0..=nu)
                .map(|j| (j, 1.0))
                .chain((0..=nu).rev().map(|j| (j, -1.0)))
                .map(|(j, side)| {
                    let u = -1.0 + 2.0 * j as f64 / nu as f64;
                    let knob = 0.16 * (-((v - 0.80) / 0.14).powi(2) - (u / 0.35).powi(2)).exp();
                    let t = 0.09 * (1.0 - u * u).max(0.0).sqrt() * (1.0 - 0.6 * v) + 0.012;
                    let z = 0.42 * v.powf(1.8) - 0.10 * u * u + if side > 0.0 { t + knob } else { -t };
                    v3(u * half, v, z)
                })
                .collect()
        })
        .collect();
    let mut m = grid(&rows, true);
    // the open root and tip
    for (r, flip) in [(0, true), (nv, false)] {
        let k = m.vertices.len() as u32;
        let n = if flip { DVec3::NEG_Y } else { DVec3::Y };
        for p in &rows[r] {
            m.vertices.push(PieceVertex { pos: p.as_vec3().to_array(), normal: n.as_vec3().to_array(), uv: [0.0; 2], edge: 0.5 });
        }
        for j in 1..rows[r].len() as u32 - 1 {
            m.indices.extend(if flip { [k, k + j, k + j + 1] } else { [k, k + j + 1, k + j] });
        }
    }
    m
}

/// Places of the scales of a cone `r` wide and `h` high: foot, turn and size.
#[must_use]
pub fn cone_places(r: f64, h: f64, count: usize) -> Vec<(DVec3, DMat3, f64)> {
    let golden = PI * (3.0 - 5.0f64.sqrt());
    (0..count)
        .map(|i| {
            let t = (i as f64 + 0.5) / count as f64;
            let y = h * (1.0 - (1.0 - t).powf(0.72)) * 0.93;
            let wide = r * (PI * (0.16 + 0.84 * (y / h)).min(1.0)).sin().max(0.04).powf(0.62);
            let a = golden * i as f64;
            let size = (0.36 * r + 0.62 * wide) * 0.92;
            let lean = 0.55 - 0.55 * (y / h);
            (v3(a.sin() * wide * 0.72, y, a.cos() * wide * 0.72), DMat3::from_rotation_y(a) * DMat3::from_rotation_x(lean), size)
        })
        .collect()
}

/// An acanthus leaf that climbs `out(y)` (a radius for every height) from `foot`, `h` high and `w`
/// wide, with its tip rolled over. Its middle is at the angle 0, towards +z.
#[must_use]
pub fn leaf(w: f64, h: f64, foot: f64, out: &dyn Fn(f64) -> f64, fine: usize) -> PieceMesh {
    let (nu, nv) = (6 + 6 * fine, 10 + 10 * fine);
    let point = |u: f64, v: f64, back: f64| {
        let e = u.abs();
        let turn = 0.74;
        let r = 0.17 * h;
        let (mut o, mut y, mut dir) = (0.012 * h + 0.05 * h * (PI * (v / turn).min(1.0)).sin().powi(2), 0.86 * h * (v / turn).min(1.0), PI * 0.5);
        if v > turn {
            let a = (v - turn) / (1.0 - turn) * 3.3;
            o += r * (1.0 - a.cos());
            y += r * a.sin();
            dir = PI * 0.5 - a;
        }
        let body = 0.55 + 0.45 * (PI * (v * 0.9 + 0.1)).sin().max(0.0);
        let tip = if v > 0.84 { (1.0 - ((v - 0.84) / 0.17).powi(2)).max(0.02).sqrt() } else { 1.0 };
        let phase = 4.6 * v - 0.2;
        let half = w * 0.5 * body * tip * (1.0 - 0.27 * (PI * phase).cos().abs().powi(4) - 0.03 * (PI * phase * 3.0).sin().abs());
        let rib = 0.055 * (-(u * 6.0).powi(2)).exp();
        let fold = 0.045 * e.powf(0.6) * (TAU * (phase - 0.55 * e)).cos();
        let n = (rib + fold + 0.10 * e * e) * w - back;
        let (o, yy) = (o + n * dir.sin(), foot + y - n * dir.cos());
        let rho = out(foot + y) + o;
        let a = u * half / rho.max(0.02);
        v3(rho * a.sin(), yy, rho * a.cos())
    };
    let thick = 0.06 * w;
    let rows: Vec<Vec<DVec3>> = (0..=nv)
        .map(|i| {
            let v = i as f64 / nv as f64;
            let u = |j: usize| -1.0 + 2.0 * j as f64 / nu as f64;
            (0..=nu).map(|j| point(u(j), v, 0.0)).chain((0..=nu).rev().map(|j| point(u(j), v, thick))).collect()
        })
        .collect();
    grid(&rows, true)
}

fn boulder_shape(size: DVec3, seed: u64) -> impl Fn(DVec3) -> f64 + Sync {
    let k = seed as f64 * 1.37;
    let cuts: [(DVec3, f64); 11] = std::array::from_fn(|i| {
        let a = k + i as f64 * 2.399;
        let y = ((i as f64 * 0.618 + k * 0.31).fract() * 1.5) - 0.45;
        let r = (1.0 - y * y).max(0.0).sqrt();
        (v3(a.cos() * r, y, a.sin() * r), 0.74 + 0.20 * (i as f64 * 0.37 + k).sin().abs())
    });
    let inv_size = v3(2.0 / size.x, 2.0 / size.y, 2.0 / size.z);
    let half_min = size.min_element() * 0.5;
    move |p: DVec3| {
        let q = p * inv_size;
        let mut d = q.length() - 1.06;
        for (n, w) in &cuts {
            d = -blend(-d, -(q.dot(*n) - w), 0.05);
        }
        let rough = (q.x * 5.0 + k).sin() * (q.y * 6.1 - k).sin() * (q.z * 5.3 + 1.0).sin() * 0.035
            + (q.x * 13.0 + q.y * 9.0).sin() * (q.z * 14.0 + q.y * 5.0).sin() * 0.014;
        ((d + rough) * half_min).max(-p.y)
    }
}

/// A lump of rough rock about `size`, its foot flattened on y = 0.
#[must_use]
pub fn boulder(size: DVec3, seed: u64, cell: f64) -> PieceMesh {
    surface_par(&boulder_shape(size, seed), -size * 0.58, size * 0.58, cell)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn volume(m: &PieceMesh) -> f64 {
        m.indices
            .chunks_exact(3)
            .map(|t| {
                let p = [t[0], t[1], t[2]].map(|i| DVec3::from(m.vertices[i as usize].pos.map(f64::from)));
                p[0].dot(p[1].cross(p[2])) / 6.0
            })
            .sum()
    }

    #[test]
    fn everything_carved_faces_out() {
        let line = stations(&[v3(-0.5, 0.0, 0.0), v3(0.5, 0.0, 0.0)], 0.02);
        for relief in [Relief::Plain, Relief::Waves { pitch: 0.3 }, Relief::Shells { pitch: 0.3 }, Relief::Flutes { pitch: 0.06 }, Relief::Lobes { pitch: 0.1 }, Relief::Braid { pitch: 0.3 }] {
            let v = volume(&carved_stone(&line, [0.0, 0.3], 0.2, relief, 0.02, 0.0, 0.02));
            assert!((0.055..0.068).contains(&v), "{relief:?} {v}");
        }
        let bowl = ShellBowl { radius: 0.9, height: 0.3, foot: 0.15, ribs: 16 };
        assert!(volume(&bowl.mesh()) > 0.05);
        assert!(volume(&dolphin(0.03)) > 0.05);
        assert!(volume(&cone_scale(1)) > 0.0);
        assert!(volume(&boulder(v3(0.6, 0.4, 0.5), 3, 0.04)) > 0.02);
        assert!(volume(&leaf(0.2, 0.3, 0.0, &|_| 0.2, 1)) > 0.0);
        assert!(volume(&turned(&[v2(0.2, 0.0), v2(0.1, 0.5)], 24, 12, &|_| 0.01)) > 0.01);
    }

    #[test]
    fn dolphin_and_boulder_surface_par_match_surface_exact() {
        use foreplay_polyamour::nyc_figures::surface;
        let d_shape = dolphin_shape();
        let d_seq = surface(&d_shape, DOLPHIN_LO, DOLPHIN_HI, 0.03);
        let d_par = surface_par(&d_shape, DOLPHIN_LO, DOLPHIN_HI, 0.03);
        assert_eq!(d_seq.vertices.len(), d_par.vertices.len());
        assert_eq!(d_seq.indices, d_par.indices);
        assert_eq!(d_seq.vertices, d_par.vertices);

        let b_size = v3(1.1, 0.66, 1.0);
        let b_shape = boulder_shape(b_size, 3);
        let b_seq = surface(&b_shape, -b_size * 0.58, b_size * 0.58, 0.03);
        let b_par = surface_par(&b_shape, -b_size * 0.58, b_size * 0.58, 0.03);
        assert_eq!(b_seq.vertices.len(), b_par.vertices.len());
        assert_eq!(b_seq.indices, b_par.indices);
        assert_eq!(b_seq.vertices, b_par.vertices);
    }
}

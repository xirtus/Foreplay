// SPDX-License-Identifier: MPL-2.0
//! Parts of Ottoman and Persian mosques, for any set (`foreplay-polyamour::mosque_kit`).
//!
//! Licensed under `MPL-2.0`.
//!
//! Two-centred and four-centred arches, walls pierced by any openings, mouldings and tiled borders
//! that follow an outline, twisted rope mouldings, muqarnas (half vaults for iwans and niches,
//! rings that carry a balcony, cornices), smooth and bulbous dome shells, columns with muqarnas
//! capitals, carved lattices and finials.
//!
//! Flat parts are drawn on a [`Face`]: along, up and out of a wall. Every surface carries its
//! measures in metres in `uv`, so ornament keeps its scale, and the colour set of a piece (`tint`)
//! says which ornament it carries, see [`glaze`] and [`paint`]. Where a border runs along a line,
//! `uv.x` runs along it, `uv.y` across it from the middle, and `edge` is half its width.

use crate::building_mesh::triangulate_region;
use crate::building_model::{BuildingModel, Stuff};
use crate::building_pieces::{PieceLod, PieceMesh, PieceVertex};
use crate::building_trim::join;
use bevy_math::{DMat3, DVec2, DVec3};
use std::f64::consts::{PI, TAU};

/// Ornament of [`Stuff::GlazedTile`], given as the tint of a piece.
pub mod glaze {
    /// Eight-pointed stars and crosses between white straps.
    pub const STARS: f32 = 1.0;
    /// Scrolling arabesque on cobalt.
    pub const SCROLL: f32 = 2.0;
    /// Outside of a dome; `uv` in widths of a gore, `edge` that width in metres.
    pub const DOME: f32 = 3.0;
    /// Border with a waving vine.
    pub const VINE: f32 = 4.0;
    /// Inscription band: the word Allah in square Kufic over a scroll.
    pub const KUFIC: f32 = 5.0;
    /// Muqarnas cell; `edge` is 1 on its rim.
    pub const CELL: f32 = 6.0;
    /// Plain turquoise.
    pub const PLAIN: f32 = 7.0;
    /// Iznik flowers on white.
    pub const IZNIK: f32 = 8.0;
    /// Iznik border on cobalt.
    pub const IZNIK_BORDER: f32 = 9.0;
    /// Inside of a dome, measured like [`DOME`].
    pub const SUNBURST: f32 = 10.0;
    /// Buff brick with glazed bricks set in lozenges.
    pub const BRICKS: f32 = 11.0;
    /// Twelve-pointed stars on turquoise.
    pub const TWELVE: f32 = 12.0;
    /// Scrolling arabesque on turquoise.
    pub const SCROLL_LIGHT: f32 = 13.0;
    /// Narrow border of squares and beads.
    pub const BEADS: f32 = 14.0;
    /// Round panel, `uv` in its radii.
    pub const ROUND: f32 = 15.0;
    /// Turquoise bricks in zigzags, for shafts.
    pub const ZIGZAG: f32 = 16.0;
}

/// Ornament of [`Stuff::Plaster`].
pub mod paint {
    pub const WHITE: f32 = 0.0;
    /// Dense scrolls in brown and blue.
    pub const STENCIL: f32 = 1.0;
    /// Inside of a small dome, measured like [`super::glaze::DOME`].
    pub const DOME: f32 = 2.0;
    /// Painted border along a line.
    pub const BORDER: f32 = 3.0;
    /// Rim of muqarnas, gilt and blue.
    pub const CELL: f32 = 4.0;
    /// Great dome of 32 gores, buff with palmettes.
    pub const GREAT: f32 = 5.0;
    /// Half dome of 32 gores, lime wash with half a rose.
    pub const HALF: f32 = 6.0;
    /// Lime wash with single roses.
    pub const ROSES: f32 = 7.0;
}

pub(crate) fn v2(x: f64, y: f64) -> DVec2 {
    DVec2::new(x, y)
}
pub(crate) fn v3(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

fn vert(m: &mut PieceMesh, p: DVec3, n: DVec3, uv: DVec2, edge: f64) -> u32 {
    m.vertices.push(PieceVertex {
        pos: p.as_vec3().to_array(),
        normal: n.normalize_or(DVec3::Y).as_vec3().to_array(),
        uv: uv.as_vec2().to_array(),
        edge: edge as f32,
    });
    (m.vertices.len() - 1) as u32
}

/// Triangle turned to face the way its normals point.
fn tri(m: &mut PieceMesh, t: [u32; 3]) {
    let v = t.map(|i| m.vertices[i as usize]);
    let p = v.map(|v| DVec3::from(v.pos.map(f64::from)));
    let n: DVec3 = v.iter().map(|v| DVec3::from(v.normal.map(f64::from))).sum();
    let c = (p[1] - p[0]).cross(p[2] - p[0]);
    if c.length_squared() > 1e-18 {
        m.indices.extend(if c.dot(n) >= 0.0 {
            t
        } else {
            [t[0], t[2], t[1]]
        });
    }
}
fn quad(m: &mut PieceMesh, q: [u32; 4]) {
    tri(m, [q[0], q[1], q[2]]);
    tri(m, [q[0], q[2], q[3]]);
}

/// A wall plane: a point on it, and unit vectors along, up and out of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Face {
    pub at: DVec3,
    pub along: DVec3,
    pub up: DVec3,
}

impl Face {
    /// An upright wall through `at` that looks along `out` (level).
    pub fn wall(at: DVec3, out: DVec3) -> Self {
        let out = out.with_y(0.0).normalize_or(DVec3::Z);
        Self {
            at,
            along: DVec3::Y.cross(out),
            up: DVec3::Y,
        }
    }
    /// A floor seen from above, `up` of the drawing pointing along `north`.
    pub fn floor(at: DVec3, north: DVec3) -> Self {
        let up = north.with_y(0.0).normalize_or(DVec3::NEG_Z);
        Self {
            at,
            along: up.cross(DVec3::Y),
            up,
        }
    }
    pub fn out(&self) -> DVec3 {
        self.along.cross(self.up)
    }
    pub fn turn(&self) -> DMat3 {
        DMat3::from_cols(self.along, self.up, self.out())
    }
    pub fn point(&self, x: f64, y: f64, z: f64) -> DVec3 {
        self.at + self.along * x + self.up * y + self.out() * z
    }
    pub fn moved(&self, x: f64, y: f64, z: f64) -> Self {
        Self {
            at: self.point(x, y, z),
            ..*self
        }
    }
    /// Places a mesh drawn on the face.
    pub fn put(&self, m: &mut BuildingModel, mesh: PieceMesh, stuff: Stuff) -> Option<u32> {
        if mesh.indices.is_empty() {
            return None;
        }
        let s = m.shape(mesh, stuff);
        Some(m.place(s, self.at, self.turn(), DVec3::ONE))
    }
    pub fn set(&self, m: &mut BuildingModel, shape: u32) -> u32 {
        m.place(shape, self.at, self.turn(), DVec3::ONE)
    }
}

/// Head of an arch over a span: its rise over the springing line in half spans.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Head {
    /// Square head.
    Flat,
    /// Two arcs with their centres on the springing line; 1 is round.
    Pointed(f64),
    /// Persian arch from four centres: tight shoulders, then nearly straight to the point.
    Persian(f64),
}

impl Head {
    /// The Ottoman arch of the sixteenth century, a little sharper than round.
    pub const OTTOMAN: Self = Self::Pointed(1.12);
    pub const SAFAVID: Self = Self::Persian(1.16);

    pub fn rise(self, span: f64) -> f64 {
        match self {
            Self::Flat => 0.0,
            Self::Pointed(r) | Self::Persian(r) => r * span * 0.5,
        }
    }

    /// Half width of the opening at the height `y` over the springing, for a half span of 1.
    pub fn half_at(self, y: f64) -> f64 {
        match self {
            Self::Flat => 1.0,
            Self::Pointed(h) => {
                let e = (h * h - 1.0) * 0.5;
                (((1.0 + e).powi(2) - y * y).max(0.0).sqrt() - e).max(0.0)
            }
            Self::Persian(h) => {
                let r = 0.62;
                let (s, c) = 52f64.to_radians().sin_cos();
                let p = v2(1.0 - r + r * c, r * s);
                if y <= p.y {
                    return 1.0 - r + (r * r - y * y).max(0.0).sqrt();
                }
                // the flatter arc goes on in the same direction and meets the axis at h
                let top = |big: f64| {
                    let o = p - v2(c, s) * big;
                    o.y + (big * big - o.x * o.x).max(0.0).sqrt()
                };
                let (mut lo, mut hi) = (r, 400.0);
                for _ in 0..60 {
                    let mid = (lo + hi) * 0.5;
                    if top(mid) < h {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let o = p - v2(c, s) * lo;
                (o.x + (lo * lo - (y - o.y).powi(2)).max(0.0).sqrt()).max(0.0)
            }
        }
    }

    /// Line of the arch from the right springing over the top to the left one, on an axis at x = 0.
    pub fn line(self, span: f64, spring: f64, n: usize) -> Vec<DVec2> {
        let a = span * 0.5;
        if self == Self::Flat {
            return vec![v2(a, spring), v2(-a, spring)];
        }
        let h = self.rise(span);
        let k = (n / 2).max(3);
        // steps close up towards the springing so that the curve stays round there
        let right: Vec<DVec2> = (0..=k)
            .map(|i| {
                let t = i as f64 / k as f64;
                let y = (t * PI * 0.5).sin().mul_add(0.55, t * 0.45);
                v2(a * self.half_at(y * h / a), spring + y * h)
            })
            .collect();
        let mut out = right.clone();
        out[k].x = 0.0;
        out.extend(right[..k].iter().rev().map(|p| v2(-p.x, p.y)));
        out
    }

    /// Whole opening from the sill at height 0, counter-clockwise.
    pub fn opening(self, span: f64, spring: f64, n: usize) -> Vec<DVec2> {
        let mut out = vec![v2(-span * 0.5, 0.0), v2(span * 0.5, 0.0)];
        if spring < 1e-6 {
            out.clear();
        }
        out.extend(self.line(span, spring, n));
        out
    }
}

pub fn moved(p: &[DVec2], by: DVec2) -> Vec<DVec2> {
    p.iter().map(|q| *q + by).collect()
}

pub fn rect(lo: DVec2, hi: DVec2) -> Vec<DVec2> {
    vec![lo, v2(hi.x, lo.y), hi, v2(lo.x, hi.y)]
}

fn area(p: &[DVec2]) -> f64 {
    (0..p.len())
        .map(|i| p[i].perp_dot(p[(i + 1) % p.len()]))
        .sum::<f64>()
        * 0.5
}

/// A slab on a face with openings cut through, from `z0` to `z1`. `uv` is measured from `mid`.
pub fn pierced(outer: &[DVec2], holes: &[Vec<DVec2>], z0: f64, z1: f64, mid: DVec2) -> PieceMesh {
    let mut m = PieceMesh::default();
    let mut loops = vec![outer.to_vec()];
    if area(outer) < 0.0 {
        loops[0].reverse();
    }
    loops.extend(holes.iter().map(|h| {
        let mut h = h.clone();
        if area(&h) > 0.0 {
            h.reverse();
        }
        h
    }));
    let tris = triangulate_region(&loops);
    let pts: Vec<DVec2> = loops.iter().flatten().copied().collect();
    for (z, n) in [(z1, 1.0), (z0, -1.0)] {
        let k = m.vertices.len() as u32;
        for p in &pts {
            vert(&mut m, p.extend(z), DVec3::Z * n, *p - mid, 0.0);
        }
        for t in &tris {
            tri(&mut m, t.map(|i| i + k));
        }
    }
    for l in &loops {
        let (n, mut run) = (l.len(), 0.0);
        let side = |i: usize| {
            let e = (l[(i + 1) % n] - l[i % n]).normalize_or(DVec2::X);
            v2(e.y, -e.x)
        };
        for i in 0..n {
            let (p, q) = (l[i], l[(i + 1) % n]);
            let o = side(i);
            // round reveals stay smooth, corners stay sharp
            let soft = |a: DVec2| {
                if a.dot(o) > 0.8 {
                    (a + o).normalize()
                } else {
                    o
                }
            };
            let (na, nb) = (soft(side(i + n - 1)), soft(side(i + 1)));
            let len = p.distance(q);
            let ids = [
                vert(&mut m, p.extend(z1), na.extend(0.0), v2(run, z1), 0.6),
                vert(&mut m, q.extend(z1), nb.extend(0.0), v2(run + len, z1), 0.6),
                vert(&mut m, q.extend(z0), nb.extend(0.0), v2(run + len, z0), 0.6),
                vert(&mut m, p.extend(z0), na.extend(0.0), v2(run, z0), 0.6),
            ];
            quad(&mut m, ids);
            run += len;
        }
    }
    m
}

/// Sheet over the unit square: `at` gives the point, `uv` its ornament measure and `edge`. The
/// normal is that of growing `u` times growing `v`, turned over by `flip`.
pub fn sheet(
    at: &dyn Fn(f64, f64) -> DVec3,
    nu: usize,
    nv: usize,
    uv: &dyn Fn(f64, f64) -> (DVec2, f64),
    flip: bool,
) -> PieceMesh {
    let mut m = PieceMesh::default();
    let e = 1e-4;
    for j in 0..=nv {
        for i in 0..=nu {
            let (u, v) = (i as f64 / nu as f64, j as f64 / nv as f64);
            let slope = |du: f64, dv: f64| {
                at((u + du).min(1.0), (v + dv).min(1.0)) - at((u - du).max(0.0), (v - dv).max(0.0))
            };
            let mut n = slope(e, 0.0).cross(slope(0.0, e));
            if n.length_squared() < 1e-22 {
                // the tip of a dome: take the normal just beside it
                let w = if v > 0.5 { v - 0.01 } else { v + 0.01 };
                n = (at((u + e).min(1.0), w) - at((u - e).max(0.0), w))
                    .cross(at(u, w + e) - at(u, w - e));
            }
            let (t, edge) = uv(u, v);
            vert(&mut m, at(u, v), if flip { -n } else { n }, t, edge);
        }
    }
    let w = nu as u32 + 1;
    for j in 0..nv as u32 {
        for i in 0..nu as u32 {
            let k = j * w + i;
            quad(&mut m, [k, k + 1, k + w + 1, k + w]);
        }
    }
    m
}

/// Moulding along a line on a face. The profile is `(across, out)` from the inner side to the
/// outer one; "across" points to the right of the line's direction. `uv` runs along the line and
/// across it from the middle, `edge` is half the width.
pub fn moulding(path: &[DVec2], profile: &[DVec2], closed: bool) -> PieceMesh {
    let mut m = PieceMesh::default();
    let n = path.len();
    if n < 2 || profile.len() < 2 {
        return m;
    }
    let segs = if closed { n } else { n - 1 };
    let dir = |i: usize| (path[(i + 1) % n] - path[i % n]).normalize_or(DVec2::X);
    let right = |d: DVec2| v2(d.y, -d.x);
    let miter = |i: usize| {
        let a = if i > 0 || closed {
            dir(i + n - 1)
        } else {
            dir(0)
        };
        let b = if i < n - 1 || closed { dir(i) } else { a };
        let (p, q) = (right(a), right(b));
        (p + q) / (1.0 + p.dot(q)).max(0.25)
    };
    let (lo, hi) = profile
        .iter()
        .fold((f64::MAX, f64::MIN), |(a, b), p| (a.min(p.x), b.max(p.x)));
    let (mid, half) = ((lo + hi) * 0.5, (hi - lo) * 0.5);
    let mut run = 0.0;
    for i in 0..segs {
        let j = (i + 1) % n;
        let (d, len) = (dir(i), path[i].distance(path[j]));
        // bends of a curve share their normals, corners do not
        let lean = |k: usize, other: DVec2| {
            if other.dot(d) > 0.9 {
                miter(k).normalize_or(right(d))
            } else {
                right(d)
            }
        };
        let (ni, nj) = (
            lean(i, if i > 0 || closed { dir(i + n - 1) } else { d }),
            lean(
                j,
                if i + 1 < segs || closed {
                    dir(i + 1)
                } else {
                    d
                },
            ),
        );
        for (k, w) in profile.windows(2).enumerate() {
            let seg = |k: usize| {
                let e = (profile[k + 1] - profile[k]).normalize_or(DVec2::X);
                v2(-e.y, e.x)
            };
            let own = seg(k);
            let soft = |o: DVec2| {
                if o.dot(own) > 0.75 {
                    (o + own).normalize()
                } else {
                    own
                }
            };
            let n0 = if k > 0 { soft(seg(k - 1)) } else { own };
            let n1 = if k + 2 < profile.len() {
                soft(seg(k + 1))
            } else {
                own
            };
            let mut c = |at: usize, side: DVec2, q: DVec2, nn: DVec2, run: f64| {
                let p = path[at] + miter(at) * q.x;
                let nor = (side * nn.x).extend(nn.y);
                vert(&mut m, p.extend(q.y), nor, v2(run, q.x - mid), half)
            };
            let ids = [
                c(i, ni, w[0], n0, run),
                c(j, nj, w[0], n0, run + len),
                c(j, nj, w[1], n1, run + len),
                c(i, ni, w[1], n1, run),
            ];
            quad(&mut m, ids);
        }
        run += len;
    }
    m
}

/// Flat raised border `w` wide standing `d` out of the face, on the right of the line.
pub fn band(w: f64, d: f64) -> Vec<DVec2> {
    let b = (d * 0.35).min(w * 0.1);
    vec![
        v2(0.0, 0.0),
        v2(0.0, d - b),
        v2(b, d),
        v2(w - b, d),
        v2(w, d - b),
        v2(w, 0.0),
    ]
}

/// Twisted rope moulding along a line in space: three strands of the radius `r`, one turn every
/// `pitch` metres. `uv.x` counts strands, `uv.y` runs along.
pub fn rope(path: &[DVec3], r: f64, pitch: f64) -> PieceMesh {
    let mut m = PieceMesh::default();
    let mut pts: Vec<DVec3> = Vec::new();
    for w in path.windows(2) {
        let n = (w[0].distance(w[1]) / (pitch / 9.0)).ceil().max(1.0) as usize;
        pts.extend((0..n).map(|k| w[0].lerp(w[1], k as f64 / n as f64)));
    }
    pts.extend(path.last());
    let n = pts.len();
    if n < 2 {
        return m;
    }
    let dir = |i: usize| (pts[(i + 1).min(n - 1)] - pts[i.max(1) - 1]).normalize_or(DVec3::Y);
    let mut x = dir(0).any_orthonormal_vector();
    let (sides, mut run) = (15usize, 0.0);
    for i in 0..n {
        let d = dir(i);
        x = (x - d * x.dot(d)).normalize_or(d.any_orthonormal_vector());
        let y = d.cross(x);
        if i > 0 {
            run += pts[i].distance(pts[i - 1]);
        }
        for s in 0..=sides {
            let a = TAU * s as f64 / sides as f64;
            let turn = 3.0 * (a - TAU * run / pitch);
            let k = 0.80 + 0.20 * (turn * 0.5).cos().abs();
            let o = x * a.cos() + y * a.sin();
            // the groove between the strands bends the normal sideways and along
            let g = -0.5 * (turn * 0.5).sin() * (turn * 0.5).cos().signum();
            let round = y * a.cos() - x * a.sin();
            let nor = o - (round - d * (TAU * r / pitch)) * g * 0.8;
            vert(&mut m, pts[i] + o * r * k, nor, v2(turn / TAU, run), 0.0);
        }
    }
    let w = sides as u32 + 1;
    for i in 0..n as u32 - 1 {
        for s in 0..sides as u32 {
            let k = i * w + s;
            quad(&mut m, [k, k + 1, k + w + 1, k + w]);
        }
    }
    m
}

/// Turned shape about Y with smooth shoulders: profile points are (radius, height) going up.
/// `uv.x` runs round in metres at the widest point.
pub fn turned(profile: &[DVec2], sides: usize) -> PieceMesh {
    let mut m = PieceMesh::default();
    let wide = profile.iter().map(|p| p.x).fold(0.0, f64::max);
    let n = profile.len();
    let seg = |k: usize| {
        let d = (profile[k + 1] - profile[k]).normalize_or(DVec2::Y);
        v2(d.y, -d.x)
    };
    let mut run = 0.0;
    for k in 0..n.saturating_sub(1) {
        let (a, b, own) = (profile[k], profile[k + 1], seg(k));
        let soft = |o: DVec2| {
            if o.dot(own) > 0.7 {
                (o + own).normalize()
            } else {
                own
            }
        };
        let n0 = if k > 0 { soft(seg(k - 1)) } else { own };
        let n1 = if k + 2 < n { soft(seg(k + 1)) } else { own };
        let len = a.distance(b);
        let base = m.vertices.len() as u32;
        for s in 0..=sides {
            let t = TAU * s as f64 / sides as f64;
            let o = v3(t.sin(), 0.0, t.cos());
            for (p, q, r) in [(a, n0, run), (b, n1, run + len)] {
                let nor = o * q.x + DVec3::Y * q.y;
                vert(&mut m, o * p.x + DVec3::Y * p.y, nor, v2(t * wide, r), 0.2);
            }
        }
        for s in 0..sides as u32 {
            let i = base + s * 2;
            quad(&mut m, [i, i + 2, i + 3, i + 1]);
        }
        run += len;
    }
    m
}

/// A turned shape with a plainer one for the distance.
pub fn turned_shape(m: &mut BuildingModel, p: &[DVec2], sides: usize, stuff: Stuff) -> u32 {
    let far = turned(p, (sides / 3).max(6));
    m.shape_lods(
        vec![
            PieceLod {
                mesh: turned(p, sides),
                min_px: 90.0,
            },
            PieceLod {
                mesh: far,
                min_px: 0.0,
            },
        ],
        stuff,
    )
}

/// One muqarnas cell, 1 wide (x from -0.5 to 0.5), 1 high and 1 deep: a hollow niche whose rim, a
/// pointed arch, lies in the plane z = 1 while its back touches z = 0. `edge` is 1 on the rim.
pub fn muqarnas_cell(fine: usize) -> PieceMesh {
    let mut m = PieceMesh::default();
    let (ns, nt) = (fine * 2, fine);
    let head = Head::Pointed(1.25);
    let (half, spring, crown) = (0.46, 0.30, 0.94);
    let open = |y: f64| {
        if y <= spring {
            half
        } else {
            half * head.half_at((y - spring) / (crown - spring) * 1.25)
        }
    };
    let row = |j: usize| {
        let t = j as f64 / nt as f64;
        crown * (t * PI * 0.5).sin().mul_add(0.5, t * 0.5)
    };
    // the hollow
    let at = |s: f64, y: f64| {
        let a = open(y);
        let q = (s - 0.5) * PI;
        // the back leans forward as it goes up, so that the hollow closes under the point
        let back = (y / crown).powf(2.2);
        v3(
            a * q.sin(),
            y,
            1.0 - (1.0 - back) * q.cos().max(0.0).powf(0.8),
        )
    };
    for j in 0..=nt {
        for i in 0..=ns {
            let (s, y) = (i as f64 / ns as f64, row(j));
            let e = 1e-3;
            let du = at((s + e).min(1.0), y) - at((s - e).max(0.0), y);
            let dv = at(s, (y + e).min(crown)) - at(s, (y - e).max(0.0));
            let mut n = du.cross(dv);
            if n.length_squared() < 1e-16 {
                n = v3(0.0, -0.7, 0.7);
            }
            let rim = (2.0 * s - 1.0).abs().powi(6).max((y / crown).powi(12));
            vert(&mut m, at(s, y), n, v2(s - 0.5, y), rim);
        }
    }
    let w = ns as u32 + 1;
    for j in 0..nt as u32 {
        for i in 0..ns as u32 {
            let k = j * w + i;
            quad(&mut m, [k, k + 1, k + w + 1, k + w]);
        }
    }
    // the face round the rim, and its lower edge
    for side in [-1.0, 1.0] {
        for j in 0..nt {
            let (y0, y1) = (row(j), row(j + 1));
            let ids = [
                vert(
                    &mut m,
                    v3(side * open(y0), y0, 1.0),
                    DVec3::Z,
                    v2(side * open(y0), y0),
                    1.0,
                ),
                vert(
                    &mut m,
                    v3(side * 0.5, y0, 1.0),
                    DVec3::Z,
                    v2(side * 0.5, y0),
                    0.6,
                ),
                vert(
                    &mut m,
                    v3(side * 0.5, y1, 1.0),
                    DVec3::Z,
                    v2(side * 0.5, y1),
                    0.6,
                ),
                vert(
                    &mut m,
                    v3(side * open(y1), y1, 1.0),
                    DVec3::Z,
                    v2(side * open(y1), y1),
                    1.0,
                ),
            ];
            quad(&mut m, ids);
        }
        let foot = [(half, 1.0), (0.5, 1.0), (0.5, 0.0), (0.02, 0.0)].map(|(x, z)| {
            vert(
                &mut m,
                v3(side * x, 0.0, z),
                -DVec3::Y,
                v2(side * x, z),
                0.8,
            )
        });
        // a little triangle under the leg and the back of the hollow
        tri(&mut m, [foot[0], foot[1], foot[2]]);
    }
    let top = [(-0.5, crown), (0.5, crown), (0.5, 1.0), (-0.5, 1.0)]
        .map(|(x, y)| vert(&mut m, v3(x, y, 1.0), DVec3::Z, v2(x, y), 0.6));
    quad(&mut m, top);
    let lid = [(-0.5, 1.0), (0.5, 1.0), (0.5, 0.0), (-0.5, 0.0)]
        .map(|(x, z)| vert(&mut m, v3(x, 1.0, z), DVec3::Y, v2(x, z), 0.6));
    quad(&mut m, lid);
    m
}

/// The cell as a shape with three detail levels.
pub fn cell_shape(m: &mut BuildingModel, stuff: Stuff) -> u32 {
    let l = [(8, 40.0), (4, 14.0), (2, 0.0)].map(|(n, min_px)| PieceLod {
        mesh: muqarnas_cell(n),
        min_px,
    });
    m.shape_lods(l.into(), stuff)
}

/// Sets one cell with its rim between `a` and `b`, `h` high, reaching back `deep` against the
/// direction it looks in (to the left of `a` to `b` seen from above).
fn set_cell(m: &mut BuildingModel, shape: u32, a: DVec3, b: DVec3, h: f64, deep: f64) {
    let along = (b - a).with_y(0.0);
    let len = along.length();
    if len < 1e-4 || deep < 1e-4 {
        return;
    }
    let x = along / len;
    let out = x.cross(DVec3::Y);
    let at = (a + b) * 0.5 - out * deep;
    m.place(
        shape,
        at,
        DMat3::from_cols(x, DVec3::Y, out),
        v3(len, h, deep),
    );
}

/// Muqarnas half vault behind an arch: fills an iwan or a niche.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HalfVault {
    pub span: f64,
    pub deep: f64,
    pub head: Head,
    pub tiers: u32,
    /// Cells round the lowest tier.
    pub cells: u32,
    pub tint: f32,
    pub stuff: Stuff,
}

/// Builds the vault on a face: springing at the face's own height 0, the arch in its plane, the
/// hollow behind it. Every tier steps forward over the one below and is turned by half a cell.
pub fn half_vault(m: &mut BuildingModel, f: &Face, s: &HalfVault) {
    let a = s.span * 0.5;
    let rise = s.head.rise(s.span);
    let shape = cell_shape(m, s.stuff);
    let tint = std::mem::replace(&mut m.tint, s.tint);
    // plan of the vault at a height: half of a rounded rectangle that shrinks towards the arch
    let plan = |y: f64, t: f64| {
        let k = s.head.half_at((y / a).min(rise / a - 1e-6)).max(0.02);
        let q = PI * t;
        let sq = |x: f64| x.signum() * x.abs().powf(0.72);
        v2(-a * k * sq(q.cos()), -s.deep * k * sq(q.sin()))
    };
    let tiers = s.tiers.max(2);
    // tiers get lower towards the top
    let level = |k: u32| {
        let t = f64::from(k) / f64::from(tiers);
        rise * (t * (1.28 - 0.28 * t))
    };
    for k in 0..tiers {
        let (y0, y1) = (level(k), level(k + 1));
        let ahead = if k + 1 == tiers { rise * 0.985 } else { y1 };
        let share = s.head.half_at(ahead.min(rise * 0.98) / a).max(0.06);
        let n = ((f64::from(s.cells) * share.powf(0.75)).round() as usize).max(3) | 1;
        let half = if k % 2 == 1 { 0.5 } else { 0.0 };
        let back = plan(y0, 0.5).y - plan(ahead, 0.5).y;
        for c in 0..=n {
            let t = |d: f64| ((c as f64 + d - half) / n as f64).clamp(0.0, 1.0);
            let (t0, t1) = (t(0.0), t(1.0));
            if t1 - t0 < 1e-6 {
                continue;
            }
            let (p, q) = (plan(ahead, t0), plan(ahead, t1));
            // seen from the front the vault runs from left to right behind the face
            let at = |p: DVec2| f.point(p.x, y0, p.y);
            set_cell(m, shape, at(p), at(q), y1 - y0, back.abs().max(0.05) * 1.15);
        }
    }
    // the shell behind the cells closes the gaps
    let shell = sheet(
        &|u, v| {
            let y = rise * 0.999 * v;
            let p = plan(y, u);
            v3(p.x * 1.02, y, p.y * 1.03 - 0.02)
        },
        24,
        18,
        &|u, v| (v2(u, v) * s.span, 0.0),
        false,
    );
    f.put(m, shell, s.stuff);
    m.tint = tint;
}

/// Rings of muqarnas that carry a balcony: from the radius `r0` at the foot to `r1`, `h` high.
/// `n` cells stand in each ring round `at`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Corbel {
    pub r0: f64,
    pub r1: f64,
    pub h: f64,
    pub tiers: u32,
    pub n: u32,
}

pub fn corbel(m: &mut BuildingModel, at: DVec3, c: &Corbel, stuff: Stuff) {
    let shape = cell_shape(m, stuff);
    let tiers = f64::from(c.tiers.max(1));
    for k in 0..c.tiers {
        let grow = |k: u32| c.r0 + (c.r1 - c.r0) * (f64::from(k) / tiers).powf(1.25);
        let (r, back) = (grow(k + 1), grow(k + 1) - grow(k));
        let shift = if k % 2 == 1 { 0.5 } else { 0.0 };
        for i in 0..c.n {
            let p = |d: f64| {
                let a = TAU * (f64::from(i) + d + shift) / f64::from(c.n);
                at + v3(a.sin() * r, c.h * f64::from(k) / tiers, a.cos() * r)
            };
            set_cell(m, shape, p(0.0), p(1.0), c.h / tiers, back + 0.05);
        }
    }
    // the core that the cells lean on
    let core = [
        v2(c.r0, 0.0),
        v2(c.r0 + (c.r1 - c.r0) * 0.55, c.h * 0.8),
        v2(c.r1 * 0.98, c.h * 0.99),
        v2(0.0, c.h * 0.995),
    ];
    let s = turned_shape(m, &core, c.n as usize, stuff);
    m.stand(s, at, 0.0);
}

/// Straight muqarnas cornice under an eave: on a face, from `x0` to `x1`, `h` high, stepping out
/// by `out`.
pub fn cornice(
    m: &mut BuildingModel,
    f: &Face,
    x: [f64; 2],
    h: f64,
    out: f64,
    tiers: u32,
    stuff: Stuff,
) {
    let shape = cell_shape(m, stuff);
    let step = h / f64::from(tiers.max(1));
    let n = ((x[1] - x[0]) / (step * 0.95)).round().max(1.0);
    let w = (x[1] - x[0]) / n;
    for k in 0..tiers {
        let z = out * f64::from(k + 1) / f64::from(tiers);
        let odd = k % 2 == 1;
        for i in 0..n as usize + usize::from(odd) {
            let a = x[0] + w * (i as f64 - if odd { 0.5 } else { 0.0 });
            let (a, b) = (a.max(x[0]), (a + w).min(x[1]));
            let p = |x: f64| f.point(x, step * f64::from(k), z);
            set_cell(m, shape, p(a), p(b), step, out / f64::from(tiers) + 0.04);
        }
    }
}

/// Outline of a dome: radius and height for a share 0 to 1 of the way from the foot to the top.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DomeLine {
    /// Part of a sphere: radius at the foot and rise.
    Round { r: f64, rise: f64 },
    /// Pointed and swelling over its foot like the Safavid outer shells: the widest radius, the
    /// radius at the foot and the height.
    Bulb { r: f64, foot: f64, rise: f64 },
}

impl DomeLine {
    pub fn at(&self, v: f64) -> DVec2 {
        match *self {
            Self::Round { r, rise } => {
                // sphere through the foot and the crown
                let big = (r * r + rise * rise) / (2.0 * rise);
                let low = big - rise;
                let a0 = (low / big).asin();
                let a = a0 + (PI * 0.5 - a0) * v;
                v2(big * a.cos(), big * a.sin() - low)
            }
            Self::Bulb { r, foot, rise } => {
                // belly in a circle, then the pointed upper part
                let belly = 0.27 * rise;
                let a0 = -(foot / r).clamp(0.5, 1.0).acos();
                let split = 0.24;
                if v < split {
                    let a = a0 * (1.0 - v / split);
                    return v2(r * a.cos(), belly * (1.0 - a.sin() / a0.sin()));
                }
                let t = (v - split) / (1.0 - split);
                // a pointed arch, drawn in slightly near the tip
                let head = Head::Pointed((rise - belly) / r);
                let h = (t * PI * 0.5).sin() * 0.72 + t * 0.28;
                let top = (rise - belly) / r;
                let round = head.half_at(h * top);
                let q = ((h - 0.45) / 0.55).clamp(0.0, 1.0);
                let q = q * q * (3.0 - 2.0 * q) * 0.75;
                let w = round + (((1.0 - h) * 1.45).min(round) - round) * q;
                v2(r * w, belly + (rise - belly) * h)
            }
        }
    }
    pub fn height(&self) -> f64 {
        match *self {
            Self::Round { rise, .. } | Self::Bulb { rise, .. } => rise,
        }
    }
}

/// Lead, tiles, plaster, glass and the like carry nothing: only stone, brick and timber keep their
/// mark as bearing.
pub(crate) fn unload_skins(m: &mut BuildingModel) {
    use Stuff::*;
    for p in &mut m.pieces {
        p.bears &= !matches!(
            m.shapes[p.shape as usize].stuff,
            Lead | Plaster
                | GlazedTile
                | Gilt
                | Bronze
                | WroughtIron
                | StainedGlass
                | Glass
                | Cloth
                | Paving
                | Water
                | Dark
        );
    }
}

/// Part of a dome shell between two angles (radians from +Z towards +X), `d` metres outside the
/// line. With `gores` the ornament is measured in widths of a gore, so that it shrinks towards
/// the top without being pulled out of shape; otherwise in metres.
pub fn shell(
    line: &DomeLine,
    a: [f64; 2],
    d: f64,
    gores: u32,
    inside: bool,
    fine: [usize; 2],
) -> PieceMesh {
    let p = |v: f64| {
        let q = line.at(v);
        let e = 1e-3;
        let t = (line.at((v + e).min(1.0)) - line.at((v - e).max(0.0))).normalize_or(DVec2::Y);
        q + v2(t.y, -t.x) * d
    };
    let width = |r: f64| TAU * r.max(1e-3) / f64::from(gores.max(1));
    // length of the line, plain or in gore widths
    let steps = fine[1] * 8;
    let mut run = vec![0.0; steps + 1];
    for i in 0..steps {
        let (q, w) = (p(i as f64 / steps as f64), p((i + 1) as f64 / steps as f64));
        let k = if gores > 0 {
            width((q.x + w.x) * 0.5)
        } else {
            1.0
        };
        run[i + 1] = run[i] + q.distance(w) / k;
    }
    let wide = p(0.0).x;
    sheet(
        &|u, v| {
            let (q, t) = (p(v), a[0] + (a[1] - a[0]) * u);
            v3(q.x.max(0.0) * t.sin(), q.y, q.x.max(0.0) * t.cos())
        },
        fine[0],
        fine[1],
        &|u, v| {
            let (q, t) = (p(v), a[0] + (a[1] - a[0]) * u);
            let y = run[((v * steps as f64).round() as usize).min(steps)];
            if gores > 0 {
                (v2(t / TAU * f64::from(gores), y), width(q.x))
            } else {
                (v2(t * wide, y), 0.0)
            }
        },
        inside,
    )
}

/// Lead roof on a dome: the sheets, and a roll over every seam. `a` as for [`shell`].
pub fn lead_dome(m: &mut BuildingModel, at: DVec3, line: &DomeLine, a: [f64; 2], seams: u32) {
    let parts = (((a[1] - a[0]) / (PI / 4.0)).round() as u32).max(1);
    let step = (a[1] - a[0]) / f64::from(parts);
    let mesh = shell(line, [0.0, step], 0.0, 0, false, [14, 24]);
    let s = m.shape(mesh, Stuff::Lead);
    for k in 0..parts {
        m.stand(s, at, a[0] + step * f64::from(k));
    }
    // rolls stop where they would run into each other
    let r = (line.at(0.0).x * 0.0045).clamp(0.028, 0.06);
    for (every, stop) in [(1u32, 0.62), (2, 0.86)] {
        let start = if every == 1 { 0.0 } else { 0.60 };
        let path: Vec<DVec3> = (0..=22)
            .map(|i| {
                let q = line.at(start + (stop - start) * f64::from(i) / 22.0);
                v3(0.0, q.y, q.x)
            })
            .collect();
        let s = m.shape(crate::building_trim::tube(&path, r, 6), Stuff::Lead);
        let n = (f64::from(seams) * (a[1] - a[0]) / TAU).round() as u32 / every;
        for k in 0..n {
            m.stand(
                s,
                at,
                a[0] + (a[1] - a[0]) * (f64::from(k) + 0.5) / f64::from(n.max(1)),
            );
        }
    }
}

/// Finial: gilt bulbs on a stem and a crescent, `h` high.
pub fn finial(m: &mut BuildingModel, at: DVec3, h: f64, yaw: f64) {
    let bulb = |y: f64, r: f64, tall: f64| -> Vec<DVec2> {
        (0..=8)
            .map(|i| {
                let t = PI * f64::from(i) / 8.0;
                v2((r * t.sin()).max(0.035), y - tall * 0.5 * t.cos())
            })
            .collect()
    };
    let mut p = vec![v2(0.16, 0.0), v2(0.05, 0.08)];
    p.extend(bulb(0.20, 0.13, 0.22));
    p.extend(bulb(0.42, 0.095, 0.15));
    p.extend(bulb(0.58, 0.065, 0.11));
    p.push(v2(0.02, 0.72));
    let p: Vec<DVec2> = p
        .iter()
        .map(|q| v2((q.x * 0.7).max(0.012), q.y) * h)
        .collect();
    let s = turned_shape(m, &p, 18, Stuff::Gilt);
    m.stand(s, at, 0.0);
    // the crescent opens upwards
    let (r, c, w) = (0.145 * h, 0.855 * h, 0.35);
    let arc = |r: f64, y: f64, a: f64, b: f64| {
        (0..=16).map(move |i| {
            let t = a + (b - a) * f64::from(i) / 16.0;
            v2(r * t.sin(), y - r * t.cos())
        })
    };
    let open = 2.55;
    let mut o: Vec<DVec2> = arc(r, c, -open, open).collect();
    let (ri, up) = (r * 0.80, r * w * 0.55);
    // both arcs end in the same two points
    let tip = o[16];
    let end = (tip.x / ri).clamp(-1.0, 1.0).asin();
    let mut inner: Vec<DVec2> = arc(ri, c + up, PI - end, -(PI - end)).collect();
    let k = inner.len();
    inner[0] = tip;
    inner[k - 1] = o[0];
    o.extend(inner[1..k - 1].iter());
    let f = Face::wall(at, v3(yaw.sin(), 0.0, yaw.cos()));
    let t = 0.018 * h;
    f.put(m, pierced(&o, &[], -t, t, DVec2::ZERO), Stuff::Gilt);
}

/// Column with a moulded base, bronze collars and a muqarnas capital that turns the round shaft
/// into a square block. `h` counts from the floor to the top of the block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColumnSpec {
    pub h: f64,
    /// Radius of the shaft at the foot.
    pub r: f64,
    /// Half width of the block on top.
    pub block: f64,
    /// Colour set of the shaft, for [`Stuff::Granite`]: 1 grey, 2 porphyry, 3 green, 4 white.
    pub tint: f32,
}

/// Builds the column as a model of its own at the origin, to be placed with
/// [`Copies`].
pub fn column(m: &mut BuildingModel, s: &ColumnSpec) {
    let (r, h) = (s.r, s.h);
    let base = r * 1.1;
    let cap = s.block * 1.75;
    let ring = |c: DVec2, r: f64, k: usize| -> Vec<DVec2> {
        (0..=k)
            .map(|i| {
                let t = -PI * 0.5 + PI * i as f64 / k as f64;
                c + v2(t.cos(), t.sin()) * r
            })
            .collect()
    };
    let b = r * 1.45;
    m.block(v3(-b, 0.0, -b), v3(b, base * 0.32, b), 0.02, Stuff::Marble);
    let mut p = vec![v2(0.0, base * 0.32), v2(r * 1.25, base * 0.32)];
    p.extend(ring(v2(r * 1.22, base * 0.46), base * 0.13, 6));
    p.push(v2(r * 1.12, base * 0.64));
    p.extend(ring(v2(r * 1.12, base * 0.74), base * 0.08, 5));
    p.push(v2(r * 1.03, base * 0.86));
    p.push(v2(r * 1.03, base));
    let q = turned_shape(m, &p, 36, Stuff::Marble);
    m.stand(q, DVec3::ZERO, 0.0);
    let collar = |y: f64, r: f64| -> Vec<DVec2> {
        let mut p = vec![v2(r, y)];
        p.extend(ring(v2(r + 0.012, y + 0.05), 0.05, 6));
        p.push(v2(r, y + 0.1));
        p
    };
    let top = h - cap;
    let shaft: Vec<DVec2> = (0..=6)
        .map(|i| {
            let t = f64::from(i) / 6.0;
            v2(r * (1.0 - 0.13 * t * t), base + (top - base) * t)
        })
        .collect();
    let tint = std::mem::replace(&mut m.tint, s.tint);
    let q = turned_shape(m, &shaft, 36, Stuff::Granite);
    m.stand(q, DVec3::ZERO, 0.0);
    m.tint = tint;
    for (y, r) in [(base - 0.03, r), (top - 0.09, r * 0.87)] {
        let q = turned_shape(m, &collar(y, r), 30, Stuff::Bronze);
        m.stand(q, DVec3::ZERO, 0.0);
    }
    // capital: three tiers whose plan goes from a circle to a square
    let shape = cell_shape(m, Stuff::Marble);
    let (n, tiers, rows) = (16u32, 3u32, cap * 0.80);
    let edge = |k: u32, a: f64| {
        let t = f64::from(k) / f64::from(tiers);
        let (x, z) = (a.sin(), a.cos());
        let sq = 1.0 / x.abs().max(z.abs());
        let round = r * 0.87;
        let q = round + (s.block - round) * t.powf(1.1);
        v3(x, 0.0, z) * q * (1.0 + (sq - 1.0) * t)
    };
    for k in 0..tiers {
        let shift = if k % 2 == 1 { 0.5 } else { 0.0 };
        for i in 0..n {
            let a = |d: f64| TAU * (f64::from(i) + d + shift) / f64::from(n);
            let y = DVec3::Y * (top + rows * f64::from(k) / f64::from(tiers));
            let (p, q) = (edge(k + 1, a(0.0)), edge(k + 1, a(1.0)));
            let back = edge(k + 1, a(0.5)).length() - edge(k, a(0.5)).length();
            set_cell(m, shape, p + y, q + y, rows / f64::from(tiers), back + 0.05);
        }
    }
    let core = [
        v2(r * 0.87, top),
        v2(s.block * 0.78, top + rows * 0.95),
        v2(0.0, top + rows),
    ];
    let q = turned_shape(m, &core, 16, Stuff::Marble);
    m.stand(q, DVec3::ZERO, 0.0);
    let k = s.block;
    m.block(v3(-k, top + rows, -k), v3(k, h, k), 0.015, Stuff::Marble);
}

/// A group of pieces that is placed many times while its shapes are stored once.
#[derive(Clone, Debug)]
pub struct Copies {
    base: Option<u32>,
    part: BuildingModel,
}

impl Copies {
    pub fn new(build: impl FnOnce(&mut BuildingModel)) -> Self {
        let mut part = BuildingModel {
            bears: true,
            ..Default::default()
        };
        build(&mut part);
        Self { base: None, part }
    }
    /// Places the group turned about the vertical.
    pub fn put(&mut self, m: &mut BuildingModel, at: DVec3, yaw: f64) {
        self.set(m, at, DMat3::from_rotation_y(yaw));
    }
    pub fn on(&mut self, m: &mut BuildingModel, f: &Face) {
        self.set(m, f.at, f.turn());
    }
    fn set(&mut self, m: &mut BuildingModel, at: DVec3, turn: DMat3) {
        let base = *self.base.get_or_insert_with(|| {
            m.shapes.extend_from_slice(&self.part.shapes);
            (m.shapes.len() - self.part.shapes.len()) as u32
        });
        let tint = m.tint;
        let bears = m.bears;
        for p in &self.part.pieces {
            let c = [0, 1, 2, 3].map(|k| DVec3::from([0, 1, 2].map(|r| f64::from(p.m[r][k]))));
            m.tint = p.tint;
            m.bears = p.bears;
            let own = turn * DMat3::from_cols(c[0], c[1], c[2]);
            m.place(base + p.shape, at + turn * c[3], own, DVec3::ONE);
        }
        m.tint = tint;
        m.bears = bears;
    }
}

/// Carved slab of six-pointed stars and hexagons, `w` by `h`, for balustrades and window grilles.
/// `cell` is the distance between two stars.
pub fn lattice(w: f64, h: f64, cell: f64, rim: f64, thick: f64) -> PieceMesh {
    let star = |c: DVec2, r: f64| -> Vec<DVec2> {
        (0..12)
            .map(|i| {
                let a = TAU * (f64::from(i) + 0.0) / 12.0 + PI / 6.0;
                c + v2(a.cos(), a.sin()) * if i % 2 == 0 { r } else { r * 0.60 }
            })
            .collect()
    };
    let (iw, ih) = (w - 2.0 * rim, h - 2.0 * rim);
    let nx = (iw / cell).round().max(1.0);
    let dy = cell * 0.866;
    let ny = (ih / dy).round().max(1.0);
    let (cx, cy) = (iw / nx, ih / ny);
    let r = cx.min(cy / 0.866) * 0.5;
    let mut holes = Vec::new();
    for j in 0..ny as i32 {
        let odd = j % 2 == 1;
        for i in 0..nx as i32 - i32::from(odd) {
            let x = rim + cx * (f64::from(i) + if odd { 1.0 } else { 0.5 }) - w * 0.5;
            let c = v2(x, rim + cy * (f64::from(j) + 0.5));
            holes.push(star(c, r * 0.90));
        }
    }
    let o = rect(v2(-w * 0.5, 0.0), v2(w * 0.5, h));
    let mut m = pierced(&o, &holes, -thick * 0.5, thick * 0.5, DVec2::ZERO);
    // a raised frame on both sides
    let path = rect(v2(-w * 0.5, 0.0), v2(w * 0.5, h));
    let back: Vec<DVec2> = path.iter().rev().copied().collect();
    let prof = [
        v2(0.0, 0.0),
        v2(0.0, 0.02),
        v2(-rim * 0.55, 0.02),
        v2(-rim * 0.75, 0.0),
    ];
    let mut front = moulding(&path, &prof, true);
    let flip: Vec<DVec2> = back;
    let mut rear = moulding(&flip, &prof, true);
    for v in &mut front.vertices {
        v.pos[2] += (thick * 0.5) as f32;
    }
    for v in &mut rear.vertices {
        v.pos[2] = -v.pos[2] - (thick * 0.5) as f32;
        v.normal[2] = -v.normal[2];
    }
    for t in rear.indices.as_chunks_mut::<3>().0 {
        t.swap(1, 2);
    }
    join(&mut m, &front);
    join(&mut m, &rear);
    m
}

/// Wedge stones of an arch on a face, alternating between two kinds. `z` runs from back to front.
pub fn voussoirs(
    m: &mut BuildingModel,
    f: &Face,
    span: f64,
    spring: f64,
    head: Head,
    depth: f64,
    z: [f64; 2],
    stones: u32,
    kinds: [(Stuff, f32); 2],
) {
    let n = (stones | 1) as usize;
    let sub = 3;
    let line = head.line(span, spring, 240);
    let mut run = vec![0.0];
    for w in line.windows(2) {
        run.push(run[run.len() - 1] + w[0].distance(w[1]));
    }
    let total = run[run.len() - 1];
    let at = |s: f64| {
        let i = run.partition_point(|r| *r < s).clamp(1, line.len() - 1);
        let t = (s - run[i - 1]) / (run[i] - run[i - 1]).max(1e-9);
        let p = line[i - 1].lerp(line[i], t);
        let d =
            (line[(i + 2).min(line.len() - 1)] - line[i.saturating_sub(3)]).normalize_or(DVec2::X);
        (p, v2(d.y, -d.x))
    };
    let tint = m.tint;
    for k in 0..n {
        let g = 0.002;
        let s = |j: usize| {
            let a = total * k as f64 / n as f64 + g;
            let b = total * (k + 1) as f64 / n as f64 - g;
            a + (b - a) * j as f64 / sub as f64
        };
        let mut o: Vec<DVec2> = (0..=sub).map(|j| at(s(j)).0).collect();
        o.extend((0..=sub).rev().map(|j| {
            let (p, q) = at(s(j));
            p + q * depth
        }));
        let (stuff, t) = kinds[k % 2];
        m.tint = t;
        let mid = o.iter().copied().sum::<DVec2>() / o.len() as f64;
        f.put(m, pierced(&o, &[], z[0], z[1], mid), stuff);
    }
    m.tint = tint;
}

/// Stalk, glass bowl and flame of the small oil lamps that hang from chandeliers.
pub fn lamp(m: &mut BuildingModel) {
    let bowl = [
        v2(0.0, 0.0),
        v2(0.03, 0.005),
        v2(0.055, 0.05),
        v2(0.075, 0.12),
        v2(0.085, 0.17),
    ];
    let s = turned_shape(m, &bowl, 12, Stuff::StainedGlass);
    let tint = std::mem::replace(&mut m.tint, 9.0);
    m.stand(s, DVec3::ZERO, 0.0);
    m.tint = tint;
    let ring = [
        v2(0.082, 0.165),
        v2(0.092, 0.17),
        v2(0.088, 0.185),
        v2(0.080, 0.18),
    ];
    let s = turned_shape(m, &ring, 12, Stuff::Bronze);
    m.stand(s, DVec3::ZERO, 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mosque_arches_meet_their_rise() {
        for head in [
            Head::OTTOMAN,
            Head::SAFAVID,
            Head::Pointed(1.0),
            Head::Persian(1.3),
        ] {
            let l = head.line(6.0, 4.0, 40);
            let top = l.iter().map(|p| p.y).fold(0.0, f64::max);
            assert!((top - 4.0 - head.rise(6.0)).abs() < 1e-6, "{head:?} {top}");
            assert!((l[0].x - 3.0).abs() < 1e-6 && (l[l.len() - 1].x + 3.0).abs() < 1e-6);
            assert!(l.windows(2).all(|w| w[0].x >= w[1].x - 1e-9), "{head:?}");
            assert!(head.half_at(head.rise(2.0) * 0.999) < 0.12, "{head:?}");
        }
    }

    #[test]
    fn mosque_dome_lines_rise_steadily() {
        for d in [
            DomeLine::Round {
                r: 13.0,
                rise: 12.5,
            },
            DomeLine::Bulb {
                r: 14.0,
                foot: 13.0,
                rise: 24.0,
            },
        ] {
            let p: Vec<_> = (0..=100).map(|i| d.at(f64::from(i) / 100.0)).collect();
            assert!(p.windows(2).all(|w| w[1].y > w[0].y), "{d:?}");
            assert!(p.windows(2).all(|w| w[0].distance(w[1]) < 1.4), "{d:?}");
            assert!(
                p[100].x < 0.05 && (p[100].y - d.height()).abs() < 1e-6,
                "{d:?} {}",
                p[100]
            );
        }
    }

    #[test]
    fn mosque_surfaces_look_outward() {
        let l = DomeLine::Round { r: 5.0, rise: 5.0 };
        for (inside, sign) in [(false, 1.0), (true, -1.0)] {
            let s = shell(&l, [0.0, 1.0], 0.0, 8, inside, [6, 12]);
            for v in &s.vertices {
                let (p, n) = (
                    DVec3::from(v.pos.map(f64::from)),
                    DVec3::from(v.normal.map(f64::from)),
                );
                assert!(p.normalize().dot(n) * sign > 0.9, "{p} {n}");
            }
        }
        let f = Face::wall(v3(1.0, 2.0, 3.0), DVec3::X);
        assert!(f.out().distance(DVec3::X) < 1e-9);
        assert!(
            Face::floor(DVec3::ZERO, DVec3::NEG_Z)
                .out()
                .distance(DVec3::Y)
                < 1e-9
        );
        let b = moulding(&[v2(0.0, 0.0), v2(4.0, 0.0)], &band(0.5, 0.1), false);
        let top = b
            .vertices
            .iter()
            .filter(|v| v.pos[2] > 0.099)
            .collect::<Vec<_>>();
        assert!(!top.is_empty() && top.iter().any(|v| v.normal[2] > 0.9));
    }

    #[test]
    fn muqarnas_fills_a_niche_and_stays_behind_the_arch() {
        let mut m = BuildingModel::default();
        let s = HalfVault {
            span: 6.0,
            deep: 3.0,
            head: Head::SAFAVID,
            tiers: 7,
            cells: 17,
            tint: glaze::CELL,
            stuff: Stuff::GlazedTile,
        };
        half_vault(&mut m, &Face::wall(DVec3::ZERO, DVec3::Z), &s);
        assert!(m.pieces.len() > 50, "{}", m.pieces.len());
        let (lo, hi) = m.bounds().unwrap();
        assert!(
            lo.y > -1e-3 && hi.y < 3.6 && lo.z > -3.6 && hi.z < 0.25,
            "{lo} {hi}"
        );
    }
}

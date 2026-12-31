// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The things a forest floor is made of, as real meshes: moss tufts shoot by shoot, curled
//! leaves, clods, stones, twigs and roots. All grown from a seed; nothing is loaded.
//! Plain vertices and indices, so any renderer can draw them many times over
//! ([`crate::scatter`] says where).
use foreplay_lattice::util::{Rng, V3, clamp, fbm3, lerp, smooth, v3, vn2, vn3};
use foreplay_quarry::{GroundGrid, Lithology, NO_ROCK, StoneSpec, quarry};
use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

/// One corner of a mesh. `uv`: along and across a leaf, twig or shoot. `aux`: how far out on a
/// moss shoot it sits (0 foot .. 1 tip), 1 on a leaf stalk, how deep in a crease on a clod.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "render", derive(bytemuck::Pod, bytemuck::Zeroable))]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
    pub aux: f32,
}

#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub v: Vec<Vertex>,
    pub i: Vec<u32>,
}

/// What a piece is made of: which look the shader gives it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Kind {
    Ground = 0,
    Clod = 1,
    Leaf = 2,
    Moss = 3,
    Twig = 4,
    Root = 5,
    Stone = 6,
    Green = 7,
    /// Hands and tools; the piece's `a` says of what: 0 steel, 1 ash wood, 2 skin.
    Gear = 8,
}

/// One shape at several levels of detail, finest first.
#[derive(Clone, Debug)]
pub struct Prototype {
    pub kind: Kind,
    /// Thin sheets are seen from both sides.
    pub two_sided: bool,
    /// Largest distance of a vertex from the origin.
    pub reach: f32,
    pub lods: Vec<Mesh>,
}

impl Prototype {
    fn new(kind: Kind, lods: Vec<Mesh>) -> Prototype {
        let reach = lods[0].v.iter().fold(0.0f32, |m, v| m.max(p(v.pos).len()));
        Prototype {
            kind,
            two_sided: matches!(kind, Kind::Leaf | Kind::Moss | Kind::Green),
            reach,
            lods,
        }
    }
}

fn p(a: [f32; 3]) -> V3 {
    v3(a[0], a[1], a[2])
}
fn a(v: V3) -> [f32; 3] {
    [v.x, v.y, v.z]
}

impl Mesh {
    fn vert(&mut self, pos: V3, normal: V3, uv: [f32; 2], aux: f32) -> u32 {
        self.v.push(Vertex {
            pos: a(pos),
            normal: a(normal),
            uv,
            aux,
        });
        self.v.len() as u32 - 1
    }
    fn tri(&mut self, x: u32, y: u32, z: u32) {
        self.i.extend_from_slice(&[x, y, z]);
    }
    pub fn triangles(&self) -> usize {
        self.i.len() / 3
    }
    /// Smooth normals, each face weighted by its area.
    pub fn smooth_normals(&mut self) {
        let mut n = vec![V3::default(); self.v.len()];
        for t in self.i.chunks_exact(3) {
            let (q0, q1, q2) = (
                p(self.v[t[0] as usize].pos),
                p(self.v[t[1] as usize].pos),
                p(self.v[t[2] as usize].pos),
            );
            let f = (q1 - q0).cross(q2 - q0);
            for &k in t {
                n[k as usize] += f;
            }
        }
        for (v, n) in self.v.iter_mut().zip(n) {
            v.normal = a(n.norm());
        }
    }
    fn append(&mut self, o: &Mesh) {
        let base = self.v.len() as u32;
        self.v.extend_from_slice(&o.v);
        self.i.extend(o.i.iter().map(|k| k + base));
    }
}

/// A sphere of `20 * 4^level` even triangles.
fn ball(level: u32) -> (Vec<V3>, Vec<u32>) {
    let g = (1.0 + 5.0f32.sqrt()) * 0.5;
    let mut v: Vec<V3> = [
        (-1.0, g, 0.0),
        (1.0, g, 0.0),
        (-1.0, -g, 0.0),
        (1.0, -g, 0.0),
        (0.0, -1.0, g),
        (0.0, 1.0, g),
        (0.0, -1.0, -g),
        (0.0, 1.0, -g),
        (g, 0.0, -1.0),
        (g, 0.0, 1.0),
        (-g, 0.0, -1.0),
        (-g, 0.0, 1.0),
    ]
    .iter()
    .map(|&(x, y, z)| v3(x, y, z).norm())
    .collect();
    let mut i: Vec<u32> = vec![
        0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7,
        1, 8, 3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9,
        8, 1,
    ];
    for _ in 0..level {
        let mut mid: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next = Vec::with_capacity(i.len() * 4);
        for t in i.chunks_exact(3) {
            let mut m = [0u32; 3];
            for e in 0..3 {
                let (x, y) = (t[e], t[(e + 1) % 3]);
                m[e] = *mid.entry((x.min(y), x.max(y))).or_insert_with(|| {
                    v.push((v[x as usize] + v[y as usize]).norm());
                    v.len() as u32 - 1
                });
            }
            next.extend_from_slice(&[
                t[0], m[0], m[2], t[1], m[1], m[0], t[2], m[2], m[1], m[0], m[1], m[2],
            ]);
        }
        i = next;
    }
    (v, i)
}

/// A clod: a subangular block broken out of the soil (a few flattish faces), its faces rough
/// with the crumbs it is made of. `crumb` 0 gives a clean ped, 1 a crumbly lump. Radius about 1.
pub fn clod(seed: u32, crumb: f32) -> Prototype {
    let mut r = Rng(seed.wrapping_mul(2654435761) | 1);
    let planes: [(V3, f32); 12] = std::array::from_fn(|_| {
        let n = r.dir();
        let h = 0.55 + 0.35 * r.f();
        (n, 1.0 / h)
    });
    let off = v3(r.f(), r.f(), r.f()) * 50.0;
    let squash = v3(1.15, 0.62 + 0.30 * r.f(), 0.75 + 0.35 * r.f());
    let shape = |d: V3| -> (V3, f32) {
        // how far out the nearest broken face is, corners worn round
        let mut inv = 0.0f32;
        for &(n, inv_h) in &planes {
            let proj = d.dot(n) * inv_h;
            if proj > 0.0 {
                inv += proj.powi(20);
            }
        }
        let mut rad = inv.powf(-1.0 / 20.0).min(1.18);
        let q = d * rad;
        let lump = fbm3(q * 1.9 + off, 2);
        // crumbs: rounded grains pushed out of the face, dark seams between them
        let g = 1.0 - vn3(q * 6.5 + off).abs() * 1.6;
        let g2 = 1.0 - vn3(q * 13.0 + off).abs() * 1.6;
        let grain = 0.055 * g + 0.045 * g2;
        // broken, pitted faces; the crumbliest lumps show their grains
        let pit = fbm3(q * 4.5 + off, 4);
        rad += 0.16 * lump + 0.15 * pit + crumb * (grain - 0.05);
        let seam = clamp(
            0.42 - 0.9 * pit - crumb * (0.25 * g + 0.2 * g2 - 0.15),
            0.0,
            1.0,
        );
        let q = d * rad;
        (v3(q.x * squash.x, q.y * squash.y, q.z * squash.z), seam)
    };
    let lods = [4u32, 3, 2, 1]
        .iter()
        .map(|&l| {
            let (v, i) = cached_ball(l);
            let mut m = Mesh {
                v: Vec::with_capacity(v.len()),
                i: i.to_vec(),
            };
            for &d in v {
                let (q, seam) = shape(d);
                m.vert(q, d, [d.x, d.z], seam);
            }
            m.smooth_normals();
            m
        })
        .collect();
    Prototype::new(Kind::Clod, lods)
}

fn cached_ball(level: u32) -> &'static (Vec<V3>, Vec<u32>) {
    use std::sync::OnceLock;
    static B1: OnceLock<(Vec<V3>, Vec<u32>)> = OnceLock::new();
    static B2: OnceLock<(Vec<V3>, Vec<u32>)> = OnceLock::new();
    static B3: OnceLock<(Vec<V3>, Vec<u32>)> = OnceLock::new();
    static B4: OnceLock<(Vec<V3>, Vec<u32>)> = OnceLock::new();
    match level {
        1 => B1.get_or_init(|| ball(1)),
        2 => B2.get_or_init(|| ball(2)),
        3 => B3.get_or_init(|| ball(3)),
        _ => B4.get_or_init(|| ball(4)),
    }
}

/// How a field stone fills its place: its real top, so moss and leaves lie on the rock itself.
#[derive(Clone, Debug)]
pub struct Seat {
    /// Height of the stone over its own origin, [`foreplay_quarry::NO_ROCK`] beside it.
    pub top: GroundGrid,
    /// Its highest point.
    pub rise: f32,
}

/// A RockForge rock brought to unit radius along the ground; its origin is at its foot.
/// `cm` is its usual size, which sets how coarse the rock's own marks are on it. The number of
/// the rock kind is packed into `uv.x`, whole part.
fn rock(kind: Lithology, seed: u32, cm: [f32; 3], wear: f32, cells: u32) -> (Prototype, Seat) {
    let mut spec = StoneSpec::new(
        kind,
        (cm[0] * 0.01, cm[1] * 0.01, cm[2] * 0.01).into(),
        u64::from(seed),
    );
    spec.wear = wear;
    spec.buried = 0.04;
    spec.cells = cells;
    spec.relief = 1.2;
    let r = quarry(&spec).expect("the sizes above are in range");
    let wide = r.lods[0]
        .vertices
        .iter()
        .fold(1e-6f32, |m, v| m.max(v.pos[0].abs()).max(v.pos[2].abs()));
    let k = 1.0 / wide;
    let lods = r
        .lods
        .iter()
        .take(4)
        .map(|l| Mesh {
            v: l.vertices
                .iter()
                .map(|v| Vertex {
                    pos: v.pos.map(|a| a * k),
                    normal: v.normal,
                    uv: [kind as u32 as f32 + v.uv[0].min(0.99), v.uv[1]],
                    aux: v.aux,
                })
                .collect(),
            i: l.indices.clone(),
        })
        .collect();
    let mut top = r.top;
    top.cell *= k;
    top.origin_xz = top.origin_xz.map(|a| a * k);
    let mut rise = 0.0f32;
    for h in &mut top.values {
        if *h > NO_ROCK {
            *h *= k;
            rise = rise.max(*h);
        }
    }
    (Prototype::new(Kind::Stone, lods), Seat { top, rise })
}

/// The stones of one wood come from the same few hills. The two granites are old round boulders;
/// the rest are slabs and blocks.
pub(crate) const ROUND: [u32; 2] = [0, 3];
fn field_stone(k: u32, seed: u32) -> (Prototype, Seat) {
    let (kind, cm, wear) = match k % 5 {
        0 => (Lithology::Granite, [40.0, 31.0, 36.0], 0.84),
        1 => (Lithology::Gneiss, [42.0, 22.0, 31.0], 0.40),
        2 => (Lithology::Sandstone, [38.0, 23.0, 34.0], 0.35),
        3 => (Lithology::Granite, [40.0, 33.0, 34.0], 0.78),
        _ => (Lithology::Limestone, [40.0, 25.0, 32.0], 0.55),
    };
    // the round ones are the largest and seen closest
    let cells = if ROUND.contains(&(k % 5)) { 128 } else { 112 };
    rock(kind, seed, cm, wear, cells)
}

/// A small stone, turned over many times: any side may be up, so its origin is its middle.
fn pebble(k: u32, seed: u32) -> Prototype {
    let (kind, wear, cm) = match k % 5 {
        0 => (Lithology::Granite, 0.60, [3.0, 1.5, 2.3]),
        1 => (Lithology::Sandstone, 0.45, [3.0, 1.2, 2.0]),
        2 => (Lithology::Slate, 0.35, [3.0, 0.8, 1.9]),
        3 => (Lithology::Limestone, 0.65, [3.0, 1.7, 2.0]),
        _ => (Lithology::Gneiss, 0.50, [3.0, 1.3, 2.4]),
    };
    let (mut p, _) = rock(kind, seed, cm, wear, 48);
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    for v in &p.lods[0].v {
        lo = lo.min(v.pos[1]);
        hi = hi.max(v.pos[1]);
    }
    for l in &mut p.lods {
        for v in &mut l.v {
            v.pos[1] -= 0.5 * (lo + hi);
        }
    }
    Prototype::new(Kind::Stone, p.lods)
}

/// Kinds of broad leaf that make the litter here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafKind {
    Beech,
    Oak,
    Birch,
    Maple,
}

/// Half width of the blade at `t` (0 stalk .. 1 tip), as a share of the leaf's length.
fn half_width(kind: LeafKind, t: f32, side: f32, seed: f32) -> f32 {
    let s = (PI * t).sin().max(0.0);
    match kind {
        LeafKind::Beech => {
            let w = 0.30 * s.powf(0.80) * (1.12 - 0.35 * t);
            w * (1.0 + 0.035 * (t * 46.0 + side * 1.7).sin())
        }
        LeafKind::Oak => {
            // round lobes, deeper toward the middle, narrow at the stalk
            let env = 0.30 * s.powf(0.6) * smooth(-0.15, 0.62, t);
            let lobes = 0.5 + 0.5 * (t * 27.0 + side * 0.9 + seed).cos();
            env * (0.52 + 0.55 * lobes.powf(0.7))
        }
        LeafKind::Birch => {
            let w = 0.37 * smooth(0.0, 0.16, t) * (1.0 - t).max(0.0).powf(0.85) * 1.15;
            let tooth = (t * 21.0 + side * 0.4).fract();
            w * (0.93 + 0.12 * tooth)
        }
        LeafKind::Maple => {
            // three to five pointed lobes folded into one outline
            let env = 0.44 * smooth(0.0, 0.10, t) * (1.0 - t).max(0.0).powf(0.55);
            let k = (t * 2.7 + 0.12).fract();
            env * (0.45 + 0.75 * (1.0 - (2.0 * k - 1.0).abs()).powf(1.3))
        }
    }
}

/// A fallen leaf of length 1 along x, lying in x-z with its upper face up, dried into shape:
/// folded along the midrib, curled along its length, buckled between the side veins.
/// `dry` 0 lies nearly flat (old, wet, pressed), 1 is a crisp curl.
pub fn leaf(kind: LeafKind, seed: u32, dry: f32) -> Prototype {
    let mut r = Rng(seed.wrapping_mul(3266489917) | 1);
    let phase = r.f() * 6.0;
    let fold = (0.10 + 0.45 * r.f()) * dry;
    let bend = (0.5 + 1.3 * r.f()) * dry * if r.f() < 0.3 { -1.0 } else { 1.0 };
    let cup = [r.s() * 1.3 * dry + 0.5 * dry, r.s() * 1.3 * dry + 0.5 * dry];
    let twist = r.s() * 0.7 * dry;
    let crumple = 0.010 + 0.030 * dry;
    let tear = r.f() * 60.0;
    let place = |t: f32, w: f32| -> V3 {
        // w: -1 .. 1 across, already scaled by the outline
        let side = if w < 0.0 { 0usize } else { 1 };
        let aw = w.abs();
        // side veins run out and forward; the blade domes between them
        let vein = (t * 24.0 - aw * 9.0 + side as f32 * 1.4).sin();
        let mut y = fold * aw * 0.8
            + cup[side] * aw * aw * 1.2
            + 0.006 * vein * smooth(0.0, 0.08, aw)
            + crumple * fbm3(v3(t * 4.0 + tear, w * 5.0, phase), 3);
        let mut z = w * (1.0 - 0.35 * (fold + cup[side].abs() * aw).min(0.8));
        // twist about the midrib
        let tw = twist * (t - 0.5);
        let (s, c) = tw.sin_cos();
        let (y0, z0) = (y, z);
        y = y0 * c + z0 * s;
        z = z0 * c - y0 * s;
        // bend the whole length round a circle
        let b = if bend.abs() < 1e-3 { 1e-3 } else { bend };
        let ang = (t - 0.5) * b;
        let rad = 1.0 / b;
        v3((rad - y) * ang.sin(), rad - (rad - y) * ang.cos(), z)
    };
    let build = |nu: usize, nw: usize| -> Mesh {
        let mut m = Mesh::default();
        for i in 0..=nu {
            let t = i as f32 / nu as f32;
            let tt = t.clamp(0.004, 0.996);
            for j in 0..=nw {
                let s = j as f32 / nw as f32 * 2.0 - 1.0;
                let hw = half_width(kind, tt, s.signum(), phase);
                // nibbled, frayed margin
                let ragged = 1.0 - 0.10 * smooth(0.1, 0.6, vn2(t * 17.0 + tear, s.signum() * 3.0));
                let q = place(t, s * hw * ragged);
                m.vert(q, v3(0.0, 1.0, 0.0), [t, s], 0.0);
            }
        }
        let row = nw as u32 + 1;
        for i in 0..nu as u32 {
            for j in 0..nw as u32 {
                let k = i * row + j;
                m.tri(k, k + 1, k + row);
                m.tri(k + 1, k + row + 1, k + row);
            }
        }
        m.smooth_normals();
        // the stalk, a thin bent rod
        let foot = place(0.0, 0.0);
        let dir = (place(0.0, 0.0) - place(0.06, 0.0)).norm();
        let mut stalk = Mesh::default();
        let len = 0.16 + 0.10 * (phase * 7.0).fract();
        let sag = v3(0.0, 0.5 * (phase * 3.0).sin(), 0.35 * (phase * 5.0).cos());
        let pts: Vec<(V3, f32)> = (0..=4)
            .map(|i| {
                let s = i as f32 / 4.0;
                (
                    foot + dir * (s * len) + sag * (s * s * len),
                    0.009 + 0.004 * s,
                )
            })
            .collect();
        tube(&mut stalk, &pts, 4, 1.0);
        m.append(&stalk);
        m
    };
    Prototype::new(Kind::Leaf, vec![build(34, 12), build(16, 6), build(7, 2)])
}

/// A torn scrap of leaf, length about 1.
pub fn scrap(seed: u32) -> Prototype {
    let mut r = Rng(seed.wrapping_mul(668265263) | 1);
    let curl = r.s() * 1.2;
    let off = r.f() * 40.0;
    let mk = |n: usize| {
        let mut m = Mesh::default();
        let c = m.vert(V3::default(), v3(0.0, 1.0, 0.0), [0.5, 0.2], 0.0);
        for k in 0..n {
            let an = TAU * k as f32 / n as f32;
            let rr = 0.5 * (0.65 + 0.5 * vn2(an.cos() * 1.7 + off, an.sin() * 1.7));
            let (x, z) = (rr * an.cos(), rr * an.sin() * 0.7);
            let y = curl * x * x + 0.05 * vn2(x * 6.0 + off, z * 6.0);
            m.vert(
                v3(x, y, z),
                v3(0.0, 1.0, 0.0),
                [0.5 + x * 0.6, 0.2 + z * 0.8],
                0.0,
            );
        }
        for k in 0..n as u32 {
            m.tri(c, 1 + (k + 1) % n as u32, 1 + k);
        }
        m.smooth_normals();
        m
    };
    Prototype::new(Kind::Leaf, vec![mk(11), mk(6), mk(4)])
}

/// Sweep a tube of varying radius through points.
fn tube(m: &mut Mesh, pts: &[(V3, f32)], sides: usize, aux: f32) {
    let mut up = v3(0.13, 1.0, 0.21).norm();
    let base = m.v.len() as u32;
    let mut along = 0.0;
    for (i, &(q, rad)) in pts.iter().enumerate() {
        let d = if i + 1 < pts.len() {
            pts[i + 1].0 - q
        } else {
            q - pts[i - 1].0
        };
        if i > 0 {
            along += (q - pts[i - 1].0).len();
        }
        let d = d.norm();
        let x = up.cross(d).norm();
        let y = d.cross(x).norm();
        up = y;
        for k in 0..sides {
            let an = TAU * k as f32 / sides as f32;
            let n = x * an.cos() + y * an.sin();
            m.vert(q + n * rad, n, [along, k as f32 / sides as f32], aux);
        }
    }
    let s = sides as u32;
    for i in 0..pts.len() as u32 - 1 {
        for k in 0..s {
            let (k0, k1) = (base + i * s + k, base + i * s + (k + 1) % s);
            m.tri(k0, k1, k0 + s);
            m.tri(k1, k1 + s, k0 + s);
        }
    }
    // caps
    for (ring, flip) in [(0u32, true), (pts.len() as u32 - 1, false)] {
        for k in 1..s - 1 {
            let b = base + ring * s;
            if flip {
                m.tri(b, b + k + 1, b + k);
            } else {
                m.tri(b, b + k, b + k + 1);
            }
        }
    }
}

/// A dead twig, length 1 along x, bent at its buds, with a few side stubs.
pub fn twig(seed: u32) -> Prototype {
    let mut lods = Vec::new();
    for (sides, seg) in [(9usize, 26usize), (5, 12), (3, 6)] {
        let mut r = Rng(seed.wrapping_mul(374761393) | 1);
        let off = r.f() * 90.0;
        let thick = 0.012 + 0.010 * r.f();
        let line = |t: f32| {
            v3(
                t - 0.5,
                0.05 * fbm3(v3(t * 2.6, off, 0.0), 3) + 0.012 * vn2(t * 12.0, off),
                0.16 * fbm3(v3(t * 2.1, off, 9.0), 3) + 0.014 * vn2(t * 13.0, off + 4.0),
            )
        };
        let mut m = Mesh::default();
        let pts: Vec<_> = (0..=seg)
            .map(|i| {
                let t = i as f32 / seg as f32;
                let knot = 1.0 + 0.30 * smooth(0.55, 0.9, vn2(t * 14.0, off + 8.0));
                (line(t), thick * lerp(1.15, 0.45, t) * knot)
            })
            .collect();
        tube(&mut m, &pts, sides, 0.0);
        let stubs = 2 + (r.f() * 4.0) as usize;
        for _ in 0..stubs {
            let t = 0.2 + 0.7 * r.f();
            let d = (v3(0.8, 0.35 * r.s(), if r.f() < 0.5 { -1.0 } else { 1.0 })).norm();
            let l = 0.05 + 0.20 * r.f() * r.f();
            let o = line(t);
            let w = r.s();
            let pts: Vec<_> = (0..=5)
                .map(|i| {
                    let s = i as f32 / 5.0;
                    (
                        o + d * (s * l) + v3(0.3, 0.2 * w, 0.0) * (s * s * l),
                        thick * lerp(0.55, 0.22, s),
                    )
                })
                .collect();
            tube(&mut m, &pts, sides.min(6), 0.0);
        }
        lods.push(m);
    }
    Prototype::new(Kind::Twig, lods)
}

/// A living root with fine side roots, growing from the origin along +y, length about 1.
pub fn root(seed: u32, fine: bool) -> Prototype {
    let mut lods = Vec::new();
    for (sides, seg) in [(7usize, 22usize), (4, 11), (3, 6)] {
        let mut r = Rng(seed.wrapping_mul(2246822519) | 1);
        let off = r.f() * 90.0;
        let thick = if fine { 0.006 } else { 0.020 };
        let line = |t: f32, o: f32| {
            v3(
                0.30 * t * fbm3(v3(t * 2.5, o, 0.0), 3) + 0.02 * vn2(t * 9.0, o),
                t,
                0.30 * t * fbm3(v3(t * 2.5, o, 9.0), 3) + 0.02 * vn2(t * 9.0, o + 3.0),
            )
        };
        let mut m = Mesh::default();
        let pts: Vec<_> = (0..=seg)
            .map(|i| {
                let t = i as f32 / seg as f32;
                (line(t, off), thick * lerp(1.0, 0.15, t.powf(0.8)))
            })
            .collect();
        tube(&mut m, &pts, sides, 0.0);
        let hairs = if fine { 9 } else { 14 };
        for h in 0..hairs {
            let t = 0.08 + 0.85 * r.f();
            let o = line(t, off);
            let d = v3(r.s(), 0.5 * r.f(), r.s()).norm();
            let l = (0.10 + 0.25 * r.f()) * (1.1 - t);
            let hh = off + 7.0 * h as f32;
            let pts: Vec<_> = (0..=6)
                .map(|i| {
                    let s = i as f32 / 6.0;
                    let w = v3(
                        vn2(s * 4.0, hh),
                        vn2(s * 4.0, hh + 2.0),
                        vn2(s * 4.0, hh + 5.0),
                    );
                    (
                        o + d * (s * l) + w * (s * l * 0.5),
                        thick * lerp(0.35, 0.08, s),
                    )
                })
                .collect();
            tube(&mut m, &pts, 3, 0.0);
        }
        lods.push(m);
    }
    Prototype::new(Kind::Root, lods)
}

/// Growth forms of moss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MossKind {
    /// Upright shoots with a star of narrow leaves (Polytrichum, haircap).
    Star,
    /// Dense swept cushions of curved leaves (Dicranum, fork moss).
    Cushion,
    /// Flat branching fronds that arch over each other (Hypnum, Thuidium).
    Feather,
}

/// One narrow leaf: a blade creased along its middle, two triangles a half.
#[allow(clippy::too_many_arguments)]
fn blade(m: &mut Mesh, o: V3, d: V3, up: V3, l: f32, w: f32, droop: f32, t0: f32, t1: f32) {
    let x = d.cross(up).norm();
    let n = x.cross(d).norm();
    let mid = o + d * (0.45 * l) + n * (0.05 * l);
    let tip = o + d * l - up * (droop * l);
    let nn = (n + x * 0.0).norm();
    let k0 = m.vert(o, nn, [0.0, 0.0], t0);
    let k1 = m.vert(
        mid - x * w,
        (nn - x * 0.45).norm(),
        [0.5, -1.0],
        lerp(t0, t1, 0.5),
    );
    let k2 = m.vert(
        mid + x * w,
        (nn + x * 0.45).norm(),
        [0.5, 1.0],
        lerp(t0, t1, 0.5),
    );
    let k3 = m.vert(tip, nn, [1.0, 0.0], t1);
    m.tri(k0, k1, k2);
    m.tri(k1, k3, k2);
}

/// A tuft of moss shoots, about 1 high and `spread` in radius, standing on the origin.
pub fn moss(kind: MossKind, seed: u32) -> Prototype {
    let mut lods = Vec::new();
    // finest: every leaf; then every other shoot leaf made wider; then a handful of blades
    for lod in 0..3u32 {
        let mut r = Rng(seed.wrapping_mul(3266489917) ^ 0x5bd1e995 | 1);
        let mut m = Mesh::default();
        let (every, wide) = [(1u32, 1.0f32), (3, 2.1), (9, 4.2)][lod as usize];
        let shoots = match kind {
            MossKind::Star => 15,
            MossKind::Cushion => 26,
            MossKind::Feather => 9,
        };
        let mut count = 0u32;
        for s in 0..shoots {
            // even spread over the disc (a sunflower), jittered
            let rr = ((s as f32 + 0.5) / shoots as f32).sqrt() * 0.62;
            let an = s as f32 * 2.399963 + 0.5 * r.s();
            let foot = v3(rr * an.cos(), -0.08, rr * an.sin());
            let lean = v3(
                rr * an.cos() * 0.55 + 0.20 * r.s(),
                1.0,
                rr * an.sin() * 0.55 + 0.20 * r.s(),
            )
            .norm();
            let h = (0.72 + 0.42 * r.f()) * (1.0 - 0.25 * rr);
            match kind {
                MossKind::Star | MossKind::Cushion => {
                    let star = kind == MossKind::Star;
                    let bow = v3(r.s(), 0.0, r.s()) * if star { 0.10 } else { 0.28 };
                    let sweep = v3(0.8, 0.0, 0.35); // cushions comb one way
                    let leaves = if star { 38 } else { 26 };
                    for q in 0..leaves {
                        count += 1;
                        let f = (q as f32 + 0.5) / leaves as f32;
                        let an = q as f32 * 2.399963 + s as f32;
                        if !count.is_multiple_of(every) {
                            continue;
                        }
                        let f2 = f.powf(0.75);
                        let at = foot + lean * (h * f2) + bow * (f2 * f2);
                        let out = v3(an.cos(), 0.0, an.sin());
                        // low leaves stand out, the bud at the tip closes upward
                        let rise = if star {
                            lerp(0.35, 2.6, f * f * f)
                        } else {
                            lerp(0.5, 2.2, f * f)
                        };
                        let mut d = out + lean * rise;
                        if !star {
                            d += sweep * 0.7;
                        }
                        let l = if star { 0.34 } else { 0.36 }
                            * (0.75 + 0.5 * r.f())
                            * lerp(0.75, 1.0, (f * 6.0).min(1.0))
                            * lerp(1.0, 0.72, f * f);
                        let w = if star { 0.026 } else { 0.021 } * wide;
                        let droop = if star { 0.10 } else { 0.22 };
                        blade(
                            &mut m,
                            at,
                            d.norm(),
                            lean,
                            l,
                            w,
                            droop,
                            f * 0.8,
                            f * 0.8 + 0.2,
                        );
                    }
                }
                MossKind::Feather => {
                    // a frond arches out and lays its branches flat on both sides
                    let dir = v3(an.cos() + 0.5 * r.s(), 0.0, an.sin() + 0.5 * r.s()).norm();
                    let side = dir.cross(v3(0.0, 1.0, 0.0)).norm();
                    let l = 1.05 + 0.65 * r.f();
                    let arch = 0.62 + 0.30 * r.f();
                    let line = |f: f32| {
                        foot * 0.75
                            + dir * (l * (f - 0.25))
                            + v3(0.0, arch * (1.0 - (1.55 * f - 0.95).powi(2)), 0.0)
                    };
                    let pairs = 15;
                    for q in 0..pairs {
                        let f = (q as f32 + 0.6) / pairs as f32;
                        let o = line(f);
                        let fwd = (line(f + 0.03) - o).norm();
                        let nn = side.cross(fwd).norm();
                        let nn = if nn.y < 0.0 { nn * -1.0 } else { nn };
                        let bl = 0.46 * (PI * (0.12 + 0.86 * f)).sin().powf(0.8);
                        for sgn in [-1.0f32, 1.0] {
                            let bd = (side * sgn + fwd * 0.75 - nn * 0.25 * r.f()).norm();
                            // tiny leaves in two ranks along each branch
                            let nl = 6;
                            for e in 0..nl {
                                count += 1;
                                let g = (e as f32 + 0.3) / nl as f32;
                                if !count.is_multiple_of(every) {
                                    continue;
                                }
                                let at = o + bd * (bl * g) - nn * (0.10 * bl * g * g);
                                let zig = if e % 2 == 0 { 1.0 } else { -1.0 };
                                let d = (bd + fwd * (0.55 * zig) + nn * 0.35).norm();
                                blade(
                                    &mut m,
                                    at,
                                    d,
                                    nn,
                                    0.125 * lerp(1.0, 0.7, g) * wide.powf(0.35),
                                    0.030 * wide.powf(0.8),
                                    0.2,
                                    0.25 + 0.5 * f * g + 0.2 * f,
                                    0.45 + 0.5 * f * g + 0.2 * f,
                                );
                            }
                        }
                    }
                }
            }
        }
        lods.push(m);
    }
    Prototype::new(Kind::Moss, lods)
}

/// Wood sorrel: a thin stalk and three folded heart leaves. Height about 1.
pub fn sorrel(seed: u32) -> Prototype {
    let mut lods = Vec::new();
    for (nu, nw, sides) in [(9usize, 6usize, 6usize), (5, 4, 4), (3, 2, 3)] {
        let mut r = Rng(seed.wrapping_mul(2869860233) | 1);
        let lean = v3(r.s() * 0.35, 1.0, r.s() * 0.35);
        let mut m = Mesh::default();
        let stalk: Vec<_> = (0..=7)
            .map(|i| {
                let t = i as f32 / 7.0;
                (v3(lean.x * t * t, t, lean.z * t * t), lerp(0.022, 0.013, t))
            })
            .collect();
        tube(&mut m, &stalk, sides, 1.0);
        let hub = stalk[7].0;
        let turn = r.f() * TAU;
        let fold = 0.25 + 0.35 * r.f();
        let droop = 0.12 + 0.45 * r.f();
        let size = 0.42 + 0.12 * r.f();
        let mut l = Mesh::default();
        for k in 0..3 {
            let an = turn + TAU * k as f32 / 3.0 + 0.1 * r.s();
            let d = v3(an.cos(), 0.0, an.sin());
            let x = v3(-an.sin(), 0.0, an.cos());
            let base = l.v.len() as u32;
            for i in 0..=nu {
                let t = i as f32 / nu as f32;
                for j in 0..=nw {
                    let s = j as f32 / nw as f32 * 2.0 - 1.0;
                    // a heart: widest near the notched tip
                    let w = 0.60 * t.powf(0.75) * (1.0 - 0.10 * t);
                    let notch = 0.24 * smooth(0.6, 1.0, t) * (1.0 - s.abs()).powf(1.2);
                    let round = 0.20 * smooth(0.6, 1.0, t) * s.abs().powi(4);
                    let along = t - notch - round;
                    let y = fold * (s.abs() * w) - droop * along * along;
                    l.vert(
                        hub + d * (along * size) + x * (s * w * size) + v3(0.0, y * size, 0.0),
                        v3(0.0, 1.0, 0.0),
                        [t, s],
                        0.0,
                    );
                }
            }
            let row = nw as u32 + 1;
            for i in 0..nu as u32 {
                for j in 0..nw as u32 {
                    let k = base + i * row + j;
                    l.tri(k, k + row, k + 1);
                    l.tri(k + 1, k + row, k + row + 1);
                }
            }
        }
        l.smooth_normals();
        m.append(&l);
        lods.push(m);
    }
    Prototype::new(Kind::Green, lods)
}

/// Every shape the scatter uses, and where each family starts.
#[derive(Clone, Debug)]
pub struct Shapes {
    pub all: Vec<Prototype>,
    pub clods: std::ops::Range<u32>,
    /// Field stones, half sunk in the ground.
    pub stones: std::ops::Range<u32>,
    /// How each of the field stones sits, in the same order.
    pub seats: Vec<Seat>,
    pub pebbles: std::ops::Range<u32>,
    /// Crisp curled leaves on top of the litter.
    pub crisp: std::ops::Range<u32>,
    /// Older leaves, pressed flat.
    pub pressed: std::ops::Range<u32>,
    pub scraps: std::ops::Range<u32>,
    pub twigs: std::ops::Range<u32>,
    pub roots: std::ops::Range<u32>,
    pub rootlets: std::ops::Range<u32>,
    pub star: std::ops::Range<u32>,
    pub cushion: std::ops::Range<u32>,
    pub feather: std::ops::Range<u32>,
    pub sorrel: std::ops::Range<u32>,
}

impl Shapes {
    pub fn grow(seed: u32) -> Shapes {
        let leaf_kind = |k: u32| match k % 8 {
            0 | 1 | 4 | 6 => LeafKind::Beech,
            2 | 5 => LeafKind::Oak,
            3 => LeafKind::Birch,
            _ => LeafKind::Maple,
        };
        let mut v = Vec::new();
        let s = seed.wrapping_mul(977);
        // Cook rocks, pebbles, and procedural families in parallel across available cores.
        let (rocks, small, clods_v, crisp_v, pressed_v, scraps_v, twigs_v, roots_v, rootlets_v, star_v, cushion_v, feather_v, sorrel_v) =
            std::thread::scope(|t| {
                let rocks: Vec<_> = (0..5)
                    .map(|k| t.spawn(move || field_stone(k, s.wrapping_add(k * 11 + 3))))
                    .collect();
                let small: Vec<_> = (0..5)
                    .map(|k| t.spawn(move || pebble(k, s.wrapping_add(k * 11 + 4))))
                    .collect();
                let clods_j = t.spawn(move || {
                    (0..10)
                        .map(|k| clod(s + k * 7 + 1, (k % 3) as f32 * 0.5))
                        .collect::<Vec<_>>()
                });
                let crisp_j = t.spawn(move || {
                    (0..16)
                        .map(|k| {
                            leaf(
                                leaf_kind(k),
                                s + k * 13 + 5,
                                0.55 + 0.45 * (k % 3) as f32 * 0.5,
                            )
                        })
                        .collect::<Vec<_>>()
                });
                let pressed_j = t.spawn(move || {
                    (0..10)
                        .map(|k| leaf(leaf_kind(k), s + k * 17 + 7, 0.22))
                        .collect::<Vec<_>>()
                });
                let scraps_j = t.spawn(move || {
                    (0..6).map(|k| scrap(s + k * 19 + 9)).collect::<Vec<_>>()
                });
                let twigs_j = t.spawn(move || {
                    (0..7).map(|k| twig(s + k * 23 + 11)).collect::<Vec<_>>()
                });
                let roots_j = t.spawn(move || {
                    (0..5)
                        .map(|k| root(s + k * 29 + 13, false))
                        .collect::<Vec<_>>()
                });
                let rootlets_j = t.spawn(move || {
                    (0..5)
                        .map(|k| root(s + k * 31 + 15, true))
                        .collect::<Vec<_>>()
                });
                let star_j = t.spawn(move || {
                    (0..5)
                        .map(|k| moss(MossKind::Star, s + k * 37 + 17))
                        .collect::<Vec<_>>()
                });
                let cushion_j = t.spawn(move || {
                    (0..5)
                        .map(|k| moss(MossKind::Cushion, s + k * 41 + 19))
                        .collect::<Vec<_>>()
                });
                let feather_j = t.spawn(move || {
                    (0..5)
                        .map(|k| moss(MossKind::Feather, s + k * 43 + 21))
                        .collect::<Vec<_>>()
                });
                let sorrel_j = t.spawn(move || {
                    (0..4).map(|k| sorrel(s + k * 47 + 23)).collect::<Vec<_>>()
                });
                let done = "a shape cooks to the end";
                (
                    rocks.into_iter().map(|j| j.join().expect(done)).collect::<Vec<_>>(),
                    small.into_iter().map(|j| j.join().expect(done)).collect::<Vec<_>>(),
                    clods_j.join().expect(done),
                    crisp_j.join().expect(done),
                    pressed_j.join().expect(done),
                    scraps_j.join().expect(done),
                    twigs_j.join().expect(done),
                    roots_j.join().expect(done),
                    rootlets_j.join().expect(done),
                    star_j.join().expect(done),
                    cushion_j.join().expect(done),
                    feather_j.join().expect(done),
                    sorrel_j.join().expect(done),
                )
            });
        let (rocks, seats): (Vec<_>, Vec<_>) = rocks.into_iter().unzip();
        let mut push_all = |items: Vec<Prototype>| -> std::ops::Range<u32> {
            let start = v.len() as u32;
            v.extend(items);
            start..v.len() as u32
        };
        Shapes {
            clods: push_all(clods_v),
            stones: push_all(rocks),
            seats,
            pebbles: push_all(small),
            crisp: push_all(crisp_v),
            pressed: push_all(pressed_v),
            scraps: push_all(scraps_v),
            twigs: push_all(twigs_v),
            roots: push_all(roots_v),
            rootlets: push_all(rootlets_v),
            star: push_all(star_v),
            cushion: push_all(cushion_v),
            feather: push_all(feather_v),
            sorrel: push_all(sorrel_v),
            all: v,
        }
    }
}

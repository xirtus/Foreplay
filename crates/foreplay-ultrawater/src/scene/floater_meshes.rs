//! Port of `src/scene/floaterMeshes.js` (Ultra Water, MIT, (c) 2026 Humpalumps):
//! procedural crate, barrel and buoy meshes (non-indexed triangles with flat
//! positions / normals / linear colours) and the buoyancy template of every
//! floater kind (volume, density, probe samples). The jet ski comes from
//! [`crate::scene::jet_ski_mesh`]. Outputs are bit-identical to node
//! (`tests/jetski.rs`, fixtures from `tools/rec/jetski.mjs`).
//!
//! The `VITE_SKI_TRIAL` refinement experiment (`scripts/jet-ski-detail.mjs`) is
//! an offline A/B build option upstream and is not ported.

use crate::scene::jet_ski_mesh::build_jet_ski;
use crate::scene::js_math::{self, hypot2, hypot3, srgb_to_lin};
use std::f64::consts::PI;
use std::sync::OnceLock;

/// `FLOATER_KINDS`.
pub const FLOATER_KINDS: [FloaterKind; 4] = [FloaterKind::Crate, FloaterKind::Barrel, FloaterKind::Buoy, FloaterKind::JetSki];

/// A floater kind (`'crate' | 'barrel' | 'buoy' | 'jetski'`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FloaterKind {
    Crate,
    Barrel,
    Buoy,
    JetSki,
}

impl FloaterKind {
    /// Upstream string name.
    pub fn name(self) -> &'static str {
        match self {
            Self::Crate => "crate",
            Self::Barrel => "barrel",
            Self::Buoy => "buoy",
            Self::JetSki => "jetski",
        }
    }
}

/// Flat triangle soup `{ positions, normals, colors }` (+ the jet ski's part offsets).
#[derive(Clone, Debug, Default)]
pub struct FloaterMesh {
    pub positions: Vec<f32>,
    pub normals: Vec<f32>,
    pub colors: Vec<f32>,
    /// Jet ski only: first vertex of the rider / of the helmet.
    pub rider_vertex: usize,
    pub helmet_vertex: usize,
}

impl FloaterMesh {
    pub fn vertex_count(&self) -> usize {
        self.positions.len() / 3
    }
}

/// Builder output before the bounding box: mesh + material + buoyancy metadata.
#[derive(Clone, Debug)]
pub struct BuiltFloater {
    pub mesh: FloaterMesh,
    pub rough: f64,
    pub metal: f64,
    pub volume: f64,
    pub density: f64,
    pub samples: Vec<[f64; 3]>,
    pub cell_height: f64,
}

/// `getFloaterTemplate(kind)` result.
#[derive(Clone, Debug)]
pub struct FloaterTemplate {
    pub kind: FloaterKind,
    pub mesh: FloaterMesh,
    pub rough: f64,
    pub metal: f64,
    pub volume: f64,
    pub density: f64,
    pub samples: Vec<[f64; 3]>,
    pub cell_height: f64,
    pub size: [f64; 3],
    pub center: [f64; 3],
}

/// `col(hex, k)`.
pub(crate) fn col(hex: u32, k: f64) -> [f64; 3] {
    [
        srgb_to_lin(((hex >> 16) & 255) as f64 / 255.0) * k,
        srgb_to_lin(((hex >> 8) & 255) as f64 / 255.0) * k,
        srgb_to_lin((hex & 255) as f64 / 255.0) * k,
    ]
}

/// `rng(seed)`: mulberry32-style generator.
fn rng(seed: i32) -> impl FnMut() -> f64 {
    let mut seed = seed;
    move || {
        seed = seed.wrapping_add(0x6d2b79f5);
        let mut t = (seed ^ ((seed as u32) >> 15) as i32).wrapping_mul(1 | seed);
        t = t.wrapping_add((t ^ ((t as u32) >> 7) as i32).wrapping_mul(61 | t)) ^ t;
        ((t ^ ((t as u32) >> 14) as i32) as u32) as f64 / 4294967296.0
    }
}

/// One part: values are already rounded to f32 (Float32Array or merge).
#[derive(Clone, Debug, Default)]
struct Part {
    positions: Vec<f32>,
    normals: Vec<f32>,
    colors: Vec<f32>,
}

impl Part {
    fn push(&mut self, p: [f64; 3], n: [f64; 3], c: [f64; 3]) {
        self.positions.extend(p.map(|v| v as f32));
        self.normals.extend(n.map(|v| v as f32));
        self.colors.extend(c.map(|v| v as f32));
    }
}

/// `mergeParts(parts)`.
fn merge_parts(parts: Vec<Part>) -> FloaterMesh {
    let mut m = FloaterMesh::default();
    for p in parts {
        m.positions.extend(p.positions);
        m.normals.extend(p.normals);
        m.colors.extend(p.colors);
    }
    m
}

/// `translatePart(part, tx, ty, tz)` on a Float32Array part.
fn translate_part(mut part: Part, tx: f64, ty: f64, tz: f64) -> Part {
    for p in part.positions.chunks_exact_mut(3) {
        p[0] = (p[0] as f64 + tx) as f32;
        p[1] = (p[1] as f64 + ty) as f32;
        p[2] = (p[2] as f64 + tz) as f32;
    }
    part
}

/// `rotateZ90Part(part)`.
fn rotate_z90_part(mut part: Part) -> Part {
    for (p, n) in part.positions.chunks_exact_mut(3).zip(part.normals.chunks_exact_mut(3)) {
        let (x, y) = (p[0], p[1]);
        p[0] = -y;
        p[1] = x;
        let (nx, ny) = (n[0], n[1]);
        n[0] = -ny;
        n[1] = nx;
    }
    part
}

/// `makeBoxPart(w, h, d, cx, cy, cz, c)`.
fn make_box_part(w: f64, h: f64, d: f64, cx: f64, cy: f64, cz: f64, c: [f64; 3]) -> Part {
    let (hx, hy, hz) = (w * 0.5, h * 0.5, d * 0.5);
    let faces: [([f64; 3], [[f64; 3]; 4]); 6] = [
        ([1.0, 0.0, 0.0], [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]]),
        ([-1.0, 0.0, 0.0], [[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]]),
        ([0.0, 1.0, 0.0], [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]]),
        ([0.0, -1.0, 0.0], [[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]]),
        ([0.0, 0.0, 1.0], [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]]),
        ([0.0, 0.0, -1.0], [[hx, -hy, -hz], [-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz]]),
    ];
    let mut part = Part::default();
    for (n, q) in faces {
        for k in [0, 1, 2, 0, 2, 3] {
            let v = q[k];
            part.push([v[0] + cx, v[1] + cy, v[2] + cz], n, c);
        }
    }
    part
}

/// `makeLathePart(pts, segs, colorFn)`: surface of revolution around +Y.
fn make_lathe_part(pts: &[[f64; 2]], segs: usize, mut color_fn: impl FnMut(usize, usize, f64) -> [f64; 3]) -> Part {
    let m = pts.len();
    let mut grid_p = vec![0f32; (segs + 1) * m * 3];
    let mut grid_n = vec![0f32; (segs + 1) * m * 3];
    let truthy = |i: isize| -> Option<[f64; 2]> {
        if i < 0 || i as usize >= m {
            return None;
        }
        let p = pts[i as usize];
        if p[0] != 0.0 && !p[0].is_nan() { Some(p) } else { None }
    };
    let prof_n: Vec<[f64; 2]> = (0..m)
        .map(|i| {
            let prev = truthy(i as isize - 1).unwrap_or(pts[i]);
            let next = truthy(i as isize + 1).unwrap_or(pts[i]);
            let (dr, dy) = (next[0] - prev[0], next[1] - prev[1]);
            let mut len = hypot2(dr, dy);
            if len == 0.0 {
                len = 1.0;
            }
            [dy / len, -dr / len]
        })
        .collect();
    for s in 0..=segs {
        let phi = ((s % segs) as f64 / segs as f64) * PI * 2.0;
        let (sp, cp) = (js_math::sin(phi), js_math::cos(phi));
        for i in 0..m {
            let [r, y] = pts[i];
            let [nr, ny] = prof_n[i];
            let o = (s * m + i) * 3;
            grid_p[o] = (r * sp) as f32;
            grid_p[o + 1] = y as f32;
            grid_p[o + 2] = (r * cp) as f32;
            grid_n[o] = (nr * sp) as f32;
            grid_n[o + 1] = ny as f32;
            grid_n[o + 2] = (nr * cp) as f32;
        }
    }
    let mut part = Part::default();
    let mut push_v = |part: &mut Part, s: usize, i: usize, cap: f32| {
        let g = (s * m + i) * 3;
        part.positions.extend_from_slice(&grid_p[g..g + 3]);
        part.normals.push(if cap != 0.0 { 0.0 } else { grid_n[g] });
        part.normals.push(if cap != 0.0 { cap } else { grid_n[g + 1] });
        part.normals.push(if cap != 0.0 { 0.0 } else { grid_n[g + 2] });
        let c = color_fn(s % segs, i, pts[i][1]);
        part.colors.extend(c.map(|v| v as f32));
    };
    for s in 0..segs {
        for i in 0..m - 1 {
            let cap = if pts[i][0] == 0.0 { -1.0 } else if pts[i + 1][0] == 0.0 { 1.0 } else { 0.0 };
            if cap != -1.0 {
                push_v(&mut part, s, i, cap);
                push_v(&mut part, s + 1, i, cap);
                push_v(&mut part, s + 1, i + 1, cap);
            }
            if cap != 1.0 {
                push_v(&mut part, s, i, cap);
                push_v(&mut part, s + 1, i + 1, cap);
                push_v(&mut part, s, i + 1, cap);
            }
        }
    }
    part
}

/// `makeEndCapX(radius, segs, cx, sign)`: end-grain rim and split boards of a barrel head.
fn make_end_cap_x(radius: f64, segs: usize, cx: f64, sign: f64) -> Part {
    let mut part = Part::default();
    let ring: Vec<[f64; 2]> = (0..segs)
        .map(|j| {
            let a = j as f64 * 2.0 * PI / segs as f64;
            [radius * js_math::cos(a), radius * js_math::sin(a)]
        })
        .collect();
    let inner: Vec<[f64; 2]> = ring.iter().map(|&[y, z]| [0.89 * y, 0.89 * z]).collect();
    type V = (f64, f64, [f64; 3]);
    let triangle = |part: &mut Part, a: V, b: V, c: V, direction: f64| {
        let order = if sign == direction { [a, b, c] } else { [a, c, b] };
        for (y, z, color) in order {
            part.push([cx, y, z], [sign, 0.0, 0.0], color);
        }
    };
    let recess = col(0x432815, 1.0);
    for i in 0..segs {
        let j = (i + 1) % segs;
        let edge = col(0xba7a46, if i % 3 != 0 { 1.0 } else { 0.49 });
        triangle(&mut part, (ring[i][0], ring[i][1], edge), (ring[j][0], ring[j][1], edge), (inner[j][0], inner[j][1], recess), 1.0);
        triangle(&mut part, (ring[i][0], ring[i][1], edge), (inner[j][0], inner[j][1], recess), (inner[i][0], inner[i][1], recess), 1.0);
    }
    let half = segs / 2;
    for side in [-1.0, 1.0] {
        for i in 0..half {
            let board = ((i + 2) / 4) as f64;
            let tone = 1.01 + 0.18 * js_math::sin(2.4 * board + sign);
            let row = |j: usize| -> (V, V) {
                let [y, z] = inner[if side > 0.0 { j } else { (segs - j) % segs }];
                let grain = tone * if j % 4 == 2 { 0.32 } else { 1.08 + 0.1 * js_math::sin(j as f64 * 4.7) };
                ((y, z, col(0x946139, grain * 0.74)), (y, 0.0, col(0xad8052, grain)))
            };
            let (a, d) = row(i);
            let (b, c) = row(i + 1);
            if i + 1 < half {
                triangle(&mut part, a, b, c, side);
            }
            if i > 0 {
                triangle(&mut part, a, c, d, side);
            }
        }
    }
    part
}

/// `makeCylinderPart(rTop, rBot, h, segs, cx, cy, cz, c)`.
#[allow(clippy::too_many_arguments)]
fn make_cylinder_part(r_top: f64, r_bot: f64, h: f64, segs: usize, cx: f64, cy: f64, cz: f64, c: [f64; 3]) -> Part {
    let pts = [[0.0, -h * 0.5], [r_bot, -h * 0.5], [r_top, h * 0.5], [0.0, h * 0.5]];
    translate_part(make_lathe_part(&pts, segs, |_, _, _| c), cx, cy, cz)
}

/// `latheVolume(pts)`.
fn lathe_volume(pts: &[[f64; 2]]) -> f64 {
    let mut v = 0.0;
    for i in 1..pts.len() {
        let (a, b) = (pts[i - 1], pts[i]);
        v += PI * (b[1] - a[1]).abs() * (a[0] * a[0] + a[0] * b[0] + b[0] * b[0]) / 3.0;
    }
    v
}

/// `crateRail(axis, p, q, half, thickness, tone)`: one chamfered frame member.
fn crate_rail(axis: usize, p: f64, q: f64, half: f64, thickness: f64, tone: f64) -> Part {
    let mut part = Part::default();
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    let inside = half - thickness;
    let bevel = half - 0.012;
    let post = axis == 1;
    let span = if post { half } else { inside };
    let ring = [[inside, inside], [half, inside], [half, bevel], [bevel, half], [inside, half]];
    let xyz = |x: f64, y: f64, z: f64| {
        let mut a = [0.0; 3];
        a[axis] = p * q * x;
        a[u] = p * y;
        a[v] = q * z;
        a
    };
    let vertex = |part: &mut Part, side: f64, point: [f64; 2], normal: [f64; 3], gain: f64| {
        part.push(xyz(side * span, point[0], point[1]), normal, col(0x785534, tone * gain * (1.0 + 0.11 * side)));
    };
    for i in 0..ring.len() {
        let (a, b) = (ring[i], ring[(i + 1) % ring.len()]);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let len = hypot2(dx, dy);
        let n = xyz(0.0, dy / len, -dx / len);
        let brightness = [0.58, 1.0, 1.48, 0.94, 0.58][i];
        vertex(&mut part, -1.0, a, n, brightness);
        vertex(&mut part, -1.0, b, n, brightness);
        vertex(&mut part, 1.0, b, n, brightness);
        vertex(&mut part, -1.0, a, n, brightness);
        vertex(&mut part, 1.0, b, n, brightness);
        vertex(&mut part, 1.0, a, n, brightness);
    }
    if post {
        for side in [-1.0, 1.0] {
            let n = xyz(side, 0.0, 0.0);
            let mut i = 1;
            while i + 1 < ring.len() {
                vertex(&mut part, side, ring[0], n, 0.53);
                vertex(&mut part, side, ring[if side > 0.0 { i } else { i + 1 }], n, 0.85);
                vertex(&mut part, side, ring[if side > 0.0 { i + 1 } else { i }], n, 0.85);
                i += 1;
            }
        }
    }
    part
}

/// `crateFace(n, sign, width, rnd)`: bevelled boards, diagonal batten and fasteners.
fn crate_face(n: usize, sign: f64, width: f64, rnd: &mut impl FnMut() -> f64) -> Part {
    let mut part = Part::default();
    let (run, stack) = ((n + 1) % 3, (n + 2) % 3);
    let strip = |part: &mut Part, lo: f64, hi: f64, rake: f64, wood: u32, profile: &[[f64; 3]]| {
        for i in 1..profile.len() {
            let (a, b) = (profile[i - 1], profile[i]);
            let slope = (b[1] - a[1]) / (b[0] - a[0]);
            let length = hypot3(1.0, slope, slope * rake);
            let mut normal = [0.0; 3];
            normal[n] = sign / length;
            normal[run] = slope * rake / length;
            normal[stack] = -slope / length;
            let point = |part: &mut Part, u: f64, pv: [f64; 3]| {
                let [v, depth, gain] = pv;
                let mut p = [0.0; 3];
                p[n] = sign * depth;
                p[run] = u;
                p[stack] = v + rake * u;
                part.push(p, normal, col(wood, gain * (1.0 + 0.21 * u)));
            };
            let l = if sign > 0.0 { lo } else { hi };
            let r = if sign > 0.0 { hi } else { lo };
            point(part, l, a);
            point(part, r, a);
            point(part, r, b);
            point(part, l, a);
            point(part, r, b);
            point(part, l, b);
        }
    };
    let span = width / 2.0;
    let pitch = width / 5.0;
    for i in 0..5 {
        let v = pitch * (i as f64 - 2.0);
        let k = 0.77 + 0.45 * rnd();
        strip(&mut part, -span, span, 0.0, 0xa87b4b, &[
            [v - 0.5 * pitch, 0.417, 0.22],
            [v - 0.43 * pitch, 0.429, 1.08 * k],
            [v + 0.021 * js_math::sin((i * 7 + n) as f64), 0.429, 0.82 * k],
            [v + 0.43 * pitch, 0.429, k],
            [v + 0.5 * pitch, 0.417, 0.22],
        ]);
    }
    strip(&mut part, -span, span, 1.0, 0x90643f, &[
        [-0.054, 0.427, 0.24], [-0.048, 0.443, 0.65], [-0.039, 0.447, 1.22],
        [0.009, 0.447, 0.8], [0.04, 0.447, 1.09], [0.048, 0.443, 0.94], [0.054, 0.427, 0.38],
    ]);
    for u in [-0.28, 0.28] {
        strip(&mut part, u - 0.013, u + 0.013, 0.0, 0x392d25, &[[u - 0.013, 0.448, 1.35], [u + 0.013, 0.448, 0.62]]);
    }
    part
}

/// `buildCrate()`.
fn build_crate() -> BuiltFloater {
    let mut rnd = rng(11);
    let s = 0.9;
    let h = s / 2.0;
    let t = 0.09;
    let inner = s - 2.0 * t;
    let mut parts = vec![make_box_part(0.84, 0.84, 0.84, 0.0, 0.0, 0.0, col(0x2e2117, 1.0))];
    for a in 0..3 {
        for p in [-1.0, 1.0] {
            for q in [-1.0, 1.0] {
                let tone = 0.9 + 0.2 * rnd();
                parts.push(crate_rail(a, p, q, h, t, tone));
            }
        }
    }
    for n in 0..3 {
        for sgn in [-1.0, 1.0] {
            parts.push(crate_face(n, sgn, inner, &mut rnd));
        }
    }
    let q = s / 4.0;
    let mut samples = vec![];
    for x in [-q, q] {
        for y in [-q, q] {
            for z in [-q, q] {
                samples.push([x, y, z]);
            }
        }
    }
    BuiltFloater { mesh: merge_parts(parts), rough: 0.85, metal: 0.0, volume: s.powf(3.0), density: 550.0, samples, cell_height: s / 2.0 }
}

/// `buildBarrel()`.
fn build_barrel() -> BuiltFloater {
    const L: f64 = 0.95;
    const RM: f64 = 0.32;
    const RE: f64 = 0.27;
    const HOOP: f64 = 0.012;
    const SEG: usize = 48;
    let bands = [[-0.44, -0.375], [-0.22, -0.17], [-0.035, 0.035], [0.17, 0.22], [0.375, 0.44]];
    let in_hoop = |y: f64| bands.iter().any(|&[a, b]| y > a && y < b);
    let mut ys = vec![];
    let mut shell = vec![-L / 2.0, L / 2.0];
    for i in 0..=40 {
        ys.push(-L / 2.0 + (L * i as f64) / 40.0);
    }
    for [a, b] in bands {
        let edges = [a - 0.0015, a + 0.0015, b - 0.0015, b + 0.0015];
        ys.extend(edges);
        shell.extend(edges);
        shell.push((a + b) / 2.0);
    }
    let profile = |mut rows: Vec<f64>| -> Vec<[f64; 2]> {
        rows.sort_by(|a, b| a.partial_cmp(b).unwrap());
        rows.into_iter()
            .map(|y| {
                let r = (2.0 * y) / L;
                [RE + (RM - RE) * (1.0 - r * r) + if in_hoop(y) { HOOP } else { 0.0 }, y]
            })
            .collect()
    };
    let mut rnd = rng(5);
    let stave: Vec<f64> = (0..SEG / 3).map(|_| 0.79 + 0.42 * rnd()).collect();
    let body = rotate_z90_part(make_lathe_part(&profile(shell), SEG, |s, i, y| {
        let wear = 0.95 + 0.13 * js_math::sin(1.77 * s as f64 + y * 12.0);
        if in_hoop(y) {
            return col(if i % 5 == 3 { 0x222227 } else { 0x4d4641 }, wear);
        }
        let tone = stave[s / 3] * wear;
        col(if s % 3 == 0 { 0x52301c } else if s % 3 == 1 { 0x996039 } else { 0x80462a }, tone)
    }));
    let mut parts = vec![body];
    for sgn in [-1.0, 1.0] {
        parts.push(make_end_cap_x(RE, SEG, (sgn * L) / 2.0, sgn));
    }
    let mut samples = vec![];
    for x in [-3.0 * L / 8.0, -L / 8.0, L / 8.0, 3.0 * L / 8.0] {
        for y in [-0.14, 0.14] {
            samples.push([x, y, 0.0]);
        }
    }
    BuiltFloater { mesh: merge_parts(parts), rough: 0.7, metal: 0.1, volume: lathe_volume(&profile(ys)), density: 420.0, samples, cell_height: RM }
}

/// `buildBuoy()`.
fn build_buoy() -> BuiltFloater {
    let (r, rb, off, band) = (0.5f64, 0.1f64, 0.06, 0.11);
    let y0 = (r * r - rb * rb).sqrt();
    let th0 = libm::asin(y0 / r);
    let mut ys = vec![];
    for i in 0..=40 {
        ys.push(r * js_math::sin(-th0 + (2.0 * th0 * i as f64) / 40.0));
    }
    for e in [-band, band] {
        ys.push(e - 0.003);
        ys.push(e + 0.003);
    }
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut pts = vec![[0.0, -0.8], [rb, -0.8]];
    pts.extend(ys.iter().map(|&y| [(r * r - y * y).max(0.0).sqrt(), y]));
    pts.push([rb, 0.56]);
    pts.push([0.0, 0.56]);
    let (red, white, dark) = (col(0xc42a1e, 1.0), col(0xe8e4d8, 1.0), col(0x2a2d32, 1.0));
    let float_body = make_lathe_part(&pts, 28, |s, _i, y| {
        if y.abs() >= y0 - 1e-4 {
            return dark;
        }
        let paint = if y.abs() <= band { white } else { red };
        let wear = 0.94 + 0.05 * js_math::sin(s as f64 * 2.1 + 9.0 * y);
        let stain = 0f64.max(1f64.min((-y - 0.09) * 4.0));
        let mut out = [0.0; 3];
        for k in 0..3 {
            out[k] = paint[k] * wear * (1.0 - (0.44 - 0.09 * k as f64) * stain);
        }
        out
    });
    let lens_cols = [0x794326, 0xe79745, 0xb96525, 0xffdc9d, 0xe99740, 0x713f21];
    let lens = make_lathe_part(&[[0.058, 1.004], [0.066, 1.024], [0.061, 1.068], [0.067, 1.082], [0.061, 1.134], [0.060, 1.155]], 12, |_s, i, _| col(lens_cols[i], 1.0));
    let mut parts = vec![
        float_body,
        lens,
        make_cylinder_part(0.022, 0.028, 0.45, 8, 0.0, 0.775, 0.0, col(0x7b8087, 1.0)),
        make_cylinder_part(0.1, 0.1, 0.016, 12, 0.0, 1.0, 0.0, dark),
        make_cylinder_part(0.001, 0.1, 0.15, 12, 0.0, 1.225, 0.0, red),
    ];
    for i in 0..4 {
        let a = PI / 4.0 + (i as f64 * PI) / 2.0;
        parts.push(make_cylinder_part(0.008, 0.008, 0.15, 4, 0.085 * js_math::cos(a), 1.083, 0.085 * js_math::sin(a), dark));
    }
    let parts: Vec<Part> = parts.into_iter().map(|p| translate_part(p, 0.0, off, 0.0)).collect();
    let k = 0.19;
    let mut samples = vec![];
    for x in [-k, k] {
        for y in [-k, k] {
            for z in [-k, k] {
                samples.push([x, off + y, z]);
            }
        }
    }
    BuiltFloater { mesh: merge_parts(parts), rough: 0.45, metal: 0.05, volume: lathe_volume(&pts), density: 300.0, samples, cell_height: r }
}

/// `getFloaterTemplate(kind)`: built once per kind and cached.
pub fn get_floater_template(kind: FloaterKind) -> &'static FloaterTemplate {
    static CACHE: [OnceLock<FloaterTemplate>; 4] = [OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new()];
    CACHE[kind as usize].get_or_init(|| {
        let built = match kind {
            FloaterKind::Crate => build_crate(),
            FloaterKind::Barrel => build_barrel(),
            FloaterKind::Buoy => build_buoy(),
            FloaterKind::JetSki => build_jet_ski(),
        };
        let (mut min, mut max) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
        for p in built.mesh.positions.chunks_exact(3) {
            for a in 0..3 {
                let v = p[a] as f64;
                if v < min[a] {
                    min[a] = v;
                }
                if v > max[a] {
                    max[a] = v;
                }
            }
        }
        let size = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
        let center = [(min[0] + max[0]) / 2.0, (min[1] + max[1]) / 2.0, (min[2] + max[2]) / 2.0];
        FloaterTemplate {
            kind,
            mesh: built.mesh,
            rough: built.rough,
            metal: built.metal,
            volume: built.volume,
            density: built.density,
            samples: built.samples,
            cell_height: built.cell_height,
            size,
            center,
        }
    })
}

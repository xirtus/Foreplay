//! The SE timber harbour village and the island's landmarks.
//!
//! Harbour (radial around `lay.harbor.bay_center`): a boardwalk on pilings
//! along the shore, piers radiating toward the bay centre (one with a pier
//! head carrying a boathouse and a fuel shed), ~40 timber houses arranged in
//! concentric arcs behind the boardwalk and around the market square, a few
//! stilt houses at the waterline, a fish-market hall, props and a stone
//! lighthouse on the outer headland.
//!
//! Landmarks: stone arch bridges, the blast door in the basalt cliff, the
//! timber fire-lookout, the steel weather spire and the SW surf beach.
//!
//! Everything is generated from the layout, deterministic, with UVs in
//! metres, outward CCW faces and baked vertex AO.

use crate::layout::{coast_s, Layout};
#[cfg(test)]
use crate::layout::{EXT_X, EXT_Z};
use crate::mesh::{mat, Content, Instance, InstancedSet, Mesh, Paint, Rng};
use crate::noise::{lerp, smoothstep};
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

// ============================================================================
// Small math helpers
// ============================================================================

fn v2(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

/// Yaw that turns local +Z onto the 2D direction `d` (x, z).
fn yaw_of(d: Vec2) -> f32 {
    d.x.atan2(d.y)
}

fn jit(rng: &mut Rng, c: [f32; 3], amt: f32) -> [f32; 3] {
    let k = 1.0 + rng.range(-amt, amt);
    [
        (c[0] * k * (1.0 + rng.range(-amt, amt) * 0.4)).max(0.0),
        (c[1] * k * (1.0 + rng.range(-amt, amt) * 0.4)).max(0.0),
        (c[2] * k * (1.0 + rng.range(-amt, amt) * 0.4)).max(0.0),
    ]
}

fn jitp(rng: &mut Rng, cs: &[[f32; 3]], amt: f32) -> [f32; 3] {
    let c = *rng.pick(cs);
    jit(rng, c, amt)
}

fn seg_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
    (a + ab * t).distance(p)
}

/// A local frame: origin, yaw; local y is world up.
#[derive(Clone, Copy, Debug)]
struct Fr {
    o: Vec3,
    x: Vec3,
    z: Vec3,
    yaw: f32,
}

impl Fr {
    fn new(o: Vec3, yaw: f32) -> Self {
        let q = Quat::from_rotation_y(yaw);
        Self { o, x: q * Vec3::X, z: q * Vec3::Z, yaw }
    }
    fn p(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.o + self.x * x + Vec3::Y * y + self.z * z
    }
    fn d(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.x * x + Vec3::Y * y + self.z * z
    }
    fn sub(&self, x: f32, y: f32, z: f32, dyaw: f32) -> Fr {
        Fr::new(self.p(x, y, z), self.yaw + dyaw)
    }
    /// Box centred at local (x, y, z) with half extents, aligned to the frame.
    #[allow(clippy::too_many_arguments)]
    fn bx(&self, b: &mut B, x: f32, y: f32, z: f32, hx: f32, hy: f32, hz: f32, pa: &Paint, grain: usize) {
        b.fbox(self.p(x, y, z), self.x, Vec3::Y, self.z, Vec3::new(hx, hy, hz), pa, grain, 0);
    }
    /// Box given by local min/max corners.
    fn bmm(&self, b: &mut B, lo: Vec3, hi: Vec3, pa: &Paint, grain: usize) {
        let c = (lo + hi) * 0.5;
        let h = (hi - lo).abs() * 0.5;
        self.bx(b, c.x, c.y, c.z, h.x, h.y, h.z, pa, grain);
    }
}

// ============================================================================
// Geometry builder
// ============================================================================

#[derive(Debug, Default)]
struct Stats {
    houses: usize,
    stilt_houses: usize,
    /// (footprint corners xz, bottom of foundation y) for every building.
    foundations: Vec<(Vec<Vec2>, f32)>,
}

#[derive(Debug)]
struct B {
    m: Mesh,
    g: Mesh,
    /// Ground level used for baked contact AO (NEG_INFINITY = off).
    gy: f32,
    pilings: Vec<Instance>,
    umbrellas: [Vec<Instance>; 3],
    st: Stats,
    /// PCG scatter anchors for plants on porches and walls (townlife.rs).
    life: Vec<crate::townlife::Anchor>,
}

impl B {
    fn new() -> Self {
        Self {
            m: Mesh::new(),
            g: Mesh::new(),
            gy: f32::NEG_INFINITY,
            pilings: Vec::new(),
            umbrellas: [Vec::new(), Vec::new(), Vec::new()],
            st: Stats::default(),
            life: Vec::new(),
        }
    }

    fn ground_ao(&self, y: f32) -> f32 {
        if self.gy == f32::NEG_INFINITY {
            1.0
        } else {
            0.5 + 0.5 * smoothstep(self.gy - 0.2, self.gy + 1.8, y)
        }
    }

    fn vx(&mut self, p: Vec3, n: Vec3, uv: Vec2, pa: &Paint, ao: f32) -> u32 {
        let mut q = *pa;
        q.ao = (pa.ao * ao * self.ground_ao(p.y)).clamp(0.05, 1.0);
        self.m.vertex(p, n, uv, &q)
    }

    /// Quad with explicit UVs and per-corner AO. Normal from the corners; if
    /// `hint` is given the winding is flipped to face it.
    fn quad(&mut self, p: [Vec3; 4], uv: [Vec2; 4], pa: &Paint, ao: [f32; 4], hint: Option<Vec3>) {
        let mut n = (p[1] - p[0]).cross(p[2] - p[0]) + (p[2] - p[0]).cross(p[3] - p[0]);
        if n.length_squared() < 1e-12 {
            return;
        }
        let mut ord = [0usize, 1, 2, 3];
        if let Some(h) = hint {
            if n.dot(h) < 0.0 {
                n = -n;
                ord = [0, 3, 2, 1];
            }
        }
        let n = n.normalize();
        let i: Vec<u32> = ord.iter().map(|&k| self.vx(p[k], n, uv[k], pa, ao[k])).collect();
        self.m.quad_idx(i[0], i[1], i[2], i[3]);
    }

    /// Quad with metric UVs (u along p0->p1, v along p0->p3).
    fn quadm(&mut self, p: [Vec3; 4], pa: &Paint, ao: [f32; 4], hint: Option<Vec3>) {
        let u = (p[1] - p[0]).length();
        let v = (p[3] - p[0]).length();
        self.quad(p, [Vec2::ZERO, Vec2::new(u, 0.0), Vec2::new(u, v), Vec2::new(0.0, v)], pa, ao, hint);
    }

    fn tri(&mut self, p: [Vec3; 3], uv: [Vec2; 3], pa: &Paint, ao: [f32; 3], hint: Option<Vec3>) {
        let mut n = (p[1] - p[0]).cross(p[2] - p[0]);
        if n.length_squared() < 1e-12 {
            return;
        }
        let mut ord = [0usize, 1, 2];
        if let Some(h) = hint {
            if n.dot(h) < 0.0 {
                n = -n;
                ord = [0, 2, 1];
            }
        }
        let n = n.normalize();
        let i: Vec<u32> = ord.iter().map(|&k| self.vx(p[k], n, uv[k], pa, ao[k])).collect();
        self.m.tri(i[0], i[1], i[2]);
    }

    /// Oriented box. Axes must be right handed (ax x ay = az). `grain` is the
    /// axis (0 x, 1 y, 2 z) the UV v runs along (plank grain).
    /// flags: 1 = skip bottom face, 2 = skip top face.
    #[allow(clippy::too_many_arguments)]
    fn fbox(&mut self, c: Vec3, ax: Vec3, ay: Vec3, az: Vec3, h: Vec3, pa: &Paint, grain: usize, flags: u8) {
        let axes = [ax, ay, az];
        let hs = [h.x, h.y, h.z];
        let faces = [(0usize, 1.0f32, 1usize, 2usize), (0, -1.0, 2, 1), (1, 1.0, 2, 0), (1, -1.0, 0, 2), (2, 1.0, 0, 1), (2, -1.0, 1, 0)];
        for (ni, s, ai, bi) in faces {
            if ni == 1 && s < 0.0 && flags & 1 != 0 {
                continue;
            }
            if ni == 1 && s > 0.0 && flags & 2 != 0 {
                continue;
            }
            let n = axes[ni] * s;
            let fc = c + n * hs[ni];
            let a = axes[ai] * hs[ai];
            let bb = axes[bi] * hs[bi];
            let p = [fc - a - bb, fc + a - bb, fc + a + bb, fc - a + bb];
            let (la, lb) = (2.0 * hs[ai], 2.0 * hs[bi]);
            let uv = if ai == grain {
                [Vec2::ZERO, Vec2::new(0.0, la), Vec2::new(lb, la), Vec2::new(lb, 0.0)]
            } else {
                [Vec2::ZERO, Vec2::new(la, 0.0), Vec2::new(la, lb), Vec2::new(0.0, lb)]
            };
            // bottom faces of boxes are mostly hidden / in contact: darken
            let ao = if ni == 1 && s < 0.0 { 0.55 } else { 1.0 };
            self.quad(p, uv, pa, [ao; 4], None);
        }
    }

    /// Rectangular beam from a to b, width `w` (horizontal-ish) and height `ht`.
    fn beam(&mut self, a: Vec3, b: Vec3, w: f32, ht: f32, pa: &Paint) {
        let d = b - a;
        let len = d.length();
        if len < 1e-4 {
            return;
        }
        let az = d / len;
        let up = if az.y.abs() > 0.95 { Vec3::X } else { Vec3::Y };
        let ax = up.cross(az).normalize();
        let ay = az.cross(ax);
        self.fbox((a + b) * 0.5, ax, ay, az, Vec3::new(w * 0.5, ht * 0.5, len * 0.5), pa, 2, 0);
    }

    /// Surface of revolution about `axis` through `base`; profile = (radius, height).
    /// Each profile segment is a band; `smooth` averages normals across bands.
    /// `u_unit`: u = 0..1 around (bark) instead of metres.
    #[allow(clippy::too_many_arguments)]
    fn lathe(&mut self, base: Vec3, axis: Vec3, prof: &[(f32, f32)], segs: u32, pa: &Paint, smooth: bool, u_unit: bool) {
        let axis = axis.normalize();
        let e1 = if axis.y.abs() < 0.9 { Vec3::Y.cross(axis).normalize() } else { Vec3::X.cross(axis).normalize() };
        let e2 = e1.cross(axis);
        let n = prof.len();
        if n < 2 {
            return;
        }
        // band normals in (radial, axial)
        let bn: Vec<Vec2> = (0..n - 1)
            .map(|j| {
                let (r0, y0) = prof[j];
                let (r1, y1) = prof[j + 1];
                Vec2::new(y1 - y0, -(r1 - r0)).normalize_or_zero()
            })
            .collect();
        let mut vacc = 0.0;
        for j in 0..n - 1 {
            let (r0, y0) = prof[j];
            let (r1, y1) = prof[j + 1];
            let seg_len = Vec2::new(r1 - r0, y1 - y0).length();
            if seg_len < 1e-6 {
                continue;
            }
            let (n0, n1) = if smooth {
                let a = if j > 0 { (bn[j - 1] + bn[j]).normalize_or_zero() } else { bn[j] };
                let b = if j + 2 < n { (bn[j] + bn[j + 1]).normalize_or_zero() } else { bn[j] };
                (a, b)
            } else {
                (bn[j], bn[j])
            };
            let start = self.m.vertices.len() as u32;
            let rm = 0.5 * (r0 + r1);
            for i in 0..=segs {
                let t = i as f32 / segs as f32 * TAU;
                let (s, c) = t.sin_cos();
                let rad = e1 * c + e2 * s;
                let u = if u_unit { i as f32 / segs as f32 } else { t * rm };
                let nb = rad * n0.x + axis * n0.y;
                let nt = rad * n1.x + axis * n1.y;
                self.vx(base + axis * y0 + rad * r0, nb, Vec2::new(u, vacc), pa, 1.0);
                self.vx(base + axis * y1 + rad * r1, nt, Vec2::new(u, vacc + seg_len), pa, 1.0);
            }
            for i in 0..segs {
                let b0 = start + i * 2;
                let t0 = b0 + 1;
                let b1 = b0 + 2;
                let t1 = b0 + 3;
                if r1 > 1e-5 {
                    self.m.tri(b0, t0, t1);
                }
                if r0 > 1e-5 {
                    self.m.tri(b0, t1, b1);
                }
            }
            vacc += seg_len;
        }
    }

    /// Solid cylinder from a to b.
    fn cyl(&mut self, a: Vec3, b: Vec3, r: f32, segs: u32, pa: &Paint, caps: bool) {
        let len = (b - a).length();
        if len < 1e-5 {
            return;
        }
        if caps {
            self.lathe(a, b - a, &[(0.0, 0.0), (r, 0.0), (r, len), (0.0, len)], segs, pa, false, false);
        } else {
            self.lathe(a, b - a, &[(r, 0.0), (r, len)], segs, pa, false, false);
        }
    }

    /// Hexahedron from 8 corners in cuboid order (see `Mesh::cuboid`).
    fn hexa(&mut self, c: [Vec3; 8], pa: &Paint) {
        let faces = [[4, 5, 6, 7], [1, 0, 3, 2], [5, 1, 2, 6], [0, 4, 7, 3], [7, 6, 2, 3], [0, 1, 5, 4]];
        let centre = c.iter().copied().sum::<Vec3>() / 8.0;
        for f in faces {
            let p = f.map(|i| c[i]);
            let fc = (p[0] + p[1] + p[2] + p[3]) * 0.25;
            self.quadm(p, pa, [1.0; 4], Some(fc - centre));
        }
    }

    /// Write into the clear-glass mesh.
    fn glass(&mut self, f: impl FnOnce(&mut B)) {
        std::mem::swap(&mut self.m, &mut self.g);
        f(self);
        std::mem::swap(&mut self.m, &mut self.g);
    }
}

// ============================================================================
// Palette
// ============================================================================

mod pal {
    pub const WEATHERED: [[f32; 3]; 6] = [
        [0.40, 0.39, 0.36],
        [0.46, 0.44, 0.40],
        [0.33, 0.31, 0.28],
        [0.42, 0.31, 0.21],
        [0.35, 0.25, 0.17],
        [0.50, 0.33, 0.21],
    ];
    pub const PAINTED: [[f32; 3]; 8] = [
        [0.80, 0.80, 0.76],
        [0.76, 0.70, 0.55],
        [0.10, 0.33, 0.35],
        [0.42, 0.07, 0.05],
        [0.22, 0.30, 0.38],
        [0.33, 0.41, 0.31],
        [0.70, 0.52, 0.16],
        [0.30, 0.47, 0.56],
    ];
    pub const SHINGLE: [[f32; 3]; 4] = [[0.34, 0.28, 0.24], [0.30, 0.30, 0.30], [0.30, 0.31, 0.25], [0.40, 0.30, 0.24]];
    pub const TIN: [[f32; 3]; 5] = [[0.55, 0.56, 0.57], [0.40, 0.21, 0.12], [0.45, 0.11, 0.07], [0.17, 0.30, 0.24], [0.17, 0.18, 0.19]];
    pub const TRIM_WHITE: [f32; 3] = [0.82, 0.82, 0.78];
    pub const TRIM_DARK: [f32; 3] = [0.13, 0.13, 0.12];
    pub const PILING: [f32; 3] = [0.30, 0.25, 0.20];
    pub const DECK: [f32; 3] = [0.50, 0.42, 0.33];
    pub const TIMBER: [f32; 3] = [0.38, 0.28, 0.19];
    pub const STONE: [f32; 3] = [0.62, 0.60, 0.56];
    pub const ROPE: [f32; 3] = [0.58, 0.48, 0.32];
    pub const IRON: [f32; 3] = [0.10, 0.11, 0.11];
    pub const LAMP: [f32; 3] = [5.0, 3.4, 1.6];
    pub const AMBER: [f32; 3] = [6.0, 2.8, 0.6];
}

fn wood(c: [f32; 3]) -> Paint {
    Paint::new(mat::WOOD_PLANK, c)
}
fn painted(c: [f32; 3]) -> Paint {
    Paint::new(mat::WOOD_PAINT, c)
}
fn metal(c: [f32; 3]) -> Paint {
    Paint::new(mat::METAL, c)
}
fn stone(c: [f32; 3]) -> Paint {
    Paint::new(mat::STONE_BLOCK, c)
}
fn concrete(c: [f32; 3]) -> Paint {
    Paint::new(mat::CONCRETE, c)
}
fn emissive(c: [f32; 3]) -> Paint {
    Paint::new(mat::EMISSIVE, c)
}
fn fabric(c: [f32; 3]) -> Paint {
    Paint::new(mat::FABRIC, c)
}

// ============================================================================
// Entry point
// ============================================================================

pub fn build(lay: &Layout) -> Content {
    build_inner(lay).0
}

fn build_inner(lay: &Layout) -> (Content, Stats) {
    let mut b = B::new();
    let mut occ: Vec<(Vec2, f32)> = Vec::new();

    let h = Harbour::new(lay);
    let light = lighthouse_site(lay, &h);
    occ.push((light, 14.0));
    h.boardwalk(&mut b, lay);
    h.piers(&mut b, lay, &mut occ);
    h.market(&mut b, lay, &mut occ);
    h.stilt_houses(&mut b, lay, &mut occ);
    h.village(&mut b, lay, &mut occ);
    lighthouse(&mut b, lay, light, h.bay);

    for (i, br) in lay.bridges.iter().enumerate() {
        bridge(&mut b, lay, br.0, br.1, br.2, i as u64);
    }
    blast_door(&mut b, lay);
    lookout(&mut b, lay);
    spire(&mut b, lay);
    surf_beach(&mut b, lay);

    let mut c = Content::default();
    let pil = std::mem::take(&mut b.pilings);
    let umb = std::mem::take(&mut b.umbrellas);
    c.instanced.push(InstancedSet { name: "harbor_pilings".into(), mesh: piling_proto(), instances: pil, casts_shadow: true });
    let palettes = [
        ([0.70, 0.06, 0.05], [0.85, 0.84, 0.80]),
        ([0.05, 0.22, 0.60], [0.85, 0.84, 0.80]),
        ([0.85, 0.55, 0.05], [0.04, 0.45, 0.45]),
    ];
    for (k, inst) in umb.into_iter().enumerate() {
        c.instanced.push(InstancedSet {
            name: format!("beach_umbrella_{k}"),
            mesh: umbrella_proto(palettes[k].0, palettes[k].1),
            instances: inst,
            casts_shadow: true,
        });
    }
    let sets = crate::townlife::populate(&b.life, &mut b.m);
    c.instanced.extend(sets);
    let stats = std::mem::take(&mut b.st);
    c.opaque = b.m;
    c.glass = b.g;
    (c, stats)
}

// ============================================================================
// Instanced prototypes
// ============================================================================

/// Unit piling: radius 1, height 1 (instances scale (r, length, r)).
fn piling_proto() -> Mesh {
    let mut b = B::new();
    let pa = Paint::new(mat::BARK, [1.0, 1.0, 1.0]);
    b.lathe(Vec3::ZERO, Vec3::Y, &[(1.0, 0.0), (1.0, 1.0), (0.7, 1.04), (0.0, 1.05)], 8, &pa, false, true);
    // v along the trunk: stretch to ~4 m so the bark grain reads at typical lengths
    for v in &mut b.m.vertices {
        v.uv[1] = v.pos[1] * 4.0;
    }
    b.m
}

/// Striped beach umbrella (height ~2.45 m, canopy radius 1.15 m).
fn umbrella_proto(a: [f32; 3], c: [f32; 3]) -> Mesh {
    let mut b = B::new();
    b.cyl(Vec3::new(0.0, -0.35, 0.0), Vec3::new(0.0, 2.48, 0.0), 0.022, 6, &metal([0.75, 0.75, 0.72]), false);
    let n = 10;
    let apex = Vec3::new(0.0, 2.47, 0.0);
    let ring = |i: usize, r: f32, y: f32| {
        let t = i as f32 / n as f32 * TAU;
        Vec3::new(t.cos() * r, y, t.sin() * r)
    };
    for i in 0..n {
        let pa = fabric(if i % 2 == 0 { a } else { c }).wind(0.15);
        let (m0, m1) = (ring(i, 0.6, 2.33), ring(i + 1, 0.6, 2.33));
        let (r0, r1) = (ring(i, 1.15, 2.04), ring(i + 1, 1.15, 2.04));
        let (f0, f1) = (ring(i, 1.15, 1.9), ring(i + 1, 1.15, 1.9));
        // top
        b.tri([apex, m0, m1], [Vec2::ZERO, Vec2::new(0.0, 0.6), Vec2::new(0.4, 0.6)], &pa, [1.0; 3], Some(Vec3::Y));
        b.quadm([m0, r0, r1, m1], &pa, [1.0; 4], Some(Vec3::Y));
        // underside (shaded)
        let pu = pa.ao(0.55);
        b.tri([apex, m0, m1], [Vec2::ZERO, Vec2::new(0.0, 0.6), Vec2::new(0.4, 0.6)], &pu, [1.0; 3], Some(-Vec3::Y));
        b.quadm([m0, r0, r1, m1], &pu, [1.0; 4], Some(-Vec3::Y));
        // valance flap
        let out = (r0 + r1) * 0.5;
        let out = Vec3::new(out.x, 0.0, out.z);
        b.quadm([f0, f1, r1, r0], &pa, [0.8, 0.8, 1.0, 1.0], Some(out));
        b.quadm([f0, f1, r1, r0], &pu, [0.8, 0.8, 1.0, 1.0], Some(-out));
    }
    b.lathe(Vec3::new(0.0, 2.46, 0.0), Vec3::Y, &[(0.0, 0.0), (0.05, 0.02), (0.04, 0.09), (0.0, 0.1)], 6, &painted([0.85, 0.84, 0.8]), true, false);
    b.m
}

// ============================================================================
// Shared building parts
// ============================================================================

/// Window with glass, trims, sill, muntins and optional shutters.
/// `c` is the centre on the wall surface, `n` the outward wall normal.
fn window(b: &mut B, c: Vec3, n: Vec3, w: f32, h: f32, trim: &Paint, shutter: Option<&Paint>) {
    let r = Vec3::Y.cross(n).normalize();
    let up = Vec3::Y;
    let g = Paint::new(mat::GLASS_DARK, [0.55, 0.60, 0.64]);
    let c0 = c + n * 0.012;
    let hw = w * 0.5;
    let hh = h * 0.5;
    b.quad(
        [c0 - r * hw - up * hh, c0 + r * hw - up * hh, c0 + r * hw + up * hh, c0 - r * hw + up * hh],
        [Vec2::ZERO, Vec2::new(w, 0.0), Vec2::new(w, h), Vec2::new(0.0, h)],
        &g,
        [0.85, 0.85, 0.7, 0.7],
        None,
    );
    let tt = 0.1;
    let pr = 0.05;
    for s in [-1.0f32, 1.0] {
        b.fbox(c + r * s * (hw + tt * 0.5) + n * pr * 0.5, r, up, n, Vec3::new(tt * 0.5, hh + tt, pr * 0.5), trim, 1, 0);
    }
    b.fbox(c + up * (hh + tt * 0.5 + 0.02) + n * pr * 0.6, r, up, n, Vec3::new(hw + tt * 1.6, tt * 0.5 + 0.02, pr * 0.6), trim, 0, 0);
    b.fbox(c - up * (hh + 0.04) + n * 0.06, r, up, n, Vec3::new(hw + tt * 1.3, 0.04, 0.08), trim, 0, 0);
    b.fbox(c + n * 0.03, r, up, n, Vec3::new(hw, 0.022, 0.02), trim, 0, 0);
    b.fbox(c + n * 0.03, r, up, n, Vec3::new(0.018, hh, 0.02), trim, 1, 0);
    if let Some(sp) = shutter {
        let sw = w * 0.5;
        for s in [-1.0f32, 1.0] {
            b.fbox(c + r * s * (hw + tt + sw * 0.5 + 0.03) + n * 0.03, r, up, n, Vec3::new(sw * 0.5, hh + 0.05, 0.025), sp, 1, 0);
        }
    }
}

/// Front door with frame, transom and a stoop; `c` = bottom centre on the wall.
fn door(b: &mut B, c: Vec3, n: Vec3, w: f32, h: f32, leaf: &Paint, trim: &Paint) {
    let r = Vec3::Y.cross(n).normalize();
    let up = Vec3::Y;
    b.fbox(c + up * (h * 0.5) + n * 0.02, r, up, n, Vec3::new(w * 0.5, h * 0.5, 0.025), leaf, 1, 0);
    // panels
    for (yy, hh) in [(0.55, 0.38), (1.45, 0.42)] {
        b.fbox(c + up * yy + n * 0.05, r, up, n, Vec3::new(w * 0.32, hh * 0.5, 0.012), leaf, 1, 0);
    }
    let tt = 0.11;
    for s in [-1.0f32, 1.0] {
        b.fbox(c + r * s * (w * 0.5 + tt * 0.5) + up * ((h + 0.4) * 0.5) + n * 0.03, r, up, n, Vec3::new(tt * 0.5, (h + 0.4) * 0.5, 0.03), trim, 1, 0);
    }
    b.fbox(c + up * (h + 0.4 + 0.06) + n * 0.04, r, up, n, Vec3::new(w * 0.5 + tt * 1.6, 0.07, 0.045), trim, 0, 0);
    // transom glass
    let g = Paint::new(mat::GLASS_DARK, [0.55, 0.6, 0.64]);
    let tc = c + up * (h + 0.2) + n * 0.012;
    b.quadm([tc - r * w * 0.5 - up * 0.17, tc + r * w * 0.5 - up * 0.17, tc + r * w * 0.5 + up * 0.17, tc - r * w * 0.5 + up * 0.17], &g, [0.7; 4], None);
    b.fbox(c + up * (h + 0.015) + n * 0.03, r, up, n, Vec3::new(w * 0.5, 0.03, 0.03), trim, 0, 0);
    // knob
    b.fbox(c + up * 1.0 + r * (w * 0.36) + n * 0.07, r, up, n, Vec3::new(0.03, 0.03, 0.03), &metal([0.55, 0.45, 0.25]), 0, 0);
}

/// Lamp post: dark iron post with a glowing lantern head.
fn lamp_post(b: &mut B, base: Vec3, h: f32) {
    let iron = metal([0.05, 0.08, 0.07]);
    b.lathe(base - Vec3::Y * 0.1, Vec3::Y, &[(0.0, 0.0), (0.16, 0.0), (0.16, 0.25), (0.1, 0.4), (0.07, 0.55)], 8, &iron, false, false);
    b.cyl(base + Vec3::Y * 0.4, base + Vec3::Y * h, 0.055, 8, &iron, false);
    let top = base + Vec3::Y * h;
    b.lathe(top, Vec3::Y, &[(0.0, -0.02), (0.13, 0.0), (0.13, 0.06)], 8, &iron, false, false);
    // lantern: 4 glowing panes + frame + cap
    let em = emissive(pal::LAMP);
    b.lathe(top + Vec3::Y * 0.06, Vec3::Y, &[(0.0, 0.0), (0.11, 0.0), (0.15, 0.38), (0.0, 0.38)], 4, &em, false, false);
    for k in 0..4 {
        let a = k as f32 * FRAC_PI_2;
        let d = Vec3::new(a.cos(), 0.0, a.sin());
        b.beam(top + Vec3::Y * 0.06 + d * 0.115, top + Vec3::Y * 0.45 + d * 0.155, 0.025, 0.025, &iron);
    }
    b.lathe(top + Vec3::Y * 0.44, Vec3::Y, &[(0.0, 0.0), (0.22, 0.0), (0.2, 0.04), (0.05, 0.2), (0.03, 0.3), (0.0, 0.32)], 8, &iron, false, false);
}

/// Wooden barrel with iron hoops.
fn barrel(b: &mut B, p: Vec3, r: f32, h: f32, tint: [f32; 3]) {
    let w = wood(tint);
    b.lathe(p, Vec3::Y, &[(0.0, 0.0), (r * 0.86, 0.0), (r * 0.97, h * 0.25), (r, h * 0.5), (r * 0.97, h * 0.75), (r * 0.86, h), (0.0, h)], 10, &w, true, false);
    let iron = metal(pal::IRON);
    for (yy, rr) in [(0.08, 0.88), (0.3, 0.985), (0.7, 0.985), (0.92, 0.88)] {
        let rad = r * rr + 0.012;
        b.lathe(p + Vec3::Y * (h * yy - 0.03), Vec3::Y, &[(rad, 0.0), (rad, 0.06)], 10, &iron, false, false);
    }
}

/// Fish crate: slatted box with optional ice fill.
fn crate_box(b: &mut B, p: Vec3, yaw: f32, tint: [f32; 3], ice: bool) {
    let f = Fr::new(p, yaw);
    let w = wood(tint);
    let (hx, hy, hz) = (0.33, 0.15, 0.24);
    // sides as slats
    for s in [-1.0f32, 1.0] {
        f.bx(b, 0.0, hy * 0.5, s * (hz - 0.012), hx, hy * 0.42, 0.012, &w, 0);
        f.bx(b, 0.0, hy * 1.5, s * (hz - 0.012), hx, hy * 0.42, 0.012, &w, 0);
        f.bx(b, s * (hx - 0.012), hy, 0.0, 0.012, hy, hz, &w, 2);
    }
    f.bx(b, 0.0, 0.012, 0.0, hx, 0.012, hz, &w, 0);
    if ice {
        f.bx(b, 0.0, hy * 1.6, 0.0, hx - 0.03, 0.05, hz - 0.03, &concrete([0.85, 0.88, 0.9]), 0);
    }
}

/// Bench of slats on two iron frames.
fn bench(b: &mut B, p: Vec3, yaw: f32) {
    let f = Fr::new(p, yaw);
    let iron = metal([0.06, 0.08, 0.07]);
    let w = wood([0.52, 0.38, 0.24]);
    for s in [-0.75f32, 0.75] {
        f.bx(b, s, 0.22, 0.0, 0.03, 0.22, 0.22, &iron, 1);
        f.bx(b, s, 0.6, -0.24, 0.03, 0.3, 0.03, &iron, 1);
    }
    for k in 0..3 {
        f.bx(b, 0.0, 0.46, -0.16 + k as f32 * 0.13, 0.9, 0.02, 0.05, &w, 0);
    }
    for k in 0..2 {
        f.bx(b, 0.0, 0.62 + k as f32 * 0.16, -0.25, 0.9, 0.05, 0.02, &w, 0);
    }
}

/// Lifebuoy ring (torus) about `axis`.
fn lifebuoy(b: &mut B, c: Vec3, axis: Vec3) {
    let n = 8;
    let (rr, a) = (0.3, 0.07);
    let mut prof = Vec::new();
    for k in 0..=n {
        let t = k as f32 / n as f32 * TAU;
        prof.push((rr + a * t.cos(), a * t.sin()));
    }
    b.lathe(c, axis, &prof, 12, &fabric([0.85, 0.28, 0.05]), true, false);
}

/// Style of one timber house.
#[derive(Clone, Copy, Debug)]
struct Style {
    wall: Paint,
    vertical_siding: bool,
    trim: Paint,
    roof: Paint,
    door: Paint,
    shutter: Option<Paint>,
    pitch: f32,
}

impl Style {
    fn random(rng: &mut Rng) -> Self {
        let painted_house = rng.f() < 0.45;
        let wall = if painted_house { painted(jitp(rng, &pal::PAINTED, 0.06)) } else { wood(jitp(rng, &pal::WEATHERED, 0.08)) };
        let trim = if rng.f() < 0.75 { painted(jit(rng, pal::TRIM_WHITE, 0.03)) } else { painted(pal::TRIM_DARK) };
        let roof = if rng.f() < 0.55 {
            Paint::new(mat::ROOF_TILE, jitp(rng, &pal::SHINGLE, 0.08)).aux(1.0)
        } else {
            metal(jitp(rng, &pal::TIN, 0.08)).aux(1.0)
        };
        let door = painted(*rng.pick(&[[0.42, 0.07, 0.05], [0.10, 0.33, 0.35], [0.08, 0.12, 0.2], [0.55, 0.4, 0.15], [0.2, 0.3, 0.2]]));
        let shutter = if painted_house && rng.f() < 0.5 { Some(painted(*rng.pick(&[[0.05, 0.14, 0.12], [0.1, 0.2, 0.32], [0.3, 0.05, 0.04]]))) } else { None };
        Self { wall, vertical_siding: rng.f() < 0.5, trim, roof, door, shutter, pitch: rng.range(38.0, 50.0).to_radians() }
    }
}

/// Walls + gable roof of one rectangular volume. Frame origin is the floor
/// centre; the ridge runs along local x (`l` long), the eaves are at ±z
/// (`s` span). Returns the local ridge height above the floor.
#[allow(clippy::too_many_arguments)]
fn gable_volume(b: &mut B, f: &Fr, l: f32, s: f32, hw: f32, st: &Style, oh_e: f32, oh_g: f32) -> f32 {
    let t = st.pitch.tan();
    let rise = s * 0.5 * t;
    let (hl, hs) = (l * 0.5, s * 0.5);
    let wall = |b: &mut B, p: [Vec3; 4], n: Vec3, ao_top: f32| {
        let len = (p[1] - p[0]).length();
        let ht = (p[3] - p[0]).length();
        let uv = if st.vertical_siding {
            [Vec2::ZERO, Vec2::new(len, 0.0), Vec2::new(len, ht), Vec2::new(0.0, ht)]
        } else {
            [Vec2::ZERO, Vec2::new(0.0, len), Vec2::new(ht, len), Vec2::new(ht, 0.0)]
        };
        b.quad(p, uv, &st.wall, [1.0, 1.0, ao_top, ao_top], Some(n));
    };
    // long walls (eave sides)
    for sz in [-1.0f32, 1.0] {
        let p = [f.p(-hl * sz, 0.0, sz * hs), f.p(hl * sz, 0.0, sz * hs), f.p(hl * sz, hw, sz * hs), f.p(-hl * sz, hw, sz * hs)];
        wall(b, p, f.d(0.0, 0.0, sz), 0.62);
    }
    // gable end walls
    for sx in [-1.0f32, 1.0] {
        let p = [f.p(sx * hl, 0.0, sx * hs), f.p(sx * hl, 0.0, -sx * hs), f.p(sx * hl, hw, -sx * hs), f.p(sx * hl, hw, sx * hs)];
        wall(b, p, f.d(sx, 0.0, 0.0), 0.85);
        let tp = [f.p(sx * hl, hw, sx * hs), f.p(sx * hl, hw, -sx * hs), f.p(sx * hl, hw + rise, 0.0)];
        let uv = if st.vertical_siding {
            [Vec2::new(0.0, hw), Vec2::new(s, hw), Vec2::new(hs, hw + rise)]
        } else {
            [Vec2::new(hw, 0.0), Vec2::new(hw, s), Vec2::new(hw + rise, hs)]
        };
        b.tri(tp, uv, &st.wall, [0.85, 0.85, 0.6], Some(f.d(sx, 0.0, 0.0)));
    }
    // corner boards, water table, frieze
    for sx in [-1.0f32, 1.0] {
        for sz in [-1.0f32, 1.0] {
            f.bx(b, sx * hl, hw * 0.5, sz * hs, 0.085, hw * 0.5, 0.085, &st.trim, 1);
        }
    }
    for sz in [-1.0f32, 1.0] {
        f.bx(b, 0.0, 0.11, sz * (hs + 0.02), hl, 0.11, 0.03, &st.trim, 0);
        f.bx(b, 0.0, hw - 0.13, sz * (hs + 0.015), hl, 0.13, 0.025, &st.trim, 0);
    }
    for sx in [-1.0f32, 1.0] {
        f.bx(b, sx * (hl + 0.02), 0.11, 0.0, 0.03, 0.11, hs, &st.trim, 2);
    }
    // roof slabs
    let th = 0.14;
    let dy = th / st.pitch.cos();
    let ye = hw - oh_e * t;
    let yr = hw + rise;
    let xl = hl + oh_g;
    for sz in [-1.0f32, 1.0] {
        let e0 = f.p(-xl, ye, sz * (hs + oh_e));
        let e1 = f.p(xl, ye, sz * (hs + oh_e));
        let r1 = f.p(xl, yr, 0.0);
        let r0 = f.p(-xl, yr, 0.0);
        let up = Vec3::Y * dy;
        let sl = (hs + oh_e) / st.pitch.cos();
        let uv = [Vec2::ZERO, Vec2::new(2.0 * xl, 0.0), Vec2::new(2.0 * xl, sl), Vec2::new(0.0, sl)];
        b.quad([e0 + up, e1 + up, r1 + up, r0 + up], uv, &st.roof, [0.95, 0.95, 1.0, 1.0], Some(Vec3::Y));
        b.quad([e0, e1, r1, r0], uv, &st.trim, [0.5, 0.5, 0.35, 0.35], Some(-Vec3::Y));
        b.quadm([e0, e1, e1 + up, e0 + up], &st.trim, [0.8; 4], Some(f.d(0.0, 0.0, sz)));
        for sx in [-1.0f32, 1.0] {
            let (ea, ra) = if sx < 0.0 { (e0, r0) } else { (e1, r1) };
            b.quadm([ea, ra, ra + up, ea + up], &st.trim, [0.8; 4], Some(f.d(sx, 0.0, 0.0)));
        }
    }
    // ridge cap
    f.bx(b, 0.0, yr + dy, 0.0, xl + 0.02, 0.06, 0.13, &st.roof, 0);
    yr
}

/// Exterior stone chimney against a wall. `f` origin at the floor centre of
/// that wall, +z = outward; `top` local height of the top; `ground` world y.
fn chimney(b: &mut B, f: &Fr, ground: f32, top: f32) {
    let y0 = f.o.y;
    let gl = ground - y0 - 0.3;
    let st = stone([0.55, 0.53, 0.5]);
    let base_top = 2.2f32.min(top - 1.0);
    f.bmm(b, Vec3::new(-0.75, gl, 0.0), Vec3::new(0.75, base_top, 0.85), &st, 1);
    // tapered shoulder
    let c = [
        f.p(-0.75, base_top, 0.0),
        f.p(0.75, base_top, 0.0),
        f.p(0.5, base_top + 0.6, 0.0),
        f.p(-0.5, base_top + 0.6, 0.0),
        f.p(-0.75, base_top, 0.85),
        f.p(0.75, base_top, 0.85),
        f.p(0.5, base_top + 0.6, 0.65),
        f.p(-0.5, base_top + 0.6, 0.65),
    ];
    b.hexa(c, &st);
    f.bmm(b, Vec3::new(-0.5, base_top + 0.6, 0.0), Vec3::new(0.5, top, 0.65), &stone([0.5, 0.47, 0.44]), 1);
    f.bmm(b, Vec3::new(-0.6, top, -0.08), Vec3::new(0.6, top + 0.1, 0.75), &concrete([0.5, 0.5, 0.48]), 0);
    for x in [-0.22f32, 0.22] {
        b.cyl(f.p(x, top + 0.1, 0.33), f.p(x, top + 0.42, 0.33), 0.09, 8, &concrete([0.55, 0.3, 0.2]), true);
    }
}

/// Timber house. `c` ground centre, front (porch/door) faces local +z.
#[allow(clippy::too_many_arguments)]
fn house(b: &mut B, lay: &Layout, rng: &mut Rng, c: Vec2, yaw: f32, w: f32, d: f32, floors: u32, stilts: bool, floor_min: f32) {
    let f0 = Fr::new(Vec3::new(c.x, 0.0, c.y), yaw);
    let st = Style::random(rng);
    let porch_d = if stilts || rng.f() < 0.75 { rng.range(1.9, 2.5) } else { 0.0 };
    let gable_front = rng.f() < 0.45;
    let (hd, hwid) = (d * 0.5, w * 0.5);
    // ground under footprint + porch
    let mut gmin = f32::MAX;
    let mut gmax = f32::MIN;
    let mut corners = Vec::new();
    for (x, z) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        corners.push(v2(f0.p(x * (hwid + 0.3), 0.0, if z > 0.0 { hd + porch_d + 0.3 } else { -hd - 0.3 })));
    }
    for i in 0..=4 {
        for j in 0..=4 {
            let x = lerp(-hwid - 0.3, hwid + 0.3, i as f32 / 4.0);
            let z = lerp(-hd - 0.3, hd + porch_d + 0.6, j as f32 / 4.0);
            let p = f0.p(x, 0.0, z);
            let g = lay.h(p.x, p.z);
            gmin = gmin.min(g);
            gmax = gmax.max(g);
        }
    }
    let y0 = (gmax + 0.45).max(floor_min);
    b.gy = gmin;
    let f = Fr::new(Vec3::new(c.x, y0, c.y), yaw);
    let raised = y0 - gmin;
    let found_bottom = gmin - 0.35;
    b.st.foundations.push((corners, found_bottom));

    // ---- foundation
    if !stilts && raised < 2.4 {
        let pl = stone(jit(rng, pal::STONE, 0.08));
        f.bmm(b, Vec3::new(-hwid - 0.06, found_bottom - y0, -hd - 0.06), Vec3::new(hwid + 0.06, 0.0, hd + 0.06), &pl, 1);
    } else {
        // posts / pilings
        let nx = ((w / 2.6).ceil() as i32).max(1);
        let nz = ((d / 2.6).ceil() as i32).max(1);
        for i in 0..=nx {
            for j in 0..=nz {
                let x = lerp(-hwid + 0.15, hwid - 0.15, i as f32 / nx as f32);
                let z = lerp(-hd + 0.15, hd - 0.15, j as f32 / nz as f32);
                let p = f.p(x, 0.0, z);
                let g = lay.h(p.x, p.z) - 0.8;
                b.pilings.push(piling(rng, Vec3::new(p.x, g, p.z), y0 - 0.1 - g, 0.15));
            }
        }
        let wd = wood(pal::TIMBER);
        f.bmm(b, Vec3::new(-hwid - 0.05, -0.35, -hd - 0.05), Vec3::new(hwid + 0.05, 0.0, hd + 0.05), &wd, 0);
        // cross bracing on the long sides
        for sz in [-1.0f32, 1.0] {
            for i in 0..nx {
                let xa = lerp(-hwid + 0.15, hwid - 0.15, i as f32 / nx as f32);
                let xb = lerp(-hwid + 0.15, hwid - 0.15, (i + 1) as f32 / nx as f32);
                let pa = f.p(xa, -0.4, sz * (hd - 0.15 + 0.2));
                let pb = f.p(xb, 0.0, sz * (hd - 0.15 + 0.2));
                let low = (lay.h(pa.x, pa.z).max(lay.h(pb.x, pb.z)) + 0.3).max(-0.6) - y0;
                if low < -1.2 {
                    let lo = low.max(-3.0);
                    b.beam(f.p(xa, -0.4, sz * (hd + 0.05)), f.p(xb, lo, sz * (hd + 0.05)), 0.08, 0.16, &wd);
                    b.beam(f.p(xb, -0.4, sz * (hd + 0.05)), f.p(xa, lo, sz * (hd + 0.05)), 0.08, 0.16, &wd);
                }
            }
        }
    }

    // ---- main volume
    let hw = if floors >= 2 { floors as f32 * 2.75 + 0.35 } else { 3.45 };
    let (oh_e, oh_g) = (rng.range(0.35, 0.55), rng.range(0.25, 0.4));
    let (vf, vl, vs) = if gable_front { (f.sub(0.0, 0.0, 0.0, FRAC_PI_2), d, w) } else { (f, w, d) };
    let ridge = gable_volume(b, &vf, vl, vs, hw, &st, oh_e, oh_g);
    let eave_y = hw - oh_e * st.pitch.tan();

    // ---- chimney (on a gable end, back for gable-front houses)
    let mut chim: Option<(usize, f32)> = None; // (wall id, position along wall)
    if rng.f() < 0.75 {
        let sx = if gable_front || rng.f() < 0.5 { -1.0 } else { 1.0 };
        let off = rng.range(-0.25, 0.25) * vs;
        let cf = vf.sub(sx * (vl * 0.5), 0.0, 0.0, if sx > 0.0 { FRAC_PI_2 } else { -FRAC_PI_2 });
        let cf = Fr::new(cf.p(-off * sx, 0.0, 0.0), cf.yaw);
        chimney(b, &cf, gmin, ridge + 0.7);
        chim = Some((if gable_front { 1 } else if sx > 0.0 { 2 } else { 3 }, off));
    }

    // ---- porch / door
    let door_x = if porch_d > 0.0 { rng.range(-0.25, 0.25) * w } else { rng.range(-0.2, 0.2) * w };
    let trim = st.trim;
    if porch_d > 0.0 {
        let pw = if rng.f() < 0.5 { w } else { rng.range(3.6, w.max(3.7)) };
        let px = ((w - pw) * 0.5 * rng.range(-1.0, 1.0)).clamp(-hwid + pw * 0.5, hwid - pw * 0.5);
        let px = if (door_x - px).abs() > pw * 0.5 - 0.7 { door_x } else { px };
        let (x0, x1) = (px - pw * 0.5, px + pw * 0.5);
        let (z0, z1) = (hd, hd + porch_d);
        let deck = wood(jit(rng, pal::DECK, 0.1));
        f.bmm(b, Vec3::new(x0, -0.32, z0), Vec3::new(x1, -0.1, z1), &deck, 0);
        // skirt / supports
        let skirt_lo = gmin - 0.3 - y0;
        if stilts {
            for x in [x0 + 0.12, x1 - 0.12] {
                let p = f.p(x, 0.0, z1 - 0.12);
                let g = lay.h(p.x, p.z) - 0.8;
                b.pilings.push(piling(rng, Vec3::new(p.x, g, p.z), y0 - 0.3 - g, 0.13));
            }
        } else {
            let sk = painted(jit(rng, [0.2, 0.2, 0.19], 0.1));
            f.bmm(b, Vec3::new(x0 + 0.08, skirt_lo, z0), Vec3::new(x1 - 0.08, -0.32, z1 - 0.08), &sk, 1);
        }
        // roof
        let (rz0, ry0) = if !gable_front && floors == 1 { (hd + oh_e - 0.02, eave_y - 0.03) } else { (hd, 3.05f32.min(hw - 0.2)) };
        let rz1 = z1 + 0.3;
        let slope = ((ry0 - 2.35) / (rz1 - rz0)).clamp(0.08, 0.3);
        let ry1 = ry0 - slope * (rz1 - rz0);
        let thick = 0.12;
        let a0 = f.p(x0 - 0.2, ry0, rz0);
        let a1 = f.p(x1 + 0.2, ry0, rz0);
        let c1 = f.p(x1 + 0.2, ry1, rz1);
        let c0 = f.p(x0 - 0.2, ry1, rz1);
        let up = Vec3::Y * thick;
        b.quadm([a0 + up, a1 + up, c1 + up, c0 + up], &st.roof, [0.9; 4], Some(Vec3::Y));
        b.quadm([a0, a1, c1, c0], &trim, [0.45; 4], Some(-Vec3::Y));
        b.quadm([c0, c1, c1 + up, c0 + up], &trim, [0.8; 4], Some(f.d(0.0, 0.0, 1.0)));
        for (pa, pc, sx) in [(a0, c0, -1.0f32), (a1, c1, 1.0)] {
            b.quadm([pa, pc, pc + up, pa + up], &trim, [0.8; 4], Some(f.d(sx, 0.0, 0.0)));
        }
        // beam + posts
        let by = ry1 + slope * 0.3 - 0.02;
        f.bmm(b, Vec3::new(x0 - 0.05, by - 0.22, z1 - 0.2), Vec3::new(x1 + 0.05, by, z1 - 0.02), &trim, 0);
        let nposts = if pw > 5.0 { 3 } else { 2 };
        for k in 0..nposts {
            let x = lerp(x0 + 0.1, x1 - 0.1, k as f32 / (nposts - 1) as f32);
            f.bx(b, x, (by - 0.22 - 0.1) * 0.5 - 0.05, z1 - 0.11, 0.075, (by - 0.22 + 0.1) * 0.5, 0.075, &trim, 1);
        }
        // railing with balusters, gap at the steps
        let rail_y = 0.85;
        let step_w = 1.2;
        let gap = (door_x.clamp(x0 + 0.8, x1 - 0.8) - step_w * 0.5, door_x.clamp(x0 + 0.8, x1 - 0.8) + step_w * 0.5);
        let rail = |b: &mut B, pa: Vec2, pb: Vec2| {
            let len = pa.distance(pb);
            if len < 0.2 {
                return;
            }
            b.beam(f.p(pa.x, rail_y, pa.y), f.p(pb.x, rail_y, pb.y), 0.07, 0.06, &trim);
            b.beam(f.p(pa.x, 0.0, pa.y), f.p(pb.x, 0.0, pb.y), 0.05, 0.05, &trim);
            let n = (len / 0.55).floor() as i32;
            for k in 1..n {
                let q = pa.lerp(pb, k as f32 / n as f32);
                f.bx(b, q.x, rail_y * 0.5, q.y, 0.022, rail_y * 0.5, 0.022, &trim, 1);
            }
        };
        let zf = z1 - 0.11;
        rail(b, Vec2::new(x0 + 0.1, zf), Vec2::new(gap.0, zf));
        rail(b, Vec2::new(gap.1, zf), Vec2::new(x1 - 0.1, zf));
        rail(b, Vec2::new(x0 + 0.1, z0 + 0.1), Vec2::new(x0 + 0.1, zf));
        rail(b, Vec2::new(x1 - 0.1, z0 + 0.1), Vec2::new(x1 - 0.1, zf));
        // steps
        let sx = (gap.0 + gap.1) * 0.5;
        let fp = f.p(sx, 0.0, z1 + 0.6);
        let ground = lay.h(fp.x, fp.z) - y0;
        let drop = -0.1 - ground;
        if drop > 0.12 && !stilts {
            let n = ((drop / 0.19).ceil() as i32).clamp(1, 12);
            let rise = drop / n as f32;
            for k in 0..n {
                let top = -0.1 - rise * (k + 1) as f32 + rise;
                let zz = z1 + 0.15 + 0.28 * k as f32;
                f.bmm(b, Vec3::new(sx - step_w * 0.5, ground - 0.3, zz - 0.15), Vec3::new(sx + step_w * 0.5, top, zz + 0.15), &deck, 0);
            }
        }
        if stilts {
            // ladder down to the water
            let lx = sx;
            let iron = metal([0.25, 0.25, 0.24]);
            let pz = z1 + 0.05;
            for s in [-0.25f32, 0.25] {
                b.cyl(f.p(lx + s, 0.9, pz), f.p(lx + s, -y0 - 0.6, pz), 0.025, 6, &iron, false);
            }
            let mut yy = -0.4;
            while yy > -y0 - 0.5 {
                b.cyl(f.p(lx - 0.25, yy, pz), f.p(lx + 0.25, yy, pz), 0.018, 4, &iron, false);
                yy -= 0.3;
            }
            lifebuoy(b, f.p(x0 + 0.6, 0.55, zf + 0.06), f.d(0.0, 0.0, 1.0));
        }
    } else {
        // door hood + stoop
        let drop = 0.0 - (lay.h(f.p(door_x, 0.0, hd + 0.8).x, f.p(door_x, 0.0, hd + 0.8).z) - y0);
        let n = ((drop / 0.19).ceil() as i32).clamp(1, 10);
        let rise = drop / n as f32;
        let deck = stone(jit(rng, pal::STONE, 0.1));
        for k in 0..n {
            let top = -rise * k as f32;
            let zz = hd + 0.2 + 0.3 * k as f32;
            f.bmm(b, Vec3::new(door_x - 0.75, -drop - 0.3, zz - 0.2), Vec3::new(door_x + 0.75, top, zz + 0.15), &deck, 0);
        }
        let hy = 2.75;
        f.bmm(b, Vec3::new(door_x - 0.85, hy, hd), Vec3::new(door_x + 0.85, hy + 0.1, hd + 0.75), &st.roof, 0);
        for s in [-0.7f32, 0.7] {
            b.beam(f.p(door_x + s, hy - 0.5, hd + 0.02), f.p(door_x + s, hy, hd + 0.6), 0.08, 0.08, &trim);
        }
    }
    door(b, f.p(door_x, 0.0, hd), f.d(0.0, 0.0, 1.0), 0.95, 2.1, &st.door, &trim);
    // potted plants by the door and the odd bougainvillea up the front
    {
        use crate::townlife::{Anchor, Kind};
        let mut lr = Rng::new((c.x.to_bits() as u64) << 32 ^ c.y.to_bits() as u64 ^ 0x4A2B);
        if porch_d > 0.0 && lr.f() < 0.65 {
            b.life.push(Anchor::new(Kind::Doorstep, f.p(door_x, 0.0, hd + 0.05), f.d(0.0, 0.0, 1.0), Vec3::new(1.15, 1.0, 1.0), lr.next_u64()));
        }
        if lr.f() < 0.3 {
            let x = if door_x > 0.0 { -hwid + 0.7 } else { hwid - 0.7 };
            b.life.push(Anchor::new(Kind::Bougainvillea, f.p(x, 0.0, hd), f.d(0.0, 0.0, 1.0), Vec3::splat(lr.range(2.6, 3.6)), lr.next_u64()));
        }
    }

    // ---- windows on the four walls
    // walls in house frame: 0 front(+z), 1 back(-z), 2 right(+x), 3 left(-x)
    let walls: [(Vec3, Vec3, f32, usize); 4] = [
        (Vec3::new(0.0, 0.0, hd), Vec3::Z, w, 0),
        (Vec3::new(0.0, 0.0, -hd), -Vec3::Z, w, 1),
        (Vec3::new(hwid, 0.0, 0.0), Vec3::X, d, 2),
        (Vec3::new(-hwid, 0.0, 0.0), -Vec3::X, d, 3),
    ];
    // chimney wall id in house frame
    // chimney wall ids: 1 => back gable (gable-front), 2/3 => +x/-x gable (eave-front)
    let chim_house = chim;
    let (ww, wh) = (rng.range(0.8, 1.0), rng.range(1.25, 1.45));
    for (wc, wn, len, id) in walls {
        let along = Vec3::Y.cross(wn); // right vector
        let n = ((len - 1.0) / 2.3).floor().max(1.0) as i32;
        for fl in 0..floors {
            let yc = fl as f32 * 2.75 + 0.9 + wh * 0.5;
            for k in 0..n {
                let tpos = (k as f32 + 0.5) / n as f32 * (len - 1.2) - (len - 1.2) * 0.5;
                // door clearance on the front ground floor
                if id == 0 && fl == 0 {
                    // along for front wall is +x
                    if (tpos - door_x).abs() < 1.15 {
                        continue;
                    }
                }
                if let Some((cid, off)) = chim_house {
                    if cid == id && (tpos - off).abs() < 1.2 {
                        continue;
                    }
                }
                let lp = wc + along * tpos + Vec3::Y * yc;
                window(b, f.p(lp.x, lp.y, lp.z), f.d(wn.x, 0.0, wn.z), ww, wh, &trim, st.shutter.as_ref());
            }
        }
    }
    // attic window in each gable
    let rise = ridge - hw;
    if rise > 1.9 {
        for sx in [-1.0f32, 1.0] {
            let lp = Vec3::new(sx * vl * 0.5, hw + rise * 0.3, 0.0);
            let wp = vf.p(lp.x, lp.y, lp.z);
            if let Some((cid, _)) = chim {
                let gable_id = if gable_front { if sx > 0.0 { 0 } else { 1 } } else if sx > 0.0 { 2 } else { 3 };
                if cid == gable_id {
                    continue;
                }
            }
            window(b, wp, vf.d(sx, 0.0, 0.0), 0.7, 0.9, &trim, None);
        }
    }

    // ---- rear wing (L-shape)
    if !stilts && rng.f() < 0.4 && w > 6.0 {
        let ww2 = rng.range(3.4, 4.4);
        let wd2 = rng.range(3.2, 4.5);
        let side = if rng.f() < 0.5 { -1.0 } else { 1.0 };
        let cx = side * (hwid - ww2 * 0.5 - 0.3);
        let cz = -hd - wd2 * 0.5 + 0.8;
        let mut st2 = st;
        st2.pitch = (st.pitch.to_degrees() - 4.0).to_radians();
        let wf = f.sub(cx, 0.0, cz, FRAC_PI_2);
        // plinth for the wing
        let mut g2 = f32::MAX;
        for (x, z) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
            let p = f.p(cx + x * ww2 * 0.5, 0.0, cz + z * wd2 * 0.5);
            g2 = g2.min(lay.h(p.x, p.z));
        }
        let pl = stone(jit(rng, pal::STONE, 0.08));
        f.bmm(b, Vec3::new(cx - ww2 * 0.5 - 0.05, g2 - 0.35 - y0, cz - wd2 * 0.5 - 0.05), Vec3::new(cx + ww2 * 0.5 + 0.05, 0.0, cz + wd2 * 0.5), &pl, 1);
        gable_volume(b, &wf, wd2, ww2, 2.9, &st2, 0.35, 0.3);
        // windows: back and outer side
        window(b, f.p(cx, 1.6, cz - wd2 * 0.5), f.d(0.0, 0.0, -1.0), 0.85, 1.2, &trim, None);
        window(b, f.p(cx + side * ww2 * 0.5, 1.6, cz - wd2 * 0.15), f.d(side, 0.0, 0.0), 0.85, 1.2, &trim, None);
    } else if !stilts && rng.f() < 0.35 {
        // lean-to shed on a side wall
        let side = if rng.f() < 0.5 { -1.0 } else { 1.0 };
        let sd = rng.range(2.6, 3.6);
        let sw = 2.0;
        let x0 = side * hwid;
        let x1 = side * (hwid + sw);
        let zc = rng.range(-0.3, 0.1) * d;
        let shed_wall = wood(jitp(rng, &pal::WEATHERED, 0.08));
        let gl = gmin - 0.3 - y0;
        f.bmm(b, Vec3::new(x0.min(x1), gl, zc - sd * 0.5), Vec3::new(x0.max(x1), 2.2, zc + sd * 0.5), &shed_wall, 1);
        let tin = metal(jit(rng, pal::TIN[1], 0.1)).aux(1.0);
        let a0 = f.p(x0, 2.55, zc - sd * 0.5 - 0.2);
        let a1 = f.p(x0, 2.55, zc + sd * 0.5 + 0.2);
        let c1 = f.p(x1 + side * 0.3, 2.05, zc + sd * 0.5 + 0.2);
        let c0 = f.p(x1 + side * 0.3, 2.05, zc - sd * 0.5 - 0.2);
        let up = Vec3::Y * 0.06;
        b.quadm([a0 + up, a1 + up, c1 + up, c0 + up], &tin, [0.9; 4], Some(Vec3::Y));
        b.quadm([a0, a1, c1, c0], &tin, [0.4; 4], Some(-Vec3::Y));
        f.bx(b, x1 + side * 0.01, 1.0, zc, 0.03, 0.95, 0.45, &painted(jit(rng, [0.25, 0.2, 0.15], 0.2)), 1);
        // firewood stack
        let log = Paint::new(mat::BARK, [0.45, 0.35, 0.25]);
        let lp = f.p(x1 + side * 0.45, 0.0, zc + sd * 0.25);
        let gy = lay.h(lp.x, lp.z);
        for k in 0..3 {
            b.cyl(Vec3::new(lp.x, gy + 0.13 + k as f32 * 0.22, lp.z) - f.z * 0.6, Vec3::new(lp.x, gy + 0.13 + k as f32 * 0.22, lp.z) + f.z * 0.6, 0.11, 6, &log, true);
        }
    }
    b.gy = f32::NEG_INFINITY;
}

fn piling(rng: &mut Rng, bottom: Vec3, len: f32, r: f32) -> Instance {
    let mut i = Instance::new(bottom, rng.range(0.0, TAU), 1.0);
    i.scale = Vec3::new(r * rng.range(0.9, 1.1), len.max(0.2), r * rng.range(0.9, 1.1));
    i.tilt = Vec2::new(rng.range(-0.012, 0.012), rng.range(-0.012, 0.012));
    let k = rng.range(0.8, 1.1);
    i.tint = [pal::PILING[0] * k * 2.0, pal::PILING[1] * k * 2.0, pal::PILING[2] * k * 2.0];
    i.phase = rng.f();
    i
}

// ============================================================================
// Harbour
// ============================================================================

#[derive(Debug)]
struct Harbour {
    bay: Vec2,
    deck_y: f32,
    /// Smoothed boardwalk centre line, cumulative arc length, seaward normals.
    bw: Vec<Vec2>,
    cum: Vec<f32>,
    /// Piers: (start on the boardwalk sea edge, direction, end distance from start, has head)
    piers: Vec<(Vec2, Vec2, f32, f32, bool)>,
    base_a: f32,
    plaza: Vec3,
    roads: Vec<(Vec<Vec2>, f32)>,
}

const BW_HALF: f32 = 2.0;
const PIER_HALF: f32 = 1.5;

impl Harbour {
    fn new(lay: &Layout) -> Self {
        let hb = &lay.harbor;
        let bay = v2(hb.bay_center);
        let deck_y = hb.boardwalk.first().map(|p| p.y).unwrap_or(1.7);
        let mut bw: Vec<Vec2> = hb.boardwalk.iter().map(|p| v2(*p)).collect();
        for _ in 0..3 {
            let prev = bw.clone();
            for i in 1..bw.len().saturating_sub(1) {
                bw[i] = prev[i - 1] * 0.25 + prev[i] * 0.5 + prev[i + 1] * 0.25;
            }
        }
        let mut cum = vec![0.0];
        for i in 1..bw.len() {
            let l = cum[i - 1] + bw[i].distance(bw[i - 1]);
            cum.push(l);
        }
        let inward = (-bay).normalize();
        let base_a = inward.y.atan2(inward.x);
        let r_end = [18.0, 19.0, 8.0, 17.0, 16.5];
        let mut piers = Vec::new();
        for (k, (s, e)) in hb.piers.iter().enumerate() {
            let s2 = v2(*s);
            let dir = (v2(*e) - s2).normalize();
            let r_s = s2.distance(bay);
            let re = r_end[k.min(4)];
            let head = k == 2 || hb.piers.len() < 3 && k == 0;
            let len = (r_s - re).max(8.0);
            // start on the sea edge of the (smoothed) boardwalk
            let (np, nn) = Self::nearest(&bw, s2, bay);
            let edge = np + nn * BW_HALF;
            let z0 = (edge - s2).dot(dir) + 0.03;
            piers.push((s2, dir, z0, len, head));
        }
        let roads = lay.roads.iter().map(|r| (r.pts.iter().map(|p| v2(*p)).collect(), r.width * 0.5)).collect();
        Self { bay, deck_y, bw, cum, piers, base_a, plaza: hb.plaza, roads }
    }

    fn nearest(bw: &[Vec2], p: Vec2, bay: Vec2) -> (Vec2, Vec2) {
        let mut best = (bw[0], f32::MAX, 0);
        for (i, q) in bw.iter().enumerate() {
            let d = q.distance(p);
            if d < best.1 {
                best = (*q, d, i);
            }
        }
        let i = best.2;
        let t = (bw[(i + 1).min(bw.len() - 1)] - bw[i.saturating_sub(1)]).normalize();
        let mut n = Vec2::new(-t.y, t.x);
        if n.dot(bay - best.0) < 0.0 {
            n = -n;
        }
        (best.0, n)
    }

    /// Point, tangent and seaward normal at arc length s.
    fn at(&self, s: f32) -> (Vec2, Vec2, Vec2) {
        let s = s.clamp(0.0, *self.cum.last().unwrap());
        let mut i = 0;
        while i + 2 < self.cum.len() && self.cum[i + 1] < s {
            i += 1;
        }
        let t = ((s - self.cum[i]) / (self.cum[i + 1] - self.cum[i]).max(1e-4)).clamp(0.0, 1.0);
        let p = self.bw[i].lerp(self.bw[i + 1], t);
        let tg = (self.bw[i + 1] - self.bw[i]).normalize();
        let mut n = Vec2::new(-tg.y, tg.x);
        if n.dot(self.bay - p) < 0.0 {
            n = -n;
        }
        (p, tg, n)
    }

    fn len(&self) -> f32 {
        *self.cum.last().unwrap()
    }

    /// Coast radius from the bay centre along angle `a`.
    fn coast_r(&self, a: f32) -> f32 {
        let d = Vec2::new(a.cos(), a.sin());
        let mut r = 20.0;
        while r < 320.0 && coast_s(self.bay.x + d.x * r, self.bay.y + d.y * r) < -0.002 {
            r += 0.5;
        }
        r
    }

    fn road_clear(&self, p: Vec2, margin: f32) -> bool {
        for (pts, hw) in &self.roads {
            for w in pts.windows(2) {
                if (w[0] - p).length_squared() > 2500.0 && (w[1] - p).length_squared() > 2500.0 {
                    continue;
                }
                if seg_dist(p, w[0], w[1]) < hw + margin {
                    return false;
                }
            }
        }
        true
    }

    /// Distance from p to the boardwalk centre line.
    fn bw_dist(&self, p: Vec2) -> f32 {
        self.bw.windows(2).map(|w| seg_dist(p, w[0], w[1])).fold(f32::MAX, f32::min)
    }

    fn pier_near(&self, p: Vec2, margin: f32) -> bool {
        for (s, dir, z0, len, head) in &self.piers {
            let a = *s + *dir * *z0;
            let e = *s + *dir * *len;
            let hw = if *head { 4.6 } else { PIER_HALF };
            if seg_dist(p, a, e) < hw + margin {
                return true;
            }
        }
        false
    }

    // ------------------------------------------------------------------ boardwalk
    fn boardwalk(&self, b: &mut B, lay: &Layout) {
        let mut rng = Rng::new(0xB0A2D);
        let y = self.deck_y;
        let deck = wood(pal::DECK);
        let timber = wood(pal::TIMBER);
        let n = self.bw.len();
        // offset edges at each point
        let edges: Vec<(Vec2, Vec2, Vec2)> = (0..n)
            .map(|i| {
                let t = (self.bw[(i + 1).min(n - 1)] - self.bw[i.saturating_sub(1)]).normalize();
                let mut nn = Vec2::new(-t.y, t.x);
                if nn.dot(self.bay - self.bw[i]) < 0.0 {
                    nn = -nn;
                }
                (self.bw[i] - nn * BW_HALF, self.bw[i] + nn * BW_HALF, nn)
            })
            .collect();
        let p3 = |q: Vec2, yy: f32| Vec3::new(q.x, yy, q.y);
        for i in 0..n - 1 {
            let (l0, r0, n0) = edges[i];
            let (l1, r1, n1) = edges[i + 1];
            let (s0, s1) = (self.cum[i], self.cum[i + 1]);
            let w = 2.0 * BW_HALF;
            // deck top: u along path (across planks), v lateral (grain)
            b.quad(
                [p3(l0, y), p3(r0, y), p3(r1, y), p3(l1, y)],
                [Vec2::new(s0, 0.0), Vec2::new(s0, w), Vec2::new(s1, w), Vec2::new(s1, 0.0)],
                &deck,
                [1.0; 4],
                Some(Vec3::Y),
            );
            b.quadm([p3(l0, y - 0.1), p3(r0, y - 0.1), p3(r1, y - 0.1), p3(l1, y - 0.1)], &deck, [0.4; 4], Some(-Vec3::Y));
            // fascia boards
            let fy = y - 0.3;
            b.quad(
                [p3(r0 + n0 * 0.04, fy), p3(r1 + n1 * 0.04, fy), p3(r1 + n1 * 0.04, y + 0.02), p3(r0 + n0 * 0.04, y + 0.02)],
                [Vec2::new(0.0, s0), Vec2::new(0.0, s1), Vec2::new(0.32, s1), Vec2::new(0.32, s0)],
                &timber,
                [0.8, 0.8, 1.0, 1.0],
                Some(Vec3::new(n0.x, 0.0, n0.y)),
            );
            b.quad(
                [p3(l0 - n0 * 0.04, fy), p3(l1 - n1 * 0.04, fy), p3(l1 - n1 * 0.04, y + 0.02), p3(l0 - n0 * 0.04, y + 0.02)],
                [Vec2::new(0.0, s0), Vec2::new(0.0, s1), Vec2::new(0.32, s1), Vec2::new(0.32, s0)],
                &timber,
                [0.8, 0.8, 1.0, 1.0],
                Some(Vec3::new(-n0.x, 0.0, -n0.y)),
            );
            // joists
            for o in [-1.3f32, 0.0, 1.3] {
                let a = self.bw[i] + n0 * o;
                let c = self.bw[i + 1] + n1 * o;
                b.beam(p3(a, y - 0.22), p3(c, y - 0.22), 0.1, 0.22, &timber.ao(0.6));
            }
        }
        // bents: bearers + pilings + bracing
        let total = self.len();
        let mut s = 1.0;
        let mut k = 0;
        while s < total {
            let (p, _t, nn) = self.at(s);
            let a = p - nn * (BW_HALF + 0.3);
            let c = p + nn * (BW_HALF + 0.3);
            b.beam(p3(a, y - 0.45), p3(c, y - 0.45), 0.2, 0.24, &timber.ao(0.55));
            let mut tops = Vec::new();
            for (side, q) in [(-1.0f32, p - nn * (BW_HALF + 0.12)), (1.0, p + nn * (BW_HALF + 0.12))] {
                let g = lay.h(q.x, q.y);
                if g < y - 0.8 {
                    let top = if side > 0.0 && k % 3 == 0 { y + 0.75 } else { y - 0.3 };
                    b.pilings.push(piling(&mut rng, Vec3::new(q.x, g - 1.0, q.y), top - g + 1.0, 0.16));
                    tops.push((q, g));
                }
            }
            if tops.len() == 2 && k % 2 == 0 {
                let (qa, ga) = tops[0];
                let (qc, gc) = tops[1];
                let lo_a = (ga + 0.25).max(-1.0);
                let lo_c = (gc + 0.25).max(-1.0);
                if y - 0.6 - lo_a.max(lo_c) > 0.6 {
                    let tt = Vec3::new(_t.x, 0.0, _t.y) * 0.17;
                    b.beam(p3(qa, y - 0.6) + tt, p3(qc, lo_c) + tt, 0.07, 0.16, &timber);
                    b.beam(p3(qc, y - 0.6) - tt, p3(qa, lo_a) - tt, 0.07, 0.16, &timber);
                }
            }
            s += 3.0;
            k += 1;
        }
        // steps down to the beach (landward)
        let mut step_s: Vec<f32> = Vec::new();
        for frac in [0.06f32, 0.2, 0.36, 0.5, 0.64, 0.8, 0.94] {
            let s = frac * total;
            let (p, _, nn) = self.at(s);
            let q = p - nn * (BW_HALF + 2.5);
            if lay.h(q.x, q.y) < y - 0.3 && !self.pier_near(p, 1.5) {
                step_s.push(s);
                self.steps(b, lay, s);
            }
        }
        // railings both sides with gaps for piers and steps
        let rope = fabric(pal::ROPE);
        let rail = wood(jit(&mut rng, pal::TIMBER, 0.05));
        for side in [-1.0f32, 1.0] {
            let mut prev: Option<Vec3> = None;
            let mut s = 0.3;
            while s <= total - 0.2 {
                let (p, _, nn) = self.at(s);
                let q = p + nn * side * (BW_HALF - 0.08);
                let gap = if side > 0.0 {
                    self.piers.iter().any(|(ps, _, _, _, _)| ps.distance(p) < PIER_HALF + 1.0)
                } else {
                    step_s.iter().any(|ss| (ss - s).abs() < 1.9)
                };
                if gap {
                    prev = None;
                    s += 0.5;
                    continue;
                }
                let base = p3(q, y);
                b.fbox(base + Vec3::Y * 0.55, Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(0.06, 0.55, 0.06), &rail, 1, 0);
                b.lathe(base + Vec3::Y * 1.1, Vec3::Y, &[(0.07, 0.0), (0.07, 0.03), (0.0, 0.08)], 4, &rail, false, false);
                if let Some(pp) = prev {
                    b.beam(pp + Vec3::Y * 1.02, base + Vec3::Y * 1.02, 0.09, 0.07, &rail);
                    // sagging rope
                    let segs = 4;
                    let mut last = pp + Vec3::Y * 0.6;
                    for k in 1..=segs {
                        let t = k as f32 / segs as f32;
                        let sag = 0.12 * 4.0 * t * (1.0 - t);
                        let cur = pp.lerp(base, t) + Vec3::Y * (0.6 - sag);
                        b.cyl(last, cur, 0.022, 4, &rope, false);
                        last = cur;
                    }
                }
                prev = Some(base);
                s += 2.2;
            }
        }
        // lamps + benches on the land edge
        let mut s = 6.0;
        let mut k = 0;
        while s < total - 3.0 {
            let (p, t, nn) = self.at(s);
            if !step_s.iter().any(|ss| (ss - s).abs() < 2.5) {
                if k % 2 == 0 {
                    lamp_post(b, p3(p - nn * (BW_HALF - 0.35), y), 3.4);
                } else {
                    let bp = p - nn * (BW_HALF - 0.5);
                    bench(b, p3(bp, y), yaw_of(nn));
                    let _ = t;
                }
            }
            s += 7.0;
            k += 1;
        }
    }

    fn steps(&self, b: &mut B, lay: &Layout, s: f32) {
        let (p, _t, nn) = self.at(s);
        let y = self.deck_y;
        let f = Fr::new(Vec3::new(p.x, y, p.y) - Vec3::new(nn.x, 0.0, nn.y) * BW_HALF, yaw_of(-nn));
        let deck = wood(pal::DECK);
        let timber = wood(pal::TIMBER);
        let w = 2.6;
        let mut z = 0.0;
        let mut top = 0.0;
        let mut stringer_end = Vec3::ZERO;
        for _ in 0..14 {
            let q = f.p(0.0, 0.0, z + 0.3);
            let g = lay.h(q.x, q.z) - y;
            let next = top - 0.19;
            if next < g - 0.05 {
                break;
            }
            f.bmm(b, Vec3::new(-w * 0.5, next - 0.05, z), Vec3::new(w * 0.5, next, z + 0.32), &deck, 0);
            top = next;
            z += 0.3;
            stringer_end = Vec3::new(0.0, top - 0.1, z);
        }
        for sx in [-1.0f32, 1.0] {
            b.beam(f.p(sx * (w * 0.5 + 0.04), -0.15, 0.0), f.p(sx * (w * 0.5 + 0.04), stringer_end.y - 0.15, stringer_end.z + 0.1), 0.07, 0.28, &timber);
            // handrail
            let a = f.p(sx * (w * 0.5 + 0.06), 0.95, 0.0);
            let c = f.p(sx * (w * 0.5 + 0.06), stringer_end.y + 0.95, stringer_end.z);
            b.beam(a, c, 0.07, 0.07, &timber);
            let g = lay.h(c.x, c.z);
            b.fbox(Vec3::new(c.x, (c.y + g - 0.3) * 0.5, c.z), f.x, Vec3::Y, f.z, Vec3::new(0.06, (c.y - g + 0.3) * 0.5, 0.06), &timber, 1, 0);
        }
    }

    // ------------------------------------------------------------------ piers
    fn piers(&self, b: &mut B, lay: &Layout, occ: &mut Vec<(Vec2, f32)>) {
        let mut rng = Rng::new(0x9123);
        let y = self.deck_y;
        let deck = wood(jit(&mut rng, pal::DECK, 0.05));
        let timber = wood(pal::TIMBER);
        let iron = metal(pal::IRON);
        for (pi, (s, dir, z0, len, head)) in self.piers.iter().enumerate() {
            let f = Fr::new(Vec3::new(s.x, 0.0, s.y), yaw_of(*dir));
            let head_d = 9.0;
            let head_hw = 4.2;
            let zd1 = if *head { len - head_d } else { *len };
            // deck slab (planks across: grain along x)
            f.bmm(b, Vec3::new(-PIER_HALF, y - 0.1, *z0), Vec3::new(PIER_HALF, y, zd1), &deck, 0);
            if *head {
                f.bmm(b, Vec3::new(-head_hw, y - 0.1, zd1), Vec3::new(head_hw, y, *len), &deck, 0);
                occ.push((v2(f.p(0.0, 0.0, len - head_d * 0.5)), 7.0));
            }
            // joists
            for o in [-1.0f32, 0.0, 1.0] {
                b.beam(f.p(o, y - 0.21, *z0), f.p(o, y - 0.21, zd1), 0.1, 0.22, &timber.ao(0.6));
            }
            // bents
            let mut z = z0 + 1.2;
            let mut k = 0;
            let zend = if *head { zd1 - 0.5 } else { len - 0.15 };
            while z <= zend + 0.01 {
                f.bmm(b, Vec3::new(-PIER_HALF - 0.32, y - 0.55, z - 0.1), Vec3::new(PIER_HALF + 0.32, y - 0.31, z + 0.1), &timber.ao(0.55), 0);
                let mut gs = Vec::new();
                for sx in [-1.0f32, 1.0] {
                    let q = f.p(sx * (PIER_HALF + 0.17), 0.0, z);
                    let g = lay.h(q.x, q.z);
                    let tall = (k + if sx > 0.0 { 0 } else { 1 }) % 3 == 0;
                    let top = if tall { y + 0.85 } else { y - 0.32 };
                    b.pilings.push(piling(&mut rng, Vec3::new(q.x, g - 1.0, q.z), top - g + 1.0, 0.17));
                    gs.push(g);
                }
                let lo = (gs[0].max(gs[1]) + 0.3).max(-1.2);
                if y - 0.6 - lo > 0.8 {
                    for (a, c, off) in [(-1.0f32, 1.0f32, 0.2f32), (1.0, -1.0, -0.2)] {
                        b.beam(f.p(a * (PIER_HALF + 0.17), y - 0.6, z + off), f.p(c * (PIER_HALF + 0.17), lo, z + off), 0.07, 0.16, &timber);
                    }
                }
                z += 3.0;
                k += 1;
            }
            if *head {
                // head grid of pilings + bearers
                let mut z = zd1 + 0.3;
                while z <= len - 0.1 {
                    f.bmm(b, Vec3::new(-head_hw - 0.3, y - 0.55, z - 0.1), Vec3::new(head_hw + 0.3, y - 0.31, z + 0.1), &timber.ao(0.55), 0);
                    for x in [-head_hw - 0.17, -1.4, 1.4, head_hw + 0.17] {
                        let q = f.p(x, 0.0, z);
                        let g = lay.h(q.x, q.z);
                        let top = if x.abs() > 3.0 && rng.f() < 0.4 { y + 0.85 } else { y - 0.32 };
                        b.pilings.push(piling(&mut rng, Vec3::new(q.x, g - 1.0, q.z), top - g + 1.0, 0.17));
                    }
                    z += 2.9;
                }
                for x in [-head_hw + 0.3, 0.0, head_hw - 0.3] {
                    b.beam(f.p(x, y - 0.21, zd1), f.p(x, y - 0.21, *len), 0.1, 0.22, &timber.ao(0.6));
                }
                // fascia around the head
                f.bmm(b, Vec3::new(-head_hw - 0.04, y - 0.3, *len - 0.04), Vec3::new(head_hw + 0.04, y + 0.02, *len + 0.04), &timber, 0);
                self.boathouse(b, &f, *len, head_hw, &mut rng);
            }
            // fascia on the pier sides
            for sx in [-1.0f32, 1.0] {
                f.bmm(b, Vec3::new(sx * (PIER_HALF + 0.02) - 0.03, y - 0.3, *z0), Vec3::new(sx * (PIER_HALF + 0.02) + 0.03, y + 0.02, zd1), &timber, 2);
            }
            // cleats along the edges
            let mut z = z0 + 3.0;
            let mut side = 1.0;
            while z < zd1 - 1.0 {
                let c = f.p(side * (PIER_HALF - 0.2), y, z);
                b.fbox(c + Vec3::Y * 0.03, f.z, Vec3::Y, -f.x, Vec3::new(0.12, 0.03, 0.05), &iron, 0, 0);
                b.fbox(c + Vec3::Y * 0.1, f.z, Vec3::Y, -f.x, Vec3::new(0.2, 0.025, 0.035), &iron, 0, 0);
                z += 5.5;
                side = -side;
            }
            // bollards + lamps + lifebuoy + ladder at the end
            let (ex, ez) = if *head { (head_hw - 0.35, len - 0.35) } else { (PIER_HALF - 0.3, len - 0.3) };
            for sx in [-1.0f32, 1.0] {
                b.lathe(f.p(sx * ex, y, ez), Vec3::Y, &[(0.0, 0.0), (0.17, 0.0), (0.14, 0.05), (0.12, 0.38), (0.19, 0.42), (0.19, 0.5), (0.0, 0.52)], 10, &iron, false, false);
            }
            lamp_post(b, f.p(-PIER_HALF + 0.25, y, if *head { zd1 - 0.5 } else { len - 1.2 }), 3.3);
            if *len - z0 > 14.0 {
                lamp_post(b, f.p(PIER_HALF - 0.25, y, (z0 + zd1) * 0.5), 3.3);
            }
            let lbz = if *head { zd1 - 1.6 } else { len - 2.5 };
            b.fbox(f.p(PIER_HALF - 0.15, y + 0.6, lbz), f.x, Vec3::Y, f.z, Vec3::new(0.05, 0.6, 0.05), &timber, 1, 0);
            lifebuoy(b, f.p(PIER_HALF - 0.08, y + 0.85, lbz), f.d(1.0, 0.0, 0.0));
            // ladder down the side
            let lx = if *head { head_hw + 0.05 } else { PIER_HALF + 0.05 };
            let lz = len - 2.0;
            let g = { let q = f.p(lx, 0.0, lz); lay.h(q.x, q.z) };
            for o in [-0.25f32, 0.25] {
                b.cyl(f.p(lx, y + 0.9, lz + o), f.p(lx, g.max(-2.5), lz + o), 0.025, 6, &metal([0.3, 0.3, 0.29]), false);
            }
            let mut yy = y - 0.3;
            while yy > g.max(-2.5) + 0.2 {
                b.cyl(f.p(lx, yy, lz - 0.25), f.p(lx, yy, lz + 0.25), 0.018, 4, &metal([0.3, 0.3, 0.29]), false);
                yy -= 0.3;
            }
            // cargo on the pier
            if pi % 2 == 1 {
                let zz = z0 + rng.range(3.0, (zd1 - z0 - 2.0).max(3.5));
                for k in 0..3 {
                    crate_box(b, f.p(-0.6 + (k % 2) as f32 * 0.7, y + (k / 2) as f32 * 0.3, zz + (k % 2) as f32 * 0.1), f.yaw + rng.range(-0.2, 0.2), jit(&mut rng, [0.5, 0.42, 0.32], 0.15), false);
                }
                barrel(b, f.p(0.8, y, zz + 1.2), 0.3, 0.85, jit(&mut rng, [0.45, 0.3, 0.2], 0.1));
            }
            // mooring ropes coiled (flat torus)
            let cp = f.p(-PIER_HALF + 0.5, y, z0 + 4.0);
            b.lathe(cp, Vec3::Y, &[(0.12, 0.0), (0.3, 0.0), (0.3, 0.06), (0.12, 0.06), (0.12, 0.0)], 10, &fabric(pal::ROPE), false, false);
        }
    }

    fn boathouse(&self, b: &mut B, f: &Fr, len: f32, head_hw: f32, rng: &mut Rng) {
        let y = self.deck_y;
        // boathouse: gable faces the sea end
        let mut st = Style::random(rng);
        st.wall = wood(jit(rng, pal::WEATHERED[3], 0.05));
        st.vertical_siding = true;
        st.roof = metal(jit(rng, pal::TIN[1], 0.05)).aux(1.0);
        st.trim = painted(pal::TRIM_WHITE);
        st.pitch = 36f32.to_radians();
        let cx = -head_hw + 2.55;
        let cz = len - 4.3;
        let vf = f.sub(cx, y, cz, -FRAC_PI_2); // volume x = -pier z ... ridge along pier axis
        gable_volume(b, &vf, 6.6, 4.6, 3.2, &st, 0.4, 0.35);
        // big doors on the sea end
        let fz = cz + 3.3;
        f.bmm(b, Vec3::new(cx - 1.4, y, fz - 0.05), Vec3::new(cx + 1.4, y + 2.6, fz + 0.01), &wood([0.05, 0.045, 0.04]).ao(0.25), 0);
        f.bmm(b, Vec3::new(cx - 0.2, y + 0.02, fz + 0.02), Vec3::new(cx + 1.55, y + 2.62, fz + 0.08), &painted([0.42, 0.07, 0.05]), 1);
        f.bmm(b, Vec3::new(cx - 1.7, y + 2.64, fz + 0.02), Vec3::new(cx + 1.7, y + 2.74, fz + 0.12), &metal(pal::IRON), 0);
        window(b, f.p(cx, y + 4.2, fz), f.d(0.0, 0.0, 1.0), 0.8, 0.8, &st.trim, None);
        window(b, f.p(cx + 2.3, y + 1.6, cz - 1.0), f.d(1.0, 0.0, 0.0), 0.9, 1.1, &st.trim, None);
        door(b, f.p(cx - 2.3, y, cz - 1.2), f.d(-1.0, 0.0, 0.0), 0.9, 2.0, &painted([0.1, 0.33, 0.35]), &st.trim);
        // fuel shed
        let sx = head_hw - 1.2;
        let sz = len - 2.4;
        let red = painted([0.55, 0.1, 0.06]);
        f.bmm(b, Vec3::new(sx - 0.8, y, sz - 0.9), Vec3::new(sx + 0.8, y + 2.2, sz + 0.9), &red, 1);
        let tin = metal([0.55, 0.56, 0.57]).aux(1.0);
        b.quadm([f.p(sx - 1.0, y + 2.45, sz - 1.1), f.p(sx + 1.0, y + 2.25, sz - 1.1), f.p(sx + 1.0, y + 2.25, sz + 1.1), f.p(sx - 1.0, y + 2.45, sz + 1.1)], &tin, [1.0; 4], Some(Vec3::Y));
        b.quadm([f.p(sx - 1.0, y + 2.4, sz - 1.1), f.p(sx + 1.0, y + 2.2, sz - 1.1), f.p(sx + 1.0, y + 2.2, sz + 1.1), f.p(sx - 1.0, y + 2.4, sz + 1.1)], &tin, [0.4; 4], Some(-Vec3::Y));
        f.bmm(b, Vec3::new(sx - 0.8, y + 2.2, sz - 0.9), Vec3::new(sx + 0.8, y + 2.42, sz + 0.9), &red, 0);
        f.bx(b, sx, y + 1.0, sz - 0.92, 0.42, 0.95, 0.03, &painted([0.8, 0.8, 0.76]), 1);
        // pump
        let pz = sz - 2.2;
        f.bmm(b, Vec3::new(sx - 0.3, y, pz - 0.22), Vec3::new(sx + 0.3, y + 1.35, pz + 0.22), &metal([0.65, 0.08, 0.05]), 1);
        f.bmm(b, Vec3::new(sx - 0.2, y + 1.0, pz + 0.22), Vec3::new(sx + 0.2, y + 1.22, pz + 0.24), &emissive([1.2, 1.6, 1.0]), 0);
        f.bmm(b, Vec3::new(sx - 0.33, y + 1.35, pz - 0.25), Vec3::new(sx + 0.33, y + 1.45, pz + 0.25), &metal([0.85, 0.85, 0.82]), 0);
        let mut last = f.p(sx + 0.3, y + 0.9, pz);
        for k in 1..=5 {
            let t = k as f32 / 5.0;
            let cur = f.p(sx + 0.3 + t * 0.4, y + 0.9 - (t * PI).sin() * 0.6 + t * 0.2 - 0.25 * t, pz - t * 0.3);
            b.cyl(last, cur, 0.025, 5, &metal(pal::IRON), false);
            last = cur;
        }
        for k in 0..2 {
            barrel(b, f.p(sx - 0.2 + k as f32 * 0.62, y, sz + 1.5), 0.29, 0.88, [0.12, 0.25, 0.45]);
        }
    }

    // ------------------------------------------------------------------ market square
    fn market(&self, b: &mut B, lay: &Layout, occ: &mut Vec<(Vec2, f32)>) {
        let mut rng = Rng::new(0x3A3);
        let pl0 = self.plaza;
        let to_bay = (self.bay - v2(pl0)).normalize();
        let (hl, hs) = (8.0, 4.8);
        // the square is not perfectly flat (road grading): sit the hall's
        // floor on the highest ground under it
        let f0 = Fr::new(pl0, yaw_of(to_bay) + FRAC_PI_2);
        let mut gmax = pl0.y;
        for i in 0..=8 {
            for j in 0..=4 {
                let q = f0.p(lerp(-hl - 0.8, hl + 0.8, i as f32 / 8.0), 0.0, lerp(-hs - 0.8, hs + 0.8, j as f32 / 4.0));
                gmax = gmax.max(lay.h(q.x, q.z));
            }
        }
        let pl = Vec3::new(pl0.x, gmax - 0.15, pl0.z);
        let f = Fr::new(pl, f0.yaw);
        occ.push((v2(pl), 14.0));
        let post_h = 4.2;
        let timber = wood([0.42, 0.30, 0.2]);
        b.gy = pl.y;
        // raised stone floor of the hall
        let mut gmin = pl.y;
        for i in 0..=4 {
            for j in 0..=2 {
                let q = f.p(lerp(-hl - 0.8, hl + 0.8, i as f32 / 4.0), 0.0, lerp(-hs - 0.8, hs + 0.8, j as f32 / 2.0));
                gmin = gmin.min(lay.h(q.x, q.z));
            }
        }
        f.bmm(b, Vec3::new(-hl - 0.8, gmin - 0.4 - pl.y, -hs - 0.8), Vec3::new(hl + 0.8, 0.28, hs + 0.8), &stone(pal::STONE), 1);
        b.quadm([f.p(-hl - 0.6, 0.285, hs + 0.6), f.p(hl + 0.6, 0.285, hs + 0.6), f.p(hl + 0.6, 0.285, -hs - 0.6), f.p(-hl - 0.6, 0.285, -hs - 0.6)], &Paint::new(mat::COBBLE, [0.75, 0.72, 0.68]), [1.0; 4], Some(Vec3::Y));
        b.st.foundations.push(([(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)].iter().map(|(x, z)| v2(f.p(x * (hl + 0.8), 0.0, z * (hs + 0.8)))).collect(), gmin - 0.4));
        // steps down from the platform on all four sides
        for (ax, half) in [(Vec2::new(0.0, 1.0), hs + 0.8), (Vec2::new(0.0, -1.0), hs + 0.8), (Vec2::new(1.0, 0.0), hl + 0.8), (Vec2::new(-1.0, 0.0), hl + 0.8)] {
            let side = Vec2::new(ax.y, ax.x);
            let mut top = 0.28;
            let mut z = half;
            for _ in 0..16 {
                let c = ax * (z + 0.17);
                let q = f.p(c.x, 0.0, c.y);
                let g = lay.h(q.x, q.z) - pl.y;
                if top - 0.18 < g {
                    break;
                }
                top -= 0.18;
                let c = ax * (z + 0.17);
                let ext = side * 2.2 + ax * 0.17;
                let lo = Vec3::new(c.x - ext.x.abs(), g - 0.3, c.y - ext.y.abs());
                let hi = Vec3::new(c.x + ext.x.abs(), top, c.y + ext.y.abs());
                f.bmm(b, lo, hi, &stone(pal::STONE), 1);
                z += 0.34;
            }
        }
        for i in 0..5 {
            let x = lerp(-hl, hl, i as f32 / 4.0);
            for sz in [-1.0f32, 1.0] {
                let p = f.p(x, 0.0, sz * hs);
                let g = lay.h(p.x, p.z);
                b.fbox(Vec3::new(p.x, (g - 0.4 + pl.y + 0.3) * 0.5, p.z), f.x, Vec3::Y, f.z, Vec3::new(0.35, (pl.y + 0.3 - g + 0.4) * 0.5, 0.35), &stone(pal::STONE), 1, 0);
                f.bx(b, x, 0.3 + post_h * 0.5, sz * hs, 0.16, post_h * 0.5, 0.16, &timber, 1);
                // knee braces
                b.beam(f.p(x, 0.3 + post_h - 1.0, sz * hs), f.p(x, 0.3 + post_h - 0.1, sz * (hs - 0.9)), 0.1, 0.12, &timber);
            }
            // tie beam + king post
            f.bx(b, x, 0.3 + post_h + 0.12, 0.0, 0.12, 0.14, hs + 0.15, &timber, 2);
            let rise = hs * 30f32.to_radians().tan();
            f.bx(b, x, 0.3 + post_h + 0.26 + rise * 0.5, 0.0, 0.08, rise * 0.5, 0.08, &timber, 1);
            for sz in [-1.0f32, 1.0] {
                b.beam(f.p(x, 0.3 + post_h + 0.3, sz * (hs - 0.4)), f.p(x, 0.3 + post_h + 0.26 + rise * 0.6, sz * 0.1), 0.09, 0.12, &timber);
            }
        }
        for sz in [-1.0f32, 1.0] {
            f.bx(b, 0.0, 0.3 + post_h - 0.1, sz * hs, hl + 0.3, 0.14, 0.12, &timber, 0);
        }
        // roof (gable, tin) -- reuse gable_volume roof by a zero-wall volume
        let st = Style {
            wall: timber,
            vertical_siding: true,
            trim: wood([0.36, 0.26, 0.18]),
            roof: metal([0.17, 0.30, 0.24]).aux(1.0),
            door: timber,
            shutter: None,
            pitch: 30f32.to_radians(),
        };
        let rf = f.sub(0.0, 0.3 + post_h + 0.02, 0.0, 0.0);
        roof_only(b, &rf, 2.0 * hl, 2.0 * hs, &st, 0.9, 0.6);
        // hanging lamps
        for i in 0..4 {
            let x = lerp(-hl + 2.0, hl - 2.0, i as f32 / 3.0);
            let top = f.p(x, 0.3 + post_h + 0.15, 0.0);
            b.cyl(top, top - Vec3::Y * 0.9, 0.01, 4, &metal(pal::IRON), false);
            b.lathe(top - Vec3::Y * 1.2, Vec3::Y, &[(0.0, 0.0), (0.12, 0.05), (0.0, 0.3)], 8, &emissive(pal::LAMP), true, false);
            b.lathe(top - Vec3::Y * 1.0, Vec3::Y, &[(0.0, 0.0), (0.3, 0.0), (0.05, 0.16), (0.0, 0.17)], 10, &metal([0.1, 0.25, 0.2]), false, false);
        }
        // fish stalls
        for i in 0..3 {
            let x = lerp(-hl + 2.6, hl - 2.6, i as f32 / 2.0);
            for sz in [-1.0f32, 1.0] {
                let z = sz * 2.0;
                f.bx(b, x, 0.3 + 0.85, z, 1.2, 0.04, 0.5, &wood([0.55, 0.45, 0.35]), 0);
                for (lx, lz) in [(-1.1f32, -0.4f32), (1.1, -0.4), (-1.1, 0.4), (1.1, 0.4)] {
                    f.bx(b, x + lx, 0.3 + 0.42, z + lz, 0.04, 0.42, 0.04, &timber, 1);
                }
                for k in 0..3 {
                    crate_box(b, f.p(x - 0.75 + k as f32 * 0.75, 0.3 + 0.89, z), f.yaw, jit(&mut rng, [0.5, 0.4, 0.3], 0.1), true);
                }
            }
        }
        // crates, barrels, nets around the square
        for k in 0..10 {
            let a = rng.range(0.0, TAU);
            let r = rng.range(10.5, 13.0);
            let p = v2(pl) + Vec2::new(a.cos(), a.sin()) * r;
            let g = lay.h(p.x, p.y);
            if (p - self.bay).length() > (v2(pl) - self.bay).length() + 6.0 && !self.road_clear(p, 1.5) {
                continue;
            }
            if k % 3 == 0 {
                barrel(b, Vec3::new(p.x, g - 0.02, p.y), 0.3, 0.88, jit(&mut rng, [0.42, 0.3, 0.2], 0.1));
                barrel(b, Vec3::new(p.x + 0.65, g - 0.02, p.y + 0.1), 0.3, 0.88, jit(&mut rng, [0.42, 0.3, 0.2], 0.1));
            } else {
                let yaw = rng.range(0.0, TAU);
                let n = 2 + (rng.f() * 4.0) as i32;
                for c in 0..n {
                    let lvl = c / 2;
                    let off = Fr::new(Vec3::new(p.x, g, p.y), yaw).p((c % 2) as f32 * 0.68 - 0.34, lvl as f32 * 0.3, 0.0);
                    crate_box(b, off, yaw + rng.range(-0.1, 0.1), jit(&mut rng, [0.5, 0.42, 0.32], 0.15), false);
                }
            }
        }
        // net drying racks with hanging nets
        for k in 0..2 {
            let a = PI * 0.5 + k as f32 * PI + rng.range(-0.2, 0.2);
            let rf = Fr::new(f.p(a.cos() * 11.5, 0.0, a.sin() * 6.5), f.yaw + rng.range(-0.3, 0.3));
            let g = lay.h(rf.o.x, rf.o.z);
            let rf = Fr::new(Vec3::new(rf.o.x, g, rf.o.z), rf.yaw);
            for sx in [-1.8f32, 1.8] {
                rf.bx(b, sx, 1.1, 0.0, 0.06, 1.2, 0.06, &timber, 1);
            }
            rf.bx(b, 0.0, 2.25, 0.0, 2.0, 0.05, 0.05, &timber, 0);
            let net = fabric(jit(&mut rng, [0.12, 0.2, 0.15], 0.2)).wind(0.3);
            let n = 8;
            for side in [-1.0f32, 1.0] {
                for i in 0..n {
                    let x0 = lerp(-1.7, 1.7, i as f32 / n as f32);
                    let x1 = lerp(-1.7, 1.7, (i + 1) as f32 / n as f32);
                    let sag = |x: f32| 0.25 * (1.0 - (x / 1.7).powi(2));
                    let p = [
                        rf.p(x0, 2.2, side * 0.04),
                        rf.p(x1, 2.2, side * 0.04),
                        rf.p(x1, 0.5 + sag(x1), side * (0.1 + sag(x1))),
                        rf.p(x0, 0.5 + sag(x0), side * (0.1 + sag(x0))),
                    ];
                    b.quadm(p, &net, [1.0, 1.0, 0.7, 0.7], Some(rf.d(0.0, 0.0, side)));
                }
            }
        }
        // lamps around the square
        for k in 0..4 {
            let a = k as f32 * FRAC_PI_2 + 0.6;
            let p = v2(pl) + Vec2::new(a.cos(), a.sin()) * 12.5;
            lamp_post(b, Vec3::new(p.x, lay.h(p.x, p.y), p.y), 3.6);
        }
        b.gy = f32::NEG_INFINITY;
    }

    // ------------------------------------------------------------------ stilt houses
    fn stilt_houses(&self, b: &mut B, lay: &Layout, occ: &mut Vec<(Vec2, f32)>) {
        let mut rng = Rng::new(0x5711);
        let half_span = 2.1 * 0.5;
        let mut n = 0;
        for (t, inset) in [(-half_span - 0.16, 2.5f32), (half_span + 0.16, 2.5), (-half_span - 0.32, 1.5), (half_span + 0.32, 1.5)] {
            let a = self.base_a + t;
            let r = self.coast_r(a);
            let d = Vec2::new(a.cos(), a.sin());
            let c = self.bay + d * (r - inset);
            if occ.iter().any(|(q, rr)| q.distance(c) < rr + 5.0) || self.bw_dist(c) < 6.0 || self.pier_near(c, 4.0) || !self.road_clear(c, 5.0) {
                continue;
            }
            let yaw = yaw_of(-d);
            let (hw_, hd_) = (rng.range(5.0, 6.2), rng.range(5.0, 6.0));
            house(b, lay, &mut rng, c, yaw, hw_, hd_, 1, true, self.deck_y + 0.45);
            occ.push((c, 5.5));
            n += 1;
        }
        b.st.stilt_houses = n;
    }

    // ------------------------------------------------------------------ village
    fn village(&self, b: &mut B, lay: &Layout, occ: &mut Vec<(Vec2, f32)>) {
        let mut rng = Rng::new(0xF15A);
        let mut placed = 0;
        let plaza = v2(self.plaza);
        // rows: (offset from the coast, angular half span)
        let rows: [(f32, f32); 6] = [(12.5, 1.3), (33.0, 1.25), (54.5, 1.2), (76.0, 1.15), (97.0, 1.1), (118.0, 0.95)];
        let mut cand: Vec<(Vec2, f32, f32, f32, u32)> = Vec::new();
        for (ri, (off, span)) in rows.iter().enumerate() {
            let mut t = -span + rng.range(0.0, 0.05);
            while t < *span {
                let w = if rng.f() < 0.12 { rng.range(9.0, 10.5) } else { rng.range(6.2, 8.6) };
                let dpt = if w > 9.0 { rng.range(8.5, 9.5) } else { rng.range(6.0, 7.8) };
                let a = self.base_a + t;
                let rc = self.coast_r(a);
                let r = rc + off + rng.range(-0.8, 0.8);
                let gap = rng.range(3.5, 6.5);
                t += (w + gap) / r;
                let c = self.bay + Vec2::new(a.cos(), a.sin()) * r;
                let face = (self.bay - c).normalize();
                let yaw = yaw_of(face) + rng.range(-0.07, 0.07);
                let floors = if ri < 2 && rng.f() < 0.4 || w > 9.0 { 2 } else { 1 };
                cand.push((c, yaw, w, dpt, floors));
            }
        }
        // ring around the plaza, facing the square (landward half)
        let mut a = 0.0;
        while a < TAU {
            let w = rng.range(6.5, 8.5);
            let dpt = rng.range(6.5, 8.0);
            let r = 23.0 + dpt * 0.5;
            let c = plaza + Vec2::new(a.cos(), a.sin()) * r;
            a += (w + rng.range(3.0, 5.0)) / r;
            let yaw = yaw_of((plaza - c).normalize());
            cand.push((c, yaw, w, dpt, if rng.f() < 0.5 { 2 } else { 1 }));
        }
        for (c, yaw, w, dpt, floors) in cand {
            let f = Fr::new(Vec3::new(c.x, 0.0, c.y), yaw);
            let rad = 0.5 * (w * w + (dpt + 2.5) * (dpt + 2.5)).sqrt();
            // footprint samples incl. porch
            let mut ok = true;
            let mut gmin = f32::MAX;
            let mut gmax = f32::MIN;
            for i in 0..=2 {
                for j in 0..=3 {
                    let x = lerp(-w * 0.5 - 0.3, w * 0.5 + 0.3, i as f32 / 2.0);
                    let z = lerp(-dpt * 0.5 - 0.3, dpt * 0.5 + 2.8, j as f32 / 3.0);
                    let p = f.p(x, 0.0, z);
                    let q = v2(p);
                    let g = lay.h(q.x, q.y);
                    gmin = gmin.min(g);
                    gmax = gmax.max(g);
                    if coast_s(q.x, q.y) < 0.002 || g < 0.15 {
                        ok = false;
                    }
                    if !self.road_clear(q, 1.4) {
                        ok = false;
                    }
                    if self.bw_dist(q) < BW_HALF + 2.0 {
                        ok = false;
                    }
                }
            }
            if !ok || gmax - gmin > 3.2 {
                continue;
            }
            if c.distance(plaza) < 17.0 + rad * 0.5 {
                continue;
            }
            if occ.iter().any(|(q, rr)| q.distance(c) < rr + rad * 0.95) {
                continue;
            }
            if placed >= 48 {
                break;
            }
            house(b, lay, &mut rng, c, yaw, w, dpt, floors, false, 0.0);
            occ.push((c, rad * 0.95));
            placed += 1;
        }
        b.st.houses = placed;
    }
}

/// Only the roof of a gable volume (for open sheds); frame origin at the wall top.
fn roof_only(b: &mut B, f: &Fr, l: f32, s: f32, st: &Style, oh_e: f32, oh_g: f32) {
    let t = st.pitch.tan();
    let (hl, hs) = (l * 0.5, s * 0.5);
    let th = 0.14;
    let dy = th / st.pitch.cos();
    let ye = -oh_e * t;
    let yr = hs * t;
    let xl = hl + oh_g;
    for sz in [-1.0f32, 1.0] {
        let e0 = f.p(-xl, ye, sz * (hs + oh_e));
        let e1 = f.p(xl, ye, sz * (hs + oh_e));
        let r1 = f.p(xl, yr, 0.0);
        let r0 = f.p(-xl, yr, 0.0);
        let up = Vec3::Y * dy;
        let sl = (hs + oh_e) / st.pitch.cos();
        let uv = [Vec2::ZERO, Vec2::new(2.0 * xl, 0.0), Vec2::new(2.0 * xl, sl), Vec2::new(0.0, sl)];
        b.quad([e0 + up, e1 + up, r1 + up, r0 + up], uv, &st.roof, [0.95, 0.95, 1.0, 1.0], Some(Vec3::Y));
        b.quad([e0, e1, r1, r0], uv, &st.trim, [0.55, 0.55, 0.4, 0.4], Some(-Vec3::Y));
        b.quadm([e0, e1, e1 + up, e0 + up], &st.trim, [0.8; 4], Some(f.d(0.0, 0.0, sz)));
        for sx in [-1.0f32, 1.0] {
            let (ea, ra) = if sx < 0.0 { (e0, r0) } else { (e1, r1) };
            b.quadm([ea, ra, ra + up, ea + up], &st.trim, [0.8; 4], Some(f.d(sx, 0.0, 0.0)));
        }
    }
    f.bx(b, 0.0, yr + dy, 0.0, xl + 0.02, 0.06, 0.13, &st.roof, 0);
}

// ============================================================================
// Lighthouse
// ============================================================================

fn lighthouse_site(lay: &Layout, h: &Harbour) -> Vec2 {
    let mut best = (h.bay + Vec2::new(120.0, 0.0), f32::MIN);
    for ai in 0..240 {
        let a = ai as f32 / 240.0 * TAU;
        let d = Vec2::new(a.cos(), a.sin());
        let mut r = 100.0;
        while r <= 160.0 {
            let p = h.bay + d * r;
            let s = coast_s(p.x, p.y);
            if (0.0..=0.04).contains(&s) && h.road_clear(p, 10.0) {
                // flat enough, and above water over the whole base
                let mut lo = f32::MAX;
                let mut hi = f32::MIN;
                for k in 0..8 {
                    let t = k as f32 / 8.0 * TAU;
                    let q = p + Vec2::new(t.cos(), t.sin()) * 4.5;
                    let g = lay.h(q.x, q.y);
                    lo = lo.min(g);
                    hi = hi.max(g);
                }
                let score = lay.h(p.x, p.y) - (hi - lo) * 1.5 - (r - 130.0).abs() * 0.02;
                if lo > 0.8 && score > best.1 {
                    best = (p, score);
                }
            }
            r += 4.0;
        }
    }
    best.0
}

fn lighthouse(b: &mut B, lay: &Layout, p: Vec2, bay: Vec2) {
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    for k in 0..12 {
        let t = k as f32 / 12.0 * TAU;
        let q = p + Vec2::new(t.cos(), t.sin()) * 4.2;
        lo = lo.min(lay.h(q.x, q.y));
        hi = hi.max(lay.h(q.x, q.y));
    }
    let base = Vec3::new(p.x, hi, p.y);
    b.gy = hi;
    b.st.foundations.push(((0..6).map(|k| p + Vec2::from_angle(k as f32) * 3.9).collect(), lo - 0.6));
    let st = stone([0.7, 0.68, 0.63]);
    let dark = stone([0.5, 0.48, 0.45]);
    // octagonal plinth
    b.lathe(Vec3::new(p.x, lo - 0.6, p.y), Vec3::Y, &[(0.0, 0.0), (4.2, 0.0), (4.2, hi - lo + 1.0), (3.6, hi - lo + 1.3), (0.0, hi - lo + 1.3)], 8, &dark, false, false);
    // tapered tower
    let th = 14.0;
    b.lathe(base + Vec3::Y * 1.3, Vec3::Y, &[(3.1, 0.0), (2.85, th * 0.5), (2.5, th)], 20, &st, true, false);
    // corbelled gallery
    let gy = 1.3 + th;
    b.lathe(base + Vec3::Y * gy, Vec3::Y, &[(2.5, 0.0), (2.75, 0.35), (3.1, 0.6), (3.3, 0.75), (3.3, 0.95), (0.0, 0.95)], 20, &dark, false, false);
    let iron = metal([0.08, 0.1, 0.1]);
    let top = base + Vec3::Y * (gy + 0.95);
    for k in 0..20 {
        let t = k as f32 / 20.0 * TAU;
        let d = Vec3::new(t.cos(), 0.0, t.sin());
        b.cyl(top + d * 3.15, top + d * 3.15 + Vec3::Y * 1.05, 0.03, 4, &iron, false);
    }
    for yy in [0.5f32, 1.05] {
        b.lathe(top + Vec3::Y * (yy - 0.03), Vec3::Y, &[(3.13, 0.0), (3.17, 0.0), (3.17, 0.06), (3.13, 0.06), (3.13, 0.0)], 20, &iron, false, false);
    }
    // lantern room: base drum, glass, lens, cupola
    b.lathe(top, Vec3::Y, &[(0.0, 0.0), (1.7, 0.0), (1.7, 0.9), (1.65, 0.95), (0.0, 0.95)], 16, &metal([0.75, 0.75, 0.72]), false, false);
    let lg = top + Vec3::Y * 0.95;
    b.glass(|b| {
        b.lathe(lg, Vec3::Y, &[(1.55, 0.0), (1.55, 2.0)], 16, &Paint::new(mat::GLASS_CLEAR, [0.85, 0.9, 0.9]), false, false);
    });
    for k in 0..8 {
        let t = k as f32 / 8.0 * TAU;
        let d = Vec3::new(t.cos(), 0.0, t.sin());
        b.cyl(lg + d * 1.56, lg + d * 1.56 + Vec3::Y * 2.0, 0.045, 4, &iron, false);
    }
    b.lathe(lg + Vec3::Y * 0.35, Vec3::Y, &[(0.0, 0.0), (0.45, 0.05), (0.62, 0.65), (0.45, 1.25), (0.0, 1.3)], 12, &emissive([14.0, 12.0, 8.0]), true, false);
    b.cyl(lg, lg + Vec3::Y * 0.35, 0.2, 8, &iron, false);
    let cup = lg + Vec3::Y * 2.0;
    b.lathe(cup, Vec3::Y, &[(0.0, 0.0), (1.85, 0.0), (1.85, 0.12), (1.3, 0.6), (0.6, 1.05), (0.25, 1.2), (0.0, 1.22)], 16, &metal([0.1, 0.12, 0.11]), true, false);
    b.lathe(cup + Vec3::Y * 1.2, Vec3::Y, &[(0.0, 0.0), (0.18, 0.06), (0.22, 0.2), (0.15, 0.36), (0.0, 0.4)], 8, &metal([0.1, 0.12, 0.11]), true, false);
    b.cyl(cup + Vec3::Y * 1.6, cup + Vec3::Y * 2.6, 0.02, 4, &metal([0.6, 0.45, 0.25]), false);
    // door and small windows facing the bay side
    let to_bay = (bay - p).normalize();
    let fwd = Vec3::new(to_bay.x, 0.0, to_bay.y);
    let f = Fr::new(base, yaw_of(to_bay));
    door(b, f.p(0.0, 1.3, 3.08), fwd, 1.0, 2.1, &painted([0.06, 0.18, 0.16]), &stone([0.75, 0.73, 0.68]));
    for (k, yy) in [3.6f32, 7.0, 10.4].iter().enumerate() {
        let ang = k as f32 * 1.9 + 0.8;
        let d = Vec3::new(ang.cos(), 0.0, ang.sin());
        let fr2 = f.d(0.0, 0.0, 1.0);
        let dir = (d + fr2 * 0.0).normalize();
        let rr = lerp(3.1, 2.5, (*yy - 1.3) / th) + 0.0;
        window(b, base + Vec3::Y * *yy + dir * rr, dir, 0.55, 0.9, &stone([0.75, 0.73, 0.68]), None);
    }
    // keeper's cottage beside the tower (landward)
    let side = Vec2::new(-to_bay.y, to_bay.x);
    let cpos = p + side * 9.5 - to_bay * 2.0;
    let mut rng = Rng::new(0x1167);
    if coast_s(cpos.x, cpos.y) > 0.005 {
        house(b, lay, &mut rng, cpos, yaw_of(to_bay), 6.2, 5.2, 1, false, 0.0);
    }
    b.gy = f32::NEG_INFINITY;
}

// ============================================================================
// Stone arch bridges
// ============================================================================

fn bridge(b: &mut B, lay: &Layout, c: Vec3, yaw: f32, span: f32, seed: u64) {
    let mut rng = Rng::new(0xB41D6E + seed);
    let f = Fr::new(Vec3::new(c.x, 0.0, c.z), yaw);
    let y = c.y;
    let hw = 4.0;
    let hl = span * 0.5 + 6.0;
    // water level and bed from the river polyline
    let mut wy = 0.5f32;
    let mut best = f32::MAX;
    for (i, r) in lay.river.iter().enumerate() {
        let d = v2(*r).distance(v2(c));
        if d < best {
            best = d;
            wy = r.y;
            let _ = i;
        }
    }
    let mut bed = wy - 1.5;
    for k in -8..=8 {
        let q = f.p(0.0, 0.0, k as f32 * hl / 8.0);
        bed = bed.min(lay.h(q.x, q.z) - 1.0);
    }
    let yb = bed - 0.5;
    let st = stone(jit(&mut rng, [0.6, 0.57, 0.52], 0.04));
    let ring = stone(jit(&mut rng, [0.68, 0.65, 0.6], 0.04));
    let n = if span > 22.0 { 3 } else { 2 };
    let pw = 2.6;
    let sa = (span - (n - 1) as f32 * pw) / n as f32;
    let crown = y - 0.95;
    let ys = (wy + 0.35).min(crown - 1.2);
    let rise = (crown - ys).min(sa * 0.5).max(0.8);
    let rad = (sa * sa * 0.25 + rise * rise) / (2.0 * rise);
    let yc = ys + rise - rad;
    let zones: Vec<(f32, f32)> = (0..n).map(|i| {
        let z0 = -span * 0.5 + i as f32 * (sa + pw);
        (z0, z0 + sa)
    }).collect();
    let curve = |z: f32, zm: f32| yc + (rad * rad - (z - zm) * (z - zm)).max(0.0).sqrt();
    let arch_segs = 14;
    // profile of the solid's underside along z
    let mut prof: Vec<(f32, f32)> = vec![(-hl, yb)];
    for (z0, z1) in &zones {
        let zm = (z0 + z1) * 0.5;
        prof.push((*z0, yb));
        for k in 0..=arch_segs {
            let z = lerp(*z0, *z1, k as f32 / arch_segs as f32);
            prof.push((z, curve(z, zm)));
        }
        prof.push((*z1, yb));
    }
    prof.push((hl, yb));
    let top = y - 0.02;
    // spandrel faces
    for sx in [-1.0f32, 1.0] {
        for w in prof.windows(2) {
            let (za, la) = w[0];
            let (zb, lb) = w[1];
            if (zb - za).abs() < 1e-4 {
                continue;
            }
            let p = [f.p(sx * hw, la, za), f.p(sx * hw, lb, zb), f.p(sx * hw, top, zb), f.p(sx * hw, top, za)];
            let uv = [Vec2::new(za, la), Vec2::new(zb, lb), Vec2::new(zb, top), Vec2::new(za, top)];
            b.quad(p, uv, &st, [1.0; 4], Some(f.d(sx, 0.0, 0.0)));
        }
        // arch rings (voussoirs), slightly proud
        for (z0, z1) in &zones {
            let zm = (z0 + z1) * 0.5;
            for k in 0..arch_segs {
                let za = lerp(*z0, *z1, k as f32 / arch_segs as f32);
                let zb = lerp(*z0, *z1, (k + 1) as f32 / arch_segs as f32);
                let (ya, yb2) = (curve(za, zm), curve(zb, zm));
                let na = Vec2::new(za - zm, ya - yc).normalize() * 0.6;
                let nb = Vec2::new(zb - zm, yb2 - yc).normalize() * 0.6;
                let o = sx * (hw + 0.07);
                let p = [f.p(o, ya, za), f.p(o, yb2, zb), f.p(o, yb2 + nb.y, zb + nb.x), f.p(o, ya + na.y, za + na.x)];
                let s0 = k as f32 * 0.7;
                b.quad(p, [Vec2::new(s0, 0.0), Vec2::new(s0 + 0.7, 0.0), Vec2::new(s0 + 0.7, 0.6), Vec2::new(s0, 0.6)], &ring, [1.0; 4], Some(f.d(sx, 0.0, 0.0)));
                // outer edge
                b.quadm([f.p(o, ya + na.y, za + na.x), f.p(o, yb2 + nb.y, zb + nb.x), f.p(sx * hw, yb2 + nb.y, zb + nb.x), f.p(sx * hw, ya + na.y, za + na.x)], &ring, [1.0; 4], Some(f.d(0.0, nb.y + na.y, nb.x + na.x)));
                // inner edge (soffit lip)
                b.quadm([f.p(o, ya, za), f.p(o, yb2, zb), f.p(sx * hw, yb2, zb), f.p(sx * hw, ya, za)], &ring, [0.7; 4], Some(f.d(0.0, -(nb.y + na.y), -(nb.x + na.x))));
            }
        }
        // string course
        f.bmm(b, Vec3::new(sx * hw - 0.12, y - 0.4, -hl), Vec3::new(sx * hw + 0.12, y - 0.15, hl), &ring, 2);
    }
    // intrados (arch barrels + pier faces)
    for (z0, z1) in &zones {
        let zm = (z0 + z1) * 0.5;
        let mut pr: Vec<(f32, f32)> = vec![(*z0, yb)];
        for k in 0..=arch_segs {
            let z = lerp(*z0, *z1, k as f32 / arch_segs as f32);
            pr.push((z, curve(z, zm)));
        }
        pr.push((*z1, yb));
        let mut acc = 0.0;
        for w in pr.windows(2) {
            let (za, ya) = w[0];
            let (zb, yb2) = w[1];
            let l = Vec2::new(zb - za, yb2 - ya).length();
            if l < 1e-4 {
                continue;
            }
            let mid = Vec2::new((za + zb) * 0.5, (ya + yb2) * 0.5);
            let hint = Vec2::new(zm, ys - 1.0) - mid;
            let p = [f.p(-hw, ya, za), f.p(hw, ya, za), f.p(hw, yb2, zb), f.p(-hw, yb2, zb)];
            let uv = [Vec2::new(0.0, acc), Vec2::new(2.0 * hw, acc), Vec2::new(2.0 * hw, acc + l), Vec2::new(0.0, acc + l)];
            b.quad(p, uv, &st, [0.55; 4], Some(f.d(0.0, hint.y, hint.x)));
            acc += l;
        }
    }
    // cutwaters on the piers
    for i in 0..n - 1 {
        let zp = zones[i].1 + pw * 0.5;
        for sx in [-1.0f32, 1.0] {
            let yt = ys + 0.9;
            let a = |yy: f32| f.p(sx * hw, yy, zp - pw * 0.5);
            let bq = |yy: f32| f.p(sx * hw, yy, zp + pw * 0.5);
            let cp = |yy: f32| f.p(sx * (hw + 1.7), yy, zp);
            let out = f.d(sx, 0.0, 0.0);
            b.quadm([a(yb), cp(yb), cp(yt), a(yt)], &ring, [1.0; 4], Some(out - f.d(0.0, 0.0, 1.0)));
            b.quadm([cp(yb), bq(yb), bq(yt), cp(yt)], &ring, [1.0; 4], Some(out + f.d(0.0, 0.0, 1.0)));
            let apex = f.p(sx * hw, yt + 1.3, zp);
            b.tri([a(yt), cp(yt), apex], [Vec2::ZERO, Vec2::new(1.7, 0.0), Vec2::new(0.0, 1.3)], &ring, [1.0; 3], Some(out - f.d(0.0, 0.0, 1.0) + Vec3::Y));
            b.tri([cp(yt), bq(yt), apex], [Vec2::ZERO, Vec2::new(1.7, 0.0), Vec2::new(0.0, 1.3)], &ring, [1.0; 3], Some(out + f.d(0.0, 0.0, 1.0) + Vec3::Y));
            // refuge pilaster in the parapet above the pier
            f.bmm(b, Vec3::new(sx * hw - 0.2 * sx.min(0.0) - 0.2 * sx.max(0.0) * 0.0 + if sx > 0.0 { -0.1 } else { -0.6 }, y - 0.15, zp - 1.0), Vec3::new(if sx > 0.0 { hw + 0.6 } else { -hw + 0.1 }, y + 1.05, zp + 1.0), &ring, 1);
        }
    }
    // deck surface, parapets, coping
    f.bmm(b, Vec3::new(-hw + 0.5, y - 0.3, -hl), Vec3::new(hw - 0.5, y - 0.04, hl), &Paint::new(mat::COBBLE, [0.7, 0.68, 0.64]), 1);
    for sx in [-1.0f32, 1.0] {
        f.bmm(b, Vec3::new(sx * hw - 0.25 - 0.25 * sx, y - 0.05, -hl), Vec3::new(sx * hw + 0.25 - 0.25 * sx, y + 0.88, hl), &st, 2);
        f.bmm(b, Vec3::new(sx * hw - 0.29 - 0.25 * sx, y + 0.88, -hl - 0.05), Vec3::new(sx * hw + 0.29 - 0.25 * sx, y + 1.02, hl + 0.05), &ring, 2);
    }
    // abutment end walls (mostly buried)
    for sz in [-1.0f32, 1.0] {
        let p = [f.p(-hw, yb, sz * hl), f.p(hw, yb, sz * hl), f.p(hw, top, sz * hl), f.p(-hw, top, sz * hl)];
        b.quadm(p, &st, [0.8; 4], Some(f.d(0.0, 0.0, sz)));
    }
}

// ============================================================================
// Blast door in the cliff
// ============================================================================

fn blast_door(b: &mut B, lay: &Layout) {
    let d0 = lay.bunker_door;
    // The cliff leans back above the door's ground point, so the portal is
    // pulled 3 m forward to keep the door plane clear of the rock.
    let f = Fr::new(d0, lay.bunker_yaw);
    let f = Fr::new(f.p(0.0, 0.0, 3.0), lay.bunker_yaw);
    let con = concrete([0.62, 0.61, 0.58]);
    let con_d = concrete([0.48, 0.47, 0.45]);
    let steel = metal([0.2, 0.22, 0.23]);
    let steel2 = metal([0.28, 0.3, 0.31]);
    let amber = emissive(pal::AMBER);
    b.gy = d0.y;
    let (ox, oy) = (8.0f32, 12.0f32);
    let zf = 0.6; // front plane
    let zb = -15.0; // back into the cliff
    let zd = -2.2; // door plane
    let lo = -1.0; // below grade
    // opening polygons (x, y)
    let o: [(f32, f32); 6] = [(5.6, 0.0), (5.6, 7.6), (4.2, 9.0), (-4.2, 9.0), (-5.6, 7.6), (-5.6, 0.0)];
    let dpoly: [(f32, f32); 6] = [(4.7, 0.0), (4.7, 7.0), (3.6, 8.1), (-3.6, 8.1), (-4.7, 7.0), (-4.7, 0.0)];
    let fwd = f.d(0.0, 0.0, 1.0);
    // ---- front face ring (inset outer rect, chamfer to the full block)
    let (ix, iy) = (ox - 0.6, oy - 0.6);
    let quads: [[(f32, f32); 4]; 5] = [
        [(5.6, lo), (ix, lo), (ix, 7.6), (5.6, 7.6)],
        [(5.6, 7.6), (ix, 7.6), (ix, iy), (4.2, 9.0)],
        [(4.2, 9.0), (ix, iy), (-ix, iy), (-4.2, 9.0)],
        [(-4.2, 9.0), (-ix, iy), (-ix, 7.6), (-5.6, 7.6)],
        [(-5.6, 7.6), (-ix, 7.6), (-ix, lo), (-5.6, lo)],
    ];
    for q in quads {
        let p = q.map(|(x, y)| f.p(x, y, zf));
        let uv = q.map(|(x, y)| Vec2::new(x, y));
        b.quad(p, uv, &con, [1.0; 4], Some(fwd));
    }
    // chamfer band
    for (a, c, d, e, hint) in [
        ((ix, lo), (ix, iy), (ox, oy), (ox, lo), f.d(1.0, 0.0, 1.0)),
        ((ix, iy), (-ix, iy), (-ox, oy), (ox, oy), f.d(0.0, 1.0, 1.0)),
        ((-ix, iy), (-ix, lo), (-ox, lo), (-ox, oy), f.d(-1.0, 0.0, 1.0)),
    ] {
        let p = [f.p(a.0, a.1, zf), f.p(c.0, c.1, zf), f.p(d.0, d.1, 0.0), f.p(e.0, e.1, 0.0)];
        b.quadm(p, &con_d, [1.0; 4], Some(hint));
    }
    // block sides + top going back into the rock
    for sx in [-1.0f32, 1.0] {
        b.quadm([f.p(sx * ox, lo, 0.0), f.p(sx * ox, lo, zb), f.p(sx * ox, oy, zb), f.p(sx * ox, oy, 0.0)], &con, [1.0; 4], Some(f.d(sx, 0.0, 0.0)));
    }
    b.quadm([f.p(-ox, oy, 0.0), f.p(ox, oy, 0.0), f.p(ox, oy, zb), f.p(-ox, oy, zb)], &con_d, [1.0; 4], Some(Vec3::Y));
    // ---- reveal (chamfered tunnel mouth from the front opening to the door)
    for i in 0..5 {
        let (a, c) = (o[i], o[i + 1]);
        let (da, dc) = (dpoly[i], dpoly[i + 1]);
        let p = [f.p(a.0, a.1, zf), f.p(c.0, c.1, zf), f.p(dc.0, dc.1, zd), f.p(da.0, da.1, zd)];
        let mid = ((a.0 + c.0) * 0.5, (a.1 + c.1) * 0.5);
        let hint = f.d(-mid.0, 4.0 - mid.1, 0.0);
        b.quadm(p, &con_d, [0.85, 0.85, 0.5, 0.5], Some(hint));
    }
    // floor of the mouth + threshold grate
    b.quadm([f.p(-5.6, 0.03, zf), f.p(5.6, 0.03, zf), f.p(4.7, 0.03, zd), f.p(-4.7, 0.03, zd)], &con_d, [0.9, 0.9, 0.5, 0.5], Some(Vec3::Y));
    f.bmm(b, Vec3::new(-5.0, 0.0, zf - 0.8), Vec3::new(5.0, 0.06, zf - 0.3), &metal([0.12, 0.12, 0.12]), 0);
    // ---- the two door leaves
    for sx in [-1.0f32, 1.0] {
        let x_out = sx * 4.7;
        let x_in = sx * 0.03;
        let rect = [f.p(x_in, 0.0, zd), f.p(x_out, 0.0, zd), f.p(x_out, 7.0, zd), f.p(x_in, 7.0, zd)];
        b.quadm(rect, &steel, [0.75, 0.75, 0.65, 0.65], Some(fwd));
        let tp = [f.p(x_in, 7.0, zd), f.p(x_out, 7.0, zd), f.p(sx * 3.6, 8.1, zd), f.p(x_in, 8.1, zd)];
        b.quadm(tp, &steel, [0.6; 4], Some(fwd));
        // raised panels 2 x 3
        for col in 0..2 {
            for row in 0..3 {
                let xc = sx * (0.35 + 1.05 + col as f32 * 2.1);
                let yc = 1.55 + row as f32 * 2.0;
                f.bx(b, xc, yc, zd + 0.08, 0.92, 0.85, 0.08, &steel2, 1);
                f.bx(b, xc, yc, zd + 0.17, 0.7, 0.62, 0.02, &steel, 1);
            }
        }
        // horizontal ribs + edge stiffener
        for yy in [0.6f32, 2.55, 4.55, 6.55] {
            f.bx(b, sx * 2.35, yy, zd + 0.12, 2.3, 0.08, 0.12, &steel, 0);
        }
        f.bx(b, sx * 4.45, 4.0, zd + 0.14, 0.2, 3.95, 0.14, &steel, 0);
        // hinges
        for yy in [1.3f32, 4.0, 6.6] {
            f.bx(b, sx * 4.85, yy, zd + 0.2, 0.22, 0.35, 0.2, &metal([0.15, 0.15, 0.15]), 0);
        }
        // hazard stripes at the bottom
        let yel = metal([0.75, 0.52, 0.04]);
        let blk = metal([0.03, 0.03, 0.03]);
        let mut x = -0.9;
        let mut k = 0;
        while x < 4.7 {
            let pts: [(f32, f32); 4] = [(x, 0.0), (x + 0.45, 0.0), (x + 0.45 + 0.8, 0.8), (x + 0.8, 0.8)];
            let cl = pts.map(|(px, py)| f.p(sx * px.clamp(0.04, 4.65), py + 0.02, zd + 0.205));
            b.quadm(cl, if k % 2 == 0 { &yel } else { &blk }, [0.9; 4], Some(fwd));
            x += 0.45;
            k += 1;
        }
        f.bx(b, sx * 2.35, 0.4, zd + 0.1, 2.32, 0.42, 0.1, &steel2, 1);
    }
    // central locking wheel + seam
    f.bx(b, 0.0, 4.0, zd + 0.06, 0.05, 4.0, 0.06, &metal([0.05, 0.05, 0.05]), 1);
    b.lathe(f.p(0.0, 3.6, zd + 0.05), fwd, &[(0.0, 0.0), (0.95, 0.0), (0.95, 0.18), (0.75, 0.28), (0.3, 0.32), (0.0, 0.34)], 16, &steel2, false, false);
    for k in 0..8 {
        let t = k as f32 / 8.0 * TAU;
        let d = f.d(t.cos(), t.sin(), 0.0);
        b.cyl(f.p(0.0, 3.6, zd + 0.2) + d * 0.78, f.p(0.0, 3.6, zd + 0.32) + d * 0.78, 0.06, 6, &metal([0.6, 0.6, 0.58]), true);
    }
    // ---- amber light strips along the opening edge (front face)
    for i in 0..5 {
        let (a, c) = (o[i], o[i + 1]);
        let pa = Vec2::new(a.0, a.1);
        let pc = Vec2::new(c.0, c.1);
        let dir = (pc - pa).normalize();
        let nrm = Vec2::new(dir.y, -dir.x) * 0.3; // outward from the opening (CW polygon)
        let (pa, pc) = (pa + nrm + dir * 0.1, pc + nrm - dir * 0.1);
        let pa = Vec2::new(pa.x, pa.y.max(0.6));
        b.beam(f.p(pa.x, pa.y, zf + 0.04), f.p(pc.x, pc.y, zf + 0.04), 0.12, 0.06, &amber);
    }
    // strips down the reveal near the door
    for sx in [-1.0f32, 1.0] {
        b.beam(f.p(sx * 4.85, 0.4, zd + 0.35), f.p(sx * 4.85, 6.8, zd + 0.35), 0.08, 0.08, &amber);
    }
    // ---- canopy / lintel over the opening with downlights
    f.bmm(b, Vec3::new(-6.8, 9.55, zf), Vec3::new(6.8, 10.25, zf + 2.4), &con, 0);
    f.bmm(b, Vec3::new(-6.4, 9.5, zf + 2.1), Vec3::new(6.4, 9.56, zf + 2.25), &amber, 0);
    for k in 0..5 {
        let x = -4.8 + k as f32 * 2.4;
        f.bmm(b, Vec3::new(x - 0.35, 9.5, zf + 0.6), Vec3::new(x + 0.35, 9.56, zf + 1.3), &emissive([4.0, 3.6, 3.0]), 0);
    }
    // vent grilles above the canopy
    for sx in [-1.0f32, 1.0] {
        f.bmm(b, Vec3::new(sx * 2.2 - 1.6, 10.5, zf - 0.02), Vec3::new(sx * 2.2 + 1.6, 11.3, zf + 0.04), &metal([0.06, 0.06, 0.06]), 0);
        for k in 0..5 {
            let yy = 10.58 + k as f32 * 0.15;
            f.bmm(b, Vec3::new(sx * 2.2 - 1.55, yy, zf + 0.04), Vec3::new(sx * 2.2 + 1.55, yy + 0.05, zf + 0.12), &steel2, 0);
        }
    }
    // ---- slanted side pylons with amber strips and hazard bands
    for sx in [-1.0f32, 1.0] {
        let (xa, xb) = (sx * 7.2, sx * 9.4);
        let (xl, xr) = (xa.min(xb), xa.max(xb));
        let c = [
            f.p(xl, lo, -0.5),
            f.p(xr, lo, -0.5),
            f.p(xr, 11.0, -0.5),
            f.p(xl, 11.0, -0.5),
            f.p(xl, lo, 3.4),
            f.p(xr, lo, 3.4),
            f.p(xr, 11.0, 1.3),
            f.p(xl, 11.0, 1.3),
        ];
        b.hexa(c, &con);
        // emissive strip on the sloped front
        let xm = (xl + xr) * 0.5;
        let n_front = f.d(0.0, 2.1, 10.0 + 1.0).normalize();
        b.beam(f.p(xm, 1.0, 3.4 - 2.1 * 1.0 / 12.0) + n_front * 0.04, f.p(xm, 10.0, 3.4 - 2.1 * 11.0 / 12.0) + n_front * 0.04, 0.14, 0.05, &amber);
        // hazard band at the base
        f.bmm(b, Vec3::new(xl - 0.03, 0.0, 3.0), Vec3::new(xr + 0.03, 0.9, 3.55), &metal([0.75, 0.52, 0.04]), 1);
        for k in 0..3 {
            let x0 = lerp(xl, xr, k as f32 / 3.0 + 0.08);
            f.bmm(b, Vec3::new(x0, 0.0, 3.56), Vec3::new(x0 + 0.3, 0.9, 3.58), &metal([0.03, 0.03, 0.03]), 1);
        }
        // floodlight on the pylon top
        let fl = f.p(xm, 11.25, 0.5);
        b.fbox(fl, f.x, Vec3::Y, f.z, Vec3::new(0.35, 0.25, 0.3), &metal([0.1, 0.1, 0.1]), 0, 0);
        b.quadm([fl + f.d(-0.3, -0.2, 0.31), fl + f.d(0.3, -0.2, 0.31), fl + f.d(0.3, 0.2, 0.31), fl + f.d(-0.3, 0.2, 0.31)], &emissive([9.0, 8.5, 7.5]), [1.0; 4], Some(fwd));
    }
    // floodlights along the block top
    for x in [-5.5f32, -2.0, 2.0, 5.5] {
        let base = f.p(x, oy, 0.2);
        b.beam(base, base + Vec3::Y * 0.5 + fwd * 0.4, 0.08, 0.08, &metal([0.1, 0.1, 0.1]));
        let head = base + Vec3::Y * 0.55 + fwd * 0.55;
        let ax = f.x;
        let az = (fwd - Vec3::Y * 0.8).normalize();
        let ay = az.cross(ax);
        b.fbox(head, ax, ay, az, Vec3::new(0.32, 0.22, 0.2), &metal([0.1, 0.1, 0.1]), 0, 0);
        let fc = head + az * 0.205;
        b.quadm([fc - ax * 0.28 - ay * 0.18, fc + ax * 0.28 - ay * 0.18, fc + ax * 0.28 + ay * 0.18, fc - ax * 0.28 + ay * 0.18], &emissive([9.0, 8.5, 7.5]), [1.0; 4], Some(az));
    }
    // status lamps beside the door
    for (sx, col) in [(-1.0f32, [0.3, 4.0, 0.6]), (1.0, [5.0, 0.4, 0.2])] {
        f.bx(b, sx * 6.6, 6.0, zf + 0.06, 0.18, 0.18, 0.06, &emissive(col), 0);
    }
    // ---- pipes and cable conduits along the cliff
    let pipe = metal([0.35, 0.33, 0.3]);
    let rust = metal([0.36, 0.2, 0.12]);
    for (k, (yy, r)) in [(2.3f32, 0.18f32), (2.85, 0.12), (3.3, 0.1)].iter().enumerate() {
        let pm = if k == 0 { &rust } else { &pipe };
        let a = f.p(9.4, *yy, 0.6 + k as f32 * 0.35);
        let e = f.p(17.0 + k as f32 * 0.6, *yy, 0.6 + k as f32 * 0.35);
        b.cyl(a, e, *r, 8, pm, false);
        let g = lay.h(e.x, e.z);
        b.cyl(e + Vec3::Y * *r, Vec3::new(e.x, g - 0.3, e.z), *r, 8, pm, false);
        b.lathe(e - f.x * 0.05, Vec3::Y, &[(0.0, -r - 0.05), (r + 0.05, -r - 0.05), (r + 0.05, r + 0.05), (0.0, r + 0.05)], 8, pm, false, false);
        // flanges
        let mut x = 10.5;
        while x < 17.0 {
            b.lathe(f.p(x, *yy, 0.6 + k as f32 * 0.35), f.x, &[(0.0, 0.0), (r + 0.06, 0.0), (r + 0.06, 0.1), (0.0, 0.1)], 8, &pipe, false, false);
            x += 2.2;
        }
    }
    // pipe brackets
    for x in [11.6f32, 14.8] {
        f.bmm(b, Vec3::new(x - 0.08, 0.0, 0.3), Vec3::new(x + 0.08, 3.6, 1.6), &metal([0.15, 0.15, 0.14]), 1);
    }
    // vertical conduits on the front face into the rock
    for x in [-7.75f32, -7.45] {
        b.cyl(f.p(x, 0.0, zf + 0.15), f.p(x, oy + 0.4, zf + 0.15), 0.08, 6, &pipe, false);
        b.cyl(f.p(x, oy + 0.4, zf + 0.15), f.p(x, oy + 0.4, zf - 3.0), 0.08, 6, &pipe, false);
    }
    // cable tray over the top edge
    f.bmm(b, Vec3::new(-7.0, oy, -0.6), Vec3::new(7.0, oy + 0.25, -0.1), &metal([0.4, 0.4, 0.38]), 0);
    // ---- apron
    let (ax0, ax1, az0, az1) = (-11.0f32, 11.0f32, zf, 13.0f32);
    let mut gmin = d0.y;
    for i in 0..=4 {
        for j in 0..=4 {
            let p = f.p(lerp(ax0, ax1, i as f32 / 4.0), 0.0, lerp(az0, az1, j as f32 / 4.0));
            gmin = gmin.min(lay.h(p.x, p.z));
        }
    }
    f.bmm(b, Vec3::new(ax0, gmin - d0.y - 0.4, az0), Vec3::new(ax1, 0.12, az1), &concrete([0.56, 0.55, 0.52]), 1);
    // expansion joints and painted lines
    for k in 1..4 {
        let z = lerp(az0, az1, k as f32 / 4.0);
        f.bmm(b, Vec3::new(ax0, 0.12, z - 0.02), Vec3::new(ax1, 0.125, z + 0.02), &concrete([0.25, 0.25, 0.24]), 1);
    }
    let paint_y = concrete([0.8, 0.6, 0.08]);
    for x in [-5.4f32, 5.4] {
        f.bmm(b, Vec3::new(x - 0.08, 0.12, az0 + 0.6), Vec3::new(x + 0.08, 0.13, az1 - 0.5), &paint_y, 1);
    }
    let mut z = az0 + 1.5;
    while z < az1 - 1.5 {
        f.bmm(b, Vec3::new(-0.08, 0.12, z), Vec3::new(0.08, 0.13, z + 1.2), &paint_y, 1);
        z += 2.4;
    }
    // bollards with hazard bands
    for (x, zz) in [(-10.2f32, 13.8f32), (10.2, 13.8), (-10.2, 7.0), (10.2, 7.0), (-6.8, 14.4), (6.8, 14.4)] {
        let p = f.p(x, 0.12, zz);
        b.lathe(p, Vec3::Y, &[(0.0, 0.0), (0.2, 0.0), (0.2, 0.6), (0.0, 0.62)], 10, &metal([0.75, 0.52, 0.04]), false, false);
        b.lathe(p + Vec3::Y * 0.6, Vec3::Y, &[(0.2, 0.0), (0.2, 0.25), (0.0, 0.32)], 10, &metal([0.03, 0.03, 0.03]), false, false);
        b.lathe(p + Vec3::Y * 0.35, Vec3::Y, &[(0.205, 0.0), (0.205, 0.12)], 10, &emissive([3.0, 1.4, 0.3]), false, false);
    }
    b.gy = f32::NEG_INFINITY;
    let rx = 9.5;
    b.st.foundations.push((vec![v2(f.p(-rx, 0.0, zb)), v2(f.p(rx, 0.0, zb)), v2(f.p(rx, 0.0, az1)), v2(f.p(-rx, 0.0, az1))], d0.y + lo));
}

// ============================================================================
// Fire lookout tower
// ============================================================================

fn lookout(b: &mut B, lay: &Layout) {
    let base = lay.lookout;
    let mut gmin = f32::MAX;
    let (hb, ht, hc) = (3.6f32, 2.0f32, 18.0f32);
    let f0 = Fr::new(Vec3::new(base.x, 0.0, base.z), 0.35);
    let cs = [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    for (x, z) in cs {
        let p = f0.p(x * hb, 0.0, z * hb);
        gmin = gmin.min(lay.h(p.x, p.z));
    }
    let gy = gmin;
    let f = Fr::new(Vec3::new(base.x, gy, base.z), 0.35);
    b.gy = gy;
    let leg = wood([0.36, 0.26, 0.17]);
    let brace = wood([0.42, 0.31, 0.21]);
    let deck = wood(pal::DECK);
    let half = |y: f32| lerp(hb, ht, y / hc);
    // footings + legs
    for (x, z) in cs {
        let p = f.p(x * hb, 0.0, z * hb);
        let g = lay.h(p.x, p.z);
        b.fbox(Vec3::new(p.x, (g - 0.6 + g + 0.4) * 0.5, p.z), f.x, Vec3::Y, f.z, Vec3::new(0.5, 0.5, 0.5), &concrete([0.6, 0.6, 0.58]), 1, 0);
        let top = f.p(x * ht, hc, z * ht);
        b.beam(Vec3::new(p.x, g + 0.35, p.z), top, 0.32, 0.32, &leg);
    }
    b.st.foundations.push((cs.iter().map(|(x, z)| v2(f.p(x * (hb + 0.5), 0.0, z * (hb + 0.5)))).collect(), gy - 0.6));
    let levels = [0.6f32, 5.0, 9.4, 13.8, hc];
    for (li, &yl) in levels.iter().enumerate() {
        let s = half(yl);
        for k in 0..4 {
            let (ax, az) = cs[k];
            let (bx, bz) = cs[(k + 1) % 4];
            b.beam(f.p(ax * s, yl, az * s), f.p(bx * s, yl, bz * s), 0.14, 0.22, &brace);
            if li + 1 < levels.len() {
                let yn = levels[li + 1];
                let sn = half(yn);
                let off = 0.18;
                let o = |x: f32, z: f32| f.d(x, 0.0, z) * off;
                let mid = f.d((ax + bx) * 0.5, 0.0, (az + bz) * 0.5);
                let _ = o;
                b.beam(f.p(ax * s, yl, az * s) + mid * off, f.p(bx * sn, yn, bz * sn) + mid * off, 0.1, 0.16, &brace);
                b.beam(f.p(bx * s, yl, bz * s) + mid * off, f.p(ax * sn, yn, az * sn) + mid * off, 0.1, 0.16, &brace);
            }
        }
    }
    // zigzag stairs: 8 flights with landings
    let flights = 8;
    let rise = (hc - 0.6) / flights as f32;
    let run = 2.4;
    let sw = 0.85;
    for k in 0..flights {
        let y0 = 0.6 + k as f32 * rise;
        let dirz = if k % 2 == 0 { 1.0 } else { -1.0 };
        let x = if k % 2 == 0 { 0.45 } else { -0.45 };
        let z0 = -dirz * run * 0.5;
        let nsteps = 11;
        for s in 0..nsteps {
            let t = (s as f32 + 0.5) / nsteps as f32;
            f.bx(b, x, y0 + rise * t, z0 + dirz * run * t, sw * 0.5, 0.03, 0.13, &deck, 0);
        }
        for sx in [-1.0f32, 1.0] {
            let xs = x + sx * (sw * 0.5 + 0.03);
            b.beam(f.p(xs, y0 - 0.1, z0), f.p(xs, y0 + rise - 0.1, z0 + dirz * run), 0.05, 0.22, &brace);
        }
        // handrail on the outer side
        let xs = x + (if k % 2 == 0 { 1.0 } else { -1.0 }) * (sw * 0.5 + 0.05);
        b.beam(f.p(xs, y0 + 0.9, z0), f.p(xs, y0 + rise + 0.9, z0 + dirz * run), 0.05, 0.06, &brace);
        b.beam(f.p(xs, y0, z0), f.p(xs, y0 + 0.95, z0), 0.05, 0.05, &brace);
        // landing at the top of the flight
        let zl = z0 + dirz * (run + 0.45);
        f.bx(b, 0.0, y0 + rise - 0.05, zl, 0.95, 0.05, 0.45, &deck, 0);
        for sx in [-0.9f32, 0.9] {
            f.bx(b, sx, (y0 + rise) * 0.5, zl, 0.06, (y0 + rise) * 0.5, 0.06, &brace, 1);
        }
    }
    // cabin platform + catwalk
    let pd = 2.7;
    f.bx(b, 0.0, hc + 0.1, 0.0, pd, 0.1, pd, &deck, 0);
    for sx in [-1.0f32, 1.0] {
        b.beam(f.p(sx * pd, hc - 0.3, -pd), f.p(sx * pd, hc - 0.3, pd), 0.15, 0.2, &brace);
        b.beam(f.p(-pd, hc - 0.3, sx * pd), f.p(pd, hc - 0.3, sx * pd), 0.15, 0.2, &brace);
    }
    let yrail = hc + 0.2;
    for k in 0..4 {
        let (ax, az) = cs[k];
        let (bx, bz) = cs[(k + 1) % 4];
        let pa = f.p(ax * (pd - 0.05), yrail, az * (pd - 0.05));
        let pb = f.p(bx * (pd - 0.05), yrail, bz * (pd - 0.05));
        for t in 0..5 {
            let q = pa.lerp(pb, t as f32 / 5.0);
            b.fbox(q + Vec3::Y * 0.5, f.x, Vec3::Y, f.z, Vec3::new(0.05, 0.5, 0.05), &brace, 1, 0);
        }
        b.beam(pa + Vec3::Y * 1.0, pb + Vec3::Y * 1.0, 0.08, 0.07, &brace);
        b.beam(pa + Vec3::Y * 0.5, pb + Vec3::Y * 0.5, 0.05, 0.05, &brace);
    }
    // cabin
    let cw = 1.9;
    let yb = hc + 0.2;
    let wall = painted([0.32, 0.24, 0.16]);
    for k in 0..4 {
        let (ax, az) = cs[k];
        let (bx, bz) = cs[(k + 1) % 4];
        let pa = f.p(ax * cw, yb, az * cw);
        let pb = f.p(bx * cw, yb, bz * cw);
        let out = f.d((ax + bx) * 0.5, 0.0, (az + bz) * 0.5).normalize();
        b.quadm([pa, pb, pb + Vec3::Y * 1.0, pa + Vec3::Y * 1.0], &wall, [0.8, 0.8, 1.0, 1.0], Some(out));
        b.quadm([pa + Vec3::Y * 2.15, pb + Vec3::Y * 2.15, pb + Vec3::Y * 2.5, pa + Vec3::Y * 2.5], &wall, [1.0, 1.0, 0.6, 0.6], Some(out));
        let g = Paint::new(mat::GLASS_DARK, [0.6, 0.65, 0.7]);
        b.quadm([pa + Vec3::Y * 1.0, pb + Vec3::Y * 1.0, pb + Vec3::Y * 2.15, pa + Vec3::Y * 2.15], &g, [1.0; 4], Some(out));
        for t in 0..=3 {
            let q = pa.lerp(pb, t as f32 / 3.0) + out * 0.03;
            b.fbox(q + Vec3::Y * 1.575, out.cross(Vec3::Y).normalize(), Vec3::Y, -out, Vec3::new(0.05, 0.6, 0.04), &painted(pal::TRIM_WHITE), 0, 0);
        }
        b.beam(pa + out * 0.06 + Vec3::Y * 1.0, pb + out * 0.06 + Vec3::Y * 1.0, 0.12, 0.06, &painted(pal::TRIM_WHITE));
        let _ = (bx, bz);
    }
    // pyramid roof
    let roof = metal([0.18, 0.3, 0.22]).aux(1.0);
    let ry = yb + 2.5;
    let ro = cw + 0.55;
    let apex = f.p(0.0, ry + 1.7, 0.0);
    for k in 0..4 {
        let (ax, az) = cs[k];
        let (bx, bz) = cs[(k + 1) % 4];
        let pa = f.p(ax * ro, ry - 0.25, az * ro);
        let pb = f.p(bx * ro, ry - 0.25, bz * ro);
        let up = Vec3::Y * 0.1;
        b.tri([pa + up, pb + up, apex + up], [Vec2::ZERO, Vec2::new(2.0 * ro, 0.0), Vec2::new(ro, 2.4)], &roof, [1.0; 3], Some(Vec3::Y));
        b.tri([pa, pb, apex], [Vec2::ZERO, Vec2::new(2.0 * ro, 0.0), Vec2::new(ro, 2.4)], &wall, [0.5; 3], Some(-Vec3::Y));
        b.quadm([pa, pb, pb + up, pa + up], &wall, [0.8; 4], Some(f.d((ax + bx) * 0.5, 0.0, (az + bz) * 0.5)));
    }
    b.cyl(apex, apex + Vec3::Y * 1.4, 0.025, 4, &metal([0.6, 0.45, 0.25]), false);
    b.lathe(apex + Vec3::Y * 0.05, Vec3::Y, &[(0.0, 0.0), (0.12, 0.0), (0.12, 0.2), (0.0, 0.25)], 6, &roof, false, false);
    b.gy = f32::NEG_INFINITY;
}

// ============================================================================
// Weather spire
// ============================================================================

fn spire(b: &mut B, lay: &Layout) {
    let base = lay.spire;
    let h = 35.0;
    let rb = 2.4;
    let rt = 0.5;
    let legs = 3;
    let leg_pt = |k: usize, y: f32| {
        let a = FRAC_PI_2 + k as f32 / legs as f32 * TAU;
        let r = lerp(rb, rt, y / h);
        Vec3::new(base.x + a.cos() * r, 0.0, base.z + a.sin() * r)
    };
    let mut gy = f32::MAX;
    for k in 0..legs {
        let p = leg_pt(k, 0.0);
        gy = gy.min(lay.h(p.x, p.z));
    }
    b.gy = gy;
    let red = metal([0.55, 0.06, 0.04]);
    let white = metal([0.8, 0.8, 0.78]);
    let galv = metal([0.6, 0.62, 0.62]);
    // footings
    for k in 0..legs {
        let p = leg_pt(k, 0.0);
        let g = lay.h(p.x, p.z);
        b.fbox(Vec3::new(p.x, (g - 0.8 + gy + 0.5) * 0.5, p.z), Vec3::X, Vec3::Y, Vec3::Z, Vec3::new(0.55, (gy + 0.5 - g + 0.8) * 0.5, 0.55), &concrete([0.6, 0.6, 0.58]), 1, 0);
    }
    b.st.foundations.push(((0..legs).map(|k| { let p = leg_pt(k, 0.0); Vec2::new(p.x, p.z) }).collect(), gy - 0.8));
    let at = |k: usize, y: f32| {
        let p = leg_pt(k, y);
        Vec3::new(p.x, gy + 0.5 + y, p.z)
    };
    let step = 2.5;
    let n = (h / step) as usize;
    for i in 0..n {
        let y0 = i as f32 * step;
        let y1 = y0 + step;
        let pa = if (i / 2) % 2 == 0 { &red } else { &white };
        for k in 0..legs {
            let kn = (k + 1) % legs;
            b.cyl(at(k, y0), at(k, y1), 0.08, 6, pa, false);
            b.cyl(at(k, y1), at(kn, y1), 0.035, 4, pa, false);
            if i % 2 == 0 {
                b.cyl(at(k, y0), at(kn, y1), 0.03, 4, pa, false);
            } else {
                b.cyl(at(kn, y0), at(k, y1), 0.03, 4, pa, false);
            }
        }
    }
    // climbing ladder on one leg
    let lp0 = at(0, 0.0);
    let lp1 = at(0, h);
    b.cyl(lp0 + Vec3::Y * 0.3, lp1, 0.02, 4, &galv, false);
    // top mast with anemometer, vane and the red light
    let top = Vec3::new(base.x, gy + 0.5 + h, base.z);
    b.cyl(top, top + Vec3::Y * 3.0, 0.06, 6, &galv, false);
    let am = top + Vec3::Y * 2.6;
    for k in 0..3 {
        let a = k as f32 / 3.0 * TAU;
        let d = Vec3::new(a.cos(), 0.0, a.sin());
        b.cyl(am, am + d * 0.38, 0.012, 4, &galv, false);
        let cup = am + d * 0.38;
        let tang = Vec3::new(-d.z, 0.0, d.x);
        b.lathe(cup, tang, &[(0.0, -0.05), (0.06, -0.03), (0.075, 0.03), (0.0, 0.0)], 8, &white, true, false);
    }
    b.lathe(am + Vec3::Y * 0.02, Vec3::Y, &[(0.0, 0.0), (0.05, 0.0), (0.05, 0.08), (0.0, 0.1)], 6, &galv, false, false);
    let vane = top + Vec3::Y * 2.1;
    b.beam(vane - Vec3::X * 0.4, vane + Vec3::X * 0.6, 0.02, 0.02, &galv);
    b.quadm([vane + Vec3::new(0.4, -0.12, 0.0), vane + Vec3::new(0.62, -0.12, 0.0), vane + Vec3::new(0.62, 0.14, 0.0), vane + Vec3::new(0.4, 0.06, 0.0)], &white, [1.0; 4], Some(Vec3::Z));
    b.quadm([vane + Vec3::new(0.4, -0.12, 0.0), vane + Vec3::new(0.62, -0.12, 0.0), vane + Vec3::new(0.62, 0.14, 0.0), vane + Vec3::new(0.4, 0.06, 0.0)], &white, [1.0; 4], Some(-Vec3::Z));
    let light = top + Vec3::Y * 3.05;
    b.lathe(light, Vec3::Y, &[(0.0, 0.0), (0.1, 0.0), (0.12, 0.1), (0.08, 0.2), (0.0, 0.22)], 8, &emissive([14.0, 0.6, 0.3]), true, false);
    for k in [0usize, 1, 2] {
        let p = at(k, 18.0);
        let d = (p - Vec3::new(base.x, p.y, base.z)).normalize() * 0.12;
        b.lathe(p + d, Vec3::Y, &[(0.0, -0.06), (0.08, -0.04), (0.08, 0.06), (0.0, 0.1)], 6, &emissive([10.0, 0.5, 0.2]), true, false);
    }
    // dish antennas
    for (k, y, az) in [(1usize, 22.0f32, 0.9f32), (2, 16.0, -1.4), (0, 26.0, 2.6)] {
        let p = at(k, y);
        let out = Vec3::new(az.cos(), 0.0, az.sin());
        let mount = p + out * 0.6;
        b.cyl(p, mount, 0.05, 6, &galv, false);
        let r = if k == 2 { 0.9 } else { 0.6 };
        b.lathe(mount, out, &[(0.0, -0.03), (r * 0.5, 0.0), (r, r * 0.22), (r * 1.02, r * 0.27), (r * 0.5, r * 0.07), (0.0, 0.03)], 16, &white, true, false);
        b.cyl(mount, mount + out * r * 0.7, 0.025, 4, &galv, false);
        b.lathe(mount + out * r * 0.7, out, &[(0.0, 0.0), (0.06, 0.0), (0.06, 0.12), (0.0, 0.12)], 6, &metal([0.2, 0.2, 0.2]), false, false);
    }
    // equipment hut
    let hf = Fr::new(Vec3::new(base.x, 0.0, base.z), 0.4);
    let hc = hf.p(0.0, 0.0, 6.5);
    let mut hg = f32::MAX;
    let mut hgmax = f32::MIN;
    for (x, z) in [(-2.2f32, -1.7f32), (2.2, -1.7), (2.2, 1.7), (-2.2, 1.7)] {
        let p = hf.p(x, 0.0, 6.5 + z);
        hg = hg.min(lay.h(p.x, p.z));
        hgmax = hgmax.max(lay.h(p.x, p.z));
    }
    b.gy = hg;
    let ff = Fr::new(Vec3::new(hc.x, hgmax + 0.2, hc.z), 0.4);
    ff.bmm(b, Vec3::new(-2.05, hg - 0.4 - ff.o.y, -1.55), Vec3::new(2.05, 0.0, 1.55), &concrete([0.5, 0.5, 0.48]), 1);
    b.st.foundations.push(([(-2.05f32, -1.55f32), (2.05, -1.55), (2.05, 1.55), (-2.05, 1.55)].iter().map(|(x, z)| v2(ff.p(*x, 0.0, *z))).collect(), hg - 0.4));
    ff.bmm(b, Vec3::new(-2.0, 0.0, -1.5), Vec3::new(2.0, 2.6, 1.5), &concrete([0.66, 0.65, 0.62]), 1);
    ff.bmm(b, Vec3::new(-2.15, 2.6, -1.65), Vec3::new(2.15, 2.8, 1.65), &concrete([0.55, 0.55, 0.53]), 0);
    ff.bmm(b, Vec3::new(-0.5, 0.05, 1.5), Vec3::new(0.5, 2.15, 1.56), &metal([0.4, 0.45, 0.45]), 1);
    ff.bmm(b, Vec3::new(0.6, 1.6, 1.5), Vec3::new(1.4, 2.2, 1.6), &metal([0.2, 0.2, 0.2]), 0);
    ff.bx(b, 0.0, 2.45, 1.62, 0.12, 0.08, 0.04, &emissive([4.0, 3.5, 2.5]), 0);
    ff.bmm(b, Vec3::new(2.0, 0.3, -0.6), Vec3::new(2.7, 1.1, 0.6), &metal([0.75, 0.76, 0.74]), 1);
    for k in 0..4 {
        ff.bmm(b, Vec3::new(2.71, 0.4 + k as f32 * 0.17, -0.5), Vec3::new(2.73, 0.48 + k as f32 * 0.17, 0.5), &metal([0.1, 0.1, 0.1]), 0);
    }
    // cable tray to the tower
    let tray0 = ff.p(0.0, 2.3, -1.5);
    let tray1 = at(2, 2.3).lerp(at(1, 2.3), 0.5);
    b.beam(tray0, tray1, 0.3, 0.08, &galv);
    let mid = tray0.lerp(tray1, 0.5);
    let g = lay.h(mid.x, mid.z);
    b.cyl(Vec3::new(mid.x, g - 0.3, mid.z), mid, 0.05, 6, &galv, false);
    b.gy = f32::NEG_INFINITY;
}

// ============================================================================
// SW surf beach
// ============================================================================

/// Surfboard lying in the plane spanned by `along` and `side` (deck normal = up).
#[allow(clippy::too_many_arguments)]
fn surfboard(b: &mut B, c: Vec3, along: Vec3, up: Vec3, len: f32, wid: f32, col: [f32; 3], nose_pointy: bool) {
    let along = along.normalize();
    let side = up.cross(along).normalize();
    let up = along.cross(side);
    let nl = 10;
    let nw = 4;
    let pa = Paint::new(mat::GLOSS_PAINT, col);
    let stripe = Paint::new(mat::GLOSS_PAINT, [0.85, 0.85, 0.82]);
    let shape = |u: f32| {
        // u in -1 (tail) .. 1 (nose)
        let w = if u > 0.0 { (1.0 - u.powf(if nose_pointy { 1.6 } else { 2.6 })).max(0.0).sqrt() } else { (1.0 - (u.abs() * 0.92).powf(3.0)).sqrt() };
        w.max(0.06)
    };
    let pos = |u: f32, v: f32, s: f32| {
        let w = shape(u) * wid * 0.5;
        let t = 0.035 * shape(u) * (1.0 - v * v * 0.7);
        let rocker = 0.05 * (u * 1.2).powi(4);
        c + along * (u * len * 0.5) + side * (v * w) + up * (s * t + rocker)
    };
    for s in [-1.0f32, 1.0] {
        let start = b.m.vertices.len() as u32;
        for i in 0..=nl {
            let u = -1.0 + 2.0 * i as f32 / nl as f32;
            for j in 0..=nw {
                let v = -1.0 + 2.0 * j as f32 / nw as f32;
                let p = pos(u, v, s);
                let n = (up * s + side * v * 0.25).normalize();
                let paint = if s > 0.0 && j == nw / 2 && i > 1 && i < nl - 1 { &stripe } else { &pa };
                b.vx(p, n, Vec2::new(u * len * 0.5, v * wid * 0.5), paint, if s > 0.0 { 1.0 } else { 0.6 });
            }
        }
        for i in 0..nl {
            for j in 0..nw {
                let a = start + (i * (nw + 1) + j) as u32;
                let bb = a + 1;
                let cc = a + (nw + 1) as u32 + 1;
                let d = a + (nw + 1) as u32;
                if s > 0.0 {
                    b.m.quad_idx(a, d, cc, bb);
                } else {
                    b.m.quad_idx(a, bb, cc, d);
                }
            }
        }
    }
    // rails (edges)
    for (j, sgn) in [(0, -1.0f32), (nw, 1.0)] {
        let v = -1.0 + 2.0 * j as f32 / nw as f32;
        for i in 0..nl {
            let u0 = -1.0 + 2.0 * i as f32 / nl as f32;
            let u1 = -1.0 + 2.0 * (i + 1) as f32 / nl as f32;
            b.quadm([pos(u0, v, -1.0), pos(u1, v, -1.0), pos(u1, v, 1.0), pos(u0, v, 1.0)], &pa, [0.9; 4], Some(side * sgn));
        }
    }
}

fn surf_beach(b: &mut B, lay: &Layout) {
    let mut rng = Rng::new(0x5EAF);
    let wl = v2(lay.surf_beach);
    let sea = lay.surf_dir.normalize();
    let inl = -sea;
    let tan = Vec2::new(-sea.y, sea.x);
    let ground = |p: Vec2| lay.h(p.x, p.y);
    // ---- shack / cafe ~42 m inland
    let sp = wl + inl * 42.0;
    let yaw = yaw_of(sea);
    let f0 = Fr::new(Vec3::new(sp.x, 0.0, sp.y), yaw);
    let (hw, hd) = (4.5f32, 3.2f32);
    let deck_d = 3.0;
    let mut gmin = f32::MAX;
    let mut gmax = f32::MIN;
    for i in 0..=3 {
        for j in 0..=3 {
            let p = f0.p(lerp(-hw - 0.4, hw + 0.4, i as f32 / 3.0), 0.0, lerp(-hd - 0.4, hd + deck_d + 0.4, j as f32 / 3.0));
            gmin = gmin.min(lay.h(p.x, p.z));
            gmax = gmax.max(lay.h(p.x, p.z));
        }
    }
    let y0 = gmax + 0.6;
    b.gy = gmin;
    let f = Fr::new(Vec3::new(sp.x, y0, sp.y), yaw);
    b.st.foundations.push(([(-hw, -hd), (hw, -hd), (hw, hd + deck_d), (-hw, hd + deck_d)].iter().map(|(x, z)| v2(f.p(*x, 0.0, *z))).collect(), gmin - 0.6));
    // posts
    for i in 0..4 {
        for j in 0..4 {
            let x = lerp(-hw + 0.2, hw - 0.2, i as f32 / 3.0);
            let z = lerp(-hd + 0.2, hd + deck_d - 0.2, j as f32 / 3.0);
            let p = f.p(x, 0.0, z);
            let g = lay.h(p.x, p.z) - 0.6;
            b.fbox(Vec3::new(p.x, (g + y0 - 0.15) * 0.5, p.z), f.x, Vec3::Y, f.z, Vec3::new(0.11, (y0 - 0.15 - g) * 0.5, 0.11), &wood(pal::TIMBER), 1, 0);
        }
    }
    let deck = wood([0.55, 0.47, 0.38]);
    f.bmm(b, Vec3::new(-hw, -0.2, -hd), Vec3::new(hw, 0.0, hd + deck_d), &deck, 0);
    // walls: teal-painted boards, front with a serving hatch
    let wall = painted([0.12, 0.42, 0.42]);
    let st = Style { wall, vertical_siding: true, trim: painted(pal::TRIM_WHITE), roof: metal([0.4, 0.22, 0.13]).aux(1.0), door: painted([0.85, 0.55, 0.1]), shutter: None, pitch: 0.2 };
    let wh = 2.9;
    let wq = |b: &mut B, p: [Vec3; 4], n: Vec3| b.quadm(p, &st.wall, [1.0, 1.0, 0.65, 0.65], Some(n));
    wq(b, [f.p(hw, 0.0, -hd), f.p(-hw, 0.0, -hd), f.p(-hw, wh + 0.6, -hd), f.p(hw, wh + 0.6, -hd)], -f.z);
    for sx in [-1.0f32, 1.0] {
        let p = [f.p(sx * hw, 0.0, -hd), f.p(sx * hw, 0.0, hd), f.p(sx * hw, wh, hd), f.p(sx * hw, wh + 0.6, -hd)];
        b.quadm(p, &st.wall, [1.0, 1.0, 0.65, 0.65], Some(f.d(sx, 0.0, 0.0)));
    }
    // front wall pieces around the hatch (opening x -3..1.5, y 1.0..2.3)
    let (hx0, hx1, hy0, hy1) = (-3.2f32, 1.4f32, 1.05f32, 2.3f32);
    let fz = hd;
    wq(b, [f.p(-hw, 0.0, fz), f.p(hw, 0.0, fz), f.p(hw, hy0, fz), f.p(-hw, hy0, fz)], f.z);
    wq(b, [f.p(-hw, hy1, fz), f.p(hw, hy1, fz), f.p(hw, wh, fz), f.p(-hw, wh, fz)], f.z);
    wq(b, [f.p(-hw, hy0, fz), f.p(hx0, hy0, fz), f.p(hx0, hy1, fz), f.p(-hw, hy1, fz)], f.z);
    wq(b, [f.p(hx1, hy0, fz), f.p(hw, hy0, fz), f.p(hw, hy1, fz), f.p(hx1, hy1, fz)], f.z);
    // dark interior behind the hatch
    b.quadm([f.p(hx0, hy0, fz - 1.4), f.p(hx1, hy0, fz - 1.4), f.p(hx1, hy1, fz - 1.4), f.p(hx0, hy1, fz - 1.4)], &wood([0.18, 0.14, 0.1]), [0.25; 4], Some(f.z));
    b.quadm([f.p(hx0, hy1, fz - 1.4), f.p(hx1, hy1, fz - 1.4), f.p(hx1, hy1, fz), f.p(hx0, hy1, fz)], &wood([0.18, 0.14, 0.1]), [0.2; 4], Some(-Vec3::Y));
    for x in [hx0, hx1] {
        let s = if x < 0.0 { 1.0 } else { -1.0 };
        b.quadm([f.p(x, hy0, fz - 1.4), f.p(x, hy0, fz), f.p(x, hy1, fz), f.p(x, hy1, fz - 1.4)], &wood([0.18, 0.14, 0.1]), [0.3; 4], Some(f.d(s, 0.0, 0.0)));
    }
    // counter + propped awning hatch
    f.bmm(b, Vec3::new(hx0 - 0.1, hy0 - 0.06, fz - 0.4), Vec3::new(hx1 + 0.1, hy0, fz + 0.35), &wood([0.6, 0.45, 0.3]), 0);
    let hp = [f.p(hx0 - 0.1, hy1, fz + 0.02), f.p(hx1 + 0.1, hy1, fz + 0.02), f.p(hx1 + 0.1, hy1 + 0.55, fz + 1.15), f.p(hx0 - 0.1, hy1 + 0.55, fz + 1.15)];
    f.bmm(b, Vec3::ZERO, Vec3::ZERO, &st.wall, 0);
    b.quadm(hp, &painted([0.85, 0.55, 0.1]), [1.0; 4], Some(Vec3::Y));
    b.quadm(hp, &painted([0.85, 0.55, 0.1]), [0.5; 4], Some(-Vec3::Y));
    for x in [hx0, hx1] {
        b.beam(f.p(x, hy0, fz + 0.3), f.p(x, hy1 + 0.52, fz + 1.1), 0.04, 0.04, &wood(pal::TIMBER));
    }
    // menu board + sign
    f.bmm(b, Vec3::new(2.0, 1.1, fz), Vec3::new(3.4, 2.2, fz + 0.04), &painted([0.05, 0.06, 0.05]), 0);
    f.bmm(b, Vec3::new(-2.4, wh + 0.05, fz + 0.9), Vec3::new(2.4, wh + 0.75, fz + 0.95), &painted([0.85, 0.75, 0.55]), 0);
    for k in 0..5 {
        let x = -1.9 + k as f32 * 0.95;
        f.bmm(b, Vec3::new(x, wh + 0.25, fz + 0.955), Vec3::new(x + 0.6, wh + 0.55, fz + 0.97), &painted([0.1, 0.35, 0.5]), 0);
    }
    door(b, f.p(hw, 0.0, -1.4), f.x, 0.9, 2.05, &st.door, &st.trim);
    // mono-pitch tin roof over the shack and the front deck
    let (rz0, rz1) = (-hd - 0.4, hd + deck_d + 0.3);
    let (ry0, ry1) = (wh + 0.6, wh - 0.05);
    let ry = |z: f32| lerp(ry0, ry1, (z - rz0) / (rz1 - rz0));
    let up = Vec3::Y * 0.08;
    let rp = [f.p(-hw - 0.4, ry(rz0), rz0), f.p(hw + 0.4, ry(rz0), rz0), f.p(hw + 0.4, ry(rz1), rz1), f.p(-hw - 0.4, ry(rz1), rz1)];
    b.quadm(rp.map(|p| p + up), &st.roof, [1.0; 4], Some(Vec3::Y));
    b.quadm(rp, &wood([0.4, 0.3, 0.2]), [0.45; 4], Some(-Vec3::Y));
    // fill the gable gap between wall top and roof at the sides
    for sx in [-1.0f32, 1.0] {
        b.tri([f.p(sx * hw, wh, hd), f.p(sx * hw, wh + 0.6, -hd), f.p(sx * hw, ry(hd), hd)], [Vec2::ZERO, Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)], &st.wall, [0.65; 3], Some(f.d(sx, 0.0, 0.0)));
    }
    b.quadm([f.p(-hw, wh, hd), f.p(hw, wh, hd), f.p(hw, ry(hd), hd), f.p(-hw, ry(hd), hd)], &st.wall, [0.6; 4], Some(f.z));
    // deck posts + beam + railing
    let zf = hd + deck_d - 0.15;
    for x in [-hw + 0.15, -1.5, 1.5, hw - 0.15] {
        f.bx(b, x, ry(zf) * 0.5, zf, 0.09, ry(zf) * 0.5, 0.09, &wood(pal::TIMBER), 1);
    }
    f.bmm(b, Vec3::new(-hw, ry(zf) - 0.25, zf - 0.1), Vec3::new(hw, ry(zf) - 0.02, zf + 0.1), &wood(pal::TIMBER), 0);
    // string lights under the roof edge
    for k in 0..14 {
        let t = k as f32 / 13.0;
        let x = lerp(-hw + 0.3, hw - 0.3, t);
        let sag = 0.25 * (1.0 - (2.0 * t - 1.0).powi(2));
        f.bx(b, x, ry(zf) - 0.35 - sag, zf - 0.05, 0.035, 0.05, 0.035, &emissive([5.0, 3.6, 1.6]), 0);
    }
    // tables + stools on the deck
    for (k, x) in [-2.8f32, 0.0, 2.8].iter().enumerate() {
        let tp = f.p(*x, 0.0, hd + 1.5 + (k % 2) as f32 * 0.3);
        b.cyl(tp, tp + Vec3::Y * 0.72, 0.04, 6, &metal(pal::IRON), false);
        b.lathe(tp + Vec3::Y * 0.72, Vec3::Y, &[(0.0, 0.0), (0.42, 0.0), (0.42, 0.04), (0.0, 0.04)], 12, &wood([0.6, 0.47, 0.33]), false, false);
        for s in 0..3 {
            let a = s as f32 / 3.0 * TAU + k as f32;
            let sp = tp + Vec3::new(a.cos(), 0.0, a.sin()) * 0.75;
            b.cyl(sp, sp + Vec3::Y * 0.45, 0.025, 4, &metal(pal::IRON), false);
            b.lathe(sp + Vec3::Y * 0.45, Vec3::Y, &[(0.0, 0.0), (0.18, 0.0), (0.18, 0.05), (0.0, 0.05)], 8, &wood([0.6, 0.47, 0.33]), false, false);
        }
    }
    // steps down to the sand
    let sp_ = f.p(-0.5, 0.0, hd + deck_d + 0.6);
    let drop = y0 - lay.h(sp_.x, sp_.z);
    let n = ((drop / 0.19).ceil() as i32).clamp(1, 12);
    for k in 0..n {
        let top = -0.2 - drop / n as f32 * k as f32 + 0.2 - drop / n as f32;
        f.bmm(b, Vec3::new(-1.2, -drop - 0.3, hd + deck_d + 0.28 * k as f32), Vec3::new(0.2, top, hd + deck_d + 0.28 * (k + 1) as f32), &deck, 0);
    }
    // boards leaning against the side wall
    let cols: [[f32; 3]; 8] = [[0.9, 0.9, 0.85], [0.05, 0.35, 0.7], [0.85, 0.2, 0.05], [0.95, 0.75, 0.1], [0.1, 0.6, 0.5], [0.75, 0.1, 0.3], [0.2, 0.2, 0.25], [0.5, 0.8, 0.85]];
    for k in 0..3 {
        let z = -1.5 + k as f32 * 0.75 + 0.5;
        let fb = f.p(-hw - 0.35, 0.0, z);
        let top = f.p(-hw - 0.05, 2.2, z + 0.15);
        let base = Vec3::new(fb.x, fb.y, fb.z);
        let c = (base + top) * 0.5;
        surfboard(b, c, top - base, -f.x + Vec3::Y * 0.1, 2.3, 0.55, cols[(k * 3 + 1) % 8], k % 2 == 0);
    }
    // ---- board rack beside the shack
    let rk = f0.p(hw + 3.2, 0.0, 1.5);
    let rg = lay.h(rk.x, rk.z);
    let rf = Fr::new(Vec3::new(rk.x, rg, rk.z), yaw + FRAC_PI_2);
    let tim = wood(pal::TIMBER);
    for sx in [-1.0f32, 1.0] {
        for sz in [-0.45f32, 0.45] {
            rf.bx(b, sx * 1.0, 0.85, sz, 0.05, 1.15, 0.05, &tim, 1);
        }
    }
    for (yy, k0) in [(0.55f32, 0usize), (1.25, 4)] {
        for sz in [-0.45f32, 0.45] {
            rf.bx(b, 0.0, yy, sz, 1.15, 0.04, 0.04, &tim, 0);
        }
        for k in 0..4 {
            let x = -0.7 + k as f32 * 0.47;
            surfboard(b, rf.p(x, yy + 0.08 + (k % 2) as f32 * 0.02, 0.0), rf.d(0.0, 0.0, 1.0), Vec3::Y + rf.x * 0.25, 2.1 + (k as f32) * 0.08, 0.5, cols[(k0 + k) % 8], (k + k0) % 3 == 0);
        }
    }
    b.gy = f32::NEG_INFINITY;
    // ---- umbrellas, loungers and towels in a loose band 10..26 m inland
    let mut placed: Vec<Vec2> = Vec::new();
    let mut tries = 0;
    while placed.len() < 12 && tries < 400 {
        tries += 1;
        let along = rng.range(-42.0, 42.0);
        let inland = rng.range(6.0, 21.0);
        let p = wl + tan * along + inl * inland;
        let g = ground(p);
        if !(0.5..4.5).contains(&g) || placed.iter().any(|q| q.distance(p) < 6.0) || coast_s(p.x, p.y) < 0.01 {
            continue;
        }
        if lay.masks(p.x, p.y).road > 0.2 {
            continue;
        }
        let k = placed.len() % 3;
        let mut inst = Instance::new(Vec3::new(p.x, g, p.y), rng.range(0.0, TAU), rng.range(0.92, 1.08));
        inst.tilt = Vec2::new(rng.range(-0.08, 0.08), rng.range(-0.08, 0.08));
        let t = rng.range(0.92, 1.05);
        inst.tint = [t, t, t];
        inst.phase = rng.f();
        b.umbrellas[k].push(inst);
        placed.push(p);
        // loungers beside
        let ly = yaw_of(sea) + rng.range(-0.3, 0.3);
        for s in [-1.0f32, 1.0] {
            if rng.f() < 0.25 {
                continue;
            }
            let lp = p + tan * s * 0.9;
            lounger(b, Vec3::new(lp.x, ground(lp), lp.y), ly, jitp(&mut rng, &[[0.9, 0.9, 0.85], [0.1, 0.4, 0.6], [0.85, 0.35, 0.1]], 0.05));
        }
        if rng.f() < 0.6 {
            let tp = p + sea * 2.2 + tan * rng.range(-1.0, 1.0);
            towel(b, lay, tp, rng.range(0.0, PI), jitp(&mut rng, &[[0.85, 0.1, 0.15], [0.1, 0.5, 0.8], [0.95, 0.8, 0.1], [0.1, 0.7, 0.4], [0.9, 0.5, 0.7]], 0.05));
        }
    }
    // ---- lifeguard tower
    let lp = wl + inl * 12.0 + tan * 22.0;
    let lg = ground(lp);
    let lf = Fr::new(Vec3::new(lp.x, lg, lp.y), yaw);
    b.gy = lg;
    b.st.foundations.push(([(-1.3f32, -1.3f32), (1.3, -1.3), (1.3, 1.3), (-1.3, 1.3)].iter().map(|(x, z)| v2(lf.p(*x, 0.0, *z))).collect(), lg - 0.8));
    let white = painted([0.85, 0.85, 0.82]);
    let redp = painted([0.75, 0.1, 0.06]);
    let ph = 2.6;
    for (x, z) in [(-1.2f32, -1.2f32), (1.2, -1.2), (1.2, 1.2), (-1.2, 1.2)] {
        let p = lf.p(x, 0.0, z);
        let g = lay.h(p.x, p.z);
        b.beam(Vec3::new(p.x, g - 0.8, p.z), lf.p(x * 0.92, ph, z * 0.92), 0.16, 0.16, &white);
    }
    for sx in [-1.0f32, 1.0] {
        b.beam(lf.p(sx * 1.15, 0.3, -1.15), lf.p(sx * 1.0, ph - 0.2, 1.0), 0.06, 0.1, &white);
        b.beam(lf.p(-1.15, 0.3, sx * 1.15), lf.p(1.0, ph - 0.2, sx * 1.0), 0.06, 0.1, &white);
    }
    lf.bmm(b, Vec3::new(-1.4, ph, -1.4), Vec3::new(1.4, ph + 0.15, 2.0), &wood([0.55, 0.45, 0.35]), 0);
    // cabin
    lf.bmm(b, Vec3::new(-1.3, ph + 0.15, -1.3), Vec3::new(1.3, ph + 1.1, -1.2), &redp, 0);
    for sx in [-1.0f32, 1.0] {
        lf.bmm(b, Vec3::new(sx * 1.3 - 0.05, ph + 0.15, -1.3), Vec3::new(sx * 1.3 + 0.05, ph + 1.1, 1.0), &redp, 0);
        lf.bx(b, sx * 1.28, ph + 1.6, 1.0, 0.06, 0.55, 0.06, &white, 1);
        lf.bx(b, sx * 1.28, ph + 1.6, -1.25, 0.06, 0.55, 0.06, &white, 1);
    }
    lf.bmm(b, Vec3::new(-1.3, ph + 0.15, 0.95), Vec3::new(1.3, ph + 1.1, 1.05), &redp, 0);
    let g = Paint::new(mat::GLASS_DARK, [0.6, 0.65, 0.7]);
    lf.bmm(b, Vec3::new(-1.25, ph + 1.1, -1.27), Vec3::new(1.25, ph + 2.1, -1.24), &g, 0);
    lf.bmm(b, Vec3::new(-1.3, ph + 2.1, -1.3), Vec3::new(1.3, ph + 2.2, 1.05), &white, 0);
    let rr = [lf.p(-1.6, ph + 2.45, -1.6), lf.p(1.6, ph + 2.45, -1.6), lf.p(1.6, ph + 2.2, 1.5), lf.p(-1.6, ph + 2.2, 1.5)];
    b.quadm(rr.map(|p| p + Vec3::Y * 0.07), &redp, [1.0; 4], Some(Vec3::Y));
    b.quadm(rr, &white, [0.5; 4], Some(-Vec3::Y));
    // front deck railing
    for x in [-1.35f32, 1.35] {
        lf.bx(b, x, ph + 0.6, 1.95, 0.04, 0.45, 0.04, &white, 1);
    }
    lf.bx(b, 0.0, ph + 1.05, 1.95, 1.38, 0.04, 0.04, &white, 0);
    // ramp to the sand
    let ra = lf.p(0.0, ph + 0.15, -1.4);
    let re = lf.p(0.0, 0.0, -5.6);
    let rg = lay.h(re.x, re.z);
    let re = Vec3::new(re.x, rg + 0.05, re.z);
    let rd = (re - ra).normalize();
    for sx in [-0.45f32, 0.45] {
        b.beam(ra + lf.x * sx, re + lf.x * sx, 0.07, 0.18, &white);
    }
    let nsl = 14;
    for k in 0..nsl {
        let q = ra.lerp(re, (k as f32 + 0.5) / nsl as f32) + Vec3::Y * 0.1;
        b.fbox(q, lf.x, rd.cross(lf.x).normalize() * -1.0, rd, Vec3::new(0.5, 0.025, 0.09), &wood([0.55, 0.45, 0.35]), 0, 0);
    }
    // flag
    let fp = lf.p(1.45, ph + 2.2, 1.45);
    b.cyl(fp, fp + Vec3::Y * 2.6, 0.03, 6, &white, false);
    let ft = fp + Vec3::Y * 2.55;
    let fl = fabric([0.85, 0.1, 0.05]).wind(0.0);
    let fl2 = fabric([0.95, 0.8, 0.05]).wind(1.0);
    let fx = lf.d(1.0, 0.0, 0.0);
    let pq = [ft, ft + fx * 1.0, ft + fx * 1.0 - Vec3::Y * 0.65, ft - Vec3::Y * 0.65];
    for (pp, hint) in [(fl, lf.z), (fl2, -lf.z)] {
        let _ = pp;
        b.quadm([pq[3], pq[2], pq[1], pq[0]], &fl, [1.0; 4], Some(hint));
    }
    // upright boards in the sand near the tower
    for k in 0..4 {
        let bp = lp + tan * (3.0 + k as f32 * 0.7) + inl * 1.5;
        let g = ground(bp);
        let c = Vec3::new(bp.x, g + 0.75, bp.y);
        surfboard(b, c, Vec3::Y + Vec3::new(sea.x, 0.0, sea.y) * 0.15, Vec3::new(sea.x, 0.0, sea.y), 2.2, 0.55, cols[(k * 2 + 3) % 8], k % 2 == 1);
    }
    b.gy = f32::NEG_INFINITY;
}

fn lounger(b: &mut B, p: Vec3, yaw: f32, cushion: [f32; 3]) {
    let f = Fr::new(p, yaw);
    let frame = wood([0.55, 0.42, 0.3]);
    for sx in [-0.3f32, 0.3] {
        b.beam(f.p(sx, 0.3, -0.9), f.p(sx, 0.3, 0.5), 0.05, 0.07, &frame);
        b.beam(f.p(sx, 0.3, 0.5), f.p(sx, 0.85, 0.95), 0.05, 0.07, &frame);
        for z in [-0.85f32, 0.45] {
            f.bx(b, sx, 0.15, z, 0.03, 0.15, 0.03, &frame, 1);
        }
    }
    f.bx(b, 0.0, 0.36, -0.2, 0.31, 0.04, 0.7, &fabric(cushion), 2);
    let a = f.p(-0.31, 0.38, 0.5);
    let c = f.p(0.31, 0.38, 0.5);
    let up = (f.p(0.0, 0.88, 0.92) - f.p(0.0, 0.38, 0.5)).normalize();
    let pa = fabric(cushion);
    let th = (f.d(0.0, 0.0, 1.0)).cross(f.x).normalize() * 0.0;
    let _ = th;
    let nrm = up.cross(f.x);
    b.quadm([a, c, c + up * 0.65, a + up * 0.65], &pa, [0.9; 4], Some(-nrm));
    b.quadm([a, c, c + up * 0.65, a + up * 0.65], &pa, [0.6; 4], Some(nrm));
}

fn towel(b: &mut B, lay: &Layout, p: Vec2, yaw: f32, col: [f32; 3]) {
    let n = lay.normal(p.x, p.y);
    let f = Fr::new(Vec3::ZERO, yaw);
    let ax = (f.x - n * f.x.dot(n)).normalize();
    let az = ax.cross(n);
    let c = Vec3::new(p.x, lay.h(p.x, p.y) + 0.02, p.y);
    b.fbox(c, ax, n, az, Vec3::new(0.45, 0.012, 0.9), &fabric(col), 2, 1);
    for s in [-0.6f32, 0.6] {
        b.fbox(c + az * s + n * 0.003, ax, n, az, Vec3::new(0.452, 0.012, 0.08), &fabric([0.9, 0.9, 0.86]), 2, 1);
    }
}

// ============================================================================
// Tests
// ============================================================================

/// Gameplay collision volumes of the harbour buildings (houses, stilt
/// houses, market halls, lighthouse, sheds, surf shack, blast door): each
/// footprint polygon (xz, convex) with its foundation bottom and the highest
/// built point inside it, read back from the built mesh. The lookout tower
/// and the spire are left out (open frames the play world models itself).
/// Builds the harbour content once, so call it at load time.
pub fn building_volumes(lay: &Layout) -> Vec<(Vec<Vec2>, f32, f32)> {
    let (c, st) = build_inner(lay);
    // bucket opaque vertices on a 4 m grid for the top read-back
    const CELL_M: f32 = 4.0;
    let key = |x: f32, z: f32| ((x / CELL_M).floor() as i32, (z / CELL_M).floor() as i32);
    let mut grid: std::collections::HashMap<(i32, i32), f32> = std::collections::HashMap::new();
    for v in &c.opaque.vertices {
        let e = grid.entry(key(v.pos[0], v.pos[2])).or_insert(f32::MIN);
        *e = e.max(v.pos[1]);
    }
    let open_frames = [v2(lay.lookout), v2(lay.spire)];
    st.foundations
        .into_iter()
        .filter(|(pts, _)| {
            let c = pts.iter().copied().sum::<Vec2>() / pts.len().max(1) as f32;
            open_frames.iter().all(|o| o.distance(c) > 9.0)
        })
        .map(|(pts, bottom)| {
            let (mut lo, mut hi) = (Vec2::splat(f32::MAX), Vec2::splat(f32::MIN));
            for p in &pts {
                lo = lo.min(*p);
                hi = hi.max(*p);
            }
            let (a, b) = (key(lo.x, lo.y), key(hi.x, hi.y));
            let mut top = bottom + 3.0;
            for i in a.0..=b.0 {
                for j in a.1..=b.1 {
                    if let Some(y) = grid.get(&(i, j)) {
                        top = top.max(*y);
                    }
                }
            }
            (pts, bottom, top)
        })
        .collect()
}

/// Walkable harbour decks for gameplay: `(a, b, half width, deck top y)`
/// strips — the boardwalk centre line, then every pier (and pier head).
/// Grindable edges of the boardwalk for the skateboard
/// (`play::world::grind_rails`): the top beam of every railing run (posts
/// every 2.2 m, broken at piers and beach steps, exactly as `boardwalk`
/// builds them) and the seat edge of each boardwalk bench. Each entry is a
/// polyline (m, world) and a rail radius.
pub fn grind_lines(lay: &Layout) -> Vec<(Vec<Vec3>, f32)> {
    let h = Harbour::new(lay);
    let y = h.deck_y;
    let total = h.len();
    let mut out = Vec::new();
    let mut step_s: Vec<f32> = Vec::new();
    for frac in [0.06f32, 0.2, 0.36, 0.5, 0.64, 0.8, 0.94] {
        let s = frac * total;
        let (p, _, nn) = h.at(s);
        let q = p - nn * (BW_HALF + 2.5);
        if lay.h(q.x, q.y) < y - 0.3 && !h.pier_near(p, 1.5) {
            step_s.push(s);
        }
    }
    for side in [-1.0f32, 1.0] {
        let mut run: Vec<Vec3> = Vec::new();
        let mut s = 0.3;
        while s <= total - 0.2 {
            let (p, _, nn) = h.at(s);
            let q = p + nn * side * (BW_HALF - 0.08);
            let gap = if side > 0.0 {
                h.piers.iter().any(|(ps, _, _, _, _)| ps.distance(p) < PIER_HALF + 1.0)
            } else {
                step_s.iter().any(|ss| (ss - s).abs() < 1.9)
            };
            if gap {
                if run.len() >= 2 {
                    out.push((std::mem::take(&mut run), 0.06));
                }
                run.clear();
                s += 0.5;
                continue;
            }
            run.push(Vec3::new(q.x, y + 1.06, q.y));
            s += 2.2;
        }
        if run.len() >= 2 {
            out.push((run, 0.06));
        }
    }
    // benches on the land edge (seat slats 0.48 m up, 1.8 m long)
    let mut s = 6.0;
    let mut k = 0;
    while s < total - 3.0 {
        let (p, _, nn) = h.at(s);
        if !step_s.iter().any(|ss| (ss - s).abs() < 2.5) && k % 2 == 1 {
            let bp = p - nn * (BW_HALF - 0.5);
            let x = Vec2::new(nn.y, -nn.x);
            let a = bp - x * 0.9;
            let b = bp + x * 0.9;
            out.push((vec![Vec3::new(a.x, y + 0.48, a.y), Vec3::new(b.x, y + 0.48, b.y)], 0.12));
        }
        s += 7.0;
        k += 1;
    }
    out
}

pub fn deck_strips(lay: &Layout) -> Vec<(Vec2, Vec2, f32, f32)> {
    let h = Harbour::new(lay);
    let y = h.deck_y;
    let mut out: Vec<(Vec2, Vec2, f32, f32)> = h.bw.windows(2).map(|w| (w[0], w[1], BW_HALF, y)).collect();
    for (s, dir, z0, len, head) in &h.piers {
        let head_d = 9.0;
        let zd1 = if *head { len - head_d } else { *len };
        out.push((*s + *dir * *z0, *s + *dir * zd1, PIER_HALF, y));
        if *head {
            out.push((*s + *dir * zd1, *s + *dir * *len, 4.2, y));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri_total(c: &Content) -> usize {
        c.opaque.triangle_count() + c.glass.triangle_count() + c.instanced.iter().map(|s| s.mesh.triangle_count() * s.instances.len()).sum::<usize>()
    }

    #[test]
    fn harbour_and_landmarks() {
        let lay = Layout::new();
        let (c, st) = build_inner(&lay);
        let total = tri_total(&c);
        println!(
            "harbor: opaque {} tris, glass {} tris, instanced {:?}, total {}, houses {} + {} stilt",
            c.opaque.triangle_count(),
            c.glass.triangle_count(),
            c.instanced.iter().map(|s| (s.name.clone(), s.mesh.triangle_count(), s.instances.len())).collect::<Vec<_>>(),
            total,
            st.houses,
            st.stilt_houses
        );
        {
            let pl = lay.harbor.plaza;
            let mut mx = f32::MIN;
            for i in -9..=9 { for j in -9..=9 { mx = mx.max(lay.h(pl.x + i as f32, pl.z + j as f32)); } }
            println!("plaza y {} max terrain within 9 m {}", pl.y, mx);
        }
        assert!(total <= 450_000, "triangle budget exceeded: {total}");
        assert!((35..=50).contains(&(st.houses + st.stilt_houses)), "house count {} + {}", st.houses, st.stilt_houses);
        assert!(st.stilt_houses >= 2);
        // finite, inside the world, sane AO
        for m in std::iter::once(&c.opaque).chain(std::iter::once(&c.glass)) {
            for v in &m.vertices {
                assert!(v.pos.iter().all(|x| x.is_finite()) && v.normal.iter().all(|x| x.is_finite()));
                assert!(v.pos[0].abs() < EXT_X && v.pos[2].abs() < EXT_Z, "outside world {:?}", v.pos);
                assert!((0.0..=1.0).contains(&v.ao));
            }
            assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
        }
        for s in &c.instanced {
            assert!(!s.instances.is_empty(), "{} empty", s.name);
            for i in &s.instances {
                assert!(i.pos.is_finite() && i.scale.is_finite());
                assert!(i.scale.y > 0.0);
            }
        }
        // umbrellas
        let n_umb: usize = c.instanced.iter().filter(|s| s.name.starts_with("beach_umbrella")).map(|s| s.instances.len()).sum();
        assert!((8..=14).contains(&n_umb), "umbrellas {n_umb}");
        // foundations reach below the terrain at every corner
        for (corners, bottom) in &st.foundations {
            for q in corners {
                let g = lay.h(q.x, q.y);
                assert!(*bottom <= g + 0.05, "foundation bottom {bottom} above ground {g} at {q:?}");
            }
        }
    }

    #[test]
    fn winding_matches_normals() {
        let lay = Layout::new();
        let (c, _) = build_inner(&lay);
        let check = |m: &Mesh, name: &str| {
            let mut bad = 0usize;
            let mut tot = 0usize;
            for t in m.indices.chunks_exact(3) {
                let [a, b, cc] = [t[0] as usize, t[1] as usize, t[2] as usize];
                // foliage cards are two-sided with normals bent to the crown on purpose
                if m.vertices[a].mat == mat::FOLIAGE {
                    continue;
                }
                let pa = Vec3::from(m.vertices[a].pos);
                let g = (Vec3::from(m.vertices[b].pos) - pa).cross(Vec3::from(m.vertices[cc].pos) - pa);
                if g.length_squared() < 1e-10 {
                    continue;
                }
                let n = Vec3::from(m.vertices[a].normal) + Vec3::from(m.vertices[b].normal) + Vec3::from(m.vertices[cc].normal);
                tot += 1;
                if g.dot(n) <= 0.0 {
                    bad += 1;
                }
            }
            let frac = bad as f32 / tot.max(1) as f32;
            println!("{name}: {bad}/{tot} triangles wound against their normals");
            assert!(frac < 0.01, "{name}: {frac}");
        };
        check(&c.opaque, "opaque");
        check(&c.glass, "glass");
        for s in &c.instanced {
            check(&s.mesh, &s.name);
        }
    }

    /// Debug preview: `cargo test --release harbor::tests::preview -- --ignored`
    /// writes /tmp/harbor_*.png (tiny CPU rasteriser, lambert + baked AO).
    #[test]
    #[ignore]
    fn preview() {
        use bevy_math::Mat4;
        let lay = Layout::new();
        let (c, _) = build_inner(&lay);
        // gather world triangles: (p0,p1,p2, colour, normal)
        let mut tris: Vec<([Vec3; 3], [f32; 3], Vec3)> = Vec::new();
        let push_mesh = |m: &Mesh, xf: Mat4, tint: [f32; 3], tris: &mut Vec<([Vec3; 3], [f32; 3], Vec3)>| {
            for t in m.indices.chunks_exact(3) {
                let v = [&m.vertices[t[0] as usize], &m.vertices[t[1] as usize], &m.vertices[t[2] as usize]];
                let p = v.map(|v| xf.transform_point3(Vec3::from(v.pos)));
                let n = xf.transform_vector3(Vec3::from(v[0].normal) + Vec3::from(v[1].normal) + Vec3::from(v[2].normal)).normalize_or_zero();
                let ao = (v[0].ao + v[1].ao + v[2].ao) / 3.0;
                let base = match v[0].mat {
                    mat::ROOF_TILE => [0.6, 0.35, 0.25],
                    mat::EMISSIVE => [1.0, 1.0, 1.0],
                    mat::GLASS_DARK => [0.15, 0.17, 0.2],
                    _ => [0.8, 0.8, 0.8],
                };
                let col = [v[0].color[0] * base[0] * tint[0] * ao, v[0].color[1] * base[1] * tint[1] * ao, v[0].color[2] * base[2] * tint[2] * ao];
                let col = if v[0].mat == mat::EMISSIVE { [col[0].min(1.0) * 4.0, col[1].min(1.0) * 4.0, col[2].min(1.0) * 4.0] } else { col };
                tris.push((p, col, n));
            }
        };
        push_mesh(&c.opaque, Mat4::IDENTITY, [1.0; 3], &mut tris);
        push_mesh(&c.glass, Mat4::IDENTITY, [1.0; 3], &mut tris);
        for s in &c.instanced {
            for i in &s.instances {
                push_mesh(&s.mesh, i.matrix(), [i.tint[0] * 0.5, i.tint[1] * 0.5, i.tint[2] * 0.5], &mut tris);
            }
        }
        let views: Vec<(&str, Vec3, Vec3)> = {
            let hb = &lay.harbor;
            let bay = hb.bay_center;
            let pl = hb.plaza;
            let d = lay.bunker_door;
            let br = lay.bridges.first().map(|b| b.0).unwrap_or(Vec3::ZERO);
            let sb = lay.surf_beach;
            let sd = Vec3::new(lay.surf_dir.x, 0.0, lay.surf_dir.y);
            vec![
                ("harbor_aerial", bay + Vec3::new(60.0, 70.0, 80.0), pl),
                ("harbor_low", bay + Vec3::new(10.0, 6.0, 25.0), (bay + pl) * 0.5),
                ("harbor_village", pl + Vec3::new(30.0, 25.0, -40.0), pl),
                ("door", d + Vec3::new(8.0, 8.0, 40.0), d + Vec3::new(0.0, 6.0, 0.0)),
                ("lighthouse", { let h = Harbour::new(&lay); let p = lighthouse_site(&lay, &h); Vec3::new(p.x, 0.0, p.y) + Vec3::new(30.0, 14.0, 20.0) }, { let h = Harbour::new(&lay); let p = lighthouse_site(&lay, &h); Vec3::new(p.x, lay.h(p.x, p.y) + 8.0, p.y) }),
                ("boardwalk_close", { let p = hb.boardwalk[17]; Vec3::new(p.x, 4.0, p.z) + (bay - Vec3::new(p.x, 0.0, p.z)).normalize() * 14.0 + Vec3::new(4.0, 0.0, 6.0) }, { let p = hb.boardwalk[24]; Vec3::new(p.x, 3.0, p.z) }),
                ("plaza_low", pl + (bay - pl).normalize() * 16.0 + Vec3::new(0.0, 3.0, 0.0) + Vec3::new(6.0, 0.0, 0.0), pl + Vec3::Y * 2.0),
                ("bridge", br + Vec3::new(30.0, 10.0, 25.0), br),
                ("bridge_bare", { let y = lay.bridges.first().map(|b| b.1).unwrap_or(0.0); br + Vec3::new(y.cos(), 0.0, -y.sin()) * 40.0 + Vec3::new(0.0, -3.0, 0.0) + Vec3::new(y.sin(), 0.0, y.cos()) * 10.0 }, br - Vec3::Y * 2.0),
                ("door_close", d + Vec3::new(-6.0, 5.0, 22.0), d + Vec3::new(0.0, 5.0, 0.0)),
                ("lookout", lay.lookout + Vec3::new(25.0, 12.0, 25.0), lay.lookout + Vec3::Y * 12.0),
                ("spire", lay.spire + Vec3::new(30.0, 15.0, 30.0), lay.spire + Vec3::Y * 15.0),
                ("surf", sb + sd * 25.0 + Vec3::new(0.0, 12.0, 0.0) - Vec3::new(sd.z, 0.0, -sd.x) * 20.0, sb - sd * 25.0),
            ]
        };
        let (w, h) = (900usize, 560usize);
        let sun = Vec3::new(-0.4, 0.8, 0.45).normalize();
        for (name, eye, target) in views {
            let view = Mat4::look_at_rh(eye, target, Vec3::Y);
            let proj = Mat4::perspective_rh(55f32.to_radians(), w as f32 / h as f32, 0.5, 2000.0);
            let vp = proj * view;
            let mut zb = vec![f32::MAX; w * h];
            let mut img = image::RgbImage::from_pixel(w as u32, h as u32, image::Rgb([150, 190, 230]));
            let raster = |p: [Vec3; 3], col: [f32; 3], n: Vec3, zb: &mut Vec<f32>, img: &mut image::RgbImage| {
                let lam = n.dot(sun).max(0.0) * 0.75 + 0.3;
                let s: Vec<Vec3> = p.iter().map(|q| {
                    let c4 = vp * q.extend(1.0);
                    if c4.w <= 0.5 { return Vec3::new(f32::NAN, 0.0, 0.0); }
                    Vec3::new((c4.x / c4.w * 0.5 + 0.5) * w as f32, (1.0 - (c4.y / c4.w * 0.5 + 0.5)) * h as f32, c4.w)
                }).collect();
                if s.iter().any(|q| !q.x.is_finite()) { return; }
                let minx = s.iter().map(|q| q.x).fold(f32::MAX, f32::min).max(0.0) as i32;
                let maxx = s.iter().map(|q| q.x).fold(f32::MIN, f32::max).min(w as f32 - 1.0) as i32;
                let miny = s.iter().map(|q| q.y).fold(f32::MAX, f32::min).max(0.0) as i32;
                let maxy = s.iter().map(|q| q.y).fold(f32::MIN, f32::max).min(h as f32 - 1.0) as i32;
                if maxx < minx || maxy < miny || (maxx - minx) as usize * (maxy - miny) as usize > w * h { return; }
                let area = (s[1].x - s[0].x) * (s[2].y - s[0].y) - (s[2].x - s[0].x) * (s[1].y - s[0].y);
                if area.abs() < 1e-6 { return; }
                // back-face cull: CCW in world => clockwise on screen (y down) => area < 0
                if area > 0.0 { return; }
                let c = [(col[0] * lam).min(1.0), (col[1] * lam).min(1.0), (col[2] * lam).min(1.0)];
                for y in miny..=maxy {
                    for x in minx..=maxx {
                        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                        let w0 = ((s[1].x - px) * (s[2].y - py) - (s[2].x - px) * (s[1].y - py)) / area;
                        let w1 = ((s[2].x - px) * (s[0].y - py) - (s[0].x - px) * (s[2].y - py)) / area;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 { continue; }
                        let z = w0 * s[0].z + w1 * s[1].z + w2 * s[2].z;
                        let k = y as usize * w + x as usize;
                        if z < zb[k] {
                            zb[k] = z;
                            img.put_pixel(x as u32, y as u32, image::Rgb([(c[0].powf(0.4545) * 255.0) as u8, (c[1].powf(0.4545) * 255.0) as u8, (c[2].powf(0.4545) * 255.0) as u8]));
                        }
                    }
                }
            };
            // terrain + water around the target
            let r = 140.0f32;
            let step = 1.5f32;
            let n = (2.0 * r / step) as i32;
            for j in 0..if name.ends_with("bare") { 0 } else { n } {
                for i in 0..n {
                    let x0 = target.x - r + i as f32 * step;
                    let z0 = target.z - r + j as f32 * step;
                    let q = |x: f32, z: f32| Vec3::new(x, lay.h(x, z), z);
                    let (a, b2, cc, d) = (q(x0, z0), q(x0 + step, z0), q(x0 + step, z0 + step), q(x0, z0 + step));
                    let nn = (d - a).cross(b2 - a).normalize();
                    let g = if a.y < 0.0 { [0.5, 0.45, 0.35] } else if a.y < 2.0 { [0.75, 0.68, 0.5] } else { [0.3, 0.45, 0.2] };
                    raster([a, d, cc], g, nn, &mut zb, &mut img);
                    raster([a, cc, b2], g, nn, &mut zb, &mut img);
                    if a.y < 0.0 {
                        let wq = |x: f32, z: f32| Vec3::new(x, 0.0, z);
                        raster([wq(x0, z0), wq(x0, z0 + step), wq(x0 + step, z0 + step)], [0.1, 0.3, 0.4], Vec3::Y, &mut zb, &mut img);
                        raster([wq(x0, z0), wq(x0 + step, z0 + step), wq(x0 + step, z0)], [0.1, 0.3, 0.4], Vec3::Y, &mut zb, &mut img);
                    }
                }
            }
            for (p, col, nn) in &tris {
                if (p[0] - target).length() > 400.0 { continue; }
                raster(*p, *col, *nn, &mut zb, &mut img);
            }
            img.save(format!("/tmp/harbor_{name}.png")).unwrap();
        }
    }
}

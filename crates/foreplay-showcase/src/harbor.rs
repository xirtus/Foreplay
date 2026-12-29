//! The SE fishing harbour and the island's landmarks.
//!
//! Harbour (radial around `lay.harbor.bay_center`): a stone quay along the
//! shore (sea wall, coping, cast-iron bollards, water steps, nets and
//! crates) with a paved promenade behind it, timber jetties radiating toward
//! the bay centre, an arcaded row of cafe-fronted houses behind the
//! promenade, more rows up the slope and round the square, a stone chapel
//! with a fountain on the square, and the lighthouse on the outer headland.
//! The houses come from `town::build_district` (Mediterranean variants).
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
use crate::scene::CheckActive;
use bevy_math::{Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

// ============================================================================
// Small math helpers
// ============================================================================

fn v2(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

/// Yaw that turns local +Z onto the 2D direction `d` (x, z).
/// Radius of the paved square behind the quay (m).
pub const SQUARE: f32 = 15.8;

/// Whether `p` is on the square's flags or on the paved lane from it to the quay.
#[must_use]
pub fn on_flags(lay: &Layout, p: Vec2) -> bool {
    let pl = v2(lay.harbor.plaza);
    let quay = lay.harbor.boardwalk.get(lay.harbor.boardwalk.len() / 2).map_or(pl, |q| v2(*q));
    let t = ((p - pl).dot(quay - pl) / (quay - pl).length_squared().max(1e-6)).clamp(0.0, 1.0);
    p.distance(pl) < SQUARE || p.distance(pl + (quay - pl) * t) < 2.6
}

fn yaw_of(d: Vec2) -> f32 {
    d.x.atan2(d.y)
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
    /// (footprint corners xz, bottom of foundation y) for every building.
    foundations: Vec<(Vec<Vec2>, f32)>,
}

#[derive(Debug)]
struct B {
    m: Mesh,
    g: Mesh,
    /// Ground level used for baked contact AO (NEG_INFINITY = off).
    gy: f32,
    umbrellas: [Vec<Instance>; 3],
    st: Stats,
    /// PCG scatter anchors for plants on porches and walls (townlife.rs).
    life: Vec<crate::townlife::Anchor>,
    /// Instanced sets built elsewhere (district roof tiles, wall lanterns).
    extra: Vec<InstancedSet>,
}

impl B {
    fn new() -> Self {
        Self {
            m: Mesh::new(),
            g: Mesh::new(),
            gy: f32::NEG_INFINITY,
            umbrellas: [Vec::new(), Vec::new(), Vec::new()],
            st: Stats::default(),
            life: Vec::new(),
            extra: Vec::new(),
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

}

// ============================================================================
// Palette
// ============================================================================

mod pal {
}

fn metal(c: [f32; 3]) -> Paint {
    Paint::new(mat::METAL, c)
}
// ============================================================================
// Entry point
// ============================================================================

pub fn build(lay: &Layout) -> Content {
    build_inner(lay).0
}

pub(crate) type Volumes = Vec<(Vec<Vec2>, f32, f32)>;

/// The play world needs the top of each building. Measure it while this exact mesh and its
/// foundations are in hand, before the scene merges it with town, trees, boats and cave rock.
pub(crate) fn build_for_scene(lay: &Layout, active: &CheckActive<'_>) -> Result<Content, String> {
    let (content, stats) = build_inner_checked(lay, active)?;
    active()?;
    let volumes = mesh_volumes(lay, &content.opaque, stats.foundations);
    let key = crate::scene::district_key(lay);
    active()?;
    let _ = lay.harbor_volumes.set((key, volumes));
    Ok(content)
}

fn build_inner(lay: &Layout) -> (Content, Stats) {
    build_inner_checked(lay, &|| Ok(())).expect("unconditional harbour build")
}

fn build_inner_checked(lay: &Layout, active: &CheckActive<'_>) -> Result<(Content, Stats), String> {
    active()?;
    let mut b = B::new();
    let mut occ: Vec<(Vec2, f32)> = Vec::new();

    let h = Harbour::new(lay);
    let light = lighthouse_site(lay, &h);
    occ.push((light, 14.0));
    if let Some(c) = &lay.clinic {
        crate::riviera::place_kept(&mut b.m, &mut b.g, "harbour.hospital", c.at, c.yaw);
        occ.extend(c.lot());
    }
    h.quay(&mut b, lay, active)?;
    h.piers(&mut b, lay, &mut occ, active)?;
    active()?;
    h.piazza(&mut b, lay, &mut occ);
    active()?;
    h.village(&mut b, lay, &mut occ, active)?;
    active()?;
    lighthouse(&mut b, lay, light, h.bay, active)?;
    {
        let gk = crate::greek::build_checked(lay, active)?;
        active()?;
        b.st.foundations.extend(gk.foundations);
        b.life.extend(gk.life);
        b.m.append(&gk.content.opaque, bevy_math::Mat4::IDENTITY);
        b.g.append(&gk.content.glass, bevy_math::Mat4::IDENTITY);
        b.extra.extend(gk.content.instanced);
    }

    for br in &lay.bridges {
        active()?;
        bridge(&mut b, lay, br.0, br.1, br.2);
    }
    active()?;
    blast_door(&mut b, lay);
    active()?;
    lookout(&mut b, lay);
    active()?;
    spire(&mut b, lay, active)?;
    active()?;
    surf_beach(&mut b, lay);

    let mut c = Content::default();
    let umb = std::mem::take(&mut b.umbrellas);
    for (k, inst) in umb.into_iter().enumerate() {
        active()?;
        c.instanced.push(InstancedSet {
            name: format!("beach_umbrella_{k}"),
            mesh: umbrella_proto(k as u32),
            instances: inst,
            casts_shadow: true,
            ..InstancedSet::default()
        });
    }
    active()?;
    let sets = crate::townlife::populate(&b.life, &mut b.m);
    c.instanced.extend(sets);
    c.instanced.extend(std::mem::take(&mut b.extra));
    let stats = std::mem::take(&mut b.st);
    c.opaque = b.m;
    c.glass = b.g;
    Ok((c, stats))
}

// ============================================================================
// Instanced prototypes
// ============================================================================

/// A beach parasol whose cloth moves in the wind.
fn umbrella_proto(seed: u32) -> Mesh {
    let mut m = crate::riviera::ready_with("beach.parasol", &[("seed", seed as f32)]).solid.clone();
    for v in m.vertices.iter_mut().filter(|v| v.mat == mat::FABRIC) {
        v.wind = 0.15;
    }
    m
}

// ============================================================================
// Shared building parts
// ============================================================================

fn seed_at(p: Vec3) -> u64 {
    (p.x * 7.3 + p.z * 13.1).abs() as u64
}

fn lamp_post(b: &mut B, base: Vec3, h: f32) {
    crate::riviera::place_with(&mut b.m, &mut b.g, "quay.lamp", &[("high", h)], base, 0.0);
}

fn barrel(b: &mut B, p: Vec3, h: f32) {
    crate::riviera::prop(&mut b.m, "quay.barrel", &[("high", h)], seed_at(p), p, p.x);
}

fn crate_box(b: &mut B, p: Vec3, yaw: f32) {
    crate::riviera::prop(&mut b.m, "quay.crate", &[], seed_at(p), p, yaw);
}

fn bench(b: &mut B, p: Vec3, yaw: f32) {
    crate::riviera::prop(&mut b.m, "quay.bench", &[], seed_at(p), p, yaw);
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
    plaza: Vec3,
    roads: Vec<(Vec<Vec2>, f32)>,
}

const BW_HALF: f32 = 2.0;
const PIER_HALF: f32 = 1.5;
/// The end of the widest pier, where the boathouse stands.
const HEAD_HALF: f32 = 4.2;
const HEAD_DEEP: f32 = 9.0;
/// Length of a flight of water steps down the quay's sea wall.
const WATER_STEP_LEN: f32 = 2.7;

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
        let mut piers = Vec::new();
        for (k, (s, e)) in hb.piers.iter().enumerate() {
            let s2 = v2(*s);
            let dir = (v2(*e) - s2).normalize();
            let head = k == 2 || hb.piers.len() < 3 && k == 0;
            let len = s2.distance(v2(*e));
            // start on the sea edge of the (smoothed) boardwalk
            let (np, nn) = Self::nearest(&bw, s2, bay);
            let edge = np + nn * BW_HALF;
            let z0 = (edge - s2).dot(dir) + 0.03;
            piers.push((s2, dir, z0, len, head));
        }
        let roads = lay.roads.iter().map(|r| (r.pts.iter().map(|p| v2(*p)).collect(), r.width * 0.5)).collect();
        Self { bay, deck_y, bw, cum, piers, plaza: hb.plaza, roads }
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

    // ------------------------------------------------------------------ stone quay
    /// Seaward normal at every centre-line point (smoothed like the line).
    fn nrm(&self, i: usize) -> Vec2 {
        let n = self.bw.len();
        let t = (self.bw[(i + 1).min(n - 1)] - self.bw[i.saturating_sub(1)]).normalize();
        let mut nn = Vec2::new(-t.y, t.x);
        if nn.dot(self.bay - self.bw[i]) < 0.0 {
            nn = -nn;
        }
        nn
    }

    /// A point of the quay line and the seaward normal there, turning evenly between the points
    /// of the line so that edges stay unbroken.
    fn bow(&self, s: f32) -> (Vec2, Vec2) {
        let i = self.cum.partition_point(|c| *c <= s).clamp(1, self.bw.len() - 1) - 1;
        let t = (s - self.cum[i]) / (self.cum[i + 1] - self.cum[i]).max(1e-4);
        (self.bw[i].lerp(self.bw[i + 1], t), self.nrm(i).lerp(self.nrm(i + 1), t.clamp(0.0, 1.0)).normalize())
    }

    /// The quay in bays: where each begins, its length and its role. Jetties and water steps have
    /// bays of their own, the rest is shared out evenly between them.
    fn bays(&self) -> Vec<(f32, f32, &'static str)> {
        let near = |p: Vec2| (0..=(self.len() * 4.0) as i32).map(|k| k as f32 * 0.25).min_by(|a, b| self.bow(*a).0.distance(p).total_cmp(&self.bow(*b).0.distance(p))).unwrap_or(0.0);
        let mut own: Vec<(f32, f32, &str)> = self.piers.iter().map(|p| (near(p.0) - PIER_HALF - 0.5, PIER_HALF * 2.0 + 1.0, "quay.landing")).collect();
        own.extend(self.water_steps().iter().map(|s| (s - 0.3, WATER_STEP_LEN + 0.6, "quay.steps")));
        own.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out = Vec::new();
        let mut at = 0.0;
        for (s, long, role) in own.into_iter().chain([(self.len(), 0.0, "")]) {
            let n = ((s - at) / 6.0).round().max(1.0);
            let each = (s - at) / n;
            out.extend((0..n as i32).map(|k| (at + each * k as f32, each, "quay.bay")));
            if long > 0.0 {
                out.push((s, long, role));
            }
            at = s + long;
        }
        out
    }

    /// Arc positions where a flight of water steps runs down the sea wall
    /// (the flight occupies [s, s + WATER_STEP_LEN] along the quay).
    fn water_steps(&self) -> Vec<f32> {
        let total = self.len();
        [0.15f32, 0.42, 0.7, 0.88]
            .iter()
            .map(|f| f * total)
            .filter(|s| {
                let (p, _, _) = self.at(*s + WATER_STEP_LEN * 0.5);
                !self.pier_near(p, 5.0)
            })
            .collect()
    }

    /// Promenade furniture along the inner edge: (arc length, lamp? else bench).
    fn furniture(&self) -> Vec<(f32, bool)> {
        let total = self.len();
        let mut out = Vec::new();
        let mut s = 8.0;
        let mut k = 0;
        while s < total - 6.0 {
            out.push((s, k % 2 == 0));
            s += 8.0;
            k += 1;
        }
        out
    }

    fn quay(&self, b: &mut B, lay: &Layout, active: &CheckActive<'_>) -> Result<(), String> {
        let mut rng = Rng::new(0xB0A2D);
        let y = self.deck_y;
        let p3 = |q: Vec2, yy: f32| Vec3::new(q.x, yy, q.y);
        let steps = self.water_steps();
        let inner = BW_HALF + crate::layout::QUAY_PROMENADE;
        let bays = self.bays();
        // bays run to the right of who looks out to sea
        let (_, n0) = self.bow(0.0);
        let right = (self.bw[1] - self.bw[0]).dot(Vec2::new(n0.y, -n0.x)) > 0.0;
        for (k, (from, long, role)) in bays.iter().enumerate() {
            active()?;
            let bed = (0..=4).map(|i| { let (c, nn) = self.bow(from + long * i as f32 / 4.0); let q = c + nn * (BW_HALF + 0.6); lay.h(q.x, q.y).min(-0.4) - 0.4 }).fold(f32::MAX, f32::min);
            let (first, last) = (k == 0, k + 1 == bays.len());
            let (start, finish) = if right { (first, last) } else { (last, first) };
            let own = [("long", *long), ("inner", inner), ("outer", BW_HALF), ("high", y), ("deep", (y - bed).min(12.0)), ("start", start as u8 as f32), ("finish", finish as u8 as f32), ("seed", (k % 5) as f32)];
            crate::riviera::bend(&mut b.m, role, &own, 0.0, |p| {
                let (c, nn) = self.bow(if right { from + p.x } else { from + long - p.x });
                (p3(c + nn * p.z, y + p.y), yaw_of(nn))
            });
        }
        // cast-iron bollards with mooring ropes and coils
        active()?;
        let mut s = 4.0;
        while s < self.len() - 2.0 {
            let (p, t, nn) = self.at(s);
            let near_pier = self.piers.iter().any(|(ps, _, _, _, _)| ps.distance(p) < PIER_HALF + 2.0);
            let near_steps = steps.iter().any(|ss| s > ss - 1.5 && s < ss + WATER_STEP_LEN + 1.5);
            if !near_pier && !near_steps {
                let bp = p3(p + nn * (BW_HALF - 0.75), y);
                crate::riviera::place(&mut b.m, &mut b.g, "quay.bollard", bp, yaw_of(nn));
                let roll = rng.f();
                if roll < 0.45 {
                    crate::riviera::prop(&mut b.m, "quay.line", &[("high", y)], rng.next_u64(), bp, yaw_of(nn));
                } else if roll < 0.7 {
                    let cc = bp - Vec3::new(nn.x, 0.0, nn.y) * 0.75 + Vec3::new(t.x, 0.0, t.y) * rng.range(-0.4, 0.4);
                    crate::riviera::prop(&mut b.m, "quay.coil", &[], rng.next_u64(), cc, rng.range(0.0, TAU));
                }
            }
            s += 9.0;
        }
        // fishermen's corner: net piles with floats, crates and barrels on the sea half
        active()?;
        let mut s = 11.0;
        while s < self.len() - 6.0 {
            let (p, t, nn) = self.at(s);
            if self.pier_near(p, 3.0) || steps.iter().any(|ss| s > ss - 2.0 && s < ss + WATER_STEP_LEN + 2.0) {
                s += 4.0;
                continue;
            }
            let base = p - nn * (BW_HALF + 0.6) + t * rng.range(-1.0, 1.0);
            let r = 1.0;
            crate::riviera::prop(&mut b.m, "quay.net", &[], rng.next_u64(), p3(base, y), yaw_of(nn) + rng.range(-0.6, 0.6));
            // crates or barrels beside it
            let side = base - t * (r + 0.9);
            if rng.f() < 0.55 {
                let yaw = yaw_of(nn) + rng.range(-0.3, 0.3);
                crate_box(b, p3(side, y), yaw);
                if rng.f() < 0.5 {
                    crate_box(b, p3(side, y + 0.29), yaw + rng.range(-0.3, 0.3));
                }
            } else {
                barrel(b, p3(side, y), 0.8);
            }
            s += rng.range(17.0, 26.0);
        }
        // lamps and benches on the inner edge of the promenade, benches facing the sea
        active()?;
        for (s, lamp) in self.furniture() {
            let (p, _, nn) = self.at(s);
            if lamp {
                lamp_post(b, p3(p - nn * (inner - 0.55), y), 3.6);
            } else {
                bench(b, p3(p - nn * (inner - 0.9), y), yaw_of(nn));
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------ piers
    fn piers(&self, b: &mut B, lay: &Layout, occ: &mut Vec<(Vec2, f32)>, active: &CheckActive<'_>) -> Result<(), String> {
        let mut rng = Rng::new(0x9123);
        let y = self.deck_y;
        for (pi, (s, dir, z0, len, head)) in self.piers.iter().enumerate() {
            active()?;
            let f = Fr::new(Vec3::new(s.x, 0.0, s.y), yaw_of(*dir));
            let (yaw, half) = (yaw_of(*dir), if *head { HEAD_HALF } else { PIER_HALF });
            let zd1 = if *head { len - HEAD_DEEP } else { *len };
            // its trunks go down to the deepest bed under it
            let bed = (0..=(len - z0) as i32).flat_map(|k| [-half, 0.0, half].map(|x| f.p(x, 0.0, z0 + k as f32))).map(|q| lay.h(q.x, q.z)).fold(y - 1.0, f32::min);
            let own = [("long", len - z0), ("wide", PIER_HALF * 2.0), ("head", if *head { HEAD_DEEP } else { 0.0 }), ("high", y), ("deep", (y - bed).min(12.0)), ("seed", pi as f32)];
            crate::riviera::place_with(&mut b.m, &mut b.g, "harbour.jetty", &own, f.p(0.0, y, *z0), yaw);
            // bollards and lamps
            for sx in [-1.0f32, 1.0] {
                crate::riviera::place(&mut b.m, &mut b.g, "quay.bollard", f.p(sx * (half - 0.35), y, len - 0.4), yaw);
            }
            lamp_post(b, f.p(-PIER_HALF + 0.25, y, if *head { zd1 - 0.5 } else { len - 1.2 }), 3.3);
            if *len - z0 > 14.0 {
                lamp_post(b, f.p(PIER_HALF - 0.25, y, (z0 + zd1) * 0.5), 3.3);
            }
            // cargo
            if pi % 2 == 1 {
                let zz = z0 + rng.range(3.0, (zd1 - z0 - 2.0).max(3.5));
                for k in 0..3 {
                    crate_box(b, f.p(-0.6 + (k % 2) as f32 * 0.7, y + (k / 2) as f32 * 0.3, zz + (k % 2) as f32 * 0.1), f.yaw + rng.range(-0.2, 0.2));
                }
                barrel(b, f.p(0.8, y, zz + 1.2), 0.85);
            }
            if *head {
                occ.push((v2(f.p(0.0, 0.0, len - HEAD_DEEP * 0.5)), 7.0));
                // the boathouse looks out to sea, a boat on the boards inside
                let c = f.p(-HEAD_HALF + 2.55, y, len - 4.3);
                crate::riviera::place(&mut b.m, &mut b.g, "harbour.boathouse", c, yaw);
                crate::riviera::place_with(&mut b.m, &mut b.g, "boat.rowing", &[("size", 0.85), ("paint", 2.0)], c + Vec3::Y * 0.30, yaw);
                for (x, z, h) in [(3.5, 5.6, 0.88), (2.85, 5.9, 0.88), (3.45, 6.35, 0.74)] {
                    barrel(b, f.p(x, y, len - z), h);
                }
                for (x, z, up) in [(3.3, 3.9, 0.0), (3.3, 3.2, 0.0), (3.35, 3.6, 0.3)] {
                    crate_box(b, f.p(x, y + up, len - z), f.yaw + rng.range(-0.2, 0.2));
                }
                bench(b, f.p(1.6, y, len - 5.2), yaw);
            }
        }
        Ok(())
    }

    // ------------------------------------------------------------------ piazza
    /// Chapel site on the landward side of the square, facing it, beside the lane that comes in
    /// there.
    fn chapel_site(&self) -> (Vec2, Vec2) {
        let pl = v2(self.plaza);
        let to_bay = (self.bay - pl).normalize();
        let clear = |fwd: Vec2| {
            let side = Vec2::new(fwd.y, -fwd.x);
            [-1.0f32, 0.0, 1.0].iter().all(|x| [8.9f32, 11.5, 14.0, 17.0, 19.9].iter().all(|z| self.road_clear(pl - fwd * *z + side * (x * 2.9), 0.7)))
        };
        let turned = (0..40).flat_map(|k| [k as f32, -(k as f32)]).map(|k| Vec2::from_angle(k * 0.035).rotate(to_bay));
        let fwd = turned.into_iter().find(|f| clear(*f)).unwrap_or(to_bay);
        (pl - fwd * 13.5, fwd)
    }

    /// The square behind the quay: a stone chapel with a bell gable, a
    /// fountain and cafe tables under umbrellas.
    fn piazza(&self, b: &mut B, lay: &Layout, occ: &mut Vec<(Vec2, f32)>) {
        let pl = v2(self.plaza);
        let (cc, fwd) = self.chapel_site();
        let (pts, bottom) = crate::town::chapel(&mut b.m, lay, cc, fwd, "harbour.chapel");
        b.st.foundations.push((pts, bottom));
        occ.push((cc, 7.5));
        // ivy up the chapel's sunny flank
        let side = Vec2::new(fwd.y, -fwd.x);
        for (k, z) in [(0u64, 1.6f32), (1, -1.4)] {
            let q = cc + side * 2.92 + fwd * z;
            let g = lay.h(q.x, q.y);
            b.life.push(crate::townlife::Anchor::new(crate::townlife::Kind::Ivy, Vec3::new(q.x, g, q.y), Vec3::new(side.x, 0.0, side.y), Vec3::new(1.1, 4.2, 0.3), 0x1A7 + k));
        }
        // a round square, and a lane up to it from the quay, both draped on the ground
        let ground = |q: Vec2| lay.h(q.x, q.y).max(self.deck_y - 0.02) + 0.04;
        let mid = self.at(self.len() * 0.5).0;
        let lane_a = mid - (self.bay - mid).normalize() * (BW_HALF + crate::layout::QUAY_PROMENADE - 0.05);
        let radius = SQUARE;
        crate::riviera::bend(&mut b.m, "harbour.square", &[("radius", radius)], self.deck_y, |p| {
            let q = pl + Vec2::new(p.x, p.z);
            (Vec3::new(q.x, ground(q) + p.y, q.y), 0.0)
        });
        let (way, half) = ((lane_a - pl).normalize(), 2.6);
        // its corners reach the round edge
        let from = (radius * radius - half * half as f32).sqrt() - 0.05;
        let side = Vec2::new(way.y, -way.x);
        // level across, one long bow along: over the highest ground near each step of it, and a
        // little more, as the land is drawn coarser than it is
        let long = lane_a.distance(pl) - from;
        let spot = |x: f32, z: f32| pl + way * (from + z) + side * x;
        const STEP: f32 = 0.45;
        let last = (long / STEP).ceil() as usize;
        let crest: Vec<f32> = (0..=last).map(|k| (0..=8).map(|i| ground(spot(half * (i as f32 / 4.0 - 1.0), k as f32 * STEP))).fold(f32::MIN, f32::max)).collect();
        let near = |v: &[f32], k: usize| [k.saturating_sub(3), (k + 3).min(last)].map(|e| v[e.min(k)..=e.max(k)].to_vec()).concat();
        let high: Vec<f32> = (0..=last).map(|k| near(&crest, k).into_iter().fold(f32::MIN, f32::max)).collect();
        let bow: Vec<f32> = (0..=last).map(|k| { let n = near(&high, k); n.iter().sum::<f32>() / n.len() as f32 + 0.05 }).collect();
        let bow = |z: f32| { let t = (z / STEP).clamp(0.0, last as f32 - 0.001); lerp(bow[t as usize], bow[t as usize + 1], t.fract()) };
        crate::riviera::bend(&mut b.m, "harbour.lane", &[("long", long), ("wide", half * 2.0)], self.deck_y, |p| {
            let q = spot(p.x, p.z);
            let own = smoothstep(0.0, 2.0, p.z);
            let y = ground(q) * (1.0 - own) + bow(p.z) * own - 0.006;
            // the kerb stands on the ground
            let foot = if p.y < -0.1 { p.y.min(lay.h(q.x, q.y) - 0.12 - y) } else { p.y };
            (Vec3::new(q.x, y + foot, q.y), yaw_of(way))
        });
        // the fountain, a dolphin towards the quay
        let c3 = Vec3::new(pl.x, lay.h(pl.x, pl.y).max(self.deck_y - 0.02) + 0.03, pl.y);
        let foot = crate::riviera::place(&mut b.m, &mut b.g, "harbour.fountain", c3, fwd.x.atan2(fwd.y) + PI * 0.25);
        occ.push((pl, foot + 0.6));
        // cafe tables in two arcs off the fountain, toward the houses
        let mut rng = Rng::new(0xCAFE);
        for k in 0..9 {
            let a = (k as f32 / 9.0) * TAU + 0.35;
            let d = Vec2::new(a.cos(), a.sin());
            if d.dot(fwd) > 0.6 || d.dot(-fwd) > 0.75 {
                continue;
            }
            let q = pl + d * rng.range(8.5, 10.5);
            if !self.road_clear(q, 0.8) {
                continue;
            }
            let gy = lay.h(q.x, q.y);
            crate::town::cafe_table_at(&mut b.m, Vec3::new(q.x, gy, q.y), rng.next_u64(), true);
        }
    }

    // ------------------------------------------------------------------ village
    /// Harbour-front houses: an arcaded, cafe-lined row right behind the
    /// promenade, a second row behind the first lane, a third further up and
    /// a ring of houses round the square. Built by `town::build_district`.
    fn village(&self, b: &mut B, lay: &Layout, occ: &mut Vec<(Vec2, f32)>, active: &CheckActive<'_>) -> Result<(), String> {
        use crate::town::{DistrictLot, HouseVariant};
        let mut rng = Rng::new(0xF15A);
        let plaza = v2(self.plaza);
        let mid = self.at(self.len() * 0.5).0;
        let inner = BW_HALF + crate::layout::QUAY_PROMENADE;
        let mut lots: Vec<DistrictLot> = Vec::new();
        let mut taken: Vec<(Vec2, f32)> = occ.clone();
        let try_lot = |lots: &mut Vec<DistrictLot>, taken: &mut Vec<(Vec2, f32)>, l: DistrictLot, ring: bool| -> bool {
            let side = Vec2::new(l.fwd.y, -l.fwd.x);
            let (hw, hd) = (l.w * 0.5, l.d * 0.5);
            let (mut gmin, mut gmax) = (f32::MAX, f32::MIN);
            for i in 0..=2 {
                for j in 0..=2 {
                    let q = l.c + side * (hw * (i as f32 - 1.0)) + l.fwd * (hd * (j as f32 - 1.0) + if j == 2 { 0.8 } else { 0.0 });
                    let g = lay.h(q.x, q.y);
                    gmin = gmin.min(g);
                    gmax = gmax.max(g);
                    if coast_s(q.x, q.y) < 0.002 || g < 0.3 || !self.road_clear(q, 0.9) || self.bw_dist(q) < inner - 0.4 {
                        return false;
                    }
                }
            }
            let rad = 0.5 * (l.w * l.w + l.d * l.d).sqrt();
            if gmax - gmin > 4.0 || (!ring && l.c.distance(plaza) < 17.0 + rad) {
                return false;
            }
            // keep a lane open from the quay up to the square
            if !ring && seg_dist(l.c, plaza, mid) < 5.5 + hw {
                return false;
            }
            let core = l.w.min(l.d) * 0.45;
            if taken.iter().any(|(q, r)| q.distance(l.c) < r + core) {
                return false;
            }
            taken.push((l.c, core));
            lots.push(l);
            true
        };
        // rows along the quay: (front setback from the quay centre line, depth range, variant mix, arc span)
        let rows: [(f32, (f32, f32), f32, f32); 6] = [
            (inner + 0.6, (8.6, 9.6), 0.72, 1.0),
            (28.8, (7.0, 8.4), 0.0, 0.96),
            (52.8, (6.6, 8.0), 0.0, 0.9),
            (64.6, (6.6, 7.6), 0.0, 0.85),
            (78.0, (6.6, 7.6), 0.0, 0.8),
            (91.0, (6.4, 7.4), 0.0, 0.7),
        ];
        let total = self.len();
        for (ri, (set, (d0, d1), p_arc, span)) in rows.iter().enumerate() {
            let mut s = total * 0.5 * (1.0 - span) + rng.range(0.0, 2.0);
            let s_end = total * 0.5 * (1.0 + span);
            let mut block = 0;
            while s < s_end {
                let w = rng.range(6.4, 9.2);
                let d = rng.range(*d0, *d1);
                let (p, _, nn) = self.at(s);
                let r_here = p.distance(self.bay).max(30.0);
                let c = p - nn * (set + d * 0.5);
                // houses sit on a wider arc than the quay line: convert width to arc length
                let k = r_here / (r_here + set + d * 0.5);
                let arcade = rng.f() < *p_arc;
                let floors = if ri == 0 { 2 + u32::from(rng.f() < 0.45) } else { 1 + u32::from(rng.f() < 0.6) };
                let var = if arcade { HouseVariant::Arcade } else { HouseVariant::Harbour };
                let l = DistrictLot { c, fwd: nn, w, d, floors, seed: rng.next_u64(), var };
                let ok = try_lot(&mut lots, &mut taken, l, false);
                block += 1;
                // terraced in blocks of 3-5 with alleys between
                let gap = if ok && block < 3 + (rng.next_u64() % 3) as usize { 0.15 } else {
                    block = 0;
                    rng.range(2.6, 3.6)
                };
                s += (w + gap) * k;
            }
        }
        // ring round the square (not on the seaward side, which opens to the quay)
        let to_bay = (self.bay - plaza).normalize();
        let mut a = 0.0;
        while a < TAU {
            let w = rng.range(6.6, 8.4);
            let d = rng.range(7.0, 8.2);
            let r = 16.5 + d * 0.5;
            let dir = Vec2::new(a.cos(), a.sin());
            a += (w + rng.range(0.1, 1.2)) / r;
            if dir.dot(to_bay) > 0.35 {
                continue;
            }
            let l = DistrictLot { c: plaza + dir * r, fwd: -dir, w, d, floors: 2 + u32::from(rng.f() < 0.3), seed: rng.next_u64(), var: if rng.f() < 0.35 { HouseVariant::Arcade } else { HouseVariant::Harbour } };
            try_lot(&mut lots, &mut taken, l, true);
        }
        // lanes: promenade, the village lanes and the roads near the harbour
        let mut lanes: Vec<(Vec<Vec2>, f32)> = vec![((0..=(self.len() / 4.0) as i32).map(|k| self.bow(k as f32 * 4.0)).map(|(c, nn)| c - nn * (inner * 0.5)).collect(), inner * 0.5 + BW_HALF * 0.5)];
        for (pts, hw) in &self.roads {
            if pts.iter().any(|p| p.distance(self.bay) < 320.0) {
                lanes.push((pts.clone(), *hw));
            }
        }
        lanes.push((vec![plaza, mid], 2.5));
        let dist = crate::town::build_district_checked(lay, &lots, &lanes, active)?;
        active()?;
        b.st.houses = lots.len();
        b.st.foundations.extend(dist.foundations);
        b.life.extend(dist.life);
        b.m.append(&dist.content.opaque, bevy_math::Mat4::IDENTITY);
        b.g.append(&dist.content.glass, bevy_math::Mat4::IDENTITY);
        b.extra.extend(dist.content.instanced);
        for l in &lots {
            occ.push((l.c, 0.5 * l.w.max(l.d)));
        }
        Ok(())
    }
}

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

/// Foot of the lighthouse.
#[must_use]
pub fn lighthouse_at(lay: &Layout) -> Vec3 {
    let p = lighthouse_site(lay, &Harbour::new(lay));
    Vec3::new(p.x, lay.h(p.x, p.y), p.y)
}

fn lighthouse(b: &mut B, lay: &Layout, p: Vec2, bay: Vec2, active: &CheckActive<'_>) -> Result<(), String> {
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
    let to_bay = (bay - p).normalize();
    crate::riviera::place_with(&mut b.m, &mut b.g, "lighthouse", &[("sunk", (hi - lo + 0.6).clamp(0.1, 8.0))], base, to_bay.x.atan2(to_bay.y));
    // keeper's cottage beside the tower (landward)
    let side = Vec2::new(-to_bay.y, to_bay.x);
    let cpos = p + side * 9.5 - to_bay * 2.0;
    if coast_s(cpos.x, cpos.y) > 0.005 {
        use crate::town::{DistrictLot, HouseVariant};
        let lot = DistrictLot { c: cpos, fwd: to_bay, w: 6.6, d: 6.4, floors: 1, seed: 0x1167, var: HouseVariant::Harbour };
        let cottage = crate::town::build_district_checked(lay, &[lot], &[], active)?;
        b.st.foundations.extend(cottage.foundations);
        b.life.extend(cottage.life);
        b.m.append(&cottage.content.opaque, bevy_math::Mat4::IDENTITY);
        b.g.append(&cottage.content.glass, bevy_math::Mat4::IDENTITY);
        b.extra.extend(cottage.content.instanced);
    }
    b.gy = f32::NEG_INFINITY;
    Ok(())
}

// ============================================================================
// Stone arch bridges
// ============================================================================

/// Built over the river's water at the crossing; the road over it lies at `c`.
fn bridge(b: &mut B, lay: &Layout, c: Vec3, yaw: f32, span: f32) {
    let near = |r: &&Vec3| v2(**r).distance_squared(v2(c));
    let water = lay.river.iter().min_by(|p, q| near(p).total_cmp(&near(q))).map_or(0.5, |r| r.y);
    let along = Vec2::new(yaw.sin(), yaw.cos());
    let bed = (-8..=8).map(|k| { let q = v2(c) + along * (k as f32 / 8.0 * (span * 0.5)); lay.h(q.x, q.y) }).fold(f32::MAX, f32::min);
    let own = [("long", span), ("high", c.y - water), ("sunk", (water - bed + 0.6).clamp(0.5, 5.0))];
    crate::riviera::place_with(&mut b.m, &mut b.g, "river.bridge", &own, Vec3::new(c.x, water, c.z), yaw);
}

// ============================================================================
// Blast door in the cliff
// ============================================================================

fn blast_door(b: &mut B, lay: &Layout) {
    let d0 = lay.bunker_door;
    // The cliff leans back above the door's ground point, so the front stands
    // forward to keep the door clear of the rock.
    let f = Fr::new(d0, lay.bunker_yaw);
    let f = Fr::new(f.p(0.0, 0.0, 3.6), lay.bunker_yaw);
    let (wide, court) = (11.0f32, 12.4f32);
    let mut low = d0.y;
    for i in 0..=8 {
        for j in 0..=4 {
            let p = f.p(lerp(-wide, wide, i as f32 / 8.0), 0.0, lerp(0.0, court, j as f32 / 4.0));
            low = low.min(lay.h(p.x, p.z));
        }
    }
    let own = [("deep", 15.0), ("court", court), ("sunk", (d0.y - low + 0.4).clamp(0.1, 8.0))];
    crate::riviera::place_with(&mut b.m, &mut b.g, "cliff.door", &own, f.o, lay.bunker_yaw);
    // pipes along the cliff
    let pipe = metal([0.35, 0.33, 0.3]);
    let rust = metal([0.36, 0.2, 0.12]);
    for (k, (yy, r)) in [(2.3f32, 0.18f32), (2.85, 0.12), (3.3, 0.1)].iter().enumerate() {
        let pm = if k == 0 { &rust } else { &pipe };
        let z = k as f32 * 0.35;
        let a = f.p(9.0, *yy, z);
        let e = f.p(17.0 + k as f32 * 0.6, *yy, z);
        b.cyl(a, e, *r, 12, pm, false);
        let g = lay.h(e.x, e.z);
        b.cyl(e + Vec3::Y * *r, Vec3::new(e.x, g - 0.3, e.z), *r, 12, pm, false);
        b.lathe(e - f.x * 0.05, Vec3::Y, &[(0.0, -r - 0.05), (r + 0.05, -r - 0.05), (r + 0.05, r + 0.05), (0.0, r + 0.05)], 12, pm, false, false);
        let mut x = 10.5;
        while x < 17.0 {
            b.lathe(f.p(x, *yy, z), f.x, &[(0.0, 0.0), (r + 0.06, 0.0), (r + 0.06, 0.1), (0.0, 0.1)], 12, &pipe, false, false);
            x += 2.2;
        }
    }
    for x in [11.6f32, 14.8] {
        f.bmm(b, Vec3::new(x - 0.08, 0.0, -0.3), Vec3::new(x + 0.08, 3.6, 1.0), &metal([0.15, 0.15, 0.14]), 1);
    }
    for (x, z) in [(-9.6f32, 13.1f32), (9.6, 13.1), (-5.6, 13.4), (5.6, 13.4)] {
        let p = f.p(x, 0.0, z);
        crate::riviera::place(&mut b.m, &mut b.g, "quay.bollard", Vec3::new(p.x, lay.h(p.x, p.z), p.z), lay.bunker_yaw);
    }
    let rx = 9.5;
    // the forecourt is a deck of `play::world`
    b.st.foundations.push((vec![v2(f.p(-rx, 0.0, -15.6)), v2(f.p(rx, 0.0, -15.6)), v2(f.p(rx, 0.0, 0.0)), v2(f.p(-rx, 0.0, 0.0))], d0.y - 1.0));
}

// ============================================================================
// Fire lookout tower
// ============================================================================

/// Its deck lies 18.2 m over the lowest of its feet; `play::world` lets people climb it.
fn lookout(b: &mut B, lay: &Layout) {
    let (reach, yaw) = (3.6f32, 0.35f32);
    let f = Fr::new(Vec3::new(lay.lookout.x, 0.0, lay.lookout.z), yaw);
    let feet = [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let ground = feet.map(|(x, z)| { let p = f.p(x * reach, 0.0, z * reach); lay.h(p.x, p.z) });
    let low = ground.iter().copied().fold(f32::MAX, f32::min);
    let own: Vec<(&str, f32)> = ["foot1", "foot2", "foot3", "foot4"].into_iter().zip(ground.map(|g| g - low)).collect();
    crate::riviera::place_with(&mut b.m, &mut Mesh::new(), "lookout", &own, f.o.with_y(low), yaw);
    b.st.foundations.push((feet.iter().map(|(x, z)| v2(f.p(x * (reach + 0.5), 0.0, z * (reach + 0.5)))).collect(), low - 0.6));
}

// ============================================================================
// Weather spire
// ============================================================================

/// Its pipes stand on a plinth of 3.5 m; `play::world` holds people off it.
fn spire(b: &mut B, lay: &Layout, active: &CheckActive<'_>) -> Result<(), String> {
    let c = v2(lay.spire);
    let ring = |r: f32| (0..12).map(move |k| c + Vec2::from_angle(k as f32 * TAU / 12.0) * r);
    let (lo, hi) = ring(3.6).map(|p| lay.h(p.x, p.y)).fold((f32::MAX, f32::MIN), |a, h| (a.0.min(h), a.1.max(h)));
    let base = Vec3::new(c.x, hi, c.y);
    crate::riviera::place_with(&mut b.m, &mut b.g, "mast", &[("sunk", (hi - lo + 0.5).clamp(0.1, 8.0))], base, 0.4);
    b.st.foundations.push((ring(3.6).collect(), lo - 0.5));
    // the weather keeper's hut
    use crate::town::{DistrictLot, HouseVariant};
    let fwd = Vec2::new(0.4f32.sin(), 0.4f32.cos());
    let lot = DistrictLot { c: c + fwd * 9.6, fwd, w: 5.6, d: 5.0, floors: 1, seed: 0x3E47, var: HouseVariant::Harbour };
    let hut = crate::town::build_district_checked(lay, &[lot], &[], active)?;
    b.st.foundations.extend(hut.foundations);
    b.life.extend(hut.life);
    b.m.append(&hut.content.opaque, bevy_math::Mat4::IDENTITY);
    b.g.append(&hut.content.glass, bevy_math::Mat4::IDENTITY);
    b.extra.extend(hut.content.instanced);
    Ok(())
}

// ============================================================================
// SW surf beach
// ============================================================================

/// How far `p` is from the edge of the nearest road (m); negative on it.
fn off_road(lay: &Layout, p: Vec2) -> f32 {
    let mut best = f32::MAX;
    for r in &lay.roads {
        let n = r.pts.len();
        for k in 0..if r.closed { n } else { n - 1 } {
            best = best.min(seg_dist(p, v2(r.pts[k]), v2(r.pts[(k + 1) % n])) - 0.5 * r.width);
        }
    }
    best
}

/// Whether the railway, if there is one, passes further than `reach` metres from `p`.
fn off_rails(lay: &Layout, p: Vec2, reach: f32) -> bool {
    lay.railway.as_ref().is_none_or(|r| r.beside(p, reach).is_none())
}

/// Where the surf hut stands: the most level spot behind the beach that is clear of the roads, so
/// that it needs no tall legs.
pub fn hut_site(lay: &Layout) -> Vec2 {
    let sea = lay.surf_dir.normalize();
    let inl = -sea;
    let tan = Vec2::new(inl.y, -inl.x);
    let mut best = (f32::MAX, Vec2::ZERO);
    for i in 0..=12 {
        for k in -10i32..=10 {
            let c = v2(lay.surf_beach) + inl * (27.0 + 1.5 * i as f32) + tan * (1.5 * k as f32);
            // no train through the kitchen
            let rails = if off_rails(lay, c, 13.0) { 0.0 } else { 40.0 };
            // hut, deck and the foot of its stairs
            let hs = (0..=4).flat_map(|x| (0..=5).map(move |z| (x as f32 * 2.4 - 4.8, z as f32 * 2.2 - 3.6))).map(|(x, z)| lay.h(c.x + tan.x * x - inl.x * z, c.y + tan.y * x - inl.y * z));
            let (lo, hi) = hs.fold((f32::MAX, f32::MIN), |a, h| (a.0.min(h), a.1.max(h)));
            // the hut and its stairs reach 6.5 m from their middle; a car needs its verge
            let near = (8.5 - off_road(lay, c + sea * 1.9)).max(0.0);
            let cost = hi - lo + if lo < 1.4 { 10.0 } else { 0.0 } + 0.01 * k.abs() as f32 + 5.0 * near + rails;
            if cost < best.0 {
                best = (cost, c);
            }
        }
    }
    best.1
}

fn surf_beach(b: &mut B, lay: &Layout) {
    let mut rng = Rng::new(0x5EAF);
    let wl = v2(lay.surf_beach);
    let sea = lay.surf_dir.normalize();
    let inl = -sea;
    let tan = Vec2::new(-sea.y, sea.x);
    let ground = |p: Vec2| lay.h(p.x, p.y);
    // ---- surf hut with its cafe
    let sp = hut_site(lay);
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
    // the ground falls on under the stairs, so their foot is looked for a few times
    let drop = (0..6).fold(0.6f32, |d, _| {
        let foot = f.p(0.0, 0.0, hd + deck_d + d * 1.67);
        (y0 - lay.h(foot.x, foot.z) + 0.05).clamp(0.2, 2.6)
    });
    let turn = yaw;
    let own = [("drop", drop), ("sunk", (y0 - gmin + 0.5).min(5.0))];
    crate::riviera::place_with(&mut b.m, &mut b.g, "beach.hut", &own, f.p(0.0, 0.0, 0.0), turn);
    for (k, x) in [-3.0f32, 3.0].iter().enumerate() {
        crate::town::cafe_table_at(&mut b.m, f.p(*x, 0.0, hd + 1.45), k as u64 + 3, false);
    }
    // ---- board rack beside it
    let rk = f0.p(hw + 3.2, 0.0, 1.5);
    crate::riviera::place(&mut b.m, &mut b.g, "beach.rack", Vec3::new(rk.x, lay.h(rk.x, rk.z), rk.z), turn + FRAC_PI_2);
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
        if lay.masks(p.x, p.y).road > 0.2 || !off_rails(lay, p, 5.5) {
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
        let ly = turn + rng.range(-0.3, 0.3);
        for s in [-1.0f32, 1.0] {
            if rng.f() < 0.25 {
                continue;
            }
            let lp = p + tan * s * 0.9;
            crate::riviera::lay_down(&mut b.m, "beach.lounger", rng.next_u64(), Vec3::new(lp.x, ground(lp), lp.y), lay.normal(lp.x, lp.y), ly);
        }
        if rng.f() < 0.6 {
            let tp = p + sea * 2.2 + tan * rng.range(-1.0, 1.0);
            let at = Vec3::new(tp.x, ground(tp) + 0.01, tp.y);
            crate::riviera::lay_down(&mut b.m, "beach.towel", rng.next_u64(), at, lay.normal(tp.x, tp.y), rng.range(0.0, PI));
        }
    }
    // ---- lifeguard tower
    let lp = (0..12).map(|k| wl + inl * (12.0 - 0.5 * k as f32) + tan * 22.0).find(|p| off_rails(lay, *p, 7.5)).unwrap_or(wl + inl * 12.0 + tan * 22.0);
    let lg = ground(lp);
    let lf = Fr::new(Vec3::new(lp.x, lg, lp.y), yaw);
    b.gy = lg;
    b.st.foundations.push(([(-1.3f32, -1.3f32), (1.3, -1.3), (1.3, 1.3), (-1.3, 1.3)].iter().map(|(x, z)| v2(lf.p(*x, 0.0, *z))).collect(), lg - 0.8));
    let legs = [(-1.4f32, -1.4f32), (1.4, -1.4), (1.4, 1.4), (-1.4, 1.4)].map(|(x, z)| { let p = lf.p(x, 0.0, z); lay.h(p.x, p.z) });
    let re = lf.p(0.0, 0.0, -5.8);
    let own = [("sunk", lg - legs.into_iter().fold(lg, f32::min) + 0.8), ("ramp", (lay.h(re.x, re.z) - lg).clamp(-1.5, 1.5))];
    crate::riviera::place_with(&mut b.m, &mut b.g, "beach.watch", &own, Vec3::new(lp.x, lg, lp.y), turn);
    // upright boards in the sand near the tower
    for k in 0..4 {
        let bp = lp + tan * (3.0 + k as f32 * 0.7) + inl * 1.5;
        crate::riviera::prop(&mut b.m, "beach.board", &[], k as u64, Vec3::new(bp.x, ground(bp), bp.y), turn + rng.range(-0.3, 0.3));
    }
    b.gy = f32::NEG_INFINITY;
}

// ============================================================================
// Tests
// ============================================================================

/// Gameplay collision volumes of the harbour buildings (houses, stilt
/// houses, market halls, lighthouse, sheds, surf shack, blast door): each
/// footprint polygon (xz, convex) with its foundation bottom and the highest
/// built point inside it, read back from the built mesh. The lookout tower
/// and the spire are left out (open frames the play world models itself).
/// A standalone or edited layout falls back to the same measurement from a fresh build.
pub fn building_volumes(lay: &Layout) -> Vec<(Vec<Vec2>, f32, f32)> {
    if let Some((key, volumes)) = lay.harbor_volumes.get() {
        if *key == crate::scene::district_key(lay) {
            return volumes.clone();
        }
    }
    let (c, st) = build_inner(lay);
    mesh_volumes(lay, &c.opaque, st.foundations)
}

pub(crate) fn mesh_volumes(lay: &Layout, opaque: &Mesh, foundations: Vec<(Vec<Vec2>, f32)>) -> Volumes {
    // bucket opaque vertices on a 4 m grid for the top read-back
    const CELL_M: f32 = 4.0;
    let key = |x: f32, z: f32| ((x / CELL_M).floor() as i32, (z / CELL_M).floor() as i32);
    let mut grid: std::collections::HashMap<(i32, i32), f32> = std::collections::HashMap::new();
    for v in &opaque.vertices {
        let e = grid.entry(key(v.pos[0], v.pos[2])).or_insert(f32::MIN);
        *e = e.max(v.pos[1]);
    }
    let open_frames = [v2(lay.lookout), v2(lay.spire)];
    foundations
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

/// Grindable edges of the quay for the skateboard
/// (`play::world::grind_rails`): the raised coping stones along the sea
/// edge (broken at piers and water steps, in the same bays as `quay` lays them) and
/// the seat edge of each promenade bench. Each entry is a polyline (m,
/// world) and a rail radius.
pub fn grind_lines(lay: &Layout) -> Vec<(Vec<Vec3>, f32)> {
    let h = Harbour::new(lay);
    let y = h.deck_y;
    let mut out = Vec::new();
    // plain bays that follow each other make one line
    let mut run: Vec<Vec3> = Vec::new();
    for (from, long, role) in h.bays() {
        if role != "quay.bay" {
            if run.len() >= 2 {
                out.push((std::mem::take(&mut run), 0.1));
            }
            run.clear();
            continue;
        }
        let n = long.ceil();
        run.extend((i32::from(!run.is_empty())..=n as i32).map(|k| h.bow(from + long * k as f32 / n)).map(|(c, nn)| c + nn * (BW_HALF - 0.21)).map(|q| Vec3::new(q.x, y + 0.14, q.y)));
    }
    if run.len() >= 2 {
        out.push((run, 0.1));
    }
    // benches on the inner edge (seat slats 0.48 m up, 1.8 m long)
    let inner = BW_HALF + crate::layout::QUAY_PROMENADE;
    for (s, lamp) in h.furniture() {
        if lamp {
            continue;
        }
        let (p, _, nn) = h.at(s);
        let bp = p - nn * (inner - 0.9);
        let x = Vec2::new(nn.y, -nn.x);
        let a = bp - x * 0.9;
        let b = bp + x * 0.9;
        out.push((vec![Vec3::new(a.x, y + 0.48, a.y), Vec3::new(b.x, y + 0.48, b.y)], 0.12));
    }
    out
}

/// Walkable harbour decks for gameplay: `(a, b, half width, deck top y)`
/// strips — the quay with its promenade (centre line pulled landward to the
/// middle of the paving), then every pier (and pier head).
pub fn deck_strips(lay: &Layout) -> Vec<(Vec2, Vec2, f32, f32)> {
    let h = Harbour::new(lay);
    let y = h.deck_y;
    let half_prom = crate::layout::QUAY_PROMENADE * 0.5;
    let line: Vec<Vec2> = (0..h.bw.len()).map(|i| h.bw[i] - h.nrm(i) * half_prom).collect();
    let mut out: Vec<(Vec2, Vec2, f32, f32)> = line.windows(2).map(|w| (w[0], w[1], BW_HALF + half_prom, y)).collect();
    for (s, dir, z0, len, head) in &h.piers {
        let zd1 = if *head { len - HEAD_DEEP } else { *len };
        out.push((*s + *dir * *z0, *s + *dir * zd1, PIER_HALF, y));
        if *head {
            out.push((*s + *dir * zd1, *s + *dir * *len, HEAD_HALF, y));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri_total(c: &Content) -> usize {
        // modelled roof tiles and ivy leaves only draw within tens of metres
        let near = |n: &str| n.ends_with("_near") || n.contains("ivy_leaf");
        // and plants thin out: what counts is how they are from afar
        let afar = |s: &InstancedSet| s.far.last().map_or(&s.mesh, |(_, m)| m).triangle_count() * s.instances.len();
        c.opaque.triangle_count() + c.glass.triangle_count() + c.instanced.iter().filter(|s| !near(&s.name)).map(afar).sum::<usize>()
    }

    #[test]
    fn harbour_and_landmarks() {
        let lay = Layout::new();
        let (c, st) = build_inner(&lay);
        let total = tri_total(&c);
        println!(
            "harbor: opaque {} tris, glass {} tris, instanced {:?}, total {}, houses {}",
            c.opaque.triangle_count(),
            c.glass.triangle_count(),
            c.instanced.iter().map(|s| (s.name.clone(), s.mesh.triangle_count(), s.instances.len())).collect::<Vec<_>>(),
            total,
            st.houses
        );
        {
            let pl = lay.harbor.plaza;
            let mut mx = f32::MIN;
            for i in -9..=9 { for j in -9..=9 { mx = mx.max(lay.h(pl.x + i as f32, pl.z + j as f32)); } }
            println!("plaza y {} max terrain within 9 m {}", pl.y, mx);
        }
        // the carved fountain alone is some 625,000; the clusters thin it out with distance
        // and quay, jetties, square, white lanes and beach, stone by stone, another half million
        // the grown plants of the harbour town, all as they are from afar, 0.6 million more; the hospital with all its rooms is 0.23 million
        assert!(total <= 4_350_000, "triangle budget exceeded: {total}");
        assert!((40..=110).contains(&st.houses), "house count {}", st.houses);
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

    /// The surf hut once stood across the coast road, and every car that came by hit it.
    #[test]
    fn nothing_is_built_on_a_road() {
        let lay = Layout::new();
        let (_, st) = build_inner(&lay);
        let mut on: Vec<String> = Vec::new();
        for (corners, _) in &st.foundations {
            let mid = corners.iter().copied().sum::<Vec2>() / corners.len() as f32;
            // their footpaths end at them
            if [v2(lay.lookout), v2(lay.spire)].iter().any(|o| o.distance(mid) < 1.0) {
                continue;
            }
            let n = corners.len();
            let edge = (0..n).flat_map(|k| (0..8).map(move |i| (k, i as f32 / 8.0))).map(|(k, t)| corners[k].lerp(corners[(k + 1) % n], t));
            let clear = edge.chain([mid]).map(|p| off_road(&lay, p)).fold(f32::MAX, f32::min);
            if clear < 0.3 {
                on.push(format!("{mid:.0} by {clear:.1} m"));
            }
        }
        assert!(on.is_empty(), "stands on a road: {on:?}");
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
                // foliage cards and leaves are two-sided, cards with normals bent to the crown on purpose
                if [mat::FOLIAGE, mat::LEAF].contains(&m.vertices[a].mat) {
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

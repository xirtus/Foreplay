//! Marine content for Fernbank Island.
//!
//! * The underwater glass tunnel ring: a smooth 54-segment acrylic vault over a
//!   polished dark-stone tile walkway, instanced 2.5 m bench / plinth modules
//!   along both walls (cyan under-glow, LED slots, warm spots), slim bevelled
//!   gunmetal arch frames with a cyan LED line every 5 m, a gunmetal keel
//!   underneath and cradles anchored in the sea-floor trench.
//! * Two geodesic observation domes with slim strut frames, base ring,
//!   seating, LED rings and airlock collars where the tube enters.
//! * The junction hub where the spur leaves the ring, the spur itself, its
//!   concrete sea-bed portal, and the concrete-and-glass shore pavilion.
//! * Reef dressing (instanced coral, sponges, fans, anemones, kelp, starfish,
//!   shells, rubble), fish schools, reef fish, hammerheads and eagle rays.
//! * Boats (motor yacht, speed boats, fishing boats, sailboats, RIBs) and
//!   navigation / tunnel marker buoys.
//!
//! Everything is procedural and deterministic.

use std::collections::{HashMap, HashSet};
use std::f32::consts::{PI, TAU};

use bevy_math::{EulerRot, Mat4, Quat, Vec2, Vec3};

use crate::layout::{Layout, Tunnel, EXT_X, EXT_Z};
use crate::mesh::{mat, Content, Instance, InstancedSet, Mesh, Paint, Rng, Swim};
use crate::noise::{lerp, smoothstep};

// ----------------------------------------------------------------------------
// Palette (linear RGB)
// ----------------------------------------------------------------------------

const GRAPHITE: [f32; 3] = [0.045, 0.048, 0.052];
const KICK: [f32; 3] = [0.03, 0.032, 0.035];
const GUNMETAL: [f32; 3] = [0.11, 0.115, 0.125];
const GUNMETAL_D: [f32; 3] = [0.065, 0.07, 0.075];
const STEEL_L: [f32; 3] = [0.17, 0.18, 0.19];
const CYAN_LED: [f32; 3] = [0.06, 1.5, 2.4];
const RIB_LED: [f32; 3] = [0.7, 1.8, 2.3];
const WARM_LED: [f32; 3] = [3.2, 2.1, 1.1];
const GLASS_TINT: [f32; 3] = [0.82, 0.95, 1.0];
const CHROME: [f32; 3] = [0.85, 0.86, 0.88];
const CONCRETE_C: [f32; 3] = [0.52, 0.51, 0.48];
const TEAK: [f32; 3] = [0.55, 0.37, 0.21];
const FLOOR_STONE: [f32; 3] = [0.045, 0.048, 0.052];
const BENCH: [f32; 3] = [0.075, 0.078, 0.085];

/// Ring angle of the spur junction (matches `layout::build_tunnel_features`).
const HUB_T: f32 = 1.62;
const HUB_R: f32 = 7.5;
/// Ring angle of the `09_tunnel_inside` camera (it looks back along the ring,
/// toward decreasing angle, at the south-west dome). Shared with `views.rs`
/// so the reef dressing and the sea life frame that shot.
pub const VIEW_TUNNEL_T: f32 = 2.426;
/// Shore pavilion position (east of the river mouth, on the beach).
const PAVILION: Vec2 = Vec2::new(36.0, 366.0);

// ----------------------------------------------------------------------------
// Small geometry toolkit
// ----------------------------------------------------------------------------

fn pnt(m: u32, c: [f32; 3]) -> Paint {
    Paint::new(m, c)
}

fn ang(a_deg: f32) -> Vec2 {
    let a = a_deg.to_radians();
    Vec2::new(a.sin(), a.cos())
}

/// A path frame: position, tangent, side (lateral) and up axes, arc length.
#[derive(Clone, Copy, Debug)]
struct Frame {
    p: Vec3,
    t: Vec3,
    s: Vec3,
    u: Vec3,
    d: f32,
}

impl Frame {
    fn horiz(p: Vec3, t: Vec3, d: f32) -> Self {
        let t = Vec3::new(t.x, 0.0, t.z).normalize();
        Self { p, t, s: Vec3::Y.cross(t).normalize(), u: Vec3::Y, d }
    }
    fn at(&self, q: Vec2) -> Vec3 {
        self.p + self.s * q.x + self.u * q.y
    }
    fn dir(&self, n: Vec2) -> Vec3 {
        self.s * n.x + self.u * n.y
    }
}

/// A 2D profile polyline with per-point normals, swept along frames.
#[derive(Clone, Debug)]
struct Strip {
    pts: Vec<Vec2>,
    nrm: Vec<Vec2>,
    ao: Vec<f32>,
    paint: Paint,
}

impl Strip {
    fn new(pts: Vec<Vec2>, nrm: Vec<Vec2>, paint: Paint) -> Self {
        let ao = vec![paint.ao; pts.len()];
        Self { pts, nrm, ao, paint }
    }
    fn flat(a: Vec2, b: Vec2, n: Vec2, paint: Paint) -> Self {
        Self::new(vec![a, b], vec![n, n], paint)
    }
    /// Arc around `c`; angles in degrees measured from +Y toward +X.
    fn arc(c: Vec2, r: f32, a0: f32, a1: f32, n: usize, outward: bool, paint: Paint) -> Self {
        let sg = if outward { 1.0 } else { -1.0 };
        let mut pts = Vec::new();
        let mut nrm = Vec::new();
        for i in 0..=n {
            let d = ang(a0 + (a1 - a0) * i as f32 / n as f32);
            pts.push(c + d * r);
            nrm.push(d * sg);
        }
        Self::new(pts, nrm, paint)
    }
    /// Smooth polyline; normals on the right of travel ((dy, -dx)).
    fn poly(pts: Vec<Vec2>, paint: Paint) -> Self {
        let n = pts.len();
        let mut nrm = vec![Vec2::ZERO; n];
        for i in 0..n - 1 {
            let d = (pts[i + 1] - pts[i]).normalize_or_zero();
            let nn = Vec2::new(d.y, -d.x);
            nrm[i] += nn;
            nrm[i + 1] += nn;
        }
        for v in &mut nrm {
            *v = v.normalize_or_zero();
        }
        Self::new(pts, nrm, paint)
    }
    fn mirror(&self) -> Self {
        let mut s = self.clone();
        for p in &mut s.pts {
            p.x = -p.x;
        }
        for n in &mut s.nrm {
            n.x = -n.x;
        }
        s
    }
    fn ao(mut self, ao: &[f32]) -> Self {
        self.ao = ao.to_vec();
        self
    }
}

/// Closed rounded rectangle (CCW) with outward normals, `per` points per corner.
fn rrect_strip(x0: f32, x1: f32, y0: f32, y1: f32, c: f32, per: usize, paint: Paint) -> Strip {
    let corners = [(x1 - c, y0 + c, -90.0f32), (x1 - c, y1 - c, 0.0), (x0 + c, y1 - c, 90.0), (x0 + c, y0 + c, 180.0)];
    let mut pts = Vec::new();
    let mut nrm = Vec::new();
    for (cx, cy, a0) in corners {
        for k in 0..per {
            let a = (a0 + 90.0 * k as f32 / (per - 1).max(1) as f32).to_radians();
            let d = Vec2::new(a.cos(), a.sin());
            pts.push(Vec2::new(cx, cy) + d * c);
            nrm.push(d);
        }
    }
    pts.push(pts[0]);
    nrm.push(nrm[0]);
    Strip::new(pts, nrm, paint)
}

fn vpos(m: &Mesh, i: u32) -> Vec3 {
    Vec3::from(m.vertices[i as usize].pos)
}

fn vnrm(m: &Mesh, i: u32) -> Vec3 {
    Vec3::from(m.vertices[i as usize].normal)
}

/// Sweep a strip along frames. Winding is chosen so faces agree with normals.
fn sweep(m: &mut Mesh, fr: &[Frame], st: &Strip, keep: Option<&dyn Fn(Vec3) -> bool>) {
    let np = st.pts.len();
    let nf = fr.len();
    if np < 2 || nf < 2 {
        return;
    }
    let mut u = vec![0.0f32; np];
    for k in 1..np {
        u[k] = u[k - 1] + (st.pts[k] - st.pts[k - 1]).length();
    }
    let base = m.vertices.len() as u32;
    for f in fr {
        for k in 0..np {
            let mut p = st.paint;
            p.ao = st.ao[k];
            m.vertex(f.at(st.pts[k]), f.dir(st.nrm[k]), Vec2::new(u[k], f.d), &p);
        }
    }
    let idx = |i: usize, k: usize| base + (i * np + k) as u32;
    let mut score = 0.0;
    for i in [(nf - 1) / 2, 0] {
        for k in 0..np - 1 {
            let pa = vpos(m, idx(i, k));
            let pb = vpos(m, idx(i, k + 1));
            let pd = vpos(m, idx(i + 1, k));
            let n = (pb - pa).cross(pd - pa);
            score += n.dot(vnrm(m, idx(i, k)) + vnrm(m, idx(i, k + 1)));
        }
    }
    let flip = score < 0.0;
    for i in 0..nf - 1 {
        for k in 0..np - 1 {
            let (a, b, c, d) = (idx(i, k), idx(i, k + 1), idx(i + 1, k + 1), idx(i + 1, k));
            if let Some(f) = keep {
                let ctr = (vpos(m, a) + vpos(m, b) + vpos(m, c) + vpos(m, d)) * 0.25;
                if !f(ctr) {
                    continue;
                }
            }
            if flip {
                m.quad_idx(a, d, c, b);
            } else {
                m.quad_idx(a, b, c, d);
            }
        }
    }
}

fn lathe_frames(center: Vec3, axis: Vec3, refv: Vec3, a0: f32, a1: f32, n: usize, r_uv: f32) -> Vec<Frame> {
    let side = refv.cross(axis);
    (0..=n)
        .map(|i| {
            let a = (a0 + (a1 - a0) * i as f32 / n as f32).to_radians();
            let s = refv * a.cos() + side * a.sin();
            Frame { p: center, t: axis.cross(s), s, u: axis, d: a * r_uv }
        })
        .collect()
}

/// Revolve strips (x = radius, y = along axis) around `axis`.
#[allow(clippy::too_many_arguments)]
fn lathe(m: &mut Mesh, center: Vec3, axis: Vec3, refv: Vec3, a0: f32, a1: f32, n: usize, strips: &[Strip], keep: Option<&dyn Fn(Vec3) -> bool>) {
    let r_uv = strips.first().map(|s| s.pts[0].x.abs().max(0.1)).unwrap_or(1.0);
    let fr = lathe_frames(center, axis, refv, a0, a1, n, r_uv);
    for s in strips {
        sweep(m, &fr, s, keep);
    }
}

fn vlathe(m: &mut Mesh, center: Vec3, n: usize, strips: &[Strip], keep: Option<&dyn Fn(Vec3) -> bool>) {
    lathe(m, center, Vec3::Y, Vec3::X, 0.0, 360.0, n, strips, keep);
}

/// Quad oriented to face `n`.
fn oquad(m: &mut Mesh, p: [Vec3; 4], n: Vec3, paint: &Paint) {
    let g = (p[1] - p[0]).cross(p[2] - p[0]);
    if g.dot(n) >= 0.0 {
        m.quad_metric(p, paint);
    } else {
        m.quad_metric([p[0], p[3], p[2], p[1]], paint);
    }
}

fn quad_oriented(m: &mut Mesh, a: u32, b: u32, c: u32, d: u32, n: Vec3) {
    let g = (vpos(m, b) - vpos(m, a)).cross(vpos(m, d) - vpos(m, a));
    if g.dot(n) >= 0.0 {
        m.quad_idx(a, b, c, d);
    } else {
        m.quad_idx(a, d, c, b);
    }
}

/// Fan-filled polygon facing `n`.
fn cap(m: &mut Mesh, pts: &[Vec3], n: Vec3, paint: &Paint) {
    if pts.len() < 3 {
        return;
    }
    let c = pts.iter().copied().sum::<Vec3>() / pts.len() as f32;
    let n = n.normalize();
    let ax = (pts[0] - c).normalize_or_zero();
    let ay = n.cross(ax);
    let ci = m.vertex(c, n, Vec2::ZERO, paint);
    let ids: Vec<u32> = pts
        .iter()
        .map(|&p| {
            let d = p - c;
            m.vertex(p, n, Vec2::new(d.dot(ax), d.dot(ay)), paint)
        })
        .collect();
    for i in 0..pts.len() {
        let j = (i + 1) % pts.len();
        let g = (pts[i] - c).cross(pts[j] - c);
        if g.length_squared() < 1e-12 {
            continue;
        }
        if g.dot(n) > 0.0 {
            m.tri(ci, ids[i], ids[j]);
        } else {
            m.tri(ci, ids[j], ids[i]);
        }
    }
}

/// Frustum between two points.
#[allow(clippy::too_many_arguments)]
fn rod(m: &mut Mesh, a: Vec3, b: Vec3, r0: f32, r1: f32, segs: u32, caps: bool, paint: &Paint) {
    let d = b - a;
    let l = d.length();
    if l < 1e-5 {
        return;
    }
    let xf = Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::Y, d / l), a);
    m.cylinder(xf, r0, r1, l, segs, caps, paint);
}

/// Box beam from a to b (w across `side`, h along `up_hint`-ish).
fn beam(m: &mut Mesh, a: Vec3, b: Vec3, up_hint: Vec3, w: f32, h: f32, paint: &Paint) {
    let d = b - a;
    let l = d.length();
    if l < 1e-5 {
        return;
    }
    let dir = d / l;
    let mut side = up_hint.cross(dir);
    if side.length_squared() < 1e-8 {
        side = Vec3::X.cross(dir);
        if side.length_squared() < 1e-8 {
            side = Vec3::Z.cross(dir);
        }
    }
    let side = side.normalize();
    let up = dir.cross(side);
    let xf = Mat4::from_cols(side.extend(0.0), up.extend(0.0), dir.extend(0.0), ((a + b) * 0.5).extend(1.0));
    m.cuboid(xf, Vec3::new(w * 0.5, h * 0.5, l * 0.5), paint);
}

/// Box with yaw frame (fz horizontal forward), centred at `c`.
fn boxc(m: &mut Mesh, c: Vec3, fz: Vec3, half: Vec3, paint: &Paint) {
    let fz = Vec3::new(fz.x, 0.0, fz.z).normalize();
    let fx = Vec3::Y.cross(fz);
    let xf = Mat4::from_cols(fx.extend(0.0), Vec3::Y.extend(0.0), fz.extend(0.0), c.extend(1.0));
    m.cuboid(xf, half, paint);
}

/// Icosphere (unit) subdivided `f` times per edge: shared vertices + triangles.
fn icosphere(f: usize) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let p = (1.0 + 5.0f32.sqrt()) * 0.5;
    let v = [
        Vec3::new(-1.0, p, 0.0),
        Vec3::new(1.0, p, 0.0),
        Vec3::new(-1.0, -p, 0.0),
        Vec3::new(1.0, -p, 0.0),
        Vec3::new(0.0, -1.0, p),
        Vec3::new(0.0, 1.0, p),
        Vec3::new(0.0, -1.0, -p),
        Vec3::new(0.0, 1.0, -p),
        Vec3::new(p, 0.0, -1.0),
        Vec3::new(p, 0.0, 1.0),
        Vec3::new(-p, 0.0, -1.0),
        Vec3::new(-p, 0.0, 1.0),
    ];
    let faces: [[usize; 3]; 20] = [
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    let rot = Quat::from_rotation_arc(v[0].normalize(), Vec3::Y);
    let mut verts: Vec<Vec3> = Vec::new();
    let mut map: HashMap<(i32, i32, i32), u32> = HashMap::new();
    let mut get = |q: Vec3, verts: &mut Vec<Vec3>| -> u32 {
        let q = (rot * q).normalize();
        let key = ((q.x * 20000.0).round() as i32, (q.y * 20000.0).round() as i32, (q.z * 20000.0).round() as i32);
        *map.entry(key).or_insert_with(|| {
            verts.push(q);
            (verts.len() - 1) as u32
        })
    };
    let mut tris = Vec::new();
    for fc in faces {
        let (a, b, c) = (v[fc[0]], v[fc[1]], v[fc[2]]);
        let pt = |i: usize, j: usize| a + (b - a) * (i as f32 / f as f32) + (c - a) * (j as f32 / f as f32);
        let mut id = vec![vec![0u32; f + 1]; f + 1];
        for i in 0..=f {
            for j in 0..=(f - i) {
                id[i][j] = get(pt(i, j), &mut verts);
            }
        }
        for i in 0..f {
            for j in 0..(f - i) {
                tris.push([id[i][j], id[i + 1][j], id[i][j + 1]]);
                if i + j < f - 1 {
                    tris.push([id[i + 1][j], id[i + 1][j + 1], id[i][j + 1]]);
                }
            }
        }
    }
    // outward winding
    for t in &mut tris {
        let (a, b, c) = (verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]);
        if (b - a).cross(c - a).dot(a + b + c) < 0.0 {
            t.swap(1, 2);
        }
    }
    (verts, tris)
}

/// Conforming collar flange: an annulus around a tube axis lying on a surface
/// given by an increasing field `f` (zero on the surface) with normal `grad`.
#[allow(clippy::too_many_arguments)]
fn flange(m: &mut Mesh, o: Vec3, dir: Vec3, d0: f32, d1: f32, f: &dyn Fn(Vec3) -> f32, grad: &dyn Fn(Vec3) -> Vec3, paint: &Paint) -> Vec<Vec3> {
    let e1 = (Vec3::Y - dir * dir.dot(Vec3::Y)).normalize();
    let e2 = dir.cross(e1);
    let solve = |q: Vec3| -> Vec3 {
        let (mut lo, mut hi) = (-5.0f32, 5.0f32);
        for _ in 0..30 {
            let mid = 0.5 * (lo + hi);
            if f(q + dir * mid) > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        q + dir * (0.5 * (lo + hi))
    };
    let nphi = 48;
    let nd = 4;
    let base = m.vertices.len() as u32;
    let mut rim = Vec::new();
    for i in 0..=nphi {
        let a = i as f32 / nphi as f32 * TAU;
        let rd = e1 * a.cos() + e2 * a.sin();
        for j in 0..=nd {
            let d = lerp(d0, d1, j as f32 / nd as f32);
            let p = solve(o + rd * d);
            m.vertex(p, grad(p), Vec2::new(a * d, d), paint);
            if j == nd {
                rim.push(p);
            }
        }
    }
    for i in 0..nphi {
        for j in 0..nd {
            let a = base + (i * (nd + 1) + j) as u32;
            let b = a + 1;
            let d = base + ((i + 1) * (nd + 1) + j) as u32;
            let c = d + 1;
            let n = vnrm(m, a);
            quad_oriented(m, a, b, c, d, n);
        }
    }
    rim
}

/// Band joining two rims (same parametrisation) facing away from the axis.
fn rim_band(m: &mut Mesh, o: Vec3, dir: Vec3, a: &[Vec3], b: &[Vec3], paint: &Paint) {
    for i in 0..a.len().min(b.len()) - 1 {
        let mid = (a[i] + b[i + 1]) * 0.5 - o;
        let n = (mid - dir * mid.dot(dir)).normalize_or_zero();
        oquad(m, [a[i], a[i + 1], b[i + 1], b[i]], n, paint);
    }
}

/// Distance from point to the infinite line (o, dir) and along-axis coordinate.
fn axis_dist(q: Vec3, o: Vec3, dir: Vec3) -> (f32, f32) {
    let v = q - o;
    let along = v.dot(dir);
    ((v - dir * along).length(), along)
}

fn seg_dist2(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

// ----------------------------------------------------------------------------
// The ring (arc-length parametrised ellipse)
// ----------------------------------------------------------------------------

const RING_N: usize = 16384;

#[derive(Debug)]
struct Ring {
    tn: Tunnel,
    tab: Vec<f32>,
    len: f32,
}

impl Ring {
    fn new(tn: &Tunnel) -> Self {
        let mut tab = Vec::with_capacity(RING_N + 1);
        let mut acc = 0.0;
        let mut prev = tn.point(0.0);
        tab.push(0.0);
        for i in 1..=RING_N {
            let p = tn.point(i as f32 / RING_N as f32 * TAU);
            acc += (p - prev).length();
            prev = p;
            tab.push(acc);
        }
        Self { tn: tn.clone(), tab, len: acc }
    }
    fn t_of_s(&self, s: f32) -> f32 {
        let s = s.rem_euclid(self.len);
        let i = self.tab.partition_point(|&x| x <= s).clamp(1, RING_N);
        let (s0, s1) = (self.tab[i - 1], self.tab[i]);
        let f = (s - s0) / (s1 - s0).max(1e-6);
        ((i - 1) as f32 + f) / RING_N as f32 * TAU
    }
    fn s_of_t(&self, t: f32) -> f32 {
        let x = t.rem_euclid(TAU) / TAU * RING_N as f32;
        let i = (x.floor() as usize).min(RING_N - 1);
        let f = x - i as f32;
        self.tab[i] + (self.tab[i + 1] - self.tab[i]) * f
    }
    fn point(&self, s: f32) -> Vec3 {
        self.tn.point(self.t_of_s(s))
    }
    fn frame(&self, s: f32) -> Frame {
        let t = self.t_of_s(s);
        Frame::horiz(self.tn.point(t), self.tn.tangent(t), s)
    }
    fn t_near(&self, p: Vec2) -> f32 {
        let tn = &self.tn;
        let mut t = ((p.y - tn.center.y) / tn.rz).atan2((p.x - tn.center.x) / tn.rx);
        for _ in 0..4 {
            let q = Vec2::new(tn.center.x + tn.rx * t.cos(), tn.center.y + tn.rz * t.sin());
            let dq = Vec2::new(-tn.rx * t.sin(), tn.rz * t.cos());
            t -= (q - p).dot(dq) / dq.length_squared();
        }
        t
    }
    fn dist_h(&self, p: Vec2) -> f32 {
        let t = self.t_near(p);
        let q = self.tn.point(t);
        p.distance(Vec2::new(q.x, q.z))
    }
    /// Arc length where the horizontal distance to `c` first reaches `r`, walking from `s0` in `dir`.
    fn exit(&self, s0: f32, dir: f32, c: Vec2, r: f32) -> f32 {
        let dist = |s: f32| {
            let p = self.point(s);
            Vec2::new(p.x, p.z).distance(c)
        };
        let mut s = s0;
        while dist(s) < r && (s - s0).abs() < 200.0 {
            s += dir * 0.5;
        }
        let (mut a, mut b) = (s - dir * 0.5, s);
        for _ in 0..30 {
            let m = 0.5 * (a + b);
            if dist(m) < r {
                a = m;
            } else {
                b = m;
            }
        }
        0.5 * (a + b)
    }
}

/// Everything later stages need to know about the built structures.
#[derive(Debug)]
struct Site {
    ring: Ring,
    domes: Vec<Vec3>,
    dome_r: f32,
    hub: Vec2,
    spur_a: Vec2,
    spur_b: Vec2,
    axis_y: f32,
    deck_y: f32,
    k: f32,
}

impl Site {
    fn new(lay: &Layout) -> Self {
        let tn = &lay.tunnel;
        let ring = Ring::new(tn);
        let hp = tn.point(HUB_T);
        let hub = Vec2::new(hp.x, hp.z);
        let dir = (PAVILION - hub).normalize();
        // the spur ends where the sea bed rises over the lower tube (portal)
        let mut s = 20.0;
        while s < 400.0 {
            let q = hub + dir * s;
            if lay.h(q.x, q.y) >= tn.y + 2.3 {
                break;
            }
            s += 0.5;
        }
        let k = tn.radius / 3.4;
        Self {
            ring,
            domes: tn.domes.clone(),
            dome_r: tn.dome_radius,
            hub,
            spur_a: hub,
            spur_b: hub + dir * s,
            axis_y: tn.y,
            deck_y: tn.y - 2.2 * k,
            k,
        }
    }
    fn spur_dir(&self) -> Vec2 {
        (self.spur_b - self.spur_a).normalize()
    }
    fn spur_len(&self) -> f32 {
        self.spur_b.distance(self.spur_a)
    }
    /// True if `p` lies on a structure (+margin).
    fn blocked(&self, p: Vec2, margin: f32) -> bool {
        let rr = self.ring.tn.radius;
        if self.ring.dist_h(p) < rr + 0.8 + margin {
            return true;
        }
        for d in &self.domes {
            if p.distance(Vec2::new(d.x, d.z)) < self.dome_r + 1.0 + margin {
                return true;
            }
        }
        if p.distance(self.hub) < HUB_R + 1.0 + margin {
            return true;
        }
        let end = self.spur_b + self.spur_dir() * 18.0;
        seg_dist2(p, self.spur_a, end) < rr + 0.8 + margin.max(0.0) + 2.0
    }
}

// ----------------------------------------------------------------------------
// Tube profile and pieces
// ----------------------------------------------------------------------------

#[derive(Debug)]
struct TubeProfile {
    glass: Strip,
    shell: Vec<Strip>,
    deck: Strip,
    cap_r: Vec<Vec2>,
    k: f32,
}

fn tube_profile(k: f32) -> TubeProfile {
    let v = |x: f32, y: f32| Vec2::new(x, y) * k;
    let glass = Strip::arc(Vec2::ZERO, 3.4 * k, -127.0, 127.0, 54, true, pnt(mat::GLASS_CLEAR, GLASS_TINT).aux(1.0));
    let inw = Vec2::new(-1.0, 0.0);
    // dark recessed backing behind the bench / plinth modules (only seen in the
    // module joints), and a short ledge from it to the glass above the modules
    let back = Strip::flat(v(2.02, -2.2), v(2.02, -1.70), inw, pnt(mat::METAL, KICK)).ao(&[0.35, 0.6]);
    let ledge_a = v(2.02, -1.70);
    let ledge_b = v(2.88, -1.76);
    let dn = (ledge_b - ledge_a).normalize();
    let ledge = Strip::flat(ledge_a, ledge_b, Vec2::new(-dn.y, dn.x), pnt(mat::METAL, KICK)).ao(&[0.5, 0.5]);
    let mut keel = Strip::arc(Vec2::ZERO, 3.48 * k, 125.0, 235.0, 20, true, pnt(mat::METAL, GUNMETAL_D));
    let nk = keel.pts.len();
    keel.ao = (0..nk).map(|i| 0.9 - 0.4 * (PI * i as f32 / (nk - 1) as f32).sin()).collect();
    let a125 = 125.0f32.to_radians();
    let lip = Strip::flat(ang(125.0) * 3.37 * k, ang(125.0) * 3.50 * k, Vec2::new(-a125.cos(), a125.sin()), pnt(mat::METAL, GUNMETAL));
    let mut shell = Vec::new();
    for s in [back, ledge, lip] {
        shell.push(s.mirror());
        shell.push(s);
    }
    shell.push(keel);
    // polished dark stone walkway: uv.x = lateral metres from the left edge
    let deck = Strip::new(vec![v(-2.02, -2.2), v(-1.0, -2.2), v(1.0, -2.2), v(2.02, -2.2)], vec![Vec2::Y; 4], pnt(mat::METAL, FLOOR_STONE).aux(2.0)).ao(&[0.8, 1.0, 1.0, 0.8]);
    let cap_r = vec![v(2.02, -2.2), v(2.02, -1.70), v(2.45, -1.73), ledge_b, v(2.76, -2.2)];
    TubeProfile { glass, shell, deck, cap_r, k }
}

/// Spacing of the arch frames along the tube (metres of arc length); ribs sit
/// on multiples of it so the glass shader can find the panel joints.
const RIB_STEP: f32 = 5.0;

fn make_frames(f: &dyn Fn(f32) -> Frame, a: f32, b: f32, step: f32) -> Vec<Frame> {
    let n = ((b - a) / step).ceil().max(1.0) as usize;
    (0..=n).map(|i| f(a + (b - a) * i as f32 / n as f32)).collect()
}

fn interp(fr: &[Frame], d: f32) -> Frame {
    let i = fr.partition_point(|f| f.d < d).clamp(1, fr.len() - 1);
    let (a, b) = (fr[i - 1], fr[i]);
    let w = ((d - a.d) / (b.d - a.d).max(1e-6)).clamp(0.0, 1.0);
    Frame::horiz(a.p.lerp(b.p, w), a.t.lerp(b.t, w), d)
}

fn tube_piece(c: &mut Content, fg: &[Frame], fd: &[Frame], pr: &TubeProfile) {
    sweep(&mut c.glass, fg, &pr.glass, None);
    for s in &pr.shell {
        sweep(&mut c.opaque, fg, s, None);
    }
    sweep(&mut c.opaque, fd, &pr.deck, None);
    let cap_paint = pnt(mat::METAL, GUNMETAL);
    for (f, sg) in [(fg[0], -1.0f32), (*fg.last().unwrap(), 1.0)] {
        for side in [1.0f32, -1.0] {
            let pts: Vec<Vec3> = pr.cap_r.iter().map(|q| f.at(Vec2::new(q.x * side, q.y))).collect();
            cap(&mut c.opaque, &pts, f.t * sg, &cap_paint);
        }
    }
}

/// Slim bevelled arch frame: flat inner face with a cyan LED line, 45 degree
/// chamfers, straight cheeks and a flat back, from bench top over to bench top.
fn rib_mesh(k: f32) -> Mesh {
    let mut m = Mesh::new();
    let p = pnt(mat::METAL, GUNMETAL_D);
    let pd = pnt(mat::METAL, GUNMETAL_D);
    let (r0, r1, r2) = (3.20 * k, 3.25 * k, 3.60 * k);
    let (w0, w1) = (0.075, 0.125);
    let n45 = Vec2::new(-1.0, 1.0).normalize();
    let faces = [
        Strip::flat(Vec2::new(r0, -w0), Vec2::new(r0, w0), Vec2::new(-1.0, 0.0), p),
        Strip::flat(Vec2::new(r0, w0), Vec2::new(r1, w1), n45, pnt(mat::METAL, GUNMETAL)),
        Strip::flat(Vec2::new(r1, -w1), Vec2::new(r0, -w0), Vec2::new(n45.x, -n45.y), pnt(mat::METAL, GUNMETAL)),
        Strip::flat(Vec2::new(r1, w1), Vec2::new(r2, w1), Vec2::Y, p),
        Strip::flat(Vec2::new(r2, -w1), Vec2::new(r1, -w1), Vec2::NEG_Y, p),
        Strip::flat(Vec2::new(r2, w1), Vec2::new(r2, -w1), Vec2::X, pd),
    ];
    let fr = lathe_frames(Vec3::ZERO, Vec3::Z, Vec3::Y, -128.0, 128.0, 46, r0);
    for f in &faces {
        sweep(&mut m, &fr, f, None);
    }
    let led = Strip::flat(Vec2::new(r0 - 0.004, -0.024), Vec2::new(r0 - 0.004, 0.024), Vec2::new(-1.0, 0.0), pnt(mat::EMISSIVE, CYAN_LED));
    let fr = lathe_frames(Vec3::ZERO, Vec3::Z, Vec3::Y, -118.0, 118.0, 44, r0);
    sweep(&mut m, &fr, &led, None);
    m
}

/// One 2.5 m bench / kick-plinth module for both walls (local +Z along the
/// tube): brushed gunmetal face with a chamfered top edge, cyan under-glow
/// on its underside, a short cyan LED slot and a warm spot in the face.
fn bench_mesh(k: f32) -> Mesh {
    let mut m = Mesh::new();
    let half = 1.25 - 0.035;
    let fr: Vec<Frame> = [-half, half].iter().map(|&z| Frame { p: Vec3::new(0.0, 0.0, z), t: Vec3::Z, s: Vec3::X, u: Vec3::Y, d: z }).collect();
    let v = |x: f32, y: f32| Vec2::new(x, y) * k;
    let body = pnt(mat::METAL, BENCH);
    let chamfer = pnt(mat::METAL, STEEL_L);
    let bev = Vec2::new(-0.85, 0.53).normalize();
    let tn = (v(2.88, -1.74) - v(1.98, -1.68)).normalize();
    let right = [
        Strip::flat(v(2.02, -2.13), v(1.93, -2.13), Vec2::NEG_Y, pnt(mat::EMISSIVE, [0.18, 1.5, 1.9])),
        Strip::flat(v(1.93, -2.13), v(1.93, -1.77), Vec2::new(-1.0, 0.0), body).ao(&[0.75, 1.0]),
        Strip::flat(v(1.93, -1.77), v(1.98, -1.69), bev, chamfer),
        Strip::flat(v(1.98, -1.69), v(2.88, -1.75), Vec2::new(-tn.y, tn.x), body),
    ];
    for st in right {
        sweep(&mut m, &fr, &st.mirror(), None);
        sweep(&mut m, &fr, &st, None);
    }
    let poly = [v(1.93, -2.13), v(1.93, -1.77), v(1.98, -1.69), v(2.88, -1.75), v(2.72, -2.05), v(2.02, -2.13)];
    for side in [1.0f32, -1.0] {
        for (f, sg) in [(fr[0], -1.0f32), (fr[1], 1.0)] {
            let pts: Vec<Vec3> = poly.iter().map(|q| f.at(Vec2::new(q.x * side, q.y))).collect();
            cap(&mut m, &pts, Vec3::Z * sg, &body);
        }
        let x = side * (1.93 * k - 0.004);
        let q = |z: f32, y: f32| Vec3::new(x, y * k, z);
        let n = Vec3::new(-side, 0.0, 0.0);
        oquad(&mut m, [q(-0.55, -2.07), q(0.55, -2.07), q(0.55, -2.045), q(-0.55, -2.045)], n, &pnt(mat::EMISSIVE, CYAN_LED));
        oquad(&mut m, [q(0.86, -1.86), q(1.0, -1.86), q(1.0, -1.82), q(0.86, -1.82)], n, &pnt(mat::EMISSIVE, WARM_LED));
    }
    m
}

fn collar_mesh(k: f32) -> Mesh {
    let mut m = Mesh::new();
    let sec = rrect_strip(3.10 * k, 3.98 * k, -0.62, 0.62, 0.12, 3, pnt(mat::METAL, GUNMETAL));
    lathe(&mut m, Vec3::ZERO, Vec3::Z, Vec3::Y, 0.0, 360.0, 48, &[sec], None);
    // bolt ring lights
    let led = Strip::flat(Vec2::new(3.985 * k, -0.04), Vec2::new(3.985 * k, 0.04), Vec2::X, pnt(mat::EMISSIVE, RIB_LED));
    lathe(&mut m, Vec3::ZERO, Vec3::Z, Vec3::Y, -100.0, 100.0, 30, &[led], None);
    m
}

fn saddle_mesh(k: f32) -> Mesh {
    let mut m = Mesh::new();
    let p = pnt(mat::METAL, GUNMETAL_D).ao(0.8);
    let sec = rrect_strip(3.47 * k, 3.80 * k, -0.35, 0.35, 0.05, 2, p);
    let fr = lathe_frames(Vec3::ZERO, Vec3::Z, Vec3::Y, 140.0, 220.0, 10, 3.6);
    sweep(&mut m, &fr, &sec, None);
    for (f, sg) in [(fr[0], -1.0f32), (fr[fr.len() - 1], 1.0)] {
        let pts: Vec<Vec3> = sec.pts[..sec.pts.len() - 1].iter().map(|q| f.at(*q)).collect();
        cap(&mut m, &pts, f.t * sg, &p);
    }
    for x in [-2.0f32, 2.0] {
        beam(&mut m, Vec3::new(x * k, -2.9 * k, 0.0), Vec3::new(x * k, -4.05 * k, 0.0), Vec3::Z, 0.3, 0.5, &p);
    }
    beam(&mut m, Vec3::new(-2.15 * k, -3.85 * k, 0.0), Vec3::new(2.15 * k, -3.85 * k, 0.0), Vec3::Y, 0.25, 0.25, &p);
    m
}

fn footing_mesh() -> Mesh {
    let mut m = Mesh::new();
    boxc(&mut m, Vec3::new(0.0, -0.3, 0.0), Vec3::Z, Vec3::new(2.8, 0.35, 0.8), &pnt(mat::CONCRETE, [0.38, 0.37, 0.35]).ao(0.75));
    m
}

fn pillar_mesh() -> Mesh {
    let mut m = Mesh::new();
    boxc(&mut m, Vec3::new(0.0, -0.5, 0.0), Vec3::Z, Vec3::new(0.45, 0.5, 0.45), &pnt(mat::CONCRETE, [0.4, 0.39, 0.37]).ao(0.85));
    m
}

fn yaw_of(d: Vec3) -> f32 {
    d.x.atan2(d.z)
}

#[derive(Debug, Default)]
struct TubeSets {
    ribs: Vec<Instance>,
    benches: Vec<Instance>,
    collars: Vec<Instance>,
    saddles: Vec<Instance>,
    footings: Vec<Instance>,
    pillars: Vec<Instance>,
}

impl TubeSets {
    /// Arch frames on multiples of `RIB_STEP` between `a` and `b`, two bench
    /// modules per bay, supports under every other bay.
    fn along(&mut self, lay: &Layout, f: &dyn Fn(f32) -> Frame, a: f32, b: f32, axis_y: f32, k: f32) {
        if b - a < 3.0 {
            return;
        }
        let half = RIB_STEP * 0.25;
        let mut m = ((a + 0.4) / (RIB_STEP * 0.5)).floor() as i64;
        loop {
            let c = m as f32 * RIB_STEP * 0.5 + half;
            if c + half > b - 0.4 {
                break;
            }
            if c - half >= a + 0.4 {
                let fr = f(c);
                self.benches.push(Instance::new(fr.p, yaw_of(fr.t), 1.0));
            }
            m += 1;
        }
        let mut i = ((a + 1.2) / RIB_STEP).ceil() as i64;
        while (i as f32) * RIB_STEP <= b - 1.2 {
            let s = i as f32 * RIB_STEP;
            let fr = f(s);
            self.ribs.push(Instance::new(fr.p, yaw_of(fr.t), 1.0));
            let sm = s + RIB_STEP * 0.5;
            if i % 2 == 0 && sm < b - 2.0 {
                let fs = f(sm);
                let h = lay.h(fs.p.x, fs.p.z);
                let leg_bottom = axis_y - 4.05 * k;
                if h <= leg_bottom + 0.4 {
                    let yaw = yaw_of(fs.t);
                    self.saddles.push(Instance::new(fs.p, yaw, 1.0));
                    if h < leg_bottom - 0.3 {
                        let mut pi = Instance::new(Vec3::new(fs.p.x, leg_bottom + 0.1, fs.p.z), yaw, 1.0);
                        pi.scale = Vec3::new(1.0, leg_bottom + 0.1 - h + 0.3, 1.0);
                        self.pillars.push(pi);
                    }
                    self.footings.push(Instance::new(Vec3::new(fs.p.x, h, fs.p.z), yaw, 1.0));
                }
            }
            i += 1;
        }
    }
}

// ----------------------------------------------------------------------------
// Tunnel: ring, hub, domes, spur, portal, pavilion
// ----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Obstacle {
    c: Vec2,
    s_c: f32,
    r_glass: f32,
    r_deck: f32,
    lo: f32,
    hi: f32,
    lo_d: f32,
    hi_d: f32,
    is_dome: bool,
}

fn build_tunnel(c: &mut Content, lay: &Layout, site: &Site) {
    let ring = &site.ring;
    let k = site.k;
    let pr = tube_profile(k);
    let axis_y = site.axis_y;
    let mut sets = TubeSets::default();

    // obstacles on the ring
    let mut obs = Vec::new();
    for d in &site.domes {
        let cc = Vec2::new(d.x, d.z);
        let t = ring.t_near(cc);
        obs.push(Obstacle { c: cc, s_c: ring.s_of_t(t), r_glass: 14.3 * k.max(0.8), r_deck: 14.75, lo: 0.0, hi: 0.0, lo_d: 0.0, hi_d: 0.0, is_dome: true });
    }
    {
        let t = ring.t_near(site.hub);
        obs.push(Obstacle { c: site.hub, s_c: ring.s_of_t(t), r_glass: 7.1, r_deck: 7.3, lo: 0.0, hi: 0.0, lo_d: 0.0, hi_d: 0.0, is_dome: false });
    }
    for o in &mut obs {
        o.lo = ring.exit(o.s_c, -1.0, o.c, o.r_glass);
        o.hi = ring.exit(o.s_c, 1.0, o.c, o.r_glass);
        o.lo_d = ring.exit(o.s_c, -1.0, o.c, o.r_deck);
        o.hi_d = ring.exit(o.s_c, 1.0, o.c, o.r_deck);
    }
    obs.sort_by(|a, b| a.s_c.partial_cmp(&b.s_c).unwrap());

    let rf = |s: f32| ring.frame(s);
    let n = obs.len();
    for i in 0..n {
        let a = obs[i];
        let b = obs[(i + 1) % n];
        let wrap = if i + 1 == n { ring.len } else { 0.0 };
        let fg = make_frames(&rf, a.hi, b.lo + wrap, 5.0);
        let fd = make_frames(&rf, a.hi_d, b.lo_d + wrap, 5.0);
        tube_piece(c, &fg, &fd, &pr);
        sets.along(lay, &rf, a.hi, b.lo + wrap, axis_y, k);
    }

    // collars + flange axes
    let mut dome_axes: Vec<Vec<(Vec3, Vec3)>> = vec![Vec::new(); site.domes.len()];
    let mut hub_axes: Vec<(Vec3, Vec3)> = Vec::new();
    for o in &obs {
        let ctr = Vec3::new(o.c.x, axis_y, o.c.y);
        for s in [o.lo, o.hi] {
            let p = ring.point(s);
            let dir = Vec3::new(p.x - ctr.x, 0.0, p.z - ctr.z).normalize();
            let pos = ctr + dir * o.r_glass;
            sets.collars.push(Instance::new(pos, yaw_of(dir), 1.0));
            if o.is_dome {
                let di = site.domes.iter().position(|d| Vec2::new(d.x, d.z).distance(o.c) < 1.0).unwrap_or(0);
                dome_axes[di].push((pos, dir));
            } else {
                hub_axes.push((pos, dir));
            }
        }
    }

    // spur
    let sd2 = site.spur_dir();
    let sd = Vec3::new(sd2.x, 0.0, sd2.y);
    let hub3 = Vec3::new(site.hub.x, axis_y, site.hub.y);
    let sl = site.spur_len();
    let spf = |s: f32| Frame::horiz(hub3 + sd * s, sd, s);
    let fg = make_frames(&spf, 7.1, sl + 0.8, 5.0);
    let fd = make_frames(&spf, 7.3, sl + 0.8, 5.0);
    tube_piece(c, &fg, &fd, &pr);
    sets.along(lay, &spf, 7.1, sl - 1.0, axis_y, k);
    let cp = hub3 + sd * 7.1;
    sets.collars.push(Instance::new(cp, yaw_of(sd), 1.0));
    hub_axes.push((cp, sd));

    build_hub(c, hub3, &hub_axes, site);
    for (i, d) in site.domes.iter().enumerate() {
        build_dome(c, *d, &dome_axes[i], site);
    }
    build_portal(c, lay, hub3 + sd * sl, sd, site);
    build_pavilion(c, lay, PAVILION, -sd2);

    let mk = |name: &str, mesh: Mesh, inst: Vec<Instance>| InstancedSet { name: name.to_string(), mesh, instances: inst, casts_shadow: true, ..InstancedSet::default() };
    c.instanced.push(mk("tunnel_ribs", rib_mesh(k), sets.ribs));
    c.instanced.push(mk("tunnel_benches", bench_mesh(k), sets.benches));
    c.instanced.push(mk("tunnel_collars", collar_mesh(k), sets.collars));
    c.instanced.push(mk("tunnel_saddles", saddle_mesh(k), sets.saddles));
    c.instanced.push(mk("tunnel_footings", footing_mesh(), sets.footings));
    c.instanced.push(mk("tunnel_pillars", pillar_mesh(), sets.pillars));
}

/// Interior floor + round bench + LED rings shared by the hub and the domes.
fn seating(m: &mut Mesh, ctr: Vec3, floor_r: f32, bench_r: f32, floor_paint: Paint) {
    let fy = ctr.y;
    let floor = Strip::new(
        vec![Vec2::new(0.0, 0.0), Vec2::new(floor_r * 0.4, 0.0), Vec2::new(floor_r * 0.8, 0.0), Vec2::new(floor_r, 0.0)],
        vec![Vec2::Y; 4],
        floor_paint,
    )
    .ao(&[1.0, 1.0, 0.95, 0.75]);
    vlathe(m, Vec3::new(ctr.x, fy, ctr.z), 64, &[floor], None);
    let c0 = Vec3::new(ctr.x, fy, ctr.z);
    let (r0, r1) = (bench_r - 0.55, bench_r + 0.55);
    let metal = pnt(mat::METAL, GUNMETAL);
    let inner = Strip::flat(Vec2::new(r0, 0.0), Vec2::new(r0, 0.42), Vec2::new(-1.0, 0.0), metal).ao(&[0.6, 1.0]);
    let seat = Strip::new(vec![Vec2::new(r0, 0.42), Vec2::new(r0 + 0.05, 0.46), Vec2::new(r1 - 0.05, 0.46), Vec2::new(r1, 0.42)], vec![Vec2::new(-0.7, 0.7).normalize(), Vec2::Y, Vec2::Y, Vec2::new(0.7, 0.7).normalize()], pnt(mat::WOOD_PLANK, TEAK));
    let outer = Strip::flat(Vec2::new(r1, 0.10), Vec2::new(r1, 0.42), Vec2::X, metal).ao(&[0.7, 1.0]);
    let kick = Strip::flat(Vec2::new(r1 - 0.06, 0.0), Vec2::new(r1 - 0.06, 0.07), Vec2::X, pnt(mat::METAL, KICK)).ao(&[0.5, 0.6]);
    let under = Strip::flat(Vec2::new(r1 - 0.06, 0.07), Vec2::new(r1, 0.10), Vec2::new(0.4, -0.9).normalize(), pnt(mat::EMISSIVE, CYAN_LED));
    vlathe(m, c0, 48, &[inner, seat, outer, kick, under], None);
    // central dais and floor LED ring
    let dais = Strip::new(vec![Vec2::new(r0 - 0.3, 0.0), Vec2::new(r0 - 0.3, 0.16)], vec![Vec2::X; 2], pnt(mat::CONCRETE, [0.3, 0.3, 0.31])).ao(&[0.6, 1.0]);
    let daist = Strip::flat(Vec2::new(r0 - 0.3, 0.16), Vec2::new(0.0, 0.16), Vec2::Y, pnt(mat::CONCRETE, [0.3, 0.3, 0.31]));
    vlathe(m, c0, 40, &[dais, daist], None);
    let ring = Strip::flat(Vec2::new(r1 + 1.0, 0.004), Vec2::new(r1 + 1.08, 0.004), Vec2::Y, pnt(mat::EMISSIVE, CYAN_LED));
    vlathe(m, c0, 64, &[ring], None);
}

fn build_dome(c: &mut Content, dc: Vec3, axes: &[(Vec3, Vec3)], site: &Site) {
    let r = site.dome_r;
    let yc = site.deck_y - 0.2;
    let floor_y = site.deck_y + 0.015;
    let sc = Vec3::new(dc.x, yc, dc.z);
    let axis_c = Vec3::new(dc.x, site.axis_y, dc.z);
    let in_hole = |q: Vec3, rad: f32| {
        axes.iter().any(|(_, dir)| {
            let (d, along) = axis_dist(q, axis_c, *dir);
            along > 0.0 && d < rad
        })
    };

    // geodesic glass
    let (verts, tris) = icosphere(9);
    let mut uv: Vec<Vec3> = verts
        .iter()
        .map(|v| {
            let mut v = *v;
            if v.y < 0.045 {
                v.y = 0.0;
                let h = Vec2::new(v.x, v.z).normalize();
                v.x = h.x;
                v.z = h.y;
            }
            v
        })
        .collect();
    for v in &mut uv {
        *v = sc + *v * r;
    }
    let mut kept: Vec<[u32; 3]> = Vec::new();
    for t in &tris {
        let (a, b, cc) = (verts[t[0] as usize], verts[t[1] as usize], verts[t[2] as usize]);
        if (a + b + cc).y / 3.0 < -0.03 {
            continue;
        }
        let (pa, pb, pc) = (uv[t[0] as usize], uv[t[1] as usize], uv[t[2] as usize]);
        if (pb - pa).cross(pc - pa).length() < 1e-3 {
            continue;
        }
        if in_hole((pa + pb + pc) / 3.0, 4.6) {
            continue;
        }
        kept.push(*t);
    }
    let gp = pnt(mat::GLASS_CLEAR, GLASS_TINT);
    let mut remap: HashMap<u32, u32> = HashMap::new();
    for t in &kept {
        let mut ids = [0u32; 3];
        for (q, &vi) in t.iter().enumerate() {
            ids[q] = *remap.entry(vi).or_insert_with(|| {
                let p = uv[vi as usize];
                let n = (p - sc).normalize();
                c.glass.vertex(p, n, Vec2::new(n.x.atan2(n.z) * r, p.y), &gp)
            });
        }
        let (pa, pb, pc) = (vpos(&c.glass, ids[0]), vpos(&c.glass, ids[1]), vpos(&c.glass, ids[2]));
        if (pb - pa).cross(pc - pa).dot(pa + pb + pc - sc * 3.0) >= 0.0 {
            c.glass.tri(ids[0], ids[1], ids[2]);
        } else {
            c.glass.tri(ids[0], ids[2], ids[1]);
        }
    }
    // strut frame along the geodesic edges
    let sp = pnt(mat::METAL, [0.2, 0.21, 0.22]);
    let mut edges: HashSet<(u32, u32)> = HashSet::new();
    for t in &kept {
        for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            edges.insert((a.min(b), a.max(b)));
        }
    }
    let mut ev: Vec<(u32, u32)> = edges.into_iter().collect();
    ev.sort_unstable();
    for (a, b) in ev {
        let (pa, pb) = (uv[a as usize], uv[b as usize]);
        if pa.y < yc + 0.05 && pb.y < yc + 0.05 {
            continue; // base ring covers the equator
        }
        let mid = (pa + pb) * 0.5;
        beam(&mut c.opaque, pa, pb, (mid - sc).normalize(), 0.09, 0.16, &sp);
    }
    // crown light
    let top = sc + Vec3::Y * r;
    rod(&mut c.opaque, top - Vec3::Y * 0.1, top + Vec3::Y * 0.25, 0.35, 0.2, 12, true, &pnt(mat::METAL, GUNMETAL));
    rod(&mut c.opaque, top + Vec3::Y * 0.25, top + Vec3::Y * 0.4, 0.12, 0.12, 8, true, &pnt(mat::EMISSIVE, [4.0, 0.6, 0.3]));

    // base: concrete wall + gunmetal ring (cut where the tube passes)
    let bed = dc.y;
    let keep_ring = |q: Vec3| !in_hole(q, 3.6);
    let wall = Strip::poly(vec![Vec2::new(r + 0.05, bed - 0.6), Vec2::new(r + 0.05, bed + 0.4), Vec2::new(r + 0.05, yc - 0.15)], pnt(mat::CONCRETE, CONCRETE_C)).ao(&[0.5, 0.7, 0.95]);
    vlathe(&mut c.opaque, Vec3::new(dc.x, 0.0, dc.z), 96, &[wall], None);
    let ringst = rrect_strip(r - 0.15, r + 0.38, yc - 0.32, yc + 0.18, 0.06, 2, pnt(mat::METAL, GUNMETAL));
    vlathe(&mut c.opaque, Vec3::new(dc.x, 0.0, dc.z), 96, &[ringst], Some(&keep_ring));

    // interior
    seating(&mut c.opaque, Vec3::new(dc.x, floor_y, dc.z), r - 0.1, 4.0, pnt(mat::METAL, FLOOR_STONE).aux(3.0));
    let ledge_keep = |q: Vec3| {
        !axes.iter().any(|(_, dir)| {
            let (d, along) = axis_dist(Vec3::new(q.x, site.axis_y, q.z), axis_c, *dir);
            along > 0.0 && d < 2.95
        })
    };
    let rl = r - 0.95;
    let lp = pnt(mat::METAL, GUNMETAL);
    let face = Strip::flat(Vec2::new(rl, 0.0), Vec2::new(rl, 0.08), Vec2::new(-1.0, 0.0), pnt(mat::METAL, KICK)).ao(&[0.6, 0.7]);
    let led = Strip::flat(Vec2::new(rl - 0.004, 0.08), Vec2::new(rl - 0.004, 0.12), Vec2::new(-1.0, 0.0), pnt(mat::EMISSIVE, CYAN_LED));
    let face2 = Strip::flat(Vec2::new(rl, 0.12), Vec2::new(rl, 0.40), Vec2::new(-1.0, 0.0), lp);
    let topst = Strip::new(vec![Vec2::new(rl, 0.40), Vec2::new(rl + 0.04, 0.44), Vec2::new(r - 0.02, 0.44)], vec![Vec2::new(-0.7, 0.7).normalize(), Vec2::Y, Vec2::Y], pnt(mat::WOOD_PLANK, TEAK));
    let c0 = Vec3::new(dc.x, floor_y, dc.z);
    vlathe(&mut c.opaque, c0, 128, &[face, led, face2, topst], Some(&ledge_keep));

    // airlock flanges conforming to the sphere / base cylinder
    let rr = r;
    let dist = move |p: Vec3| {
        if p.y > yc {
            (p - sc).length()
        } else {
            Vec2::new(p.x - sc.x, p.z - sc.z).length()
        }
    };
    let gradf = move |p: Vec3, sg: f32| {
        let n = if p.y > yc { p - sc } else { Vec3::new(p.x - sc.x, 0.0, p.z - sc.z) };
        n.normalize() * sg
    };
    let fp = pnt(mat::METAL, GUNMETAL_D);
    for (o, dir) in axes {
        let fo = |p: Vec3| dist(p) - (rr + 0.08);
        let go = |p: Vec3| gradf(p, 1.0);
        let fi = |p: Vec3| dist(p) - (rr - 0.08);
        let gi = |p: Vec3| gradf(p, -1.0);
        let a = flange(&mut c.opaque, *o, *dir, 3.45 * site.k, 6.0, &fo, &go, &fp);
        let b = flange(&mut c.opaque, *o, *dir, 3.45 * site.k, 6.0, &fi, &gi, &fp);
        rim_band(&mut c.opaque, *o, *dir, &a, &b, &fp);
    }
}

fn build_hub(c: &mut Content, hc: Vec3, axes: &[(Vec3, Vec3)], site: &Site) {
    let r = HUB_R;
    let deck_y = site.deck_y;
    let base = Vec3::new(hc.x, 0.0, hc.z);
    let in_hole = |q: Vec3, rad: f32| {
        axes.iter().any(|(_, dir)| {
            let (d, along) = axis_dist(q, hc, *dir);
            along > 0.0 && d < rad
        })
    };
    let keep = |q: Vec3| !in_hole(q, 4.2);
    let bed = site.axis_y - 4.0 * site.k - 0.5;
    let top = site.axis_y + 5.3;
    let rows = ((top - bed) / 0.5).ceil() as usize;
    let col = |rr: f32| (0..=rows).map(|i| Vec2::new(rr, lerp(bed, top, i as f32 / rows as f32))).collect::<Vec<_>>();
    let mut outer = Strip::poly(col(r), pnt(mat::METAL, STEEL_L));
    outer.ao = outer.pts.iter().map(|p| 0.55 + 0.45 * smoothstep(bed, bed + 3.0, p.y)).collect();
    let inner = Strip::poly(col(r - 0.25).into_iter().rev().collect(), pnt(mat::METAL, [0.2, 0.21, 0.22]));
    vlathe(&mut c.opaque, base, 96, &[outer, inner], Some(&keep));
    // top lip, bands and glowing window strip
    let lip = Strip::flat(Vec2::new(r - 0.25, top), Vec2::new(r, top), Vec2::Y, pnt(mat::METAL, GUNMETAL));
    let band = rrect_strip(r - 0.02, r + 0.16, bed + 1.0, bed + 1.35, 0.04, 2, pnt(mat::METAL, GUNMETAL_D));
    let glow = Strip::flat(Vec2::new(r + 0.01, top - 0.9), Vec2::new(r + 0.01, top - 0.6), Vec2::X, pnt(mat::EMISSIVE, CYAN_LED));
    vlathe(&mut c.opaque, base, 96, &[lip, band, glow], Some(&|q: Vec3| !in_hole(q, 5.1)));
    // roof: shallow metal cap with a glass oculus
    let n = 10;
    let roof_pts: Vec<Vec2> = (0..=n)
        .map(|i| {
            let rr = lerp(r + 0.35, 2.6, i as f32 / n as f32);
            Vec2::new(rr, top + 0.1 + 1.2 * (1.0 - (rr / (r + 0.35)).powi(2)))
        })
        .collect();
    let roof = Strip::poly(roof_pts.iter().rev().copied().collect(), pnt(mat::METAL, GUNMETAL));
    let ceil_pts: Vec<Vec2> = roof_pts.iter().map(|p| Vec2::new(p.x.min(r - 0.25), p.y - 0.3)).collect();
    let ceiling = Strip::poly(ceil_pts.clone(), pnt(mat::METAL, [0.22, 0.23, 0.24]));
    let edge = Strip::flat(Vec2::new(r + 0.35, top + 0.1), Vec2::new(r + 0.35, top - 0.15), Vec2::X, pnt(mat::METAL, GUNMETAL_D));
    let under = Strip::flat(Vec2::new(r + 0.35, top - 0.15), Vec2::new(r - 0.25, top - 0.15), Vec2::new(0.0, -1.0), pnt(mat::METAL, GUNMETAL_D));
    let oc = Strip::flat(Vec2::new(2.6, roof_pts[n].y), Vec2::new(2.6, ceil_pts[n].y), Vec2::new(-1.0, 0.0), pnt(mat::METAL, GUNMETAL));
    vlathe(&mut c.opaque, base, 64, &[roof, ceiling, edge, under, oc], None);
    let ring_led = Strip::flat(Vec2::new(r - 0.6, ceil_pts[1].y - 0.03), Vec2::new(r - 0.45, ceil_pts[1].y - 0.035), Vec2::new(0.0, -1.0), pnt(mat::EMISSIVE, CYAN_LED));
    vlathe(&mut c.opaque, base, 64, &[ring_led], None);
    let og = Strip::flat(Vec2::new(0.0, roof_pts[n].y - 0.1), Vec2::new(2.62, roof_pts[n].y - 0.1), Vec2::Y, pnt(mat::GLASS_CLEAR, GLASS_TINT));
    vlathe(&mut c.glass, base, 32, &[og], None);
    // floor and seating
    seating(&mut c.opaque, Vec3::new(hc.x, deck_y + 0.015, hc.z), r - 0.05, 2.3, pnt(mat::METAL, FLOOR_STONE).aux(3.0));
    // flanges
    let fp = pnt(mat::METAL, GUNMETAL_D);
    let cdist = move |p: Vec3, rr: f32| Vec2::new(p.x - hc.x, p.z - hc.z).length() - rr;
    let cgrad = move |p: Vec3, sg: f32| Vec3::new(p.x - hc.x, 0.0, p.z - hc.z).normalize() * sg;
    for (o, dir) in axes {
        let fo = |p: Vec3| cdist(p, r + 0.07);
        let go = |p: Vec3| cgrad(p, 1.0);
        let fi = |p: Vec3| cdist(p, r - 0.32);
        let gi = |p: Vec3| cgrad(p, -1.0);
        let a = flange(&mut c.opaque, *o, *dir, 3.45 * site.k, 5.0, &fo, &go, &fp);
        let b = flange(&mut c.opaque, *o, *dir, 3.45 * site.k, 5.0, &fi, &gi, &fp);
        rim_band(&mut c.opaque, *o, *dir, &a, &b, &fp);
    }
}

/// Concrete headwall where the spur dives into the sea bed, with a lit
/// service gallery behind it.
fn build_portal(c: &mut Content, lay: &Layout, p0: Vec3, d: Vec3, site: &Site) {
    let k = site.k;
    let fx = Vec3::Y.cross(d);
    let cp = pnt(mat::CONCRETE, [0.46, 0.45, 0.42]);
    let mut ybot = p0.y;
    for i in -8..=8 {
        let q = p0 + fx * i as f32;
        ybot = ybot.min(lay.h(q.x, q.z));
    }
    let ybot = ybot - 1.0;
    let ytop = site.axis_y + 4.7 * k;
    let w = 7.5;
    let thick = 0.8;
    let nx = 30;
    let ny = ((ytop - ybot) / 0.5).ceil() as usize;
    let at = |x: f32, y: f32, off: f32| Vec3::new(p0.x, 0.0, p0.z) + fx * x + Vec3::Y * y + d * off;
    let gal_hw = 2.6 * k;
    let gal_top = site.axis_y + 2.5 * k;
    let deck_y = site.deck_y;
    for (off, n, hole) in [(0.0f32, -d, 0), (thick, -d, 1)] {
        let base = c.opaque.vertices.len() as u32;
        for j in 0..=ny {
            for i in 0..=nx {
                let x = lerp(-w, w, i as f32 / nx as f32);
                let y = lerp(ybot, ytop, j as f32 / ny as f32);
                let ao = 0.6 + 0.4 * smoothstep(ybot, ybot + 3.0, y);
                c.opaque.vertex(at(x, y, off), n, Vec2::new(x, y), &cp.ao(ao));
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                let a = base + (j * (nx + 1) + i) as u32;
                let b = a + 1;
                let dd = a + (nx + 1) as u32;
                let cc = dd + 1;
                let ctr = (vpos(&c.opaque, a) + vpos(&c.opaque, cc)) * 0.5;
                let lx = (ctr - p0).dot(fx);
                let ly = ctr.y;
                let skip = if hole == 0 {
                    Vec2::new(lx, ly - site.axis_y).length() < 4.2
                } else {
                    lx.abs() < gal_hw && ly > deck_y && ly < gal_top
                };
                if skip {
                    continue;
                }
                quad_oriented(&mut c.opaque, a, b, cc, dd, n);
            }
        }
    }
    // top + sides of the headwall, coping
    oquad(&mut c.opaque, [at(-w, ytop, 0.0), at(w, ytop, 0.0), at(w, ytop, thick + 3.0), at(-w, ytop, thick + 3.0)], Vec3::Y, &cp);
    for sx in [-w, w] {
        oquad(&mut c.opaque, [at(sx, ybot, 0.0), at(sx, ytop, 0.0), at(sx, ytop, thick + 3.0), at(sx, ybot, thick + 3.0)], fx * sx.signum(), &cp.ao(0.8));
    }
    beam(&mut c.opaque, at(-w - 0.2, ytop + 0.15, -0.2), at(w + 0.2, ytop + 0.15, -0.2), Vec3::Y, 0.6, 0.3, &pnt(mat::METAL, GUNMETAL_D));
    // flange on the face
    let fo = |p: Vec3| (p - p0).dot(d) + 0.07;
    let go = |_p: Vec3| -d;
    let ax_o = Vec3::new(p0.x, site.axis_y, p0.z);
    flange(&mut c.opaque, ax_o, d, 3.45 * k, 5.0, &fo, &go, &pnt(mat::METAL, GUNMETAL_D));
    // service gallery (interior faces)
    let l0 = thick;
    let l1 = thick + 16.0;
    let gp = pnt(mat::CONCRETE, [0.36, 0.36, 0.37]);
    let fl = pnt(mat::METAL, GRAPHITE);
    let g = |x: f32, y: f32, l: f32| at(x, y, l);
    oquad(&mut c.opaque, [g(-gal_hw, deck_y, l0), g(gal_hw, deck_y, l0), g(gal_hw, deck_y, l1), g(-gal_hw, deck_y, l1)], Vec3::Y, &fl);
    oquad(&mut c.opaque, [g(-gal_hw, gal_top, l0), g(gal_hw, gal_top, l0), g(gal_hw, gal_top, l1), g(-gal_hw, gal_top, l1)], -Vec3::Y, &gp.ao(0.8));
    oquad(&mut c.opaque, [g(-gal_hw, gal_top + 0.4, l0), g(gal_hw, gal_top + 0.4, l0), g(gal_hw, gal_top + 0.4, l1), g(-gal_hw, gal_top + 0.4, l1)], Vec3::Y, &gp);
    for sx in [-1.0f32, 1.0] {
        let x = sx * gal_hw;
        oquad(&mut c.opaque, [g(x, deck_y, l0), g(x, gal_top, l0), g(x, gal_top, l1), g(x, deck_y, l1)], -fx * sx, &gp.ao(0.85));
        // LED handrail line
        oquad(&mut c.opaque, [g(x - sx * 0.01, deck_y + 0.9, l0), g(x - sx * 0.01, deck_y + 0.95, l0), g(x - sx * 0.01, deck_y + 0.95, l1), g(x - sx * 0.01, deck_y + 0.9, l1)], -fx * sx, &pnt(mat::EMISSIVE, CYAN_LED));
    }
    oquad(&mut c.opaque, [g(-gal_hw, deck_y, l1), g(gal_hw, deck_y, l1), g(gal_hw, gal_top, l1), g(-gal_hw, gal_top, l1)], -d, &gp);
    oquad(&mut c.opaque, [g(-0.15, gal_top - 0.01, l0 + 0.5), g(0.15, gal_top - 0.01, l0 + 0.5), g(0.15, gal_top - 0.01, l1 - 0.5), g(-0.15, gal_top - 0.01, l1 - 0.5)], -Vec3::Y, &pnt(mat::EMISSIVE, [2.4, 2.3, 2.0]));
    // doorway at the end
    let dy = deck_y;
    oquad(&mut c.opaque, [g(-1.0, dy, l1 - 0.02), g(1.0, dy, l1 - 0.02), g(1.0, dy + 2.4, l1 - 0.02), g(-1.0, dy + 2.4, l1 - 0.02)], -d, &pnt(mat::GLASS_DARK, [0.3, 0.35, 0.4]));
    for (a, b) in [((-1.08, dy), (-1.0, dy + 2.48)), ((1.0, dy), (1.08, dy + 2.48)), ((-1.08, dy + 2.4), (1.08, dy + 2.48))] {
        oquad(&mut c.opaque, [g(a.0, a.1, l1 - 0.03), g(b.0, a.1, l1 - 0.03), g(b.0, b.1, l1 - 0.03), g(a.0, b.1, l1 - 0.03)], -d, &pnt(mat::EMISSIVE, CYAN_LED));
    }
}

/// Low concrete-and-glass entrance pavilion on the beach with a ramp down.
fn build_pavilion(c: &mut Content, lay: &Layout, pc: Vec2, fwd: Vec2) {
    let fz = Vec3::new(fwd.x, 0.0, fwd.y).normalize();
    let fx = Vec3::Y.cross(fz);
    let (hw, hd) = (8.5f32, 5.5f32);
    let mut hmax = f32::MIN;
    let mut hmin = f32::MAX;
    for i in -4..=4 {
        for j in -4..=4 {
            let q = Vec3::new(pc.x, 0.0, pc.y) + fx * (hw * i as f32 / 4.0) + fz * (hd * j as f32 / 4.0);
            let h = lay.h(q.x, q.z);
            hmax = hmax.max(h);
            hmin = hmin.min(h);
        }
    }
    let yf = (hmax + 0.35).max(1.4);
    let ylo = hmin - 0.4;
    let o = Vec3::new(pc.x, 0.0, pc.y);
    let at = |x: f32, y: f32, z: f32| o + fx * x + Vec3::Y * y + fz * z;
    let conc = pnt(mat::CONCRETE, [0.66, 0.64, 0.6]);
    let floor = pnt(mat::CONCRETE, [0.55, 0.54, 0.52]);
    // plinth sides
    for (a, b, n) in [((-hw, hd), (hw, hd), fz), ((hw, -hd), (-hw, -hd), -fz), ((hw, hd), (hw, -hd), fx), ((-hw, -hd), (-hw, hd), -fx)] {
        oquad(&mut c.opaque, [at(a.0, ylo, a.1), at(b.0, ylo, b.1), at(b.0, yf, b.1), at(a.0, yf, a.1)], n, &conc.ao(0.8));
    }
    // floor with the ramp well cut out
    let (wx0, wx1, wz0, wz1) = (-6.0f32, 1.5f32, -3.5f32, -0.5f32);
    for (x0, x1, z0, z1) in [(-hw, wx0, -hd, hd), (wx1, hw, -hd, hd), (wx0, wx1, wz1, hd), (wx0, wx1, -hd, wz0)] {
        oquad(&mut c.opaque, [at(x0, yf, z0), at(x1, yf, z0), at(x1, yf, z1), at(x0, yf, z1)], Vec3::Y, &floor);
    }
    // ramp + well walls + doorway
    let depth = 2.9;
    let ylow = yf - depth;
    oquad(&mut c.opaque, [at(wx1, yf, wz0), at(wx1, yf, wz1), at(wx0, ylow, wz1), at(wx0, ylow, wz0)], Vec3::Y, &pnt(mat::CONCRETE, [0.4, 0.4, 0.4]).ao(0.8));
    for (z, n) in [(wz0, fz), (wz1, -fz)] {
        let p = [at(wx1, yf, z), at(wx0, yf, z), at(wx0, ylow, z)];
        cap(&mut c.opaque, &p, n, &conc.ao(0.7));
    }
    oquad(&mut c.opaque, [at(wx0, ylow, wz0), at(wx0, ylow, wz1), at(wx0, yf, wz1), at(wx0, yf, wz0)], fx, &conc.ao(0.6));
    oquad(&mut c.opaque, [at(wx0 + 0.01, ylow, -2.7), at(wx0 + 0.01, ylow, -1.3), at(wx0 + 0.01, ylow + 2.3, -1.3), at(wx0 + 0.01, ylow + 2.3, -2.7)], fx, &pnt(mat::GLASS_DARK, [0.25, 0.3, 0.35]));
    oquad(&mut c.opaque, [at(wx0 + 0.02, ylow + 2.3, -2.8), at(wx0 + 0.02, ylow + 2.3, -1.2), at(wx0 + 0.02, ylow + 2.4, -1.2), at(wx0 + 0.02, ylow + 2.4, -2.8)], fx, &pnt(mat::EMISSIVE, CYAN_LED));
    // glass balustrade + handrail around the well
    let rail = pnt(mat::METAL, CHROME);
    for (a, b) in [((wx0, wz0), (wx1, wz0)), ((wx0, wz1), (wx1, wz1)), ((wx0, wz0), (wx0, wz1))] {
        let p = [at(a.0, yf, a.1), at(b.0, yf, b.1), at(b.0, yf + 1.0, b.1), at(a.0, yf + 1.0, a.1)];
        oquad(&mut c.glass, p, Vec3::Y.cross(p[1] - p[0]), &pnt(mat::GLASS_CLEAR, GLASS_TINT));
        rod(&mut c.opaque, at(a.0, yf + 1.02, a.1), at(b.0, yf + 1.02, b.1), 0.025, 0.025, 6, false, &rail);
    }
    // glass façades with mullions (front and back)
    let hgt = 3.3;
    for z in [hd - 0.9, -hd + 0.9] {
        let mut x = -hw + 0.6;
        while x < hw - 0.61 {
            let x1 = (x + 2.0).min(hw - 0.6);
            let p = [at(x, yf, z), at(x1, yf, z), at(x1, yf + hgt, z), at(x, yf + hgt, z)];
            oquad(&mut c.glass, p, fz * z.signum(), &pnt(mat::GLASS_CLEAR, GLASS_TINT));
            boxc(&mut c.opaque, at(x, yf + hgt * 0.5, z), fz, Vec3::new(0.04, hgt * 0.5, 0.07), &pnt(mat::METAL, [0.08, 0.08, 0.085]));
            x = x1;
        }
        boxc(&mut c.opaque, at(0.0, yf + 0.04, z), fz, Vec3::new(hw - 0.6, 0.04, 0.08), &pnt(mat::METAL, [0.08, 0.08, 0.085]));
    }
    // concrete blade walls and roof slab
    for sx in [-1.0f32, 1.0] {
        boxc(&mut c.opaque, at(sx * (hw - 0.4), yf + hgt * 0.5 + 0.1, 0.0), fz, Vec3::new(0.3, hgt * 0.5 + 0.1, hd + 0.3), &conc);
    }
    let roof_y = yf + hgt + 0.2;
    boxc(&mut c.opaque, at(0.0, roof_y, 0.4), fz, Vec3::new(hw + 1.5, 0.2, hd + 1.8), &conc);
    oquad(&mut c.opaque, [at(-hw - 1.5, roof_y - 0.05, hd + 2.21), at(hw + 1.5, roof_y - 0.05, hd + 2.21), at(hw + 1.5, roof_y + 0.02, hd + 2.21), at(-hw - 1.5, roof_y - 0.02 + 0.04, hd + 2.21)], fz, &pnt(mat::EMISSIVE, CYAN_LED));
    for ix in -3..=3 {
        for iz in [-1.0f32, 1.0, 3.2] {
            let (x, z) = (ix as f32 * 2.2, iz * 1.8);
            oquad(&mut c.opaque, [at(x - 0.12, roof_y - 0.205, z - 0.12), at(x + 0.12, roof_y - 0.205, z - 0.12), at(x + 0.12, roof_y - 0.205, z + 0.12), at(x - 0.12, roof_y - 0.205, z + 0.12)], -Vec3::Y, &pnt(mat::EMISSIVE, WARM_LED));
        }
    }
    // gentle access ramp down to the sand at the front
    let zr = hd;
    let mut len = 2.0;
    while len < 10.0 {
        let q = at(2.5, 0.0, zr + len);
        if lay.h(q.x, q.z) <= yf - len * 0.08 {
            break;
        }
        len += 0.5;
    }
    let qe = at(2.5, 0.0, zr + len);
    let ye = lay.h(qe.x, qe.z).min(yf);
    let rp = pnt(mat::CONCRETE, [0.6, 0.58, 0.55]);
    oquad(&mut c.opaque, [at(0.5, yf, zr), at(4.5, yf, zr), at(4.5, ye, zr + len), at(0.5, ye, zr + len)], Vec3::Y, &rp);
    for x in [0.5f32, 4.5] {
        let p = [at(x, yf, zr), at(x, ye, zr + len), at(x, ye - 0.8, zr + len), at(x, ylo, zr)];
        oquad(&mut c.opaque, p, fx * (x - 2.5).signum(), &rp.ao(0.8));
        rod(&mut c.opaque, at(x, yf + 0.95, zr), at(x, ye + 0.95, zr + len), 0.025, 0.025, 6, false, &rail);
        for t in [0.0f32, 0.5, 1.0] {
            let y = lerp(yf, ye, t);
            rod(&mut c.opaque, at(x, y, zr + len * t), at(x, y + 0.95, zr + len * t), 0.02, 0.02, 5, false, &rail);
        }
    }
}

// ----------------------------------------------------------------------------
// Reef dressing
// ----------------------------------------------------------------------------

/// What `sea_life.rs` grew, by name.
type Life = crate::sea_life::Sea;

const CORAL_COLS: [[f32; 3]; 9] = [
    [0.85, 0.32, 0.08],
    [0.42, 0.12, 0.55],
    [0.9, 0.35, 0.5],
    [0.85, 0.7, 0.12],
    [0.1, 0.55, 0.5],
    [0.7, 0.12, 0.1],
    [0.6, 0.45, 0.8],
    [0.85, 0.72, 0.55],
    [0.55, 0.45, 0.25],
];

fn jitter(rng: &mut Rng, c: [f32; 3], a: f32) -> [f32; 3] {
    let s = rng.range(1.0 - a, 1.0 + a);
    [(c[0] * s * rng.range(0.9, 1.1)).max(0.0), (c[1] * s * rng.range(0.9, 1.1)).max(0.0), (c[2] * s * rng.range(0.9, 1.1)).max(0.0)]
}

#[derive(Debug, Clone, Copy)]
struct Patch {
    c: Vec2,
    r: f32,
    dense: f32,
}

fn reef_patches(lay: &Layout, site: &Site, rng: &mut Rng) -> Vec<Patch> {
    let mut out = Vec::new();
    let ring = &site.ring;
    // along the ring (both sides), the main show from inside the tube
    for _ in 0..320 {
        let s = rng.range(0.0, ring.len);
        let f = ring.frame(s);
        let side = if rng.f() < 0.55 { -1.0 } else { 1.0 };
        let off = 4.5 + 16.0 * rng.f() * rng.f();
        let p = f.p + f.s * side * off;
        out.push(Patch { c: Vec2::new(p.x, p.z), r: rng.range(3.5, 9.0), dense: if off < 14.0 { 1.4 } else { 1.0 } });
    }
    // around the domes and the hub
    for d in site.domes.iter().map(|d| Vec2::new(d.x, d.z)).chain(std::iter::once(site.hub)) {
        for _ in 0..18 {
            let a = rng.range(0.0, TAU);
            let rr = rng.range(17.0, 38.0);
            out.push(Patch { c: d + Vec2::new(a.cos(), a.sin()) * rr, r: rng.range(4.0, 9.0), dense: 1.5 });
        }
    }
    // along the spur
    let sd = site.spur_dir();
    let side = Vec2::new(-sd.y, sd.x);
    for _ in 0..30 {
        let t = rng.range(0.1, 1.0) * site.spur_len();
        let o = if rng.f() < 0.5 { -1.0 } else { 1.0 } * rng.range(5.0, 20.0);
        out.push(Patch { c: site.spur_a + sd * t + side * o, r: rng.range(3.0, 7.0), dense: 1.2 });
    }
    // scattered lagoon bommies
    let mut tries = 0;
    let mut n = 0;
    while n < 110 && tries < 20000 {
        tries += 1;
        let p = Vec2::new(rng.range(-EXT_X + 20.0, EXT_X - 20.0), rng.range(-EXT_Z + 20.0, EXT_Z - 20.0));
        let h = lay.h(p.x, p.y);
        if !(-14.0..=-3.5).contains(&h) {
            continue;
        }
        out.push(Patch { c: p, r: rng.range(3.0, 8.0), dense: 0.8 });
        n += 1;
    }
    out
}

/// A coral on the rock `on`.
fn perched(on: &Instance, perch: &crate::sea_life::Perch, rng: &mut Rng) -> Instance {
    let rock = on.matrix();
    let (size, turn, _) = rock.to_scale_rotation_translation();
    let turn = turn * Quat::from_array(perch.turn);
    let (yaw, x, z) = turn.to_euler(EulerRot::YXZ);
    let mut it = Instance::new(rock.transform_point3(perch.at.into()), yaw, perch.scale * size.element_product().cbrt());
    it.tilt = Vec2::new(x, z);
    it.phase = rng.range(0.0, TAU);
    let c = CORAL_COLS[rng.next_u64() as usize % CORAL_COLS.len()];
    let mid = (c[0] + c[1] + c[2]) / 3.0;
    it.tint = jitter(rng, c.map(|c| lerp(1.0, c / mid, 0.28)), 0.12);
    it
}

fn build_reef(c: &mut Content, lay: &Layout, site: &Site, life: &Life) -> Vec<Patch> {
    let mut rng = Rng::new(4242);
    let patches = reef_patches(lay, site, &mut rng);
    struct Proto {
        name: &'static str,
        smin: f32,
        smax: f32,
        weight: f32,
        /// Half as wide as it is at size 1, metres.
        wide: f32,
        cols: &'static [usize],
    }
    let p = |name, smin, smax, weight, wide, cols| Proto { name, smin, smax, weight, wide, cols };
    let protos = [
        p("reef_staghorn_a", 0.7, 1.4, 0.1, 0.55, &[0, 3, 6, 7]),
        p("reef_staghorn_b", 0.7, 1.3, 0.1, 0.7, &[1, 4, 2, 7]),
        p("reef_pillar", 0.7, 1.3, 0.06, 0.4, &[3, 0, 6, 8]),
        p("reef_brain", 0.5, 1.6, 0.08, 0.4, &[3, 8, 4, 7]),
        p("reef_boulder_coral", 0.5, 1.5, 0.1, 0.6, &[3, 8, 4, 0]),
        p("reef_table", 0.6, 1.3, 0.0, 0.75, &[7, 8, 1, 4]),
        p("reef_plate", 0.6, 1.4, 0.0, 0.55, &[7, 0, 6, 4]),
        p("reef_sponge_barrel", 0.5, 1.3, 0.12, 0.4, &[0, 5, 8, 1]),
        p("reef_sponge_tubes", 0.7, 1.5, 0.05, 0.25, &[1, 6, 3, 2]),
        p("reef_fan", 0.6, 1.5, 0.12, 0.45, &[1, 6, 5, 3]),
        p("reef_plume", 0.7, 1.5, 0.25, 0.25, &[1, 6, 7, 8]),
        p("reef_anemone", 0.8, 1.5, 0.3, 0.1, &[]),
        p("reef_starfish_a", 0.8, 1.2, 0.15, 0.1, &[]),
        p("reef_starfish_b", 0.8, 1.2, 0.15, 0.1, &[]),
        p("reef_urchin", 0.8, 1.3, 0.4, 0.05, &[]),
        p("reef_rubble", 0.5, 1.2, 1.5, 0.8, &[]),
        p("reef_rock_a", 0.4, 1.1, 0.2, 1.5, &[]),
        p("reef_rock_b", 0.4, 1.1, 0.2, 1.8, &[]),
        p("reef_kelp", 0.8, 1.25, 0.35, 0.5, &[]),
    ];
    let total: f32 = protos.iter().map(|p| p.weight).sum();
    let kinds: Vec<Vec<String>> = (0..10).map(crate::sea_life::corals).collect();
    let mut inst: std::collections::BTreeMap<&str, Vec<Instance>> = std::collections::BTreeMap::new();
    // what stands where, so that nothing grows through another
    let mut taken: HashMap<(i32, i32), Vec<(Vec2, f32)>> = HashMap::new();
    let mut put = |rng: &mut Rng, pr: &Proto, p: Vec2, s: f32| {
        let h = lay.h(p.x, p.y);
        if !(-15.5..=-2.8).contains(&h) || site.blocked(p, 0.7 * pr.wide * s) {
            return;
        }
        // rubble may lie against a rock and kelp holds on to one
        let wide = pr.wide * s * match pr.name { "reef_rubble" | "reef_kelp" => 0.2, _ => 0.8 };
        let cell = (p / 4.0).floor().as_ivec2();
        let near = (-1..=1).flat_map(|i| (-1..=1).map(move |k| (cell.x + i, cell.y + k)));
        if near.filter_map(|c| taken.get(&c)).flatten().any(|(q, w)| q.distance(p) < w + wide) {
            return;
        }
        taken.entry((cell.x, cell.y)).or_default().push((p, wide));
        let mut it = Instance::new(Vec3::new(p.x, h - 0.03 * s, p.y), rng.range(0.0, TAU), s);
        it.phase = rng.range(0.0, TAU);
        let mut name = pr.name;
        if name == "reef_kelp" {
            let Some((kelp, tall)) = crate::sea_plants::kelp_for(-h) else { return };
            name = kelp;
            it.scale.y = tall;
            it.tint = jitter(rng, [1.0; 3], 0.12);
        } else {
            it.scale *= Vec3::new(rng.range(0.9, 1.1), rng.range(0.85, 1.1), rng.range(0.9, 1.1));
            if pr.name.starts_with("reef_rock") {
                // a rock is set into a slope, not onto it
                let r = 0.6 * pr.wide * s;
                it.pos.y = (0..8).map(|k| Vec2::from_angle(k as f32 * TAU / 8.0) * r + p).map(|q| lay.h(q.x, q.y)).fold(h, f32::min) - 0.1 * s;
            }
            // it stands on the slope, but grows up
            let d = 0.5 * pr.wide.max(0.2);
            let slope = Vec2::new(lay.h(p.x + d, p.y) - lay.h(p.x - d, p.y), lay.h(p.x, p.y + d) - lay.h(p.x, p.y - d)) / (2.0 * d);
            let lean = if pr.cols.is_empty() { 0.9 } else { 0.35 };
            let (sin, cos) = it.yaw.sin_cos();
            let (right, ahead) = (slope.dot(Vec2::new(cos, -sin)), slope.dot(Vec2::new(sin, cos)));
            it.tilt = Vec2::new(rng.range(-0.07, 0.07) - lean * ahead.atan(), rng.range(-0.07, 0.07) + lean * right.atan());
            it.tint = match pr.cols {
                [] => jitter(rng, [1.0; 3], 0.08),
                // the look has the tones of life; this leans them towards one colour or another
                cols => {
                    let c = CORAL_COLS[*rng.pick(cols)];
                    let mid = (c[0] + c[1] + c[2]) / 3.0;
                    jitter(rng, c.map(|c| lerp(1.0, c / mid, 0.28)), 0.12)
                }
            };
        }
        // a rock brings the corals that settled on it, some rocks more than others
        if let Some(on) = life.perches.get(name) {
            let share = rng.range(0.55, 1.0);
            for perch in on.iter().take((share * on.len() as f32) as usize) {
                let of = &kinds[perch.coral as usize];
                inst.entry(&of[perch.pick as usize % of.len()]).or_default().push(perched(&it, perch, rng));
            }
        }
        inst.entry(name).or_default().push(it);
    };
    for pa in &patches {
        // a reef is rock first: a few close together, and the corals live on them
        let mut mid = pa.c;
        for _ in 0..1 + (pa.r * pa.dense * rng.range(0.25, 0.6)) as usize {
            let name = if rng.f() < 0.5 { "reef_rock_a" } else { "reef_rock_b" };
            let pr = protos.iter().find(|p| p.name == name).expect("in the list");
            let s = rng.range(0.5, 1.35);
            put(&mut rng, pr, mid, s);
            mid += Vec2::from_angle(rng.range(0.0, TAU)) * rng.range(1.9, 3.4);
        }
        let n = (pa.r * pa.r * 0.16 * pa.dense) as usize + 4;
        // each patch favours a few species
        let fav = (rng.next_u64() % protos.len() as u64) as usize;
        for _ in 0..n {
            let a = rng.range(0.0, TAU);
            // thick at the rocks, thin further out
            let rr = pa.r * rng.f();
            let p = pa.c + Vec2::new(a.cos(), a.sin()) * rr;
            if p.x.abs() > EXT_X - 2.0 || p.y.abs() > EXT_Z - 2.0 {
                continue;
            }
            let mut pick = rng.range(0.0, total);
            let mut ti = protos.len() - 1;
            if rng.f() < 0.25 {
                ti = fav;
            } else {
                for (i, pr) in protos.iter().enumerate() {
                    pick -= pr.weight;
                    if pick <= 0.0 {
                        ti = i;
                        break;
                    }
                }
            }
            let pr = &protos[ti];
            let s = rng.range(pr.smin, pr.smax);
            put(&mut rng, pr, p, s);
        }
    }
    // dressing that frames the inside-tunnel shot and the dome shot: kelp
    // groves and big mossy boulders on both sides of the glass
    let of = |name: &str| protos.iter().position(|p| p.name == name).expect("in the list");
    let (kelp_i, rock_i, ledge_i) = (of("reef_kelp"), of("reef_rock_a"), of("reef_rock_b"));
    let mut spots: Vec<(Vec2, f32, usize)> = Vec::new();
    let s09 = site.ring.s_of_t(VIEW_TUNNEL_T);
    for _ in 0..70 {
        let f = site.ring.frame(s09 - rng.range(-4.0, 70.0));
        let side = if rng.f() < 0.5 { -1.0 } else { 1.0 };
        let p = f.p + f.s * side * rng.range(5.0, 17.0);
        spots.push((Vec2::new(p.x, p.z), rng.range(0.8, 1.25), kelp_i));
    }
    for _ in 0..14 {
        let f = site.ring.frame(s09 - rng.range(2.0, 60.0));
        let side = if rng.f() < 0.5 { -1.0 } else { 1.0 };
        let p = f.p + f.s * side * rng.range(6.5, 15.0);
        spots.push((Vec2::new(p.x, p.z), rng.range(0.6, 1.3), if rng.f() < 0.5 { rock_i } else { ledge_i }));
    }
    if let Some(d) = site.domes.first() {
        let dc = Vec2::new(d.x, d.z);
        let out = (dc - site.ring.tn.center).normalize();
        let lat = Vec2::new(-out.y, out.x);
        for _ in 0..40 {
            let p = dc + out * rng.range(17.0, 30.0) + lat * rng.range(-24.0, 24.0);
            spots.push((p, rng.range(0.8, 1.25), kelp_i));
        }
        for _ in 0..8 {
            let p = dc + out * rng.range(17.0, 28.0) + lat * rng.range(-20.0, 20.0);
            spots.push((p, rng.range(0.6, 1.2), if rng.f() < 0.5 { rock_i } else { ledge_i }));
        }
    }
    for (p, sc, ti) in spots {
        put(&mut rng, &protos[ti], p, sc);
    }
    let kelp = crate::sea_plants::all();
    for (name, instances) in inst {
        let (name, steps) = life.pieces.get(name).map_or_else(|| (format!("reef_{name}"), &kelp[name]), |s| (name.to_string(), s));
        // stars and urchins are too small for their shadows to show
        let casts_shadow = !["star", "urchin", "anemone"].iter().any(|n| name.contains(n));
        let (mesh, far) = crate::trees::split(steps.clone());
        c.instanced.push(InstancedSet { name, mesh, instances, casts_shadow, far, ..InstancedSet::default() });
    }
    patches
}

// ----------------------------------------------------------------------------
// Fish, sharks, rays
// ----------------------------------------------------------------------------

/// Those of one kind and how each swims.
type Shoal = (Vec<Instance>, Vec<Swim>);

/// Whether something `wide` round `pos` is in open water: not in the sea floor, the tube, a dome or
/// the hub, and well under the surface.
fn open_water(lay: &Layout, site: &Site, pos: Vec3, wide: f32) -> bool {
    let p = Vec2::new(pos.x, pos.z);
    let tube = site.ring.tn.radius + wide;
    p.x.abs() < EXT_X - 3.0
        && p.y.abs() < EXT_Z - 3.0
        && pos.y < -0.5 - 0.5 * wide
        && pos.y > lay.h(pos.x, pos.z) + 0.75 * wide
        && (site.ring.dist_h(p) > tube || pos.y > site.axis_y + tube)
        && site.domes.iter().all(|d| (pos - Vec3::new(d.x, site.deck_y - 0.2, d.z)).length() > site.dome_r + wide)
        && p.distance(site.hub) > HUB_R + 0.2 + wide
}

/// Whether it stays in open water all the way round.
fn open_round(lay: &Layout, site: &Site, it: &Instance, way: Swim, wide: f32) -> bool {
    let round = Swim { mid: way.mid, turn: 1.0, rise: 0.0 };
    let still = Instance { phase: 0.0, ..*it };
    let r = Vec2::new(it.pos.x, it.pos.z).distance(way.mid);
    let n = ((TAU * r / 0.8) as usize).clamp(8, 90);
    (0..n).all(|k| open_water(lay, site, round.at(&still, TAU * k as f32 / n as f32).pos, wide + way.rise))
}

#[derive(Clone, Copy)]
struct School {
    mid: Vec3,
    count: usize,
    ring: f32,
    tube: f32,
    ball: bool,
    pace: f32,
}

fn school(out: &mut Shoal, lay: &Layout, site: &Site, rng: &mut Rng, of: School) {
    let dir = if rng.f() < 0.5 { 1.0 } else { -1.0 };
    let r = if of.ball { 0.7 * of.tube } else { of.ring };
    let way = Swim { mid: Vec2::new(of.mid.x, of.mid.z), turn: -dir * of.pace / r, rise: 0.12 };
    let mut found = 0;
    for _ in 0..of.count * 6 {
        if found == of.count {
            break;
        }
        let (th, ph) = (rng.range(0.0, TAU), rng.range(0.0, TAU));
        let q = if of.ball {
            let u = rng.range(-1.0, 1.0);
            let flat = (1.0 - u * u).sqrt();
            Vec3::new(flat * ph.cos(), u * 0.7, flat * ph.sin()) * of.tube * rng.f().cbrt()
        } else {
            let rr = of.tube * rng.f().sqrt();
            let rad = of.ring + rr * ph.cos();
            Vec3::new(th.cos() * rad, rr * ph.sin() * 0.7, th.sin() * rad)
        };
        let ahead = Vec3::new(-q.z, 0.0, q.x) * dir;
        let mut it = Instance::new(of.mid + q, yaw_of(ahead) + rng.range(-0.15, 0.15), rng.range(0.85, 1.15));
        it.tilt = Vec2::new(rng.range(-0.1, 0.1), rng.range(-0.08, 0.08));
        it.phase = th * 3.0 + rng.range(0.0, 1.0);
        it.tint = [rng.range(0.92, 1.06); 3];
        if open_round(lay, site, &it, way, 0.3) {
            out.0.push(it);
            out.1.push(way);
            found += 1;
        }
    }
}

/// Lets one that is under way at `it` swim in the widest round that is free, to either side.
fn cruise(out: &mut Shoal, lay: &Layout, site: &Site, it: Instance, pace: f32, wide: f32) {
    let left = Vec2::new(it.yaw.cos(), -it.yaw.sin());
    for r in [18.0, 14.0, 11.0, 8.0, 6.0, 4.5] {
        for side in [1.0, -1.0] {
            let way = Swim { mid: Vec2::new(it.pos.x, it.pos.z) + left * r * side, turn: side * pace / r, rise: 0.15 };
            if open_round(lay, site, &it, way, wide) {
                out.0.push(it);
                out.1.push(way);
                return;
            }
        }
    }
}

fn build_life(c: &mut Content, lay: &Layout, site: &Site, patches: &[Patch], life: &Life) {
    let mut rng = Rng::new(777);
    let ring = &site.ring;
    let ax = site.axis_y;
    let mut shoals: std::collections::BTreeMap<&'static str, Shoal> = std::collections::BTreeMap::new();
    let mut spots: Vec<Vec3> = Vec::new();
    for d in &site.domes {
        let t = ring.t_near(Vec2::new(d.x, d.z));
        let f = ring.frame(ring.s_of_t(t) + 32.0);
        spots.push(f.p + f.s * 14.0 + Vec3::Y * 1.0);
        let f2 = ring.frame(ring.s_of_t(t) - 30.0);
        spots.push(Vec3::new(f2.p.x, ax + 6.2, f2.p.z));
    }
    {
        let t = ring.t_near(site.hub);
        let f = ring.frame(ring.s_of_t(t) + 40.0);
        spots.push(f.p - f.s * 15.0);
    }
    for s in [0.12f32, 0.33, 0.52, 0.71, 0.9] {
        let f = ring.frame(s * ring.len);
        let side = if s < 0.5 { 13.0 } else { -13.0 };
        spots.push(f.p + f.s * side + Vec3::Y * rng.range(-0.5, 2.0));
    }
    {
        let s09 = ring.s_of_t(VIEW_TUNNEL_T);
        for (ds, lat, dy) in [(-22.0f32, 8.5f32, 1.5f32), (-36.0, -9.5, 2.5), (-12.0, -7.0, 0.5)] {
            let f = ring.frame(s09 + ds);
            spots.push(f.p + f.s * lat + Vec3::Y * dy);
        }
        if let Some(d) = site.domes.first() {
            let dc = Vec2::new(d.x, d.z);
            let out = (dc - ring.tn.center).normalize();
            let lat = Vec2::new(-out.y, out.x);
            for (o, l) in [(24.0f32, 10.0f32), (19.0, -14.0)] {
                let q = dc + out * o + lat * l;
                spots.push(Vec3::new(q.x, ax + 2.5, q.y));
            }
        }
    }
    let kinds = ["fish_sardine", "fish_sardine", "fish_barber", "fish_sardine", "fish_sergeant", "fish_sardine"];
    for (i, sp) in spots.iter().enumerate() {
        let kind = kinds[i % kinds.len()];
        let mut mid = *sp;
        // keep the swirl above the sea floor
        mid.y = mid.y.min(-2.5).max(lay.h(mid.x, mid.z) + 3.5);
        let count = 150 + (rng.next_u64() % 250) as usize;
        let of = School { mid, count, ring: rng.range(3.0, 6.0), tube: rng.range(1.2, 2.2), ball: i % 3 == 2, pace: crate::sea_life::pace(kind) };
        // where the water is too shallow for a school there is none
        school(shoals.entry(kind).or_default(), lay, site, &mut rng, of);
    }
    // reef fish near the coral patches, by ones and twos
    let reef = ["fish_bluetang", "fish_yellowtang", "fish_kingangel", "fish_idol", "fish_rainbow", "fish_sergeant", "fish_barber"];
    let paces = reef.map(crate::sea_life::pace);
    for pa in patches.iter().filter(|p| p.dense >= 1.0) {
        let kind = (rng.next_u64() % reef.len() as u64) as usize;
        for _ in 0..rng.next_u64() % 6 {
            let k = if rng.f() < 0.6 { kind } else { (rng.next_u64() % reef.len() as u64) as usize };
            let a = rng.range(0.0, TAU);
            let p = pa.c + Vec2::new(a.cos(), a.sin()) * rng.range(0.0, pa.r);
            let mut it = Instance::new(Vec3::new(p.x, (lay.h(p.x, p.y) + rng.range(0.6, 2.4)).min(-0.8), p.y), rng.range(0.0, TAU), rng.range(0.7, 1.15));
            it.phase = rng.range(0.0, TAU);
            let (r, side) = (rng.range(0.8, 2.6), if rng.f() < 0.5 { 1.0 } else { -1.0 });
            let left = Vec2::new(it.yaw.cos(), -it.yaw.sin());
            let way = Swim { mid: p + left * r * side, turn: side * paces[k] * rng.range(0.6, 1.0) / r, rise: rng.range(0.05, 0.25) };
            if open_round(lay, site, &it, way, 0.25) {
                let to = shoals.entry(reef[k]).or_default();
                to.0.push(it);
                to.1.push(way);
            }
        }
    }

    // hammerheads gliding above the tube
    let mut sharks = Vec::new();
    let hub_s = ring.s_of_t(ring.t_near(site.hub));
    for (ds, y, lat) in [(-28.0f32, 2.8f32, 1.5f32), (55.0, 3.6, -2.0), (ring.len * 0.31, 3.2, 0.5)] {
        let f = ring.frame(hub_s + ds);
        let mut p = f.p + f.s * lat + Vec3::Y * (ring.tn.radius + y);
        // the tube now sits only ~3 m deep: keep the fin under the surface
        p.y = p.y.min(-1.3);
        let mut it = Instance::new(p, yaw_of(f.t) + rng.range(-0.25, 0.25), rng.range(0.8, 1.0));
        it.tilt = Vec2::new(rng.range(-0.05, 0.05), rng.range(-0.08, 0.08));
        it.phase = rng.range(0.0, TAU);
        sharks.push(it);
    }
    for d in &site.domes {
        let t = ring.t_near(Vec2::new(d.x, d.z));
        let f = ring.frame(ring.s_of_t(t) + 26.0);
        let mut p = f.p + f.s * 2.0 + Vec3::Y * (ring.tn.radius + 3.0);
        p.y = p.y.min(-1.3);
        let mut it = Instance::new(p, yaw_of(-f.t), 0.9);
        it.phase = rng.range(0.0, TAU);
        sharks.push(it);
    }
    // the inside-tunnel shot: a hammerhead crossing over the glass ahead,
    // and the dome shot: one gliding past between the camera and the dome
    let s09 = ring.s_of_t(VIEW_TUNNEL_T);
    {
        let f = ring.frame(s09 - 9.5);
        let p = f.p + f.s * 1.0 + Vec3::Y * (ring.tn.radius + 0.9);
        let p = Vec3::new(p.x, p.y.min(-1.4), p.z);
        let heading = (-f.t * 0.75 + f.s * 0.66).normalize();
        let mut it = Instance::new(p, yaw_of(heading), 1.0);
        it.tilt = Vec2::new(0.06, -0.1);
        it.phase = 1.3;
        sharks.push(it);
    }
    if let Some(d) = site.domes.first() {
        let dc = Vec2::new(d.x, d.z);
        let out = (dc - ring.tn.center).normalize();
        let lat = Vec2::new(-out.y, out.x);
        let q = dc + out * 19.0 - lat * 6.0;
        let h = lay.h(q.x, q.y);
        let mut it = Instance::new(Vec3::new(q.x, (h + 9.0).min(-2.2), q.y), yaw_of(Vec3::new(lat.x - out.x * 0.4, 0.0, lat.y - out.y * 0.4)), 1.0);
        it.tilt = Vec2::new(0.05, 0.12);
        it.phase = 0.4;
        sharks.push(it);
    }
    let shoal = shoals.entry("shark_hammerhead").or_default();
    for it in sharks {
        cruise(shoal, lay, site, it, crate::sea_life::pace("shark_hammerhead"), 0.9);
    }

    // bat rays cruising near the bottom beside the tube
    let mut rays = Vec::new();
    for (i, s) in [0.05f32, 0.27, 0.46, 0.63, 0.82].iter().enumerate() {
        let f = ring.frame(s * ring.len + 10.0);
        let side = if i % 2 == 0 { 9.0 } else { -10.0 };
        let p = f.p + f.s * side;
        let h = lay.h(p.x, p.z);
        let y = (h + rng.range(1.5, 3.0)).min(-2.0);
        let mut it = Instance::new(Vec3::new(p.x, y, p.z), yaw_of(f.t) + rng.range(-0.4, 0.4), rng.range(0.7, 1.1));
        it.phase = rng.range(0.0, TAU);
        it.tilt = Vec2::new(0.0, rng.range(-0.1, 0.1));
        rays.push(it);
    }
    let shoal = shoals.entry("ray_bat").or_default();
    for it in rays {
        cruise(shoal, lay, site, it, crate::sea_life::pace("ray_bat"), 0.8);
    }
    for (name, (instances, swim)) in shoals {
        let (mesh, far) = crate::trees::split(life.pieces[name].clone());
        c.instanced.push(InstancedSet { name: name.to_string(), mesh, instances, casts_shadow: !name.starts_with("fish"), far, swim });
    }
}

// ----------------------------------------------------------------------------
// Boats
// ----------------------------------------------------------------------------

fn build_boats(c: &mut Content, lay: &Layout, site: &Site) {
    let mut rng = Rng::new(9090);
    let mk = |name: &str, mesh: Mesh, inst: Vec<Instance>| InstancedSet { name: name.to_string(), mesh, instances: inst, casts_shadow: true, ..InstancedSet::default() };
    // (prototype index, length, half beam, draft)
    let specs: [(usize, f32, f32, f32); 7] = [(0, 7.4, 1.25, 0.5), (1, 7.4, 1.25, 0.5), (2, 9.5, 1.65, 0.85), (3, 9.5, 1.65, 0.85), (4, 11.0, 1.75, 2.0), (5, 4.6, 0.9, 0.3), (6, 4.6, 0.9, 0.3)];
    let mut inst: Vec<Vec<Instance>> = vec![Vec::new(); 8];
    let mut placed: Vec<(Vec2, f32)> = Vec::new();
    let free = |p: Vec2, r: f32, placed: &Vec<(Vec2, f32)>| placed.iter().all(|(q, rq)| q.distance(p) > r + rq + 1.0);
    let order = [0usize, 2, 4, 5, 1, 3, 6, 0, 2, 4, 5, 3, 1, 6];
    let mut oi = 0;
    let pier_hw = 1.6;
    for (pi, (a, b)) in lay.harbor.piers.iter().enumerate() {
        let a2 = Vec2::new(a.x, a.z);
        let b2 = Vec2::new(b.x, b.z);
        let dir = (b2 - a2).normalize();
        let perp = Vec2::new(-dir.y, dir.x);
        let len = a2.distance(b2);
        for (fi, f) in [0.42f32, 0.72].iter().enumerate() {
            for sg in [1.0f32, -1.0] {
                if (pi + fi) % 3 == 2 && sg < 0.0 {
                    continue; // leave some berths empty
                }
                let (proto, bl, bb, dr) = specs[order[oi % order.len()]];
                oi += 1;
                let along = a2 + dir * (len * f);
                let p = along + perp * sg * (pier_hw + bb + 0.35);
                let h = lay.h(p.x, p.y);
                if h > -(dr + 0.4) {
                    continue;
                }
                let r = bl * 0.5;
                if !free(p, r, &placed) {
                    continue;
                }
                placed.push((p, r));
                let fwd = if rng.f() < 0.6 { dir } else { -dir };
                let mut it = Instance::new(Vec3::new(p.x, 0.0, p.y), fwd.x.atan2(fwd.y), 1.0);
                it.phase = rng.range(0.0, TAU);
                inst[proto].push(it);
            }
        }
    }
    // the motor yacht anchored off the pier ends
    let bay = Vec2::new(lay.harbor.bay_center.x, lay.harbor.bay_center.z);
    let out = bay.normalize();
    let mut yp = bay + out * 55.0;
    for _ in 0..30 {
        if lay.h(yp.x, yp.y) < -3.0 && free(yp, 15.0, &placed) {
            break;
        }
        yp += out * 5.0;
    }
    placed.push((yp, 15.0));
    let yd = Vec2::new(-out.y, out.x).lerp(out, 0.35).normalize();
    let mut yi = Instance::new(Vec3::new(yp.x, 0.0, yp.y), yd.x.atan2(yd.y), 1.0);
    yi.phase = 1.3;
    inst[7].push(yi);
    // boats out on the water
    let away = [(Vec2::new(-560.0, 150.0), 0usize, 1.2f32), (Vec2::new(430.0, -400.0), 2, 2.4), (Vec2::new(620.0, 300.0), 1, -0.7), (Vec2::new(-260.0, 470.0), 4, 0.4), (Vec2::new(210.0, 420.0), 3, 2.0)];
    for (p0, si, yaw) in away {
        let (proto, bl, _bb, dr) = specs[si];
        let mut p = p0;
        let mut ok = false;
        for _ in 0..30 {
            let near_dome = site.domes.iter().any(|d| Vec2::new(d.x, d.z).distance(p) < site.dome_r + 15.0);
            if lay.h(p.x, p.y) < -(dr + 1.5) && !near_dome && p.distance(Vec2::new(lay.surf_beach.x, lay.surf_beach.z)) > 150.0 && free(p, bl * 0.5, &placed) {
                ok = true;
                break;
            }
            p += p.normalize() * 12.0;
        }
        if !ok || p.x.abs() > EXT_X - 20.0 || p.y.abs() > EXT_Z - 20.0 {
            continue;
        }
        placed.push((p, bl * 0.5));
        let mut it = Instance::new(Vec3::new(p.x, 0.0, p.y), yaw, 1.0);
        it.phase = rng.range(0.0, TAU);
        inst[proto].push(it);
    }
    // name, role in data/riviera.json, paint
    let fleet = [
        ("boat_speed_white", "boat.runabout", 0),
        ("boat_speed_red", "boat.runabout", 3),
        ("boat_fishing_blue", "boat.fishing", 0),
        ("boat_fishing_teal", "boat.fishing", 1),
        ("boat_sail", "boat.sloop", 0),
        ("boat_rowing_ochre", "boat.rowing", 2),
        ("boat_rowing_sky", "boat.rowing", 4),
        ("boat_yacht", "boat.yacht", 0),
    ];
    for ((name, role, paint), inst) in fleet.into_iter().zip(inst) {
        let ready = crate::riviera::ready_with(role, &[("paint", paint as f32), ("seed", paint as f32)]);
        c.instanced.push(mk(name, ready.solid.clone(), inst));
    }
}

// ----------------------------------------------------------------------------
// Buoys
// ----------------------------------------------------------------------------

fn buoy_mesh(kind: u32) -> Mesh {
    let mut m = Mesh::new();
    let (col, light) = match kind {
        0 => ([0.6f32, 0.04, 0.03], [4.0f32, 0.3, 0.2]),
        1 => ([0.03, 0.4, 0.1], [0.3, 4.0, 0.6]),
        _ => ([0.85, 0.65, 0.04], [4.0, 3.0, 0.5]),
    };
    let p = pnt(mat::GLOSS_PAINT, col);
    let body = Strip::poly(vec![Vec2::new(0.0, -0.7), Vec2::new(0.55, -0.6), Vec2::new(0.62, -0.1), Vec2::new(0.62, 0.5), Vec2::new(0.5, 0.62), Vec2::new(0.0, 0.64)], p);
    vlathe(&mut m, Vec3::ZERO, 16, &[body], None);
    let frame = pnt(mat::GLOSS_PAINT, col);
    for i in 0..3 {
        let a = i as f32 / 3.0 * TAU;
        rod(&mut m, Vec3::new(a.cos() * 0.35, 0.6, a.sin() * 0.35), Vec3::new(0.0, 2.0, 0.0), 0.04, 0.03, 4, false, &frame);
    }
    match kind {
        0 => rod(&mut m, Vec3::new(0.0, 1.8, 0.0), Vec3::new(0.0, 2.25, 0.0), 0.2, 0.2, 10, true, &p),
        1 => rod(&mut m, Vec3::new(0.0, 1.8, 0.0), Vec3::new(0.0, 2.35, 0.0), 0.26, 0.0, 10, true, &p),
        _ => {
            for s in [-1.0f32, 1.0] {
                beam(&mut m, Vec3::new(-0.2, 2.0 - s * 0.2, 0.0), Vec3::new(0.2, 2.4 + s * 0.2 - 0.0, 0.0) - Vec3::new(0.0, 0.0, 0.0), Vec3::Z, 0.06, 0.06, &p);
            }
        }
    }
    rod(&mut m, Vec3::new(0.0, 2.35, 0.0), Vec3::new(0.0, 2.5, 0.0), 0.06, 0.06, 6, true, &pnt(mat::EMISSIVE, light));
    // weathering band at the waterline
    let band = Strip::flat(Vec2::new(0.625, -0.05), Vec2::new(0.625, 0.08), Vec2::X, pnt(mat::GLOSS_PAINT, [col[0] * 0.4 + 0.05, col[1] * 0.4 + 0.06, col[2] * 0.4 + 0.04]));
    vlathe(&mut m, Vec3::ZERO, 16, &[band], None);
    m
}

fn build_buoys(c: &mut Content, lay: &Layout, site: &Site) {
    let mut rng = Rng::new(31337);
    let bay = Vec2::new(lay.harbor.bay_center.x, lay.harbor.bay_center.z);
    let out = bay.normalize();
    let fin = -out; // inbound
    let left = Vec2::new(fin.y, -fin.x); // Y x fwd in xz: (fz, -fx)
    let mut red = Vec::new();
    let mut green = Vec::new();
    for i in 0..5 {
        let p = bay + out * (40.0 + i as f32 * 32.0);
        for (sg, v) in [(1.0f32, &mut red), (-1.0, &mut green)] {
            let q = p + left * sg * 16.0;
            if lay.h(q.x, q.y) > -1.5 || q.x.abs() > EXT_X - 5.0 || q.y.abs() > EXT_Z - 5.0 {
                continue;
            }
            let mut it = Instance::new(Vec3::new(q.x, 0.0, q.y), rng.range(0.0, TAU), 1.0);
            it.phase = rng.range(0.0, TAU);
            v.push(it);
        }
    }
    let mut marks = Vec::new();
    let ring = &site.ring;
    for k in 0..10 {
        let s = (k as f32 + 0.5) / 10.0 * ring.len;
        let f = ring.frame(s);
        let p = f.p + f.s * 7.5;
        let p2 = Vec2::new(p.x, p.z);
        if site.domes.iter().any(|d| Vec2::new(d.x, d.z).distance(p2) < 40.0) || p2.distance(site.hub) < 30.0 {
            continue;
        }
        let mut it = Instance::new(Vec3::new(p.x, 0.0, p.z), rng.range(0.0, TAU), 1.0);
        it.phase = rng.range(0.0, TAU);
        marks.push(it);
    }
    let mk = |name: &str, mesh: Mesh, inst: Vec<Instance>| InstancedSet { name: name.to_string(), mesh, instances: inst, casts_shadow: true, ..InstancedSet::default() };
    c.instanced.push(mk("buoy_red", buoy_mesh(0), red));
    c.instanced.push(mk("buoy_green", buoy_mesh(1), green));
    c.instanced.push(mk("buoy_tunnel_marker", buoy_mesh(2), marks));
}

// ----------------------------------------------------------------------------
// Entry point
// ----------------------------------------------------------------------------

pub fn build(lay: &Layout) -> Content {
    let site = Site::new(lay);
    let mut c = Content::default();
    build_tunnel(&mut c, lay, &site);
    let life = crate::sea_life::all();
    let patches = build_reef(&mut c, lay, &site, &life);
    build_life(&mut c, lay, &site, &patches, &life);
    build_boats(&mut c, lay, &site);
    build_buoys(&mut c, lay, &site);
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finite(m: &Mesh) -> bool {
        m.vertices.iter().all(|v| v.pos.iter().chain(v.normal.iter()).chain(v.uv.iter()).all(|x| x.is_finite()))
    }

    #[test]
    fn marine_builds_within_budget() {
        let lay = Layout::new();
        let t0 = std::time::Instant::now();
        let c = build(&lay);
        let static_tris = c.opaque.triangle_count() + c.glass.triangle_count();
        let mut inst_tris = 0usize;
        println!("build {:?}", t0.elapsed());
        println!("opaque {} glass {}", c.opaque.triangle_count(), c.glass.triangle_count());
        for s in &c.instanced {
            // corals and fish count as they are from afar: few are near at once
            let far = s.far.iter().rev().map(|f| &f.1).find(|m| !m.indices.is_empty()).unwrap_or(&s.mesh);
            let t = far.triangle_count() * s.instances.len();
            inst_tris += t;
            println!("  {:24} proto {:6} far {:5} x {:5} = {:8}", s.name, s.mesh.triangle_count(), far.triangle_count(), s.instances.len(), t);
        }
        println!("static {static_tris} instanced {inst_tris}");
        assert!(static_tris <= 900_000, "static tris {static_tris}");
        // 2.3M -> 2.7M: the tube now has slim arch frames every 5 m (was 7 m) and
        // instanced bench modules, and the kelp has ribbon blades; 2.95M with the planked boats
        // 5.0M with grown corals and fish, all as they are from afar: a thousand reef rocks with
        // their corals, of which none is drawn from 100 m on
        assert!(inst_tris <= 5_300_000, "instanced tris {inst_tris}");
        // boats, built of planks and spars
        for s in c.instanced.iter().filter(|s| s.name.starts_with("boat_")) {
            assert!(s.mesh.triangle_count() <= 90_000, "{} {}", s.name, s.mesh.triangle_count());
        }
        // validity
        assert!(finite(&c.opaque) && finite(&c.glass));
        assert!(c.glass.vertices.iter().all(|v| v.mat == mat::GLASS_CLEAR));
        assert!(c.opaque.vertices.iter().all(|v| v.mat != mat::GLASS_CLEAR));
        for m in [&c.opaque, &c.glass] {
            assert!(m.indices.iter().all(|&i| (i as usize) < m.vertices.len()));
            let (lo, hi) = m.bounds();
            assert!(lo.x > -EXT_X && hi.x < EXT_X && lo.z > -EXT_Z && hi.z < EXT_Z, "{lo:?} {hi:?}");
        }
        for s in &c.instanced {
            assert!(finite(&s.mesh), "{}", s.name);
            assert!(!s.instances.is_empty(), "empty set {}", s.name);
            for it in &s.instances {
                assert!(it.pos.is_finite(), "{}", s.name);
                assert!(it.pos.x.abs() < EXT_X && it.pos.z.abs() < EXT_Z, "{} {:?}", s.name, it.pos);
            }
        }
        // the sea stays in the sea
        for s in c.instanced.iter().filter(|s| s.name.starts_with("fish") || s.name.starts_with("shark") || s.name.starts_with("ray")) {
            assert_eq!(s.swim.len(), s.instances.len(), "{}", s.name);
            for (start, way) in s.instances.iter().zip(&s.swim) {
                for t in [0.0, 7.0, 31.0, 100.0, 1000.0] {
                    let it = way.at(start, t);
                    let ahead = way.at(start, t + 0.05).pos - it.pos;
                    assert!(it.pos.y < -0.45, "{} above water {:?}", s.name, it.pos);
                    assert!(it.pos.y > lay.h(it.pos.x, it.pos.z), "{} below sea bed {:?}", s.name, it.pos);
                    assert!(ahead.dot(Vec3::new(it.yaw.sin(), 0.0, it.yaw.cos())) > 0.0, "{} swims backwards", s.name);
                }
            }
        }
        let rocks: Vec<&Instance> = c.instanced.iter().filter(|s| s.name.starts_with("reef_rock")).flat_map(|s| &s.instances).collect();
        for s in c.instanced.iter().filter(|s| s.name.starts_with("reef_")) {
            for it in &s.instances {
                let h = lay.h(it.pos.x, it.pos.z);
                // what does not stand on the sea floor stands on a rock
                let on_rock = rocks.iter().any(|r| r.pos.distance(it.pos) < 3.5 * r.scale.max_element());
                assert!((it.pos.y - h).abs() < 0.3 || on_rock, "{} floating {:?} h={h}", s.name, it.pos);
            }
        }
        for s in c.instanced.iter().filter(|s| s.name.starts_with("boat_") || s.name.starts_with("buoy_")) {
            for it in &s.instances {
                assert!(it.pos.y == 0.0);
                assert!(lay.h(it.pos.x, it.pos.z) < -0.25, "{} aground {:?}", s.name, it.pos);
            }
        }
        // where to look for a picture: the fullest spots of the reef, a hammerhead and a ray
        let reef: Vec<Vec3> = c.instanced.iter().filter(|s| s.name.starts_with("reef_") && !s.name.contains("kelp")).flat_map(|s| s.instances.iter().map(|i| i.pos)).collect();
        let mut full: Vec<(usize, Vec3)> = reef.iter().step_by(7).map(|p| (reef.iter().filter(|q| q.distance(*p) < 4.0).count(), *p)).collect();
        full.sort_by(|a, b| b.0.cmp(&a.0));
        println!("fullest {:?}", &full[..12]);
        for s in c.instanced.iter().filter(|s| !s.swim.is_empty()) {
            println!("{} {:?}", s.name, s.instances.iter().zip(&s.swim).take(3).map(|(i, w)| w.at(i, 12.0).pos).collect::<Vec<_>>());
        }
        let fish: usize = c.instanced.iter().filter(|s| s.name.starts_with("fish_")).map(|s| s.instances.len()).sum();
        assert!(fish > 1500, "fish {fish}");
    }

    #[test]
    fn tube_profile_is_sealed() {
        let pr = tube_profile(1.0);
        // console top meets the glass
        let end = pr.cap_r[3];
        assert!((end.length() - 3.4).abs() < 0.08, "{end:?}");
        // glass bottom tucks under the keel lip
        let g = *pr.glass.pts.last().unwrap();
        assert!(g.y < (125.0f32).to_radians().cos() * 3.4);
    }

    /// Debug preview: `cargo test --release marine::tests::preview -- --ignored --nocapture`
    /// writes /tmp/marine_*.png (tiny CPU rasteriser, lambert + baked AO, blended glass).
    #[test]
    #[ignore]
    #[allow(deprecated)]
    fn preview() {
        let lay = Layout::new();
        let site = Site::new(&lay);
        let c = build(&lay);
        type Tri = ([Vec3; 3], [f32; 3], Vec3, bool);
        let mut tris: Vec<Tri> = Vec::new();
        let push = |m: &Mesh, xf: Mat4, tint: [f32; 3], tris: &mut Vec<Tri>| {
            for t in m.indices.chunks_exact(3) {
                let v = [&m.vertices[t[0] as usize], &m.vertices[t[1] as usize], &m.vertices[t[2] as usize]];
                let p = v.map(|v| xf.transform_point3(Vec3::from(v.pos)));
                let n = xf.transform_vector3(Vec3::from(v[0].normal) + Vec3::from(v[1].normal) + Vec3::from(v[2].normal)).normalize_or_zero();
                let ao = (v[0].ao + v[1].ao + v[2].ao) / 3.0;
                let base = match v[0].mat {
                    mat::EMISSIVE => [1.0, 1.0, 1.0],
                    mat::GLASS_DARK => [0.15, 0.17, 0.2],
                    mat::GLASS_CLEAR => [0.6, 0.8, 0.9],
                    _ => [0.8, 0.8, 0.8],
                };
                let mut col = [v[0].color[0] * base[0] * tint[0] * ao, v[0].color[1] * base[1] * tint[1] * ao, v[0].color[2] * base[2] * tint[2] * ao];
                if v[0].mat == mat::METAL {
                    col = [col[0] * 2.5, col[1] * 2.5, col[2] * 2.5];
                }
                if v[0].mat == mat::EMISSIVE {
                    col = [col[0].min(1.0) * 4.0, col[1].min(1.0) * 4.0, col[2].min(1.0) * 4.0];
                }
                tris.push((p, col, n, v[0].mat == mat::GLASS_CLEAR));
            }
        };
        push(&c.opaque, Mat4::IDENTITY, [1.0; 3], &mut tris);
        push(&c.glass, Mat4::IDENTITY, [1.0; 3], &mut tris);
        for s in &c.instanced {
            for i in &s.instances {
                push(&s.mesh, i.matrix(), i.tint, &mut tris);
            }
        }
        let ring = &site.ring;
        let d0 = site.domes[0];
        let hub = Vec3::new(site.hub.x, site.axis_y, site.hub.y);
        let f = ring.frame(ring.s_of_t(ring.t_near(site.hub)) - 60.0);
        let fin = f.p + Vec3::Y * (-0.6);
        let sd = Vec3::new(site.spur_dir().x, 0.0, site.spur_dir().y);
        let pb = Vec3::new(site.spur_b.x, site.axis_y, site.spur_b.y);
        let bay = lay.harbor.bay_center;
        let views: Vec<(&str, Vec3, Vec3, bool)> = vec![
            ("inside", fin - f.t * 0.0, fin + f.t * 40.0 + Vec3::Y * 0.6, false),
            ("inside_dome", Vec3::new(d0.x, site.deck_y + 1.7, d0.z) + Vec3::new(6.0, 0.0, 6.0), Vec3::new(d0.x, site.deck_y + 3.0, d0.z) - Vec3::new(6.0, 0.0, 6.0), false),
            ("outside_tube", f.p + f.s * 14.0 + Vec3::Y * 1.0 - f.t * 8.0, f.p + f.t * 15.0, false),
            ("hub_out", hub + Vec3::new(25.0, 6.0, 20.0), hub, false),
            ("dome_out", Vec3::new(d0.x, -6.0, d0.z) + Vec3::new(35.0, 0.0, 25.0), Vec3::new(d0.x, -8.0, d0.z), false),
            ("aerial_dome", Vec3::new(d0.x, 60.0, d0.z) + Vec3::new(60.0, 0.0, 70.0), Vec3::new(d0.x, -5.0, d0.z), true),
            ("portal", pb - sd * 25.0 + Vec3::new(6.0, 3.0, 0.0), pb, false),
            ("pavilion", Vec3::new(PAVILION.x, 12.0, PAVILION.y) + Vec3::new(-25.0, 0.0, 30.0), Vec3::new(PAVILION.x, 3.0, PAVILION.y), true),
            ("harbor_boats", bay + Vec3::new(70.0, 30.0, 60.0), bay, true),
            ("yacht", { let y = c.instanced.iter().find(|s| s.name == "boat_yacht").unwrap().instances[0].pos; y + Vec3::new(18.0, 7.0, 14.0) }, c.instanced.iter().find(|s| s.name == "boat_yacht").unwrap().instances[0].pos + Vec3::Y * 2.0, true),
            ("pier_boats", bay + Vec3::new(25.0, 10.0, 25.0), bay - Vec3::new(10.0, 0.0, 5.0), true),
            ("shark", { let s = &c.instanced.iter().find(|s| s.name == "shark_hammerhead").unwrap().instances[0]; s.pos + Vec3::new(3.0, 1.0, 3.0) }, c.instanced.iter().find(|s| s.name == "shark_hammerhead").unwrap().instances[0].pos, false),
            ("reef", f.p + f.s * -20.0 + Vec3::Y * 2.0, f.p + f.s * -8.0 + Vec3::Y * -3.0 + f.t * 10.0, false),
        ];
        let (w, h) = (900usize, 560usize);
        let sun = Vec3::new(-0.4, 0.8, 0.45).normalize();
        for (name, eye, target, water) in views {
            let view = Mat4::look_at_rh(eye, target, Vec3::Y);
            let proj = Mat4::perspective_rh(70f32.to_radians(), w as f32 / h as f32, 0.2, 2000.0);
            let vp = proj * view;
            let mut zb = vec![f32::MAX; w * h];
            let mut img = image::RgbImage::from_pixel(w as u32, h as u32, if water { image::Rgb([150, 190, 230]) } else { image::Rgb([20, 90, 120]) });
            let raster = |p: [Vec3; 3], col: [f32; 3], n: Vec3, glass: bool, zb: &mut Vec<f32>, img: &mut image::RgbImage| {
                let lam = n.dot(sun).abs() * 0.6 + 0.4;
                let s: Vec<Vec3> = p
                    .iter()
                    .map(|q| {
                        let c4 = vp * q.extend(1.0);
                        if c4.w <= 0.2 {
                            return Vec3::new(f32::NAN, 0.0, 0.0);
                        }
                        Vec3::new((c4.x / c4.w * 0.5 + 0.5) * w as f32, (1.0 - (c4.y / c4.w * 0.5 + 0.5)) * h as f32, c4.w)
                    })
                    .collect();
                if s.iter().any(|q| !q.x.is_finite()) {
                    return;
                }
                let minx = s.iter().map(|q| q.x).fold(f32::MAX, f32::min).max(0.0) as i32;
                let maxx = s.iter().map(|q| q.x).fold(f32::MIN, f32::max).min(w as f32 - 1.0) as i32;
                let miny = s.iter().map(|q| q.y).fold(f32::MAX, f32::min).max(0.0) as i32;
                let maxy = s.iter().map(|q| q.y).fold(f32::MIN, f32::max).min(h as f32 - 1.0) as i32;
                if maxx < minx || maxy < miny {
                    return;
                }
                let area = (s[1].x - s[0].x) * (s[2].y - s[0].y) - (s[2].x - s[0].x) * (s[1].y - s[0].y);
                if area.abs() < 1e-6 || (area > 0.0 && !glass) {
                    return;
                }
                let c = [(col[0] * lam).min(1.0), (col[1] * lam).min(1.0), (col[2] * lam).min(1.0)];
                for y in miny..=maxy {
                    for x in minx..=maxx {
                        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
                        let w0 = ((s[1].x - px) * (s[2].y - py) - (s[2].x - px) * (s[1].y - py)) / area;
                        let w1 = ((s[2].x - px) * (s[0].y - py) - (s[0].x - px) * (s[2].y - py)) / area;
                        let w2 = 1.0 - w0 - w1;
                        if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                            continue;
                        }
                        let z = w0 * s[0].z + w1 * s[1].z + w2 * s[2].z;
                        let k = y as usize * w + x as usize;
                        if z < zb[k] {
                            let mut o = [(c[0].powf(0.4545) * 255.0), (c[1].powf(0.4545) * 255.0), (c[2].powf(0.4545) * 255.0)];
                            if glass {
                                let old = img.get_pixel(x as u32, y as u32).0;
                                for i in 0..3 {
                                    o[i] = old[i] as f32 * 0.8 + o[i] * 0.2;
                                }
                            } else {
                                zb[k] = z;
                            }
                            img.put_pixel(x as u32, y as u32, image::Rgb([o[0] as u8, o[1] as u8, o[2] as u8]));
                        }
                    }
                }
            };
            let r = 120.0f32;
            let step = 1.5f32;
            let n = (2.0 * r / step) as i32;
            for j in 0..n {
                for i in 0..n {
                    let x0 = target.x - r + i as f32 * step;
                    let z0 = target.z - r + j as f32 * step;
                    let q = |x: f32, z: f32| Vec3::new(x, lay.h(x, z), z);
                    let (a, b2, cc, d) = (q(x0, z0), q(x0 + step, z0), q(x0 + step, z0 + step), q(x0, z0 + step));
                    let nn = (d - a).cross(b2 - a).normalize();
                    let g = if a.y < 0.0 { [0.55, 0.5, 0.38] } else if a.y < 2.0 { [0.75, 0.68, 0.5] } else { [0.3, 0.45, 0.2] };
                    raster([a, d, cc], g, nn, false, &mut zb, &mut img);
                    raster([a, cc, b2], g, nn, false, &mut zb, &mut img);
                }
            }
            for (p, col, nn, g) in &tris {
                if !*g && (p[0] - target).length() < 300.0 {
                    raster(*p, *col, *nn, false, &mut zb, &mut img);
                }
            }
            if water {
                for j in 0..n {
                    for i in 0..n {
                        let x0 = target.x - r + i as f32 * step;
                        let z0 = target.z - r + j as f32 * step;
                        if lay.h(x0, z0) < 0.0 {
                            let wq = |x: f32, z: f32| Vec3::new(x, 0.0, z);
                            raster([wq(x0, z0), wq(x0, z0 + step), wq(x0 + step, z0 + step)], [0.1, 0.4, 0.5], Vec3::Y, true, &mut zb, &mut img);
                            raster([wq(x0, z0), wq(x0 + step, z0 + step), wq(x0 + step, z0)], [0.1, 0.4, 0.5], Vec3::Y, true, &mut zb, &mut img);
                        }
                    }
                }
            }
            for (p, col, nn, g) in &tris {
                if *g && (p[0] - target).length() < 300.0 {
                    raster(*p, *col, *nn, true, &mut zb, &mut img);
                }
            }
            img.save(format!("/tmp/marine_{name}.png")).unwrap();
        }
    }
}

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
use std::f32::consts::{FRAC_PI_2, PI, TAU};

use bevy_math::{Mat4, Quat, Vec2, Vec3};

use crate::layout::{Layout, Tunnel, EXT_X, EXT_Z};
use crate::mesh::{mat, Content, Instance, InstancedSet, Mesh, Paint, Rng};
use crate::noise::{fbm, lerp, smoothstep};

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

/// Flip a closed mesh's winding (from index `start`) so it faces outward.
fn orient_closed(m: &mut Mesh, start: usize) {
    let mut vol = 0.0;
    for t in m.indices[start..].chunks_exact(3) {
        let a = vpos(m, t[0]);
        let b = vpos(m, t[1]);
        let c = vpos(m, t[2]);
        vol += a.dot(b.cross(c));
    }
    if vol < 0.0 {
        for t in m.indices[start..].chunks_exact_mut(3) {
            t.swap(1, 2);
        }
    }
}

/// Two-sided thin lens-shaped fin from a planar outline.
fn fin(m: &mut Mesh, outline: &[Vec3], thick: f32, paint: &dyn Fn(Vec3) -> Paint) {
    let n = outline.len();
    let c = outline.iter().copied().sum::<Vec3>() / n as f32;
    let mut nn = Vec3::ZERO;
    for i in 0..n {
        let a = outline[i];
        let b = outline[(i + 1) % n];
        nn += (a - c).cross(b - c);
    }
    let nn = nn.normalize_or_zero();
    for sg in [1.0f32, -1.0] {
        let nrm = nn * sg;
        let cc = c + nrm * thick * 0.5;
        let ci = m.vertex(cc, nrm, Vec2::ZERO, &paint(cc));
        let ids: Vec<u32> = outline.iter().map(|&p| m.vertex(p, nrm, Vec2::new(p.z, p.y), &paint(p))).collect();
        for i in 0..n {
            let j = (i + 1) % n;
            let g = (outline[i] - cc).cross(outline[j] - cc);
            if g.dot(nrm) > 0.0 {
                m.tri(ci, ids[i], ids[j]);
            } else {
                m.tri(ci, ids[j], ids[i]);
            }
        }
    }
}

/// Body cross section for lofts (along local Z).
#[derive(Clone, Copy, Debug)]
struct Sec {
    z: f32,
    cx: f32,
    cy: f32,
    rx: f32,
    rt: f32,
    rb: f32,
}

const fn sec(z: f32, cy: f32, rx: f32, rt: f32, rb: f32) -> Sec {
    Sec { z, cx: 0.0, cy, rx, rt, rb }
}

/// Smooth closed loft; returns its own mesh with smooth normals.
fn loft(secs: &[Sec], segs: usize, paint: &dyn Fn(Vec3) -> Paint) -> Mesh {
    let mut m = Mesh::new();
    for s in secs {
        for k in 0..segs {
            let a = k as f32 / segs as f32 * TAU;
            let (sn, cs) = a.sin_cos();
            let y = s.cy + if sn > 0.0 { s.rt } else { s.rb } * sn;
            let p = Vec3::new(s.cx + s.rx * cs, y, s.z);
            m.vertex(p, Vec3::Y, Vec2::new(a * 0.2, s.z), &paint(p));
        }
    }
    for i in 0..secs.len() - 1 {
        for k in 0..segs {
            let a = (i * segs + k) as u32;
            let b = (i * segs + (k + 1) % segs) as u32;
            let c = ((i + 1) * segs + (k + 1) % segs) as u32;
            let d = ((i + 1) * segs + k) as u32;
            m.quad_idx(a, b, c, d);
        }
    }
    orient_closed(&mut m, 0);
    m.recompute_normals();
    m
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

    let mk = |name: &str, mesh: Mesh, inst: Vec<Instance>| InstancedSet { name: name.to_string(), mesh, instances: inst, casts_shadow: true };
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

fn coral_paint(seed: u64) -> Paint {
    pnt(mat::CORAL, [1.0, 1.0, 1.0]).aux((seed % 97) as f32 / 97.0)
}

#[allow(clippy::too_many_arguments)]
fn branch(m: &mut Mesh, rng: &mut Rng, base: Vec3, dir: Vec3, len: f32, r: f32, depth: u32, p: &Paint) {
    let tip = base + dir * len;
    let pb = p.ao(lerp(0.65, 1.0, (base.y / 0.8).clamp(0.0, 1.0)));
    rod(m, base, tip, r, r * 0.8, 4, false, &pb);
    if depth == 0 {
        let mut pt = *p;
        pt.color = [1.25, 1.2, 1.15, 1.0];
        rod(m, tip, tip + dir * r * 2.2, r * 0.8, 0.0, 3, false, &pt);
        return;
    }
    let n = if depth >= 2 && rng.f() < 0.3 { 3 } else { 2 };
    for _ in 0..n {
        let rnd = Vec3::new(rng.range(-1.0, 1.0), rng.range(-0.2, 0.6), rng.range(-1.0, 1.0));
        let nd = (dir + rnd * 0.6 + Vec3::Y * 0.25).normalize();
        let nl = len * rng.range(0.65, 0.85);
        branch(m, rng, tip - dir * r, nd, nl, r * 0.75, depth - 1, p);
    }
}

fn coral_staghorn(seed: u64) -> Mesh {
    let mut m = Mesh::new();
    let mut rng = Rng::new(seed);
    let p = coral_paint(seed);
    let trunks = 4 + (rng.next_u64() % 3) as usize;
    for _ in 0..trunks {
        let a = rng.range(0.0, TAU);
        let tilt = rng.range(0.15, 0.7);
        let dir = Vec3::new(a.cos() * tilt.sin(), tilt.cos(), a.sin() * tilt.sin());
        let l = rng.range(0.22, 0.38);
        branch(&mut m, &mut rng, Vec3::new(a.cos() * 0.06, -0.05, a.sin() * 0.06), dir, l, 0.045, 2, &p);
    }
    m
}

fn coral_finger(seed: u64) -> Mesh {
    let mut m = Mesh::new();
    let mut rng = Rng::new(seed);
    let p = coral_paint(seed);
    for _ in 0..(6 + rng.next_u64() % 4) {
        let a = rng.range(0.0, TAU);
        let rr = rng.range(0.0, 0.3);
        let b = Vec3::new(a.cos() * rr, -0.05, a.sin() * rr);
        let h = rng.range(0.35, 0.8);
        let tip = b + Vec3::new(rng.range(-0.08, 0.08), h, rng.range(-0.08, 0.08));
        let r = rng.range(0.05, 0.08);
        rod(&mut m, b, tip, r, r * 0.85, 6, false, &p.ao(0.75));
        rod(&mut m, tip, tip + (tip - b).normalize() * r, r * 0.85, 0.0, 6, false, &p);
    }
    m
}

fn coral_brain(seed: u64) -> Mesh {
    let mut m = Mesh::new();
    let ph = (seed % 13) as f32;
    let (nu, nv) = (18usize, 7usize);
    let p0 = coral_paint(seed);
    for j in 0..=nv {
        let el = j as f32 / nv as f32 * FRAC_PI_2;
        for i in 0..nu {
            let th = i as f32 / nu as f32 * TAU;
            let g = (th * 7.0 + (el * 9.0 + ph).sin() * 2.0 + ph).sin();
            let r = 1.0 + 0.045 * g;
            let p = Vec3::new(el.cos() * th.cos() * r, el.sin() * r * 0.72 - 0.1, el.cos() * th.sin() * r);
            let mut pp = p0;
            let s = 0.85 + 0.15 * g;
            pp.color = [s, s, s * 0.95, 1.0];
            pp.ao = lerp(0.6, 1.0, el / FRAC_PI_2);
            m.vertex(p, Vec3::Y, Vec2::new(th, el), &pp);
        }
    }
    for j in 0..nv {
        for i in 0..nu {
            let a = (j * nu + i) as u32;
            let b = (j * nu + (i + 1) % nu) as u32;
            let c = ((j + 1) * nu + (i + 1) % nu) as u32;
            let d = ((j + 1) * nu + i) as u32;
            let n = (vpos(&m, a) + vpos(&m, c)).normalize_or_zero() + Vec3::Y * 0.01;
            quad_oriented(&mut m, a, b, c, d, n);
        }
    }
    m.recompute_normals();
    m
}

fn coral_table(seed: u64) -> Mesh {
    let mut m = Mesh::new();
    let p = coral_paint(seed);
    let prof = Strip::poly(
        vec![Vec2::new(0.16, -0.05), Vec2::new(0.12, 0.38), Vec2::new(0.3, 0.47), Vec2::new(1.05, 0.52), Vec2::new(1.15, 0.6), Vec2::new(1.08, 0.62), Vec2::new(0.6, 0.58), Vec2::new(0.0, 0.6)],
        p,
    );
    let mut prof = prof;
    prof.ao = vec![0.5, 0.55, 0.6, 0.9, 1.0, 1.0, 1.0, 1.0];
    vlathe(&mut m, Vec3::ZERO, 18, &[prof], None);
    // wobble the plate
    let ph = (seed % 7) as f32;
    for v in &mut m.vertices {
        let a = v.pos[2].atan2(v.pos[0]);
        let r = (v.pos[0] * v.pos[0] + v.pos[2] * v.pos[2]).sqrt();
        v.pos[1] += 0.06 * r * (3.0 * a + ph).sin();
    }
    m.recompute_normals();
    m
}

fn sponge_barrel(seed: u64) -> Mesh {
    let mut m = Mesh::new();
    let p = coral_paint(seed + 5);
    let mut prof = Strip::poly(
        vec![Vec2::new(0.33, -0.05), Vec2::new(0.44, 0.35), Vec2::new(0.42, 0.75), Vec2::new(0.36, 0.95), Vec2::new(0.31, 0.95), Vec2::new(0.3, 0.6), Vec2::new(0.22, 0.32), Vec2::new(0.0, 0.3)],
        p,
    );
    prof.ao = vec![0.6, 0.85, 1.0, 1.0, 0.9, 0.5, 0.3, 0.25];
    vlathe(&mut m, Vec3::ZERO, 14, &[prof], None);
    m.recompute_normals();
    m
}

fn sponge_tubes(seed: u64) -> Mesh {
    let mut m = Mesh::new();
    let mut rng = Rng::new(seed);
    let p = coral_paint(seed + 9);
    for _ in 0..4 {
        let a = rng.range(0.0, TAU);
        let rr = rng.range(0.05, 0.22);
        let h = rng.range(0.4, 1.0);
        let r = rng.range(0.07, 0.11);
        let base = Vec3::new(a.cos() * rr, 0.0, a.sin() * rr);
        let mut prof = Strip::poly(vec![Vec2::new(r * 0.9, -0.05), Vec2::new(r, h * 0.5), Vec2::new(r * 1.1, h), Vec2::new(r * 0.75, h), Vec2::new(r * 0.6, h * 0.7), Vec2::new(0.0, h * 0.7)], p);
        prof.ao = vec![0.6, 0.9, 1.0, 0.8, 0.35, 0.25];
        vlathe(&mut m, base, 9, &[prof], None);
    }
    m.recompute_normals();
    m
}

fn sea_fan(seed: u64) -> Mesh {
    let mut m = Mesh::new();
    let p = coral_paint(seed + 3);
    let (na, nr) = (9usize, 4usize);
    let ph = (seed % 5) as f32;
    for sg in [1.0f32, -1.0] {
        let base = m.vertices.len() as u32;
        for j in 0..=nr {
            let rho = 0.08 + 0.92 * j as f32 / nr as f32;
            for i in 0..=na {
                let a = (-70.0 + 140.0 * i as f32 / na as f32).to_radians();
                let x = a.sin() * rho;
                let y = a.cos() * rho * 1.1 + 0.05;
                let z = 0.06 * (x * 5.0 + ph).sin() * rho + sg * 0.006;
                let mut pp = p.wind(rho * 0.5);
                pp.ao = lerp(0.7, 1.0, rho);
                m.vertex(Vec3::new(x, y, z), Vec3::Z * sg, Vec2::new(x, y), &pp);
            }
        }
        for j in 0..nr {
            for i in 0..na {
                let a = base + (j * (na + 1) + i) as u32;
                let b = a + 1;
                let d = a + (na + 1) as u32;
                let c = d + 1;
                quad_oriented(&mut m, a, b, c, d, Vec3::Z * sg);
            }
        }
    }
    rod(&mut m, Vec3::new(0.0, -0.05, 0.0), Vec3::new(0.0, 0.15, 0.0), 0.03, 0.02, 5, false, &p.ao(0.7));
    m
}

fn anemone(seed: u64) -> Mesh {
    let mut m = Mesh::new();
    let mut rng = Rng::new(seed);
    let p = coral_paint(seed + 11);
    let col = Strip::poly(vec![Vec2::new(0.13, -0.03), Vec2::new(0.12, 0.12), Vec2::new(0.14, 0.16), Vec2::new(0.0, 0.17)], p.ao(0.8));
    vlathe(&mut m, Vec3::ZERO, 10, &[col], None);
    let mut tp = p;
    tp.color = [1.2, 1.15, 1.1, 1.0];
    for i in 0..16 {
        let a = i as f32 / 16.0 * TAU + rng.range(-0.1, 0.1);
        let rr = if i % 2 == 0 { 0.11 } else { 0.06 };
        let b = Vec3::new(a.cos() * rr, 0.16, a.sin() * rr);
        let d = Vec3::new(a.cos() * rng.range(0.4, 0.9), 1.0, a.sin() * rng.range(0.4, 0.9)).normalize();
        let l = rng.range(0.12, 0.2);
        let mid = b + d * l * 0.5;
        let tip = b + (d + Vec3::new(a.cos(), -0.3, a.sin()) * 0.5).normalize() * l;
        rod(&mut m, b, mid, 0.014, 0.011, 3, false, &tp.wind(0.5));
        rod(&mut m, mid, tip, 0.011, 0.0, 3, false, &tp.wind(1.0));
    }
    m
}

fn starfish(seed: u64) -> Mesh {
    let mut m = Mesh::new();
    let p = coral_paint(seed + 17);
    let mut outline = Vec::new();
    for i in 0..10 {
        let a = i as f32 / 10.0 * TAU;
        let r = if i % 2 == 0 { 1.0 } else { 0.38 };
        outline.push(Vec3::new(a.cos() * r, 0.02, a.sin() * r));
    }
    let top = Vec3::new(0.0, 0.16, 0.0);
    let bot = Vec3::new(0.0, 0.0, 0.0);
    let ti = m.vertex(top, Vec3::Y, Vec2::ZERO, &p);
    let bi = m.vertex(bot, -Vec3::Y, Vec2::ZERO, &p.ao(0.4));
    let ids: Vec<u32> = outline.iter().map(|q| m.vertex(*q, Vec3::new(q.x, 0.4, q.z).normalize(), Vec2::new(q.x, q.z), &p)).collect();
    for i in 0..10 {
        let j = (i + 1) % 10;
        m.tri(ti, ids[j], ids[i]);
        m.tri(bi, ids[i], ids[j]);
    }
    orient_closed(&mut m, 0);
    m.recompute_normals();
    m
}

fn shell_mesh(seed: u64) -> Mesh {
    let mut m = Mesh::new();
    let p = coral_paint(seed + 23);
    let prof = Strip::poly(vec![Vec2::new(0.0, 0.0), Vec2::new(0.45, 0.06), Vec2::new(0.5, 0.3), Vec2::new(0.3, 0.6), Vec2::new(0.12, 0.85), Vec2::new(0.0, 1.0)], p);
    vlathe(&mut m, Vec3::ZERO, 8, &[prof], None);
    // lay it on its side with a twist
    let xf = Mat4::from_rotation_z(1.3);
    let mut out = Mesh::new();
    out.append(&m, xf);
    out.recompute_normals();
    out
}

fn rock_mesh(seed: u64, flat: f32) -> Mesh {
    let (verts, tris) = icosphere(2);
    let mut m = Mesh::new();
    let s = (seed % 31) as f32 * 3.7;
    let pp = pnt(mat::ROCK, [0.5, 0.47, 0.42]);
    for v in &verts {
        let n = fbm(Vec2::new(v.x * 1.7 + s, v.z * 1.7 + v.y * 1.3), 3, seed as u32) * 0.22;
        let mut p = *v * (1.0 + n);
        p.y = p.y * flat + 0.25 * flat;
        let mut pa = pp;
        pa.ao = lerp(0.45, 1.0, smoothstep(-0.6, 0.4, v.y));
        m.vertex(p, *v, Vec2::new(p.x + p.z, p.y), &pa);
    }
    for t in &tris {
        m.tri(t[0], t[1], t[2]);
    }
    orient_closed(&mut m, 0);
    m.recompute_normals();
    m
}

/// Giant kelp, 1 m tall (instances scale it to 3-9 m): a slender wavy stipe
/// with long ribbon blades alternating up its length, each blade bent in two
/// segments so it hangs out and lifts at the tip, and small gas floats.
fn kelp_mesh(seed: u64) -> Mesh {
    let mut m = Mesh::new();
    let mut rng = Rng::new(seed);
    let stipe = pnt(mat::CORAL, [0.30, 0.26, 0.08]).aux(0.9);
    let blade = pnt(mat::CORAL, [0.55, 0.52, 0.13]).aux(0.9);
    let n = 22;
    let pts: Vec<Vec3> = (0..=n)
        .map(|i| {
            let y = i as f32 / n as f32;
            Vec3::new(0.035 * (y * 7.0 + seed as f32).sin() * y, y, 0.03 * (y * 4.3 + 1.0).cos() * y)
        })
        .collect();
    for i in 0..n {
        rod(&mut m, pts[i], pts[i + 1], 0.006, 0.005, 3, false, &stipe.wind(i as f32 / n as f32));
    }
    for i in 2..=n {
        let b = pts[i];
        let wv = i as f32 / n as f32;
        let a = i as f32 * 2.6 + rng.range(-0.4, 0.4);
        let d = Vec3::new(a.cos(), 0.0, a.sin());
        let side = Vec3::new(-d.z, 0.0, d.x);
        let l = rng.range(0.15, 0.24) * (1.0 - 0.4 * wv);
        let wid = rng.range(0.011, 0.016);
        // ribbon blade: rises a little, droops, lifts again at the tip, with a twist
        let rows: Vec<(Vec3, f32)> = (0..5)
            .map(|r| {
                let t = r as f32 / 4.0;
                let c = b + d * l * t + Vec3::Y * (0.05 * t - 0.09 * t * t + 0.07 * t * t * t) + side * (0.02 * (t * 3.0).sin());
                (c, wid * [0.45, 1.0, 1.0, 0.8, 0.3][r])
            })
            .collect();
        let nn = Vec3::Y * 0.7 + d.cross(side).normalize() * 0.0 + side.cross(d).normalize() * 0.0 + Vec3::Y * 0.3;
        let nn = nn.normalize();
        let base = m.vertices.len() as u32;
        for (ri, (c, w)) in rows.iter().enumerate() {
            let ww = (wv + 0.03 * ri as f32).min(1.0);
            m.vertex(*c - side * *w, nn, Vec2::new(0.0, ri as f32 * 0.25), &blade.wind(ww));
            m.vertex(*c + side * *w, nn, Vec2::new(1.0, ri as f32 * 0.25), &blade.wind(ww));
        }
        for r in 0..4u32 {
            let (p0, p1, p2, p3) = (base + r * 2, base + r * 2 + 1, base + r * 2 + 3, base + r * 2 + 2);
            // single-sided: the object pass draws both faces and flips the normal
            quad_oriented(&mut m, p0, p1, p2, p3, nn);
        }
        if i % 3 == 0 {
            rod(&mut m, b + d * 0.004, b + d * 0.016 + Vec3::Y * 0.004, 0.004, 0.005, 3, true, &stipe.wind(wv));
        }
    }
    m
}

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
    while n < 60 && tries < 20000 {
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

fn build_reef(c: &mut Content, lay: &Layout, site: &Site) -> Vec<Patch> {
    let mut rng = Rng::new(4242);
    let patches = reef_patches(lay, site, &mut rng);
    // prototypes: (name, mesh, scale range, weight, palette idx subset, sink)
    struct Proto {
        name: &'static str,
        mesh: Mesh,
        smin: f32,
        smax: f32,
        weight: f32,
        cols: &'static [usize],
        shadow: bool,
        squash: bool,
    }
    let protos = vec![
        Proto { name: "reef_staghorn_a", mesh: coral_staghorn(11), smin: 0.8, smax: 1.6, weight: 0.6, cols: &[0, 2, 3, 6, 7], shadow: true, squash: false },
        Proto { name: "reef_staghorn_b", mesh: coral_staghorn(29), smin: 0.8, smax: 1.7, weight: 0.7, cols: &[1, 4, 2, 7], shadow: true, squash: false },
        Proto { name: "reef_finger", mesh: coral_finger(5), smin: 0.7, smax: 1.4, weight: 0.8, cols: &[3, 0, 6, 8], shadow: true, squash: false },
        Proto { name: "reef_brain", mesh: coral_brain(3), smin: 0.35, smax: 1.1, weight: 1.0, cols: &[3, 8, 4, 0, 7], shadow: true, squash: true },
        Proto { name: "reef_table", mesh: coral_table(9), smin: 0.6, smax: 1.5, weight: 0.5, cols: &[7, 8, 1, 4], shadow: true, squash: true },
        Proto { name: "reef_sponge_barrel", mesh: sponge_barrel(2), smin: 0.5, smax: 1.3, weight: 0.5, cols: &[0, 5, 8, 1], shadow: true, squash: false },
        Proto { name: "reef_sponge_tubes", mesh: sponge_tubes(4), smin: 0.7, smax: 1.4, weight: 0.5, cols: &[1, 6, 3, 2], shadow: true, squash: false },
        Proto { name: "reef_fan", mesh: sea_fan(7), smin: 0.6, smax: 1.5, weight: 0.6, cols: &[1, 6, 5, 3], shadow: true, squash: false },
        Proto { name: "reef_anemone", mesh: anemone(13), smin: 0.8, smax: 1.6, weight: 0.45, cols: &[2, 4, 6, 3], shadow: false, squash: false },
        Proto { name: "reef_starfish", mesh: starfish(1), smin: 0.10, smax: 0.2, weight: 0.3, cols: &[0, 5, 1, 3], shadow: false, squash: false },
        Proto { name: "reef_shell", mesh: shell_mesh(2), smin: 0.08, smax: 0.18, weight: 0.4, cols: &[7, 2, 8], shadow: false, squash: false },
        Proto { name: "reef_rubble", mesh: rock_mesh(7, 0.55), smin: 0.15, smax: 0.5, weight: 0.9, cols: &[7, 8], shadow: true, squash: true },
        Proto { name: "reef_rock", mesh: rock_mesh(19, 0.7), smin: 0.8, smax: 2.6, weight: 0.35, cols: &[7, 8], shadow: true, squash: true },
        Proto { name: "reef_kelp", mesh: kelp_mesh(3), smin: 3.0, smax: 7.5, weight: 0.8, cols: &[8], shadow: true, squash: false },
    ];
    let total: f32 = protos.iter().map(|p| p.weight).sum();
    let mut inst: Vec<Vec<Instance>> = vec![Vec::new(); protos.len()];
    for pa in &patches {
        let n = (pa.r * pa.r * 0.30 * pa.dense) as usize + 4;
        // each patch favours a few species
        let fav = (rng.next_u64() % protos.len() as u64) as usize;
        for _ in 0..n {
            let a = rng.range(0.0, TAU);
            let rr = pa.r * rng.f().sqrt();
            let p = pa.c + Vec2::new(a.cos(), a.sin()) * rr;
            if p.x.abs() > EXT_X - 2.0 || p.y.abs() > EXT_Z - 2.0 {
                continue;
            }
            let h = lay.h(p.x, p.y);
            if !(-15.5..=-2.8).contains(&h) {
                continue;
            }
            if site.blocked(p, 0.0) {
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
            // kelp only in deeper sand, rocks stay small near the tube
            let s = rng.range(pr.smin, pr.smax);
            if pr.name == "reef_rock" && site.blocked(p, s + 1.0) {
                continue;
            }
            let mut it = Instance::new(Vec3::new(p.x, h - 0.04 * s, p.y), rng.range(0.0, TAU), s);
            if pr.squash {
                it.scale = Vec3::new(s * rng.range(0.8, 1.25), s * rng.range(0.6, 1.0), s * rng.range(0.8, 1.25));
            }
            it.tilt = Vec2::new(rng.range(-0.12, 0.12), rng.range(-0.12, 0.12));
            let col = CORAL_COLS[*rng.pick(pr.cols)];
            it.tint = jitter(&mut rng, col, 0.18);
            if pr.name == "reef_rubble" || pr.name == "reef_rock" {
                let g = rng.range(0.75, 1.15);
                it.tint = [g, g * 0.97, g * 0.92];
            }
            if pr.name == "reef_kelp" {
                it.tint = jitter(&mut rng, [1.0, 1.0, 1.0], 0.15);
                it.tilt = Vec2::ZERO;
                // tops stay well under the surface
                it.scale.y = s.min(-h - 1.5).max(1.0);
            }
            it.phase = rng.range(0.0, TAU);
            inst[ti].push(it);
        }
    }
    // dressing that frames the inside-tunnel shot and the dome shot: kelp
    // groves and big mossy boulders on both sides of the glass
    let kelp_i = protos.iter().position(|p| p.name == "reef_kelp").unwrap();
    let rock_i = protos.iter().position(|p| p.name == "reef_rock").unwrap();
    let mut spots: Vec<(Vec2, f32, usize)> = Vec::new();
    let s09 = site.ring.s_of_t(VIEW_TUNNEL_T);
    for _ in 0..70 {
        let f = site.ring.frame(s09 - rng.range(-4.0, 70.0));
        let side = if rng.f() < 0.5 { -1.0 } else { 1.0 };
        let p = f.p + f.s * side * rng.range(5.0, 17.0);
        spots.push((Vec2::new(p.x, p.z), rng.range(4.5, 8.5), kelp_i));
    }
    for _ in 0..14 {
        let f = site.ring.frame(s09 - rng.range(2.0, 60.0));
        let side = if rng.f() < 0.5 { -1.0 } else { 1.0 };
        let p = f.p + f.s * side * rng.range(6.5, 15.0);
        spots.push((Vec2::new(p.x, p.z), rng.range(1.4, 3.2), rock_i));
    }
    if let Some(d) = site.domes.first() {
        let dc = Vec2::new(d.x, d.z);
        let out = (dc - site.ring.tn.center).normalize();
        let lat = Vec2::new(-out.y, out.x);
        for _ in 0..40 {
            let p = dc + out * rng.range(17.0, 30.0) + lat * rng.range(-24.0, 24.0);
            spots.push((p, rng.range(4.5, 8.0), kelp_i));
        }
        for _ in 0..8 {
            let p = dc + out * rng.range(17.0, 28.0) + lat * rng.range(-20.0, 20.0);
            spots.push((p, rng.range(1.2, 2.6), rock_i));
        }
    }
    for (p, sc, ti) in spots {
        let h = lay.h(p.x, p.y);
        if !(-15.5..=-2.8).contains(&h) || site.blocked(p, if ti == rock_i { sc + 1.0 } else { 1.0 }) {
            continue;
        }
        let mut it = Instance::new(Vec3::new(p.x, h - 0.04 * sc.min(5.0), p.y), rng.range(0.0, TAU), sc);
        if ti == rock_i {
            it.scale = Vec3::new(sc * rng.range(0.9, 1.3), sc * rng.range(0.6, 0.95), sc * rng.range(0.9, 1.3));
            it.tilt = Vec2::new(rng.range(-0.15, 0.15), rng.range(-0.15, 0.15));
            it.tint = jitter(&mut rng, [0.62, 0.72, 0.50], 0.12);
        } else {
            it.scale.y = sc.min(-h - 0.6);
            it.tint = jitter(&mut rng, [1.0, 1.0, 1.0], 0.15);
        }
        it.phase = rng.range(0.0, TAU);
        inst[ti].push(it);
    }
    for (pr, v) in protos.into_iter().zip(inst) {
        c.instanced.push(InstancedSet { name: pr.name.to_string(), mesh: pr.mesh, instances: v, casts_shadow: pr.shadow });
    }
    patches
}

// ----------------------------------------------------------------------------
// Fish, sharks, rays
// ----------------------------------------------------------------------------

/// Streamlined fish, 1 m long along +Z (nose at +0.5). kind: 0 sardine, 1 snapper, 2 tang.
fn fish_mesh(kind: u32) -> Mesh {
    let (hf, wf) = [(1.0f32, 1.0f32), (1.4, 1.0), (2.4, 0.55)][kind as usize % 3];
    let zs = [0.5f32, 0.45, 0.33, 0.15, -0.05, -0.22, -0.33, -0.38];
    let rx = [0.0f32, 0.045, 0.075, 0.085, 0.075, 0.045, 0.022, 0.0];
    let ry = [0.0f32, 0.05, 0.09, 0.105, 0.09, 0.055, 0.028, 0.0];
    let secs: Vec<Sec> = (0..zs.len()).map(|i| sec(zs[i], 0.0, rx[i] * wf, ry[i] * hf, ry[i] * hf * 0.9)).collect();
    let paint = |p: Vec3| pnt(mat::SKIN, [0.85, 0.88, 0.9]).aux(0.6).wind(((0.5 - p.z) / 1.05).clamp(0.0, 1.0));
    let mut m = loft(&secs, 8, &paint);
    let tail = |y: f32| 0.2 * hf.sqrt() * y;
    for sg in [1.0f32, -1.0] {
        fin(&mut m, &[Vec3::new(0.0, 0.0, -0.33), Vec3::new(0.0, tail(sg), -0.56), Vec3::new(0.0, tail(sg) * 0.35, -0.47)], 0.0, &paint);
    }
    fin(&mut m, &[Vec3::new(0.0, ry[3] * hf * 0.9, 0.2), Vec3::new(0.0, ry[3] * hf * 1.6, 0.02), Vec3::new(0.0, ry[4] * hf * 0.9, -0.12)], 0.0, &paint);
    m
}

fn shark_mesh() -> Mesh {
    let top = [0.30f32, 0.36, 0.42];
    let belly = [0.82f32, 0.83, 0.82];
    let wind = |z: f32| ((1.66 - z) / 3.6).clamp(0.0, 1.0);
    let paint = |p: Vec3| pnt(mat::SKIN, top).aux(0.6).wind(wind(p.z));
    let secs = [
        sec(1.66, 0.0, 0.02, 0.02, 0.02),
        sec(1.55, 0.0, 0.10, 0.08, 0.07),
        sec(1.35, 0.0, 0.17, 0.15, 0.13),
        sec(1.0, 0.01, 0.24, 0.22, 0.19),
        sec(0.55, 0.02, 0.27, 0.26, 0.22),
        sec(0.05, 0.03, 0.24, 0.25, 0.19),
        sec(-0.45, 0.04, 0.16, 0.18, 0.13),
        sec(-0.9, 0.05, 0.09, 0.11, 0.07),
        sec(-1.22, 0.06, 0.05, 0.065, 0.045),
        sec(-1.42, 0.07, 0.035, 0.05, 0.03),
        sec(-1.48, 0.07, 0.0, 0.0, 0.0),
    ];
    let mut m = loft(&secs, 14, &paint);
    // countershading baked into the colour
    for v in &mut m.vertices {
        let t = smoothstep(-0.35, 0.25, v.normal[1]);
        for i in 0..3 {
            v.color[i] = lerp(belly[i], top[i], t);
        }
    }
    // cephalofoil (hammer)
    let hsecs: Vec<Sec> = (0..=12)
        .map(|i| {
            let x = -0.53 + 1.06 * i as f32 / 12.0;
            let q = (x / 0.53).abs();
            let edge = if i == 0 || i == 12 { 0.0 } else { 1.0 };
            let chord = 0.12 * (1.0 - 0.5 * q * q) * edge;
            let th = 0.04 * (1.0 - 0.35 * q * q) * edge;
            Sec { z: x, cx: -(1.58 - 0.10 * q * q), cy: 0.02, rx: chord, rt: th, rb: th * 0.8 }
        })
        .collect();
    let hp = |_p: Vec3| pnt(mat::SKIN, top).aux(0.6);
    let head = loft(&hsecs, 10, &hp);
    let mut head2 = Mesh::new();
    head2.append(&head, Mat4::from_rotation_y(FRAC_PI_2));
    for v in &mut head2.vertices {
        let t = smoothstep(-0.4, 0.3, v.normal[1]);
        for i in 0..3 {
            v.color[i] = lerp(belly[i], top[i], t);
        }
    }
    m.append(&head2, Mat4::IDENTITY);
    for sx in [-1.0f32, 1.0] {
        let e = Vec3::new(sx * 0.5, 0.025, 1.49);
        rod(&mut m, e - Vec3::X * sx * 0.02, e + Vec3::X * sx * 0.035, 0.022, 0.022, 6, true, &pnt(mat::SKIN, [0.02, 0.02, 0.02]));
    }
    let fp = |p: Vec3| pnt(mat::SKIN, top).aux(0.6).wind(wind(p.z));
    let v = Vec3::new;
    fin(&mut m, &[v(0.0, 0.24, 0.62), v(0.0, 0.5, 0.45), v(0.0, 0.82, 0.18), v(0.0, 0.74, 0.10), v(0.0, 0.42, 0.12), v(0.0, 0.22, -0.02)], 0.035, &fp);
    fin(&mut m, &[v(0.0, 0.13, -0.75), v(0.0, 0.3, -0.85), v(0.0, 0.27, -0.92), v(0.0, 0.11, -0.95)], 0.02, &fp);
    fin(&mut m, &[v(0.0, -0.1, -0.8), v(0.0, -0.22, -0.92), v(0.0, -0.08, -0.98)], 0.02, &fp);
    fin(&mut m, &[v(0.0, 0.08, -1.30), v(0.0, 0.3, -1.5), v(0.0, 0.72, -1.90), v(0.0, 0.62, -1.93), v(0.0, 0.22, -1.62), v(0.0, 0.05, -1.52)], 0.025, &fp);
    fin(&mut m, &[v(0.0, 0.03, -1.40), v(0.0, -0.05, -1.56), v(0.0, -0.32, -1.68), v(0.0, -0.3, -1.6), v(0.0, -0.05, -1.43)], 0.02, &fp);
    for sx in [-1.0f32, 1.0] {
        fin(&mut m, &[v(0.2 * sx, -0.12, 1.0), v(0.55 * sx, -0.28, 0.75), v(0.85 * sx, -0.40, 0.45), v(0.78 * sx, -0.40, 0.38), v(0.45 * sx, -0.27, 0.50), v(0.2 * sx, -0.12, 0.68)], 0.03, &fp);
        fin(&mut m, &[v(0.1 * sx, -0.14, -0.3), v(0.25 * sx, -0.25, -0.45), v(0.1 * sx, -0.14, -0.52)], 0.015, &fp);
    }
    m
}

fn ray_mesh() -> Mesh {
    let mut m = Mesh::new();
    let (nz, nx) = (12usize, 14usize);
    let top_c = [0.07f32, 0.08, 0.1];
    let bot_c = [0.85f32, 0.85, 0.85];
    let wmax = 1.25;
    for (sg, col) in [(1.0f32, top_c), (-1.0, bot_c)] {
        let base = m.vertices.len() as u32;
        for j in 0..=nz {
            let u = j as f32 / nz as f32;
            let z = 0.75 - 1.3 * u;
            let w = 0.12 + (wmax - 0.12) * (PI * u.powf(0.75)).sin().max(0.0).powf(0.9);
            let w = if j == nz { 0.02 } else { w };
            for i in 0..=nx {
                let xn = -1.0 + 2.0 * i as f32 / nx as f32;
                let x = xn * w;
                let zz = z - 0.38 * (x.abs() / wmax).powf(1.6);
                let t = 0.11 * (1.0 - xn * xn) * (1.0 - u).powf(0.3).max(0.05);
                let y = if sg > 0.0 { t } else { -0.5 * t };
                let p = pnt(mat::SKIN, col).aux(0.3).wind((x.abs() / wmax).clamp(0.0, 1.0));
                m.vertex(Vec3::new(x, y, zz), Vec3::Y * sg, Vec2::new(x, zz), &p);
            }
        }
        for j in 0..nz {
            for i in 0..nx {
                let a = base + (j * (nx + 1) + i) as u32;
                let b = a + 1;
                let d = a + (nx + 1) as u32;
                let c = d + 1;
                quad_oriented(&mut m, a, b, c, d, Vec3::Y * sg);
            }
        }
    }
    m.recompute_normals();
    // head lobes and tail
    let lp = pnt(mat::SKIN, top_c).aux(0.3);
    for sx in [-1.0f32, 1.0] {
        rod(&mut m, Vec3::new(sx * 0.09, 0.02, 0.72), Vec3::new(sx * 0.11, 0.0, 0.86), 0.035, 0.015, 5, false, &lp);
    }
    rod(&mut m, Vec3::new(0.0, 0.0, -0.5), Vec3::new(0.0, 0.03, -2.3), 0.03, 0.004, 4, false, &lp.wind(1.0));
    m
}

#[allow(clippy::too_many_arguments)]
fn school(out: &mut Vec<Instance>, lay: &Layout, site: &Site, rng: &mut Rng, ctr: Vec3, n: usize, size: f32, ring_r: f32, tube_r: f32, ball: bool) {
    let dir = if rng.f() < 0.5 { 1.0 } else { -1.0 };
    let mut tries = 0;
    let start = out.len();
    while out.len() - start < n && tries < n * 6 {
        tries += 1;
        let th = rng.range(0.0, TAU);
        let (pos, fwd) = if ball {
            let u = rng.range(-1.0, 1.0);
            let ph = rng.range(0.0, TAU);
            let rr = tube_r * rng.f().cbrt();
            let q = Vec3::new((1.0 - u * u).sqrt() * ph.cos(), u * 0.7, (1.0 - u * u).sqrt() * ph.sin()) * rr;
            let f = Vec3::new(-q.z, 0.0, q.x).normalize_or_zero() * dir;
            (ctr + q, if f.length_squared() < 0.5 { Vec3::Z } else { f })
        } else {
            let ph = rng.range(0.0, TAU);
            let rr = tube_r * rng.f().sqrt();
            let rad = ring_r + rr * ph.cos();
            let q = Vec3::new(th.cos() * rad, rr * ph.sin() * 0.7, th.sin() * rad);
            (ctr + q, Vec3::new(-th.sin(), 0.0, th.cos()) * dir)
        };
        let p2 = Vec2::new(pos.x, pos.z);
        let h = lay.h(pos.x, pos.z);
        if pos.y > -0.8 || pos.y < h + 0.6 {
            continue;
        }
        // keep out of the tube / domes / hub volumes
        if site.ring.dist_h(p2) < site.ring.tn.radius + 0.8 && pos.y < site.axis_y + site.ring.tn.radius + 0.8 {
            continue;
        }
        if site.domes.iter().any(|d| (pos - Vec3::new(d.x, site.deck_y - 0.2, d.z)).length() < site.dome_r + 0.8) {
            continue;
        }
        if p2.distance(site.hub) < HUB_R + 1.0 {
            continue;
        }
        let mut it = Instance::new(pos, yaw_of(fwd) + rng.range(-0.15, 0.15), size * rng.range(0.85, 1.15));
        it.tilt = Vec2::new(rng.range(-0.12, 0.12), rng.range(-0.08, 0.08));
        it.phase = th * 3.0 + rng.range(0.0, 1.0);
        out.push(it);
    }
}

fn build_life(c: &mut Content, lay: &Layout, site: &Site, patches: &[Patch]) {
    let mut rng = Rng::new(777);
    let ring = &site.ring;
    let ax = site.axis_y;
    let mk = |name: &str, mesh: Mesh, inst: Vec<Instance>, sh: bool| InstancedSet { name: name.to_string(), mesh, instances: inst, casts_shadow: sh };
    // schools: (kind, tint)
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
    let kinds = [(0u32, [0.8f32, 0.85, 0.9]), (0, [0.55, 0.7, 0.95]), (1, [0.95, 0.8, 0.4]), (0, [0.75, 0.8, 0.85]), (1, [0.6, 0.65, 0.75]), (0, [0.9, 0.92, 0.95])];
    for (i, sp) in spots.iter().enumerate() {
        let (kind, tint) = kinds[i % kinds.len()];
        let n = 150 + (rng.next_u64() % 250) as usize;
        let size = if kind == 0 { rng.range(0.18, 0.28) } else { rng.range(0.3, 0.45) };
        let mut v = Vec::new();
        let ball = i % 3 == 2;
        let mut ctr = *sp;
        // keep the swirl above the sea floor
        let h = lay.h(ctr.x, ctr.z);
        ctr.y = ctr.y.min(-2.5).max(h + 3.5);
        let (rr, tr) = (rng.range(3.0, 6.0), rng.range(1.2, 2.2));
        school(&mut v, lay, site, &mut rng, ctr, n, size, rr, tr, ball);
        for it in &mut v {
            it.tint = jitter(&mut rng, tint, 0.06);
        }
        // a spot in water too shallow for a school (after the lagoon was made
        // shallower so the tunnel reads from above) simply gets no school
        if !v.is_empty() {
            c.instanced.push(mk(&format!("fish_school_{i}"), fish_mesh(kind), v, false));
        }
    }
    // reef fish near the coral patches
    let mut reef: [Vec<Instance>; 2] = [Vec::new(), Vec::new()];
    let reef_cols = [[0.95f32, 0.8, 0.1], [0.15, 0.35, 0.95], [0.95, 0.45, 0.1], [0.9, 0.9, 0.9], [0.3, 0.8, 0.7], [0.9, 0.3, 0.55]];
    for pa in patches.iter().filter(|p| p.dense >= 1.0) {
        let n = (rng.next_u64() % 4) as usize;
        for _ in 0..n {
            let a = rng.range(0.0, TAU);
            let p = pa.c + Vec2::new(a.cos(), a.sin()) * rng.range(0.0, pa.r);
            let h = lay.h(p.x, p.y);
            if !(-15.5..=-2.5).contains(&h) || site.blocked(p, 0.0) {
                continue;
            }
            let y = (h + rng.range(0.4, 2.2)).min(-0.8);
            let kind = (rng.next_u64() % 2) as usize;
            let mut it = Instance::new(Vec3::new(p.x, y, p.y), rng.range(0.0, TAU), if kind == 0 { rng.range(0.12, 0.22) } else { rng.range(0.15, 0.3) });
            let rc = reef_cols[(rng.next_u64() % reef_cols.len() as u64) as usize];
            it.tint = jitter(&mut rng, rc, 0.1);
            it.phase = rng.range(0.0, TAU);
            reef[kind].push(it);
        }
    }
    let [r0, r1] = reef;
    c.instanced.push(mk("fish_reef_tang", fish_mesh(2), r0, false));
    c.instanced.push(mk("fish_reef_snapper", fish_mesh(1), r1, false));

    // hammerheads gliding above the tube
    let mut sharks = Vec::new();
    let hub_s = ring.s_of_t(ring.t_near(site.hub));
    for (ds, y, lat) in [(-28.0f32, 2.8f32, 1.5f32), (55.0, 3.6, -2.0), (ring.len * 0.31, 3.2, 0.5)] {
        let f = ring.frame(hub_s + ds);
        let mut p = f.p + f.s * lat + Vec3::Y * (ring.tn.radius + y);
        // the tube now sits only ~3 m deep: keep the fin under the surface
        p.y = p.y.min(-1.3);
        let mut it = Instance::new(p, yaw_of(f.t) + rng.range(-0.25, 0.25), rng.range(0.95, 1.12));
        it.tilt = Vec2::new(rng.range(-0.05, 0.05), rng.range(-0.08, 0.08));
        it.phase = rng.range(0.0, TAU);
        sharks.push(it);
    }
    for d in &site.domes {
        let t = ring.t_near(Vec2::new(d.x, d.z));
        let f = ring.frame(ring.s_of_t(t) + 26.0);
        let mut p = f.p + f.s * 2.0 + Vec3::Y * (ring.tn.radius + 3.0);
        p.y = p.y.min(-1.3);
        let mut it = Instance::new(p, yaw_of(-f.t), 1.0);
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
        let mut it = Instance::new(p, yaw_of(heading), 1.3);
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
        let mut it = Instance::new(Vec3::new(q.x, (h + 9.0).min(-2.2), q.y), yaw_of(Vec3::new(lat.x - out.x * 0.4, 0.0, lat.y - out.y * 0.4)), 1.3);
        it.tilt = Vec2::new(0.05, 0.12);
        it.phase = 0.4;
        sharks.push(it);
    }
    c.instanced.push(mk("shark_hammerhead", shark_mesh(), sharks, true));

    // eagle rays cruising near the bottom beside the tube
    let mut rays = Vec::new();
    for (i, s) in [0.05f32, 0.27, 0.46, 0.63, 0.82].iter().enumerate() {
        let f = ring.frame(s * ring.len + 10.0);
        let side = if i % 2 == 0 { 9.0 } else { -10.0 };
        let p = f.p + f.s * side;
        let h = lay.h(p.x, p.z);
        let y = (h + rng.range(1.5, 3.0)).min(-2.0);
        let mut it = Instance::new(Vec3::new(p.x, y, p.z), yaw_of(f.t) + rng.range(-0.4, 0.4), rng.range(0.9, 1.3));
        it.phase = rng.range(0.0, TAU);
        it.tilt = Vec2::new(0.0, rng.range(-0.1, 0.1));
        rays.push(it);
    }
    c.instanced.push(mk("ray_eagle", ray_mesh(), rays, true));
}

// ----------------------------------------------------------------------------
// Boats
// ----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Hull {
    len: f32,
    beam: f32,
    sheer_aft: f32,
    sheer_fwd: f32,
    draft: f32,
    p: f32,
    transom: f32,
    top: [f32; 3],
    boot: [f32; 3],
    bottom: [f32; 3],
    deck: Paint,
}

impl Hull {
    fn b(&self, u: f32) -> f32 {
        let f = if u < 0.45 {
            lerp(self.transom, 1.0, smoothstep(0.0, 0.45, u))
        } else {
            let q = (u - 0.45) / 0.55;
            (1.0 - q * q).max(0.0).powf(0.55)
        };
        f * self.beam
    }
    fn sheer(&self, u: f32) -> f32 {
        lerp(self.sheer_aft, self.sheer_fwd, u * u)
    }
    fn keel(&self, u: f32) -> f32 {
        let k = -self.draft * (0.85 + 0.15 * smoothstep(0.0, 0.4, u));
        lerp(k, self.sheer(u) * 0.75, smoothstep(0.72, 1.0, u).powf(1.6))
    }
    fn z(&self, u: f32) -> f32 {
        (u - 0.5) * self.len
    }
    fn side(&self, u: f32, v: f32) -> Vec2 {
        Vec2::new(self.b(u) * (1.0 - (1.0 - v).powf(self.p)), lerp(self.keel(u), self.sheer(u), v))
    }
    fn deck_at(&self, z: f32) -> f32 {
        self.sheer((z / self.len + 0.5).clamp(0.0, 1.0))
    }
}

fn hull_mesh(m: &mut Mesh, h: &Hull) {
    let start_i = m.indices.len();
    let nu = 24;
    let rows: Vec<f32> = (0..=nu).map(|i| i as f32 / nu as f32).collect();
    let mut side_rows: Vec<Vec<(Vec2, [f32; 3])>> = Vec::new();
    for &u in &rows {
        let yk = h.keel(u);
        let s = h.sheer(u);
        let vw = ((0.0 - yk) / (s - yk)).clamp(0.0, 1.0);
        let vb = ((0.16 - yk) / (s - yk)).clamp(vw, 1.0);
        let mut cols: Vec<(f32, [f32; 3])> = Vec::new();
        for j in 0..=4 {
            cols.push((vw * j as f32 / 4.0, h.bottom));
        }
        cols.push((vw, h.boot));
        cols.push((vb, h.boot));
        cols.push((vb, h.top));
        for j in 1..=4 {
            cols.push((vb + (1.0 - vb) * j as f32 / 4.0, h.top));
        }
        let mut row = Vec::new();
        for &(v, c) in cols.iter().rev() {
            let q = h.side(u, v);
            row.push((Vec2::new(-q.x, q.y), c));
        }
        for &(v, c) in &cols {
            row.push((h.side(u, v), c));
        }
        side_rows.push(row);
    }
    let nc = side_rows[0].len();
    let base = m.vertices.len() as u32;
    for (i, row) in side_rows.iter().enumerate() {
        let z = h.z(rows[i]);
        for (q, c) in row {
            m.vertex(Vec3::new(q.x, q.y, z), Vec3::Y, Vec2::new(q.y + q.x.abs(), z), &pnt(mat::GLOSS_PAINT, *c));
        }
    }
    for i in 0..nu {
        for j in 0..nc - 1 {
            let a = base + (i * nc + j) as u32;
            m.quad_idx(a, a + 1, a + nc as u32 + 1, a + nc as u32);
        }
    }
    // deck
    let db = m.vertices.len() as u32;
    for &u in &rows {
        let b = h.b(u);
        let s = h.sheer(u);
        let z = h.z(u);
        for x in [-b, 0.0, b] {
            let y = s + 0.04 * h.beam * (1.0 - (x / h.beam.max(0.01)).powi(2)) * if b > 0.0 { 1.0 } else { 0.0 };
            m.vertex(Vec3::new(x, y, z), Vec3::Y, Vec2::new(x, z), &h.deck);
        }
    }
    for i in 0..nu {
        for j in 0..2 {
            let a = db + (i * 3 + j) as u32;
            m.quad_idx(a, a + 1, a + 4, a + 3);
        }
    }
    // transom
    let z0 = h.z(0.0);
    let mut tp: Vec<Vec3> = side_rows[0].iter().map(|(q, _)| Vec3::new(q.x, q.y, z0)).collect();
    tp.dedup_by(|a, b| a.distance(*b) < 1e-4);
    let tc = Vec3::new(0.0, (h.sheer(0.0) + h.keel(0.0)) * 0.5, z0);
    let ti = m.vertex(tc, -Vec3::Z, Vec2::ZERO, &pnt(mat::GLOSS_PAINT, h.top));
    let ids: Vec<u32> = tp.iter().map(|p| m.vertex(*p, -Vec3::Z, Vec2::new(p.x, p.y), &pnt(mat::GLOSS_PAINT, if p.y < 0.0 { h.bottom } else { h.top }))).collect();
    for i in 0..ids.len() {
        let j = (i + 1) % ids.len();
        m.tri(ti, ids[i], ids[j]);
    }
    // orient the whole closed hull, then smooth normals for its vertices
    orient_closed(m, start_i);
    let mut sub = Mesh::new();
    let vb0 = base as usize;
    sub.vertices = m.vertices[vb0..].to_vec();
    sub.indices = m.indices[start_i..].iter().map(|&i| i - base).collect();
    sub.recompute_normals();
    for (i, v) in sub.vertices.iter().enumerate() {
        m.vertices[vb0 + i].normal = v.normal;
    }
}

/// Vertical prism from outlines (xz) with paint bands and a roof.
#[allow(clippy::too_many_arguments)]
fn prism(m: &mut Mesh, ob: &[Vec2], ot: &[Vec2], y0: f32, y1: f32, bands: &[(f32, f32, Paint)], roof: Option<&Paint>) {
    let n = ob.len();
    let cen = ob.iter().copied().sum::<Vec2>() / n as f32;
    for i in 0..n {
        let j = (i + 1) % n;
        let mid = (ob[i] + ob[j]) * 0.5 - cen;
        let e = ob[j] - ob[i];
        let mut nn = Vec3::new(e.y, 0.0, -e.x).normalize_or_zero();
        if nn.dot(Vec3::new(mid.x, 0.0, mid.y)) < 0.0 {
            nn = -nn;
        }
        for (f0, f1, p) in bands {
            let q = |k: usize, f: f32| {
                let xz = ob[k].lerp(ot[k], f);
                Vec3::new(xz.x, lerp(y0, y1, f), xz.y)
            };
            let tilt = {
                let d = (ot[i] + ot[j] - ob[i] - ob[j]) * 0.5;
                Vec3::new(d.x, 0.0, d.y)
            };
            let nrm = (nn * (y1 - y0) - tilt.dot(nn) * Vec3::Y * 1.0).normalize_or_zero();
            oquad(m, [q(i, *f0), q(j, *f0), q(j, *f1), q(i, *f1)], if nrm.length_squared() > 0.0 { nrm } else { nn }, p);
        }
    }
    if let Some(p) = roof {
        let pts: Vec<Vec3> = ot.iter().map(|q| Vec3::new(q.x, y1, q.y)).collect();
        cap(m, &pts, Vec3::Y, p);
    }
}

/// Rounded-rect plan (x half-width, z half-length) with tapered front (+z).
fn plan(hw: f32, hl: f32, r: f32, taper: f32, zc: f32) -> Vec<Vec2> {
    let mut v = Vec::new();
    let cs = [(hw - r, hl - r, 0.0f32), (-(hw - r), hl - r, 90.0), (-(hw - r), -(hl - r), 180.0), (hw - r, -(hl - r), 270.0)];
    for (cx, cz, a0) in cs {
        for k in 0..4 {
            let a = (a0 + 90.0 * k as f32 / 3.0).to_radians();
            let mut p = Vec2::new(cx + a.cos() * r, cz + a.sin() * r);
            if p.y > 0.0 {
                p.x *= 1.0 - taper * (p.y / hl).powi(2);
            }
            p.y += zc;
            v.push(p);
        }
    }
    v
}

fn shrink(o: &[Vec2], dx: f32, dz_front: f32) -> Vec<Vec2> {
    let cen = o.iter().copied().sum::<Vec2>() / o.len() as f32;
    o.iter()
        .map(|p| {
            let d = *p - cen;
            let mut q = *p - Vec2::new(d.x.signum() * dx, 0.0);
            if d.y > 0.0 {
                q.y -= dz_front * (d.y / (d.y.abs() + 0.5));
            }
            q
        })
        .collect()
}

fn railing(m: &mut Mesh, pts: &[Vec3], h: f32, paint: &Paint) {
    for p in pts {
        rod(m, *p, *p + Vec3::Y * h, 0.018, 0.018, 4, false, paint);
    }
    for w in pts.windows(2) {
        rod(m, w[0] + Vec3::Y * h, w[1] + Vec3::Y * h, 0.022, 0.022, 4, false, paint);
        rod(m, w[0] + Vec3::Y * h * 0.5, w[1] + Vec3::Y * h * 0.5, 0.013, 0.013, 3, false, paint);
    }
}

fn deck_edge(h: &Hull, u0: f32, u1: f32, n: usize, inset: f32, sx: f32) -> Vec<Vec3> {
    (0..=n)
        .map(|i| {
            let u = lerp(u0, u1, i as f32 / n as f32);
            Vec3::new(sx * (h.b(u) - inset).max(0.05), h.sheer(u), h.z(u))
        })
        .collect()
}

fn yacht_mesh() -> Mesh {
    let mut m = Mesh::new();
    let h = Hull { len: 28.0, beam: 3.3, sheer_aft: 2.3, sheer_fwd: 3.1, draft: 1.4, p: 1.8, transom: 0.9, top: [0.88, 0.89, 0.88], boot: [0.02, 0.03, 0.06], bottom: [0.03, 0.05, 0.12], deck: pnt(mat::WOOD_PLANK, TEAK) };
    hull_mesh(&mut m, &h);
    let white = pnt(mat::GLOSS_PAINT, [0.9, 0.9, 0.9]);
    let glass = pnt(mat::GLASS_DARK, [0.12, 0.14, 0.17]);
    // hull side windows
    for sx in [-1.0f32, 1.0] {
        for (u0, u1) in [(0.34f32, 0.46f32), (0.5, 0.6)] {
            for k in 0..4 {
                let ua = lerp(u0, u1, k as f32 / 4.0);
                let ub = lerp(u0, u1, (k + 1) as f32 / 4.0);
                let pt = |u: f32, y: f32| {
                    let (yk, s) = (h.keel(u), h.sheer(u));
                    let v = ((y - yk) / (s - yk)).clamp(0.0, 1.0);
                    let x = h.side(u, v).x + 0.02;
                    Vec3::new(sx * x, y, h.z(u))
                };
                oquad(&mut m, [pt(ua, 0.95), pt(ub, 0.95), pt(ub, 1.3), pt(ua, 1.3)], Vec3::X * sx, &glass);
            }
        }
    }
    // superstructure
    let main_y = h.sheer(0.45);
    let o1 = plan(2.7, 7.2, 0.8, 0.35, -2.0);
    let t1 = shrink(&o1, 0.1, 1.4);
    prism(&mut m, &o1, &t1, main_y - 0.3, main_y + 2.3, &[(0.0, 0.32, white), (0.32, 0.86, glass), (0.86, 1.0, white)], Some(&white));
    let o2 = plan(2.95, 7.6, 0.9, 0.3, -2.4);
    prism(&mut m, &o2, &o2, main_y + 2.3, main_y + 2.5, &[(0.0, 1.0, white)], Some(&white));
    let o3 = plan(2.3, 4.6, 0.7, 0.4, -3.0);
    let t3 = shrink(&o3, 0.12, 1.2);
    prism(&mut m, &o3, &t3, main_y + 2.5, main_y + 4.4, &[(0.0, 0.22, white), (0.22, 0.82, glass), (0.82, 1.0, white)], Some(&white));
    let o4 = plan(2.55, 5.6, 0.8, 0.3, -4.0);
    prism(&mut m, &o4, &o4, main_y + 4.4, main_y + 4.6, &[(0.0, 1.0, white)], Some(&white));
    // radar arch, mast and dome
    let ay = main_y + 4.6;
    let arch = plan(1.6, 0.9, 0.3, 0.0, -2.2);
    let archt = shrink(&arch, 0.35, 0.4);
    prism(&mut m, &arch, &archt, ay, ay + 1.1, &[(0.0, 1.0, white)], Some(&white));
    rod(&mut m, Vec3::new(0.0, ay + 1.1, -2.2), Vec3::new(0.0, ay + 2.6, -2.4), 0.06, 0.04, 6, false, &pnt(mat::METAL, CHROME));
    let dome = Strip::arc(Vec2::new(0.0, 0.0), 0.45, 90.0, 0.0, 5, true, white);
    let dome = Strip::new(dome.pts.iter().map(|p| Vec2::new(p.x, p.y)).collect(), dome.nrm.clone(), white);
    vlathe(&mut m, Vec3::new(0.0, ay + 1.1, -1.6), 12, &[dome], None);
    rod(&mut m, Vec3::new(0.0, ay + 2.55, -2.4), Vec3::new(0.0, ay + 2.62, -2.4), 0.05, 0.05, 6, true, &pnt(mat::EMISSIVE, [3.0, 3.0, 2.8]));
    // swim platform and transom steps
    boxc(&mut m, Vec3::new(0.0, 0.38, h.z(0.0) - 0.7), Vec3::Z, Vec3::new(h.b(0.0) * 0.95, 0.1, 0.75), &pnt(mat::WOOD_PLANK, TEAK));
    // railings
    let chrome = pnt(mat::METAL, CHROME);
    for sx in [-1.0f32, 1.0] {
        railing(&mut m, &deck_edge(&h, 0.22, 0.97, 12, 0.12, sx), 0.9, &chrome);
        let up: Vec<Vec3> = (0..=6).map(|i| Vec3::new(sx * 2.25, main_y + 4.6, -4.0 - 5.0 + 5.2 * i as f32 / 6.0)).collect();
        railing(&mut m, &up, 0.85, &chrome);
    }
    // bow anchor light, nav lights
    rod(&mut m, Vec3::new(0.0, h.sheer(1.0), h.z(0.995)), Vec3::new(0.0, h.sheer(1.0) + 0.5, h.z(0.995)), 0.03, 0.03, 4, false, &chrome);
    m
}

fn speedboat_mesh(top: [f32; 3], stripe: [f32; 3]) -> Mesh {
    let mut m = Mesh::new();
    let h = Hull { len: 7.4, beam: 1.25, sheer_aft: 0.8, sheer_fwd: 1.05, draft: 0.45, p: 1.5, transom: 0.92, top, boot: stripe, bottom: [0.06, 0.07, 0.09], deck: pnt(mat::GLOSS_PAINT, [0.9, 0.9, 0.88]) };
    hull_mesh(&mut m, &h);
    let y = h.deck_at(0.3);
    let white = pnt(mat::GLOSS_PAINT, [0.9, 0.9, 0.9]);
    let cons = plan(0.45, 0.35, 0.1, 0.2, 0.4);
    prism(&mut m, &cons, &shrink(&cons, 0.03, 0.15), y, y + 0.85, &[(0.0, 1.0, white)], Some(&pnt(mat::METAL, [0.1, 0.1, 0.1])));
    // windscreen
    let gp = pnt(mat::GLASS_DARK, [0.15, 0.18, 0.2]);
    let ws = [Vec3::new(-1.0, y + 0.1, 1.05), Vec3::new(1.0, y + 0.1, 1.05), Vec3::new(0.85, y + 0.6, 0.75), Vec3::new(-0.85, y + 0.6, 0.75)];
    oquad(&mut m, ws, Vec3::new(0.0, 0.6, 1.0), &gp);
    // seats
    let fab = pnt(mat::FABRIC, [0.85, 0.82, 0.75]);
    boxc(&mut m, Vec3::new(0.0, y + 0.25, -0.4), Vec3::Z, Vec3::new(0.7, 0.22, 0.3), &fab);
    boxc(&mut m, Vec3::new(0.0, y + 0.3, -2.9), Vec3::Z, Vec3::new(1.0, 0.25, 0.35), &fab);
    // outboard
    let z0 = h.z(0.0);
    let eng = pnt(mat::GLOSS_PAINT, [0.05, 0.05, 0.06]);
    boxc(&mut m, Vec3::new(0.0, h.sheer(0.0) + 0.25, z0 - 0.35), Vec3::Z, Vec3::new(0.28, 0.4, 0.33), &eng);
    boxc(&mut m, Vec3::new(0.0, h.sheer(0.0) - 0.5, z0 - 0.4), Vec3::Z, Vec3::new(0.07, 0.55, 0.12), &eng);
    let chrome = pnt(mat::METAL, CHROME);
    for sx in [-1.0f32, 1.0] {
        railing(&mut m, &deck_edge(&h, 0.72, 0.97, 4, 0.08, sx), 0.45, &chrome);
    }
    m
}

fn fishing_mesh(hull_c: [f32; 3]) -> Mesh {
    let mut m = Mesh::new();
    let h = Hull { len: 9.5, beam: 1.65, sheer_aft: 1.15, sheer_fwd: 1.7, draft: 0.8, p: 2.4, transom: 0.8, top: hull_c, boot: [0.85, 0.85, 0.82], bottom: [0.35, 0.06, 0.05], deck: pnt(mat::WOOD_PLANK, [0.45, 0.36, 0.26]) };
    hull_mesh(&mut m, &h);
    let y = h.deck_at(0.8);
    let white = pnt(mat::WOOD_PAINT, [0.88, 0.88, 0.85]);
    let glass = pnt(mat::GLASS_DARK, [0.1, 0.12, 0.14]);
    let o = plan(0.95, 1.2, 0.15, 0.15, 0.9);
    prism(&mut m, &o, &shrink(&o, 0.05, 0.1), y, y + 1.9, &[(0.0, 0.55, white), (0.55, 0.85, glass), (0.85, 1.0, white)], None);
    let r = plan(1.1, 1.45, 0.15, 0.1, 0.8);
    prism(&mut m, &r, &r, y + 1.9, y + 2.0, &[(0.0, 1.0, white)], Some(&white));
    let pole = pnt(mat::METAL, [0.5, 0.5, 0.48]);
    rod(&mut m, Vec3::new(0.0, y + 2.0, 1.5), Vec3::new(0.0, y + 5.2, 1.6), 0.05, 0.035, 5, false, &pole);
    rod(&mut m, Vec3::new(0.0, y + 4.0, 1.55), Vec3::new(0.0, y + 2.3, -3.0), 0.03, 0.025, 4, false, &pole);
    for sx in [-1.0f32, 1.0] {
        rod(&mut m, Vec3::new(sx * 0.3, y + 3.8, 1.5), Vec3::new(sx * 4.0, y + 1.2, 0.5), 0.03, 0.02, 4, false, &pole);
    }
    rod(&mut m, Vec3::new(0.0, y + 5.2, 1.6), Vec3::new(0.0, y + 5.35, 1.6), 0.05, 0.05, 5, true, &pnt(mat::EMISSIVE, [3.0, 3.0, 2.6]));
    // fish boxes and a net pile on the aft deck
    boxc(&mut m, Vec3::new(0.4, h.deck_at(-2.5) + 0.2, -2.5), Vec3::Z, Vec3::new(0.35, 0.2, 0.25), &pnt(mat::GLOSS_PAINT, [0.1, 0.3, 0.7]));
    boxc(&mut m, Vec3::new(-0.4, h.deck_at(-2.6) + 0.2, -2.6), Vec3::new(0.3, 0.0, 1.0), Vec3::new(0.35, 0.2, 0.25), &pnt(mat::GLOSS_PAINT, [0.8, 0.5, 0.1]));
    let rail = pnt(mat::WOOD_PAINT, hull_c);
    for sx in [-1.0f32, 1.0] {
        railing(&mut m, &deck_edge(&h, 0.04, 0.9, 7, 0.06, sx), 0.35, &rail);
    }
    m
}

fn sailboat_mesh(hull_c: [f32; 3], cover: [f32; 3]) -> Mesh {
    let mut m = Mesh::new();
    let h = Hull { len: 11.0, beam: 1.75, sheer_aft: 1.0, sheer_fwd: 1.3, draft: 0.55, p: 2.6, transom: 0.75, top: hull_c, boot: [0.8, 0.1, 0.08], bottom: [0.05, 0.06, 0.1], deck: pnt(mat::GLOSS_PAINT, [0.9, 0.9, 0.88]) };
    hull_mesh(&mut m, &h);
    let bot = pnt(mat::GLOSS_PAINT, [0.05, 0.06, 0.1]);
    boxc(&mut m, Vec3::new(0.0, -1.25, 0.2), Vec3::Z, Vec3::new(0.07, 0.75, 0.6), &bot);
    boxc(&mut m, Vec3::new(0.0, -0.75, -4.6), Vec3::Z, Vec3::new(0.04, 0.4, 0.25), &bot);
    let y = h.deck_at(0.0);
    let white = pnt(mat::GLOSS_PAINT, [0.9, 0.9, 0.88]);
    let glass = pnt(mat::GLASS_DARK, [0.1, 0.12, 0.14]);
    let o = plan(1.05, 2.0, 0.4, 0.35, 0.3);
    prism(&mut m, &o, &shrink(&o, 0.12, 0.2), y - 0.1, y + 0.55, &[(0.0, 0.4, white), (0.4, 0.8, glass), (0.8, 1.0, white)], Some(&white));
    let alu = pnt(mat::METAL, [0.7, 0.71, 0.72]);
    let mast_b = Vec3::new(0.0, y + 0.55, 1.2);
    let mast_t = Vec3::new(0.0, y + 15.0, 1.1);
    rod(&mut m, mast_b, mast_t, 0.08, 0.05, 6, true, &alu);
    let boom_a = mast_b + Vec3::Y * 1.3;
    let boom_b = Vec3::new(0.0, boom_a.y + 0.15, -3.6);
    rod(&mut m, boom_a, boom_b, 0.05, 0.05, 5, true, &alu);
    rod(&mut m, boom_a + Vec3::new(0.0, 0.18, -0.15), boom_b + Vec3::new(0.0, 0.16, 0.3), 0.17, 0.12, 8, true, &pnt(mat::FABRIC, cover));
    let wire = pnt(mat::METAL, [0.6, 0.6, 0.6]);
    let bow = Vec3::new(0.0, h.sheer(1.0), h.z(0.99));
    let stern = Vec3::new(0.0, h.sheer(0.0), h.z(0.01));
    rod(&mut m, mast_t, bow, 0.01, 0.01, 3, false, &wire);
    rod(&mut m, mast_t, stern, 0.01, 0.01, 3, false, &wire);
    for sx in [-1.0f32, 1.0] {
        let spr = Vec3::new(sx * 0.9, y + 8.0, 1.12);
        rod(&mut m, Vec3::new(0.0, y + 8.0, 1.12), spr, 0.02, 0.015, 3, false, &alu);
        let chain = Vec3::new(sx * (h.b(0.55) - 0.05), h.sheer(0.55), h.z(0.55) + 0.3);
        rod(&mut m, mast_t, spr, 0.008, 0.008, 3, false, &wire);
        rod(&mut m, spr, chain, 0.008, 0.008, 3, false, &wire);
        railing(&mut m, &deck_edge(&h, 0.05, 0.96, 8, 0.06, sx), 0.6, &pnt(mat::METAL, CHROME));
    }
    rod(&mut m, mast_t, mast_t + Vec3::Y * 0.12, 0.04, 0.04, 5, true, &pnt(mat::EMISSIVE, [3.0, 3.0, 2.6]));
    m
}

fn dinghy_mesh(tube_c: [f32; 3]) -> Mesh {
    let mut m = Mesh::new();
    let h = Hull { len: 3.2, beam: 0.62, sheer_aft: 0.1, sheer_fwd: 0.16, draft: 0.22, p: 1.6, transom: 0.9, top: [0.75, 0.75, 0.75], boot: [0.6, 0.6, 0.6], bottom: [0.5, 0.5, 0.52], deck: pnt(mat::GLOSS_PAINT, [0.55, 0.56, 0.58]) };
    hull_mesh(&mut m, &h);
    // inflatable U tube
    let tp = pnt(mat::FABRIC, tube_c);
    let mut path = Vec::new();
    for i in 0..=16 {
        let a = PI * i as f32 / 16.0;
        let (x, z) = (-a.cos() * 0.78, 0.6 + a.sin() * 1.05);
        path.push(Vec3::new(x, 0.22, z));
    }
    let mut pts = vec![Vec3::new(-0.78, 0.22, -1.75)];
    pts.extend(path);
    pts.push(Vec3::new(0.78, 0.22, -1.75));
    let mut fr = Vec::new();
    let mut d = 0.0;
    for i in 0..pts.len() {
        let t = if i == 0 { pts[1] - pts[0] } else if i == pts.len() - 1 { pts[i] - pts[i - 1] } else { pts[i + 1] - pts[i - 1] };
        if i > 0 {
            d += pts[i].distance(pts[i - 1]);
        }
        fr.push(Frame::horiz(pts[i], t, d));
    }
    let circ = Strip::arc(Vec2::ZERO, 0.22, 0.0, 360.0, 10, true, tp);
    sweep(&mut m, &fr, &circ, None);
    for (f, sg) in [(fr[0], -1.0f32), (fr[fr.len() - 1], 1.0)] {
        let pts: Vec<Vec3> = circ.pts[..10].iter().map(|q| f.at(*q)).collect();
        cap(&mut m, &pts, f.t * sg, &tp);
    }
    // outboard + thwart
    let eng = pnt(mat::GLOSS_PAINT, [0.08, 0.08, 0.09]);
    boxc(&mut m, Vec3::new(0.0, 0.35, -1.75), Vec3::Z, Vec3::new(0.14, 0.2, 0.16), &eng);
    boxc(&mut m, Vec3::new(0.0, -0.1, -1.8), Vec3::Z, Vec3::new(0.04, 0.3, 0.06), &eng);
    boxc(&mut m, Vec3::new(0.0, 0.28, 0.0), Vec3::Z, Vec3::new(0.6, 0.03, 0.15), &pnt(mat::WOOD_PLANK, TEAK));
    m
}

fn build_boats(c: &mut Content, lay: &Layout, site: &Site) {
    let mut rng = Rng::new(9090);
    let mk = |name: &str, mesh: Mesh, inst: Vec<Instance>| InstancedSet { name: name.to_string(), mesh, instances: inst, casts_shadow: true };
    // (prototype index, length, half beam, draft)
    let specs: [(usize, f32, f32, f32); 7] = [(0, 7.4, 1.25, 0.5), (1, 7.4, 1.25, 0.5), (2, 9.5, 1.65, 0.85), (3, 9.5, 1.65, 0.85), (4, 11.0, 1.75, 2.0), (5, 3.4, 1.0, 0.3), (6, 3.4, 1.0, 0.3)];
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
    let mut it = inst.into_iter();
    let mut nx = || it.next().unwrap_or_default();
    c.instanced.push(mk("boat_speed_white", speedboat_mesh([0.9, 0.9, 0.88], [0.03, 0.08, 0.25]), nx()));
    c.instanced.push(mk("boat_speed_red", speedboat_mesh([0.9, 0.9, 0.88], [0.6, 0.05, 0.04]), nx()));
    c.instanced.push(mk("boat_fishing_blue", fishing_mesh([0.08, 0.22, 0.5]), nx()));
    c.instanced.push(mk("boat_fishing_teal", fishing_mesh([0.05, 0.4, 0.38]), nx()));
    c.instanced.push(mk("boat_sail", sailboat_mesh([0.88, 0.88, 0.86], [0.05, 0.12, 0.35]), nx()));
    c.instanced.push(mk("boat_dinghy_grey", dinghy_mesh([0.35, 0.37, 0.4]), nx()));
    c.instanced.push(mk("boat_dinghy_orange", dinghy_mesh([0.85, 0.35, 0.08]), nx()));
    c.instanced.push(mk("boat_yacht", yacht_mesh(), nx()));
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
    let mk = |name: &str, mesh: Mesh, inst: Vec<Instance>| InstancedSet { name: name.to_string(), mesh, instances: inst, casts_shadow: true };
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
    let patches = build_reef(&mut c, lay, &site);
    build_life(&mut c, lay, &site, &patches);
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
            let t = s.mesh.triangle_count() * s.instances.len();
            inst_tris += t;
            println!("  {:24} proto {:6} x {:5} = {:8}", s.name, s.mesh.triangle_count(), s.instances.len(), t);
        }
        println!("static {static_tris} instanced {inst_tris}");
        assert!(static_tris <= 900_000, "static tris {static_tris}");
        // 2.3M -> 2.7M: the tube now has slim arch frames every 5 m (was 7 m) and
        // instanced bench modules, and the kelp has ribbon blades
        assert!(inst_tris <= 2_700_000, "instanced tris {inst_tris}");
        // boats stay under 6k
        for s in c.instanced.iter().filter(|s| s.name.starts_with("boat_")) {
            assert!(s.mesh.triangle_count() <= 6000, "{} {}", s.name, s.mesh.triangle_count());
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
            for it in &s.instances {
                assert!(it.pos.y < -0.5, "{} above water {:?}", s.name, it.pos);
                assert!(it.pos.y > lay.h(it.pos.x, it.pos.z), "{} below sea bed {:?}", s.name, it.pos);
            }
        }
        for s in c.instanced.iter().filter(|s| s.name.starts_with("reef_")) {
            for it in &s.instances {
                let h = lay.h(it.pos.x, it.pos.z);
                assert!((it.pos.y - h).abs() < 0.3, "{} floating {:?} h={h}", s.name, it.pos);
            }
        }
        for s in c.instanced.iter().filter(|s| s.name.starts_with("boat_") || s.name.starts_with("buoy_")) {
            for it in &s.instances {
                assert!(it.pos.y == 0.0);
                assert!(lay.h(it.pos.x, it.pos.z) < -0.25, "{} aground {:?}", s.name, it.pos);
            }
        }
        let fish: usize = c.instanced.iter().filter(|s| s.name.starts_with("fish_school")).map(|s| s.instances.len()).sum();
        assert!(fish > 1500, "fish {fish}");
    }

    #[test]
    fn closed_bodies_face_outward() {
        for m in [shark_mesh(), fish_mesh(0), yacht_mesh(), rock_mesh(3, 0.7)] {
            // sum of n . (p - centroid) should be positive for outward normals
            let c = m.vertices.iter().map(|v| Vec3::from(v.pos)).sum::<Vec3>() / m.vertices.len() as f32;
            let s: f32 = m.vertices.iter().map(|v| Vec3::from(v.normal).dot(Vec3::from(v.pos) - c)).sum();
            assert!(s > 0.0);
        }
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

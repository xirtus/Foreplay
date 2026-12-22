//! The walled Mediterranean hill town on the NW plateau.
//!
//! Row houses are packed shoulder to shoulder along every radial street, ring
//! lane and the plaza rim (oriented-rectangle packing on an occupancy grid),
//! with rear annexes stepping down into courtyard gardens. Houses are stucco
//! or bare limestone with terracotta hip / gable roofs or roof terraces,
//! recessed windows with painted shutters, stone sills, quoins, balconies.
//! The plaza holds a domed church with a campanile, a fountain, benches and
//! cafe umbrellas; a crenellated limestone wall with battered base, round and
//! square towers and arched gatehouses rings the town. Street lamps and wall
//! lanterns are instanced.

use crate::layout::Layout;
use crate::mesh::{mat, wall_paint, Content, Instance, InstancedSet, Mesh, Paint, Rng};
use crate::townlife::{Anchor, Kind};
use bevy_math::{Mat4, Quat, Vec2, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

const RADIAL_HW: f32 = 2.8;
const RING_HW: f32 = 2.0;
const PLAZA_RIM_HW: f32 = 0.7;
const SETBACK: f32 = 0.3;
/// Distance from the wall centre line that houses keep clear of.
const WALL_MARGIN: f32 = 4.8;
const LAMP_RGB: [f32; 3] = [6.0, 4.5, 2.5];

// ============================================================================
// Geometry helpers
// ============================================================================

fn newell(pts: &[Vec3]) -> Vec3 {
    let mut n = Vec3::ZERO;
    for i in 0..pts.len() {
        let a = pts[i];
        let b = pts[(i + 1) % pts.len()];
        n.x += (a.y - b.y) * (a.z + b.z);
        n.y += (a.z - b.z) * (a.x + b.x);
        n.z += (a.x - b.x) * (a.y + b.y);
    }
    n
}

/// Planar convex polygon, CCW seen from the front. UVs are metres projected on
/// the plane: u along the first edge, v = n x u (so walls get v = up).
fn poly(m: &mut Mesh, pts: &[Vec3], paint: &Paint, ao: &[f32]) {
    if pts.len() < 3 {
        return;
    }
    let n = newell(pts).normalize_or_zero();
    if n == Vec3::ZERO {
        return;
    }
    let mut u = Vec3::ZERO;
    for i in 1..pts.len() {
        u = (pts[i] - pts[0]).normalize_or_zero();
        if u != Vec3::ZERO {
            break;
        }
    }
    let v = n.cross(u);
    let base = m.vertices.len() as u32;
    for (i, p) in pts.iter().enumerate() {
        let mut pp = *paint;
        pp.ao = paint.ao * ao[i.min(ao.len() - 1)];
        m.vertex(*p, n, Vec2::new(p.dot(u), p.dot(v)), &pp);
    }
    for i in 1..pts.len() as u32 - 1 {
        m.tri(base, base + i, base + i + 1);
    }
}

/// Polygon that is flipped if needed so its normal faces `want`.
fn poly_n(m: &mut Mesh, pts: &[Vec3], want: Vec3, paint: &Paint, ao: &[f32]) {
    if newell(pts).dot(want) < 0.0 {
        let mut p: Vec<Vec3> = pts.to_vec();
        p.reverse();
        let mut a: Vec<f32> = ao.to_vec();
        if a.len() == pts.len() {
            a.reverse();
        }
        poly(m, &p, paint, &a);
    } else {
        poly(m, pts, paint, ao);
    }
}

fn paint(mat: u32, rgb: [f32; 3]) -> Paint {
    Paint::new(mat, rgb)
}

fn mul3(a: [f32; 3], k: f32) -> [f32; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

/// Multiply colour by a shared brightness factor and small per channel jitter.
fn jitter(rng: &mut Rng, c: [f32; 3], bright: f32, hue: f32) -> [f32; 3] {
    let k = 1.0 + rng.range(-bright, bright);
    [
        (c[0] * k * (1.0 + rng.range(-hue, hue))).max(0.0),
        (c[1] * k * (1.0 + rng.range(-hue, hue))).max(0.0),
        (c[2] * k * (1.0 + rng.range(-hue, hue))).max(0.0),
    ]
}

/// Local frame: origin, x (right), z (forward / outward), y is world up.
#[derive(Clone, Copy, Debug)]
struct Fr {
    o: Vec3,
    x: Vec3,
    z: Vec3,
}

impl Fr {
    fn new(o: Vec3, fwd: Vec2) -> Self {
        let z = Vec3::new(fwd.x, 0.0, fwd.y).normalize();
        Self { o, x: Vec3::Y.cross(z), z }
    }
    fn p(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.o + self.x * x + Vec3::Y * y + self.z * z
    }
    fn dir(&self, x: f32, y: f32, z: f32) -> Vec3 {
        self.x * x + Vec3::Y * y + self.z * z
    }
    /// Sub-frame at local (x, y, z), rotated by `yaw` about +Y (yaw = +pi/2 turns z onto x).
    fn sub(&self, x: f32, y: f32, z: f32, yaw: f32) -> Fr {
        let (s, c) = yaw.sin_cos();
        Fr { o: self.p(x, y, z), x: self.x * c - self.z * s, z: self.x * s + self.z * c }
    }
    fn quad(&self, m: &mut Mesh, q: [[f32; 3]; 4], paint: &Paint, ao: [f32; 4]) {
        let pts = q.map(|v| self.p(v[0], v[1], v[2]));
        poly(m, &pts, paint, &ao);
    }
    fn poly(&self, m: &mut Mesh, q: &[[f32; 3]], want: [f32; 3], paint: &Paint, ao: &[f32]) {
        let pts: Vec<Vec3> = q.iter().map(|v| self.p(v[0], v[1], v[2])).collect();
        poly_n(m, &pts, self.dir(want[0], want[1], want[2]), paint, ao);
    }
}

const PX: u8 = 1;
const NX: u8 = 2;
const PY: u8 = 4;
const NY: u8 = 8;
const PZ: u8 = 16;
const NZ: u8 = 32;
const SIDES: u8 = PX | NX | PZ | NZ;
const NOBOT: u8 = SIDES | PY;
const ALL: u8 = 63;

/// Axis-aligned box in frame coordinates. Vertices at the bottom get `ao_lo`, top `ao_hi`.
#[allow(clippy::too_many_arguments)]
fn fbox(m: &mut Mesh, fr: &Fr, lo: [f32; 3], hi: [f32; 3], p: &Paint, faces: u8, ao_lo: f32, ao_hi: f32) {
    let (l, h) = (lo, hi);
    let (a, b) = (ao_lo, ao_hi);
    if faces & PZ != 0 {
        fr.quad(m, [[l[0], l[1], h[2]], [h[0], l[1], h[2]], [h[0], h[1], h[2]], [l[0], h[1], h[2]]], p, [a, a, b, b]);
    }
    if faces & NZ != 0 {
        fr.quad(m, [[h[0], l[1], l[2]], [l[0], l[1], l[2]], [l[0], h[1], l[2]], [h[0], h[1], l[2]]], p, [a, a, b, b]);
    }
    if faces & PX != 0 {
        fr.quad(m, [[h[0], l[1], h[2]], [h[0], l[1], l[2]], [h[0], h[1], l[2]], [h[0], h[1], h[2]]], p, [a, a, b, b]);
    }
    if faces & NX != 0 {
        fr.quad(m, [[l[0], l[1], l[2]], [l[0], l[1], h[2]], [l[0], h[1], h[2]], [l[0], h[1], l[2]]], p, [a, a, b, b]);
    }
    if faces & PY != 0 {
        fr.quad(m, [[l[0], h[1], h[2]], [h[0], h[1], h[2]], [h[0], h[1], l[2]], [l[0], h[1], l[2]]], p, [b, b, b, b]);
    }
    if faces & NY != 0 {
        fr.quad(m, [[l[0], l[1], l[2]], [h[0], l[1], l[2]], [h[0], l[1], h[2]], [l[0], l[1], h[2]]], p, [a, a, a, a]);
    }
}

/// Wall face in the frame's z = 0 plane (normal +z) spanning [x0,x1]x[y0,y1]
/// with rectangular holes [xa, xb, ya, yb]. `aof(y)` gives baked AO.
#[allow(clippy::too_many_arguments)]
fn facade(m: &mut Mesh, fr: &Fr, x0: f32, x1: f32, y0: f32, y1: f32, holes: &[[f32; 4]], p: &Paint, aof: &dyn Fn(f32) -> f32) {
    let mut ys = vec![y0, y1];
    for h in holes {
        for y in [h[2], h[3]] {
            if y > y0 && y < y1 {
                ys.push(y);
            }
        }
    }
    ys.sort_by(|a, b| a.total_cmp(b));
    ys.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
    for k in 0..ys.len() - 1 {
        let (ya, yb) = (ys[k], ys[k + 1]);
        let ym = 0.5 * (ya + yb);
        let mut xs: Vec<(f32, f32)> = holes.iter().filter(|h| h[2] < ym && h[3] > ym).map(|h| (h[0], h[1])).collect();
        xs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (aa, ab) = (aof(ya), aof(yb));
        let mut cx = x0;
        let emit = |m: &mut Mesh, xa: f32, xb: f32| {
            if xb > xa + 1e-3 {
                fr.quad(m, [[xa, ya, 0.0], [xb, ya, 0.0], [xb, yb, 0.0], [xa, yb, 0.0]], p, [aa, aa, ab, ab]);
            }
        };
        for (a, b) in xs {
            emit(m, cx, a);
            cx = cx.max(b);
        }
        emit(m, cx, x1);
    }
}

/// The four reveal faces of a rectangular hole of depth `r` (frame z = 0 is the wall surface).
fn reveal(m: &mut Mesh, fr: &Fr, h: [f32; 4], r: f32, p: &Paint, ao_in: f32) {
    let [xa, xb, ya, yb] = h;
    let (o, i) = (0.95, ao_in);
    fr.quad(m, [[xa, ya, 0.0], [xa, ya, -r], [xa, yb, -r], [xa, yb, 0.0]], p, [o, i, i, o]);
    fr.quad(m, [[xb, ya, -r], [xb, ya, 0.0], [xb, yb, 0.0], [xb, yb, -r]], p, [i, o, o, i]);
    fr.quad(m, [[xa, yb, -r], [xb, yb, -r], [xb, yb, 0.0], [xa, yb, 0.0]], p, [i, i, o, o]);
    fr.quad(m, [[xa, ya, 0.0], [xb, ya, 0.0], [xb, ya, -r], [xa, ya, -r]], p, [o, o, i, i]);
}

/// Angles 0..=a_end with `segs` steps plus extra breakpoints.
fn arc_angles(a0: f32, a1: f32, segs: usize, extra: &[f32]) -> Vec<f32> {
    let mut v: Vec<f32> = (0..=segs).map(|i| a0 + (a1 - a0) * i as f32 / segs as f32).collect();
    for e in extra {
        if *e > a0 && *e < a1 {
            v.push(*e);
        }
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v.dedup_by(|a, b| (*a - *b).abs() < 1e-4);
    v
}

/// Ray from origin with direction (c, s) to the boundary of the box [-hx,hx]x[ylo,yhi] (origin inside).
fn ray_box(c: f32, s: f32, hx: f32, ylo: f32, yhi: f32) -> Vec2 {
    let mut t = f32::MAX;
    if c > 1e-6 {
        t = t.min(hx / c);
    }
    if c < -1e-6 {
        t = t.min(-hx / c);
    }
    if s > 1e-6 {
        t = t.min(yhi / s);
    }
    if s < -1e-6 {
        t = t.min(ylo / s);
    }
    Vec2::new(c * t, s * t)
}

/// Spandrel: the face (plane z = zf) between the rectangle [cx-r, cx+r] x [ys, ys+top]
/// and the semicircular arch of radius r centred at (cx, ys). `front`: normal +z.
#[allow(clippy::too_many_arguments)]
fn spandrel(m: &mut Mesh, fr: &Fr, cx: f32, ys: f32, r: f32, top: f32, zf: f32, front: bool, p: &Paint, segs: usize) {
    let ca = top.atan2(r);
    let angs = arc_angles(0.0, PI, segs, &[ca, PI - ca]);
    let want = if front { [0.0, 0.0, 1.0] } else { [0.0, 0.0, -1.0] };
    for w in angs.windows(2) {
        let (a, b) = (w[0], w[1]);
        let pa = Vec2::new(a.cos(), a.sin()) * r;
        let pb = Vec2::new(b.cos(), b.sin()) * r;
        let qa = ray_box(a.cos(), a.sin(), r, 0.0, top);
        let qb = ray_box(b.cos(), b.sin(), r, 0.0, top);
        let pts = [
            [cx + pa.x, ys + pa.y, zf],
            [cx + qa.x, ys + qa.y, zf],
            [cx + qb.x, ys + qb.y, zf],
            [cx + pb.x, ys + pb.y, zf],
        ];
        fr.poly(m, &pts, want, p, &[0.85, 1.0, 1.0, 0.85]);
    }
}

/// Underside (intrados) of a semicircular arch / vault from z0 to z1, facing the axis.
#[allow(clippy::too_many_arguments)]
fn intrados(m: &mut Mesh, fr: &Fr, cx: f32, ys: f32, r: f32, z0: f32, z1: f32, p: &Paint, segs: usize, ao: f32) {
    let angs = arc_angles(0.0, PI, segs, &[]);
    for w in angs.windows(2) {
        let (a, b) = (w[0], w[1]);
        let pa = Vec2::new(a.cos(), a.sin()) * r;
        let pb = Vec2::new(b.cos(), b.sin()) * r;
        let mid = (a + b) * 0.5;
        let pts = [
            [cx + pa.x, ys + pa.y, z1],
            [cx + pb.x, ys + pb.y, z1],
            [cx + pb.x, ys + pb.y, z0],
            [cx + pa.x, ys + pa.y, z0],
        ];
        fr.poly(m, &pts, [-mid.cos(), -mid.sin(), 0.0], p, &[ao]);
    }
}

/// Face (plane z = zf, normal +z) between square [-s,s]^2 around (cx, cy) and a circle of radius r.
#[allow(clippy::too_many_arguments)]
fn round_hole(m: &mut Mesh, fr: &Fr, cx: f32, cy: f32, r: f32, s: f32, zf: f32, p: &Paint, segs: usize) {
    let q = PI / 4.0;
    let angs = arc_angles(0.0, TAU, segs, &[q, 3.0 * q, 5.0 * q, 7.0 * q]);
    for w in angs.windows(2) {
        let (a, b) = (w[0], w[1]);
        let pa = Vec2::new(a.cos(), a.sin()) * r;
        let pb = Vec2::new(b.cos(), b.sin()) * r;
        let qa = ray_box(a.cos(), a.sin(), s, -s, s);
        let qb = ray_box(b.cos(), b.sin(), s, -s, s);
        let pts = [
            [cx + pa.x, cy + pa.y, zf],
            [cx + qa.x, cy + qa.y, zf],
            [cx + qb.x, cy + qb.y, zf],
            [cx + pb.x, cy + pb.y, zf],
        ];
        fr.poly(m, &pts, [0.0, 0.0, 1.0], p, &[1.0]);
    }
}

/// Flat disc / half disc fan (plane z = zf, normal +z) from angle a0 to a1.
#[allow(clippy::too_many_arguments)]
fn fan(m: &mut Mesh, fr: &Fr, cx: f32, cy: f32, r: f32, a0: f32, a1: f32, zf: f32, p: &Paint, segs: usize) {
    let mut pts = vec![[cx, cy, zf]];
    for i in 0..=segs {
        let a = a0 + (a1 - a0) * i as f32 / segs as f32;
        pts.push([cx + r * a.cos(), cy + r * a.sin(), zf]);
    }
    fr.poly(m, &pts, [0.0, 0.0, 1.0], p, &[1.0]);
}

/// Annular band (ring between r0 and r1) from angle a0 to a1 in plane z = zf with an
/// outer edge strip of depth `d` (towards -z) — e.g. a proud arch moulding.
#[allow(clippy::too_many_arguments)]
fn ring_moulding(m: &mut Mesh, fr: &Fr, cx: f32, cy: f32, r0: f32, r1: f32, a0: f32, a1: f32, zf: f32, d: f32, p: &Paint, segs: usize) {
    for i in 0..segs {
        let a = a0 + (a1 - a0) * i as f32 / segs as f32;
        let b = a0 + (a1 - a0) * (i + 1) as f32 / segs as f32;
        let (ca, sa, cb, sb) = (a.cos(), a.sin(), b.cos(), b.sin());
        let pts = [[cx + ca * r0, cy + sa * r0, zf], [cx + ca * r1, cy + sa * r1, zf], [cx + cb * r1, cy + sb * r1, zf], [cx + cb * r0, cy + sb * r0, zf]];
        fr.poly(m, &pts, [0.0, 0.0, 1.0], p, &[1.0]);
        let mid = 0.5 * (a + b);
        let e = [[cx + ca * r1, cy + sa * r1, zf], [cx + ca * r1, cy + sa * r1, zf - d], [cx + cb * r1, cy + sb * r1, zf - d], [cx + cb * r1, cy + sb * r1, zf]];
        fr.poly(m, &e, [mid.cos(), mid.sin(), 0.0], p, &[1.0, 0.8, 0.8, 1.0]);
    }
}

/// Surface of revolution about the vertical axis through `c`. Profile points
/// (r, y, ao) are walked so that the outside lies on the right of travel in
/// the (r, y) plane (bottom -> top for outer walls, outer -> inner for tops).
#[allow(clippy::too_many_arguments)]
fn lathe(m: &mut Mesh, c: Vec3, prof: &[(f32, f32, f32)], segs: u32, a0: f32, a1: f32, p: &Paint, smooth: bool) {
    let np = prof.len();
    if np < 2 {
        return;
    }
    // per segment normals in (r, y)
    let segn: Vec<Vec2> = prof.windows(2).map(|w| Vec2::new(w[1].1 - w[0].1, -(w[1].0 - w[0].0)).normalize_or_zero()).collect();
    let full = (a1 - a0 - TAU).abs() < 1e-4;
    let _ = full;
    let emit_seg = |m: &mut Mesh, k: usize, n0: Vec2, n1: Vec2| {
        let (r0, y0, ao0) = prof[k];
        let (r1, y1, ao1) = prof[k + 1];
        let base = m.vertices.len() as u32;
        let vlen = Vec2::new(r1 - r0, y1 - y0).length();
        for i in 0..=segs {
            let a = a0 + (a1 - a0) * i as f32 / segs as f32;
            let (s, co) = a.sin_cos();
            let rm = 0.5 * (r0 + r1).max(0.3);
            let u = a * rm;
            let mut pa = *p;
            pa.ao = p.ao * ao0;
            m.vertex(c + Vec3::new(co * r0, y0, s * r0), Vec3::new(co * n0.x, n0.y, s * n0.x), Vec2::new(u, 0.0), &pa);
            pa.ao = p.ao * ao1;
            m.vertex(c + Vec3::new(co * r1, y1, s * r1), Vec3::new(co * n1.x, n1.y, s * n1.x), Vec2::new(u, vlen), &pa);
        }
        for i in 0..segs {
            let a = base + i * 2;
            // a: ring k at angle i, a+1: ring k+1 at angle i
            m.indices.extend_from_slice(&[a + 2, a, a + 1, a + 2, a + 1, a + 3]);
        }
    };
    for k in 0..np - 1 {
        let n = segn[k];
        if smooth {
            let n0 = if k > 0 { (segn[k - 1] + n).normalize_or_zero() } else { n };
            let n1 = if k + 1 < np - 1 { (segn[k + 1] + n).normalize_or_zero() } else { n };
            emit_seg(m, k, n0, n1);
        } else {
            emit_seg(m, k, n, n);
        }
    }
}

/// Ridge / hip / verge capping: a course of overlapping half-round coppo
/// tiles along a -> b (each tapers and laps over the next, bedded in mortar).
fn cap_line(m: &mut Mesh, a: Vec3, b: Vec3, w: f32, h: f32, p: &Paint) {
    let len = (b - a).length();
    if len < 0.05 {
        return;
    }
    let t = (b - a) / len;
    let u = (Vec3::Y - t * t.y).normalize_or_zero();
    let s = t.cross(u).normalize_or_zero();
    // mortar bed
    let d = u * -0.03;
    let mortar = Paint { mat: mat::DRESSED_STONE, color: [0.78, 0.74, 0.66, 1.0], aux: 0.0, ..*p };
    poly(m, &[a + s * w * 1.05 + d, b + s * w * 1.05 + d, b + u * h * 0.3 + s * w * 0.6, a + u * h * 0.3 + s * w * 0.6], &mortar, &[0.8]);
    poly(m, &[b - s * w * 1.05 + d, a - s * w * 1.05 + d, a + u * h * 0.3 - s * w * 0.6, b + u * h * 0.3 - s * w * 0.6], &mortar, &[0.8]);
    let tile_l = 0.42;
    let n = (len / (tile_l * 0.85)).ceil().max(1.0) as usize;
    let step = len / n as f32;
    let segs = 5;
    let mut hr = (a.x * 3.1 + a.z * 1.7).sin() * 1000.0;
    for k in 0..n {
        hr = (hr * 1.37 + 0.71).fract().abs();
        let p0 = a + t * (step * k as f32);
        let p1 = p0 + t * (step + 0.05);
        let (r0, r1) = (w * 1.0, w * 0.82);
        let tint = 0.88 + 0.22 * hr;
        let mut pk = *p;
        pk.color = [p.color[0] * tint, p.color[1] * tint, p.color[2] * tint, p.color[3]];
        let base = m.vertices.len() as u32;
        for j in 0..=segs {
            let th = PI * j as f32 / segs as f32;
            let dir = s * th.cos() + u * th.sin();
            let ao = 0.75 + 0.25 * th.sin();
            let mut pp = pk;
            pp.ao = p.ao * ao;
            m.vertex(p0 + d * 0.3 + s * th.cos() * r0 + u * th.sin() * r0 * (h / w), dir, Vec2::new(th * r0, 0.0), &pp);
            m.vertex(p1 + d * 0.3 + s * th.cos() * r1 + u * th.sin() * r1 * (h / w), dir, Vec2::new(th * r1, step), &pp);
        }
        for j in 0..segs as u32 {
            let q = base + j * 2;
            m.quad_idx(q, q + 1, q + 3, q + 2);
        }
        // open lower end of the tile, so the courses read as separate tiles
        let mut end: Vec<Vec3> = (0..=segs).map(|j| {
            let th = PI * j as f32 / segs as f32;
            p0 + d * 0.3 + s * th.cos() * r0 + u * th.sin() * r0 * (h / w)
        }).collect();
        end.push(p0 + d * 0.3);
        let mut dark = pk;
        dark.ao *= 0.5;
        poly_n(m, &end, -t, &dark, &[0.5]);
    }
}

/// Roof slab top + underside, given the top polygon (CCW from above).
fn roof_face(m: &mut Mesh, pts: &[Vec3], t: f32, tile: &Paint, under: &Paint, ao: &[f32]) {
    poly(m, pts, tile, ao);
    if tile.mat == mat::ROOF_TILE && tile.aux < 0.5 {
        crate::rooftile::record(pts, [tile.color[0], tile.color[1], tile.color[2]]);
    }
    let mut u: Vec<Vec3> = pts.iter().map(|p| *p - Vec3::Y * t).collect();
    u.reverse();
    poly(m, &u, under, &[0.45]);
}

struct RoofPaints {
    tile: Paint,
    cap: Paint,
    under: Paint,
    wall: Paint,
}

/// Gable roof: eave rectangle [x0,x1]x[z0,z1], ridge along local x.
/// `gable`: optional wall planes (wx0, wx1, wall half depth, wall top y) for the end triangles.
#[allow(clippy::too_many_arguments)]
fn roof_gable(m: &mut Mesh, fr: &Fr, x0: f32, x1: f32, z0: f32, z1: f32, ye: f32, tanp: f32, t: f32, gable: Option<(f32, f32, f32, f32)>, rp: &RoofPaints, ends: [bool; 2]) -> f32 {
    let zr = 0.5 * (z0 + z1);
    let yr = ye + (z1 - zr) * tanp;
    let p = |x: f32, y: f32, z: f32| fr.p(x, y, z);
    let ea = [0.88, 0.88, 1.0, 1.0];
    roof_face(m, &[p(x0, ye, z1), p(x1, ye, z1), p(x1, yr, zr), p(x0, yr, zr)], t, &rp.tile, &rp.under, &ea);
    roof_face(m, &[p(x1, ye, z0), p(x0, ye, z0), p(x0, yr, zr), p(x1, yr, zr)], t, &rp.tile, &rp.under, &ea);
    // fascia
    fr.quad(m, [[x0, ye - t, z1], [x1, ye - t, z1], [x1, ye, z1], [x0, ye, z1]], &rp.cap, [0.7, 0.7, 0.9, 0.9]);
    fr.quad(m, [[x1, ye - t, z0], [x0, ye - t, z0], [x0, ye, z0], [x1, ye, z0]], &rp.cap, [0.7, 0.7, 0.9, 0.9]);
    // rakes
    for (x, sx, on) in [(x1, 1.0f32, ends[1]), (x0, -1.0, ends[0])] {
        if !on {
            continue;
        }
        fr.poly(m, &[[x, ye - t, z1], [x, yr - t, zr], [x, yr, zr], [x, ye, z1]], [sx, 0.0, 0.0], &rp.cap, &[0.8]);
        fr.poly(m, &[[x, ye - t, z0], [x, ye, z0], [x, yr, zr], [x, yr - t, zr]], [sx, 0.0, 0.0], &rp.cap, &[0.8]);
        // verge caps along the rakes
        cap_line(m, p(x, ye, z1), p(x, yr, zr), 0.1, 0.08, &rp.cap);
        cap_line(m, p(x, ye, z0), p(x, yr, zr), 0.1, 0.08, &rp.cap);
    }
    if let Some((wx0, wx1, hd, ywall)) = gable {
        let yap = ywall + hd * tanp - 0.02;
        for (x, sx, on) in [(wx1, 1.0f32, ends[1]), (wx0, -1.0, ends[0])] {
            if on {
                fr.poly(m, &[[x, ywall, -hd], [x, ywall, hd], [x, yap, zr]], [sx, 0.0, 0.0], &rp.wall, &[0.75, 0.75, 0.55]);
            }
        }
    }
    cap_line(m, p(x0, yr, zr), p(x1, yr, zr), 0.16, 0.12, &rp.cap);
    yr
}

/// Hipped roof over eave rectangle [x0,x1]x[z0,z1] (ridge along the longer side).
#[allow(clippy::too_many_arguments)]
fn roof_hip(m: &mut Mesh, fr: &Fr, x0: f32, x1: f32, z0: f32, z1: f32, ye: f32, tanp: f32, t: f32, rp: &RoofPaints) -> f32 {
    if x1 - x0 < z1 - z0 {
        let f2 = fr.sub(0.0, 0.0, 0.0, FRAC_PI_2);
        // in f2: X' = -Z, Z' = X
        return roof_hip(m, &f2, -z1, -z0, x0, x1, ye, tanp, t, rp);
    }
    let hr = 0.5 * (z1 - z0);
    let zr = 0.5 * (z0 + z1);
    let (xr0, xr1) = (x0 + hr, x1 - hr);
    let yr = ye + hr * tanp;
    let p = |x: f32, y: f32, z: f32| fr.p(x, y, z);
    let ea = [0.88, 0.88, 1.0, 1.0];
    roof_face(m, &[p(x0, ye, z1), p(x1, ye, z1), p(xr1, yr, zr), p(xr0, yr, zr)], t, &rp.tile, &rp.under, &ea);
    roof_face(m, &[p(x1, ye, z0), p(x0, ye, z0), p(xr0, yr, zr), p(xr1, yr, zr)], t, &rp.tile, &rp.under, &ea);
    roof_face(m, &[p(x1, ye, z1), p(x1, ye, z0), p(xr1, yr, zr)], t, &rp.tile, &rp.under, &[0.88, 0.88, 1.0]);
    roof_face(m, &[p(x0, ye, z0), p(x0, ye, z1), p(xr0, yr, zr)], t, &rp.tile, &rp.under, &[0.88, 0.88, 1.0]);
    let f = [0.7, 0.7, 0.9, 0.9];
    fr.quad(m, [[x0, ye - t, z1], [x1, ye - t, z1], [x1, ye, z1], [x0, ye, z1]], &rp.cap, f);
    fr.quad(m, [[x1, ye - t, z0], [x0, ye - t, z0], [x0, ye, z0], [x1, ye, z0]], &rp.cap, f);
    fr.quad(m, [[x1, ye - t, z1], [x1, ye - t, z0], [x1, ye, z0], [x1, ye, z1]], &rp.cap, f);
    fr.quad(m, [[x0, ye - t, z0], [x0, ye - t, z1], [x0, ye, z1], [x0, ye, z0]], &rp.cap, f);
    cap_line(m, p(xr0, yr, zr), p(xr1, yr, zr), 0.16, 0.12, &rp.cap);
    for (a, b) in [((x0, z1), (xr0, zr)), ((x1, z1), (xr1, zr)), ((x0, z0), (xr0, zr)), ((x1, z0), (xr1, zr))] {
        cap_line(m, p(a.0, ye, a.1), p(b.0, yr, b.1), 0.13, 0.1, &rp.cap);
    }
    yr
}

/// Pyramid roof over a square/rect (frame centred), apex at `ya`.
fn roof_pyramid(m: &mut Mesh, fr: &Fr, hx: f32, hz: f32, ye: f32, ya: f32, rp: &RoofPaints) {
    let p = |x: f32, y: f32, z: f32| fr.p(x, y, z);
    let apex = p(0.0, ya, 0.0);
    let c = [p(-hx, ye, hz), p(hx, ye, hz), p(hx, ye, -hz), p(-hx, ye, -hz)];
    for i in 0..4 {
        poly(m, &[c[i], c[(i + 1) % 4], apex], &rp.tile, &[0.85, 0.85, 1.0]);
        cap_line(m, c[i], apex, 0.12, 0.09, &rp.cap);
    }
    poly(m, &[c[3], c[2], c[1], c[0]], &rp.under, &[0.5]);
}

// ============================================================================
// Occupancy grid and lot packing
// ============================================================================

const G_FREE: u32 = 0;
const G_STREET: u32 = 1;
const G_BLOCK: u32 = 2;
const G_LOT0: u32 = 10;

struct OccGrid {
    o: Vec2,
    n: usize,
    cell: f32,
    d: Vec<u32>,
    /// Frontage band: street index + 1 of the nearest street whose edge is within BAND m.
    band: Vec<u8>,
    bd: Vec<f32>,
}

const BAND: f32 = 5.8;

impl OccGrid {
    fn new(center: Vec2, half: f32, cell: f32) -> Self {
        let n = (2.0 * half / cell).ceil() as usize;
        Self { o: center - Vec2::splat(half), n, cell, d: vec![G_FREE; n * n], band: vec![0; n * n], bd: vec![f32::MAX; n * n] }
    }
    fn get(&self, p: Vec2) -> u32 {
        let q = (p - self.o) / self.cell;
        if q.x < 0.0 || q.y < 0.0 {
            return G_BLOCK;
        }
        let (i, j) = (q.x as usize, q.y as usize);
        if i >= self.n || j >= self.n {
            return G_BLOCK;
        }
        self.d[j * self.n + i]
    }
    fn center(&self, i: usize, j: usize) -> Vec2 {
        self.o + Vec2::new((i as f32 + 0.5) * self.cell, (j as f32 + 0.5) * self.cell)
    }
    fn range(&self, lo: Vec2, hi: Vec2) -> (usize, usize, usize, usize) {
        let a = ((lo - self.o) / self.cell).floor().max(Vec2::ZERO);
        let b = ((hi - self.o) / self.cell).ceil().min(Vec2::splat(self.n as f32 - 1.0));
        (a.x as usize, a.y as usize, b.x.max(0.0) as usize, b.y.max(0.0) as usize)
    }
    /// Visit cells whose centre is inside the oriented rectangle (shrunk by `shrink`).
    fn for_rect(&self, c: Vec2, fwd: Vec2, w: f32, d: f32, shrink: f32, mut f: impl FnMut(usize) -> bool) -> bool {
        let side = Vec2::new(fwd.y, -fwd.x);
        let hw = 0.5 * w - shrink;
        let hd = 0.5 * d - shrink;
        let ext = Vec2::new((side.x * hw).abs() + (fwd.x * hd).abs(), (side.y * hw).abs() + (fwd.y * hd).abs());
        let (i0, j0, i1, j1) = self.range(c - ext, c + ext);
        for j in j0..=j1 {
            for i in i0..=i1 {
                let q = self.center(i, j) - c;
                if q.dot(side).abs() <= hw && q.dot(fwd).abs() <= hd && !f(j * self.n + i) {
                    return false;
                }
            }
        }
        true
    }
    fn fits(&self, c: Vec2, fwd: Vec2, w: f32, d: f32, ignore: u32, own_band: u8) -> bool {
        let mut shared = 0usize;
        let mut total = 0usize;
        let ok = self.for_rect(c, fwd, w, d, 0.12, |k| {
            let v = self.d[k];
            let b = self.band[k];
            total += 1;
            if ignore >= G_LOT0 && v == ignore {
                shared += 1;
            }
            (v == G_FREE || (ignore >= G_LOT0 && v == ignore)) && (own_band == 0 || b == 0 || b == own_band)
        });
        // small wedge overlaps with the previous house of a curved row are tolerated
        ok && shared * 40 <= total
    }
    fn band_dist(&mut self, k: usize, e: f32, id: u8) {
        if (0.0..BAND).contains(&e) && e < self.bd[k] {
            self.bd[k] = e;
            self.band[k] = id;
        }
    }
    fn stamp_band(&mut self, a: Vec2, b: Vec2, hw: f32, id: u8) {
        let r = hw + BAND;
        let (i0, j0, i1, j1) = self.range(a.min(b) - Vec2::splat(r), a.max(b) + Vec2::splat(r));
        for j in j0..=j1 {
            for i in i0..=i1 {
                let p = self.center(i, j);
                let e = seg_dist(p, a, b) - hw;
                self.band_dist(j * self.n + i, e, id);
            }
        }
    }
    fn stamp(&mut self, c: Vec2, fwd: Vec2, w: f32, d: f32, id: u32, overwrite: bool) {
        let mut cells = Vec::new();
        self.for_rect(c, fwd, w, d, 0.0, |k| {
            cells.push(k);
            true
        });
        for k in cells {
            if overwrite || self.d[k] == G_FREE {
                self.d[k] = id;
            }
        }
    }
    fn stamp_capsule(&mut self, a: Vec2, b: Vec2, r: f32, id: u32) {
        let (i0, j0, i1, j1) = self.range(a.min(b) - Vec2::splat(r), a.max(b) + Vec2::splat(r));
        for j in j0..=j1 {
            for i in i0..=i1 {
                let p = self.center(i, j);
                if seg_dist(p, a, b) < r {
                    self.d[j * self.n + i] = id;
                }
            }
        }
    }
}

fn seg_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_squared().max(1e-6)).clamp(0.0, 1.0);
    (a + ab * t).distance(p)
}

fn v2(p: Vec3) -> Vec2 {
    Vec2::new(p.x, p.z)
}

struct Street {
    pts: Vec<Vec2>,
    cum: Vec<f32>,
    hw: f32,
    closed: bool,
    /// allowed sides (+1 = left normal, -1 = right normal)
    sides: Vec<f32>,
}

impl Street {
    fn new(pts: Vec<Vec2>, hw: f32, closed: bool) -> Self {
        let mut cum = vec![0.0];
        let n = pts.len();
        let segs = if closed { n } else { n - 1 };
        for i in 0..segs {
            let l = pts[i].distance(pts[(i + 1) % n]);
            cum.push(cum.last().copied().unwrap_or(0.0) + l);
        }
        Self { pts, cum, hw, closed, sides: vec![1.0, -1.0] }
    }
    fn len(&self) -> f32 {
        self.cum.last().copied().unwrap_or(0.0)
    }
    fn at(&self, s: f32) -> (Vec2, Vec2) {
        let l = self.len();
        let s = if self.closed { s.rem_euclid(l) } else { s.clamp(0.0, l) };
        let n = self.pts.len();
        let mut k = self.cum.partition_point(|c| *c <= s).saturating_sub(1);
        k = k.min(self.cum.len() - 2);
        let a = self.pts[k];
        let b = self.pts[(k + 1) % n];
        let seg = (self.cum[k + 1] - self.cum[k]).max(1e-5);
        let t = ((s - self.cum[k]) / seg).clamp(0.0, 1.0);
        // tangent: blend with neighbours for smooth curvature
        let dir = (b - a).normalize_or_zero();
        (a.lerp(b, t), dir)
    }
}

/// A planned house footprint.
#[derive(Clone, Copy, Debug)]
struct HLot {
    c: Vec2,
    fwd: Vec2,
    w: f32,
    d: f32,
    floors: u32,
    seed: u64,
    id: u32,
    /// Distance from the plaza centre.
    r: f32,
    annex: bool,
    var: HouseVariant,
}

/// Regional house type for `build_house`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HouseVariant {
    /// Hill-town row house (stucco or limestone, terracotta roofs).
    Town,
    /// Harbour house: brighter painted plaster, tiled roofs, more shops.
    Harbour,
    /// Harbour-front house with a ground-floor arcade (portico) and a cafe or shop behind it.
    Arcade,
    /// Whitewashed Cycladic cube: flat roof terrace, blue doors and shutters.
    Cyclades,
}

struct TownPlan {
    lots: Vec<HLot>,
    grid: OccGrid,
    streets: Vec<Street>,
    /// Gate: position on the wall line, street direction (outward), wall arc parameter.
    gates: Vec<(Vec2, Vec2)>,
    wall_r: Vec<f32>,
}

/// Wall radius around the plaza at angle `a` (wall points are uniform in angle).
fn wall_radius(wall_r: &[f32], a: f32) -> f32 {
    let n = wall_r.len();
    let f = a.rem_euclid(TAU) / TAU * n as f32;
    let i = f.floor() as usize % n;
    let t = f - f.floor();
    wall_r[i] * (1.0 - t) + wall_r[(i + 1) % n] * t
}

fn church_frame(lay: &Layout) -> Fr {
    let t = &lay.town;
    let fwd = Vec2::new(t.church_yaw.sin(), t.church_yaw.cos());
    Fr::new(Vec3::new(t.church.x, 0.0, t.church.z), fwd)
}

fn plan_town(lay: &Layout) -> TownPlan {
    let t = &lay.town;
    let p2 = v2(t.plaza);
    let pr = t.plaza_radius;
    let mut grid = OccGrid::new(p2, t.radius + 22.0, 0.25);

    // wall radius table
    let wall_r: Vec<f32> = t.wall.iter().map(|w| v2(*w).distance(p2)).collect();

    // streets
    let mut streets = Vec::new();
    {
        let mut rim = Vec::new();
        for k in 0..64 {
            let a = k as f32 / 64.0 * TAU;
            rim.push(p2 + Vec2::new(a.cos(), a.sin()) * pr);
        }
        let mut s = Street::new(rim, PLAZA_RIM_HW, true);
        // outward side only: for a CCW circle the left normal points inward
        s.sides = vec![-1.0];
        streets.push(s);
    }
    for r in &t.radials {
        streets.push(Street::new(r.iter().map(|p| v2(*p)).collect(), RADIAL_HW, false));
    }
    for r in &t.rings {
        streets.push(Street::new(r.iter().map(|p| v2(*p)).collect(), RING_HW, true));
    }

    // --- blocked areas
    let n = grid.n;
    for j in 0..n {
        for i in 0..n {
            let c = grid.center(i, j);
            let d = c - p2;
            let r = d.length();
            let k = j * n + i;
            grid.band_dist(k, r - pr - PLAZA_RIM_HW, 1);
            if r < pr + PLAZA_RIM_HW {
                grid.d[k] = G_STREET;
            } else if r > wall_radius(&wall_r, d.y.atan2(d.x)) - WALL_MARGIN {
                grid.d[k] = G_BLOCK;
            }
        }
    }
    for (si, st) in streets.iter().enumerate().skip(1) {
        let np = st.pts.len();
        let segs = if st.closed { np } else { np - 1 };
        for i in 0..segs {
            grid.stamp_capsule(st.pts[i], st.pts[(i + 1) % np], st.hw, G_STREET);
            grid.stamp_band(st.pts[i], st.pts[(i + 1) % np], st.hw, si as u8 + 1);
        }
    }
    // church plot
    let cf = church_frame(lay);
    let cc = v2(cf.p(1.0, 0.0, -1.2));
    grid.stamp(cc, v2(cf.z), 27.0, 30.0, G_BLOCK, true);

    // gates: where each radial crosses the wall
    let mut gates = Vec::new();
    for r in &t.radials {
        for w in r.windows(2) {
            let (a, b) = (v2(w[0]), v2(w[1]));
            let fa = a.distance(p2) - wall_radius(&wall_r, (a - p2).y.atan2((a - p2).x));
            let fb = b.distance(p2) - wall_radius(&wall_r, (b - p2).y.atan2((b - p2).x));
            if fa <= 0.0 && fb > 0.0 {
                let tt = fa / (fa - fb);
                gates.push((a.lerp(b, tt), (b - a).normalize()));
                break;
            }
        }
    }

    // --- pack lots along streets
    let mut lots: Vec<HLot> = Vec::new();
    let mut rng = Rng::new(0x70_57_11);
    let pass_cfg: [(f32, f32, f32, f32, f32); 2] = [(4.8, 9.0, 7.5, 12.0, 0.9), (4.2, 6.5, 6.0, 10.0, 0.5)];
    for (pass, &(wmin, wmax, dmin, dmax, step)) in pass_cfg.iter().enumerate() {
        let nstreets = streets.len();
        let n_rings = t.rings.len();
        // rings first (continuous frontage), then the plaza rim, then the radials
        let order: Vec<usize> = std::iter::once(0).chain(nstreets - n_rings..nstreets).chain(1..nstreets - n_rings).collect();
        for &si in &order {
            let st = &streets[si];
            for &side in &st.sides {
                let mut s = if pass == 0 { rng.range(0.0, 2.0) } else { 0.0 };
                let mut prev = 0u32;
                let mut prev_floors = 0u32;
                let end = st.len() - if st.closed { 0.0 } else { 2.0 };
                while s < end {
                    let w = wmin + (wmax - wmin) * rng.f().powf(1.2);
                    let d = rng.range(dmin, dmax);
                    let mut placed = false;
                    let mut cands: Vec<(f32, f32)> = Vec::new();
                    for fw in [1.0f32, 0.75, 0.55] {
                        let w2 = (w * fw).max(wmin.min(4.5));
                        let mut d2 = d;
                        while d2 >= 4.6 {
                            cands.push((w2, d2));
                            d2 -= 0.8;
                        }
                    }
                    for (w2, d2) in cands {
                        let (p, tg) = st.at(s + w2 * 0.5);
                        let nrm = Vec2::new(-tg.y, tg.x) * side;
                        let front = p + nrm * (st.hw + SETBACK);
                        let c = front + nrm * (0.5 * d2);
                        let fwd = -nrm;
                        if !grid.fits(c, fwd, w2, d2, prev, if pass == 0 && si > 0 { si as u8 + 1 } else { 0 }) {
                            continue;
                        }
                        // terrain sanity: not too steep across the lot
                        let side_v = Vec2::new(fwd.y, -fwd.x);
                        let mut lo = f32::MAX;
                        let mut hi = f32::MIN;
                        for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                            let q = c + side_v * (sx * 0.5 * w2) + fwd * (sz * 0.5 * d2);
                            let h = lay.h(q.x, q.y);
                            lo = lo.min(h);
                            hi = hi.max(h);
                        }
                        if hi - lo > 4.5 {
                            continue;
                        }
                        let id = G_LOT0 + lots.len() as u32;
                        grid.stamp(c, fwd, w2, d2, id, false);
                        let r = c.distance(p2);
                        let base = if r < 36.0 {
                            3.5
                        } else if r < 62.0 {
                            2.9
                        } else {
                            2.45
                        };
                        let mut floors = (base + rng.range(-0.9, 0.9)).round().clamp(2.0, 4.0) as u32;
                        if floors == prev_floors && rng.f() < 0.6 {
                            floors = if floors >= 4 || (floors == 3 && rng.f() < 0.5) { floors - 1 } else { floors + 1 };
                        }
                        prev_floors = floors;
                        lots.push(HLot {
                            c,
                            fwd,
                            w: w2,
                            d: d2,
                            floors,
                            seed: (si as u64) << 40 ^ (lots.len() as u64 * 7919) ^ 0x51ED,
                            id,
                            r,
                            annex: false,
                            var: HouseVariant::Town,
                        });
                        prev = id;
                        s += w2 + if rng.f() < 0.7 { 0.0 } else { rng.range(0.0, 0.15) };
                        placed = true;
                        break;
                    }
                    if !placed {
                        s += step;
                        prev = 0;
                        prev_floors = 0;
                    }
                }
            }
        }
    }

    // --- back-to-back houses facing the courtyards behind the street rows
    let n_front = lots.len();
    for k in 0..n_front {
        let l = lots[k];
        let mut r2 = Rng::new(l.seed ^ 0xB2B);
        let side_v = Vec2::new(l.fwd.y, -l.fwd.x);
        let fwd = -l.fwd;
        let mut done = false;
        for w in [r2.range(5.0, 8.0), 5.0, 4.3] {
            if done {
                break;
            }
            let w = w.min(l.w + 1.5);
            for off in [0.0f32, -0.5 * (l.w - w), 0.5 * (l.w - w)] {
                if done {
                    break;
                }
                let mut d = r2.range(6.5, 9.5);
                while d >= 5.0 {
                    let c = l.c - l.fwd * (0.5 * l.d + 0.5 * d) + side_v * off;
                    // a small courtyard must stay open in front of it
                    let court = c + fwd * (0.5 * d + 1.6);
                    if grid.fits(c, fwd, w, d, l.id, 0) && grid.fits(court, fwd, w * 0.8, 3.0, 0, 0) {
                        let id = G_LOT0 + lots.len() as u32;
                        grid.stamp(c, fwd, w, d, id, false);
                        let floors = (2.0 + r2.f() * 1.6).floor().clamp(2.0, l.floors.max(2) as f32) as u32;
                        lots.push(HLot { c, fwd, w, d, floors, seed: l.seed ^ 0xB2B2_0000, id, r: c.distance(p2), annex: false, var: HouseVariant::Town });
                        done = true;
                        break;
                    }
                    d -= 1.0;
                }
            }
        }
    }

    // --- rear annexes stepping into the courtyards
    let n_main = lots.len();
    for k in 0..n_main {
        let l = lots[k];
        let mut r2 = Rng::new(l.seed ^ 0xA22E);
        if r2.f() > 0.55 || l.floors < 2 {
            continue;
        }
        let wa = l.w * r2.range(0.45, 0.85);
        let da = r2.range(3.0, 5.5);
        let side_v = Vec2::new(l.fwd.y, -l.fwd.x);
        let off = (l.w - wa) * 0.5 * if r2.f() < 0.5 { -1.0 } else { 1.0 };
        let c = l.c - l.fwd * (0.5 * l.d + 0.5 * da) + side_v * off;
        if !grid.fits(c, l.fwd, wa, da, l.id, 0) {
            continue;
        }
        let id = G_LOT0 + lots.len() as u32;
        grid.stamp(c, l.fwd, wa, da, id, false);
        let floors = (l.floors - 1).clamp(1, 2);
        let floors = if floors == 2 && r2.f() < 0.5 { 1 } else { floors };
        lots.push(HLot { c, fwd: l.fwd, w: wa, d: da, floors, seed: l.seed ^ 0xABCD_EF01, id, r: c.distance(p2), annex: true, var: HouseVariant::Town });
    }

    TownPlan { lots, grid, streets, gates, wall_r }
}

// ============================================================================
// Houses
// ============================================================================

const PLASTERS: [[f32; 3]; 14] = [
    [0.93, 0.90, 0.83], // warm white
    [0.95, 0.93, 0.88], // white
    [0.91, 0.87, 0.78], // off white
    [0.92, 0.84, 0.68], // cream
    [0.90, 0.80, 0.62], // cream
    [0.87, 0.75, 0.55], // sand
    [0.84, 0.66, 0.40], // ochre
    [0.80, 0.58, 0.34], // deep ochre
    [0.93, 0.74, 0.58], // pale apricot
    [0.90, 0.68, 0.52], // apricot
    [0.86, 0.68, 0.64], // faded rose
    [0.74, 0.78, 0.76], // pale grey green
    [0.90, 0.85, 0.62], // pale yellow
    [0.80, 0.72, 0.70], // faded mauve
];
const PLASTER_W: [f32; 14] = [3.0, 2.0, 2.0, 2.5, 2.0, 2.0, 1.4, 0.8, 1.6, 1.2, 0.8, 0.5, 1.0, 0.4];

const SHUTTERS: [[f32; 3]; 10] = [
    [0.10, 0.26, 0.14], // green
    [0.06, 0.16, 0.09], // dark green
    [0.30, 0.40, 0.30], // faded grey green
    [0.09, 0.21, 0.38], // blue
    [0.30, 0.46, 0.56], // faded light blue
    [0.30, 0.17, 0.08], // brown
    [0.18, 0.10, 0.05], // dark brown
    [0.44, 0.13, 0.08], // faded red
    [0.08, 0.28, 0.28], // teal
    [0.62, 0.60, 0.55], // weathered grey
];

/// Terracotta tints: fresh orange, sun bleached, aged brown, lichen grey, deep red.
const ROOF_TINTS: [[f32; 3]; 7] = [
    [1.0, 0.96, 0.92],
    [1.0, 0.96, 0.92],
    [1.05, 1.0, 0.9],
    [1.08, 1.02, 0.98],
    [0.82, 0.72, 0.64],
    [0.86, 0.84, 0.80],
    [0.95, 0.80, 0.72],
];

const STONES: [[f32; 3]; 4] = [[0.92, 0.88, 0.80], [0.88, 0.83, 0.72], [0.84, 0.80, 0.74], [0.95, 0.92, 0.86]];

const AWNINGS: [[f32; 3]; 6] = [[0.85, 0.80, 0.68], [0.12, 0.28, 0.16], [0.45, 0.08, 0.08], [0.10, 0.16, 0.35], [0.80, 0.55, 0.20], [0.70, 0.30, 0.20]];

fn pick_weighted(rng: &mut Rng, w: &[f32]) -> usize {
    let tot: f32 = w.iter().sum();
    let mut x = rng.f() * tot;
    for (i, wi) in w.iter().enumerate() {
        if x < *wi {
            return i;
        }
        x -= wi;
    }
    w.len() - 1
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RoofKind {
    Hip,
    Gable,
    GableFront,
    Terrace,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum OpKind {
    Window,
    Door,
    Shop,
    French,
}

#[derive(Clone, Copy, Debug)]
struct Op {
    xa: f32,
    xb: f32,
    ya: f32,
    yb: f32,
    kind: OpKind,
    /// 0 none, 1 open, 2 closed, 3 one open one closed
    shut: u8,
    flower: bool,
    awning: bool,
    /// Round-headed (semicircular) opening: yb is the crown of the arch.
    arch: bool,
}

struct Style {
    wall: Paint,
    stone: Paint,
    stone_dark: Paint,
    shutter: Paint,
    door: Paint,
    frame: Paint,
    glass: Paint,
    metal: Paint,
    surrounds: bool,
    quoins: bool,
    plinth: bool,
    is_stone: bool,
}

struct HouseSink<'a> {
    m: &'a mut Mesh,
    lanterns: &'a mut Vec<Instance>,
    /// PCG scatter anchors for plants and props (townlife.rs).
    life: &'a mut Vec<Anchor>,
}

/// Exposure of a lot's sides: [left (-x), right (+x), back (-z)].
fn exposure(plan: &TownPlan, l: &HLot) -> [bool; 3] {
    let side = Vec2::new(l.fwd.y, -l.fwd.x);
    let own = |v: u32| v == l.id;
    let open = |v: u32| v < G_LOT0;
    let mut e = [false; 3];
    for (k, sx) in [(0usize, -1.0f32), (1, 1.0)] {
        let mut cnt = 0;
        for f in [-0.3f32, 0.0, 0.3] {
            let q = l.c + side * (sx * (0.5 * l.w + 0.45)) + l.fwd * (f * l.d);
            let v = plan.grid.get(q);
            if open(v) && !own(v) {
                cnt += 1;
            }
        }
        e[k] = cnt >= 2;
    }
    let mut cnt = 0;
    for f in [-0.3f32, 0.0, 0.3] {
        let q = l.c - l.fwd * (0.5 * l.d + 0.45) + side * (f * l.w);
        if open(plan.grid.get(q)) {
            cnt += 1;
        }
    }
    e[2] = cnt >= 2;
    e
}

/// Harbour fronts: saturated lime washes (ochre, oxblood, rose, sky, mint, cream).
const HARBOUR_PLASTERS: [[f32; 3]; 11] = [
    [0.90, 0.68, 0.30], // ochre yellow
    [0.93, 0.80, 0.45], // straw
    [0.74, 0.36, 0.24], // pompeian red
    [0.88, 0.58, 0.50], // salmon
    [0.92, 0.72, 0.68], // rose
    [0.62, 0.74, 0.80], // sky blue
    [0.66, 0.78, 0.64], // mint
    [0.94, 0.90, 0.80], // cream
    [0.95, 0.93, 0.88], // white
    [0.84, 0.56, 0.32], // burnt orange
    [0.86, 0.80, 0.56], // pale yellow
];
const HARBOUR_PLASTER_W: [f32; 11] = [2.0, 1.6, 1.0, 1.4, 1.2, 0.8, 0.7, 1.6, 1.0, 0.9, 1.2];

/// Cycladic paint for doors, shutters and domes: cobalt, aegean, turquoise,
/// the odd green or oxblood.
const CYC_PAINTS: [[f32; 3]; 6] = [[0.04, 0.17, 0.50], [0.06, 0.26, 0.62], [0.05, 0.42, 0.55], [0.12, 0.32, 0.70], [0.10, 0.30, 0.16], [0.38, 0.08, 0.06]];
const CYC_PAINT_W: [f32; 6] = [3.0, 3.0, 1.4, 1.6, 0.6, 0.5];
/// Lime whitewash.
const WHITEWASH: [f32; 3] = [0.96, 0.955, 0.93];

fn make_style_var(rng: &mut Rng, annex_of: Option<&Style>, var: HouseVariant) -> Style {
    match var {
        HouseVariant::Town => make_style(rng, annex_of),
        HouseVariant::Harbour | HouseVariant::Arcade => {
            let mut st = make_style(rng, annex_of);
            if !st.is_stone || rng.f() < 0.6 {
                let c = HARBOUR_PLASTERS[pick_weighted(rng, &HARBOUR_PLASTER_W)];
                st.wall = paint(mat::PLASTER, jitter(rng, c, 0.05, 0.03));
                st.is_stone = false;
            }
            // harbour shutters: mostly green, some teal and blue
            let sh = *rng.pick(&[[0.10f32, 0.26, 0.14], [0.06, 0.20, 0.10], [0.08, 0.28, 0.28], [0.09, 0.21, 0.38], [0.10, 0.26, 0.14]]);
            st.shutter = paint(mat::LOUVRE, jitter(rng, sh, 0.12, 0.08));
            st.surrounds = rng.f() < 0.55;
            st
        }
        HouseVariant::Cyclades => {
            let w = jitter(rng, WHITEWASH, 0.02, 0.01);
            let c = CYC_PAINTS[pick_weighted(rng, &CYC_PAINT_W)];
            let c2 = if rng.f() < 0.75 { c } else { CYC_PAINTS[pick_weighted(rng, &CYC_PAINT_W)] };
            Style {
                wall: paint(mat::PLASTER, w),
                // sills, copings and steps are whitewashed too
                stone: paint(mat::PLASTER, mul3(w, 0.98)),
                stone_dark: paint(mat::PLASTER, [0.80, 0.80, 0.78]),
                shutter: paint(mat::LOUVRE, jitter(rng, c2, 0.1, 0.05)),
                door: paint(mat::WOOD_PAINT, jitter(rng, c, 0.1, 0.05)),
                frame: { let fc = if rng.f() < 0.7 { [0.92, 0.92, 0.9] } else { c }; paint(mat::WOOD_PAINT, jitter(rng, fc, 0.04, 0.02)) },
                glass: paint(mat::GLASS_DARK, jitter(rng, [1.0, 1.0, 1.0], 0.1, 0.03)),
                metal: paint(mat::IRON, [0.035, 0.035, 0.033]),
                surrounds: false,
                quoins: false,
                plinth: rng.f() < 0.5,
                is_stone: false,
            }
        }
    }
}

fn make_style(rng: &mut Rng, annex_of: Option<&Style>) -> Style {
    let is_stone = rng.f() < 0.17;
    let wall = if let Some(s) = annex_of {
        let mut p = s.wall;
        if rng.f() < 0.4 {
            let c = PLASTERS[pick_weighted(rng, &PLASTER_W)];
            p.color = [c[0], c[1], c[2], 1.0];
            p.mat = mat::PLASTER;
        }
        p
    } else if is_stone {
        { let c = *rng.pick(&STONES); paint(mat::ASHLAR, jitter(rng, c, 0.06, 0.03)) }
    } else {
        let c = PLASTERS[pick_weighted(rng, &PLASTER_W)];
        paint(mat::PLASTER, jitter(rng, c, 0.05, 0.03))
    };
    let sc0 = *rng.pick(&STONES);
    let stone_c = jitter(rng, sc0, 0.05, 0.02);
    let sh = *rng.pick(&SHUTTERS);
    let shutter = paint(mat::LOUVRE, jitter(rng, sh, 0.12, 0.08));
    let door_c = if rng.f() < 0.5 { jitter(rng, sh, 0.1, 0.05) } else { jitter(rng, [0.24, 0.13, 0.06], 0.25, 0.1) };
    let frame_c = if rng.f() < 0.6 { jitter(rng, [0.86, 0.84, 0.78], 0.05, 0.02) } else { jitter(rng, sh, 0.1, 0.05) };
    Style {
        wall,
        stone: paint(mat::DRESSED_STONE, stone_c),
        stone_dark: paint(mat::DRESSED_STONE, mul3(stone_c, 0.9)),
        shutter,
        door: paint(mat::WOOD_PAINT, door_c),
        frame: paint(mat::WOOD_PAINT, frame_c),
        glass: paint(mat::GLASS_DARK, jitter(rng, [1.0, 1.0, 1.0], 0.1, 0.03)),
        metal: paint(mat::IRON, [0.035, 0.035, 0.033]),
        surrounds: is_stone || rng.f() < 0.38,
        quoins: !is_stone && rng.f() < 0.3,
        plinth: rng.f() < 0.75,
        is_stone,
    }
}

fn build_house(sink: &mut HouseSink, lay: &Layout, plan: &TownPlan, l: &HLot) {
    let mut rng = Rng::new(l.seed);
    let m = &mut *sink.m;
    let fr = Fr::new(Vec3::new(l.c.x, 0.0, l.c.y), l.fwd);
    let (hw, hd) = (0.5 * l.w, 0.5 * l.d);
    let expo = exposure(plan, l);
    let mut st = make_style_var(&mut rng, None, l.var);
    let cyc = l.var == HouseVariant::Cyclades;
    let arcade = l.var == HouseVariant::Arcade && !l.annex;

    // ground
    let mut gmin = f32::MAX;
    for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.0)] {
        let q = fr.p(sx * hw, 0.0, sz * hd);
        gmin = gmin.min(lay.h(q.x, q.z));
    }
    let gfront = {
        let q = fr.p(0.0, 0.0, hd + 0.4);
        let a = fr.p(-hw * 0.8, 0.0, hd + 0.4);
        let b = fr.p(hw * 0.8, 0.0, hd + 0.4);
        lay.h(q.x, q.z).max(lay.h(a.x, a.z)).max(lay.h(b.x, b.z))
    };
    let y_f = if l.annex { lay.h(l.c.x, l.c.y) + 0.1 } else { gfront + 0.12 };
    let y_base = gmin.min(y_f) - 0.4;
    let fh = rng.range(2.85, 3.2);
    let shop_ok = !l.annex && (l.r < 60.0 || arcade);
    let gf_h = if shop_ok { rng.range(3.3, 3.8) } else { rng.range(2.9, 3.3) };
    let floors = l.floors.max(1);
    let floor_y = |i: u32| if i == 0 { y_f } else { y_f + gf_h + (i - 1) as f32 * fh };
    let roof_kind = {
        let x = rng.f();
        if cyc {
            RoofKind::Terrace
        } else if l.var != HouseVariant::Town && !l.annex {
            if x < 0.45 {
                RoofKind::Hip
            } else if x < 0.75 {
                RoofKind::Gable
            } else if x < 0.9 {
                RoofKind::GableFront
            } else {
                RoofKind::Terrace
            }
        } else if l.annex {
            if x < 0.55 {
                RoofKind::Terrace
            } else if x < 0.8 {
                RoofKind::Hip
            } else {
                RoofKind::Gable
            }
        } else if x < 0.50 {
            RoofKind::Hip
        } else if x < 0.80 {
            RoofKind::Gable
        } else if x < 0.91 {
            RoofKind::GableFront
        } else {
            RoofKind::Terrace
        }
    };
    let terrace = roof_kind == RoofKind::Terrace;
    let ytop = floor_y(floors) + rng.range(0.1, 0.6);
    let ywall = if terrace { ytop + 0.95 } else { ytop };
    // weathering inputs: street level (rising damp, splash) and eave (drip streaks)
    st.wall = wall_paint(st.wall, y_f, ywall);
    st.stone = wall_paint(st.stone, y_f, ywall);
    st.stone_dark = wall_paint(st.stone_dark, y_f, ywall);
    let wall_p = st.wall;

    let tall = floors >= 3;
    let g_ao = if tall { 0.55 } else { 0.66 };
    let top_ao = if terrace { 0.92 } else { 0.62 };
    let aof = move |y: f32| {
        let a = ((y - y_f + 0.3) / 2.6).clamp(0.0, 1.0);
        let lo = g_ao + (1.0 - g_ao) * a;
        let b = ((ywall - y) / 1.0).clamp(0.0, 1.0);
        lo * (top_ao + (1.0 - top_ao) * b)
    };

    // ---------------- front openings
    let mut ops: Vec<Op> = Vec::new();
    if !l.annex {
        let pitch = rng.range(1.9, 2.5);
        let ncol = (((l.w - 0.9) / pitch).floor() as usize).clamp(1, 4);
        let span = l.w - 0.9;
        let cols: Vec<f32> = (0..ncol).map(|i| -0.5 * span + span * (i as f32 + 0.5) / ncol as f32).collect();
        let ww = rng.range(0.82, 1.05);
        let wh = rng.range(1.3, 1.6);
        let door_col = (rng.next_u64() % ncol as u64) as usize;
        let shop = shop_ok && ncol >= 2 && rng.f() < 0.55;
        let shutter_mode = |rng: &mut Rng| -> u8 {
            let x = rng.f();
            if x < 0.52 {
                1
            } else if x < 0.80 {
                2
            } else if x < 0.92 {
                3
            } else {
                0
            }
        };
        // ground floor
        for (i, cx) in cols.iter().enumerate() {
            let jit = rng.range(-0.12, 0.12);
            if i == door_col {
                let dw = rng.range(1.0, 1.3);
                let dh = rng.range(2.25, 2.6).min(gf_h - 0.45);
                // a third of the doors are round-headed under a stone arch
                let arch = (l.seed >> 9) % 100 < 34 && dh + 0.4 < gf_h - 0.3;
                let top = if arch { y_f + dh + 0.4 } else { y_f + dh };
                ops.push(Op { xa: cx - dw * 0.5 + jit, xb: cx + dw * 0.5 + jit, ya: y_f, yb: top, kind: OpKind::Door, shut: 0, flower: false, awning: false, arch });
            } else if shop {
                let sw = ((span / ncol as f32) - 0.55).min(2.6).max(1.2);
                ops.push(Op { xa: cx - sw * 0.5, xb: cx + sw * 0.5, ya: y_f + 0.12, yb: y_f + (gf_h - 0.6).min(2.7), kind: OpKind::Shop, shut: 0, flower: false, awning: rng.f() < 0.55, arch: false });
            } else {
                let w2 = ww * 0.9;
                ops.push(Op { xa: cx - w2 * 0.5 + jit, xb: cx + w2 * 0.5 + jit, ya: y_f + 1.05, yb: y_f + 1.05 + wh * 0.85, kind: OpKind::Window, shut: if rng.f() < 0.5 { 2 } else { 0 }, flower: false, awning: false, arch: false });
            }
        }
        // upper floors
        let bal_floor = if floors >= 2 && rng.f() < 0.33 { 1 + (rng.next_u64() % (floors as u64 - 1).max(1)) as u32 } else { 99 };
        let bal_col = (rng.next_u64() % ncol as u64) as usize;
        let irregular = rng.f() < 0.2;
        for fl in 1..floors {
            let y0 = floor_y(fl);
            let attic = fl == floors - 1 && floors >= 3 && rng.f() < 0.3;
            for (i, cx) in cols.iter().enumerate() {
                let jit = if irregular { rng.range(-0.25, 0.25) } else { 0.0 };
                let cx = cx + jit;
                if fl == bal_floor && i == bal_col {
                    let fw = ww + 0.15;
                    ops.push(Op { xa: cx - fw * 0.5, xb: cx + fw * 0.5, ya: y0 + 0.02, yb: y0 + 2.25, kind: OpKind::French, shut: 1, flower: false, awning: false, arch: false });
                    continue;
                }
                let h = if attic { wh * 0.7 } else { wh };
                let sill = y0 + if attic { 0.95 } else { 0.85 };
                let sm = shutter_mode(&mut rng);
                ops.push(Op { xa: cx - ww * 0.5, xb: cx + ww * 0.5, ya: sill, yb: sill + h, kind: OpKind::Window, shut: sm, flower: sm == 1 && rng.f() < 0.22, awning: false, arch: false });
            }
        }
    }

    // ---------------- walls
    let ff = fr.sub(0.0, 0.0, hd, 0.0);
    // ground-floor arcade: the shop fronts sit `ad` back behind a row of arches
    let (ad, wt) = (2.6f32, 0.45f32);
    let yc = y_f + gf_h;
    if arcade {
        let (gops, uops): (Vec<Op>, Vec<Op>) = ops.iter().partition(|o| o.ya < yc - 0.3);
        let fpb = fr.sub(0.0, 0.0, hd - ad, 0.0);
        let gholes: Vec<[f32; 4]> = gops.iter().map(|o| [o.xa, o.xb, o.ya, o.yb]).collect();
        facade(m, &fpb, -hw, hw, y_f - 0.05, yc, &gholes, &wall_p, &aof);
        for op in &gops {
            opening(m, &fpb, op, &st, &wall_p, &mut rng, lay, l, sink.lanterns, sink.life, &aof);
        }
        // arches on piers along the front
        let nb = ((l.w - 0.4) / 3.3).round().max(1.0) as usize;
        let bay = l.w / nb as f32;
        let rr = ((bay - 0.6) * 0.5).min((yc - 0.35 - y_f - 1.8).max(0.6));
        let ys = yc - 0.32 - rr;
        let mut holes: Vec<[f32; 4]> = uops.iter().map(|o| [o.xa, o.xb, o.ya, o.yb]).collect();
        for b in 0..nb {
            let cx = -hw + bay * (b as f32 + 0.5);
            holes.push([cx - rr, cx + rr, y_f, ys + rr]);
        }
        facade(m, &ff, -hw, hw, y_base, ywall, &holes, &wall_p, &aof);
        for b in 0..nb {
            let cx = -hw + bay * (b as f32 + 0.5);
            spandrel(m, &ff, cx, ys, rr, rr, 0.0, true, &wall_p, 10);
            intrados(m, &ff, cx, ys, rr, -wt, 0.0, &wall_p, 10, 0.6);
            ff.quad(m, [[cx - rr, y_f, 0.0], [cx - rr, y_f, -wt], [cx - rr, ys, -wt], [cx - rr, ys, 0.0]], &wall_p, [0.8, 0.6, 0.7, 0.9]);
            ff.quad(m, [[cx + rr, y_f, -wt], [cx + rr, y_f, 0.0], [cx + rr, ys, 0.0], [cx + rr, ys, -wt]], &wall_p, [0.6, 0.8, 0.9, 0.7]);
            // dressed impost blocks and a keystone
            for x in [cx - rr, cx + rr] {
                fbox(m, &ff, [x - 0.3, ys - 0.16, -wt - 0.03], [x + 0.3, ys, 0.04], &st.stone, PZ | NZ | PY | NY | PX | NX, 0.85, 1.0);
            }
            fbox(m, &ff, [cx - 0.12, ys + rr - 0.06, -0.02], [cx + 0.12, ys + rr + 0.26, 0.05], &st.stone, PZ | PY | PX | NX, 0.9, 1.0);
            // a cafe table under some arches
            if rng.f() < 0.55 && ad - wt > 1.9 {
                let p = ff.p(cx + rng.range(-0.3, 0.3), y_f, -wt - (ad - wt) * 0.5);
                cafe_table_opt(m, p, &mut rng, false);
            }
        }
        for op in &uops {
            opening(m, &ff, op, &st, &wall_p, &mut rng, lay, l, sink.lanterns, sink.life, &aof);
        }
        // portico floor (stone flags), ceiling, a hanging lamp per bay
        fr.poly(m, &[[-hw, y_f, hd - ad], [hw, y_f, hd - ad], [hw, y_f, hd - 0.02], [-hw, y_f, hd - 0.02]], [0.0, 1.0, 0.0], &paint(mat::FLAG_WASHED, [0.95, 0.92, 0.86]).aux(0.0), &[0.7]);
        fr.poly(m, &[[-hw, yc, hd - ad], [hw, yc, hd - ad], [hw, yc, hd - wt], [-hw, yc, hd - wt]], [0.0, -1.0, 0.0], &wall_p, &[0.5]);
    } else {
        let holes: Vec<[f32; 4]> = ops.iter().map(|o| [o.xa, o.xb, o.ya, o.yb]).collect();
        facade(m, &ff, -hw, hw, y_base, ywall, &holes, &wall_p, &aof);
        for op in &ops {
            opening(m, &ff, op, &st, &wall_p, &mut rng, lay, l, sink.lanterns, sink.life, &aof);
        }
    }
    // back
    let fb = fr.sub(0.0, 0.0, -hd, PI);
    facade(m, &fb, -hw, hw, y_base, ywall, &[], &wall_p, &aof);
    if expo[2] || l.annex {
        let ncol = (((l.w - 0.8) / 2.4).floor() as usize).clamp(1, 3);
        let span = l.w - 1.0;
        for fl in 0..floors {
            for i in 0..ncol {
                if rng.f() < 0.25 {
                    continue;
                }
                let cx = -0.5 * span + span * (i as f32 + 0.5) / ncol as f32 + rng.range(-0.2, 0.2);
                let w = rng.range(0.7, 0.95);
                let y0 = floor_y(fl);
                if fl == 0 && i == 0 && rng.f() < 0.6 {
                    applied_door(m, &fb, cx, w + 0.1, y0, 2.15, &st);
                } else {
                    applied_window(m, &fb, cx - w * 0.5, cx + w * 0.5, y0 + 0.95, y0 + 0.95 + rng.range(1.1, 1.4), &st, &mut rng);
                }
            }
        }
    }
    // sides
    for (k, sx) in [(0usize, -1.0f32), (1, 1.0)] {
        let fs = fr.sub(sx * hw, 0.0, 0.0, sx * FRAC_PI_2);
        if arcade {
            // the portico runs through to the neighbours; an arch closes an exposed end
            let (pa, pb) = if sx > 0.0 { (-hd, -hd + ad) } else { (hd - ad, hd) };
            let (ga, gb) = if sx > 0.0 { (-hd + ad, hd) } else { (-hd, hd - ad) };
            facade(m, &fs, -hd, hd, yc, ywall, &[], &wall_p, &aof);
            facade(m, &fs, ga, gb, y_base, yc, &[], &wall_p, &aof);
            if expo[k] {
                let cx = 0.5 * (pa + pb) + if sx > 0.0 { wt * 0.5 } else { -wt * 0.5 };
                let rr = ((ad - wt) * 0.5 - 0.3).max(0.5);
                let ys = (yc - 0.32 - rr).max(y_f + 1.6);
                facade(m, &fs, pa, pb, y_base, yc, &[[cx - rr, cx + rr, y_f, ys + rr]], &wall_p, &aof);
                spandrel(m, &fs, cx, ys, rr, rr, 0.0, true, &wall_p, 8);
                intrados(m, &fs, cx, ys, rr, -0.3, 0.0, &wall_p, 8, 0.6);
            } else {
                facade(m, &fs, pa, pb, y_base, y_f, &[], &wall_p, &aof);
            }
        } else {
            facade(m, &fs, -hd, hd, y_base, ywall, &[], &wall_p, &aof);
        }
        if expo[k] {
            let n = (((l.d - 1.5) / 3.0).floor() as usize).clamp(1, 3);
            for fl in 0..floors {
                for i in 0..n {
                    if rng.f() < 0.35 {
                        continue;
                    }
                    let cx = -0.5 * (l.d - 2.0) + (l.d - 2.0) * (i as f32 + 0.5) / n as f32;
                    let w = rng.range(0.65, 0.9);
                    let y0 = floor_y(fl);
                    applied_window(m, &fs, cx - w * 0.5, cx + w * 0.5, y0 + 1.0, y0 + 1.0 + rng.range(1.0, 1.35), &st, &mut rng);
                }
            }
        }
    }

    // ---------------- external stone stair up a side lane to a first-floor door
    {
        let mut sr = Rng::new(l.seed ^ 0x57A1_2);
        let k = if expo[0] { Some(0usize) } else if expo[1] { Some(1) } else { None };
        let p_stair = if cyc { 0.6 } else { 0.3 };
        if let Some(k) = k.filter(|_| floors >= 2 && !l.annex && sr.f() < p_stair) {
            let sx = if k == 0 { -1.0f32 } else { 1.0 };
            let fs = fr.sub(sx * hw, 0.0, 0.0, sx * FRAC_PI_2);
            let y1 = floor_y(1);
            let g0 = {
                let q = fs.p(-sx * (hd - 0.8), 0.0, 0.5);
                lay.h(q.x, q.z)
            };
            let n = ((y1 - g0) / 0.18).ceil().max(2.0) as usize;
            let rise = (y1 - g0) / n as f32;
            let run = 0.28;
            if (n as f32) * run + 1.6 < l.d - 1.2 {
                let w = 0.95;
                let tread = Paint { ..st.stone };
                let x_at = |i: f32| -sx * (hd - 0.8) + sx * run * i;
                for i in 0..n {
                    let (xa, xb) = (x_at(i as f32), x_at(i as f32 + 1.0));
                    let (lo, hi) = (xa.min(xb), xa.max(xb));
                    let ytop_i = g0 + rise * (i as f32 + 1.0);
                    // tread with a small nosing, riser, and the plastered solid flank
                    fbox(&mut *m, &fs, [lo - 0.03, ytop_i - 0.06, 0.0], [hi, ytop_i, w + 0.03], &tread, PY | PZ | if sx > 0.0 { NX } else { PX }, 0.8, 1.0);
                    fbox(&mut *m, &fs, [lo, y_base, 0.0], [hi, ytop_i - 0.06, w], &wall_p, PZ | if sx > 0.0 { NX } else { PX }, 0.6, 0.9);
                }
                // landing and door
                let (la, lb) = (x_at(n as f32), x_at(n as f32) + sx * 1.3);
                let (lo, hi) = (la.min(lb), la.max(lb));
                fbox(&mut *m, &fs, [lo, y1 - 0.12, 0.0], [hi, y1, w + 0.05], &tread, PY | PZ | NY | NX | PX, 0.8, 1.0);
                fbox(&mut *m, &fs, [lo, y_base, 0.0], [hi, y1 - 0.12, w], &wall_p, PZ | PX | NX, 0.6, 0.9);
                applied_door(&mut *m, &fs, 0.5 * (lo + hi), 0.85, y1, 2.05, &st);
                // low plastered parapet along the outer edge, stone coping
                let ph = 0.75;
                let (x0, x1) = (x_at(0.0), x_at(n as f32));
                let pz = w - 0.12;
                fs.poly(&mut *m, &[[x0, g0, w], [x1, y1, w], [x1, y1 + ph, w], [x0, g0 + ph, w]], [0.0, 0.0, 1.0], &wall_p, &[0.8, 0.8, 1.0, 1.0]);
                fs.poly(&mut *m, &[[x0, g0, pz], [x1, y1, pz], [x1, y1 + ph, pz], [x0, g0 + ph, pz]], [0.0, 0.0, -1.0], &wall_p, &[0.7, 0.7, 0.9, 0.9]);
                fs.poly(&mut *m, &[[x0, g0 + ph, pz - 0.03], [x1, y1 + ph, pz - 0.03], [x1, y1 + ph, w + 0.03], [x0, g0 + ph, w + 0.03]], [0.0, 1.0, 0.0], &st.stone, &[1.0]);
                fs.poly(&mut *m, &[[x0, g0, pz], [x0, g0, w], [x0, g0 + ph, w], [x0, g0 + ph, pz]], [-sx, 0.0, 0.0], &wall_p, &[0.8]);
                // pots up the steps
                let mut i = 2;
                while i + 1 < n {
                    if sr.f() < 0.5 {
                        let q = fs.p(0.5 * (x_at(i as f32) + x_at(i as f32 + 1.0)), g0 + rise * (i as f32 + 1.0), 0.18);
                        sink.life.push(Anchor::new(Kind::Balcony, q, fs.x * -sx, Vec3::new(0.5, 1.0, 0.5), sr.next_u64()));
                    }
                    i += 3;
                }
            }
        }
    }

    // ---------------- nature and street life: PCG anchors (townlife.rs)
    {
        let life = &mut *sink.life;
        let mut lr = Rng::new(l.seed ^ 0x11FE_5EED);
        let gnd = |f: &Fr, x: f32| {
            let q = f.p(x, 0.0, 0.12);
            lay.h(q.x, q.z)
        };
        let doors: Vec<(f32, f32)> = ops.iter().filter(|o| matches!(o.kind, OpKind::Door | OpKind::Shop)).map(|o| (o.xa - 0.35, o.xb + 0.35)).collect();
        // weeds, grass and the odd succulent in the joint between wall foot and paving
        let mut walls: Vec<(Fr, f32, bool)> = vec![(ff, hw, true)];
        for (k, sx) in [(0usize, -1.0f32), (1, 1.0)] {
            if expo[k] {
                walls.push((fr.sub(sx * hw, 0.0, 0.0, sx * FRAC_PI_2), hd, false));
            }
        }
        for (f, half, front) in &walls {
            let mut x = -half + 0.2;
            while x < half - 0.15 {
                if lr.f() < 0.4 && !(*front && doors.iter().any(|(a, b)| x > *a && x < *b)) {
                    let g = gnd(f, x);
                    if g > y_base + 0.05 {
                        life.push(Anchor::new(Kind::WallWeeds, f.p(x, g - 0.02, 0.0), f.z, Vec3::ONE, lr.next_u64()));
                    }
                }
                x += lr.range(0.45, 1.1);
            }
        }
        // bougainvillea trained up the front, often beside the door
        if !l.annex && lr.f() < if cyc { 0.42 } else { 0.26 } {
            let x = match ops.iter().find(|o| o.kind == OpKind::Door) {
                Some(d) if lr.f() < 0.7 => {
                    if lr.f() < 0.5 { d.xa - 0.55 } else { d.xb + 0.55 }
                }
                _ => lr.range(-hw + 0.6, hw - 0.6),
            };
            let x = x.clamp(-hw + 0.4, hw - 0.4);
            let h = (ywall - y_f - 0.3).min(lr.range(3.4, 6.2)).max(2.4);
            life.push(Anchor::new(Kind::Bougainvillea, ff.p(x, gnd(&ff, x) - 0.05, 0.0), ff.z, Vec3::splat(h), lr.next_u64()));
        }
        // ivy up a side wall or a front corner (rare on fresh whitewash)
        if lr.f() < if cyc { 0.06 } else if st.is_stone { 0.55 } else { 0.36 } {
            // climbs from a corner where no door or window is in the way
            let (f, half, front) = if walls.len() > 1 && lr.f() < 0.7 { (walls[1].0, walls[1].1, false) } else { (ff, hw, true) };
            let x = if lr.f() < 0.5 { -half + 0.45 } else { half - 0.45 };
            let blocked = front && ops.iter().any(|o| o.xa - 0.9 < x && o.xb + 0.9 > x);
            if !blocked {
                let h = lr.range(2.2, (ywall - y_f).clamp(2.4, 7.5));
                life.push(Anchor::new(Kind::Ivy, f.p(x, gnd(&f, x) - 0.05, 0.0), f.z, Vec3::new((h * 0.4).min(1.6), h, 1.0), lr.next_u64()));
            }
        }
        // AC units on side and back walls (and the odd one on the front)
        if floors >= 2 && lr.f() < 0.42 {
            let side_wall = walls.iter().skip(1).next().map(|w| (w.0, w.1));
            let (f, half) = match side_wall {
                Some(w) => w,
                None if expo[2] => (fr.sub(0.0, 0.0, -hd, PI), hw),
                None => (ff, hw),
            };
            let x = lr.range(-half + 0.7, half - 0.7);
            let fl = 1 + (lr.next_u64() % (floors as u64 - 1).max(1)) as u32;
            let y = floor_y(fl) + if lr.f() < 0.5 { 0.25 } else { 2.0 };
            life.push(Anchor::new(Kind::AcUnit, f.p(x, y, 0.0), f.z, Vec3::ONE, lr.next_u64()));
        }
        // a big potted lemon or olive at the door of grander houses
        if !l.annex && l.w > 6.5 && lr.f() < 0.25 {
            if let Some(d) = ops.iter().find(|o| o.kind == OpKind::Door) {
                let x = if lr.f() < 0.5 { d.xa - 0.75 } else { d.xb + 0.75 };
                if x.abs() < hw - 0.4 {
                    life.push(Anchor::new(Kind::BigPot, ff.p(x, gnd(&ff, x), 0.45), ff.z, Vec3::ONE, lr.next_u64()));
                }
            }
        }
        // laundry strung across the lane to the house opposite
        if !l.annex && floors >= 2 && lr.f() < 0.4 {
            let fwd3 = Vec3::new(l.fwd.x, 0.0, l.fwd.y);
            let x = lr.range(-hw + 0.6, hw - 0.6);
            let base = ff.p(x, 0.0, 0.0);
            let mut d = 1.0;
            let mut hit = None;
            while d < 8.5 {
                let q = base + fwd3 * d;
                let v = plan.grid.get(Vec2::new(q.x, q.z));
                if v >= G_LOT0 && v != l.id {
                    hit = Some((d, v));
                    break;
                }
                if v == G_BLOCK {
                    break;
                }
                d += 0.25;
            }
            if let Some((d, v)) = hit {
                let other = plan.lots.iter().find(|o| o.id == v);
                let g_far = {
                    let q = base + fwd3 * d;
                    lay.h(q.x, q.z)
                };
                let street = gnd(&ff, x).max(g_far);
                let y = (floor_y(1) + 2.25 + lr.range(-0.15, 0.25)).max(street + 4.7);
                let other_top = other.map(|o| g_far + 3.0 + o.floors.saturating_sub(1) as f32 * 2.9).unwrap_or(0.0);
                if d > 2.6 && y < ywall - 0.4 && y < other_top {
                    let a = ff.p(x, y, 0.03);
                    let b = base + fwd3 * (d - 0.12) + Vec3::Y * (y + lr.range(-0.25, 0.25));
                    crate::townlife::laundry_line(m, a, b, lr.next_u64());
                }
            }
        }
    }

    // ---------------- plinth
    if st.plinth && !st.is_stone && !arcade {
        let ph = y_f + rng.range(0.35, 0.75);
        let o = 0.05;
        let sp = &st.stone_dark;
        // front, split around ground openings
        let mut gaps: Vec<(f32, f32)> = ops.iter().filter(|o| o.ya < ph).map(|o| (o.xa, o.xb)).collect();
        gaps.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut x = -hw - o;
        let mut segs = Vec::new();
        for (a, b) in gaps {
            if a > x + 0.05 {
                segs.push((x, a));
            }
            x = x.max(b);
        }
        if hw + o > x + 0.05 {
            segs.push((x, hw + o));
        }
        for (a, b) in segs {
            fbox(m, &fr, [a, y_base, hd - 0.02], [b, ph, hd + o], sp, PZ | PY | PX | NX, 0.55, 0.8);
        }
        fbox(m, &fr, [-hw - o, y_base, -hd - o], [hw + o, ph, -hd + 0.02], sp, NZ | PY | PX | NX, 0.55, 0.8);
        fbox(m, &fr, [hw - 0.02, y_base, -hd], [hw + o, ph, hd], sp, PX | PY, 0.55, 0.8);
        fbox(m, &fr, [-hw - o, y_base, -hd], [-hw + 0.02, ph, hd], sp, NX | PY, 0.55, 0.8);
    }

    // ---------------- quoins at the front corners
    if st.quoins && !l.annex {
        let mut y = y_f + 0.5;
        let bh = 0.42;
        let mut k = 0;
        while y + bh < ytop - 0.3 {
            let (a, b) = if k % 2 == 0 { (0.55, 0.3) } else { (0.3, 0.55) };
            for sx in [-1.0f32, 1.0] {
                let (x0, x1) = if sx > 0.0 { (hw - a, hw + 0.035) } else { (-hw - 0.035, -hw + a) };
                fbox(m, &fr, [x0, y, hd - 0.02], [x1, y + bh - 0.02, hd + 0.035], &st.stone, PZ | if sx > 0.0 { NX } else { PX }, 1.0, 1.0);
                let (z0, z1) = (hd - b, hd + 0.035);
                let (xa, xb) = if sx > 0.0 { (hw - 0.02, hw + 0.035) } else { (-hw - 0.035, -hw + 0.02) };
                fbox(m, &fr, [xa, y, z0], [xb, y + bh - 0.02, z1], &st.stone, if sx > 0.0 { PX } else { NX } | NZ, 1.0, 1.0);
            }
            y += bh;
            k += 1;
        }
    }

    // ---------------- cornice
    if !terrace {
        let cp = if st.is_stone { st.stone } else if rng.f() < 0.5 { st.stone } else { wall_p };
        let (c0, c1) = (ytop - 0.32, ytop);
        let e = 0.12;
        fbox(m, &fr, [-hw - e, c0, hd - 0.05], [hw + e, c1, hd + e], &cp, PZ | NY | PX | NX, 0.75, 0.6);
        fbox(m, &fr, [-hw - e, c0, -hd - e], [hw + e, c1, -hd + 0.05], &cp, NZ | NY | PX | NX, 0.75, 0.6);
    }

    // ---------------- roof
    let tanp = rng.range(0.36, 0.47); // 20 - 25 deg
    let ov = rng.range(0.32, 0.55);
    let roof_base = *rng.pick(&ROOF_TINTS);
    let roof_c = jitter(&mut rng, roof_base, 0.14, 0.07);
    let rp = RoofPaints {
        tile: paint(mat::ROOF_TILE, roof_c),
        cap: paint(mat::TERRACOTTA, [roof_c[0] * 0.78, roof_c[1] * 0.36, roof_c[2] * 0.2]),
        under: paint(mat::WOOD_PLANK, [0.5, 0.42, 0.34]),
        wall: wall_p,
    };
    let t = 0.14;
    let ridge_y;
    let mut gr = Rng::new(l.seed ^ 0x6077_E2);
    match roof_kind {
        RoofKind::Hip => {
            let ye = ytop - ov * tanp + 0.07;
            ridge_y = roof_hip(m, &fr, -hw - ov, hw + ov, -hd - ov, hd + ov, ye, tanp, t, &rp);
            if gr.f() < 0.55 {
                gutter(m, &fr, hw + ov, hd + ov, hw, hd, ye - t, y_f, &mut gr);
            }
        }
        RoofKind::Gable => {
            let ye = ytop - ov * tanp + 0.07;
            ridge_y = roof_gable(m, &fr, -hw - 0.12, hw + 0.12, -hd - ov, hd + ov, ye, tanp, t, Some((-hw, hw, hd, ytop)), &rp, [true, true]);
            if gr.f() < 0.55 {
                gutter(m, &fr, hw + 0.12, hd + ov, hw, hd, ye - t, y_f, &mut gr);
            }
        }
        RoofKind::GableFront => {
            let f2 = fr.sub(0.0, 0.0, 0.0, FRAC_PI_2);
            let ye = ytop - ov * tanp + 0.07;
            ridge_y = roof_gable(m, &f2, -hd - 0.15, hd + 0.15, -hw - ov, hw + ov, ye, tanp, t, Some((-hd, hd, hw, ytop)), &rp, [true, true]);
            // eave cornice on the sides
        }
        RoofKind::Terrace => {
            ridge_y = ytop;
            terrace_roof(m, &fr, hw, hd, ytop, ywall, &st, &mut rng, &rp, sink.life, cyc);
        }
    }

    // chimney
    if !terrace && rng.f() < 0.45 {
        let cx = if rng.f() < 0.5 { -1.0 } else { 1.0 } * (hw - rng.range(0.7, 1.4)).max(0.0);
        let cz = -hd * rng.range(0.15, 0.5);
        let top = ridge_y + rng.range(0.4, 0.9);
        let s = rng.range(0.25, 0.35);
        fbox(m, &fr, [cx - s, ytop - 0.5, cz - s], [cx + s, top, cz + s], &wall_p, SIDES, 0.8, 1.0);
        fbox(m, &fr, [cx - s - 0.08, top, cz - s - 0.08], [cx + s + 0.08, top + 0.08, cz + s + 0.08], &st.stone, ALL, 0.8, 1.0);
        let cf = fr.sub(cx, 0.0, cz, 0.0);
        roof_gable(m, &cf, -s - 0.1, s + 0.1, -s - 0.15, s + 0.15, top + 0.32, 0.7, 0.05, None, &rp, [true, true]);
        // little posts holding the cap
        for (px, pz) in [(-1.0f32, -1.0f32), (1.0, 1.0), (1.0, -1.0), (-1.0, 1.0)] {
            fbox(m, &fr, [cx + px * s * 0.8 - 0.05, top + 0.08, cz + pz * s * 0.8 - 0.05], [cx + px * s * 0.8 + 0.05, top + 0.3, cz + pz * s * 0.8 + 0.05], &st.stone, SIDES, 0.7, 0.7);
        }
    }
}

/// Eaves gutter along the front eave (half-x `gx`, at z = `gz`) and a downpipe
/// down one front corner of the wall (hw, hd) to a shoe above the street.
#[allow(clippy::too_many_arguments)]
fn gutter(m: &mut Mesh, fr: &Fr, gx: f32, gz: f32, hw: f32, hd: f32, y: f32, y_f: f32, rng: &mut Rng) {
    let pm = if rng.f() < 0.4 { paint(mat::COPPER, [1.0, 1.0, 1.0]).aux(rng.range(0.5, 0.9)) } else { paint(mat::METAL, jitter(rng, [0.42, 0.43, 0.42], 0.15, 0.02)) };
    let gz = gz + 0.07;
    let along = Mat4::from_cols(fr.x.extend(0.0), Vec3::Y.extend(0.0), fr.z.extend(0.0), fr.p(-gx, y - 0.04, gz).extend(1.0)) * Mat4::from_rotation_z(-FRAC_PI_2);
    m.cylinder(along, 0.065, 0.065, 2.0 * gx, 6, true, &pm);
    let sx = if rng.f() < 0.5 { -1.0 } else { 1.0 };
    let x = sx * (hw - 0.14);
    let zw = hd + 0.075;
    // swan neck from the gutter back to the wall
    let top = fr.p(x, y - 0.06, gz);
    let wall = fr.p(x, y - 0.45, zw);
    let d = wall - top;
    let neck = Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::Y, d.normalize()), top);
    m.cylinder(neck, 0.045, 0.045, d.length(), 6, false, &pm);
    let bottom = y_f + 0.18;
    m.cylinder(Mat4::from_translation(fr.p(x, bottom, zw)), 0.045, 0.045, (y - 0.45) - bottom, 6, false, &pm);
    // brackets and the shoe
    let mut yb = bottom + 0.6;
    while yb < y - 0.6 {
        fbox(m, fr, [x - 0.06, yb, hd], [x + 0.06, yb + 0.03, zw + 0.05], &pm, ALL, 1.0, 1.0);
        yb += 1.8;
    }
    fbox(m, fr, [x - 0.05, bottom - 0.08, zw - 0.05], [x + 0.05, bottom, zw + 0.14], &pm, ALL, 0.8, 1.0);
}

/// One front opening: reveals, glazing, shutters, sill, surround, flower box, step, awning.
#[allow(clippy::too_many_arguments)]
fn opening(m: &mut Mesh, ff: &Fr, op: &Op, st: &Style, wall: &Paint, rng: &mut Rng, lay: &Layout, l: &HLot, lanterns: &mut Vec<Instance>, life: &mut Vec<Anchor>, aof: &dyn Fn(f32) -> f32) {
    let (xa, xb, ya, yb) = (op.xa, op.xb, op.ya, op.yb);
    let w = xb - xa;
    let r = match op.kind {
        OpKind::Window => 0.2,
        OpKind::Door => 0.28,
        OpKind::Shop => 0.3,
        OpKind::French => 0.22,
    };
    if op.arch {
        // reveal jambs to the springing, the arch soffit, and wall over the corners
        let rr = 0.5 * w;
        let ys = yb - rr;
        let cx = 0.5 * (xa + xb);
        ff.quad(m, [[xa, ya, 0.0], [xa, ya, -r], [xa, ys, -r], [xa, ys, 0.0]], wall, [0.95, 0.5, 0.5, 0.95]);
        ff.quad(m, [[xb, ya, -r], [xb, ya, 0.0], [xb, ys, 0.0], [xb, ys, -r]], wall, [0.5, 0.95, 0.95, 0.5]);
        intrados(m, ff, cx, ys, rr, -r, 0.0, wall, 10, 0.55);
        spandrel(m, ff, cx, ys, rr, rr, 0.0, true, wall, 10);
    } else {
        reveal(m, ff, [xa, xb, ya, yb], r, wall, 0.5);
    }
    let ins = -r;
    match op.kind {
        OpKind::Window | OpKind::French => {
            let closed_l = op.shut == 2;
            let closed_r = op.shut == 2 || op.shut == 3;
            // glass + frame
            if !(closed_l && closed_r) {
                ff.quad(m, [[xa, ya, ins], [xb, ya, ins], [xb, yb, ins], [xa, yb, ins]], &st.glass, [0.6, 0.6, 0.5, 0.5]);
                let z = ins + 0.03;
                let cx = 0.5 * (xa + xb);
                ff.quad(m, [[cx - 0.03, ya, z], [cx + 0.03, ya, z], [cx + 0.03, yb, z], [cx - 0.03, yb, z]], &st.frame, [0.6; 4]);
                let ty = if op.kind == OpKind::French { ya + 0.95 } else { ya + (yb - ya) * 0.68 };
                ff.quad(m, [[xa, ty - 0.03, z], [xb, ty - 0.03, z], [xb, ty + 0.03, z], [xa, ty + 0.03, z]], &st.frame, [0.6; 4]);
                // frame border
                for (a, b, c, d) in [(xa, xa + 0.06, ya, yb), (xb - 0.06, xb, ya, yb), (xa, xb, yb - 0.06, yb), (xa, xb, ya, ya + 0.06)] {
                    ff.quad(m, [[a, c, z], [b, c, z], [b, d, z], [a, d, z]], &st.frame, [0.55; 4]);
                }
                if op.kind == OpKind::French {
                    ff.quad(m, [[xa, ya, z + 0.005], [xb, ya, z + 0.005], [xb, ty - 0.03, z + 0.005], [xa, ty - 0.03, z + 0.005]], &st.shutter, [0.55; 4]);
                }
            }
            // louvred shutters: closed ones sit in the reveal, open ones hinge out
            let cx = 0.5 * (xa + xb);
            if op.shut != 0 {
                if closed_l {
                    shutter_leaf(m, ff, xa + 0.005, cx - 0.005, ya + 0.01, yb - 0.01, ins + 0.02, st);
                }
                if closed_r {
                    shutter_leaf(m, ff, cx + 0.005, xb - 0.005, ya + 0.01, yb - 0.01, ins + 0.02, st);
                }
                open_shutters(m, ff, xa, xb, ya, yb, st, rng, [!closed_l, !closed_r]);
            }
            if op.kind == OpKind::Window {
                fbox(m, ff, [xa - 0.08, ya - 0.07, -0.02], [xb + 0.08, ya, 0.075], &st.stone, PZ | PY | NY | PX | NX, 0.8, 1.0);
                let mut sr = Rng::new(l.seed ^ (xa.to_bits() as u64) << 13 ^ (ya.to_bits() as u64) << 3);
                if sr.f() < 0.72 {
                    sill_streak(m, ff, xa, xb, ya - 0.07, wall, &mut sr, aof);
                }
            }
            if st.surrounds {
                let s = 0.14;
                let z = 0.03;
                let y0 = if op.kind == OpKind::Window { ya - 0.07 } else { ya };
                fbox(m, ff, [xa - s, y0, -0.01], [xa, yb, z], &st.stone, PZ | NX, 0.9, 1.0);
                fbox(m, ff, [xb, y0, -0.01], [xb + s, yb, z], &st.stone, PZ | PX, 0.9, 1.0);
                fbox(m, ff, [xa - s, yb, -0.01], [xb + s, yb + s + 0.04, z], &st.stone, PZ | PY | PX | NX, 0.9, 1.0);
            } else if rng.f() < 0.5 {
                fbox(m, ff, [xa - 0.1, yb, -0.01], [xb + 0.1, yb + 0.16, 0.025], &st.stone, PZ | PY, 1.0, 1.0);
            }
            if op.flower {
                // geraniums in a terracotta trough on the sill (PCG window_box assembly)
                let seed = (xa.to_bits() as u64) << 20 ^ ya.to_bits() as u64 ^ l.seed;
                life.push(Anchor::new(Kind::WindowBox, ff.p(0.5 * (xa + xb), ya, 0.0), ff.z, Vec3::new(w + 0.05, 1.0, 1.0), seed));
            }
            if op.kind == OpKind::French {
                balcony(m, ff, xa, xb, ya, st, rng, life);
            }
        }
        OpKind::Door if op.arch => {
            let rr = 0.5 * w;
            let ys = yb - rr;
            let cx = 0.5 * (xa + xb);
            // leaves up to the springing, a half-round fanlight with radiating glazing bars
            ff.quad(m, [[xa, ya, ins], [xb, ya, ins], [xb, ys, ins], [xa, ys, ins]], &st.door, [0.45, 0.45, 0.55, 0.55]);
            for (a, b) in [(xa + 0.1, cx - 0.05), (cx + 0.05, xb - 0.1)] {
                fbox(m, ff, [a, ya + 0.2, ins], [b, ya + 0.95, ins + 0.03], &st.door, PZ | PY | PX | NX, 0.5, 0.55);
                fbox(m, ff, [a, ya + 1.1, ins], [b, ys - 0.15, ins + 0.03], &st.door, PZ | PY | PX | NX, 0.55, 0.6);
            }
            fan(m, ff, cx, ys, rr, 0.0, PI, ins, &st.glass, 10);
            fbox(m, ff, [xa, ys - 0.03, ins], [xb, ys + 0.03, ins + 0.04], &st.frame, PZ | PY | NY, 0.5, 0.5);
            for k in 1..4 {
                let a = PI * k as f32 / 4.0;
                let d = Vec2::new(a.cos(), a.sin());
                let n = Vec2::new(-d.y, d.x) * 0.018;
                let (p0, p1) = (Vec2::new(cx, ys), Vec2::new(cx, ys) + d * rr);
                ff.quad(m, [[p0.x - n.x, p0.y - n.y, ins + 0.02], [p1.x - n.x, p1.y - n.y, ins + 0.02], [p1.x + n.x, p1.y + n.y, ins + 0.02], [p0.x + n.x, p0.y + n.y, ins + 0.02]], &st.metal, [0.6; 4]);
            }
            // dressed jambs, voussoir ring and keystone
            let s = 0.2;
            fbox(m, ff, [xa - s, ya, -0.01], [xa, ys, 0.045], &st.stone, PZ | NX, 0.7, 1.0);
            fbox(m, ff, [xb, ya, -0.01], [xb + s, ys, 0.045], &st.stone, PZ | PX, 0.7, 1.0);
            fbox(m, ff, [xa - s - 0.03, ys - 0.12, -0.01], [xa + 0.02, ys, 0.06], &st.stone, PZ | PY | NX, 0.9, 1.0);
            fbox(m, ff, [xb - 0.02, ys - 0.12, -0.01], [xb + s + 0.03, ys, 0.06], &st.stone, PZ | PY | PX, 0.9, 1.0);
            ring_moulding(m, ff, cx, ys, rr, rr + s, 0.0, PI, 0.045, 0.055, &st.stone, 9);
            fbox(m, ff, [cx - 0.11, yb - 0.04, -0.01], [cx + 0.11, yb + s + 0.06, 0.075], &st.stone, PZ | PY | PX | NX, 0.9, 1.0);
            let q = ff.p(cx, 0.0, 0.45);
            let g = lay.h(q.x, q.z);
            fbox(m, ff, [xa - 0.15, g.min(ya) - 0.35, -0.02], [xb + 0.15, ya, 0.4], &st.stone_dark, PZ | PY | PX | NX, 0.55, 0.85);
            let ds = l.seed ^ (xa.to_bits() as u64) << 7;
            if !l.annex && (ds % 100) < 58 {
                let w2 = (xb - xa) * 0.5 + 0.2;
                life.push(Anchor::new(Kind::Doorstep, ff.p(cx, g, 0.42), ff.z, Vec3::new(w2 / 0.75, 1.0, 1.0), ds));
            }
            if rng.f() < 0.22 && !l.annex {
                lanterns.push(Instance::new(ff.p(xb + 0.55, ya + 2.55, 0.0), ff.z.x.atan2(ff.z.z), 1.0));
            }
        }
        OpKind::Door => {
            let fan = yb - ya > 2.35;
            let leaf_top = if fan { yb - 0.42 } else { yb };
            ff.quad(m, [[xa, ya, ins], [xb, ya, ins], [xb, leaf_top, ins], [xa, leaf_top, ins]], &st.door, [0.45, 0.45, 0.55, 0.55]);
            // raised panels
            let cx = 0.5 * (xa + xb);
            for (a, b) in [(xa + 0.1, cx - 0.05), (cx + 0.05, xb - 0.1)] {
                fbox(m, ff, [a, ya + 0.2, ins], [b, ya + 0.95, ins + 0.03], &st.door, PZ | PY | PX | NX, 0.5, 0.55);
                fbox(m, ff, [a, ya + 1.1, ins], [b, leaf_top - 0.15, ins + 0.03], &st.door, PZ | PY | PX | NX, 0.55, 0.6);
            }
            if fan {
                ff.quad(m, [[xa, leaf_top, ins], [xb, leaf_top, ins], [xb, yb, ins], [xa, yb, ins]], &st.glass, [0.5; 4]);
                fbox(m, ff, [xa, leaf_top, ins], [xb, leaf_top + 0.06, ins + 0.04], &st.frame, PZ | PY, 0.5, 0.5);
            }
            // stone surround
            let s = 0.2;
            fbox(m, ff, [xa - s, ya, -0.01], [xa, yb, 0.045], &st.stone, PZ | NX, 0.7, 1.0);
            fbox(m, ff, [xb, ya, -0.01], [xb + s, yb, 0.045], &st.stone, PZ | PX, 0.7, 1.0);
            fbox(m, ff, [xa - s - 0.04, yb, -0.01], [xb + s + 0.04, yb + 0.28, 0.06], &st.stone, PZ | PY | NY | PX | NX, 0.9, 1.0);
            // step
            let q = ff.p(0.5 * (xa + xb), 0.0, 0.45);
            let g = lay.h(q.x, q.z);
            fbox(m, ff, [xa - 0.15, g.min(ya) - 0.35, -0.02], [xb + 0.15, ya, 0.4], &st.stone_dark, PZ | PY | PX | NX, 0.55, 0.85);
            // pots on the door step / either side of the door
            let ds = l.seed ^ (xa.to_bits() as u64) << 7;
            if !l.annex && (ds % 100) < 58 {
                let w2 = (xb - xa) * 0.5 + 0.2;
                life.push(Anchor::new(Kind::Doorstep, ff.p(0.5 * (xa + xb), g, 0.42), ff.z, Vec3::new(w2 / 0.75, 1.0, 1.0), ds));
            }
            // wall lantern next to some doors
            if rng.f() < 0.22 && !l.annex {
                let p = ff.p(xb + 0.55, ya + 2.55, 0.0);
                let yaw = ff.z.x.atan2(ff.z.z);
                lanterns.push(Instance::new(p, yaw, 1.0));
            }
        }
        OpKind::Shop => {
            ff.quad(m, [[xa, ya + 0.5, ins], [xb, ya + 0.5, ins], [xb, yb, ins], [xa, yb, ins]], &st.glass, [0.5; 4]);
            fbox(m, ff, [xa, ya, ins], [xb, ya + 0.5, ins + 0.05], &st.door, PZ | PY, 0.5, 0.55);
            let z = ins + 0.04;
            let n = ((w / 0.9).round() as usize).max(2);
            for i in 1..n {
                let x = xa + w * i as f32 / n as f32;
                ff.quad(m, [[x - 0.035, ya + 0.5, z], [x + 0.035, ya + 0.5, z], [x + 0.035, yb, z], [x - 0.035, yb, z]], &st.door, [0.55; 4]);
            }
            let ty = yb - 0.55;
            ff.quad(m, [[xa, ty - 0.035, z], [xb, ty - 0.035, z], [xb, ty + 0.035, z], [xa, ty + 0.035, z]], &st.door, [0.55; 4]);
            let s = 0.22;
            fbox(m, ff, [xa - s, ya - 0.12, -0.01], [xa, yb, 0.05], &st.stone, PZ | NX, 0.7, 1.0);
            fbox(m, ff, [xb, ya - 0.12, -0.01], [xb + s, yb, 0.05], &st.stone, PZ | PX, 0.7, 1.0);
            fbox(m, ff, [xa - s - 0.03, yb, -0.01], [xb + s + 0.03, yb + 0.3, 0.07], &st.stone, PZ | PY | NY | PX | NX, 0.9, 1.0);
            if op.awning {
                let c0 = *rng.pick(&AWNINGS);
                let c = jitter(rng, c0, 0.1, 0.05);
                let fab = paint(mat::FABRIC, c);
                let (y0, y1, dz) = (yb + 0.55, yb + 0.05, rng.range(0.9, 1.3));
                let (a, b) = (xa - 0.2, xb + 0.2);
                ff.poly(m, &[[a, y1, dz], [b, y1, dz], [b, y0, 0.05], [a, y0, 0.05]], [0.0, 1.0, 0.3], &fab, &[1.0]);
                ff.poly(m, &[[a, y0, 0.05], [b, y0, 0.05], [b, y1, dz], [a, y1, dz]], [0.0, -1.0, -0.3], &fab, &[0.6]);
                ff.poly(m, &[[a, y1 - 0.28, dz], [b, y1 - 0.28, dz], [b, y1, dz], [a, y1, dz]], [0.0, 0.0, 1.0], &fab, &[0.9]);
                ff.poly(m, &[[b, y1 - 0.28, dz], [b, y1, dz], [b, y0, 0.05]], [1.0, 0.0, 0.0], &fab, &[0.9]);
                ff.poly(m, &[[a, y1 - 0.28, dz], [a, y0, 0.05], [a, y1, dz]], [-1.0, 0.0, 0.0], &fab, &[0.9]);
            }
        }
    }
}

/// Drip streaks under a window sill: a plaster strip 6 mm proud of the wall,
/// shaded exactly like the wall behind it except that its weathering "eave"
/// (colour alpha) is the sill in the middle and the real eave at its edges,
/// so the eave-streak shading runs down from the sill and fades out sideways
/// and at the foot. aux + 2000 flags it for the stronger sill runs.
fn sill_streak(m: &mut Mesh, ff: &Fr, xa: f32, xb: f32, ys: f32, wall: &Paint, rng: &mut Rng, aof: &dyn Fn(f32) -> f32) {
    if wall.aux < 500.0 || !matches!(wall.mat, mat::PLASTER | mat::ASHLAR) {
        return;
    }
    let ground = wall.aux - 1000.0;
    let eave = wall.color[3];
    let len = rng.range(0.9, 2.6).min(ys - ground - 0.2);
    if len < 0.4 || eave < ys + 0.3 {
        return;
    }
    let xs = [xa - 0.3, xa + rng.range(0.0, 0.15), xb - rng.range(0.0, 0.15), xb + 0.3];
    let ys_r = [ys, ys - len * rng.range(0.3, 0.55), ys - len];
    let z = 0.006;
    let base = m.vertices.len() as u32;
    for (r, y) in ys_r.iter().enumerate() {
        for (c, x) in xs.iter().enumerate() {
            let mut p = *wall;
            p.aux = wall.aux + 2000.0;
            p.color[3] = if r < 2 && (c == 1 || c == 2) { ys } else { eave };
            p.ao = wall.ao * aof(*y);
            let q = ff.p(*x, *y, z);
            m.vertex(q, ff.z, Vec2::new(q.dot(ff.x), q.y), &p);
        }
    }
    for r in 0..2u32 {
        for c in 0..3u32 {
            let a = base + r * 4 + c;
            // rows run downward: (r+1) is below r
            m.quad_idx(a + 4, a + 5, a + 1, a);
        }
    }
}

/// One louvred shutter leaf in frame coordinates (x0..x1, ya..yb, front at z0 + 0.04):
/// louvred panel between painted stiles and rails, visible from both sides.
#[allow(clippy::too_many_arguments)]
fn shutter_leaf(m: &mut Mesh, f: &Fr, x0: f32, x1: f32, ya: f32, yb: f32, z0: f32, st: &Style) {
    let frame = Paint { mat: mat::WOOD_PAINT, ..st.shutter };
    let s = 0.055;
    let z1 = z0 + 0.04;
    fbox(m, f, [x0 + s, ya + s, z0 + 0.008], [x1 - s, yb - s, z1 - 0.008], &st.shutter, PZ | NZ, 0.8, 0.95);
    fbox(m, f, [x0, ya, z0], [x0 + s, yb, z1], &frame, PZ | NZ | NX | PX, 0.85, 1.0);
    fbox(m, f, [x1 - s, ya, z0], [x1, yb, z1], &frame, PZ | NZ | PX | NX, 0.85, 1.0);
    for (y0, y1) in [(ya, ya + s * 1.6), (0.5 * (ya + yb) - s * 0.5, 0.5 * (ya + yb) + s * 0.5), (yb - s, yb)] {
        fbox(m, f, [x0 + s, y0, z0], [x1 - s, y1, z1], &frame, PZ | NZ | PY | NY, 0.85, 1.0);
    }
}

/// Open leaves on both sides of a window: hinged at the reveal edge, either
/// folded back against the wall or standing part-open at an angle.
#[allow(clippy::too_many_arguments)]
fn open_shutters(m: &mut Mesh, ff: &Fr, xa: f32, xb: f32, ya: f32, yb: f32, st: &Style, rng: &mut Rng, which: [bool; 2]) {
    let pw = 0.5 * (xb - xa) + 0.02;
    for (left, on) in [(true, which[0]), (false, which[1])] {
        if !on {
            continue;
        }
        let th = if rng.f() < 0.62 { rng.range(0.0, 0.1) } else { rng.range(0.45, 1.35) };
        if left {
            let f = ff.sub(xa - 0.035, 0.0, 0.0, th);
            shutter_leaf(m, &f, -pw, 0.0, ya, yb, 0.01, st);
        } else {
            let f = ff.sub(xb + 0.035, 0.0, 0.0, -th);
            shutter_leaf(m, &f, 0.0, pw, ya, yb, 0.01, st);
        }
    }
}

fn balcony(m: &mut Mesh, ff: &Fr, xa: f32, xb: f32, y: f32, st: &Style, rng: &mut Rng, life: &mut Vec<Anchor>) {
    let (a, b) = (xa - 0.45, xb + 0.45);
    let dz = rng.range(0.7, 0.95);
    fbox(m, ff, [a, y - 0.16, 0.0], [b, y, dz], &st.stone, PZ | PY | NY | PX | NX, 0.75, 1.0);
    for x in [a + 0.2, b - 0.2] {
        fbox(m, ff, [x - 0.1, y - 0.5, 0.0], [x + 0.1, y - 0.16, dz * 0.8], &st.stone, PZ | NY | PX | NX, 0.7, 0.85);
    }
    let mp = &st.metal;
    let top = y + 1.0;
    fbox(m, ff, [a + 0.02, top - 0.05, dz - 0.07], [b - 0.02, top, dz - 0.02], mp, PZ | PY | NZ, 1.0, 1.0);
    fbox(m, ff, [a + 0.02, top - 0.05, 0.0], [a + 0.07, top, dz - 0.02], mp, PX | NX | PY, 1.0, 1.0);
    fbox(m, ff, [b - 0.07, top - 0.05, 0.0], [b - 0.02, top, dz - 0.02], mp, PX | NX | PY, 1.0, 1.0);
    fbox(m, ff, [a + 0.02, y + 0.08, dz - 0.07], [b - 0.02, y + 0.12, dz - 0.03], mp, PZ | PY, 1.0, 1.0);
    let n = ((b - a) / 0.16) as usize;
    for i in 0..=n {
        let x = a + 0.05 + (b - a - 0.1) * i as f32 / n as f32;
        ff.quad(m, [[x - 0.012, y, dz - 0.045], [x + 0.012, y, dz - 0.045], [x + 0.012, top, dz - 0.045], [x - 0.012, top, dz - 0.045]], mp, [0.9; 4]);
        ff.quad(m, [[x + 0.012, y, dz - 0.045], [x - 0.012, y, dz - 0.045], [x - 0.012, top, dz - 0.045], [x + 0.012, top, dz - 0.045]], mp, [0.8; 4]);
    }
    for (z0, x) in [(0.0, a + 0.045), (0.0, b - 0.045)] {
        let n = 4;
        for i in 1..n {
            let z = z0 + (dz - 0.05) * i as f32 / n as f32;
            for s in [1.0f32, -1.0] {
                ff.poly(m, &[[x, y, z - 0.012], [x, y, z + 0.012], [x, top, z + 0.012], [x, top, z - 0.012]], [s, 0.0, 0.0], mp, &[0.9]);
            }
        }
    }
    // pots on the balcony slab (PCG balcony_pots assembly)
    if rng.f() < 0.8 {
        life.push(Anchor::new(Kind::Balcony, ff.p(0.5 * (a + b), y, 0.0), ff.z, Vec3::new(((b - a) / 1.8).clamp(0.7, 1.3), 1.0, (dz / 0.85).min(1.0)), rng.next_u64()));
    }
}

fn applied_window(m: &mut Mesh, ff: &Fr, xa: f32, xb: f32, ya: f32, yb: f32, st: &Style, rng: &mut Rng) {
    let z = 0.012;
    let mode = rng.f();
    if mode < 0.35 {
        let cx = 0.5 * (xa + xb);
        shutter_leaf(m, ff, xa, cx - 0.005, ya, yb, z - 0.02, st);
        shutter_leaf(m, ff, cx + 0.005, xb, ya, yb, z - 0.02, st);
    } else {
        ff.quad(m, [[xa, ya, z], [xb, ya, z], [xb, yb, z], [xa, yb, z]], &st.glass, [0.7; 4]);
        let cx = 0.5 * (xa + xb);
        ff.quad(m, [[cx - 0.03, ya, z + 0.005], [cx + 0.03, ya, z + 0.005], [cx + 0.03, yb, z + 0.005], [cx - 0.03, yb, z + 0.005]], &st.frame, [0.7; 4]);
        if mode < 0.75 {
            open_shutters(m, ff, xa, xb, ya, yb, st, rng, [true, true]);
        }
    }
    fbox(m, ff, [xa - 0.07, ya - 0.07, 0.0], [xb + 0.07, ya, 0.07], &st.stone, PZ | PY | PX | NX, 0.85, 1.0);
}

fn applied_door(m: &mut Mesh, ff: &Fr, cx: f32, w: f32, y0: f32, h: f32, st: &Style) {
    let (xa, xb) = (cx - 0.5 * w, cx + 0.5 * w);
    ff.quad(m, [[xa, y0, 0.015], [xb, y0, 0.015], [xb, y0 + h, 0.015], [xa, y0 + h, 0.015]], &st.door, [0.6, 0.6, 0.8, 0.8]);
    fbox(m, ff, [xa - 0.15, y0, 0.0], [xa, y0 + h, 0.04], &st.stone, PZ | NX, 0.7, 1.0);
    fbox(m, ff, [xb, y0, 0.0], [xb + 0.15, y0 + h, 0.04], &st.stone, PZ | PX, 0.7, 1.0);
    fbox(m, ff, [xa - 0.15, y0 + h, 0.0], [xb + 0.15, y0 + h + 0.2, 0.05], &st.stone, PZ | PY | NY, 1.0, 1.0);
}

#[allow(clippy::too_many_arguments)]
fn terrace_roof(m: &mut Mesh, fr: &Fr, hw: f32, hd: f32, ytop: f32, ywall: f32, st: &Style, rng: &mut Rng, rp: &RoofPaints, life: &mut Vec<Anchor>, cyc: bool) {
    let th = 0.22;
    let floor = if cyc { paint(mat::FLAG_WASHED, [0.98, 0.97, 0.94]).aux(1.0) } else { paint(mat::STONE_BLOCK, mul3(st.stone.color[..3].try_into().unwrap_or([0.85; 3]), 0.95)) };
    fr.quad(m, [[-hw + th, ytop, hd - th], [hw - th, ytop, hd - th], [hw - th, ytop, -hd + th], [-hw + th, ytop, -hd + th]], &floor, [0.75, 0.75, 0.75, 0.75]);
    // inner parapet faces
    let w = &st.wall;
    let ai = [0.6, 0.6, 0.95, 0.95];
    fr.quad(m, [[hw - th, ytop, hd - th], [-hw + th, ytop, hd - th], [-hw + th, ywall, hd - th], [hw - th, ywall, hd - th]], w, ai);
    fr.quad(m, [[-hw + th, ytop, -hd + th], [hw - th, ytop, -hd + th], [hw - th, ywall, -hd + th], [-hw + th, ywall, -hd + th]], w, ai);
    fr.quad(m, [[-hw + th, ytop, hd - th], [-hw + th, ytop, -hd + th], [-hw + th, ywall, -hd + th], [-hw + th, ywall, hd - th]], w, ai);
    fr.quad(m, [[hw - th, ytop, -hd + th], [hw - th, ytop, hd - th], [hw - th, ywall, hd - th], [hw - th, ywall, -hd + th]], w, ai);
    // coping
    let c = &st.stone;
    let e = 0.05;
    let yc = ywall + 0.08;
    fbox(m, fr, [-hw - e, ywall, hd - th - e], [hw + e, yc, hd + e], c, PY | PZ | NZ | PX | NX, 1.0, 1.0);
    fbox(m, fr, [-hw - e, ywall, -hd - e], [hw + e, yc, -hd + th + e], c, PY | PZ | NZ | PX | NX, 1.0, 1.0);
    fbox(m, fr, [-hw - e, ywall, -hd + th], [-hw + th + e, yc, hd - th], c, PY | PX | NX, 1.0, 1.0);
    fbox(m, fr, [hw - th - e, ywall, -hd + th], [hw + e, yc, hd - th], c, PY | PX | NX, 1.0, 1.0);
    // stair house with a shed roof
    if rng.f() < 0.6 && hw > 1.8 && hd > 2.0 {
        let sx = if rng.f() < 0.5 { -1.0 } else { 1.0 };
        let (x0, x1) = if sx > 0.0 { (hw - th - 2.0, hw - th) } else { (-hw + th, -hw + th + 2.0) };
        let (z0, z1) = (-hd + th, -hd + th + 2.4);
        let yt = ytop + 2.4;
        fbox(m, fr, [x0, ytop, z0], [x1, yt, z1], w, SIDES, 0.6, 1.0);
        applied_door(m, &fr.sub(0.5 * (x0 + x1), 0.0, z1, 0.0), 0.0, 0.8, ytop, 1.95, st);
        let f2 = fr.sub(0.5 * (x0 + x1), 0.0, 0.5 * (z0 + z1), 0.0);
        let (hx, hz) = (0.5 * (x1 - x0) + 0.2, 0.5 * (z1 - z0) + 0.25);
        let y0 = yt + 0.05;
        let y1 = yt + 0.45;
        if cyc {
            // whitewashed flat lid with a rounded edge instead of tiles
            fbox(m, &f2, [-hx + 0.12, yt, -hz + 0.17], [hx - 0.12, yt + 0.16, hz - 0.17], w, ALL, 0.9, 1.0);
            fbox(m, &f2, [-hx + 0.17, yt + 0.16, -hz + 0.22], [hx - 0.17, yt + 0.22, hz - 0.22], w, ALL, 1.0, 1.0);
        } else {
            roof_face(m, &[f2.p(-hx, y0, hz), f2.p(hx, y0, hz), f2.p(hx, y1, -hz), f2.p(-hx, y1, -hz)], 0.1, &rp.tile, &rp.under, &[0.9, 0.9, 1.0, 1.0]);
        }
        if !cyc {
        f2.poly(m, &[[-hx + 0.2, yt, hz - 0.25], [-hx + 0.2, yt, -hz + 0.25], [-hx + 0.2, y1 - 0.1, -hz + 0.25], [-hx + 0.2, y0 - 0.05, hz - 0.25]], [-1.0, 0.0, 0.0], w, &[0.8]);
        f2.poly(m, &[[hx - 0.2, yt, hz - 0.25], [hx - 0.2, yt, -hz + 0.25], [hx - 0.2, y1 - 0.1, -hz + 0.25], [hx - 0.2, y0 - 0.05, hz - 0.25]], [1.0, 0.0, 0.0], w, &[0.8]);
        f2.poly(m, &[[-hx + 0.2, yt, -hz + 0.25], [hx - 0.2, yt, -hz + 0.25], [hx - 0.2, y1 - 0.1, -hz + 0.25], [-hx + 0.2, y1 - 0.1, -hz + 0.25]], [0.0, 0.0, -1.0], w, &[0.8]);
        }
    }
    // pergola
    if rng.f() < 0.45 && hw > 2.0 && hd > 2.5 {
        let wood = paint(mat::WOOD_PLANK, [0.55, 0.45, 0.35]);
        let (x0, x1) = (-hw + th + 0.3, hw - th - 0.3);
        let (z0, z1) = (0.0, hd - th - 0.3);
        let yt = ytop + 2.3;
        for (x, z) in [(x0, z0), (x1, z0), (x0, z1), (x1, z1)] {
            fbox(m, fr, [x - 0.06, ytop, z - 0.06], [x + 0.06, yt, z + 0.06], &wood, SIDES, 0.7, 1.0);
        }
        for z in [z0, z1] {
            fbox(m, fr, [x0 - 0.2, yt, z - 0.07], [x1 + 0.2, yt + 0.16, z + 0.07], &wood, ALL, 1.0, 1.0);
        }
        let n = ((x1 - x0) / 0.5) as usize;
        for i in 0..=n {
            let x = x0 + (x1 - x0) * i as f32 / n as f32;
            fbox(m, fr, [x - 0.04, yt + 0.16, z0 - 0.3], [x + 0.04, yt + 0.26, z1 + 0.3], &wood, PY | PX | NX | NY, 1.0, 1.0);
        }
        // bougainvillea over the pergola: canopy on the rafters + the climber at a post
        life.push(Anchor::new(Kind::PergolaTop, fr.p(0.5 * (x0 + x1), yt + 0.27, 0.5 * (z0 + z1)), fr.z, Vec3::new((x1 - x0) * rng.range(0.6, 1.0), 1.0, z1 - z0), rng.next_u64()));
        life.push(Anchor::new(Kind::Bougainvillea, fr.p(x0 + 0.1, ytop, z1 - 0.1), fr.x * -1.0, Vec3::splat(yt - ytop + 0.4), rng.next_u64()));
    }
    // roof garden: lemon tree, agave, geraniums in pots (PCG terrace_garden)
    let n = 1 + (rng.next_u64() % 2) as usize;
    for k in 0..n {
        let x = if k == 0 { -hw + th + 1.0 } else { hw - th - 1.2 };
        let z = rng.range(-hd + th + 1.0, hd - th - 1.0);
        life.push(Anchor::new(Kind::Terrace, fr.p(x, ytop, z), fr.z, Vec3::ONE, rng.next_u64()));
    }
}

// ============================================================================
// Church
// ============================================================================

fn build_church(m: &mut Mesh, lay: &Layout) {
    let fc = church_frame(lay);
    let y0 = lay.town.plaza.y;
    let mut rng = Rng::new(0xC4_0C4);
    let stone = paint(mat::STONE_BLOCK, [0.94, 0.89, 0.80]);
    let stone2 = paint(mat::STONE_BLOCK, [0.90, 0.83, 0.71]);
    let stone_dk = paint(mat::STONE_BLOCK, [0.76, 0.71, 0.63]);
    let glass = paint(mat::GLASS_DARK, [0.9, 0.85, 0.8]);
    let rp = RoofPaints {
        tile: paint(mat::ROOF_TILE, [0.95, 0.88, 0.82]),
        cap: paint(mat::TERRACOTTA, [0.5, 0.2, 0.1]),
        under: paint(mat::WOOD_PLANK, [0.45, 0.38, 0.3]),
        wall: stone,
    };
    let foot_at = |pts: &[(f32, f32)]| -> f32 {
        let mut lo = y0;
        for (x, z) in pts {
            let q = fc.p(*x, 0.0, *z);
            lo = lo.min(lay.h(q.x, q.z));
        }
        lo - 0.8
    };
    let fl = y0 + 0.9; // church floor
    let foot = foot_at(&[(-11.0, -14.0), (11.0, -14.0), (11.0, 10.0), (-11.0, 10.0), (0.0, 0.0), (-6.0, 12.0), (6.0, 12.0)]);

    // podium + steps
    fbox(m, &fc, [-6.4, foot, -9.6], [6.4, fl, 9.8], &stone_dk, PX | NX | PZ | PY, 0.55, 0.85);
    fbox(m, &fc, [-10.6, foot, -9.6], [10.6, fl, -2.4], &stone_dk, PX | NX | NZ | PZ | PY, 0.55, 0.85);
    fbox(m, &fc, [-5.2, foot, -14.2], [5.2, fl, -9.6], &stone_dk, PX | NX | NZ | PY, 0.55, 0.85);
    for k in 0..5 {
        let z0 = 9.8 + 0.42 * k as f32;
        let top = fl - 0.18 * (k + 1) as f32;
        fbox(m, &fc, [-4.6, foot, z0 - 0.02], [4.6, top, z0 + 0.42], &stone2, PZ | PY | PX | NX, 0.6, 0.9);
    }
    // stair cheeks
    for sx in [-1.0f32, 1.0] {
        let (a, b) = if sx > 0.0 { (4.6, 5.2) } else { (-5.2, -4.6) };
        fbox(m, &fc, [a, foot, 9.6], [b, fl + 0.15, 11.9], &stone2, PZ | PY | PX | NX, 0.6, 1.0);
    }

    // nave
    let eave = y0 + 13.0;
    fbox(m, &fc, [-5.5, fl, -2.6], [5.5, eave, 9.0], &stone, PX | NX, 0.6, 0.85);
    fbox(m, &fc, [-5.78, eave - 0.45, -2.6], [5.78, eave, 9.0], &stone2, PX | NX | NY, 0.75, 0.7);
    for sx in [-1.0f32, 1.0] {
        // buttresses
        for z in [-1.0f32, 2.9, 6.8] {
            let (a, b) = if sx > 0.0 { (5.5, 6.2) } else { (-6.2, -5.5) };
            fbox(m, &fc, [a, fl, z - 0.45], [b, y0 + 9.5, z + 0.45], &stone2, if sx > 0.0 { PX } else { NX } | PZ | NZ | PY, 0.6, 0.95);
        }
        // tall arched windows
        let side = fc.sub(sx * 5.5, 0.0, 0.0, sx * FRAC_PI_2);
        for zc in [0.95f32, 4.85] {
            let cx = -sx * zc; // side frame x' = -sx * z
            arched_window(m, &side, cx, y0 + 5.0, y0 + 9.0, 0.62, &glass, &stone2);
        }
    }
    // nave roof (ridge along z)
    let tanp = 0.45;
    {
        let f2 = fc.sub(0.0, 0.0, 0.0, FRAC_PI_2); // X' = -Z, Z' = X
        let ov = 0.45;
        roof_gable(m, &f2, -9.2, 2.6, -5.5 - ov, 5.5 + ov, eave - ov * tanp, tanp, 0.18, None, &rp, [false, false]);
    }

    // facade
    let ff = fc.sub(0.0, 0.0, 9.0, 0.0);
    let yc = y0 + 13.8;
    let apex = yc + 4.6;
    let zf = 0.7;
    let ffz = ff.sub(0.0, 0.0, zf, 0.0);
    let portal_hw = 1.45;
    let spring = fl + 3.5;
    let rose_c = y0 + 10.3;
    let rose_r = 1.75;
    let rose_s = 2.1;
    let holes = [[-portal_hw, portal_hw, fl, spring + portal_hw], [-rose_s, rose_s, rose_c - rose_s, rose_c + rose_s]];
    facade(m, &ffz, -6.2, 6.2, fl, yc, &holes, &stone, &|y| if y < fl + 0.5 { 0.7 } else { 1.0 });
    spandrel(m, &ffz, 0.0, spring, portal_hw, portal_hw, 0.0, true, &stone, 12);
    round_hole(m, &ffz, 0.0, rose_c, rose_r, rose_s, 0.0, &stone, 32);
    // portal: jambs, intrados, door, tympanum, archivolt
    let pd = zf + 0.25;
    ffz.quad(m, [[-portal_hw, fl, 0.0], [-portal_hw, fl, -pd], [-portal_hw, spring, -pd], [-portal_hw, spring, 0.0]], &stone2, [0.8, 0.5, 0.5, 0.8]);
    ffz.quad(m, [[portal_hw, fl, -pd], [portal_hw, fl, 0.0], [portal_hw, spring, 0.0], [portal_hw, spring, -pd]], &stone2, [0.5, 0.8, 0.8, 0.5]);
    intrados(m, &ffz, 0.0, spring, portal_hw, -pd, 0.0, &stone2, 12, 0.6);
    let door = paint(mat::WOOD_PAINT, [0.22, 0.12, 0.06]);
    ffz.quad(m, [[-portal_hw, fl, -pd], [portal_hw, fl, -pd], [portal_hw, spring, -pd], [-portal_hw, spring, -pd]], &door, [0.4; 4]);
    for x in [-0.75f32, 0.75] {
        for (ya, yb) in [(fl + 0.3, fl + 1.5), (fl + 1.7, spring - 0.25)] {
            fbox(m, &ffz, [x - 0.55, ya, -pd], [x + 0.55, yb, -pd + 0.04], &door, PZ | PY | PX | NX, 0.45, 0.5);
        }
    }
    fan(m, &ffz, 0.0, spring, portal_hw, 0.0, PI, -pd, &stone, 12);
    fbox(m, &ffz, [-portal_hw, spring - 0.12, -pd], [portal_hw, spring, -pd + 0.1], &stone2, PZ | PY, 0.6, 0.6);
    for k in 0..3 {
        let r0 = portal_hw + 0.18 * k as f32;
        ring_moulding(m, &ffz, 0.0, spring, r0, r0 + 0.18, 0.0, PI, 0.08 + 0.06 * (2 - k) as f32, 0.08 + 0.06 * (2 - k) as f32, &stone2, 14);
        for sx in [-1.0f32, 1.0] {
            let (a, b) = if sx > 0.0 { (r0, r0 + 0.18) } else { (-r0 - 0.18, -r0) };
            fbox(m, &ffz, [a, fl, 0.0], [b, spring, 0.08 + 0.06 * (2 - k) as f32], &stone2, PZ | PX | NX, 0.6, 1.0);
        }
    }
    // rose window
    {
        let rd = 0.5;
        // reveal (cylindrical)
        let segs = 32;
        for i in 0..segs {
            let a = i as f32 / segs as f32 * TAU;
            let b = (i + 1) as f32 / segs as f32 * TAU;
            let mid = 0.5 * (a + b);
            let pts = [
                [rose_r * a.cos(), rose_c + rose_r * a.sin(), 0.0],
                [rose_r * a.cos(), rose_c + rose_r * a.sin(), -rd],
                [rose_r * b.cos(), rose_c + rose_r * b.sin(), -rd],
                [rose_r * b.cos(), rose_c + rose_r * b.sin(), 0.0],
            ];
            ffz.poly(m, &pts, [-mid.cos(), -mid.sin(), 0.0], &stone2, &[0.9, 0.6, 0.6, 0.9]);
        }
        fan(m, &ffz, 0.0, rose_c, rose_r, 0.0, TAU, -rd, &glass, 32);
        ring_moulding(m, &ffz, 0.0, rose_c, 0.0, 0.32, 0.0, TAU, -rd + 0.18, 0.15, &stone2, 12);
        for k in 0..12 {
            let a = k as f32 / 12.0 * TAU;
            let sub = ffz.sub(0.0, rose_c, -rd, 0.0);
            let (c, s) = a.sin_cos();
            let _ = (c, s);
            // spoke as a thin rotated box in the facade plane
            let dir = Vec2::new(a.cos(), a.sin());
            let nrm = Vec2::new(-dir.y, dir.x) * 0.05;
            let p0 = dir * 0.3;
            let p1 = dir * rose_r;
            let q = |p: Vec2, z: f32| [p.x, p.y, z];
            let z1 = 0.16;
            sub.poly(m, &[q(p0 - nrm, z1), q(p1 - nrm, z1), q(p1 + nrm, z1), q(p0 + nrm, z1)], [0.0, 0.0, 1.0], &stone2, &[1.0]);
            sub.poly(m, &[q(p0 + nrm, 0.0), q(p1 + nrm, 0.0), q(p1 + nrm, z1), q(p0 + nrm, z1)], [nrm.x, nrm.y, 0.0], &stone2, &[0.8]);
            sub.poly(m, &[q(p0 - nrm, 0.0), q(p1 - nrm, 0.0), q(p1 - nrm, z1), q(p0 - nrm, z1)], [-nrm.x, -nrm.y, 0.0], &stone2, &[0.8]);
        }
        ring_moulding(m, &ffz, 0.0, rose_c, 0.95, 1.08, 0.0, TAU, -rd + 0.15, 0.13, &stone2, 24);
        ring_moulding(m, &ffz, 0.0, rose_c, rose_r, rose_r + 0.35, 0.0, TAU, 0.14, 0.14, &stone2, 32);
    }
    // facade sides, back, cornice, pediment, pilasters, string course
    fbox(m, &ff, [-6.2, fl, 0.0], [6.2, yc, zf], &stone, PX | NX | NZ, 0.7, 1.0);
    fbox(m, &ff, [-6.5, yc - 0.4, -0.1], [6.5, yc, zf + 0.3], &stone2, PZ | PY | NY | PX | NX | NZ, 0.8, 1.0);
    ff.poly(m, &[[-6.2, yc, zf], [6.2, yc, zf], [0.0, apex, zf]], [0.0, 0.0, 1.0], &stone, &[1.0]);
    ff.poly(m, &[[-6.2, yc, 0.0], [6.2, yc, 0.0], [0.0, apex, 0.0]], [0.0, 0.0, -1.0], &stone, &[0.8]);
    // oculus in the pediment
    fan(m, &ff.sub(0.0, 0.0, zf + 0.01, 0.0), 0.0, yc + 1.7, 0.55, 0.0, TAU, 0.0, &glass, 16);
    ring_moulding(m, &ff.sub(0.0, 0.0, zf, 0.0), 0.0, yc + 1.7, 0.55, 0.8, 0.0, TAU, 0.1, 0.1, &stone2, 16);
    for sx in [-1.0f32, 1.0] {
        // raking coping
        let a = Vec2::new(sx * 6.6, yc - 0.05);
        let b = Vec2::new(0.0, apex + 0.25);
        let d = (b - a).normalize();
        let up = Vec2::new(-d.y, d.x) * if sx > 0.0 { -1.0 } else { 1.0 };
        let th = 0.35;
        let (z0, z1) = (-0.15, zf + 0.3);
        let t0 = a + up * th;
        let t1 = b + up * th;
        let q = |p: Vec2, z: f32| [p.x, p.y, z];
        ff.poly(m, &[q(t0, z1), q(t1, z1), q(t1, z0), q(t0, z0)], [up.x, up.y, 0.0], &stone2, &[1.0]);
        ff.poly(m, &[q(a, z1), q(b, z1), q(t1, z1), q(t0, z1)], [0.0, 0.0, 1.0], &stone2, &[1.0]);
        ff.poly(m, &[q(a, z0), q(b, z0), q(t1, z0), q(t0, z0)], [0.0, 0.0, -1.0], &stone2, &[0.9]);
        ff.poly(m, &[q(a, z0), q(b, z0), q(b, z1), q(a, z1)], [-up.x, -up.y, 0.0], &stone2, &[0.6]);
        // corner pilasters
        let (x0, x1) = if sx > 0.0 { (5.3, 6.2) } else { (-6.2, -5.3) };
        fbox(m, &ff, [x0, fl, zf], [x1, yc - 0.4, zf + 0.22], &stone2, PZ | PX | NX, 0.7, 0.9);
        let (x0, x1) = if sx > 0.0 { (3.1, 3.8) } else { (-3.8, -3.1) };
        fbox(m, &ff, [x0, fl, zf], [x1, yc - 0.4, zf + 0.15], &stone2, PZ | PX | NX, 0.7, 0.9);
        // finials
        fbox(m, &ff, [sx * 6.2 - 0.3, yc, 0.05], [sx * 6.2 + 0.3, yc + 0.9, zf + 0.25], &stone2, NOBOT, 0.9, 1.0);
    }
    fbox(m, &ff, [-6.2, y0 + 7.4, zf], [6.2, y0 + 7.65, zf + 0.12], &stone2, PZ | PY | NY | PX | NX, 0.9, 1.0);
    // cross on the apex
    let metal = paint(mat::METAL, [0.25, 0.22, 0.18]);
    fbox(m, &ff, [-0.07, apex + 0.2, 0.25], [0.07, apex + 2.0, 0.45], &metal, NOBOT, 1.0, 1.0);
    fbox(m, &ff, [-0.5, apex + 1.3, 0.25], [0.5, apex + 1.44, 0.45], &metal, ALL, 1.0, 1.0);

    // crossing tower (tiburio) and transepts
    let tib = y0 + 15.6;
    fbox(m, &fc, [-5.8, fl, -9.2], [5.8, tib, -2.6], &stone, PX | NX | NZ | PZ | PY, 0.6, 1.0);
    fbox(m, &fc, [-6.05, tib - 0.45, -9.45], [6.05, tib, -2.35], &stone2, SIDES | NY | PY, 0.75, 1.0);
    for sx in [-1.0f32, 1.0] {
        let (x0, x1) = if sx > 0.0 { (5.8, 10.2) } else { (-10.2, -5.8) };
        let te = y0 + 11.6;
        fbox(m, &fc, [x0, fl, -8.6], [x1, te, -3.2], &stone, PX | NX | PZ | NZ, 0.6, 0.85);
        let tf = fc.sub(0.5 * (x0 + x1), 0.0, -5.9, 0.0);
        let hx = 0.5 * (x1 - x0);
        let (gx0, gx1, ends) = if sx > 0.0 { (-hx - 0.4, hx + 0.25, [false, true]) } else { (-hx - 0.25, hx + 0.4, [true, false]) };
        let gw = if sx > 0.0 { (-hx, hx, 2.7, te) } else { (-hx, hx, 2.7, te) };
        roof_gable(m, &tf, gx0, gx1, -3.15, 3.15, te - 0.45 * tanp, tanp, 0.16, Some(gw), &rp, ends);
        // round window on the transept end
        let endf = fc.sub(sx * 10.2, 0.0, -5.9, sx * FRAC_PI_2);
        fan(m, &endf.sub(0.0, 0.0, 0.02, 0.0), 0.0, y0 + 8.0, 1.0, 0.0, TAU, 0.0, &glass, 20);
        ring_moulding(m, &endf, 0.0, y0 + 8.0, 1.0, 1.35, 0.0, TAU, 0.14, 0.14, &stone2, 20);
        arched_window(m, &endf, 0.0, y0 + 2.8, y0 + 5.6, 0.5, &glass, &stone2);
    }
    // drum + dome
    let dc = fc.p(0.0, 0.0, -5.9);
    let dbase = tib;
    let dr = 4.3;
    let dtop = dbase + 4.2;
    lathe(m, Vec3::new(dc.x, dbase, dc.z), &[(dr, 0.0, 0.6), (dr, 4.2, 0.95)], 24, 0.0, TAU, &stone, false);
    lathe(m, Vec3::new(dc.x, dbase, dc.z), &[(dr + 0.25, -0.05, 0.7), (dr + 0.25, 0.3, 0.9), (dr, 0.3, 0.8)], 24, 0.0, TAU, &stone2, false);
    lathe(m, Vec3::new(dc.x, dtop, dc.z), &[(dr, -0.1, 0.7), (dr + 0.4, -0.1, 0.7), (dr + 0.4, 0.4, 1.0), (dr - 0.1, 0.4, 0.8)], 24, 0.0, TAU, &stone2, false);
    for k in 0..8 {
        let a = (k as f32 + 0.5) / 8.0 * TAU;
        let dir = Vec2::new(a.cos(), a.sin());
        let wf = Fr::new(Vec3::new(dc.x, 0.0, dc.z) + Vec3::new(dir.x, 0.0, dir.y) * (dr * 0.985), dir);
        arched_window(m, &wf, 0.0, dbase + 1.0, dbase + 2.9, 0.42, &glass, &stone2);
        let a2 = k as f32 / 8.0 * TAU;
        let d2 = Vec2::new(a2.cos(), a2.sin());
        let pf = Fr::new(Vec3::new(dc.x, 0.0, dc.z) + Vec3::new(d2.x, 0.0, d2.y) * dr, d2);
        fbox(m, &pf, [-0.25, dbase + 0.3, -0.1], [0.25, dtop - 0.1, 0.2], &stone2, PZ | PX | NX, 0.8, 0.9);
    }
    let copper = paint(mat::COPPER, [1.0, 1.0, 1.0]).aux(0.72);
    let dh = 5.4;
    let dr2 = dr + 0.15;
    let mut prof = Vec::new();
    let rings = 10;
    for i in 0..=rings {
        let f = i as f32 / rings as f32 * FRAC_PI_2;
        // slightly pointed (raised) dome
        prof.push((dr2 * f.cos(), 0.4 + dh * f.sin().powf(0.9), 0.75 + 0.25 * f.sin()));
    }
    lathe(m, Vec3::new(dc.x, dtop, dc.z), &prof, 32, 0.0, TAU, &copper, true);
    // ribs
    let rib = paint(mat::COPPER, [0.95, 0.95, 0.95]).aux(0.45);
    for k in 0..8 {
        let a = k as f32 / 8.0 * TAU;
        let dir = Vec3::new(a.cos(), 0.0, a.sin());
        let side = Vec3::new(-a.sin(), 0.0, a.cos()) * 0.1;
        for i in 0..rings {
            let (r0, y0r, _) = prof[i];
            let (r1, y1r, _) = prof[i + 1];
            let c0 = Vec3::new(dc.x, dtop + y0r, dc.z) + dir * r0;
            let c1 = Vec3::new(dc.x, dtop + y1r, dc.z) + dir * r1;
            let n0 = (dir * (y1r - y0r) + Vec3::Y * (r0 - r1)).normalize() * 0.09;
            poly_n(m, &[c0 + side + n0, c1 + side + n0, c1 - side + n0, c0 - side + n0], n0, &rib, &[1.0]);
            poly_n(m, &[c0 + side, c1 + side, c1 + side + n0, c0 + side + n0], side, &rib, &[0.85]);
            poly_n(m, &[c0 - side, c1 - side, c1 - side + n0, c0 - side + n0], -side, &rib, &[0.85]);
        }
    }
    // lantern
    let ly = dtop + 0.4 + dh;
    lathe(m, Vec3::new(dc.x, ly - 0.2, dc.z), &[(1.0, 0.0, 0.8), (1.0, 1.8, 1.0), (1.2, 1.8, 1.0), (1.2, 2.05, 1.0), (0.0, 2.05, 1.0)], 8, 0.0, TAU, &stone, false);
    lathe(m, Vec3::new(dc.x, ly + 1.85, dc.z), &[(1.0, 0.0, 1.0), (0.5, 0.6, 1.0), (0.12, 1.0, 1.0), (0.12, 1.4, 1.0), (0.0, 1.45, 1.0)], 8, 0.0, TAU, &copper, true);
    for k in 0..8 {
        let a = (k as f32 + 0.5) / 8.0 * TAU;
        let dir = Vec2::new(a.cos(), a.sin());
        let wf = Fr::new(Vec3::new(dc.x, 0.0, dc.z) + Vec3::new(dir.x, 0.0, dir.y) * 0.95, dir);
        wf.quad(m, [[-0.22, ly + 0.2, 0.0], [0.22, ly + 0.2, 0.0], [0.22, ly + 1.3, 0.0], [-0.22, ly + 1.3, 0.0]], &glass, [0.8; 4]);
    }
    let cross_y = ly + 3.3;
    let cf = Fr::new(Vec3::new(dc.x, 0.0, dc.z), v2(fc.z));
    fbox(m, &cf, [-0.05, cross_y - 0.1, -0.05], [0.05, cross_y + 1.5, 0.05], &metal, NOBOT, 1.0, 1.0);
    fbox(m, &cf, [-0.4, cross_y + 0.85, -0.05], [0.4, cross_y + 0.95, 0.05], &metal, ALL, 1.0, 1.0);

    // apse
    let ac = fc.p(0.0, 0.0, -9.2);
    let ar = 4.5;
    let a_top = y0 + 11.0;
    let (aa0, aa1) = {
        // local -z half: angles where the local direction has negative z
        let zx = fc.z.x.atan2(fc.z.z); // not used directly
        let _ = zx;
        // world angle of local +x
        let ax = fc.x.z.atan2(fc.x.x);
        (ax, ax + PI) // sweeps from +x through -z (since -z = x rotated by +90 deg in the xz plane? check)
    };
    // determine which half faces away from the nave
    let mid = 0.5 * (aa0 + aa1);
    let mid_dir = Vec3::new(mid.cos(), 0.0, mid.sin());
    let (b0, b1) = if mid_dir.dot(fc.z) < 0.0 { (aa0, aa1) } else { (aa0 - PI, aa0) };
    lathe(m, Vec3::new(ac.x, fl, ac.z), &[(ar, 0.0, 0.6), (ar, a_top - fl, 0.85)], 14, b0, b1, &stone, false);
    lathe(m, Vec3::new(ac.x, foot, ac.z), &[(ar + 0.3, 0.0, 0.5), (ar + 0.3, fl - foot, 0.8), (ar, fl - foot, 0.8)], 14, b0, b1, &stone_dk, false);
    lathe(m, Vec3::new(ac.x, a_top, ac.z), &[(ar, -0.4, 0.75), (ar + 0.3, -0.4, 0.7), (ar + 0.3, 0.0, 0.9), (ar + 0.55, 0.0, 0.9), (0.0, 2.0, 1.0)], 14, b0, b1, &stone2, false);
    // tile cone over the apse
    lathe(m, Vec3::new(ac.x, a_top + 0.02, ac.z), &[(ar + 0.55, 0.0, 0.9), (0.0, 2.0, 1.0)], 14, b0, b1, &rp.tile, false);
    for k in 0..3 {
        let a = b0 + (b1 - b0) * (k as f32 + 1.0) / 4.0;
        let dir = Vec2::new(a.cos(), a.sin());
        let wf = Fr::new(Vec3::new(ac.x, 0.0, ac.z) + Vec3::new(dir.x, 0.0, dir.y) * (ar - 0.02), dir);
        arched_window(m, &wf, 0.0, y0 + 4.5, y0 + 7.6, 0.4, &glass, &stone2);
    }

    // campanile
    let cpf = fc.sub(9.9, 0.0, 4.8, 0.0);
    let hs = 2.8;
    let cfoot = {
        let mut lo = y0;
        for (x, z) in [(-hs, -hs), (hs, -hs), (hs, hs), (-hs, hs)] {
            let q = cpf.p(x, 0.0, z);
            lo = lo.min(lay.h(q.x, q.z));
        }
        lo - 0.8
    };
    let cst = paint(mat::STONE_BLOCK, [0.91, 0.84, 0.72]);
    let shaft_top = y0 + 23.0;
    fbox(m, &cpf, [-hs - 0.25, cfoot, -hs - 0.25], [hs + 0.25, y0 + 1.4, hs + 0.25], &stone_dk, NOBOT, 0.55, 0.85);
    fbox(m, &cpf, [-hs, y0 + 1.4, -hs], [hs, shaft_top, hs], &cst, SIDES, 0.7, 1.0);
    for yb in [y0 + 8.0, y0 + 15.5, shaft_top] {
        fbox(m, &cpf, [-hs - 0.15, yb - 0.3, -hs - 0.15], [hs + 0.15, yb, hs + 0.15], &stone2, SIDES | PY | NY, 0.85, 1.0);
    }
    // pilaster strips on the corners
    for (sx, sz) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let (x0, x1) = if sx > 0.0 { (hs - 0.6, hs + 0.08) } else { (-hs - 0.08, -hs + 0.6) };
        let (z0, z1) = if sz > 0.0 { (hs - 0.6, hs + 0.08) } else { (-hs - 0.08, -hs + 0.6) };
        fbox(m, &cpf, [x0, y0 + 1.4, z0], [x1, shaft_top - 0.3, z1], &stone2, SIDES, 0.8, 1.0);
    }
    for k in 0..4 {
        let sf = cpf.sub(0.0, 0.0, 0.0, k as f32 * FRAC_PI_2).sub(0.0, 0.0, hs, 0.0);
        for yy in [y0 + 4.5, y0 + 11.5, y0 + 18.0] {
            arched_window(m, &sf, 0.0, yy, yy + 1.6, 0.22, &glass, &stone2);
        }
        if k == 0 {
            // clock facing the plaza
            let cy = y0 + 20.2;
            let face = paint(mat::PLASTER, [0.95, 0.93, 0.86]);
            fan(m, &sf.sub(0.0, 0.0, 0.06, 0.0), 0.0, cy, 1.05, 0.0, TAU, 0.0, &face, 24);
            ring_moulding(m, &sf, 0.0, cy, 1.05, 1.3, 0.0, TAU, 0.12, 0.12, &stone2, 24);
            let hand = paint(mat::METAL, [0.05, 0.05, 0.05]);
            let hf = sf.sub(0.0, cy, 0.09, 0.0);
            for (ang, len, w) in [(1.2f32, 0.6f32, 0.06f32), (-0.4, 0.9, 0.04)] {
                let d = Vec2::new(ang.cos(), ang.sin());
                let nn = Vec2::new(-d.y, d.x) * w;
                let q = |p: Vec2| [p.x, p.y, 0.0];
                hf.poly(m, &[q(-nn), q(d * len - nn), q(d * len + nn), q(nn)], [0.0, 0.0, 1.0], &hand, &[1.0]);
            }
        }
    }
    // belfry
    let b_lo = shaft_top;
    let b_spring = y0 + 26.4;
    let b_hi = y0 + 28.4;
    let pier = 0.95;
    let open_hw = hs - pier; // half width of the opening span
    let ar2 = 0.5 * (open_hw - 0.12);
    for (sx, sz) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let (x0, x1) = if sx > 0.0 { (hs - pier, hs) } else { (-hs, -hs + pier) };
        let (z0, z1) = if sz > 0.0 { (hs - pier, hs) } else { (-hs, -hs + pier) };
        fbox(m, &cpf, [x0, b_lo, z0], [x1, b_hi, z1], &cst, SIDES, 0.85, 1.0);
    }
    for k in 0..4 {
        let sf = cpf.sub(0.0, 0.0, 0.0, k as f32 * FRAC_PI_2);
        let t = 0.55;
        for cx in [-ar2 - 0.12, ar2 + 0.12] {
            spandrel(m, &sf, cx, b_spring, ar2, b_hi - b_spring, hs, true, &cst, 8);
            spandrel(m, &sf, cx, b_spring, ar2, b_hi - b_spring, hs - t, false, &cst, 8);
            intrados(m, &sf, cx, b_spring, ar2, hs - t, hs, &cst, 8, 0.75);
        }
        // fill between the two arches above the column
        sf.quad(m, [[-0.12, b_spring, hs], [0.12, b_spring, hs], [0.12, b_hi, hs], [-0.12, b_hi, hs]], &cst, [0.9; 4]);
        // the inner faces of the corner piers facing the opening
        sf.quad(m, [[open_hw, b_lo, hs], [open_hw, b_lo, hs - pier], [open_hw, b_spring, hs - pier], [open_hw, b_spring, hs]], &cst, [0.8; 4]);
        // column + capital + sill
        lathe(m, sf.p(0.0, b_lo + 0.3, hs - 0.3), &[(0.15, 0.0, 0.8), (0.13, b_spring - b_lo - 0.6, 1.0)], 8, 0.0, TAU, &stone2, false);
        fbox(m, &sf, [-0.25, b_spring - 0.3, hs - 0.55], [0.25, b_spring, hs - 0.05], &stone2, ALL, 0.9, 1.0);
        fbox(m, &sf, [-open_hw, b_lo, hs - 0.6], [open_hw, b_lo + 0.3, hs + 0.05], &stone2, PZ | PY, 0.8, 0.9);
    }
    // belfry floor and ceiling
    cpf.quad(m, [[-hs, b_lo + 0.3, hs], [hs, b_lo + 0.3, hs], [hs, b_lo + 0.3, -hs], [-hs, b_lo + 0.3, -hs]], &stone_dk, [0.5; 4]);
    cpf.quad(m, [[-hs, b_hi, -hs], [hs, b_hi, -hs], [hs, b_hi, hs], [-hs, b_hi, hs]], &stone_dk, [0.35; 4]);
    // bells
    let bronze = paint(mat::COPPER, [0.85, 0.75, 0.55]).aux(0.3);
    let wood = paint(mat::WOOD_PLANK, [0.4, 0.3, 0.2]);
    fbox(m, &cpf, [-hs + pier, b_spring + 0.8, -0.15], [hs - pier, b_spring + 1.05, 0.15], &wood, ALL, 0.6, 0.6);
    let bc = cpf.p(0.0, b_spring - 0.7, 0.0);
    lathe(m, bc, &[(0.85, 0.0, 0.5), (0.8, 0.12, 0.6), (0.58, 0.55, 0.65), (0.5, 1.2, 0.7), (0.3, 1.45, 0.7), (0.0, 1.5, 0.7)], 14, 0.0, TAU, &bronze, true);
    lathe(m, bc, &[(0.0, 0.05, 0.3), (0.78, 0.05, 0.3)], 14, 0.0, TAU, &paint(mat::METAL, [0.05, 0.05, 0.05]), false);
    // cornice + pyramid roof + cross
    fbox(m, &cpf, [-hs - 0.3, b_hi, -hs - 0.3], [hs + 0.3, b_hi + 0.45, hs + 0.3], &stone2, SIDES | NY | PY, 0.85, 1.0);
    let roof_y = b_hi + 0.45;
    let apex_c = y0 + 33.4;
    roof_pyramid(m, &cpf, hs + 0.1, hs + 0.1, roof_y, apex_c, &rp);
    fbox(m, &cpf, [-0.06, apex_c - 0.2, -0.06], [0.06, apex_c + 1.8, 0.06], &metal, NOBOT, 1.0, 1.0);
    fbox(m, &cpf, [-0.45, apex_c + 1.0, -0.06], [0.45, apex_c + 1.12, 0.06], &metal, ALL, 1.0, 1.0);
    let _ = rng.f();
}

/// Applied (shallow) arched window: glass + proud stone surround on the frame's z = 0 face.
#[allow(clippy::too_many_arguments)]
fn arched_window(m: &mut Mesh, f: &Fr, cx: f32, ya: f32, ys: f32, r: f32, glass: &Paint, stone: &Paint) {
    let z = 0.03;
    f.quad(m, [[cx - r, ya, z], [cx + r, ya, z], [cx + r, ys, z], [cx - r, ys, z]], glass, [0.8; 4]);
    fan(m, &f.sub(0.0, 0.0, z, 0.0), cx, ys, r, 0.0, PI, 0.0, glass, 8);
    let s = 0.16;
    let d = 0.12;
    fbox(m, f, [cx - r - s, ya, -0.02], [cx - r, ys, d], stone, PZ | NX | PX, 0.9, 1.0);
    fbox(m, f, [cx + r, ya, -0.02], [cx + r + s, ys, d], stone, PZ | PX | NX, 0.9, 1.0);
    ring_moulding(m, f, cx, ys, r, r + s, 0.0, PI, d, d + 0.02, stone, 8);
    fbox(m, f, [cx - r - s - 0.05, ya - 0.14, -0.02], [cx + r + s + 0.05, ya, d + 0.04], stone, PZ | PY | NY | PX | NX, 0.85, 1.0);
}

// ============================================================================
// Plaza: fountain, benches, cafe
// ============================================================================

/// Grindable edges of the town plaza for the skateboard
/// (`play::world::grind_rails`): the fountain's outer rim (a closed ring,
/// 3.7 m radius, 0.84 m up) and the seat edge of every stone bench, placed
/// exactly as [`build_plaza`] places them. Polylines (m, world) + radius.
pub fn plaza_grind_lines(lay: &Layout) -> Vec<(Vec<Vec3>, f32)> {
    let t = &lay.town;
    let pc = t.plaza;
    let y = pc.y;
    let p2 = v2(pc);
    let mut out = Vec::new();
    let n = 40;
    let ring: Vec<Vec3> = (0..=n).map(|k| {
        let a = TAU * k as f32 / n as f32;
        Vec3::new(pc.x + a.cos() * 3.66, y + 0.84, pc.z + a.sin() * 3.66)
    }).collect();
    out.push((ring, 0.12));
    let mut angs: Vec<f32> = t
        .radials
        .iter()
        .map(|r| {
            let q = r.iter().find(|p| v2(**p).distance(p2) > t.plaza_radius + 1.0).copied().unwrap_or(r[0]);
            let d = v2(q) - p2;
            d.y.atan2(d.x)
        })
        .collect();
    angs.sort_by(|a, b| a.total_cmp(b));
    let ch = v2(t.church) - p2;
    let ch_a = ch.y.atan2(ch.x);
    let mut sectors: Vec<(f32, f32)> = Vec::new();
    for i in 0..angs.len() {
        let a0 = angs[i];
        let mut a1 = angs[(i + 1) % angs.len()];
        if a1 <= a0 {
            a1 += TAU;
        }
        sectors.push((0.5 * (a0 + a1), a1 - a0));
    }
    let ang_dist = |a: f32, b: f32| ((a - b + PI).rem_euclid(TAU) - PI).abs();
    let mut order: Vec<usize> = (0..sectors.len()).collect();
    order.sort_by(|a, b| ang_dist(sectors[*b].0, ch_a).total_cmp(&ang_dist(sectors[*a].0, ch_a)));
    for (si, (mid, _)) in sectors.iter().enumerate() {
        if ang_dist(*mid, ch_a) < 0.45 || order.len() >= 2 && (si == order[0] || si == order[1]) {
            continue;
        }
        let dir = Vec2::new(mid.cos(), mid.sin());
        let f = Fr::new(Vec3::new(p2.x + dir.x * 11.5, 0.0, p2.y + dir.y * 11.5), -dir);
        out.push((vec![f.p(-1.0, y + 0.5, 0.0), f.p(1.0, y + 0.5, 0.0)], 0.25));
    }
    out
}

/// Sectors of the plaza between its radial streets that hold neither a cafe
/// nor the church front: (mid angle, angular width). The skate spot uses the
/// widest one.
pub fn plaza_free_sectors(lay: &Layout) -> Vec<(f32, f32)> {
    plaza_sectors(lay).0
}

/// Mid angles of the two cafe sectors (tables with umbrellas near the rim).
pub fn plaza_cafe_angles(lay: &Layout) -> Vec<f32> {
    plaza_sectors(lay).1
}

fn plaza_sectors(lay: &Layout) -> (Vec<(f32, f32)>, Vec<f32>) {
    let t = &lay.town;
    let p2 = v2(t.plaza);
    let mut angs: Vec<f32> = t
        .radials
        .iter()
        .map(|r| {
            let q = r.iter().find(|p| v2(**p).distance(p2) > t.plaza_radius + 1.0).copied().unwrap_or(r[0]);
            let d = v2(q) - p2;
            d.y.atan2(d.x)
        })
        .collect();
    angs.sort_by(|a, b| a.total_cmp(b));
    let ch = v2(t.church) - p2;
    let ch_a = ch.y.atan2(ch.x);
    let ang_dist = |a: f32, b: f32| ((a - b + PI).rem_euclid(TAU) - PI).abs();
    let mut sectors: Vec<(f32, f32)> = Vec::new();
    for i in 0..angs.len() {
        let a0 = angs[i];
        let mut a1 = angs[(i + 1) % angs.len()];
        if a1 <= a0 {
            a1 += TAU;
        }
        sectors.push((0.5 * (a0 + a1), a1 - a0));
    }
    let mut order: Vec<usize> = (0..sectors.len()).collect();
    order.sort_by(|a, b| ang_dist(sectors[*b].0, ch_a).total_cmp(&ang_dist(sectors[*a].0, ch_a)));
    let free = sectors
        .iter()
        .enumerate()
        .filter(|(si, (mid, _))| ang_dist(*mid, ch_a) >= 0.45 && !(order.len() >= 2 && (*si == order[0] || *si == order[1])))
        .map(|(_, s)| *s)
        .collect();
    let cafes = order.iter().take(2).map(|i| sectors[*i].0).collect();
    (free, cafes)
}

fn build_plaza(c: &mut Content, lay: &Layout, life: &mut Vec<Anchor>) {
    let t = &lay.town;
    let pc = t.plaza;
    let y = pc.y;
    let m = &mut c.opaque;
    let stone = paint(mat::STONE_BLOCK, [0.92, 0.87, 0.78]);
    let stone2 = paint(mat::STONE_BLOCK, [0.84, 0.79, 0.70]);
    let base = Vec3::new(pc.x, y, pc.z);
    // fountain: stepped plinth, basin, central pedestal with upper bowl
    lathe(m, base, &[(4.2, -0.6, 0.6), (4.2, 0.16, 0.85), (3.6, 0.16, 0.8)], 32, 0.0, TAU, &stone2, false);
    lathe(m, base, &[(3.6, 0.1, 0.7), (3.6, 0.72, 0.95), (3.7, 0.74, 1.0), (3.7, 0.84, 1.0), (3.05, 0.84, 1.0), (3.05, 0.78, 0.9), (2.95, 0.7, 0.75), (2.95, 0.25, 0.5)], 32, 0.0, TAU, &stone, false);
    lathe(m, base, &[(2.95, 0.25, 0.5), (0.0, 0.25, 0.4)], 32, 0.0, TAU, &stone2, false);
    lathe(m, base, &[(0.62, 0.25, 0.5), (0.62, 0.45, 0.7), (0.45, 0.55, 0.8), (0.4, 1.6, 0.95), (0.3, 1.62, 0.9), (0.35, 1.7, 0.9), (1.25, 1.95, 1.0), (1.3, 2.05, 1.0), (1.15, 2.05, 1.0), (1.1, 1.98, 0.9)], 16, 0.0, TAU, &stone, true);
    lathe(m, base, &[(0.16, 1.95, 0.8), (0.16, 2.75, 1.0), (0.3, 2.85, 1.0), (0.22, 3.05, 1.0), (0.0, 3.25, 1.0)], 10, 0.0, TAU, &stone, true);
    // water
    let water = paint(mat::GLASS_CLEAR, [0.55, 0.78, 0.82]);
    lathe(&mut c.glass, base, &[(2.95, 0.66, 1.0), (0.4, 0.66, 1.0)], 32, 0.0, TAU, &water, false);
    lathe(&mut c.glass, base, &[(1.1, 1.97, 1.0), (0.16, 1.97, 1.0)], 16, 0.0, TAU, &water, false);
    lathe(&mut c.glass, base, &[(1.32, 0.66, 1.0), (1.32, 2.0, 1.0)], 16, 0.0, TAU, &water, false);
    lathe(&mut c.glass, base, &[(1.32, 2.0, 1.0), (1.32, 0.66, 1.0)], 16, 0.0, TAU, &water, false);

    // sectors between radial entrances
    let p2 = v2(pc);
    let mut angs: Vec<f32> = t
        .radials
        .iter()
        .map(|r| {
            let q = r.iter().find(|p| v2(**p).distance(p2) > t.plaza_radius + 1.0).copied().unwrap_or(r[0]);
            let d = v2(q) - p2;
            d.y.atan2(d.x)
        })
        .collect();
    angs.sort_by(|a, b| a.total_cmp(b));
    let ch = v2(t.church) - p2;
    let ch_a = ch.y.atan2(ch.x);
    let mut sectors: Vec<(f32, f32)> = Vec::new(); // (mid angle, width)
    for i in 0..angs.len() {
        let a0 = angs[i];
        let mut a1 = angs[(i + 1) % angs.len()];
        if a1 <= a0 {
            a1 += TAU;
        }
        sectors.push((0.5 * (a0 + a1), a1 - a0));
    }
    let ang_dist = |a: f32, b: f32| ((a - b + PI).rem_euclid(TAU) - PI).abs();
    let mut rng = Rng::new(0x9_1A2A);
    let bench = |m: &mut Mesh, p: Vec2, fwd: Vec2| {
        let f = Fr::new(Vec3::new(p.x, 0.0, p.y), fwd);
        let g = y;
        fbox(m, &f, [-1.0, g + 0.4, -0.25], [1.0, g + 0.5, 0.25], &stone, ALL, 0.8, 1.0);
        for x in [-0.7f32, 0.7] {
            fbox(m, &f, [x - 0.14, g - 0.05, -0.18], [x + 0.14, g + 0.4, 0.18], &stone2, SIDES, 0.55, 0.75);
        }
    };
    // pick the two sectors farthest from the church for the cafes
    let mut order: Vec<usize> = (0..sectors.len()).collect();
    order.sort_by(|a, b| ang_dist(sectors[*b].0, ch_a).total_cmp(&ang_dist(sectors[*a].0, ch_a)));
    let cafe_secs = [order[0], order[1]];
    let mut lamps = Vec::new();
    for (si, (mid, width)) in sectors.iter().enumerate() {
        if ang_dist(*mid, ch_a) < 0.45 {
            continue;
        }
        let dir = Vec2::new(mid.cos(), mid.sin());
        if cafe_secs.contains(&si) {
            // cafe: tables with umbrellas near the rim
            let n = 3;
            for k in 0..n {
                let a = mid + (k as f32 - 1.0) * (width * 0.22).min(0.25);
                let r = 14.6 + rng.range(-0.4, 0.4);
                let p = p2 + Vec2::new(a.cos(), a.sin()) * r;
                cafe_table(m, Vec3::new(p.x, y, p.y), &mut rng);
            }
            // lemon trees in big pots and geraniums framing the terrace
            for s in [-1.0f32, 1.0] {
                let a = mid + s * (width * 0.22).min(0.25) * 1.9;
                let q = p2 + Vec2::new(a.cos(), a.sin()) * (t.plaza_radius - 1.4);
                life.push(Anchor::new(Kind::BigPot, Vec3::new(q.x, y, q.y), Vec3::new(-a.cos(), 0.0, -a.sin()), Vec3::ONE, rng.next_u64()));
            }
        } else {
            let p = p2 + dir * 11.5;
            bench(m, p, -dir);
            // potted olive / lemon trees either side of the bench, at the rim
            for s in [-1.0f32, 1.0] {
                let a = mid + s * (width * 0.2).min(0.22);
                let q = p2 + Vec2::new(a.cos(), a.sin()) * (t.plaza_radius - 1.2);
                let kind = if rng.f() < 0.5 { Kind::BigPot } else { Kind::Terrace };
                life.push(Anchor::new(kind, Vec3::new(q.x, y, q.y), Vec3::new(-a.cos(), 0.0, -a.sin()), Vec3::ONE, rng.next_u64()));
            }
        }
        let la = mid + width * 0.32;
        let lp = p2 + Vec2::new(la.cos(), la.sin()) * (t.plaza_radius - 1.6);
        lamps.push(Instance::new(Vec3::new(lp.x, y - 0.05, lp.y), rng.range(0.0, TAU), 1.0));
    }
    c.instanced.push(InstancedSet { name: "town_plaza_lamp".into(), mesh: lamp_proto(), instances: lamps, casts_shadow: true });
}

fn cafe_table(m: &mut Mesh, p: Vec3, rng: &mut Rng) {
    cafe_table_opt(m, p, rng, true);
}

/// A cafe table with four chairs (and optionally a parasol), for other districts.
pub(crate) fn cafe_table_at(m: &mut Mesh, p: Vec3, seed: u64, umbrella: bool) {
    cafe_table_opt(m, p, &mut Rng::new(seed), umbrella);
}

fn cafe_table_opt(m: &mut Mesh, p: Vec3, rng: &mut Rng, umbrella: bool) {
    let metal = paint(mat::METAL, [0.12, 0.12, 0.12]);
    let top = paint(mat::STONE_BLOCK, [0.95, 0.94, 0.9]);
    let chair = paint(mat::WOOD_PAINT, *rng.pick(&[[0.12, 0.25, 0.14], [0.55, 0.45, 0.32], [0.85, 0.83, 0.78]]));
    lathe(m, p, &[(0.25, 0.0, 0.5), (0.05, 0.05, 0.6), (0.04, 0.72, 0.9)], 8, 0.0, TAU, &metal, false);
    lathe(m, p, &[(0.0, 0.72, 0.8), (0.42, 0.72, 0.85), (0.42, 0.76, 1.0), (0.0, 0.76, 1.0)], 12, 0.0, TAU, &top, false);
    let rot = rng.range(0.0, TAU);
    for k in 0..4 {
        let a = rot + k as f32 * FRAC_PI_2 + rng.range(-0.2, 0.2);
        let d = Vec2::new(a.cos(), a.sin());
        let cpos = v2(p) + d * rng.range(0.7, 0.85);
        let f = Fr::new(Vec3::new(cpos.x, 0.0, cpos.y), -d);
        let g = p.y;
        fbox(m, &f, [-0.21, g + 0.43, -0.21], [0.21, g + 0.47, 0.21], &chair, ALL, 0.8, 1.0);
        fbox(m, &f, [-0.21, g + 0.47, -0.25], [0.21, g + 0.9, -0.21], &chair, ALL, 0.9, 1.0);
        for (x, z) in [(-0.18f32, -0.18f32), (0.18, -0.18), (0.18, 0.18), (-0.18, 0.18)] {
            fbox(m, &f, [x - 0.02, g, z - 0.02], [x + 0.02, g + 0.43, z + 0.02], &metal, PX | NZ, 0.6, 0.9);
        }
    }
    if !umbrella {
        return;
    }
    // umbrella
    let fab = paint(mat::FABRIC, *rng.pick(&[[0.92, 0.88, 0.78], [0.85, 0.82, 0.7], [0.55, 0.12, 0.1], [0.15, 0.3, 0.2]]));
    lathe(m, p, &[(0.03, 0.76, 0.8), (0.03, 2.55, 1.0)], 6, 0.0, TAU, &metal, false);
    let ur = 1.6;
    lathe(m, p, &[(ur, 2.05, 1.0), (0.12, 2.5, 1.0), (0.0, 2.6, 1.0)], 8, 0.0, TAU, &fab, false);
    lathe(m, p, &[(0.0, 2.48, 0.6), (ur - 0.02, 2.04, 0.75)], 8, 0.0, TAU, &fab, false);
    lathe(m, p, &[(ur, 1.85, 0.8), (ur, 2.05, 1.0)], 8, 0.0, TAU, &fab, false);
    lathe(m, p, &[(ur - 0.01, 2.05, 0.6), (ur - 0.01, 1.85, 0.6)], 8, 0.0, TAU, &fab, false);
}

// ============================================================================
// Town wall, towers, gatehouses
// ============================================================================

struct WallStation {
    c: Vec2,
    n: Vec2,
    s: f32,
    g_in: f32,
    g_out: f32,
    top: f32,
    skip_after: bool,
}

fn build_wall(m: &mut Mesh, lay: &Layout, plan: &TownPlan) {
    let t = &lay.town;
    let p2 = v2(t.plaza);
    let wall2: Vec<Vec2> = t.wall.iter().map(|p| v2(*p)).collect();
    let st = Street::new(wall2, 0.0, true);
    let total = st.len();
    let stone = paint(mat::STONE_BLOCK, [0.90, 0.85, 0.75]);
    let stone_b = paint(mat::STONE_BLOCK, [0.82, 0.77, 0.68]);
    let mut rng = Rng::new(0x3A11);

    // gate positions along the wall
    let gate_hw = 5.6;
    let cut = 4.7;
    let mut gate_s: Vec<f32> = Vec::new();
    for (gp, _) in &plan.gates {
        let mut best = (f32::MAX, 0.0);
        let n = 2000;
        for i in 0..n {
            let s = total * i as f32 / n as f32;
            let d = st.at(s).0.distance(*gp);
            if d < best.0 {
                best = (d, s);
            }
        }
        gate_s.push(best.1);
    }
    let near_gate = |s: f32, r: f32| gate_s.iter().any(|g| ((s - g + total * 0.5).rem_euclid(total) - total * 0.5).abs() < r);

    // stations
    let mut ss: Vec<f32> = Vec::new();
    let step = 2.5;
    let n = (total / step).ceil() as usize;
    for i in 0..n {
        ss.push(total * i as f32 / n as f32);
    }
    for g in &gate_s {
        ss.push((g - cut).rem_euclid(total));
        ss.push((g + cut).rem_euclid(total));
    }
    ss.sort_by(|a, b| a.total_cmp(b));
    ss.dedup_by(|a, b| (*a - *b).abs() < 0.3);
    let mut stations: Vec<WallStation> = ss
        .iter()
        .map(|&s| {
            let (c, _) = st.at(s);
            let tg = (st.at(s + 1.0).0 - st.at(s - 1.0).0).normalize();
            let mut nrm = Vec2::new(-tg.y, tg.x);
            if nrm.dot(c - p2) < 0.0 {
                nrm = -nrm;
            }
            let g_in = lay.h(c.x - nrm.x * 1.6, c.y - nrm.y * 1.6).min(lay.h(c.x, c.y));
            let mut g_out = f32::MAX;
            for d in [0.0f32, 1.6, 3.0, 4.5] {
                g_out = g_out.min(lay.h(c.x + nrm.x * d, c.y + nrm.y * d));
            }
            let gmax = lay.h(c.x - nrm.x * 1.6, c.y - nrm.y * 1.6).max(lay.h(c.x, c.y));
            let top = gmax + 9.0 + 1.2 * (s * 0.021).sin() + 0.6 * (s * 0.067).sin();
            WallStation { c, n: nrm, s, g_in, g_out, top, skip_after: false }
        })
        .collect();
    // smooth the parapet line, but keep it at least 7.5 m above the inner ground
    let ns = stations.len();
    for _ in 0..4 {
        let prev: Vec<f32> = stations.iter().map(|w| w.top).collect();
        for i in 0..ns {
            let mut acc = 0.0;
            let mut wsum = 0.0;
            for k in -3i32..=3 {
                let j = (i as i32 + k).rem_euclid(ns as i32) as usize;
                let w = 1.0 / (1.0 + k.abs() as f32);
                acc += prev[j] * w;
                wsum += w;
            }
            let gmax = stations[i].g_in.max(lay.h(stations[i].c.x, stations[i].c.y));
            stations[i].top = (acc / wsum).max(gmax + 7.5);
        }
    }
    for i in 0..ns {
        let a = stations[i].s;
        let mut b = stations[(i + 1) % ns].s;
        if b < a {
            b += total;
        }
        let mid = 0.5 * (a + b);
        stations[i].skip_after = near_gate(mid, cut);
    }

    // profile (o outward, y, ao)
    let profile = |w: &WallStation| -> Vec<(f32, f32, f32)> {
        let yt = w.top;
        let yc = (w.g_out + 4.0).min(yt - 2.0);
        vec![
            (-1.3, w.g_in - 1.2, 0.55),
            (-1.3, yt, 0.95),
            (0.6, yt, 0.6),
            (0.6, yt + 1.0, 0.9),
            (1.3, yt + 1.0, 1.0),
            (1.3, yc + 0.45, 0.95),
            (1.55, yc + 0.3, 1.0),
            (1.55, yc + 0.05, 0.75),
            (1.3, yc - 0.1, 0.7),
            (2.9, w.g_out - 1.6, 0.5),
        ]
    };
    let to3 = |w: &WallStation, o: f32, y: f32| Vec3::new(w.c.x + w.n.x * o, y, w.c.y + w.n.y * o);
    for i in 0..ns {
        if stations[i].skip_after {
            continue;
        }
        let a = &stations[i];
        let b = &stations[(i + 1) % ns];
        let pa = profile(a);
        let pb = profile(b);
        for k in 0..pa.len() - 1 {
            let (o0, _, ao0) = pa[k];
            let (o1, _, ao1) = pa[k + 1];
            let d = Vec2::new(o1 - o0, pa[k + 1].1 - pa[k].1);
            let nn = Vec2::new(-d.y, d.x); // left of travel in (o, y)
            let navg = (a.n + b.n).normalize();
            let want = Vec3::new(navg.x * nn.x, nn.y, navg.y * nn.x);
            let pts = [to3(a, o0, pa[k].1), to3(b, o0, pb[k].1), to3(b, o1, pb[k + 1].1), to3(a, o1, pa[k + 1].1)];
            let p = if k >= 8 { &stone_b } else { &stone };
            poly_n(m, &pts, want, p, &[ao0, ao0, ao1, ao1]);
        }
        // merlons along this segment
        let len = a.c.distance(b.c);
        let pitch = 2.1;
        let s0 = a.s;
        let k0 = (s0 / pitch).ceil() as i32;
        let mut k = k0;
        loop {
            let s = k as f32 * pitch;
            let f = (s - s0) / len.max(1e-3);
            if f >= 1.0 {
                break;
            }
            k += 1;
            if near_gate(s, cut + 0.8) {
                continue;
            }
            let c = a.c.lerp(b.c, f);
            let nrm = a.n.lerp(b.n, f).normalize();
            let yt = a.top + (b.top - a.top) * f + 1.0;
            let mf = Fr::new(Vec3::new(c.x, 0.0, c.y), nrm);
            fbox(m, &mf, [-0.6, yt - 0.02, 0.6], [0.6, yt + 0.95, 1.3], &stone, NOBOT, 0.9, 1.0);
            // capstone
            fbox(m, &mf, [-0.65, yt + 0.95, 0.55], [0.65, yt + 1.05, 1.35], &stone_b, NOBOT | NY, 1.0, 1.0);
        }
    }

    // towers
    let n_t = (total / 52.0).round() as usize;
    let mut towers: Vec<f32> = Vec::new();
    for k in 0..n_t {
        let mut s = total * (k as f32 + 0.35) / n_t as f32;
        for _ in 0..6 {
            if let Some(g) = gate_s.iter().find(|g| ((s - **g + total * 0.5).rem_euclid(total) - total * 0.5).abs() < 16.0) {
                let d = (s - g + total * 0.5).rem_euclid(total) - total * 0.5;
                s = (g + if d >= 0.0 { 16.5 } else { -16.5 }).rem_euclid(total);
            }
        }
        towers.push(s);
    }
    let station_at = |s: f32| -> &WallStation {
        let mut best = 0;
        let mut bd = f32::MAX;
        for (i, w) in stations.iter().enumerate() {
            let d = ((w.s - s + total * 0.5).rem_euclid(total) - total * 0.5).abs();
            if d < bd {
                bd = d;
                best = i;
            }
        }
        &stations[best]
    };
    for (k, s) in towers.iter().enumerate() {
        let w = station_at(*s);
        let round = k % 2 == 0;
        let c = w.c + w.n * 1.9;
        let mut gmin = f32::MAX;
        for j in 0..10 {
            let a = j as f32 / 10.0 * TAU;
            let q = c + Vec2::new(a.cos(), a.sin()) * 5.5;
            gmin = gmin.min(lay.h(q.x, q.y));
        }
        let foot = gmin - 1.6;
        let top = w.top + 3.0 + rng.range(0.0, 1.2);
        let yc = (w.g_out + 4.0).min(top - 4.0).max(gmin + 2.0);
        if round {
            let r = 4.3;
            let base = Vec3::new(c.x, 0.0, c.y);
            lathe(m, base, &[(r + 1.5, foot, 0.5), (r, yc - 0.1, 0.8)], 28, 0.0, TAU, &stone_b, false);
            lathe(m, base, &[(r, yc - 0.1, 0.8), (r + 0.25, yc + 0.05, 0.85), (r + 0.25, yc + 0.3, 1.0), (r, yc + 0.45, 0.95)], 28, 0.0, TAU, &stone, false);
            lathe(m, base, &[(r, yc + 0.45, 0.95), (r, top - 0.7, 1.0)], 28, 0.0, TAU, &stone, false);
            // corbelled parapet
            lathe(m, base, &[(r, top - 0.7, 0.6), (r + 0.35, top - 0.35, 0.8), (r + 0.35, top + 1.1, 1.0), (r - 0.25, top + 1.1, 1.0), (r - 0.25, top, 0.8), (0.0, top, 0.7)], 28, 0.0, TAU, &stone, false);
            if rng.f() < 0.35 {
                // conical tile roof
                let rp = RoofPaints { tile: paint(mat::ROOF_TILE, [0.95, 0.88, 0.8]), cap: paint(mat::TERRACOTTA, [0.5, 0.2, 0.1]), under: stone_b, wall: stone };
                lathe(m, base, &[(r + 0.7, top + 1.0, 0.85), (0.0, top + 5.2, 1.0)], 28, 0.0, TAU, &rp.tile, false);
                lathe(m, base, &[(0.0, top + 0.98, 0.4), (r + 0.7, top + 0.98, 0.5)], 28, 0.0, TAU, &rp.under, false);
            } else {
                let nm = 12;
                for j in 0..nm {
                    let a = (j as f32 + 0.5) / nm as f32 * TAU;
                    let d = Vec2::new(a.cos(), a.sin());
                    let mf = Fr::new(base, d);
                    fbox(m, &mf, [-0.6, top + 1.08, r - 0.25], [0.6, top + 2.0, r + 0.35], &stone, NOBOT, 0.9, 1.0);
                }
            }
            // arrow slits on the field side
            for j in 0..3 {
                let a = w.n.y.atan2(w.n.x) + (j as f32 - 1.0) * 0.7;
                let d = Vec2::new(a.cos(), a.sin());
                let sf = Fr::new(base + Vec3::new(d.x, 0.0, d.y) * (r + 0.01), d);
                for yy in [yc + 2.5, (yc + top) * 0.5 + 1.0] {
                    if yy + 1.4 < top - 1.0 {
                        sf.quad(m, [[-0.09, yy, 0.0], [0.09, yy, 0.0], [0.09, yy + 1.3, 0.0], [-0.09, yy + 1.3, 0.0]], &paint(mat::GLASS_DARK, [0.2, 0.2, 0.2]), [0.4; 4]);
                    }
                }
            }
        } else {
            let tf = Fr::new(Vec3::new(c.x, 0.0, c.y), w.n);
            let (hx, hz) = (4.0, 3.6);
            // battered base (frustum box)
            let bb = 1.3;
            let lo = foot;
            let pts = |x: f32, z: f32, y: f32| [x, y, z];
            let faces: [([f32; 3], [f32; 3], [f32; 3], [f32; 3], [f32; 3]); 4] = [
                (pts(-hx - bb, hz + bb, lo), pts(hx + bb, hz + bb, lo), pts(hx, hz, yc), pts(-hx, hz, yc), [0.0, 0.3, 1.0]),
                (pts(hx + bb, -hz - bb, lo), pts(-hx - bb, -hz - bb, lo), pts(-hx, -hz, yc), pts(hx, -hz, yc), [0.0, 0.3, -1.0]),
                (pts(hx + bb, hz + bb, lo), pts(hx + bb, -hz - bb, lo), pts(hx, -hz, yc), pts(hx, hz, yc), [1.0, 0.3, 0.0]),
                (pts(-hx - bb, -hz - bb, lo), pts(-hx - bb, hz + bb, lo), pts(-hx, hz, yc), pts(-hx, -hz, yc), [-1.0, 0.3, 0.0]),
            ];
            for (a, b, c2, d, n) in faces {
                tf.poly(m, &[a, b, c2, d], n, &stone_b, &[0.5, 0.5, 0.8, 0.8]);
            }
            fbox(m, &tf, [-hx - 0.2, yc, -hz - 0.2], [hx + 0.2, yc + 0.35, hz + 0.2], &stone, SIDES | PY | NY, 0.8, 1.0);
            fbox(m, &tf, [-hx, yc + 0.35, -hz], [hx, top, hz], &stone, SIDES, 0.95, 1.0);
            fbox(m, &tf, [-hx - 0.3, top - 0.4, -hz - 0.3], [hx + 0.3, top, hz + 0.3], &stone_b, SIDES | NY, 0.7, 0.9);
            if rng.f() < 0.5 {
                let rp = RoofPaints { tile: paint(mat::ROOF_TILE, [0.95, 0.88, 0.8]), cap: paint(mat::TERRACOTTA, [0.5, 0.2, 0.1]), under: stone_b, wall: stone };
                roof_pyramid(m, &tf, hx + 0.6, hz + 0.6, top, top + 3.6, &rp);
            } else {
                // crenellated top
                tf.quad(m, [[-hx, top, hz], [hx, top, hz], [hx, top, -hz], [-hx, top, -hz]], &stone_b, [0.7; 4]);
                for (k2, side) in [(0, 0.0f32), (1, FRAC_PI_2), (2, PI), (3, -FRAC_PI_2)] {
                    let (ext, dep) = if k2 % 2 == 0 { (hx + 0.3, hz + 0.3) } else { (hz + 0.3, hx + 0.3) };
                    let sf = tf.sub(0.0, 0.0, 0.0, side);
                    fbox(m, &sf, [-ext, top, dep - 0.55], [ext, top + 0.9, dep], &stone, NOBOT, 0.85, 1.0);
                    let nm = ((2.0 * ext) / 1.9).floor() as i32;
                    for j in 0..nm {
                        let x = -ext + 0.35 + (2.0 * ext - 0.7) * (j as f32 + 0.5) / nm as f32;
                        fbox(m, &sf, [x - 0.5, top + 0.9, dep - 0.55], [x + 0.5, top + 1.8, dep], &stone, NOBOT, 0.95, 1.0);
                    }
                }
            }
            for j in [-1.5f32, 1.5] {
                let sf = tf.sub(j, 0.0, hz + 0.01, 0.0);
                for yy in [yc + 2.5, (yc + top) * 0.5 + 1.0] {
                    if yy + 1.4 < top - 0.8 {
                        sf.quad(m, [[-0.09, yy, 0.0], [0.09, yy, 0.0], [0.09, yy + 1.3, 0.0], [-0.09, yy + 1.3, 0.0]], &paint(mat::GLASS_DARK, [0.2, 0.2, 0.2]), [0.4; 4]);
                    }
                }
            }
        }
    }

    // gatehouses
    for (gi, (gp, gdir)) in plan.gates.iter().enumerate() {
        let ws = station_at(gate_s[gi]);
        let gf = Fr::new(Vec3::new(gp.x, 0.0, gp.y), *gdir);
        let yg = lay.h(gp.x, gp.y);
        let mut gmin = yg;
        for (x, z) in [(-gate_hw, -4.3), (gate_hw, -4.3), (gate_hw, 4.3), (-gate_hw, 4.3), (0.0, 4.3)] {
            let q = gf.p(x, 0.0, z);
            gmin = gmin.min(lay.h(q.x, q.z));
        }
        let foot = gmin - 1.5;
        let a = 3.0; // passage half width
        let spring = yg + 4.6;
        let top = (ws.top + 2.8).max(yg + 12.0);
        let hd = 4.3;
        for sx in [-1.0f32, 1.0] {
            let (x0, x1) = if sx > 0.0 { (a, gate_hw) } else { (-gate_hw, -a) };
            fbox(m, &gf, [x0, foot, -hd], [x1, top, hd], &stone, SIDES, 0.55, 1.0);
            // battered plinth on the field side
            let (bx0, bx1) = if sx > 0.0 { (a, gate_hw + 0.8) } else { (-gate_hw - 0.8, -a) };
            gf.poly(m, &[[bx0, foot, hd + 1.0], [bx1, foot, hd + 1.0], [bx1, yg + 1.2, hd], [bx0, yg + 1.2, hd]], [0.0, 0.5, 1.0], &stone_b, &[0.5, 0.5, 0.8, 0.8]);
        }
        spandrel(m, &gf, 0.0, spring, a, top - spring, hd, true, &stone, 14);
        spandrel(m, &gf, 0.0, spring, a, top - spring, -hd, false, &stone, 14);
        intrados(m, &gf, 0.0, spring, a, -hd, hd, &stone_b, 14, 0.5);
        // voussoir ring on the field face
        ring_moulding(m, &gf, 0.0, spring, a, a + 0.7, 0.0, PI, hd + 0.12, 0.12, &stone_b, 14);
        ring_moulding(m, &gf, 0.0, spring, a, a + 0.5, 0.0, PI, -hd + 0.0, 0.0, &stone_b, 1);
        gf.quad(m, [[-gate_hw, top, hd], [gate_hw, top, hd], [gate_hw, top, -hd], [-gate_hw, top, -hd]], &stone_b, [0.7; 4]);
        // string course + crenellations
        fbox(m, &gf, [-gate_hw - 0.2, top - 0.45, -hd - 0.2], [gate_hw + 0.2, top - 0.1, hd + 0.2], &stone_b, SIDES | NY | PY, 0.8, 1.0);
        for (side, ext, dep) in [(0.0f32, gate_hw, hd), (PI, gate_hw, hd), (FRAC_PI_2, hd, gate_hw), (-FRAC_PI_2, hd, gate_hw)] {
            let sf = gf.sub(0.0, 0.0, 0.0, side);
            fbox(m, &sf, [-ext, top, dep - 0.5], [ext, top + 0.9, dep], &stone, NOBOT, 0.85, 1.0);
            let nm = ((2.0 * ext) / 1.9).floor().max(1.0) as i32;
            for j in 0..nm {
                let x = -ext + 0.3 + (2.0 * ext - 0.6) * (j as f32 + 0.5) / nm as f32;
                fbox(m, &sf, [x - 0.48, top + 0.9, dep - 0.5], [x + 0.48, top + 1.8, dep], &stone, NOBOT, 0.95, 1.0);
            }
        }
        // open timber gate leaves against the passage walls
        let wood = paint(mat::WOOD_PLANK, [0.42, 0.3, 0.2]);
        for sx in [-1.0f32, 1.0] {
            let (x0, x1) = if sx > 0.0 { (a - 0.14, a - 0.01) } else { (-a + 0.01, -a + 0.14) };
            fbox(m, &gf, [x0, yg, 0.2], [x1, spring + 0.6, 0.2 + a - 0.1], &wood, ALL, 0.45, 0.6);
        }
        // coat of arms plaque above the arch
        let plaque = paint(mat::STONE_BLOCK, [0.97, 0.95, 0.9]);
        fbox(m, &gf, [-0.6, spring + a + 1.0, hd], [0.6, spring + a + 2.4, hd + 0.12], &plaque, PZ | PX | NX | PY | NY, 1.0, 1.0);
    }
}

// ============================================================================
// Lamps
// ============================================================================

fn lamp_proto() -> Mesh {
    let mut m = Mesh::new();
    let iron = paint(mat::METAL, [0.06, 0.06, 0.06]);
    let glow = paint(mat::EMISSIVE, LAMP_RGB);
    let o = Vec3::ZERO;
    lathe(&mut m, o, &[(0.17, -0.1, 0.6), (0.17, 0.25, 0.8), (0.11, 0.4, 0.9), (0.065, 0.55, 1.0), (0.05, 3.3, 1.0), (0.08, 3.38, 1.0), (0.08, 3.45, 1.0), (0.0, 3.45, 1.0)], 8, 0.0, TAU, &iron, true);
    // lantern: base plate, glowing body, roof, finial
    lathe(&mut m, o, &[(0.0, 3.45, 1.0), (0.12, 3.5, 1.0), (0.12, 3.55, 1.0)], 4, PI / 4.0, PI / 4.0 + TAU, &iron, false);
    lathe(&mut m, o, &[(0.12, 3.55, 1.0), (0.17, 3.95, 1.0)], 4, PI / 4.0, PI / 4.0 + TAU, &glow, false);
    lathe(&mut m, o, &[(0.17, 3.95, 1.0), (0.27, 4.0, 1.0), (0.05, 4.22, 1.0), (0.04, 4.35, 1.0), (0.0, 4.36, 1.0)], 4, PI / 4.0, PI / 4.0 + TAU, &iron, false);
    m
}

fn wall_lantern_proto() -> Mesh {
    let mut m = Mesh::new();
    let iron = paint(mat::METAL, [0.06, 0.06, 0.06]);
    let glow = paint(mat::EMISSIVE, LAMP_RGB);
    let f = Fr::new(Vec3::ZERO, Vec2::new(0.0, 1.0));
    fbox(&mut m, &f, [-0.08, -0.12, 0.0], [0.08, 0.12, 0.03], &iron, ALL, 1.0, 1.0);
    fbox(&mut m, &f, [-0.02, 0.0, 0.0], [0.02, 0.04, 0.42], &iron, ALL, 1.0, 1.0);
    let c = Vec3::new(0.0, -0.35, 0.4);
    lathe(&mut m, c, &[(0.0, 0.0, 1.0), (0.08, 0.02, 1.0)], 4, PI / 4.0, PI / 4.0 + TAU, &iron, false);
    lathe(&mut m, c, &[(0.08, 0.02, 1.0), (0.11, 0.28, 1.0)], 4, PI / 4.0, PI / 4.0 + TAU, &glow, false);
    lathe(&mut m, c, &[(0.11, 0.28, 1.0), (0.16, 0.3, 1.0), (0.0, 0.42, 1.0)], 4, PI / 4.0, PI / 4.0 + TAU, &iron, false);
    fbox(&mut m, &f, [-0.012, -0.0, 0.39], [0.012, 0.04, 0.41], &iron, ALL, 1.0, 1.0);
    m
}

fn street_lamps(lay: &Layout, plan: &TownPlan) -> Vec<Instance> {
    let t = &lay.town;
    let p2 = v2(t.plaza);
    let mut out = Vec::new();
    let mut rng = Rng::new(0x1A_4D);
    // radials are streets[1..=n_radials]
    let nr = t.radials.len();
    for (ri, st) in plan.streets.iter().skip(1).take(nr).enumerate() {
        let mut s = 9.0 + rng.range(0.0, 3.0);
        let mut side = if ri % 2 == 0 { 1.0 } else { -1.0 };
        while s < st.len() {
            let (p, tg) = st.at(s);
            let nrm = Vec2::new(-tg.y, tg.x) * side;
            let q = p + nrm * (st.hw - 0.35);
            let d = q - p2;
            let rw = wall_radius(&plan.wall_r, d.y.atan2(d.x));
            let near_ring = plan.streets.iter().skip(1 + nr).any(|r| {
                let n = r.pts.len();
                (0..n).any(|i| seg_dist(q, r.pts[i], r.pts[(i + 1) % n]) < r.hw + 3.0)
            });
            if d.length() < rw - 7.0 && !near_ring && d.length() > t.plaza_radius + 3.0 {
                out.push(Instance::new(Vec3::new(q.x, lay.h(q.x, q.y) - 0.05, q.y), rng.range(0.0, TAU), 1.0));
                side = -side;
                s += 25.0;
            } else {
                s += 2.0;
            }
        }
    }
    out
}

// ============================================================================
// Entry point
// ============================================================================

pub fn build(lay: &Layout) -> Content {
    let plan = plan_town(lay);
    let mut c = Content::default();
    let mut lanterns = Vec::new();
    let mut life = Vec::new();
    let ((), roofs) = crate::rooftile::collect(|| {
        let mut sink = HouseSink { m: &mut c.opaque, lanterns: &mut lanterns, life: &mut life };
        for l in &plan.lots {
            build_house(&mut sink, lay, &plan, l);
        }
        build_church(&mut c.opaque, lay);
    });
    c.instanced.extend(crate::rooftile::tile_sets(&roofs));
    build_plaza(&mut c, lay, &mut life);
    build_wall(&mut c.opaque, lay, &plan);
    let lamps = street_lamps(lay, &plan);
    c.instanced.push(InstancedSet { name: "town_street_lamp".into(), mesh: lamp_proto(), instances: lamps, casts_shadow: true });
    c.instanced.push(InstancedSet { name: "town_wall_lantern".into(), mesh: wall_lantern_proto(), instances: lanterns, casts_shadow: false });
    courtyards(lay, &plan, &mut life);
    let sets = crate::townlife::populate(&life, &mut c.opaque);
    c.instanced.extend(sets);
    c
}

/// A small island chapel facing `fwd`: single nave with an apse, an arched
/// door under a bell gable with two bells. `cyc`: whitewashed with a barrel
/// vault and a blue dome on a drum (Cycladic); otherwise ochre plaster with a
/// tiled gable roof (harbour). Returns the collision footprint and its bottom.
pub fn chapel(m: &mut Mesh, lay: &Layout, c: Vec2, fwd: Vec2, cyc: bool, seed: u64) -> (Vec<Vec2>, f32) {
    let mut rng = Rng::new(seed);
    let (hw, hd) = (2.9f32, 4.6f32);
    let fr0 = Fr::new(Vec3::new(c.x, 0.0, c.y), fwd);
    let mut gmin = f32::MAX;
    let mut gmax = f32::MIN;
    for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.0), (0.0, 1.2)] {
        let q = fr0.p(sx * hw, 0.0, sz * hd);
        let g = lay.h(q.x, q.z);
        gmin = gmin.min(g);
        gmax = gmax.max(g);
    }
    let y0 = gmax + 0.25;
    let yb = gmin - 0.5;
    let yw = y0 + 4.9;
    let fr = Fr::new(Vec3::new(c.x, 0.0, c.y), fwd);
    let wall_c = if cyc { WHITEWASH } else { jitter(&mut rng, [0.90, 0.72, 0.46], 0.04, 0.02) };
    let wall = wall_paint(paint(mat::PLASTER, wall_c), y0, yw);
    let trim = if cyc { wall_paint(paint(mat::PLASTER, mul3(WHITEWASH, 0.97)), y0, yw) } else { paint(mat::DRESSED_STONE, [0.92, 0.88, 0.8]) };
    let blue = [0.05, 0.22, 0.58];
    let door_p = paint(mat::WOOD_PAINT, if cyc { blue } else { [0.30, 0.17, 0.08] });
    let aof = |y: f32| 0.62 + 0.38 * ((y - y0 + 0.2) / 2.5).clamp(0.0, 1.0);
    // front: arched door, a small arched window above
    let ff = fr.sub(0.0, 0.0, hd, 0.0);
    let (dw, dcrown) = (1.3f32, y0 + 2.75);
    let (ww, wcrown) = (0.6f32, y0 + 4.35);
    facade(m, &ff, -hw, hw, yb, yw, &[[-dw * 0.5, dw * 0.5, y0, dcrown], [-ww * 0.5, ww * 0.5, y0 + 3.4, wcrown]], &wall, &aof);
    for (w, crown, ya) in [(dw, dcrown, y0), (ww, wcrown, y0 + 3.4)] {
        let rr = w * 0.5;
        let ys = crown - rr;
        spandrel(m, &ff, 0.0, ys, rr, rr, 0.0, true, &wall, 10);
        intrados(m, &ff, 0.0, ys, rr, -0.5, 0.0, &wall, 10, 0.5);
        ff.quad(m, [[-rr, ya, 0.0], [-rr, ya, -0.5], [-rr, ys, -0.5], [-rr, ys, 0.0]], &wall, [0.9, 0.5, 0.5, 0.9]);
        ff.quad(m, [[rr, ya, -0.5], [rr, ya, 0.0], [rr, ys, 0.0], [rr, ys, -0.5]], &wall, [0.5, 0.9, 0.9, 0.5]);
        ring_moulding(m, &ff, 0.0, ys, rr, rr + 0.16, 0.0, PI, 0.04, 0.05, &trim, 10);
    }
    // door leaves and the glass of the window
    let ys = dcrown - dw * 0.5;
    ff.quad(m, [[-dw * 0.5, y0, -0.45], [dw * 0.5, y0, -0.45], [dw * 0.5, ys, -0.45], [-dw * 0.5, ys, -0.45]], &door_p, [0.5, 0.5, 0.6, 0.6]);
    fan(m, &ff, 0.0, ys, dw * 0.5, 0.0, PI, -0.45, &door_p, 10);
    for x in [-0.33f32, 0.33] {
        fbox(m, &ff, [x - 0.24, y0 + 0.25, -0.45], [x + 0.24, ys - 0.2, -0.41], &door_p, PZ | PX | NX | PY, 0.5, 0.6);
    }
    let gl = paint(mat::GLASS_DARK, [0.8, 0.8, 0.85]);
    ff.quad(m, [[-ww * 0.5, y0 + 3.4, -0.4], [ww * 0.5, y0 + 3.4, -0.4], [ww * 0.5, wcrown - ww * 0.5, -0.4], [-ww * 0.5, wcrown - ww * 0.5, -0.4]], &gl, [0.5; 4]);
    fan(m, &ff, 0.0, wcrown - ww * 0.5, ww * 0.5, 0.0, PI, -0.4, &gl, 8);
    // steps up to the door
    let gf = {
        let q = ff.p(0.0, 0.0, 1.0);
        lay.h(q.x, q.z)
    };
    let mut y = y0;
    let mut z = 0.0;
    while y > gf + 0.05 && z < 3.0 {
        fbox(m, &ff, [-1.3, gf - 0.3, z], [1.3, y, z + 0.36], &trim, PZ | PY | PX | NX, 0.6, 0.95);
        y -= 0.17;
        z += 0.34;
    }
    // sides with two tall arched windows, back wall
    for sx in [-1.0f32, 1.0] {
        let fs = fr.sub(sx * hw, 0.0, 0.0, sx * FRAC_PI_2);
        let holes = [[-2.0, -1.4, y0 + 1.9, y0 + 3.5], [1.4, 2.0, y0 + 1.9, y0 + 3.5]];
        facade(m, &fs, -hd, hd, yb, yw, &holes, &wall, &aof);
        for h in holes {
            let rr = 0.3;
            let cx = 0.5 * (h[0] + h[1]);
            let ys = h[3] - rr;
            spandrel(m, &fs, cx, ys, rr, rr, 0.0, true, &wall, 6);
            intrados(m, &fs, cx, ys, rr, -0.45, 0.0, &wall, 6, 0.5);
            fs.quad(m, [[h[0], h[2], -0.35], [h[1], h[2], -0.35], [h[1], ys, -0.35], [h[0], ys, -0.35]], &gl, [0.5; 4]);
            fs.quad(m, [[h[0], h[2], 0.0], [h[0], h[2], -0.45], [h[0], ys, -0.45], [h[0], ys, 0.0]], &wall, [0.9, 0.5, 0.5, 0.9]);
            fs.quad(m, [[h[1], h[2], -0.45], [h[1], h[2], 0.0], [h[1], ys, 0.0], [h[1], ys, -0.45]], &wall, [0.5, 0.9, 0.9, 0.5]);
            fbox(m, &fs, [h[0] - 0.08, h[2] - 0.07, -0.02], [h[1] + 0.08, h[2], 0.07], &trim, PZ | PY | PX | NX, 0.8, 1.0);
        }
    }
    let fbk = fr.sub(0.0, 0.0, -hd, PI);
    facade(m, &fbk, -hw, hw, yb, yw, &[], &wall, &aof);
    // apse: half cylinder with a half-dome cap
    let ac = fr.p(0.0, yb, -hd);
    let ar = 1.75;
    let yaw0 = {
        let b = fr.dir(0.0, 0.0, -1.0);
        b.z.atan2(b.x)
    };
    lathe(m, ac, &[(ar, 0.0, 0.6), (ar, y0 + 3.4 - yb, 1.0)], 12, yaw0 - FRAC_PI_2, yaw0 + FRAC_PI_2, &wall, false);
    let dome_paint = if cyc { wall } else { paint(mat::ROOF_TILE, [1.0, 0.95, 0.9]) };
    let apse_top: Vec<(f32, f32, f32)> = (0..=6).map(|k| {
        let a = k as f32 / 6.0 * FRAC_PI_2;
        (ar * a.cos() + 0.05, y0 + 3.4 - yb + ar * 0.7 * a.sin(), 1.0)
    }).collect();
    lathe(m, ac, &apse_top, 12, yaw0 - FRAC_PI_2, yaw0 + FRAC_PI_2, &dome_paint, true);
    // cornice
    let e = 0.14;
    fbox(m, &fr, [-hw - e, yw - 0.22, -hd - e], [hw + e, yw, hd + e], &trim, SIDES | NY, 0.75, 0.9);
    let top_y;
    if cyc {
        // barrel vault over the nave, a drum and a blue dome at the crossing
        let vr = hw + 0.05;
        let vf = fr.sub(0.0, yw, 0.0, FRAC_PI_2);
        // half cylinder along local x of vf (= fr's z)
        for k in 0..10 {
            let a0 = PI * k as f32 / 10.0;
            let a1 = PI * (k + 1) as f32 / 10.0;
            let p = |a: f32, x: f32| [x, a.sin() * vr * 0.55, a.cos() * vr];
            let pts = [p(a0, -hd - e), p(a0, hd + e), p(a1, hd + e), p(a1, -hd - e)];
            let mid = 0.5 * (a0 + a1);
            vf.poly(m, &pts, [0.0, mid.sin(), mid.cos()], &wall, &[1.0]);
        }
        for x in [-hd - e, hd + e] {
            let pts: Vec<[f32; 3]> = (0..=10).map(|k| {
                let a = PI * k as f32 / 10.0;
                [x, a.sin() * vr * 0.55, a.cos() * vr]
            }).collect();
            vf.poly(m, &pts, [x.signum(), 0.0, 0.0], &wall, &[0.9]);
        }
        let dc = fr.p(0.0, yw + vr * 0.55 - 0.1, 0.4);
        let drum_h = 1.3;
        let dr = 1.55;
        lathe(m, dc, &[(dr, 0.0, 0.8), (dr, drum_h, 1.0), (dr + 0.1, drum_h, 1.0), (dr + 0.1, drum_h + 0.12, 1.0), (dr, drum_h + 0.12, 1.0)], 16, 0.0, TAU, &wall, false);
        // small dark windows round the drum
        for k in 0..8 {
            let a = k as f32 / 8.0 * TAU;
            let d = Vec3::new(a.cos(), 0.0, a.sin());
            let wfr = Fr::new(dc + d * (dr + 0.005), Vec2::new(d.x, d.z));
            wfr.quad(m, [[-0.13, 0.35, 0.0], [0.13, 0.35, 0.0], [0.13, 0.95, 0.0], [-0.13, 0.95, 0.0]], &gl, [0.6; 4]);
        }
        let dome = wall_paint(paint(mat::PLASTER, blue), dc.y + drum_h, dc.y + drum_h + dr + 0.5);
        let prof: Vec<(f32, f32, f32)> = (0..=8).map(|k| {
            let a = k as f32 / 8.0 * FRAC_PI_2;
            (dr * a.cos(), drum_h + 0.12 + dr * 1.05 * a.sin(), 1.0)
        }).collect();
        lathe(m, dc, &prof, 20, 0.0, TAU, &dome, true);
        let tip = dc + Vec3::Y * (drum_h + 0.12 + dr * 1.05);
        let iron = paint(mat::IRON, [0.05, 0.05, 0.05]);
        m.cuboid(Mat4::from_translation(tip + Vec3::Y * 0.45), Vec3::new(0.025, 0.45, 0.025), &iron);
        m.cuboid(Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::Z, fr.x), tip + Vec3::Y * 0.6), Vec3::new(0.025, 0.025, 0.22), &iron);
        top_y = tip.y;
    } else {
        let rp = RoofPaints {
            tile: paint(mat::ROOF_TILE, jitter(&mut rng, [1.0, 0.95, 0.9], 0.08, 0.04)),
            cap: paint(mat::TERRACOTTA, [0.55, 0.24, 0.12]),
            under: paint(mat::WOOD_PLANK, [0.5, 0.42, 0.34]),
            wall,
        };
        let tanp = 0.5;
        let f2 = fr.sub(0.0, 0.0, 0.0, FRAC_PI_2);
        top_y = roof_gable(m, &f2, -hd - 0.3, hd + 0.3, -hw - 0.45, hw + 0.45, yw - 0.45 * tanp + 0.05, tanp, 0.15, Some((-hd, hd, hw, yw)), &rp, [true, true]);
    }
    // bell gable over the front: a pierced wall with two bells and a cross
    let bg_y = if cyc { yw + 0.1 } else { top_y - 0.6 };
    let bf = fr.sub(0.0, 0.0, hd - 0.2, 0.0);
    let (bw, bh) = (2.3f32, 2.3f32);
    let holes = [[-0.85, -0.25, bg_y + 0.55, bg_y + 1.6], [0.25, 0.85, bg_y + 0.55, bg_y + 1.6]];
    facade(m, &bf, -bw * 0.5, bw * 0.5, bg_y, bg_y + bh, &holes, &wall, &|_| 1.0);
    let back = bf.sub(0.0, 0.0, -0.4, PI);
    let holes_b: Vec<[f32; 4]> = holes.iter().map(|h| [-h[1], -h[0], h[2], h[3]]).collect();
    facade(m, &back, -bw * 0.5, bw * 0.5, bg_y, bg_y + bh, &holes_b, &wall, &|_| 1.0);
    fbox(m, &bf, [-bw * 0.5 - 0.06, bg_y + bh, -0.46], [bw * 0.5 + 0.06, bg_y + bh + 0.1, 0.06], &trim, ALL, 1.0, 1.0);
    fbox(m, &bf, [-bw * 0.5, bg_y, -0.4], [-bw * 0.5 + 0.001, bg_y + bh, 0.0], &wall, NX, 1.0, 1.0);
    fbox(m, &bf, [bw * 0.5 - 0.001, bg_y, -0.4], [bw * 0.5, bg_y + bh, 0.0], &wall, PX, 1.0, 1.0);
    let bronze = paint(mat::COPPER, [1.0, 1.0, 1.0]).aux(0.7);
    for h in holes {
        let rr = 0.3;
        let cx = 0.5 * (h[0] + h[1]);
        let ys = h[3] - rr;
        spandrel(m, &bf, cx, ys, rr, rr, 0.0, true, &wall, 6);
        spandrel(m, &bf, cx, ys, rr, rr, -0.4, false, &wall, 6);
        intrados(m, &bf, cx, ys, rr, -0.4, 0.0, &wall, 6, 0.6);
        for x in [h[0], h[1]] {
            let s = if x < cx { 1.0 } else { -1.0 };
            bf.poly(m, &[[x, h[2], 0.0], [x, h[2], -0.4], [x, ys, -0.4], [x, ys, 0.0]], [s, 0.0, 0.0], &wall, &[0.7]);
        }
        bf.poly(m, &[[h[0], h[2], 0.0], [h[1], h[2], 0.0], [h[1], h[2], -0.4], [h[0], h[2], -0.4]], [0.0, 1.0, 0.0], &trim, &[0.8]);
        let bc = bf.p(cx, ys - 0.05, -0.2);
        lathe(m, bc - Vec3::Y * 0.42, &[(0.0, 0.0, 0.6), (0.2, 0.0, 0.6), (0.19, 0.05, 0.8), (0.14, 0.25, 0.9), (0.11, 0.38, 1.0), (0.05, 0.42, 1.0), (0.0, 0.42, 1.0)], 10, 0.0, TAU, &bronze, true);
        m.cuboid(Mat4::from_translation(bc + Vec3::Y * 0.05), Vec3::new(0.3, 0.025, 0.025), &paint(mat::WOOD_PLANK, [0.3, 0.24, 0.18]));
    }
    let iron = paint(mat::IRON, [0.05, 0.05, 0.05]);
    let ct = bf.p(0.0, bg_y + bh + 0.1, -0.2);
    m.cuboid(Mat4::from_translation(ct + Vec3::Y * 0.4), Vec3::new(0.03, 0.4, 0.03), &iron);
    m.cuboid(Mat4::from_rotation_translation(Quat::from_rotation_arc(Vec3::Z, fr.x), ct + Vec3::Y * 0.55), Vec3::new(0.03, 0.03, 0.2), &iron);
    let pts = [(-hw, -hd - ar), (hw, -hd - ar), (hw, hd), (-hw, hd)].iter().map(|(x, z)| v2(fr.p(*x, 0.0, *z))).collect();
    (pts, yb)
}

/// One house of another district (harbour front, island village) built with
/// the town's house builder.
#[derive(Clone, Copy, Debug)]
pub struct DistrictLot {
    pub c: Vec2,
    /// Unit facing (street side).
    pub fwd: Vec2,
    pub w: f32,
    pub d: f32,
    pub floors: u32,
    pub seed: u64,
    pub var: HouseVariant,
}

/// Built district houses: geometry, PCG dressing anchors and the collision
/// footprints (corners, foundation bottom) for the play world.
#[derive(Debug)]
pub struct District {
    pub content: Content,
    pub life: Vec<Anchor>,
    pub foundations: Vec<(Vec<Vec2>, f32)>,
}

/// Build houses on given lots (lanes keep the exposure / laundry logic honest).
pub fn build_district(lay: &Layout, lots: &[DistrictLot], lanes: &[(Vec<Vec2>, f32)]) -> District {
    let mut lo = Vec2::splat(f32::MAX);
    let mut hi = Vec2::splat(f32::MIN);
    for l in lots {
        lo = lo.min(l.c);
        hi = hi.max(l.c);
    }
    let centre = (lo + hi) * 0.5;
    let half = ((hi - lo).max_element() * 0.5 + 20.0).max(20.0);
    let mut grid = OccGrid::new(centre, half, 0.5);
    for (pts, hw) in lanes {
        for w in pts.windows(2) {
            grid.stamp_capsule(w[0], w[1], *hw, G_STREET);
        }
    }
    let hlots: Vec<HLot> = lots
        .iter()
        .enumerate()
        .map(|(k, l)| HLot { c: l.c, fwd: l.fwd.normalize_or(Vec2::Y), w: l.w, d: l.d, floors: l.floors, seed: l.seed, id: G_LOT0 + k as u32, r: 100.0, annex: false, var: l.var })
        .collect();
    for l in &hlots {
        grid.stamp(l.c, l.fwd, l.w, l.d, l.id, true);
    }
    let plan = TownPlan { lots: hlots, grid, streets: Vec::new(), gates: Vec::new(), wall_r: Vec::new() };
    let mut c = Content::default();
    let mut lanterns = Vec::new();
    let mut life = Vec::new();
    let ((), roofs) = crate::rooftile::collect(|| {
        let mut sink = HouseSink { m: &mut c.opaque, lanterns: &mut lanterns, life: &mut life };
        for l in &plan.lots {
            build_house(&mut sink, lay, &plan, l);
        }
    });
    c.instanced.extend(crate::rooftile::tile_sets(&roofs));
    if !lanterns.is_empty() {
        c.instanced.push(InstancedSet { name: "district_wall_lantern".into(), mesh: wall_lantern_proto(), instances: lanterns, casts_shadow: false });
    }
    let foundations = plan
        .lots
        .iter()
        .map(|l| {
            let fr = Fr::new(Vec3::new(l.c.x, 0.0, l.c.y), l.fwd);
            let (hw, hd) = (0.5 * l.w, 0.5 * l.d);
            let mut gmin = f32::MAX;
            for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.0)] {
                let q = fr.p(sx * hw, 0.0, sz * hd);
                gmin = gmin.min(lay.h(q.x, q.z));
            }
            // arcades stay walkable: the solid stops at the shop fronts
            let zf = if l.var == HouseVariant::Arcade { hd - 2.6 } else { hd };
            let pts = [(-hw, -hd), (hw, -hd), (hw, zf), (-hw, zf)].iter().map(|(x, z)| v2(fr.p(*x, 0.0, *z))).collect();
            (pts, gmin - 0.45)
        })
        .collect();
    District { content: c, life, foundations }
}

/// Olive trees in the larger open spots between houses (courtyards, little
/// squares off the lanes): free occupancy cells away from streets and walls.
fn courtyards(lay: &Layout, plan: &TownPlan, life: &mut Vec<Anchor>) {
    let g = &plan.grid;
    let p2 = Vec2::new(lay.town.plaza.x, lay.town.plaza.z);
    let mut taken: Vec<Vec2> = Vec::new();
    let step = 3;
    for j in (0..g.n).step_by(step) {
        for i in (0..g.n).step_by(step) {
            let c = g.center(i, j);
            let r = c.distance(p2);
            if r < lay.town.plaza_radius + 4.0 || r > lay.town.radius - WALL_MARGIN - 2.0 {
                continue;
            }
            // a 4.5 m clear disc of free cells, near (but not on) a house
            let mut clear = true;
            let mut near_house = false;
            for (dx, dy) in [(0.0, 0.0), (2.2, 0.0), (-2.2, 0.0), (0.0, 2.2), (0.0, -2.2), (1.6, 1.6), (-1.6, 1.6), (1.6, -1.6), (-1.6, -1.6)] {
                if g.get(c + Vec2::new(dx, dy)) != G_FREE {
                    clear = false;
                    break;
                }
            }
            if !clear {
                continue;
            }
            for (dx, dy) in [(4.0, 0.0), (-4.0, 0.0), (0.0, 4.0), (0.0, -4.0)] {
                if g.get(c + Vec2::new(dx, dy)) >= G_LOT0 {
                    near_house = true;
                }
            }
            if !near_house || taken.iter().any(|t| t.distance(c) < 9.0) {
                continue;
            }
            let h = (((c.x * 12.9898 + c.y * 78.233).sin() * 43758.547).fract()).abs();
            if h > 0.55 {
                continue;
            }
            taken.push(c);
            let y = lay.h(c.x, c.y);
            life.push(Anchor::new(Kind::Courtyard, Vec3::new(c.x, y - 0.05, c.y), Vec3::new(h - 0.5, 0.0, 1.0), Vec3::ONE, (h * 1e6) as u64));
        }
    }
}

/// Number of planned houses (main lots, annexes) — for diagnostics.
pub fn house_counts(lay: &Layout) -> (usize, usize) {
    let plan = plan_town(lay);
    let a = plan.lots.iter().filter(|l| l.annex).count();
    (plan.lots.len() - a, a)
}

/// Gameplay collision box of one planned town house.
#[derive(Clone, Copy, Debug)]
pub struct HouseFootprint {
    pub center: Vec2,
    /// Unit facing (street side) in xz; the house's depth runs along it.
    pub fwd: Vec2,
    pub half_w: f32,
    pub half_d: f32,
    /// Lowest ground under the footprint.
    pub bottom: f32,
    /// Top of the walls (the roof ridge rises roughly 2-3 m above).
    pub eave: f32,
}

/// Footprints of every planned house (main lots and annexes) for the play
/// world's collision. Heights follow `build_house`'s storey rules with the
/// mean floor heights, so the eave is within ~0.5 m of the built one.
pub fn house_footprints(lay: &Layout) -> Vec<HouseFootprint> {
    let plan = plan_town(lay);
    plan.lots
        .iter()
        .map(|l| {
            let fr = Fr::new(Vec3::new(l.c.x, 0.0, l.c.y), l.fwd);
            let (hw, hd) = (0.5 * l.w, 0.5 * l.d);
            let mut gmin = f32::MAX;
            let mut gmax = f32::MIN;
            for (sx, sz) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (0.0, 0.0), (0.0, 1.1)] {
                let q = fr.p(sx * hw, 0.0, sz * hd);
                let g = lay.h(q.x, q.z);
                gmin = gmin.min(g);
                gmax = gmax.max(g);
            }
            let y_f = if l.annex { lay.h(l.c.x, l.c.y) + 0.1 } else { gmax + 0.12 };
            let shop = !l.annex && l.r < 60.0;
            let gf_h = if shop { 3.55 } else { 3.1 };
            let floors = l.floors.max(1);
            let eave = y_f + gf_h + (floors - 1) as f32 * 3.02 + 0.35;
            HouseFootprint { center: l.c, fwd: l.fwd, half_w: hw, half_d: hd, bottom: gmin - 0.4, eave }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Mat4;
    use std::sync::OnceLock;

    fn lay() -> &'static Layout {
        static L: OnceLock<Layout> = OnceLock::new();
        L.get_or_init(Layout::new)
    }
    fn content() -> &'static Content {
        static C: OnceLock<Content> = OnceLock::new();
        C.get_or_init(|| build(lay()))
    }

    fn total_tris(c: &Content) -> usize {
        c.opaque.triangle_count()
            + c.glass.triangle_count()
            + c.instanced.iter().filter(|s| !near_only(&s.name)).map(|s| s.mesh.triangle_count() * s.instances.len()).sum::<usize>()
    }

    /// Sets that only draw within a few tens of metres (modelled roof tiles,
    /// ivy leaves): budgeted separately, never all on screen at once.
    fn near_only(name: &str) -> bool {
        name.ends_with("_near") || name.contains("ivy_leaf")
    }

    #[test]
    fn town_budget_and_counts() {
        let c = content();
        let (h, a) = house_counts(lay());
        let tot = total_tris(c);
        println!("houses {h} annexes {a} opaque {} glass {} total {tot}", c.opaque.triangle_count(), c.glass.triangle_count());
        for s in &c.instanced {
            println!("  {} : {} x {} tris", s.name, s.instances.len(), s.mesh.triangle_count());
        }
        assert!(h >= 250, "too few houses: {h}");
        // instanced dressing (PCG plants and props) is frustum / distance culled per view
        // +100k over the first pass: ivy stems, damp-streak overlays, arcades
        assert!(tot <= 1_200_000, "over budget: {tot}");
        let near: usize = c.instanced.iter().filter(|s| near_only(&s.name)).map(|s| s.instances.len()).sum();
        assert!(near <= 120_000, "too many near-only instances: {near}");
    }

    #[test]
    fn town_geometry_sane() {
        let c = content();
        let l = lay();
        let p = l.town.plaza;
        for v in c.opaque.vertices.iter().chain(c.glass.vertices.iter()) {
            let q = Vec3::from(v.pos);
            assert!(q.is_finite() && Vec3::from(v.normal).is_finite());
            assert!(v2(q).distance(v2(p)) < l.town.radius + 25.0, "vertex outside the town: {q:?}");
            assert!(q.y > 0.0 && q.y < p.y + 45.0);
            assert!((0.0..=1.0).contains(&v.ao));
        }
        for i in c.opaque.indices.iter() {
            assert!((*i as usize) < c.opaque.vertices.len());
        }
    }

    #[test]
    fn lots_do_not_float_or_hit_streets() {
        let l = lay();
        let plan = plan_town(l);
        for lot in &plan.lots {
            let side = Vec2::new(lot.fwd.y, -lot.fwd.x);
            for (sx, sz) in [(-1.0f32, -1.0f32), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
                let q = lot.c + side * (sx * 0.5 * (lot.w - 0.3)) + lot.fwd * (sz * 0.5 * (lot.d - 0.3));
                // never on a radial street
                for r in &l.town.radials {
                    for w in r.windows(2) {
                        let dd = seg_dist(q, v2(w[0]), v2(w[1]));
                        assert!(dd > RADIAL_HW - 0.25, "lot corner in street {dd} annex {} lot {:?}", lot.annex, lot);
                    }
                }
            }
        }
    }

    // ---------- tiny CPU preview renderer (TOWN_PREVIEW=1) ----------
    fn base_col(mat_id: u32) -> [f32; 3] {
        match mat_id {
            mat::PLASTER => [0.9, 0.9, 0.9],
            mat::ROOF_TILE => [0.72, 0.32, 0.18],
            mat::STONE_BLOCK => [0.8, 0.76, 0.68],
            mat::WOOD_PLANK => [0.45, 0.35, 0.25],
            mat::WOOD_PAINT => [1.0, 1.0, 1.0],
            mat::METAL => [0.6, 0.6, 0.6],
            mat::GLASS_DARK => [0.06, 0.08, 0.1],
            mat::EMISSIVE => [1.0, 1.0, 1.0],
            mat::COPPER => [0.3, 0.6, 0.5],
            mat::FABRIC => [1.0, 1.0, 1.0],
            mat::GLASS_CLEAR => [0.3, 0.5, 0.6],
            _ => [1.0, 0.0, 1.0],
        }
    }

    struct Tri {
        p: [Vec3; 3],
        c: [[f32; 3]; 3],
    }

    fn shade(v: &crate::mesh::Vertex, n: Vec3) -> [f32; 3] {
        let sun = Vec3::new(-0.45, 0.75, -0.35).normalize();
        let b = base_col(v.mat);
        let d = n.dot(sun).max(0.0);
        let k = if v.mat == mat::EMISSIVE { 1.0 } else { (0.35 + 0.9 * d) * v.ao };
        [b[0] * v.color[0] * k, b[1] * v.color[1] * k, b[2] * v.color[2] * k]
    }

    fn collect(c: &Content, l: &Layout) -> Vec<Tri> {
        let mut out = Vec::new();
        let push_mesh = |m: &Mesh, xf: Mat4, out: &mut Vec<Tri>| {
            for t in m.indices.chunks_exact(3) {
                let vs = [&m.vertices[t[0] as usize], &m.vertices[t[1] as usize], &m.vertices[t[2] as usize]];
                let p = vs.map(|v| xf.transform_point3(Vec3::from(v.pos)));
                let c = vs.map(|v| shade(v, xf.transform_vector3(Vec3::from(v.normal)).normalize_or_zero()));
                out.push(Tri { p, c });
            }
        };
        push_mesh(&c.opaque, Mat4::IDENTITY, &mut out);
        push_mesh(&c.glass, Mat4::IDENTITY, &mut out);
        for s in &c.instanced {
            for i in &s.instances {
                push_mesh(&s.mesh, i.matrix(), &mut out);
            }
        }
        // terrain patch
        let p = l.town.plaza;
        let r = l.town.radius + 60.0;
        let step = 1.0;
        let n = (2.0 * r / step) as i32;
        let sun = Vec3::new(-0.45, 0.75, -0.35).normalize();
        let col = |x: f32, z: f32| {
            let m = l.masks(x, z);
            let nn = l.normal(x, z);
            let g = if m.paved > 0.5 { [0.62, 0.58, 0.52] } else if nn.y < 0.7 { [0.4, 0.38, 0.35] } else { [0.36, 0.42, 0.22] };
            let k = 0.35 + 0.9 * nn.dot(sun).max(0.0);
            [g[0] * k, g[1] * k, g[2] * k]
        };
        for j in 0..n {
            for i in 0..n {
                let x0 = p.x - r + i as f32 * step;
                let z0 = p.z - r + j as f32 * step;
                let q = |x: f32, z: f32| Vec3::new(x, l.h(x, z), z);
                let a = q(x0, z0);
                let b = q(x0 + step, z0);
                let cc = q(x0 + step, z0 + step);
                let d = q(x0, z0 + step);
                let ca = col(a.x, a.z);
                out.push(Tri { p: [a, d, cc], c: [ca; 3] });
                out.push(Tri { p: [a, cc, b], c: [ca; 3] });
            }
        }
        out
    }

    #[allow(deprecated)]
    fn render(tris: &[Tri], eye: Vec3, target: Vec3, fov: f32, w: usize, h: usize, path: &str) {
        let view = Mat4::look_at_rh(eye, target, Vec3::Y);
        let proj = Mat4::perspective_rh(fov, w as f32 / h as f32, 0.5, 2000.0);
        let vp = proj * view;
        let mut zb = vec![f32::MAX; w * h];
        let mut cb = vec![[0.55f32, 0.7, 0.9]; w * h];
        for t in tris {
            let mut s = [Vec3::ZERO; 3];
            let mut ok = true;
            for k in 0..3 {
                let c = vp * t.p[k].extend(1.0);
                if c.w < 0.5 {
                    ok = false;
                    break;
                }
                let n = c.truncate() / c.w;
                s[k] = Vec3::new((n.x * 0.5 + 0.5) * w as f32, (1.0 - (n.y * 0.5 + 0.5)) * h as f32, 1.0 / c.w);
            }
            if !ok {
                continue;
            }
            let area = (s[1].x - s[0].x) * (s[2].y - s[0].y) - (s[2].x - s[0].x) * (s[1].y - s[0].y);
            if area.abs() < 1e-9 {
                continue;
            }
            let minx = s.iter().map(|v| v.x).fold(f32::MAX, f32::min).max(0.0) as usize;
            let maxx = (s.iter().map(|v| v.x).fold(f32::MIN, f32::max).min(w as f32 - 1.0)).max(0.0) as usize;
            let miny = s.iter().map(|v| v.y).fold(f32::MAX, f32::min).max(0.0) as usize;
            let maxy = (s.iter().map(|v| v.y).fold(f32::MIN, f32::max).min(h as f32 - 1.0)).max(0.0) as usize;
            if minx > maxx || miny > maxy || maxx - minx > w || maxy - miny > h {
                continue;
            }
            for y in miny..=maxy {
                for x in minx..=maxx {
                    let px = x as f32 + 0.5;
                    let py = y as f32 + 0.5;
                    let w0 = ((s[1].x - px) * (s[2].y - py) - (s[2].x - px) * (s[1].y - py)) / area;
                    let w1 = ((s[2].x - px) * (s[0].y - py) - (s[0].x - px) * (s[2].y - py)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                        continue;
                    }
                    let z = 1.0 / (w0 * s[0].z + w1 * s[1].z + w2 * s[2].z);
                    let k = y * w + x;
                    if z < zb[k] {
                        zb[k] = z;
                        let mut c = [0.0; 3];
                        for i in 0..3 {
                            c[i] = w0 * t.c[0][i] + w1 * t.c[1][i] + w2 * t.c[2][i];
                        }
                        cb[k] = c;
                    }
                }
            }
        }
        let mut img = image::RgbImage::new(w as u32, h as u32);
        for (k, c) in cb.iter().enumerate() {
            let f = |v: f32| (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
            img.put_pixel((k % w) as u32, (k / w) as u32, image::Rgb([f(c[0]), f(c[1]), f(c[2])]));
        }
        img.save(path).expect("save");
    }

    #[test]
    fn town_preview() {
        if std::env::var("TOWN_PREVIEW").is_err() {
            return;
        }
        let l = lay();
        let tris = collect(content(), l);
        let p = l.town.plaza;
        render(&tris, p + Vec3::new(60.0, 230.0, 160.0), p, 0.9, 1400, 900, "/tmp/town_aerial.png");
        render(&tris, p + Vec3::new(0.5, 330.0, 0.5), p, 0.75, 1200, 1200, "/tmp/town_top.png");
        // street level on a radial, looking toward the plaza
        let r = &l.town.radials[4];
        let e = r[10] + Vec3::new(0.0, 1.7, 0.0);
        render(&tris, e, r[3] + Vec3::new(0.0, 3.0, 0.0), 1.1, 1200, 800, "/tmp/town_street.png");
        let c = l.town.church;
        render(&tris, p + (p - c).normalize() * 12.0 + Vec3::new(0.0, 3.0, 0.0), c + Vec3::new(0.0, 12.0, 0.0), 1.1, 1200, 800, "/tmp/town_church.png");
        let cf = church_frame(l);
        let y0 = l.town.plaza.y;
        render(&tris, cf.p(-25.0, y0 + 14.0, 22.0), cf.p(0.0, y0 + 10.0, -2.0), 1.0, 1200, 800, "/tmp/town_church2.png");
        render(&tris, cf.p(0.0, y0 + 9.0, 20.0), cf.p(0.0, y0 + 10.0, 9.0), 0.8, 800, 600, "/tmp/town_rose.png");
        {
            let mut cc = Content::default();
            build_church(&mut cc.opaque, l);
            let t2 = collect(&cc, l);
            render(&t2, cf.p(-30.0, y0 + 20.0, 25.0), cf.p(0.0, y0 + 10.0, -2.0), 1.0, 1000, 700, "/tmp/church_only.png");
            render(&t2, cf.p(30.0, y0 + 25.0, -30.0), cf.p(0.0, y0 + 10.0, -2.0), 1.0, 1000, 700, "/tmp/church_back.png");
        }
        let rg = &l.town.rings[1];
        render(&tris, rg[5] + Vec3::new(0.0, 1.7, 0.0), rg[9] + Vec3::new(0.0, 2.5, 0.0), 1.1, 1200, 800, "/tmp/town_ring.png");
        render(&tris, rg[20] + Vec3::new(0.0, 25.0, 0.0), rg[27] + Vec3::new(0.0, 5.0, 0.0), 1.0, 1200, 800, "/tmp/town_mid.png");
        render(&tris, rg[20] + Vec3::new(0.0, 25.0, 0.0), rg[22] + Vec3::new(0.0, 0.0, 0.0), 1.0, 1200, 800, "/tmp/town_mid2.png");
        {
            // a row of houses up close
            let plan = plan_town(l);
            let mut cc = Content::default();
            let mut lan = Vec::new();
            let mut life = Vec::new();
            let mut sink = HouseSink { m: &mut cc.opaque, lanterns: &mut lan, life: &mut life };
            for lt in plan.lots.iter().filter(|lt| lt.r > 55.0 && lt.r < 70.0).take(12) {
                build_house(&mut sink, l, &plan, lt);
            }
            let t2 = collect(&cc, l);
            let lt = plan.lots.iter().filter(|lt| lt.r > 55.0 && lt.r < 70.0).nth(5).unwrap();
            let c3 = Vec3::new(lt.c.x, l.h(lt.c.x, lt.c.y), lt.c.y);
            let f3 = Vec3::new(lt.fwd.x, 0.0, lt.fwd.y);
            render(&t2, c3 + f3 * 25.0 + Vec3::new(8.0, 18.0, 0.0), c3 + Vec3::Y * 6.0, 1.0, 1200, 800, "/tmp/house_close.png");
        }
        {
            let g = l.town.radials[3].clone();
            let gi = g.len() - 9;
            render(&tris, g[gi] + Vec3::new(0.0, 2.0, 0.0), g[gi + 3] + Vec3::new(0.0, 5.0, 0.0), 1.1, 1200, 800, "/tmp/town_gate_in.png");
            render(&tris, g[gi + 7] + Vec3::new(0.0, 4.0, 0.0), g[gi + 3] + Vec3::new(0.0, 5.0, 0.0), 1.1, 1200, 800, "/tmp/town_gate_out.png");
        }
        // the south wall from outside below the cliff
        render(&tris, p + Vec3::new(10.0, -20.0, 165.0), p + Vec3::new(0.0, -5.0, 90.0), 1.0, 1400, 800, "/tmp/town_wall.png");
    }
}
